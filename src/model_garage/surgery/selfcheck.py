"""
Prove, on a given model, that the harness addresses its parts correctly.

Run it before trusting any experiment on a model the harness has not seen::

    python -m model_garage.surgery.selfcheck path/or/hub-id --recompile

The checks need no data and no tokenizer:

``coverage``         every weight of the attention matrices belongs to exactly one head
                     (or one shared key/value head), and every MLP weight to one neuron;
``head exchange``    exchanging two whole heads of a layer leaves the outputs unchanged,
                     and exchanging only their query rows does not (the negative control);
``neuron exchange``  the same for sixteen pairs of MLP neurons;
``state restored``   after all of it the weights are exactly what they were;
``recompile``        (optional) the model survives save and reload bit for bit.

If a head or neuron were sliced wrongly, the exchange would change the outputs. If the
check could not see a change at all, the negative control would not fire. The exit
code is 0 only when every check passed.
"""

from __future__ import annotations

import argparse
import json
import sys

import torch
import torch.nn as nn

from model_garage.surgery.checks import (
    changed_params,
    default_rtol,
    make_probe,
    max_abs_diff,
    model_dtype,
    recompile_check,
    run_probe,
    state_checksums,
)
from model_garage.surgery.edits import ExchangeEdit
from model_garage.surgery.layout import ModelLayout, detect_layout
from model_garage.surgery.parts import PartRef, param_table, resolve

NEURON_PAIRS = 16


def coverage_check(model: nn.Module, layer: int) -> dict:
    """Count how many parts claim each attention and MLP weight of one layer."""
    layout = detect_layout(model)
    table = param_table(model)
    geo = layout.attention
    refs = [PartRef.head(layer, h) for h in range(geo.n_heads)]
    if geo.shares_kv:
        refs += [PartRef.kv_group(layer, g) for g in range(geo.n_kv_heads)]
    counts: dict[str, torch.Tensor] = {}
    for ref in refs:
        for s in resolve(model, ref, layout=layout, table=table).slices:
            if s.name not in counts:
                counts[s.name] = torch.zeros(table[s.name].shape, dtype=torch.int32)
            counts[s.name][s.as_index()] += 1
    attention_bad = sorted(n for n, c in counts.items() if not bool((c == 1).all()))

    counts = {}
    for n in range(layout.mlp_width):
        for s in resolve(model, PartRef.neuron(layer, n), layout=layout, table=table).slices:
            if s.name not in counts:
                counts[s.name] = torch.zeros(table[s.name].shape, dtype=torch.int32)
            counts[s.name][s.as_index()] += 1
    mlp_bad = sorted(n for n, c in counts.items() if not bool((c == 1).all()))
    return {
        "check": "coverage",
        "layer": layer,
        "passed": not attention_bad and not mlp_bad,
        "not_covered_exactly_once": attention_bad + mlp_bad,
    }


def _exchange(model: nn.Module, pairs, probe, reference, roles=None) -> float:
    edit = ExchangeEdit(pairs, roles=roles)
    edit.apply(model)
    try:
        return max_abs_diff(reference, run_probe(model, probe))
    finally:
        edit.revert(model)


def _head_pairs(layout: ModelLayout, layer: int) -> list[tuple[PartRef, PartRef]]:
    geo = layout.attention
    # Heads that share a key/value head can only be exchanged with each other.
    last = (geo.heads_per_kv if geo.shares_kv else geo.n_heads) - 1
    if last < 1:
        return []
    return [(PartRef.head(layer, 0), PartRef.head(layer, last))]


def _neuron_pairs(layout: ModelLayout, layer: int) -> list[tuple[PartRef, PartRef]]:
    # Several pairs, because one neuron of thousands can have almost no effect.
    width = layout.mlp_width
    return [
        (PartRef.neuron(layer, i), PartRef.neuron(layer, width - 1 - i))
        for i in range(min(NEURON_PAIRS, width // 2))
    ]


def exchange_check(model: nn.Module, layer: int, kind: str, probe, reference, rtol: float) -> dict:
    """
    Exchange heads (or neurons) of a layer, whole and then partially.

    The whole exchange must stay within tolerance. The partial one is the negative
    control: it must land outside the tolerance, which shows that a wrongly sliced
    part would have been reported.
    """
    layout = detect_layout(model)
    if kind == "head":
        pairs, partial = _head_pairs(layout, layer), ["q"]
    else:
        pairs, partial = _neuron_pairs(layout, layer), ["down"]
    name = f"{kind} exchange"
    if not pairs:
        return {"check": name, "layer": layer, "passed": True, "skipped": "only one to exchange"}
    scale = max(reference.abs().max().item(), 1e-30)
    whole = _exchange(model, pairs, probe, reference)
    control = _exchange(model, pairs, probe, reference, roles=partial)
    tolerance = rtol * scale
    return {
        "check": name,
        "layer": layer,
        "pairs": [f"{a.label}<->{b.label}" for a, b in pairs],
        "whole_exchange_max_abs_diff": whole,
        "partial_exchange_max_abs_diff": control,
        "tolerance": tolerance,
        "invariant": whole <= tolerance,
        "control_fired": control > tolerance,
        "passed": whole <= tolerance and control > tolerance,
    }


def run_selfcheck(
    model: nn.Module,
    *,
    layers: list[int] | None = None,
    recompile: bool = False,
    rtol: float | None = None,
) -> dict:
    """Run every check on ``model`` and return a report with ``passed`` at the top."""
    layout = detect_layout(model)
    if layers is None:
        layers = sorted({0, layout.n_layers // 2, layout.n_layers - 1})
    rtol = default_rtol(model_dtype(model)) if rtol is None else rtol
    was_training = model.training
    model.eval()
    pristine = state_checksums(model)
    probe = make_probe(model)
    reference = run_probe(model, probe)

    checks = []
    for layer in layers:
        checks.append(coverage_check(model, layer))
        checks.append(exchange_check(model, layer, "head", probe, reference, rtol))
        checks.append(exchange_check(model, layer, "neuron", probe, reference, rtol))
    moved = changed_params(pristine, state_checksums(model))
    checks.append({"check": "state restored", "passed": not moved, "changed": moved[:8]})
    if recompile:
        result = recompile_check(model, probe)
        checks.append({"check": "recompile", "passed": result["equal"], **result})
    model.train(was_training)

    geo = layout.attention
    notes = []
    if geo.shares_kv:
        notes.append(
            f"each key/value head is shared by {geo.heads_per_kv} query heads: a single head "
            "owns only its query rows and output columns"
        )
    out = model.get_output_embeddings()
    if out is not None and out.weight is model.get_input_embeddings().weight:
        notes.append("the output head is tied to the input embedding: they are one tensor")
    return {
        "passed": all(c["passed"] for c in checks),
        "layout": layout.describe(),
        "dtype": str(model_dtype(model)),
        "rtol": rtol,
        "notes": notes,
        "checks": checks,
    }


def _format(report: dict) -> str:
    lay = report["layout"]
    lines = [
        f"layout: {lay['style']}, {lay['n_layers']} layers, {lay['n_heads']} heads "
        f"({lay['n_kv_heads']} key/value) of size {lay['head_dim']}, MLP width "
        f"{lay['mlp_width']}, weights {report['dtype']}",
    ]
    lines += [f"note: {note}" for note in report["notes"]]
    for check in report["checks"]:
        where = f" L{check['layer']}" if "layer" in check else ""
        detail = ""
        if "whole_exchange_max_abs_diff" in check:
            detail = (
                f"  whole {check['whole_exchange_max_abs_diff']:.2e}, partial "
                f"{check['partial_exchange_max_abs_diff']:.2e}, tolerance "
                f"{check['tolerance']:.2e}"
            )
        elif "skipped" in check:
            detail = f"  skipped: {check['skipped']}"
        elif "logits_max_abs_diff" in check:
            detail = f"  logits differ by {check['logits_max_abs_diff']:.2e}"
        status = "PASS" if check["passed"] else "FAIL"
        lines.append(f"[{status}] {check['check']}{where}{detail}")
    lines.append("selfcheck: " + ("PASS" if report["passed"] else "FAIL"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m model_garage.surgery.selfcheck",
        description="Check that the surgery harness addresses a model's parts correctly.",
    )
    parser.add_argument("model", help="a local model directory or a Hugging Face model id")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float64", "bfloat16"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--layers", type=int, nargs="*", help="layers to check (default: 3)")
    parser.add_argument("--recompile", action="store_true", help="also save, reload and compare")
    parser.add_argument("--out", help="write the full report to this JSON file")
    args = parser.parse_args(argv)

    import transformers
    from transformers import AutoModelForCausalLM

    dtype = getattr(torch, args.dtype)
    major = int(transformers.__version__.split(".")[0])
    kwargs = {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs).to(args.device)
    report = run_selfcheck(model, layers=args.layers or None, recompile=args.recompile)
    report["model"] = args.model
    print(_format(report))
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
