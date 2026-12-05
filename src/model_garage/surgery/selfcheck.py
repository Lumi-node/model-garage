"""
Prove, on a given model, that the harness addresses its parts correctly.

Run it before trusting any experiment on a model the harness has not seen::

    python -m model_garage.surgery.selfcheck path/or/hub-id --recompile

The checks need no data and no tokenizer:

``coverage``         every weight of the attention matrices belongs to exactly one head
                     (or one shared key/value head), and every MLP weight to one neuron;
``head exchange``    exchanging two whole heads of a layer leaves the outputs unchanged,
                     and exchanging only their query rows does not (the negative control);
                     done for two neighbours and for the first and last head;
``key/value group``  where query heads share key/value heads: exchanging two whole groups
                     (the key/value head with the query heads that read it) leaves the
                     outputs unchanged, and exchanging only the keys and values does not;
``key/value pairing`` zeroing a head's value rows gives the same outputs as zeroing its
                     output columns, and halving its queries while doubling its keys
                     changes nothing: the value and key rows are the ones the head uses;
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
from model_garage.surgery.edits import AblateEdit, ExchangeEdit, ScaleEdit
from model_garage.surgery.layout import ModelLayout, detect_layout
from model_garage.surgery.parts import PartRef, param_table, resolve, shared_attention_params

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


def _head_pairs(layout: ModelLayout, layer: int) -> list[list[tuple[PartRef, PartRef]]]:
    """
    Sets of head pairs to exchange. Heads that share a key/value head can only be
    exchanged with each other. Two sets are used where possible, neighbours and the two
    ends, because one symmetric pair cannot tell a reversed assignment from a right one.
    """
    geo = layout.attention
    last = (geo.heads_per_kv if geo.shares_kv else geo.n_heads) - 1
    if last < 1:
        return []
    sets = [[(PartRef.head(layer, 0), PartRef.head(layer, 1))]]
    if last > 1:
        sets.append([(PartRef.head(layer, 0), PartRef.head(layer, last))])
    return sets


def _group_pairs(layout: ModelLayout, layer: int) -> list[list[tuple[PartRef, PartRef]]]:
    """
    For grouped key/value heads: exchange two whole groups, each key/value head together
    with the query heads that read it. This is the only exchange that exercises the key
    and value rows, which a same-group head exchange never touches.
    """
    geo = layout.attention
    if not geo.shares_kv or geo.n_kv_heads < 2:
        return []
    sets = []
    for other in sorted({1, geo.n_kv_heads - 1}):
        pairs = [(PartRef.kv_group(layer, 0), PartRef.kv_group(layer, other))]
        pairs += [
            (PartRef.head(layer, a), PartRef.head(layer, b))
            for a, b in zip(geo.heads_in_group(0), geo.heads_in_group(other), strict=True)
        ]
        sets.append(pairs)
    return sets


def _neuron_pairs(layout: ModelLayout, layer: int) -> list[list[tuple[PartRef, PartRef]]]:
    # Several pairs, because one neuron of thousands can have almost no effect.
    width = layout.mlp_width
    return [
        [
            (PartRef.neuron(layer, i), PartRef.neuron(layer, width - 1 - i))
            for i in range(min(NEURON_PAIRS, width // 2))
        ]
    ]


def exchange_check(model: nn.Module, layer: int, kind: str, probe, reference, rtol: float) -> dict:
    """
    Exchange heads, key/value groups or neurons of a layer, whole and then partially.

    The whole exchange must stay within tolerance. The partial one is the negative
    control: it must land outside the tolerance, which shows that a wrongly sliced
    part would have been reported.
    """
    layout = detect_layout(model)
    if kind == "head":
        sets, partial = _head_pairs(layout, layer), ["q"]
    elif kind == "key/value group":
        sets, partial = _group_pairs(layout, layer), ["k", "v"]
    else:
        sets, partial = _neuron_pairs(layout, layer), ["down"]
    name = f"{kind} exchange"
    if not sets:
        return {"check": name, "layer": layer, "passed": True, "skipped": "nothing to exchange"}
    scale = max(reference.abs().max().item(), 1e-30)
    tolerance = rtol * scale
    whole = 0.0
    controls = []
    for pairs in sets:
        whole = max(whole, _exchange(model, pairs, probe, reference))
        # The control exchanges only the slices with the partial roles; pairs that have
        # none of them (query heads in a key/value group exchange) are left out.
        with_roles = [(a, b) for a, b in pairs if a.kind != "attention_head" or kind == "head"]
        controls.append(_exchange(model, with_roles, probe, reference, roles=partial))
    control = min(controls)  # every control must fire, so report the weakest
    fired = control > tolerance
    return {
        "check": name,
        "layer": layer,
        "pairs": [[f"{a.label}<->{b.label}" for a, b in pairs] for pairs in sets],
        "whole_exchange_max_abs_diff": whole,
        "partial_exchange_max_abs_diff": control,
        "tolerance": tolerance,
        "invariant": whole <= tolerance,
        "control_fired": fired,
        "passed": whole <= tolerance and fired,
    }


def _with(model: nn.Module, edit, probe) -> torch.Tensor:
    edit.apply(model)
    try:
        return run_probe(model, probe)
    finally:
        edit.revert(model)


def pairing_check(model: nn.Module, layer: int, probe, reference, rtol: float) -> dict:
    """
    Check that a head's value and key rows are the ones its output and query slices use.

    Two equivalences that hold only if the slices are paired correctly:

    - zeroing a key/value head's value rows silences exactly the heads that read it, so
      it must give the same outputs as zeroing those heads' output columns;
    - halving those heads' query rows and doubling the key rows leaves every attention
      score unchanged, so the outputs must not move, while doubling the keys alone must
      move them. This one is skipped where queries and keys are normalised after the
      projection, because the normalisation removes any scaling.

    An exchange cannot test this: exchanging two groups looks the same whether the key
    and value rows are assigned to the right group or to each other's.
    """
    layout = detect_layout(model)
    geo = layout.attention
    scale = max(reference.abs().max().item(), 1e-30)
    tolerance = rtol * scale
    normalised = any(
        ".q_norm." in name or ".k_norm." in name
        for name in shared_attention_params(layout, param_table(model), layer)
    )
    value_gap = key_gap = 0.0
    value_effect = key_control = float("inf")
    for unit in sorted({0, geo.n_kv_heads - 1}):
        head_refs = [PartRef.head(layer, h) for h in geo.heads_in_group(unit)]
        kv_refs = [PartRef.kv_group(layer, unit)] if geo.shares_kv else head_refs
        no_values = _with(model, AblateEdit(kv_refs, roles=["v"]), probe)
        no_outputs = _with(model, AblateEdit(head_refs, roles=["o"]), probe)
        value_gap = max(value_gap, max_abs_diff(no_values, no_outputs))
        value_effect = min(value_effect, max_abs_diff(no_values, reference))
        if not normalised:
            balanced = ScaleEdit([(head_refs, {"q": 0.5}), (kv_refs, {"k": 2.0})])
            key_gap = max(key_gap, max_abs_diff(_with(model, balanced, probe), reference))
            keys_only = ScaleEdit([(kv_refs, {"k": 2.0})])
            key_control = min(key_control, max_abs_diff(_with(model, keys_only, probe), reference))
    values_ok = value_gap <= tolerance and value_effect > tolerance
    keys_ok = normalised or (key_gap <= tolerance and key_control > tolerance)
    return {
        "check": "key/value pairing",
        "layer": layer,
        "tolerance": tolerance,
        "value_vs_output_max_abs_diff": value_gap,
        "value_ablation_effect": value_effect,
        "keys_skipped": "queries and keys are normalised" if normalised else None,
        "balanced_scaling_max_abs_diff": None if normalised else key_gap,
        "keys_only_scaling_effect": None if normalised else key_control,
        "passed": values_ok and keys_ok,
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
        if layout.attention.shares_kv and layout.attention.n_kv_heads > 1:
            checks.append(exchange_check(model, layer, "key/value group", probe, reference, rtol))
        checks.append(pairing_check(model, layer, probe, reference, rtol))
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
        elif "value_vs_output_max_abs_diff" in check:
            detail = (
                f"  values against outputs {check['value_vs_output_max_abs_diff']:.2e}"
                + (
                    "; keys skipped (normalised)"
                    if check["keys_skipped"]
                    else f", balanced scaling {check['balanced_scaling_max_abs_diff']:.2e}"
                )
                + f", tolerance {check['tolerance']:.2e}"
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
