#!/usr/bin/env python3
"""
exp_k01: how much of a fine-tune's skill comes with a part, and is it carried by the parts
the fine-tune changed most?

Donor lvwerra/gpt2-imdb (GPT-2 after one epoch of language modelling on film reviews),
target gpt2. Same shapes, so no interface. Nothing is trained. Runs on a CPU.

The skill: predicting the text of film reviews the fine-tune did not train on.

WHAT IS MEASURED (items: 24-token openings of reviews from five public sources)
  text       The mean log-probability the edited model gives to the review's real next 16
             tokens. Primary. The untouched base is 0% of the way to the fine-tune and the
             model with every weight swapped is 100%, source by source.
  behaviour  The mean log-probability the edited model gives to the fine-tune's own greedy
             continuation of the opening (24 tokens, recorded once). Secondary: the measure
             of the two head-swap studies.

ARMS (fixed before the run; see README.md)
  full             every weight: must reproduce the fine-tune (positive control, 100%)
  layers_all       all 12 whole layers      ends      embedding, output head, final norm
  attn_all         all 144 heads            mlp_all   all 12 MLP blocks
  nall             all 36,864 MLP neurons (the MLP blocks without their output biases)
  mlp_L0..L11      one MLP block; the other 11 are its shams
  nrand_k{K}_{j}   random sets of K neurons, 24 draws each, K = 4608, 9216, 18432
  ntop_k{K}        the K neurons the fine-tune changed most (by relative weight change)
  nbottom_k9216    the 9,216 neurons it changed least
  nmatch_k9216_{j} 24 random sets with as many neurons in each layer as ntop_k9216
  noise            same place, same size, random direction: 24 each for mlp_all, attn_all
                   and ends (text only), 4 for ntop_k9216

Every finished arm is written to results/arms_*/ at once, so an interrupted run resumes.

    python exp_k01_skill_swap.py --trial
    python exp_k01_skill_swap.py --measure text
    python exp_k01_skill_swap.py --measure behaviour
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent

BASE = "openai-community/gpt2"
DONOR = "lvwerra/gpt2-imdb"
# Pinned, so a rerun loads the same weights. The digests are read back from the loaded
# models, whether they came from the Hub or from a local folder.
BASE_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
DONOR_REVISION = "f1bfd819c6bee6c18fa5f95bfe88d9198839a435"
BASE_DIGEST = "e845539b11216dc3"
DONOR_DIGEST = "032982b73c9b2cdc"

N_DRAWS = 24
NEURON_FRACTIONS = (0.125, 0.25, 0.5)
MAIN_FRACTION = 0.25
CONTINUATION_TOKENS = 24
KIND_NOISE = 24  # for mlp_all, attn_all and ends, on the text measure
TOP_NOISE = 4  # for the main neuron set, on both measures
KINDS = ("mlp_all", "attn_all", "ends")


def log(message: str) -> None:
    print(message, flush=True)


def donor_continuations(donor, tokenizer, rows, out: Path, batch_size: int) -> dict:
    """The fine-tune's greedy continuation of each opening, as token ids. Made once and kept."""
    if out.exists():
        saved = json.loads(out.read_text())
        if saved["n_items"] == len(rows) and saved["max_new_tokens"] == CONTINUATION_TOKENS:
            return saved
    records, started = [], time.perf_counter()
    stop = tokenizer.eos_token_id
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        # Every prompt has the same number of tokens, so a batch needs no padding.
        ids = torch.tensor([r["prompt_ids"] for r in batch])
        with torch.no_grad():
            out_ids = donor.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=CONTINUATION_TOKENS,
                pad_token_id=stop,
            )
        for row, generated in zip(batch, out_ids[:, ids.shape[1] :].tolist(), strict=True):
            if stop in generated:
                generated = generated[: generated.index(stop)]
            records.append({"id": row["id"], "source": row["source"], "target_ids": generated})
    doc = {
        "n_items": len(rows),
        "max_new_tokens": CONTINUATION_TOKENS,
        "seconds": round(time.perf_counter() - started),
        "empty": sum(1 for r in records if not r["target_ids"]),
        "shorter_than_asked": sum(
            1 for r in records if 0 < len(r["target_ids"]) < CONTINUATION_TOKENS
        ),
        "records": records,
    }
    out.write_text(json.dumps(doc) + "\n")
    return doc


def neuron_change(target, donor, layout) -> list[list[float]]:
    """Relative weight change of every MLP neuron between the two models, layer by layer.

    A neuron's weights are the ones the harness says it owns: its input weights, its input
    bias and its output weights.
    """
    from model_garage.surgery import PartRef, param_table, resolve

    t_table, d_table = param_table(target), param_table(donor)
    out = []
    for layer in range(layout.n_layers):
        row = []
        for neuron in range(layout.mlp_width):
            sq_delta = sq_base = 0.0
            for s in resolve(
                target, PartRef.neuron(layer, neuron), layout=layout, table=t_table
            ).slices:
                base = s.view(t_table).to(torch.float64)
                delta = s.view(d_table).to(base.device, torch.float64) - base
                sq_delta += (delta * delta).sum().item()
                sq_base += (base * base).sum().item()
            row.append((sq_delta / max(sq_base, 1e-30)) ** 0.5)
        out.append(row)
    return out


def part_of(name: str) -> str:
    if name == "full":
        return "whole_model"
    if name == "layers_all":
        return "layer"
    if name == "ends":
        return "output_head"
    if name == "attn_all":
        return "attention_layer"
    if name.startswith("mlp_"):
        return "mlp_block"
    return "mlp_neuron"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", default=BASE, help="hub name or local folder")
    parser.add_argument("--donor", default=DONOR, help="hub name or local folder")
    parser.add_argument("--items", type=Path, default=HERE / "data" / "review_items.json")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--measure", choices=("text", "behaviour", "both"), default="both")
    parser.add_argument("--max-items", type=int, default=None, help="per source; trial only")
    parser.add_argument("--trial", action="store_true", help="a handful of arms, to test the run")
    args = parser.parse_args()

    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import model_garage
    from model_garage.surgery import (
        Experiment,
        LogProbTask,
        PartRef,
        SwapEdit,
        detect_layout,
        noise_shams,
        weights_digest,
    )

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    tag = "_trial" if args.trial or args.max_items else ""
    doc = json.loads(args.items.read_text())
    rows = doc["items"]
    if args.max_items:
        count: dict[str, int] = {}
        kept_rows = []
        for r in rows:
            count[r["source"]] = count.get(r["source"], 0) + 1
            if count[r["source"]] <= args.max_items:
                kept_rows.append(r)
        rows = kept_rows
    labels = ("text", "behaviour") if args.measure == "both" else (args.measure,)

    def load(name: str, pinned: str, digest: str):
        revision = None if Path(name).exists() else pinned
        model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float32)
        model = model.to(args.device).eval()
        found = weights_digest(model)
        if found != digest:
            raise SystemExit(f"{name}: weights {found}, expected {digest} (revision {pinned})")
        return model

    base_name, donor_name = "gpt2", "gpt2-imdb"
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    donor = load(args.donor, DONOR_REVISION, DONOR_DIGEST)
    target = load(args.base, BASE_REVISION, BASE_DIGEST)
    log(f"weights read back: {base_name} {BASE_DIGEST}, {donor_name} {DONOR_DIGEST}")

    # 1. The tasks, and the fine-tune's own scores on them.
    tasks, answers = {}, None
    if "text" in labels:
        tasks["text"] = LogProbTask(
            tokenizer,
            [(r["prompt_ids"], r["real_ids"]) for r in rows],
            name="logprob_of_real_continuation",
            batch_size=args.batch_size,
            groups=[r["source"] for r in rows],
        )
    if "behaviour" in labels:
        answers = donor_continuations(
            donor, tokenizer, rows, out / f"donor_continuations{tag}.json", args.batch_size
        )
        by_id = {r["id"]: r for r in answers["records"]}
        kept = [r for r in rows if by_id[r["id"]]["target_ids"]]
        tasks["behaviour"] = LogProbTask(
            tokenizer,
            [(r["prompt_ids"], by_id[r["id"]]["target_ids"]) for r in kept],
            name="logprob_of_fine_tune_greedy_continuation",
            batch_size=args.batch_size,
            groups=[r["source"] for r in kept],
        )
    donor_scores = {label: task.score(donor) for label, task in tasks.items()}
    for label, task in tasks.items():
        own = donor_scores[label].mean()
        log(f"{donor_name} itself on {label}: {own:.4f} ({task.n_items} items)")

    # 2. The arms, fixed in advance.
    layout = detect_layout(target)
    n_layers, width = layout.n_layers, layout.mlp_width
    n_neurons = n_layers * width
    all_neurons = [PartRef.neuron(layer, i) for layer in range(n_layers) for i in range(width)]
    change_file = out / "exp_k01_neuron_change.json"
    if change_file.exists():
        change = json.loads(change_file.read_text())["relative_change"]
    else:
        started = time.perf_counter()
        change = neuron_change(target, donor, layout)
        change_file.write_text(
            json.dumps({"n_layers": n_layers, "mlp_width": width, "relative_change": change}) + "\n"
        )
        log(f"neuron ranking made in {time.perf_counter() - started:.0f} s")
    ranked = sorted(
        ((change[layer][i], layer, i) for layer in range(n_layers) for i in range(width)),
        reverse=True,
    )
    by_change = [PartRef.neuron(layer, i) for _, layer, i in ranked]
    sizes = [round(f * n_neurons) for f in NEURON_FRACTIONS]
    main_k = round(MAIN_FRACTION * n_neurons)

    def ordered(parts: list) -> list:
        return sorted(parts, key=lambda r: (r.layer, r.index))

    arms: dict[str, list] = {
        "full": [PartRef.whole_model()],
        "layers_all": [PartRef.whole_layer(i) for i in range(n_layers)],
        "ends": [PartRef.embedding(), PartRef.output_head(), PartRef.final_norm()],
        "attn_all": [PartRef.attention(i) for i in range(n_layers)],
        "mlp_all": [PartRef.mlp(i) for i in range(n_layers)],
        "nall": all_neurons,
    }
    layer_names = [f"mlp_L{i}" for i in range(n_layers)]
    for i in range(n_layers):
        arms[f"mlp_L{i}"] = [PartRef.mlp(i)]
    random_names: dict[int, list[str]] = {}
    for k in sizes:
        random_names[k] = []
        for j in range(N_DRAWS):
            rng = random.Random(1000 * k + j)
            arms[f"nrand_k{k}_{j}"] = ordered(rng.sample(all_neurons, k))
            random_names[k].append(f"nrand_k{k}_{j}")
    for k in sizes:
        arms[f"ntop_k{k}"] = ordered(by_change[:k])
    arms[f"nbottom_k{main_k}"] = ordered(by_change[-main_k:])
    # As many neurons in each layer as the main set has, drawn at random inside the layer.
    top_per_layer = [sum(1 for r in by_change[:main_k] if r.layer == i) for i in range(n_layers)]
    matched_names = []
    for j in range(N_DRAWS):
        rng = random.Random(f"match:{main_k}:{j}")
        drawn = []
        for layer, count in enumerate(top_per_layer):
            drawn += [PartRef.neuron(layer, i) for i in rng.sample(range(width), count)]
        arms[f"nmatch_k{main_k}_{j}"] = ordered(drawn)
        matched_names.append(f"nmatch_k{main_k}_{j}")
    top_main = f"ntop_k{main_k}"
    noise_for = {"text": {**dict.fromkeys(KINDS, KIND_NOISE), top_main: TOP_NOISE}}
    noise_for["behaviour"] = {top_main: TOP_NOISE}

    if args.trial:
        keep = [
            "full",
            "ends",
            "mlp_all",
            "nall",
            "mlp_L0",
            "mlp_L1",
            "mlp_L2",
            f"nrand_k{main_k}_0",
            f"nrand_k{main_k}_1",
            f"nmatch_k{main_k}_0",
            f"nmatch_k{main_k}_1",
            top_main,
        ]
        layer_names = ["mlp_L0", "mlp_L1", "mlp_L2"]
        random_names = {main_k: [f"nrand_k{main_k}_0", f"nrand_k{main_k}_1"]}
        matched_names = matched_names[:2]
        arms = {k: arms[k] for k in keep}
        noise_for = {
            "text": {"mlp_all": 2, "ends": 2, top_main: 1},
            "behaviour": {top_main: 1},
        }

    def swap(name: str) -> SwapEdit:
        return SwapEdit(donor, arms[name], donor_name=donor_name)

    # GPT-2's output head is its input embedding, so `ends` names one table twice. A noise
    # sham must name it once, or the second draw of noise overwrites the first and the
    # read-back fails. The weights changed and the size of the change are the same.
    noise_parts = {"ends": [PartRef.output_head(), PartRef.final_norm()]}

    def swap_for_noise(name: str) -> SwapEdit:
        return SwapEdit(donor, noise_parts.get(name, arms[name]), donor_name=donor_name)

    def by_source(task, scores) -> dict:
        return {
            g: scores[[i for i, x in enumerate(task.groups) if x == g]].mean().item()
            for g in dict.fromkeys(task.groups)
        }

    total_sq = sum(c * c for row in change for c in row)
    plan = {
        "experiment": f"exp_k01 skill swap, {donor_name} into {base_name}",
        "donor": donor_name,
        "target": base_name,
        "donor_repo": DONOR,
        "target_repo": BASE,
        "donor_revision": DONOR_REVISION,
        "target_revision": BASE_REVISION,
        "donor_weights": DONOR_DIGEST,
        "target_weights": BASE_DIGEST,
        "dtype": "float32",
        "device": args.device,
        "threads": torch.get_num_threads(),
        "items_sha256": doc["sha256"],
        "n_items": len(rows),
        "item_sources": doc["sources"],
        "measures": list(labels),
        "items_scored": {label: task.n_items for label, task in tasks.items()},
        "donor_continuations": (
            {k: answers[k] for k in ("empty", "shorter_than_asked")} if answers else None
        ),
        "continuation_tokens": CONTINUATION_TOKENS,
        "n_layers": n_layers,
        "mlp_width": width,
        "n_neurons": n_neurons,
        "neuron_sets": sizes,
        "main_set": main_k,
        "random_draws": N_DRAWS,
        "main_set_neurons_per_layer": top_per_layer,
        "main_set_share_of_squared_change": sum(c * c for c, _, _ in ranked[:main_k]) / total_sq,
        "arms": {k: len(v) for k, v in arms.items()},
        "noise_shams": noise_for,
        "fine_tune_itself": {
            label: {
                "mean": donor_scores[label].mean().item(),
                "by_source": by_source(tasks[label], donor_scores[label]),
            }
            for label in tasks
        },
        "versions": {
            "model_garage": model_garage.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
    }
    log(f"{len(arms)} swap arms planned; layout {layout.describe()}")
    log(f"main set: {main_k} neurons, per layer {top_per_layer}")

    def run_session(label: str) -> dict:
        task = tasks[label]
        results: dict[str, dict] = {}
        experiment = Experiment(
            target,
            task,
            name=f"exp_k01_{label}",
            part="mlp_neuron",
            operation="swap",
            source=donor_name,
            target=base_name,
        )
        with experiment.open(
            checkpoint_dir=out / f"arms_{label}{tag}", progress=lambda m: log(f"  [{label}] {m}")
        ) as session:
            session.identity([PartRef.whole_model()])
            noise_names: dict[str, list[str]] = {}
            reproduces = float("nan")
            for name in arms:
                recompile = label == "text" and name == top_main
                arm = session.arm(
                    name, swap(name), role="treatment", recompile=recompile, reload_device="cpu"
                )
                if name == "full":
                    # Checked at once: if swapping everything does not give the fine-tune,
                    # nothing after it means what it should.
                    reproduces = (arm.scores - donor_scores[label]).abs().max().item()
                    log(
                        f"  [{label}] full swap against {donor_name} itself: max difference "
                        f"{reproduces:.3g}"
                    )
                if name in noise_for[label]:
                    noise_names[name] = []
                    for i, sham in enumerate(
                        noise_shams(target, swap_for_noise(name), n=noise_for[label][name], seed=7)
                    ):
                        noise_names[name].append(f"{name}:noise{i}")
                        session.arm(noise_names[name][-1], sham, role="sham")

            def record(arm_name: str, result_name: str, shams: list[str], what: str) -> None:
                result = session.result(
                    arm_name,
                    shams=shams,
                    name=f"exp_k01_{label}_{result_name}",
                    part=part_of(arm_name),
                    folds=3,
                    notes=(
                        f"{label}: {len(arms[arm_name])} parts swapped. Shams: {len(shams)} "
                        f"({what}). Full swap reproduces {donor_name} to within {reproduces:.3g}."
                    ),
                )
                result.save(out / f"exp_k01_{label}_{result_name}{tag}.json", scores="compact")
                pooled = result.stats["pooled"]
                results[result_name] = {
                    "arm": arm_name,
                    "valid": result.valid,
                    "failed": result.checks["failed"],
                    "effect": pooled["effect"],
                    "ci95": pooled["ci95"],
                    "p_permutation": pooled["p_permutation"],
                    "p_vs_shams": pooled.get("p_vs_shams"),
                    "n_shams": len(shams),
                    "shams": what,
                    "by_source": {g: v["effect"] for g, v in result.stats["groups"].items()},
                    "full_swap_reproduces_donor_within": reproduces,
                }

            for name in arms:
                shams, what = list(noise_names.get(name, [])), []
                if shams:
                    what.append(f"{len(shams)} noise")
                if name in layer_names:
                    shams += [n for n in layer_names if n != name]
                    what.append("the other layers")
                for k, drawn in random_names.items():
                    if name == f"ntop_k{k}" or (k == main_k and name == f"nbottom_k{main_k}"):
                        shams += drawn
                        what.append(f"{len(drawn)} random sets")
                record(name, name, shams, ", ".join(what) or "none")
            # The same swap against the stricter control: random neurons, layer by layer.
            record(
                top_main,
                f"{top_main}_vs_matched",
                list(matched_names),
                f"{len(matched_names)} random sets matched by layer",
            )
            gap = results["full"]["effect"]
            for name, r in results.items():
                r["share_of_full"] = r["effect"] / gap if gap else None
                log(
                    f"  [{label}] {name:26s} effect {r['effect']:+.4f} = "
                    f"{(r['share_of_full'] or 0) * 100:6.1f}% of full  valid={r['valid']}"
                    + (f"  vs shams p={r['p_vs_shams']:.3g}" if r["p_vs_shams"] is not None else "")
                )
        return results

    all_valid = True
    for label in labels:
        started = time.perf_counter()
        results = run_session(label)
        summary = {
            **plan,
            "measure": label,
            "seconds": round(time.perf_counter() - started),
            "results": results,
            "all_valid": all(r["valid"] for r in results.values()),
        }
        (out / f"exp_k01_summary_{label}{tag}.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        log(f"\n{label}: all results valid: {summary['all_valid']}; {summary['seconds']} s")
        all_valid = all_valid and summary["all_valid"]
    return 0 if all_valid else 1


if __name__ == "__main__":
    sys.exit(main())
