#!/usr/bin/env python3
"""
exp_g01: how much of a fine-tune's behaviour comes across when its attention heads are
copied into its base, and is it carried by particular heads? Second pair of models for the
question of the Phi-3.5 / MediPhi study.

Donor lvwerra/gpt2-imdb (GPT-2 after one epoch of language modelling on film reviews),
target gpt2. Same shapes, so no interface. Nothing is trained. Runs on a CPU.

WHAT IS MEASURED (items: 24-token openings of reviews from three public datasets)
  behaviour  The fine-tune's own greedy continuation of each opening (24 tokens) is recorded
             once. An arm's score on an item is the mean log-probability the edited model
             gives to those tokens. The untouched base is 0% of the way to the fine-tune and
             the model with every weight swapped is 100%, by construction. Primary measure:
             it is the measure of the first study.
  text       The mean log-probability the edited model gives to the review's real next 16
             tokens. Secondary: is the fine-tune better at reviews, and which parts carry it?

The three sources (IMDB test, which the fine-tune saw in training; Rotten Tomatoes; Yelp)
are scored in one pass and reported one by one. They are the independent measurements.

ARMS (fixed before the run; see README.md)
  full            every weight: must reproduce the fine-tune (positive control, defines 100%)
  layers_all      all 12 whole layers      ends     embedding, output head, final norm
  attn_all        all 144 heads            mlp_all  all 12 MLP blocks
  attn_L0..L11    the 12 heads of one layer; the other 11 layers are its shams
  rand_k{K}_{j}   random sets of K heads, 20 draws each, K = 18, 36, 72
  top_k{K}        the K heads the fine-tune changed most (by relative weight change)
  bottom_k36      the 36 heads it changed least
  noise           same place, same size, random direction: 3 for attn_all, 4 for top_k36

Every finished arm is written to results/arms_*/ at once, so an interrupted run resumes.

    python exp_g01_head_swap.py --trial
    python exp_g01_head_swap.py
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
# Pinned, so a rerun loads the same weights.
BASE_REVISION: str | None = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
DONOR_REVISION: str | None = "f1bfd819c6bee6c18fa5f95bfe88d9198839a435"

N_DRAWS = 20
HEAD_SETS = (18, 36, 72)  # 12.5%, 25% and 50% of the 144 heads
MAIN_K = 36
CONTINUATION_TOKENS = 24
NOISE_FOR = {"attn_all": 3, f"top_k{MAIN_K}": 4}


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


def head_ranking(target, donor, layout) -> list[tuple[float, int, int]]:
    """Every head with its relative weight change between the two models, largest first."""
    from model_garage.surgery import PartRef, param_table, resolve

    t_table, d_table = param_table(target), param_table(donor)
    ranked = []
    for layer in range(layout.n_layers):
        for head in range(layout.attention.n_heads):
            sq_delta = sq_base = 0.0
            for s in resolve(
                target, PartRef.head(layer, head), layout=layout, table=t_table
            ).slices:
                base = s.view(t_table).to(torch.float64)
                delta = s.view(d_table).to(base.device, torch.float64) - base
                sq_delta += (delta * delta).sum().item()
                sq_base += (base * base).sum().item()
            ranked.append(((sq_delta / max(sq_base, 1e-30)) ** 0.5, layer, head))
    return sorted(ranked, reverse=True)


def part_of(name: str) -> str:
    if name == "full":
        return "whole_model"
    if name == "layers_all":
        return "layer"
    if name == "ends":
        return "output_head"
    if name == "mlp_all":
        return "mlp_block"
    if name.startswith("attn_"):
        return "attention_layer"
    return "attention_head"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", default=BASE, help="hub name or local folder")
    parser.add_argument("--donor", default=DONOR, help="hub name or local folder")
    parser.add_argument("--items", type=Path, default=HERE / "data" / "review_items.json")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--max-items", type=int, default=None, help="per source; trial only")
    parser.add_argument("--trial", action="store_true", help="a handful of arms, to test the run")
    args = parser.parse_args()

    import transformers
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import model_garage
    from model_garage.surgery import (
        Experiment,
        LogProbTask,
        PartRef,
        SwapEdit,
        detect_layout,
        noise_shams,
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

    def load(name: str, pinned: str | None):
        revision = None
        if not Path(name).exists():
            revision = pinned or HfApi().model_info(name).sha
        model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, torch_dtype=torch.float32
        )
        return model.to(args.device).eval(), revision

    base_name, donor_name = (
        args.base.rstrip("/").split("/")[-1],
        args.donor.rstrip("/").split("/")[-1],
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    donor, donor_revision = load(args.donor, DONOR_REVISION)
    target, base_revision = load(args.base, BASE_REVISION)

    # 1. The fine-tune's own continuations, and its own scores on both measures.
    answers = donor_continuations(
        donor, tokenizer, rows, out / f"donor_continuations{tag}.json", args.batch_size
    )
    by_id = {r["id"]: r for r in answers["records"]}
    kept = [r for r in rows if by_id[r["id"]]["target_ids"]]
    tasks = {
        "behaviour": LogProbTask(
            tokenizer,
            [(r["prompt_ids"], by_id[r["id"]]["target_ids"]) for r in kept],
            name="logprob_of_fine_tune_greedy_continuation",
            batch_size=args.batch_size,
            groups=[r["source"] for r in kept],
        ),
        "text": LogProbTask(
            tokenizer,
            [(r["prompt_ids"], r["real_ids"]) for r in rows],
            name="logprob_of_real_continuation",
            batch_size=args.batch_size,
            groups=[r["source"] for r in rows],
        ),
    }
    donor_scores = {label: task.score(donor) for label, task in tasks.items()}
    example = tokenizer.decode(by_id[kept[0]["id"]]["target_ids"])
    log(
        f"{donor_name} itself: behaviour {donor_scores['behaviour'].mean():.4f} "
        f"({tasks['behaviour'].n_items} items, {answers['empty']} empty continuations dropped), "
        f"text {donor_scores['text'].mean():.4f} ({tasks['text'].n_items} items); "
        f"example continuation: {example!r}"
    )

    # 2. The arms, fixed in advance.
    layout = detect_layout(target)
    n_layers, n_heads = layout.n_layers, layout.attention.n_heads
    all_heads = [PartRef.head(layer, h) for layer in range(n_layers) for h in range(n_heads)]
    ranked = head_ranking(target, donor, layout)
    by_change = [PartRef.head(layer, h) for _, layer, h in ranked]
    arms: dict[str, list] = {
        "full": [PartRef.whole_model()],
        "layers_all": [PartRef.whole_layer(i) for i in range(n_layers)],
        "ends": [PartRef.embedding(), PartRef.output_head(), PartRef.final_norm()],
        "attn_all": [PartRef.attention(i) for i in range(n_layers)],
        "mlp_all": [PartRef.mlp(i) for i in range(n_layers)],
    }
    layer_names = [f"attn_L{i}" for i in range(n_layers)]
    for i in range(n_layers):
        arms[f"attn_L{i}"] = [PartRef.attention(i)]
    random_names: dict[int, list[str]] = {}
    for k in HEAD_SETS:
        random_names[k] = []
        for j in range(N_DRAWS):
            rng = random.Random(1000 * k + j)
            arms[f"rand_k{k}_{j}"] = sorted(
                rng.sample(all_heads, k), key=lambda r: (r.layer, r.index)
            )
            random_names[k].append(f"rand_k{k}_{j}")
    for k in HEAD_SETS:
        arms[f"top_k{k}"] = by_change[:k]
    arms[f"bottom_k{MAIN_K}"] = by_change[-MAIN_K:]
    noise_for = dict(NOISE_FOR)

    if args.trial:
        keep = [
            "full",
            "ends",
            "attn_all",
            "attn_L0",
            "attn_L1",
            "attn_L2",
            f"rand_k{MAIN_K}_0",
            f"rand_k{MAIN_K}_1",
            f"top_k{MAIN_K}",
        ]
        layer_names = ["attn_L0", "attn_L1", "attn_L2"]
        random_names = {MAIN_K: [f"rand_k{MAIN_K}_0", f"rand_k{MAIN_K}_1"]}
        arms = {k: arms[k] for k in keep}
        noise_for = {f"top_k{MAIN_K}": 1}

    def swap(name: str) -> SwapEdit:
        return SwapEdit(donor, arms[name], donor_name=donor_name)

    def by_source(task, scores) -> dict:
        return {
            g: scores[[i for i, x in enumerate(task.groups) if x == g]].mean().item()
            for g in dict.fromkeys(task.groups)
        }

    plan = {
        "experiment": f"exp_g01 head swap, {donor_name} into {base_name}",
        "donor": donor_name,
        "target": base_name,
        "donor_repo": args.donor,
        "target_repo": args.base,
        "donor_revision": donor_revision,
        "target_revision": base_revision,
        "dtype": "float32",
        "device": args.device,
        "items_sha256": doc["sha256"],
        "n_items": len(rows),
        "item_sources": doc["sources"],
        "behaviour_items_kept": tasks["behaviour"].n_items,
        "donor_continuations": {k: answers[k] for k in ("empty", "shorter_than_asked")},
        "continuation_tokens": CONTINUATION_TOKENS,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "arms": {k: len(v) for k, v in arms.items()},
        "head_change": [
            {"layer": layer, "head": h, "relative_change": c} for c, layer, h in ranked
        ],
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
    (out / f"exp_g01_plan{tag}.json").write_text(json.dumps(plan, indent=2) + "\n")
    log(f"{len(arms)} swap arms planned; layout {layout.describe()}")

    results: dict[str, dict] = {}
    started = time.perf_counter()

    def run_session(label: str) -> None:
        task = tasks[label]
        experiment = Experiment(
            target,
            task,
            name=f"exp_g01_{label}",
            part="attention_head",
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
                recompile = label == "behaviour" and name == f"top_k{MAIN_K}"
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
                if name in noise_for:
                    noise_names[name] = []
                    for i, sham in enumerate(
                        noise_shams(target, swap(name), n=noise_for[name], seed=7)
                    ):
                        noise_names[name].append(f"{name}:noise{i}")
                        session.arm(noise_names[name][-1], sham, role="sham")

            for name in arms:
                shams: list[str] = list(noise_names.get(name, []))
                if name in layer_names:
                    shams += [n for n in layer_names if n != name]
                for k, drawn in random_names.items():
                    if name == f"top_k{k}" or (k == MAIN_K and name == f"bottom_k{MAIN_K}"):
                        shams += drawn
                result = session.result(
                    name,
                    shams=shams,
                    name=f"exp_g01_{label}_{name}",
                    part=part_of(name),
                    folds=3,
                    notes=(
                        f"{label}: {len(arms[name])} parts swapped. Shams: {len(shams)}. "
                        f"Full swap reproduces {donor_name} to within {reproduces:.3g}."
                    ),
                )
                result.save(out / f"exp_g01_{label}_{name}{tag}.json", scores="compact")
                pooled = result.stats["pooled"]
                results[f"{label}/{name}"] = {
                    "valid": result.valid,
                    "failed": result.checks["failed"],
                    "effect": pooled["effect"],
                    "ci95": pooled["ci95"],
                    "p_permutation": pooled["p_permutation"],
                    "p_vs_shams": pooled.get("p_vs_shams"),
                    "n_shams": len(shams),
                    "by_source": {g: v["effect"] for g, v in result.stats["groups"].items()},
                    "full_swap_reproduces_donor_within": reproduces,
                }
            gap = results[f"{label}/full"]["effect"]
            for name in arms:
                r = results[f"{label}/{name}"]
                r["share_of_full"] = r["effect"] / gap if gap else None
                log(
                    f"  [{label}] {name:14s} effect {r['effect']:+.4f} = "
                    f"{(r['share_of_full'] or 0) * 100:6.1f}% of full  valid={r['valid']}"
                    + (f"  vs shams p={r['p_vs_shams']:.3g}" if r["p_vs_shams"] is not None else "")
                )

    for label in tasks:
        run_session(label)
        summary = {
            **plan,
            "seconds": round(time.perf_counter() - started),
            "results": results,
            "all_valid": all(r["valid"] for r in results.values()),
        }
        (out / f"exp_g01_summary{tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(f"\nall results valid: {summary['all_valid']}; {summary['seconds']} s")
    return 0 if summary["all_valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
