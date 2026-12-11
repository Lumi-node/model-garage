#!/usr/bin/env python3
"""
Analyse exp_g01: read the result files in results/ (never typed numbers) and write
analysis.json, the one file the study's figures and tables are drawn from.

The share an arm reaches is its effect divided by the full swap's effect, on the same items.
Its interval is a paired bootstrap over items (the same resampled items for the arm and for
the full swap).

    python analyze.py [--out data/analysis.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
N_BOOT = 4000
STANDS_OUT_P = 0.05
MAIN_K = 36


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def load(label: str, arm: str, tag: str) -> dict | None:
    path = RESULTS / f"exp_g01_{label}_{arm}{tag}.json"
    return json.loads(path.read_text()) if path.exists() else None


def diffs(doc: dict) -> list[float]:
    base, treated = doc["arms"]["baseline"]["scores"], doc["arms"]["treatment"]["scores"]
    return [t - b for t, b in zip(treated, base, strict=True)]


def share(
    arm: list[float], full: list[float], index: list[int] | None = None, seed: int = 0
) -> dict:
    """Effect of the arm as a share of the full swap's effect, with a paired bootstrap interval."""
    index = list(range(len(arm))) if index is None else index
    a, f = np.asarray(arm)[index], np.asarray(full)[index]
    pick = np.random.default_rng(seed).integers(0, len(index), size=(N_BOOT, len(index)))
    boots = np.sort(a[pick].sum(axis=1) / f[pick].sum(axis=1))
    return {
        "share": float(a.mean() / f.mean()),
        "effect": float(a.mean()),
        "ci95": [float(boots[int(0.025 * N_BOOT)]), float(boots[int(0.975 * N_BOOT) - 1])],
    }


def source_index(doc: dict) -> dict[str, list[int]]:
    """Item positions of each source (items are stored source by source, in label order)."""
    out, start = {}, 0
    for label in doc["evidence"]["measurement_labels"]:
        n = doc["stats"]["groups"][label]["n_items"]
        out[label] = list(range(start, start + n))
        start += n
    assert start == doc["evidence"]["n_items"]
    return out


def stands_out(doc: dict) -> dict:
    """The rule fixed before the run: valid, one sign in every source, beyond the shams in each."""
    ev, groups = doc["evidence"], doc["stats"].get("groups", {})
    p_by_source = {g: v.get("p_vs_shams") for g, v in groups.items()}
    n_shams = doc["stats"]["pooled"].get("sham_effects", {}).get("n", 0)
    checks = {
        "valid": bool(doc["valid"]),
        "sham_control": bool(ev["sham_control"]),
        "readback": bool(ev["readback"]),
        "two_or_more_sources": len(groups) >= 2,
        "same_sign_in_every_source": bool(ev.get("measurements_agree")),
        "beyond_shams_in_every_source": bool(p_by_source)
        and all(p is not None and p <= STANDS_OUT_P for p in p_by_source.values()),
    }
    return {
        "holds": all(checks.values()),
        **checks,
        "p_vs_shams": doc["stats"]["pooled"].get("p_vs_shams"),
        "p_vs_shams_by_source": p_by_source,
        "n_shams": n_shams,
        "smallest_possible_p": 1 / (n_shams + 1) if n_shams else None,
        "threshold": STANDS_OUT_P,
    }


def spread(values: list[float]) -> dict:
    sd = (sum((x - mean(values)) ** 2 for x in values) / max(len(values) - 1, 1)) ** 0.5
    return {
        "random_draws": len(values),
        "random_mean": mean(values),
        "random_sd": sd,
        "random_min": min(values),
        "random_max": max(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tag", default="")
    parser.add_argument("--out", type=Path, help="default: results/analysis.json")
    args = parser.parse_args()
    tag = args.tag
    summary = json.loads((RESULTS / f"exp_g01_summary{tag}.json").read_text())
    arms = summary["arms"]
    n_heads_total = summary["n_layers"] * summary["n_heads"]
    head_sets = sorted(
        {int(n.split("_k")[1].split("_")[0]) for n in arms if n.startswith("rand_k")}
    )

    def measure(label: str) -> dict:
        """Everything about one measure, in shares of its own full swap where that is defined."""
        full = load(label, "full", tag)
        full_d = diffs(full)
        sources = source_index(full)
        full_stats = {"pooled": full["stats"]["pooled"], **full["stats"]["groups"]}
        defined = {k: not (v["ci95"][0] <= 0 <= v["ci95"][1]) for k, v in full_stats.items()}

        parts: dict[str, dict] = {}
        for name in arms:
            doc = load(label, name, tag)
            if doc is None:
                continue
            d = diffs(doc)
            row = share(d, full_d)
            row["effect_by_source"] = {g: mean(d[i] for i in idx) for g, idx in sources.items()}
            row["by_source"] = {
                g: row["effect_by_source"][g] / mean(full_d[i] for i in idx)
                for g, idx in sources.items()
            }
            row["valid"] = doc["valid"]
            row["p_vs_shams"] = doc["stats"]["pooled"].get("p_vs_shams")
            row["p_vs_shams_by_source"] = {
                g: v.get("p_vs_shams") for g, v in doc["stats"]["groups"].items()
            }
            row["n_parts"] = arms[name]
            base_mean = doc["arms"]["baseline"]["mean"]
            noise = [
                a["mean"] - base_mean for a in doc["arms"]["shams"] if a["edit"]["kind"] == "noise"
            ]
            if noise:
                row["noise_effects"] = noise
                row["noise_shares"] = [x / mean(full_d) for x in noise]
            parts[name] = row

        out = {
            "n_items": full["evidence"]["n_items"],
            "sources": list(sources),
            "base_mean": full["stats"]["pooled"]["baseline_mean"],
            "base_mean_by_source": {
                g: full["stats"]["groups"][g]["baseline_mean"] for g in sources
            },
            "fine_tune_mean": summary["fine_tune_itself"][label]["mean"],
            "fine_tune_mean_by_source": summary["fine_tune_itself"][label]["by_source"],
            "full_swap": {
                k: {
                    "effect": v["effect"],
                    "ci95": v["ci95"],
                    "p_permutation": v["p_permutation"],
                    "interval_excludes_zero": defined[k],
                }
                for k, v in full_stats.items()
            },
            "full_swap_reproduces_donor_within": summary["results"][f"{label}/full"][
                "full_swap_reproduces_donor_within"
            ],
            "parts": {n: parts[n] for n in parts if not n.startswith(("rand_k", "attn_L"))},
        }
        layers = sorted((n for n in parts if n.startswith("attn_L")), key=lambda n: int(n[6:]))
        out["layer_profile"] = [
            {
                "layer": int(n[6:]),
                "share": parts[n]["share"],
                "ci95": parts[n]["ci95"],
                "effect": parts[n]["effect"],
                "p_vs_other_layers": parts[n]["p_vs_shams"],
            }
            for n in layers
        ]
        curve, random_sets = {}, {}
        for k in head_sets:
            drawn = [parts[n]["share"] for n in parts if n.startswith(f"rand_k{k}_")]
            if not drawn:
                continue
            random_sets[str(k)] = drawn
            row = {"k": k, "fraction_of_heads": k / n_heads_total, **spread(drawn)}
            if "attn_all" in parts:
                row["if_spread_evenly"] = (k / n_heads_total) * parts["attn_all"]["share"]
            if f"top_k{k}" in parts:
                top = parts[f"top_k{k}"]
                row["most_changed"] = top["share"]
                row["most_changed_ci95"] = top["ci95"]
                row["most_changed_by_source"] = top["by_source"]
                row["most_changed_p_vs_random"] = top["p_vs_shams"]
                row["most_changed_p_by_source"] = top["p_vs_shams_by_source"]
                row["random_sets_above_most_changed"] = sum(1 for x in drawn if x >= top["share"])
            if f"bottom_k{k}" in parts:
                low = parts[f"bottom_k{k}"]
                row["least_changed"] = low["share"]
                row["least_changed_ci95"] = low["ci95"]
                row["least_changed_p_vs_random"] = low["p_vs_shams"]
                row["random_sets_below_least_changed"] = sum(1 for x in drawn if x <= low["share"])
            curve[str(k)] = row
        out["head_sets"] = curve
        out["random_sets"] = random_sets
        if all(n in parts for n in ("attn_all", "mlp_all", "ends")):
            out["additivity"] = {
                "attn_all": parts["attn_all"]["share"],
                "mlp_all": parts["mlp_all"]["share"],
                "ends": parts["ends"]["share"],
                "sum": parts["attn_all"]["share"]
                + parts["mlp_all"]["share"]
                + parts["ends"]["share"],
                "layers_all": parts.get("layers_all", {}).get("share"),
                "single_layers_sum": sum(r["share"] for r in out["layer_profile"]),
            }
        main_arm = load(label, f"top_k{MAIN_K}", tag)
        if main_arm is not None:
            out["rule"] = {"arm": f"top_k{MAIN_K}", **stands_out(main_arm)}
            recompile = main_arm["arms"]["treatment"].get("recompile")
            if recompile:
                out["rule"]["saved_and_reloaded_equal"] = recompile["equal"]
        return out

    behaviour, text = measure("behaviour"), measure("text")
    ranked = summary["head_change"]
    top = {(r["layer"], r["head"]) for r in ranked[:MAIN_K]}
    bottom = {(r["layer"], r["head"]) for r in ranked[-MAIN_K:]}
    results = summary["results"]
    analysis = {
        "study": "gpt2-imdb-head-swap",
        "donor": summary["donor"],
        "target": summary["target"],
        "donor_repo": summary["donor_repo"],
        "target_repo": summary["target_repo"],
        "donor_revision": summary["donor_revision"],
        "target_revision": summary["target_revision"],
        "n_layers": summary["n_layers"],
        "n_heads_per_layer": summary["n_heads"],
        "n_heads": n_heads_total,
        "items": {
            "sha256": summary["items_sha256"],
            "n_items": summary["n_items"],
            "sources": summary["item_sources"],
            "donor_continuations": summary["donor_continuations"],
        },
        # The primary measure, at the top level and in the first study's field names.
        "n_items": behaviour["n_items"],
        "sources": behaviour["sources"],
        "gap_nats_per_token": behaviour["full_swap"]["pooled"]["effect"],
        "gap_by_source": {g: behaviour["full_swap"][g]["effect"] for g in behaviour["sources"]},
        "full_swap_reproduces_donor_within": behaviour["full_swap_reproduces_donor_within"],
        "parts": behaviour["parts"],
        "layer_profile": behaviour["layer_profile"],
        "head_sets": behaviour["head_sets"],
        "random_sets": behaviour["random_sets"],
        "additivity": behaviour.get("additivity"),
        "rule": behaviour.get("rule"),
        "base_mean": behaviour["base_mean"],
        "fine_tune_mean": behaviour["fine_tune_mean"],
        "text": text,
        "head_change": [
            {
                **r,
                "rank": i + 1,
                "set": "most"
                if (r["layer"], r["head"]) in top
                else "least"
                if (r["layer"], r["head"]) in bottom
                else "",
            }
            for i, r in enumerate(ranked)
        ],
        "n_arms": len(arms),
        "n_results": len(results),
        "all_valid": all(r["valid"] for r in results.values()),
        "invalid": sorted(k for k, r in results.items() if not r["valid"]),
        "seconds": summary.get("seconds"),
        "versions": summary["versions"],
    }
    out = args.out or RESULTS / f"analysis{tag}.json"
    out.write_text(json.dumps(analysis, indent=2) + "\n")

    def pct(x: float) -> str:
        return f"{100 * x:.1f}%"

    print(f"written: {out.name}; {analysis['n_arms']} arms, all valid: {analysis['all_valid']}")
    for label, m in (("behaviour", behaviour), ("text", text)):
        full = m["full_swap"]
        print(
            f"\n{label}: base {m['base_mean']:.4f}, fine-tune {m['fine_tune_mean']:.4f}, full swap "
            f"{full['pooled']['effect']:+.4f} nats per token "
            f"(95% CI {full['pooled']['ci95'][0]:+.4f} to {full['pooled']['ci95'][1]:+.4f}); "
            f"reproduces the fine-tune within {m['full_swap_reproduces_donor_within']:.3g}"
        )
        for g in m["sources"]:
            print(
                f"  {g:16s} full swap {full[g]['effect']:+.4f} "
                f"(95% CI {full[g]['ci95'][0]:+.4f} to {full[g]['ci95'][1]:+.4f})"
            )
        for name, row in m["parts"].items():
            by = ", ".join(f"{g} {pct(v)}" for g, v in row["by_source"].items())
            p = f"  p vs shams {row['p_vs_shams']:.3g}" if row["p_vs_shams"] is not None else ""
            print(
                f"  {name:12s} {pct(row['share']):>7s} (95% CI {pct(row['ci95'][0])} to "
                f"{pct(row['ci95'][1])}; {by}){p}"
            )
        for k, row in m["head_sets"].items():
            line = (
                f"  {k:>3s} heads: random mean {pct(row['random_mean'])}, range "
                f"{pct(row['random_min'])} to {pct(row['random_max'])}"
            )
            if "most_changed" in row:
                line += (
                    f"; most changed {pct(row['most_changed'])} "
                    f"({row['random_sets_above_most_changed']} of {row['random_draws']} random "
                    f"sets at or above it)"
                )
            if "least_changed" in row:
                line += f"; least changed {pct(row['least_changed'])}"
            print(line)
        if "rule" in m:
            r = m["rule"]
            print(
                f"  rule on {r['arm']}: holds={r['holds']}  p by source "
                f"{r['p_vs_shams_by_source']} (smallest possible {r['smallest_possible_p']:.3g})"
            )


if __name__ == "__main__":
    main()
