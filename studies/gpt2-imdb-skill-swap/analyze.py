#!/usr/bin/env python3
"""
Analyse exp_k01: read the result files in results/ (never typed numbers), apply the rules
fixed in README.md before the run, and write analysis.json.

The share an arm reaches in a set of items is its effect divided by the full swap's effect
on the same items. Its interval is a paired bootstrap over items (the same resampled items
for the arm and for the full swap). Intervals and p-values quoted for an effect itself are
the harness's own, read from the result file.

    python analyze.py [--tag _trial] [--out results/analysis.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
N_BOOT = 4000
P_MAX = 0.05
KINDS = ("mlp_all", "attn_all", "ends")
LABELS = ("text", "behaviour")


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def diffs(doc: dict) -> np.ndarray:
    base, treated = (
        doc["arms"]["baseline"]["scores"],
        doc["arms"]["treatment"]["scores"],
    )
    return np.asarray(treated) - np.asarray(base)


def share(arm: np.ndarray, full: np.ndarray, index: list[int], seed: int = 0) -> dict:
    """Effect of the arm as a share of the full swap's effect, with a paired bootstrap interval."""
    a, f = arm[index], full[index]
    pick = np.random.default_rng(seed).integers(0, len(index), size=(N_BOOT, len(index)))
    boots = np.sort(a[pick].sum(axis=1) / f[pick].sum(axis=1))
    return {
        "share": float(a.mean() / f.mean()),
        "effect": float(a.mean()),
        "ci95": [
            float(boots[int(0.025 * N_BOOT)]),
            float(boots[int(0.975 * N_BOOT) - 1]),
        ],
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


def spread(values: list[float]) -> dict:
    sd = (sum((x - mean(values)) ** 2 for x in values) / max(len(values) - 1, 1)) ** 0.5
    return {
        "draws": len(values),
        "mean": mean(values),
        "sd": sd,
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tag", default="")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, help="default: <results>/analysis<tag>.json")
    args = parser.parse_args()
    tag, results_dir = args.tag, args.results

    def load(label: str, name: str) -> dict | None:
        path = results_dir / f"exp_k01_{label}_{name}{tag}.json"
        return json.loads(path.read_text()) if path.exists() else None

    summaries = {}
    for label in LABELS:
        path = results_dir / f"exp_k01_summary_{label}{tag}.json"
        if path.exists():
            summaries[label] = json.loads(path.read_text())
    first = next(iter(summaries.values()))
    roles = {s["name"]: s["role"] for s in first["item_sources"]}
    skill_sources = [s for s, role in roles.items() if role == "skill"]
    main_k, sizes, n_neurons = (
        first["main_set"],
        first["neuron_sets"],
        first["n_neurons"],
    )
    top_main = f"ntop_k{main_k}"

    def measure(label: str) -> dict:
        summary = summaries[label]
        names = list(summary["results"])
        full = load(label, "full")
        full_d = diffs(full)
        sources = source_index(full)
        groups = full["stats"]["groups"]
        full_swap = {
            g: {
                "n_items": groups[g]["n_items"],
                "base_mean": groups[g]["baseline_mean"],
                "fine_tune_mean": groups[g]["treatment_mean"],
                "effect": groups[g]["effect"],
                "ci95": groups[g]["ci95"],
                "p_permutation": groups[g]["p_permutation"],
                "role": roles[g],
            }
            for g in sources
        }
        # Rule 0: the sources in which the fine-tune is measurably better than its base.
        better = [
            g
            for g in skill_sources
            if g in full_swap
            and full_swap[g]["ci95"][0] > 0
            and full_swap[g]["p_permutation"] <= P_MAX
        ]
        # Shares are pooled over the skill sources only: a pool that mixes sources where the
        # fine-tune is better with one where it is worse has no meaning as "100%".
        pool = [i for g in skill_sources for i in sources.get(g, [])]

        rows: dict[str, dict] = {}
        for name in names:
            doc = load(label, name)
            if doc is None:
                continue
            d = diffs(doc)
            row = share(d, full_d, pool)
            row["by_source"] = {g: share(d, full_d, idx) for g, idx in sources.items()}
            row["valid"] = doc["valid"]
            row["failed_checks"] = doc["checks"]["failed"]
            row["n_parts"] = summary["arms"][summary["results"][name]["arm"]]
            row["n_shams"] = doc["stats"]["pooled"].get("sham_effects", {}).get("n", 0)
            row["harness"] = {
                g: {
                    "effect": v["effect"],
                    "ci95": v["ci95"],
                    "p_permutation": v["p_permutation"],
                    "p_vs_shams": v.get("p_vs_shams"),
                    "sham_effects": v.get("sham_effects"),
                }
                for g, v in doc["stats"]["groups"].items()
            }
            recompile = doc["arms"]["treatment"].get("recompile")
            if recompile:
                row["saved_and_reloaded_equal"] = recompile["equal"]
            rows[name] = row

        def beyond_shams(
            name: str,
            in_sources: list[str],
            need_interval: bool,
            need_positive: bool = True,
        ) -> dict:
            """One rule: valid, positive in every source given, and beyond every sham there.

            "Beyond" is the harness's two-sided comparison: no sham moved the score by as
            much, in either direction.
            """
            row = rows[name]
            per = {}
            for g in in_sources:
                h = row["harness"][g]
                per[g] = {
                    "effect": h["effect"],
                    "share": row["by_source"][g]["share"],
                    "positive": h["effect"] > 0,
                    "interval_above_zero": h["ci95"][0] > 0,
                    "p_vs_shams": h["p_vs_shams"],
                    "beyond_all_shams": h["p_vs_shams"] is not None and h["p_vs_shams"] <= P_MAX,
                    "sham_min": (h["sham_effects"] or {}).get("min"),
                    "sham_max": (h["sham_effects"] or {}).get("max"),
                    "sham_mean": (h["sham_effects"] or {}).get("mean"),
                }
            checks = {
                "valid": bool(row["valid"]),
                "two_or_more_sources": len(in_sources) >= 2,
                "beyond_all_shams_in_every_source": all(
                    p["beyond_all_shams"] for p in per.values()
                ),
            }
            if need_positive:
                checks["positive_in_every_source"] = all(p["positive"] for p in per.values())
            if need_interval:
                checks["interval_above_zero_in_every_source"] = all(
                    p["interval_above_zero"] for p in per.values()
                )
            n_shams = row["n_shams"]
            return {
                "arm": name,
                "holds": all(checks.values()),
                **checks,
                "sources": in_sources,
                "n_shams": n_shams,
                "smallest_possible_p": 1 / (n_shams + 1) if n_shams else None,
                "threshold": P_MAX,
                "by_source": per,
            }

        out = {
            "n_items": full["evidence"]["n_items"],
            "sources": list(sources),
            "full_swap": full_swap,
            "full_swap_reproduces_donor_within": summary["results"]["full"][
                "full_swap_reproduces_donor_within"
            ],
            "sources_where_fine_tune_is_better": better,
            "shares_pooled_over": skill_sources,
            "parts": {
                n: rows[n]
                for n in rows
                if not n.startswith(("nrand_", "nmatch_", "mlp_L"))
                and not n.endswith("_vs_matched")
            },
            "layer_profile": [
                {
                    "layer": int(n[5:]),
                    "share": rows[n]["share"],
                    "ci95": rows[n]["ci95"],
                    "by_source": {g: v["share"] for g, v in rows[n]["by_source"].items()},
                    "p_vs_other_layers": {
                        g: v["p_vs_shams"] for g, v in rows[n]["harness"].items()
                    },
                }
                for n in sorted(
                    (n for n in rows if n.startswith("mlp_L")), key=lambda n: int(n[5:])
                )
            ],
        }

        def set_shares(prefix: str) -> tuple[list[float], dict[str, list[float]]]:
            drawn = [n for n in rows if n.startswith(prefix)]
            return (
                [rows[n]["share"] for n in drawn],
                {g: [rows[n]["by_source"][g]["share"] for n in drawn] for g in sources},
            )

        neuron_sets = {}
        for k in sizes:
            pooled, by = set_shares(f"nrand_k{k}_")
            if not pooled:
                continue
            row = {
                "k": k,
                "fraction_of_neurons": k / n_neurons,
                "random": spread(pooled),
                "random_shares": pooled,
                "random_by_source": {g: spread(v) for g, v in by.items()},
            }
            if "nall" in rows:
                row["if_spread_evenly"] = (k / n_neurons) * rows["nall"]["share"]
            if f"ntop_k{k}" in rows:
                top = rows[f"ntop_k{k}"]
                row["most_changed"] = {
                    "share": top["share"],
                    "ci95": top["ci95"],
                    "by_source": {g: v["share"] for g, v in top["by_source"].items()},
                    "p_vs_shams_by_source": {g: v["p_vs_shams"] for g, v in top["harness"].items()},
                    "random_sets_at_or_above": sum(1 for x in pooled if x >= top["share"]),
                    "random_sets_at_or_above_by_source": {
                        g: sum(1 for x in by[g] if x >= top["by_source"][g]["share"])
                        for g in sources
                    },
                }
            if f"nbottom_k{k}" in rows:
                low = rows[f"nbottom_k{k}"]
                row["least_changed"] = {
                    "share": low["share"],
                    "ci95": low["ci95"],
                    "by_source": {g: v["share"] for g, v in low["by_source"].items()},
                    "random_sets_at_or_below": sum(1 for x in pooled if x <= low["share"]),
                }
            neuron_sets[str(k)] = row
        out["neuron_sets"] = neuron_sets

        pooled, by = set_shares(f"nmatch_k{main_k}_")
        if pooled and top_main in rows:
            top = rows[top_main]
            versus = rows.get(f"{top_main}_vs_matched")
            out["layer_matched"] = {
                "k": main_k,
                "matched": spread(pooled),
                "matched_shares": pooled,
                "matched_by_source": {g: spread(v) for g, v in by.items()},
                "most_changed": top["share"],
                "matched_sets_at_or_above": sum(1 for x in pooled if x >= top["share"]),
                "matched_sets_at_or_above_by_source": {
                    g: sum(1 for x in by[g] if x >= top["by_source"][g]["share"]) for g in sources
                },
                "p_vs_matched_by_source": (
                    {g: v["p_vs_shams"] for g, v in versus["harness"].items()} if versus else None
                ),
            }

        if all(n in rows for n in KINDS):
            out["additivity"] = {
                **{n: rows[n]["share"] for n in KINDS},
                "sum": sum(rows[n]["share"] for n in KINDS),
                "layers_all": rows.get("layers_all", {}).get("share"),
                "single_mlp_layers_sum": sum(r["share"] for r in out["layer_profile"]),
            }

        rules: dict[str, dict] = {}
        if label == "text":
            rules["rule_0_skill_exists"] = {
                "holds": len(better) >= 2,
                "sources": better,
                "needed": 2,
                "by_source": {g: full_swap[g] for g in skill_sources if g in full_swap},
            }
            for kind in KINDS:
                if kind in rows and rows[kind]["n_shams"]:
                    rules[f"rule_1_{kind}"] = beyond_shams(kind, better, need_interval=True)
            if top_main in rows and rows[top_main]["n_shams"]:
                rules["rule_2_most_changed_neurons"] = beyond_shams(
                    top_main, better, need_interval=False
                )
        elif top_main in rows and rows[top_main]["n_shams"]:
            # Rule 3 asks for one sign in every source, not for a positive one.
            rule = beyond_shams(top_main, list(sources), need_interval=False, need_positive=False)
            effects = [p["effect"] for p in rule["by_source"].values()]
            rule["same_sign_in_every_source"] = all(e > 0 for e in effects) or all(
                e < 0 for e in effects
            )
            rule["holds"] = rule["holds"] and rule["same_sign_in_every_source"]
            rules["rule_3_most_changed_neurons_behaviour"] = rule
        out["rules"] = rules
        return out

    measures = {label: measure(label) for label in summaries}
    analysis = {
        "study": "gpt2-imdb-skill-swap",
        "donor": first["donor"],
        "target": first["target"],
        "donor_repo": first["donor_repo"],
        "target_repo": first["target_repo"],
        "donor_revision": first["donor_revision"],
        "target_revision": first["target_revision"],
        "donor_weights": first["donor_weights"],
        "target_weights": first["target_weights"],
        "n_layers": first["n_layers"],
        "mlp_width": first["mlp_width"],
        "n_neurons": n_neurons,
        "main_set": main_k,
        "main_set_neurons_per_layer": first["main_set_neurons_per_layer"],
        "main_set_share_of_squared_change": first["main_set_share_of_squared_change"],
        "items": {
            "sha256": first["items_sha256"],
            "n_items": first["n_items"],
            "sources": first["item_sources"],
        },
        "skill_sources": skill_sources,
        "control_sources": [s for s, role in roles.items() if role != "skill"],
        **measures,
        "n_arms": len(first["arms"]),
        "n_results": {label: len(s["results"]) for label, s in summaries.items()},
        "all_valid": all(s["all_valid"] for s in summaries.values()),
        "invalid": sorted(
            f"{label}/{k}"
            for label, s in summaries.items()
            for k, r in s["results"].items()
            if not r["valid"]
        ),
        "seconds": {label: s.get("seconds") for label, s in summaries.items()},
        "threads": first.get("threads"),
        "donor_continuations": (summaries.get("behaviour") or {}).get("donor_continuations"),
        "versions": first["versions"],
    }
    out = args.out or results_dir / f"analysis{tag}.json"
    out.write_text(json.dumps(analysis, indent=2) + "\n")

    def pct(x: float | None) -> str:
        return "n/a" if x is None else f"{100 * x:.1f}%"

    print(f"written: {out.name}; {analysis['n_arms']} arms, all valid: {analysis['all_valid']}")
    for label, m in measures.items():
        print(f"\n== {label} ({m['n_items']} items)")
        for g, f in m["full_swap"].items():
            print(
                f"  {g:16s} [{f['role']:7s}] fine-tune minus base {f['effect']:+.4f} "
                f"(95% CI {f['ci95'][0]:+.4f} to {f['ci95'][1]:+.4f}, p {f['p_permutation']:.3g})"
            )
        print(f"  fine-tune better in: {m['sources_where_fine_tune_is_better']}")
        for name, row in m["parts"].items():
            by = ", ".join(f"{g} {pct(v['share'])}" for g, v in row["by_source"].items())
            print(
                f"  {name:14s} {pct(row['share']):>7s} (95% CI {pct(row['ci95'][0])} to "
                f"{pct(row['ci95'][1])}; {by}) valid={row['valid']}"
            )
        for k, row in m["neuron_sets"].items():
            line = (
                f"  {k:>5s} neurons: random mean {pct(row['random']['mean'])}, range "
                f"{pct(row['random']['min'])} to {pct(row['random']['max'])}"
            )
            if "most_changed" in row:
                t = row["most_changed"]
                line += (
                    f"; most changed {pct(t['share'])} ({t['random_sets_at_or_above']} of "
                    f"{row['random']['draws']} random sets at or above it)"
                )
            if "least_changed" in row:
                line += f"; least changed {pct(row['least_changed']['share'])}"
            print(line)
        if "layer_matched" in m:
            lm = m["layer_matched"]
            print(
                f"  layer-matched sets: mean {pct(lm['matched']['mean'])}, range "
                f"{pct(lm['matched']['min'])} to {pct(lm['matched']['max'])}; "
                f"{lm['matched_sets_at_or_above']} of {lm['matched']['draws']} at or above the "
                f"most-changed set; by source {lm['matched_sets_at_or_above_by_source']}"
            )
        for name, rule in m["rules"].items():
            detail = ""
            if "by_source" in rule and name != "rule_0_skill_exists":
                detail = "  " + ", ".join(
                    f"{g}: {pct(p['share'])} p={p['p_vs_shams']}"
                    for g, p in rule["by_source"].items()
                )
            print(f"  {name}: holds={rule['holds']}{detail}")


if __name__ == "__main__":
    main()
