"""
Run one surgery experiment with every arm it needs to mean something.

For one treatment edit the runner scores, on the same items:

``baseline``   the untouched model, twice, which measures the scorer's own noise;
``identity``   the treatment's parts written back into themselves: nothing may change;
``treatment``  the edit, read back before and after scoring;
``shams``      control edits (see :mod:`model_garage.surgery.shams`).

Around every arm it checks that the edit is in the model that was scored, that the
edited module ran during scoring, that no other weight tensor changed, and that the
model is back to its original state afterwards. The result carries those checks, the
paired statistics, and an ``evidence`` block that says plainly which arms the result has.

Two things make a run invalid even when every arm ran cleanly. A treatment that wrote
the values that were already there is not a treatment. And a sham that changed nothing
is not a control: it is left out of the sham statistics and counted separately.

The runner performs one run. The edits it is built for are deterministic, so
``evidence.seeds`` is 1. Item folds are reported as a consistency check and are not
counted as seeds.
"""

from __future__ import annotations

import json
import math
import platform
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn

from model_garage.surgery import stats
from model_garage.surgery.checks import (
    Probe,
    changed_params,
    checksum,
    make_probe,
    max_abs_diff,
    model_device,
    model_dtype,
    recompile_check,
    run_probe,
    state_checksums,
    state_id,
)
from model_garage.surgery.edits import Edit, IdentityEdit

SCHEMA = "model-garage.surgery.result/1"


class SurgeryIntegrityError(RuntimeError):
    """The model was not back to its original state after an arm. Nothing after it is valid."""


@dataclass
class ArmResult:
    """One arm of an experiment: its scores and the checks made around it."""

    name: str
    role: str
    scores: torch.Tensor
    seconds: float
    edit: dict | None = None
    receipt: dict | None = None
    readback_after_apply: dict | None = None
    readback_after_scoring: dict | None = None
    module_calls: dict[str, int] | None = None
    probe_max_abs_diff: float | None = None
    undeclared_changes: list[str] | None = None
    recompile: dict | None = None

    @property
    def readback_ok(self) -> bool:
        return bool(
            self.readback_after_apply
            and self.readback_after_apply["ok"]
            and self.readback_after_scoring
            and self.readback_after_scoring["ok"]
        )

    @property
    def modules_ran(self) -> bool:
        return bool(self.module_calls) and all(n > 0 for n in self.module_calls.values())

    @property
    def clean(self) -> bool:
        """The edit was in the scored model, its module ran, and nothing else changed."""
        return self.readback_ok and self.modules_ran and not self.undeclared_changes

    @property
    def noop(self) -> bool:
        """The edit wrote the values that were already there."""
        return bool(self.receipt and self.receipt["noop"])

    def describe(self) -> dict:
        out: dict = {
            "name": self.name,
            "role": self.role,
            "mean": self.scores.mean().item(),
            "seconds": round(self.seconds, 3),
            "scores": self.scores.tolist(),
        }
        for key in (
            "edit",
            "receipt",
            "readback_after_apply",
            "readback_after_scoring",
            "module_calls",
            "probe_max_abs_diff",
            "undeclared_changes",
            "recompile",
        ):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        return out


def _clean_json(value):
    """Replace non-finite floats with None so the file is strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    return value


@dataclass
class ExperimentResult:
    """Everything one experiment produced. ``valid`` is False when a required check failed."""

    name: str
    part: str
    operation: str
    source: str
    target: str
    notes: str
    task: dict
    model: dict
    env: dict
    baseline: ArmResult
    identity: ArmResult | None
    treatment: ArmResult
    shams: list[ArmResult]
    noise_floor: float
    checks: dict
    evidence: dict
    stats: dict
    created: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def valid(self) -> bool:
        return bool(self.checks["valid"])

    def to_dict(self) -> dict:
        return _clean_json(
            {
                "schema": SCHEMA,
                "name": self.name,
                "created": self.created,
                "part": self.part,
                "operation": self.operation,
                "source": self.source,
                "target": self.target,
                "notes": self.notes,
                "valid": self.valid,
                "evidence": self.evidence,
                "checks": self.checks,
                "stats": self.stats,
                "noise_floor": self.noise_floor,
                "task": self.task,
                "model": self.model,
                "env": self.env,
                "arms": {
                    "baseline": self.baseline.describe(),
                    "identity": self.identity.describe() if self.identity else None,
                    "treatment": self.treatment.describe(),
                    "shams": [s.describe() for s in self.shams],
                },
            }
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n")
        return path

    def summary(self) -> str:
        pooled = self.stats["pooled"]
        idle = self.checks["shams_that_changed_nothing"]
        idle = f" ({idle} changed nothing and are not counted)" if idle else ""
        lines = [
            f"{self.name}: {self.operation} of {self.part}"
            + (f", {self.source} -> {self.target}" if self.source or self.target else ""),
            f"  valid: {self.valid}"
            + ("" if self.valid else f"  (failed: {', '.join(self.checks['failed'])})"),
            f"  items: {self.evidence['n_items']}, item folds: {self.evidence['item_folds']}, "
            f"shams: {len(self.shams)}{idle}",
            f"  baseline mean {pooled['baseline_mean']:.4f}, treatment mean "
            f"{pooled['treatment_mean']:.4f}",
            f"  effect {pooled['effect']:+.4f}  (95% CI {pooled['ci95'][0]:+.4f} to "
            f"{pooled['ci95'][1]:+.4f}, paired p = {pooled['p_permutation']:.4g})",
        ]
        if "sham_effects" in pooled:
            sham = pooled["sham_effects"]
            lines.append(
                f"  sham effects: mean {sham['mean']:+.4f}, range {sham['min']:+.4f} to "
                f"{sham['max']:+.4f}; treatment against shams p = {pooled['p_vs_shams']:.4g}"
            )
        if self.treatment.noop:
            lines.append(
                "  the treatment wrote the values that were already there: nothing was tested"
            )
        return "\n".join(lines)


class Experiment:
    """
    One model, one scoring task, and the arms to run on them.

    ``part`` and ``operation`` name what is being done, in the words the result file
    and any catalogue will use. ``verify_state="full"`` checksums every weight around
    every arm; ``"touched"`` only checks the weights an edit declares (faster on large
    models, and it cannot see an edit that changes a weight it did not declare).
    """

    def __init__(
        self,
        model: nn.Module,
        task,
        *,
        name: str,
        part: str,
        operation: str,
        source: str = "",
        target: str = "",
        notes: str = "",
        probe: Probe | None = None,
        verify_state: str = "full",
    ) -> None:
        if verify_state not in ("full", "touched"):
            raise ValueError("verify_state must be 'full' or 'touched'")
        self.model = model
        self.task = task
        self.name = name
        self.part = part
        self.operation = operation
        self.source = source
        self.target = target
        self.notes = notes
        self.probe = probe or make_probe(model)
        self.verify_state = verify_state

    # -- one arm ---------------------------------------------------------------------

    def _score(self) -> torch.Tensor:
        scores = self.task.score(self.model)
        scores = torch.as_tensor(scores, dtype=torch.float64).reshape(-1).cpu()
        if scores.numel() != self.task.n_items:
            raise ValueError(
                f"the task returned {scores.numel()} scores for {self.task.n_items} items"
            )
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("the task returned a score that is not a finite number")
        return scores

    def _run_arm(
        self,
        name: str,
        role: str,
        edit: Edit,
        pristine: dict,
        probe_reference: torch.Tensor,
        *,
        recompile: bool = False,
    ) -> ArmResult:
        model = self.model
        started = time.perf_counter()
        receipt = edit.apply(model)
        try:
            readback_first = edit.readback(model)
            probe_diff = max_abs_diff(probe_reference, run_probe(model, self.probe))
            calls = dict.fromkeys(edit.modules(), 0)
            handles = []
            for path in calls:
                module = model.get_submodule(path) if path else model

                def count(_module, _inputs, _output, _path=path):
                    calls[_path] += 1

                handles.append(module.register_forward_hook(count))
            try:
                scores = self._score()
            finally:
                for handle in handles:
                    handle.remove()
            readback_second = edit.readback(model)
            undeclared = None
            if self.verify_state == "full":
                touched = edit.touched_params()
                moved = changed_params(pristine, state_checksums(model))
                undeclared = [n for n in moved if n not in touched]
            recompiled = recompile_check(model, self.probe) if recompile else None
        finally:
            touched = edit.touched_params()
            edit.revert(model)
        self._assert_restored(pristine, touched, after=name)
        return ArmResult(
            name=name,
            role=role,
            scores=scores,
            seconds=time.perf_counter() - started,
            edit=edit.describe(),
            receipt=receipt.describe(),
            readback_after_apply=readback_first.describe(),
            readback_after_scoring=readback_second.describe(),
            module_calls=calls,
            probe_max_abs_diff=probe_diff,
            undeclared_changes=undeclared,
            recompile=recompiled,
        )

    def _assert_restored(self, pristine: dict, touched: set[str], *, after: str) -> None:
        if self.verify_state == "full":
            moved = changed_params(pristine, state_checksums(self.model))
        else:
            table = dict(self.model.named_parameters())
            moved = sorted(n for n in touched if checksum(table[n]) != pristine[n])
        if moved:
            raise SurgeryIntegrityError(
                f"after the '{after}' arm the model is not back to its original state; "
                f"changed: {moved[:8]}{' ...' if len(moved) > 8 else ''}"
            )

    # -- statistics ------------------------------------------------------------------

    @staticmethod
    def _folds(n_items: int, folds: int, seed: int) -> list[torch.Tensor]:
        if folds < 1:
            raise ValueError("folds must be at least 1")
        if n_items < 2 * folds:
            raise ValueError(f"{n_items} items cannot make {folds} folds of at least 2 items each")
        order = torch.randperm(n_items, generator=torch.Generator().manual_seed(seed))
        return [chunk.sort().values for chunk in torch.tensor_split(order, folds)]

    def _contrast(
        self,
        baseline: torch.Tensor,
        treated: torch.Tensor,
        shams: list[torch.Tensor],
        n_resamples: int,
    ) -> dict:
        diff = treated - baseline
        effect = diff.mean().item()
        out = {
            "n_items": diff.numel(),
            "baseline_mean": baseline.mean().item(),
            "treatment_mean": treated.mean().item(),
            "effect": effect,
            "ci95": list(stats.bootstrap_ci(diff, n_resamples=n_resamples)),
            "p_permutation": stats.paired_permutation_p(diff, n_resamples=n_resamples),
        }
        if getattr(self.task, "binary", False):
            out["mcnemar"] = stats.mcnemar_exact(baseline, treated)
        if shams:
            sham_effects = [(s - baseline).mean().item() for s in shams]
            out["sham_effects"] = stats.describe(sham_effects)
            out["sham_effect_values"] = sham_effects
            out["p_vs_shams"] = stats.empirical_p(effect, sham_effects)
            out["effect_minus_sham_mean"] = effect - out["sham_effects"]["mean"]
        return out

    # -- the whole experiment --------------------------------------------------------

    def run(
        self,
        treatment: Edit,
        *,
        shams: Sequence[Edit] = (),
        folds: int = 1,
        fold_seed: int = 0,
        recompile: bool = False,
        n_resamples: int = 10000,
        progress: Callable[[str], None] | None = None,
    ) -> ExperimentResult:
        """
        Run every arm and return the result.

        ``folds`` splits the items into that many disjoint sets and reports the effect
        on each, as a check that the effect is not carried by a few items. Folds are
        parts of one measurement and are not counted as seeds.
        """
        model = self.model
        was_training = model.training
        model.eval()
        try:
            return self._run(
                treatment,
                list(shams),
                folds,
                fold_seed,
                recompile,
                n_resamples,
                progress or (lambda _message: None),
            )
        finally:
            model.train(was_training)

    def _run(self, treatment, shams, folds, fold_seed, recompile, n_resamples, say):
        model = self.model
        fold_index = self._folds(self.task.n_items, folds, fold_seed)

        pristine = state_checksums(model)
        probe_reference = run_probe(model, self.probe)
        probe_noise = max_abs_diff(probe_reference, run_probe(model, self.probe))

        say("baseline")
        started = time.perf_counter()
        base_scores = self._score()
        base_seconds = time.perf_counter() - started
        repeat_scores = self._score()
        noise_floor = (base_scores - repeat_scores).abs().max().item()
        self._assert_restored(pristine, set(pristine), after="baseline")
        baseline = ArmResult("baseline", "baseline", base_scores, base_seconds)

        identity = None
        refs = treatment.target_refs()
        if refs:
            say("identity")
            identity = self._run_arm(
                "identity", "identity", IdentityEdit(refs), pristine, probe_reference
            )

        say("treatment")
        treated = self._run_arm(
            "treatment", "treatment", treatment, pristine, probe_reference, recompile=recompile
        )

        sham_arms = []
        for i, sham in enumerate(shams):
            say(f"sham {i + 1}/{len(shams)}")
            sham_arms.append(self._run_arm(f"sham_{i}", "sham", sham, pristine, probe_reference))

        self._assert_restored(pristine, set(pristine), after="last")

        # Checks. "required" ones decide whether the result is valid at all.
        identity_unchanged = None
        if identity is not None:
            identity_unchanged = bool(
                (identity.scores - base_scores).abs().max().item() <= noise_floor
                and identity.probe_max_abs_diff <= probe_noise
                and identity.clean
            )
        recompile_equal = treated.recompile["equal"] if treated.recompile else None
        no_undeclared = None
        if self.verify_state == "full":
            no_undeclared = not any(a.undeclared_changes for a in [treated, *sham_arms])
        # A sham that wrote the values already there is not a control.
        real_shams = [a for a in sham_arms if not a.noop]
        required = {
            "identity_unchanged": identity_unchanged,
            "treatment_changed_weights": not treated.noop,
            "treatment_readback": treated.readback_ok,
            "treatment_modules_ran": treated.modules_ran,
            "no_undeclared_changes": no_undeclared,
            "shams_readback": all(a.readback_ok and a.modules_ran for a in sham_arms)
            if sham_arms
            else None,
            "recompile_equal": recompile_equal,
        }
        failed = sorted(k for k, v in required.items() if v is False)
        checks = {
            **required,
            "baseline_repeatable": noise_floor == 0.0,
            "treatment_changed_outputs": treated.probe_max_abs_diff > probe_noise,
            "shams_that_changed_nothing": len(sham_arms) - len(real_shams),
            "state_restored": True,
            "failed": failed,
            "valid": not failed,
        }

        sham_scores = [a.scores for a in real_shams]
        fold_stats = []
        for index in fold_index:
            fold_stats.append(
                self._contrast(
                    base_scores[index],
                    treated.scores[index],
                    [s[index] for s in sham_scores],
                    n_resamples,
                )
            )
        pooled = self._contrast(base_scores, treated.scores, sham_scores, n_resamples)
        signs = {math.copysign(1.0, f["effect"]) if f["effect"] != 0 else 0.0 for f in fold_stats}
        statistics = {
            "pooled": pooled,
            "folds": fold_stats,
            "fold_sign_consistent": len(signs) == 1 and 0.0 not in signs,
        }

        evidence = {
            "n_items": self.task.n_items,
            "seeds": 1,
            "replication": (
                "one run of a deterministic edit; the item folds are a consistency check "
                "and are not counted as seeds"
            ),
            "item_folds": folds,
            "fold_sign_consistent": statistics["fold_sign_consistent"],
            "deterministic": noise_floor == 0.0,
            "baseline": True,
            "sham_control": bool(real_shams) and required["shams_readback"] is True,
            "readback": treated.readback_ok and treated.modules_ran and not treated.noop,
            "identity": identity_unchanged is True,
            "recompile": recompile_equal,
            "trained": False,
        }

        params = dict(model.named_parameters())
        import transformers

        return ExperimentResult(
            name=self.name,
            part=self.part,
            operation=self.operation,
            source=self.source,
            target=self.target,
            notes=self.notes,
            task=self.task.describe()
            if hasattr(self.task, "describe")
            else {"name": self.task.name, "n_items": self.task.n_items},
            model={
                "class": type(model).__name__,
                "n_parameters": sum(p.numel() for p in params.values()),
                "state_id": state_id(pristine),
                "dtype": str(model_dtype(model)),
                "device": str(model_device(model)),
            },
            env={
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "verify_state": self.verify_state,
                "fold_seed": fold_seed,
                "n_resamples": n_resamples,
            },
            baseline=baseline,
            identity=identity,
            treatment=treated,
            shams=sham_arms,
            noise_floor=noise_floor,
            checks=checks,
            evidence=evidence,
            stats=statistics,
        )
