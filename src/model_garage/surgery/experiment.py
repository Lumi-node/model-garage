"""
Run surgery experiments with every arm they need to mean something.

For a treatment edit the runner scores, on the same items:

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

One run of a deterministic edit is one seed (``evidence.seeds`` is 1) and item folds
are not seeds. What does count as a repeat is a second *independent measurement*:
items from another source. A task can label each item with its source (``groups``);
the result then reports every source on its own and counts them in
``evidence.independent_measurements``.

:meth:`Experiment.run` does one treatment. :meth:`Experiment.open` gives a
:class:`Session` for many: the baseline is scored once, every edit is scored once under
a name, and any number of results are assembled from those arms (so one arm can be the
treatment of one result and a sham of another). A session can keep its arms in a
directory and pick them up again after an interruption.
"""

from __future__ import annotations

import hashlib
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
    DIGEST_METHOD,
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
    weights_digest,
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
    resumed: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> ArmResult:
        """Rebuild an arm from what :meth:`describe` wrote (used when a session resumes)."""
        return cls(
            name=data["name"],
            role=data["role"],
            scores=torch.tensor(data["scores"], dtype=torch.float64),
            seconds=float(data["seconds"]),
            edit=data.get("edit"),
            receipt=data.get("receipt"),
            readback_after_apply=data.get("readback_after_apply"),
            readback_after_scoring=data.get("readback_after_scoring"),
            module_calls=data.get("module_calls"),
            probe_max_abs_diff=data.get("probe_max_abs_diff"),
            undeclared_changes=data.get("undeclared_changes"),
            recompile=data.get("recompile"),
            resumed=True,
        )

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
        if self.resumed:
            out["resumed"] = True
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

    def to_dict(self, *, scores: str = "all") -> dict:
        """
        The result as plain data. ``scores="compact"`` leaves out the per-item scores of
        the sham and identity arms (their means and checks stay): in a session those
        arms are shared by many results and are kept once, in the session's arm files.
        """
        if scores not in ("all", "compact"):
            raise ValueError("scores must be 'all' or 'compact'")

        def side(arm: ArmResult | None) -> dict | None:
            if arm is None:
                return None
            data = arm.describe()
            if scores == "compact":
                data.pop("scores")
            return data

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
                    "identity": side(self.identity),
                    "treatment": self.treatment.describe(),
                    "shams": [side(s) for s in self.shams],
                },
                "scores_kept": scores,
            }
        )

    def save(self, path: str | Path, *, scores: str = "all") -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict(scores=scores)
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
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
        for label, group in self.stats.get("groups", {}).items():
            against = (
                f", against shams p = {group['p_vs_shams']:.4g}" if "p_vs_shams" in group else ""
            )
            lines.append(
                f"  {label} ({group['n_items']} items): effect {group['effect']:+.4f} "
                f"(95% CI {group['ci95'][0]:+.4f} to {group['ci95'][1]:+.4f}, paired p = "
                f"{group['p_permutation']:.4g}){against}"
            )
        if self.treatment.noop:
            lines.append(
                "  the treatment wrote the values that were already there: nothing was tested"
            )
        return "\n".join(lines)


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def _harness_version() -> str:
    from model_garage import __version__

    return __version__


def _digest(values) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:16]


class Session:
    """
    A model and a task with the baseline already scored, on which edits are run one at a
    time and remembered by name.

    Use it as a context manager (``with experiment.open() as session:``). Each
    :meth:`arm` is scored once; :meth:`result` assembles a result from named arms, so
    an arm can serve as the treatment of one result and as a sham of another without
    being scored twice.

    With ``checkpoint_dir`` every finished arm is written to that directory at once,
    and a later session over the same model, task and edit picks it up instead of
    scoring it again. An arm is only reused when the baseline scores, the model's
    weights and the task are identical to the ones it was scored against.
    """

    def __init__(
        self,
        experiment: Experiment,
        *,
        checkpoint_dir: str | Path | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.experiment = experiment
        self.model = experiment.model
        self.task = experiment.task
        self.probe = experiment.probe
        self.verify_state = experiment.verify_state
        self.say = progress or (lambda _message: None)
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.arms: dict[str, ArmResult] = {}
        self.identity_arm: ArmResult | None = None
        self._was_training = self.model.training
        self._open = False

    # -- lifecycle -------------------------------------------------------------------

    def __enter__(self) -> Session:
        model = self.model
        model.eval()
        try:
            self.pristine = state_checksums(model)
            pristine_digest = weights_digest(model)
            self.probe_reference = run_probe(model, self.probe)
            self.probe_noise = max_abs_diff(self.probe_reference, run_probe(model, self.probe))
            self.say("baseline")
            started = time.perf_counter()
            base_scores = self._score()
            seconds = time.perf_counter() - started
            repeat_scores = self._score()
            self.noise_floor = (base_scores - repeat_scores).abs().max().item()
            self._assert_restored(set(self.pristine), after="baseline")
            self.baseline = ArmResult("baseline", "baseline", base_scores, seconds)
            self._context = {
                "baseline": _digest(base_scores.tolist()),
                "state_id": pristine_digest,
                "task": self.task.fingerprint() if hasattr(self.task, "fingerprint") else "",
                "verify_state": self.verify_state,
            }
        except BaseException:
            model.train(self._was_training)
            raise
        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._open = True
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._open = False
        try:
            if exc_type is None:
                self._assert_restored(set(self.pristine), after="last")
        finally:
            self.model.train(self._was_training)

    # -- scoring ---------------------------------------------------------------------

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

    def _assert_restored(self, touched: set[str], *, after: str) -> None:
        if self.verify_state == "full":
            moved = changed_params(self.pristine, state_checksums(self.model))
        else:
            table = dict(self.model.named_parameters())
            moved = sorted(n for n in touched if checksum(table[n]) != self.pristine[n])
        if moved:
            raise SurgeryIntegrityError(
                f"after the '{after}' arm the model is not back to its original state; "
                f"changed: {moved[:8]}{' ...' if len(moved) > 8 else ''}"
            )

    def _checkpoint_path(self, name: str) -> Path | None:
        if self.checkpoint_dir is None:
            return None
        return self.checkpoint_dir / f"arm_{_safe(name)}.json"

    def _load(self, name: str, signature: dict) -> ArmResult | None:
        path = self._checkpoint_path(name)
        if path is None or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text())
        except ValueError:
            return None
        if data.get("context") != self._context or data.get("signature") != signature:
            return None
        return ArmResult.from_dict(data["arm"])

    def _save(self, name: str, signature: dict, arm: ArmResult) -> None:
        path = self._checkpoint_path(name)
        if path is None:
            return
        payload = {"context": self._context, "signature": signature, "arm": arm.describe()}
        scratch = path.with_suffix(".json.tmp")
        scratch.write_text(json.dumps(_clean_json(payload), allow_nan=False))
        scratch.replace(path)  # a finished file or none: never a half-written one

    def arm(
        self,
        name: str,
        edit: Edit,
        *,
        role: str = "arm",
        recompile: bool = False,
        reload_device: str | torch.device | None = None,
    ) -> ArmResult:
        """
        Apply ``edit``, score the model, revert, and remember the arm under ``name``.

        Asking again for a name already scored in this session returns the same arm.
        ``recompile`` also saves the edited model, loads it again and compares
        (``reload_device`` loads that copy elsewhere, for a model that does not fit
        twice on one device).
        """
        if not self._open:
            raise RuntimeError("the session is not open; use it in a with block")
        if name in self.arms:
            return self.arms[name]
        signature = {"edit": edit.describe(), "recompile": bool(recompile)}
        arm = self._load(name, signature)
        if arm is None:
            self.say(name)
            arm = self._run_arm(name, role, edit, recompile, reload_device)
            self._save(name, signature, arm)
        else:
            self.say(f"{name} (from checkpoint)")
        self.arms[name] = arm
        return arm

    def identity(self, refs) -> ArmResult | None:
        """Write the given parts back into themselves and score: nothing may change."""
        refs = list(refs)
        if not refs:
            return None
        self.identity_arm = self.arm("identity", IdentityEdit(refs), role="identity")
        return self.identity_arm

    def _run_arm(self, name, role, edit, recompile, reload_device) -> ArmResult:
        model = self.model
        started = time.perf_counter()
        receipt = edit.apply(model)
        try:
            readback_first = edit.readback(model)
            probe_diff = max_abs_diff(self.probe_reference, run_probe(model, self.probe))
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
                moved = changed_params(self.pristine, state_checksums(model))
                undeclared = [n for n in moved if n not in touched]
            recompiled = None
            if recompile:
                recompiled = recompile_check(model, self.probe, reload_device=reload_device)
        finally:
            touched = edit.touched_params()
            edit.revert(model)
        self._assert_restored(touched, after=name)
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

    # -- statistics ------------------------------------------------------------------

    @staticmethod
    def _folds(n_items: int, folds: int, seed: int) -> list[torch.Tensor]:
        if folds < 1:
            raise ValueError("folds must be at least 1")
        if n_items < 2 * folds:
            raise ValueError(f"{n_items} items cannot make {folds} folds of at least 2 items each")
        order = torch.randperm(n_items, generator=torch.Generator().manual_seed(seed))
        return [chunk.sort().values for chunk in torch.tensor_split(order, folds)]

    def _contrast(self, baseline, treated, shams, n_resamples) -> dict:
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

    def _group_index(self) -> dict[str, torch.Tensor]:
        labels = getattr(self.task, "groups", None)
        if labels is None:
            return {}
        labels = [str(label) for label in labels]
        if len(labels) != self.task.n_items:
            raise ValueError(
                f"the task has {self.task.n_items} items and {len(labels)} group labels"
            )
        index: dict[str, list[int]] = {}
        for i, label in enumerate(labels):
            index.setdefault(label, []).append(i)
        return {label: torch.tensor(rows) for label, rows in index.items()}

    # -- results ---------------------------------------------------------------------

    def result(
        self,
        treatment: str,
        *,
        shams: Sequence[str] = (),
        name: str | None = None,
        part: str | None = None,
        operation: str | None = None,
        source: str | None = None,
        target: str | None = None,
        notes: str | None = None,
        folds: int = 1,
        fold_seed: int = 0,
        n_resamples: int = 10000,
    ) -> ExperimentResult:
        """Assemble a result from arms already scored: one treatment and its shams, by name."""
        exp = self.experiment
        missing = [n for n in [treatment, *shams] if n not in self.arms]
        if missing:
            raise KeyError(f"these arms have not been scored in this session: {missing}")
        if treatment in shams:
            raise ValueError("the treatment cannot also be one of its own shams")
        treated = self.arms[treatment]
        sham_arms = [self.arms[n] for n in shams]
        identity = self.identity_arm
        base_scores = self.baseline.scores
        fold_index = self._folds(self.task.n_items, folds, fold_seed)

        # Checks. "required" ones decide whether the result is valid at all.
        identity_unchanged = None
        if identity is not None:
            identity_unchanged = bool(
                (identity.scores - base_scores).abs().max().item() <= self.noise_floor
                and identity.probe_max_abs_diff <= self.probe_noise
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
            "baseline_repeatable": self.noise_floor == 0.0,
            "treatment_changed_outputs": treated.probe_max_abs_diff > self.probe_noise,
            "shams_that_changed_nothing": len(sham_arms) - len(real_shams),
            "state_restored": True,
            "failed": failed,
            "valid": not failed,
        }

        sham_scores = [a.scores for a in real_shams]

        def contrast(index: torch.Tensor | None) -> dict:
            if index is None:
                return self._contrast(base_scores, treated.scores, sham_scores, n_resamples)
            return self._contrast(
                base_scores[index],
                treated.scores[index],
                [s[index] for s in sham_scores],
                n_resamples,
            )

        def same_sign(effects: list[float]) -> bool:
            signs = {math.copysign(1.0, e) if e != 0 else 0.0 for e in effects}
            return len(signs) == 1 and 0.0 not in signs

        fold_stats = [contrast(index) for index in fold_index]
        statistics = {
            "pooled": contrast(None),
            "folds": fold_stats,
            "fold_sign_consistent": same_sign([f["effect"] for f in fold_stats]),
        }
        groups = self._group_index()
        if groups:
            statistics["groups"] = {label: contrast(index) for label, index in groups.items()}
        group_effects = [g["effect"] for g in statistics.get("groups", {}).values()]

        evidence = {
            "n_items": self.task.n_items,
            "seeds": 1,
            "replication": (
                "one run of a deterministic edit; the item folds are a consistency check "
                "and are not counted as seeds"
                + (
                    f"; scored on {len(groups)} separate item sources, reported one by one"
                    if len(groups) > 1
                    else ""
                )
            ),
            "item_folds": folds,
            "fold_sign_consistent": statistics["fold_sign_consistent"],
            "independent_measurements": max(1, len(groups)),
            "measurement_labels": list(groups) if groups else None,
            "measurements_agree": same_sign(group_effects) if len(groups) > 1 else None,
            "deterministic": self.noise_floor == 0.0,
            "baseline": True,
            "sham_control": bool(real_shams) and required["shams_readback"] is True,
            "readback": treated.readback_ok and treated.modules_ran and not treated.noop,
            "identity": identity_unchanged is True,
            "recompile": recompile_equal,
            "trained": False,
        }

        import transformers

        model = self.model
        params = dict(model.named_parameters())
        return ExperimentResult(
            name=exp.name if name is None else name,
            part=exp.part if part is None else part,
            operation=exp.operation if operation is None else operation,
            source=exp.source if source is None else source,
            target=exp.target if target is None else target,
            notes=exp.notes if notes is None else notes,
            task=self.task.describe()
            if hasattr(self.task, "describe")
            else {"name": self.task.name, "n_items": self.task.n_items},
            model={
                "class": type(model).__name__,
                "n_parameters": sum(p.numel() for p in params.values()),
                "state_id": self._context["state_id"],
                "state_id_method": DIGEST_METHOD,
                "dtype": str(model_dtype(model)),
                "device": str(model_device(model)),
            },
            env={
                "model_garage": _harness_version(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "torch_threads": torch.get_num_threads(),
                "verify_state": self.verify_state,
                "fold_seed": fold_seed,
                "n_resamples": n_resamples,
            },
            baseline=self.baseline,
            identity=identity,
            treatment=treated,
            shams=sham_arms,
            noise_floor=self.noise_floor,
            checks=checks,
            evidence=evidence,
            stats=statistics,
        )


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

    _folds = staticmethod(Session._folds)

    def open(
        self,
        *,
        checkpoint_dir: str | Path | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> Session:
        """A session for running many edits against one baseline (use it in a with block)."""
        return Session(self, checkpoint_dir=checkpoint_dir, progress=progress)

    def run(
        self,
        treatment: Edit,
        *,
        shams: Sequence[Edit] = (),
        folds: int = 1,
        fold_seed: int = 0,
        recompile: bool = False,
        reload_device: str | torch.device | None = None,
        n_resamples: int = 10000,
        progress: Callable[[str], None] | None = None,
    ) -> ExperimentResult:
        """
        Run one treatment with its shams and return the result.

        ``folds`` splits the items into that many disjoint sets and reports the effect
        on each, as a check that the effect is not carried by a few items. Folds are
        parts of one measurement and are not counted as seeds.
        """
        Session._folds(self.task.n_items, folds, fold_seed)  # fail before any scoring
        with self.open(progress=progress) as session:
            session.identity(treatment.target_refs())
            session.arm(
                "treatment",
                treatment,
                role="treatment",
                recompile=recompile,
                reload_device=reload_device,
            )
            names = []
            for i, sham in enumerate(shams):
                names.append(f"sham_{i}")
                session.arm(names[-1], sham, role="sham")
            return session.result(
                "treatment", shams=names, folds=folds, fold_seed=fold_seed, n_resamples=n_resamples
            )
