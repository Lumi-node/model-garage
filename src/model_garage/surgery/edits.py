"""
Edits: change a part of a model, read the change back, and undo it.

Every edit has the same four steps, and the experiment runner calls all of them:

``apply``     write the new weights and return a receipt (how much changed);
``readback``  look the weights up again in the model and confirm the edit is there;
``revert``    put the original weights back;
``modules``   name the modules that must run for the edited part to have been used.

A result whose treatment was never applied is the failure this package exists to stop,
so ``readback`` does not trust ``apply``: it resolves the parameters from the model
again, and a swap compares them against the donor model directly.

``apply`` is all or nothing: if it fails part-way (out of memory, an interrupt), the
slices already written are put back before the error is raised. The original weights
are kept on the CPU, so backing up a large part does not need a second copy on the GPU.
An edit belongs to the model it was applied to and refuses to be reverted on another.
"""

from __future__ import annotations

import weakref
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from model_garage.surgery.checks import Checksum, checksum
from model_garage.surgery.parts import (
    ParamSlice,
    ParamTable,
    Part,
    PartRef,
    param_table,
    resolve_all,
)

_CHUNK = 1 << 22
_NOISE_RESCALES = 12
_NOISE_TOLERANCE = 0.02


class EditError(RuntimeError):
    """An edit was used out of order (applied twice, reverted before applying)."""


class ShapeMismatch(EditError):
    """Two parts cannot be exchanged because their shapes or dtypes differ."""


@dataclass
class Receipt:
    """What an edit did to the model when it was applied."""

    kind: str
    parts: list[str]
    params: list[str]
    slices: int
    numel: int
    changed_elements: int
    delta_norm: float
    old_norm: float
    notes: list[str] = field(default_factory=list)

    @property
    def noop(self) -> bool:
        """True when the edit wrote the values that were already there."""
        return self.changed_elements == 0

    @property
    def relative_delta(self) -> float:
        return self.delta_norm / self.old_norm if self.old_norm > 0 else float("inf")

    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "parts": self.parts,
            "params": self.params,
            "slices": self.slices,
            "numel": self.numel,
            "changed_elements": self.changed_elements,
            "delta_norm": self.delta_norm,
            "old_norm": self.old_norm,
            "noop": self.noop,
            "notes": self.notes,
        }


@dataclass
class ReadBack:
    """The result of looking an edit up in the model after it was applied."""

    ok: bool
    checked: int
    mismatches: list[str]
    method: str

    def describe(self) -> dict:
        return {
            "ok": self.ok,
            "checked": self.checked,
            "mismatches": self.mismatches[:20],
            "method": self.method,
        }


class Edit(ABC):
    """Something done to a model that can be applied, read back and reverted."""

    kind = "edit"

    @abstractmethod
    def apply(self, model: nn.Module) -> Receipt: ...

    @abstractmethod
    def readback(self, model: nn.Module) -> ReadBack: ...

    @abstractmethod
    def revert(self, model: nn.Module) -> None: ...

    @abstractmethod
    def touched_params(self) -> set[str]:
        """Names of the parameters the last ``apply`` wrote to."""

    @abstractmethod
    def modules(self) -> list[str]:
        """Module paths that must run for the edited part to have been used."""

    def target_refs(self) -> list[PartRef]:
        """The parts of the target model this edit writes to."""
        return []

    def describe(self) -> dict:
        return {"kind": self.kind, "parts": [r.label for r in self.target_refs()]}


def _delta_stats(old: torch.Tensor, new: torch.Tensor) -> tuple[int, float, float]:
    """Changed elements, squared norm of the change, squared norm of the old values."""
    changed = 0
    sq_delta = sq_old = 0.0
    old_flat, new_flat = old.reshape(-1), new.reshape(-1)
    for start in range(0, old_flat.numel(), _CHUNK):
        a = old_flat[start : start + _CHUNK].to(torch.float64)
        b = new_flat[start : start + _CHUNK].to(torch.float64)
        d = b - a
        changed += int((d != 0).sum().item())
        sq_delta += (d * d).sum().item()
        sq_old += (a * a).sum().item()
    return changed, sq_delta, sq_old


def _check_same(target: torch.Tensor, new: torch.Tensor, label: str) -> None:
    if new.shape != target.shape:
        raise ShapeMismatch(
            f"{label}: shapes differ, {tuple(new.shape)} cannot go into {tuple(target.shape)}"
        )
    if new.dtype != target.dtype:
        raise ShapeMismatch(
            f"{label}: dtypes differ ({new.dtype} into {target.dtype}); cast one model first"
        )


def _shares_memory(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when two tensors are views of the same storage (a donor that aliases the target)."""
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def _filter_roles(part: Part, roles: Iterable[str] | None) -> list[ParamSlice]:
    if roles is None:
        return list(part.slices)
    wanted = set(roles)
    return [s for s in part.slices if s.role in wanted]


class WeightEdit(Edit):
    """Shared machinery for edits that overwrite parameter slices."""

    def __init__(self) -> None:
        self._backup: list[tuple[ParamSlice, torch.Tensor]] | None = None
        self._written: list[tuple[ParamSlice, Checksum]] = []
        self._touched: set[str] = set()
        self._modules: list[str] = []
        self._owner: weakref.ref | None = None
        self._extra_notes: list[str] = []

    @abstractmethod
    def _plan(
        self, model: nn.Module, table: ParamTable
    ) -> tuple[list[Part], list[tuple[ParamSlice, torch.Tensor]]]:
        """The parts written to, and every (slice, new values) pair, computed before any write."""

    def apply(self, model: nn.Module) -> Receipt:
        if self._backup is not None:
            raise EditError(f"this {self.kind} edit is already applied; revert it first")
        table = param_table(model)
        self._extra_notes = []
        parts, plan = self._plan(model, table)
        # Check everything before the first write, so a mismatch cannot leave a half-edit.
        for target_slice, new in plan:
            _check_same(target_slice.view(table), new, target_slice.label)
        backup: list[tuple[ParamSlice, torch.Tensor]] = []
        written: list[tuple[ParamSlice, Checksum]] = []
        changed = numel = 0
        sq_delta = sq_old = 0.0
        try:
            with torch.no_grad():
                for target_slice, new in plan:
                    view = target_slice.view(table)
                    new = new.to(view.device)
                    c, d, o = _delta_stats(view.detach(), new)
                    changed, sq_delta, sq_old = changed + c, sq_delta + d, sq_old + o
                    numel += view.numel()
                    # The backup is recorded before the write, so a failed write is undone too.
                    backup.append((target_slice, view.detach().to("cpu", copy=True)))
                    view.copy_(new)
                    written.append((target_slice, checksum(new)))
        except BaseException:
            with torch.no_grad():
                for target_slice, old in reversed(backup):
                    target_slice.view(table).copy_(old)
            raise
        self._backup = backup
        self._written = written
        self._owner = weakref.ref(model)
        self._touched = {s.name for s, _ in plan}
        self._modules = sorted({p.module_path for p in parts})
        notes = sorted({note for p in parts for note in p.notes} | set(self._extra_notes))
        return Receipt(
            kind=self.kind,
            parts=[p.ref.label for p in parts],
            params=sorted(self._touched),
            slices=len(plan),
            numel=numel,
            changed_elements=changed,
            delta_norm=sq_delta**0.5,
            old_norm=sq_old**0.5,
            notes=notes,
        )

    def _applied_to(self, model: nn.Module) -> bool:
        return self._owner is not None and self._owner() is model

    def readback(self, model: nn.Module) -> ReadBack:
        if self._backup is None:
            return ReadBack(False, 0, ["the edit is not applied"], "checksum")
        if not self._applied_to(model):
            return ReadBack(False, 0, ["the edit was applied to a different model"], "checksum")
        table = param_table(model)
        mismatches = [
            target_slice.label
            for target_slice, expected in self._written
            if checksum(target_slice.view(table)) != expected
        ]
        return ReadBack(not mismatches, len(self._written), mismatches, "checksum")

    def revert(self, model: nn.Module) -> None:
        if self._backup is None:
            raise EditError(f"this {self.kind} edit is not applied")
        if not self._applied_to(model):
            raise EditError(
                f"this {self.kind} edit was applied to a different model; revert it on that one"
            )
        table = param_table(model)
        with torch.no_grad():
            for target_slice, old in reversed(self._backup):
                target_slice.view(table).copy_(old)
        self._backup = None
        self._written = []
        self._owner = None

    @property
    def applied(self) -> bool:
        return self._backup is not None

    def touched_params(self) -> set[str]:
        return set(self._touched)

    def modules(self) -> list[str]:
        return list(self._modules)


class SwapEdit(WeightEdit):
    """
    Copy parts from a donor model into the target model.

    ``refs`` copies each part to the same place in the target. ``mapping`` gives
    ``(donor part, target part)`` pairs for a part that moves to another place of the
    same shape. ``alpha`` blends instead of replacing: ``target = (1 - alpha) * target +
    alpha * donor``; 1.0 is a plain copy. Shapes and dtypes must match exactly.
    """

    kind = "swap"

    def __init__(
        self,
        donor: nn.Module,
        refs: Sequence[PartRef] | None = None,
        *,
        mapping: Sequence[tuple[PartRef, PartRef]] | None = None,
        alpha: float = 1.0,
        donor_name: str | None = None,
    ) -> None:
        super().__init__()
        if (refs is None) == (mapping is None):
            raise ValueError("give either refs or mapping, not both and not neither")
        self.donor = donor
        self.mapping = list(mapping) if mapping is not None else [(r, r) for r in refs]
        if not self.mapping:
            raise ValueError("a swap needs at least one part")
        self.alpha = float(alpha)
        self.donor_name = donor_name
        self._aliased = False

    def target_refs(self) -> list[PartRef]:
        return [t for _, t in self.mapping]

    def _pairs(
        self, model: nn.Module, table: ParamTable
    ) -> tuple[list[Part], list[tuple[ParamSlice, ParamSlice]], ParamTable]:
        donor_table = table if self.donor is model else param_table(self.donor)
        donor_parts = resolve_all(self.donor, [d for d, _ in self.mapping])
        target_parts = resolve_all(model, [t for _, t in self.mapping])
        pairs: list[tuple[ParamSlice, ParamSlice]] = []
        for donor_part, target_part in zip(donor_parts, target_parts, strict=True):
            if len(donor_part.slices) != len(target_part.slices):
                raise ShapeMismatch(
                    f"{donor_part.ref.label} of the donor has {len(donor_part.slices)} weight "
                    f"slices, {target_part.ref.label} of the target has "
                    f"{len(target_part.slices)}; the two models are laid out differently"
                )
            pairs.extend(zip(donor_part.slices, target_part.slices, strict=True))
        return target_parts, pairs, donor_table

    def _plan(self, model, table):
        parts, pairs, donor_table = self._pairs(model, table)
        plan = []
        self._aliased = False
        for donor_slice, target_slice in pairs:
            source = donor_slice.view(donor_table).detach()
            target = target_slice.view(table)
            _check_same(target, source, f"{donor_slice.label} -> {target_slice.label}")
            # A donor that shares memory with the target (the model itself, or a shallow
            # copy of it) must be read before anything is written.
            aliased = _shares_memory(source, target)
            self._aliased = self._aliased or aliased
            if self.alpha == 1.0:
                new = source.clone() if aliased else source
            else:
                blended = (1.0 - self.alpha) * target.detach().to(torch.float64)
                blended = blended + self.alpha * source.to(target.device, torch.float64)
                new = blended.to(target.dtype)
            plan.append((target_slice, new))
        return parts, plan

    def planned_delta_norms(self, model: nn.Module) -> list[float]:
        """Per target slice, the size of the change this swap would make (without making it)."""
        table = param_table(model)
        _, pairs, donor_table = self._pairs(model, table)
        norms = []
        for donor_slice, target_slice in pairs:
            target = target_slice.view(table).detach()
            source = donor_slice.view(donor_table).detach().to(target.device)
            _, sq_delta, _ = _delta_stats(target, source)
            norms.append(self.alpha * sq_delta**0.5)
        return norms

    def readback(self, model: nn.Module) -> ReadBack:
        if self.alpha != 1.0 or self._aliased or self._backup is None:
            return super().readback(model)
        if not self._applied_to(model):
            return super().readback(model)
        # Independent of what apply() stored: compare the target with the donor now.
        table = param_table(model)
        _, pairs, donor_table = self._pairs(model, table)
        mismatches = []
        for donor_slice, target_slice in pairs:
            target = target_slice.view(table)
            source = donor_slice.view(donor_table).to(target.device)
            if not torch.equal(target, source):
                mismatches.append(target_slice.label)
        return ReadBack(not mismatches, len(pairs), mismatches, "exact match with the donor")

    def describe(self) -> dict:
        out = super().describe()
        out["alpha"] = self.alpha
        if self.donor_name:
            out["donor"] = self.donor_name
        moved = [f"{d.label}->{t.label}" for d, t in self.mapping if d != t]
        if moved:
            out["moved"] = moved
        return out


class IdentityEdit(WeightEdit):
    """Write a part's own weights back into it. Outputs must not change at all."""

    kind = "identity"

    def __init__(self, refs: Sequence[PartRef]) -> None:
        super().__init__()
        if not refs:
            raise ValueError("an identity edit needs at least one part")
        self.refs = list(refs)

    def target_refs(self) -> list[PartRef]:
        return list(self.refs)

    def _plan(self, model, table):
        parts = resolve_all(model, self.refs)
        # Copies are held on the CPU: an identity edit over a whole model must not need
        # a second copy of it on the GPU.
        plan = [
            (s, s.view(table).detach().to("cpu", copy=True)) for part in parts for s in part.slices
        ]
        return parts, plan


class ExchangeEdit(WeightEdit):
    """
    Exchange pairs of parts inside one model.

    Exchanging two whole heads of a layer, or two whole neurons of an MLP, relabels
    them and must leave the model's function unchanged. ``roles`` restricts the
    exchange to some of the slices (for example only the query rows), which breaks
    that invariance on purpose: the self-check uses it as its negative control.
    """

    kind = "exchange"

    def __init__(
        self, pairs: Sequence[tuple[PartRef, PartRef]], *, roles: Iterable[str] | None = None
    ) -> None:
        super().__init__()
        if not pairs:
            raise ValueError("an exchange needs at least one pair of parts")
        self.pairs = list(pairs)
        self.roles = None if roles is None else sorted(set(roles))

    def target_refs(self) -> list[PartRef]:
        return [ref for pair in self.pairs for ref in pair]

    def _plan(self, model, table):
        parts = resolve_all(model, self.target_refs())
        plan = []
        for i in range(0, len(parts), 2):
            a_slices = _filter_roles(parts[i], self.roles)
            b_slices = _filter_roles(parts[i + 1], self.roles)
            if len(a_slices) != len(b_slices) or not a_slices:
                raise ShapeMismatch(
                    f"{parts[i].ref.label} and {parts[i + 1].ref.label} do not have matching "
                    "weight slices to exchange"
                )
            for a, b in zip(a_slices, b_slices, strict=True):
                a_values = a.view(table).detach().clone()
                b_values = b.view(table).detach().clone()
                _check_same(a_values, b_values, f"{a.label} <-> {b.label}")
                plan.append((a, b_values))
                plan.append((b, a_values))
        return parts, plan

    def describe(self) -> dict:
        out = super().describe()
        out["pairs"] = [f"{a.label}<->{b.label}" for a, b in self.pairs]
        if self.roles is not None:
            out["roles"] = self.roles
        return out


class AblateEdit(WeightEdit):
    """Set a part's weights to zero (``roles`` limits which slices)."""

    kind = "ablate"

    def __init__(self, refs: Sequence[PartRef], *, roles: Iterable[str] | None = None) -> None:
        super().__init__()
        if not refs:
            raise ValueError("an ablation needs at least one part")
        self.refs = list(refs)
        self.roles = None if roles is None else sorted(set(roles))

    def target_refs(self) -> list[PartRef]:
        return list(self.refs)

    def _plan(self, model, table):
        parts = resolve_all(model, self.refs)
        plan = []
        for part in parts:
            for target_slice in _filter_roles(part, self.roles):
                plan.append((target_slice, torch.zeros_like(target_slice.view(table))))
        if not plan:
            raise ValueError("no weight slice matches the requested roles")
        return parts, plan

    def describe(self) -> dict:
        out = super().describe()
        if self.roles is not None:
            out["roles"] = self.roles
        return out


class ScaleEdit(WeightEdit):
    """
    Multiply some slices of some parts by a factor.

    ``groups`` is a list of ``(parts, {role: factor})``. The self-check uses it to test
    that a head's key rows are the ones its query rows are matched with: halving the
    queries and doubling the keys must leave the model's function unchanged.
    """

    kind = "scale"

    def __init__(self, groups: Sequence[tuple[Sequence[PartRef], dict[str, float]]]) -> None:
        super().__init__()
        self.groups = [(list(refs), dict(factors)) for refs, factors in groups]
        if not self.groups or not all(refs and factors for refs, factors in self.groups):
            raise ValueError("a scale edit needs parts and at least one role to scale")

    def target_refs(self) -> list[PartRef]:
        return [ref for refs, _ in self.groups for ref in refs]

    def _plan(self, model, table):
        all_parts, plan = [], []
        for refs, factors in self.groups:
            parts = resolve_all(model, refs)
            all_parts.extend(parts)
            for part in parts:
                for target_slice in part.slices:
                    if target_slice.role in factors:
                        values = target_slice.view(table).detach()
                        plan.append((target_slice, values * factors[target_slice.role]))
        if not plan:
            raise ValueError("no weight slice matches the requested roles")
        return all_parts, plan

    def describe(self) -> dict:
        out = super().describe()
        out["factors"] = [factors for _, factors in self.groups]
        return out


class NoiseEdit(WeightEdit):
    """
    Add random noise of a chosen size to a part.

    This is the content sham for a swap: the same place is changed by the same amount,
    in a random direction. ``norms`` gives the size of the change per weight slice, in
    the order the parts resolve (use :meth:`SwapEdit.planned_delta_norms`); ``relative``
    gives it as a fraction of each slice's own norm instead.

    A weight slice that two of the parts share whole gets one draw of noise, not two: in a
    model whose output head is its input embedding, naming both changes that one table
    once. Parts that overlap only in part are not supported; their read-back fails.
    """

    kind = "noise"

    def __init__(
        self,
        refs: Sequence[PartRef],
        *,
        norms: Sequence[float] | None = None,
        relative: float | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if (norms is None) == (relative is None):
            raise ValueError("give either norms or relative, not both and not neither")
        if not refs:
            raise ValueError("a noise edit needs at least one part")
        self.refs = list(refs)
        self.norms = None if norms is None else [float(n) for n in norms]
        self.relative = relative
        self.seed = int(seed)
        self.size_ratio = 1.0

    def target_refs(self) -> list[PartRef]:
        return list(self.refs)

    def _plan(self, model, table):
        parts = resolve_all(model, self.refs)
        slices = [s for part in parts for s in part.slices]
        if self.norms is not None and len(self.norms) != len(slices):
            raise ShapeMismatch(
                f"{len(self.norms)} noise sizes were given for {len(slices)} weight slices"
            )
        generator = torch.Generator().manual_seed(self.seed)
        plan = []
        sq_wanted = sq_got = 0.0
        planned: set[tuple[str, tuple]] = set()
        for i, target_slice in enumerate(slices):
            if (target_slice.name, target_slice.index) in planned:
                # The same weights under a second part (a tied output head and embedding).
                # A second draw would overwrite the first and count the change twice.
                continue
            planned.add((target_slice.name, target_slice.index))
            old = target_slice.view(table).detach()
            noise = torch.randn(old.shape, generator=generator, dtype=torch.float64)
            old64 = old.to("cpu", torch.float64)
            size = self.norms[i] if self.norms is not None else self.relative * old64.norm().item()
            scale = size / max(noise.norm().item(), 1e-30)
            # Rounding to the weights' precision changes the size of small noise (in
            # bfloat16 most of it can round away), so rescale until what will be
            # written is the size that was asked for.
            new = (old64 + scale * noise).to(old.dtype)
            got = (new.to(torch.float64) - old64).norm().item()
            for _ in range(_NOISE_RESCALES):
                if size == 0.0 or abs(got / size - 1.0) <= _NOISE_TOLERANCE:
                    break
                scale *= 2.0 if got == 0.0 else size / got
                new = (old64 + scale * noise).to(old.dtype)
                got = (new.to(torch.float64) - old64).norm().item()
            sq_wanted += size * size
            sq_got += got * got
            plan.append((target_slice, new))
        self.size_ratio = (sq_got / sq_wanted) ** 0.5 if sq_wanted > 0 else 1.0
        if abs(self.size_ratio - 1.0) > _NOISE_TOLERANCE:
            self._extra_notes.append(
                f"the noise written is {self.size_ratio:.0%} of the size asked for, because of "
                "the weights' precision"
            )
        return parts, plan

    def describe(self) -> dict:
        out = super().describe()
        out["seed"] = self.seed
        out["size_ratio"] = self.size_ratio
        if self.relative is not None:
            out["relative"] = self.relative
        return out
