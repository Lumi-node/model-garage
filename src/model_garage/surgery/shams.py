"""
Sham edits: controls that look like the treatment but should not carry its effect.

Two kinds are provided, and they answer different questions.

- A **location sham** copies the donor's parts at *other* places of the same kind and
  count. It asks: is it these parts that matter, or would any parts of the donor do?
- A **noise sham** changes the *same* place by the same amount in a random direction.
  It asks: is it the donor's content that matters, or would any change of that size do?
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable, Sequence

import torch.nn as nn

from model_garage.surgery.edits import NoiseEdit, SwapEdit
from model_garage.surgery.layout import detect_layout
from model_garage.surgery.parts import PartRef

_PER_LAYER_KINDS = ("attention_layer", "mlp_block", "layer")
_INDEXED_KINDS = ("attention_head", "kv_group", "mlp_neuron")


def _universe_size(model: nn.Module, kind: str) -> int:
    layout = detect_layout(model)
    if kind == "attention_head":
        return layout.attention.n_heads
    if kind == "kv_group":
        return layout.attention.n_kv_heads
    return layout.mlp_width


def random_refs_like(
    model: nn.Module,
    refs: Sequence[PartRef],
    *,
    seed: int,
    exclude: Iterable[PartRef] = (),
    same_layers: bool = False,
) -> list[PartRef]:
    """
    Draw as many parts as ``refs``, of the same kind, from the places ``refs`` does not use.

    With ``same_layers`` each layer keeps its count, so the sham matches the treatment's
    spread over depth. Raises when there are not enough other places to draw from.
    """
    refs = list(refs)
    if not refs:
        raise ValueError("no parts were given")
    kinds = {r.kind for r in refs}
    if len(kinds) != 1:
        raise ValueError(f"the parts are of several kinds ({sorted(kinds)}); give one kind")
    kind = kinds.pop()
    if kind not in _PER_LAYER_KINDS + _INDEXED_KINDS:
        raise ValueError(f"there is only one {kind} in a model, so it has no location sham")
    shared_kv = {r.with_shared_kv for r in refs}
    if len(shared_kv) != 1:
        raise ValueError("the heads mix with_shared_kv=True and False; give one setting")
    with_kv = shared_kv.pop()

    layout = detect_layout(model)
    rng = random.Random(seed)
    taken = {(r.layer, r.index) for r in refs} | {(r.layer, r.index) for r in exclude}
    geo = layout.attention
    if kind == "attention_head" and with_kv and geo.shares_kv:
        # A head taken with its shared key/value head rewrites that key/value head, so
        # no sham may sit in the same group: it would rewrite the same rows.
        for r in list(refs) + list(exclude):
            taken |= {(r.layer, h) for h in geo.heads_in_group(geo.kv_group(r.index))}

    def make(layer: int, index: int | None) -> PartRef:
        return PartRef(kind, layer, index, with_kv)

    if kind in _PER_LAYER_KINDS:
        free = [layer for layer in range(layout.n_layers) if (layer, None) not in taken]
        if len(free) < len(refs):
            raise ValueError(
                f"only {len(free)} other layers are free, {len(refs)} are needed for a sham"
            )
        return [make(layer, None) for layer in sorted(rng.sample(free, len(refs)))]

    width = _universe_size(model, kind)
    if same_layers:
        chosen: list[PartRef] = []
        for layer, count in sorted(Counter(r.layer for r in refs).items()):
            free = [i for i in range(width) if (layer, i) not in taken]
            if len(free) < count:
                raise ValueError(
                    f"layer {layer} has only {len(free)} other places, {count} are needed"
                )
            chosen.extend(make(layer, i) for i in sorted(rng.sample(free, count)))
        return chosen

    total_free = layout.n_layers * width - len(taken)
    if total_free < len(refs):
        raise ValueError(f"only {total_free} other places are free, {len(refs)} are needed")
    picked: set[tuple[int, int]] = set()
    while len(picked) < len(refs):
        candidate = (rng.randrange(layout.n_layers), rng.randrange(width))
        if candidate not in taken:
            picked.add(candidate)
    return [make(layer, index) for layer, index in sorted(picked)]


def location_shams(
    donor: nn.Module,
    model: nn.Module,
    refs: Sequence[PartRef],
    *,
    n: int,
    seed: int = 0,
    same_layers: bool = False,
    alpha: float = 1.0,
    donor_name: str | None = None,
) -> list[SwapEdit]:
    """
    Up to ``n`` swaps of the donor's parts at random other places.

    Each sham is a different set of places. When the model has fewer than ``n`` such
    sets (a single-layer swap in an 18-layer model has 17), fewer are returned: check
    the length.
    """
    seen: set[tuple] = set()
    shams: list[SwapEdit] = []
    attempts = 0
    while len(shams) < n and attempts < 50 * n:
        attempts += 1
        drawn = random_refs_like(
            model, refs, seed=seed * 1_000_003 + attempts, same_layers=same_layers
        )
        key = tuple((r.layer, r.index) for r in drawn)
        if key in seen:
            continue
        seen.add(key)
        shams.append(SwapEdit(donor, drawn, alpha=alpha, donor_name=donor_name))
    return shams


def noise_shams(model: nn.Module, swap: SwapEdit, *, n: int, seed: int = 0) -> list[NoiseEdit]:
    """``n`` edits that change the swap's own parts by the swap's own size, at random."""
    norms = swap.planned_delta_norms(model)
    refs = swap.target_refs()
    return [NoiseEdit(refs, norms=norms, seed=seed * 1_000_003 + i) for i in range(n)]
