"""Tests for edits: swap, exchange, ablate, noise, identity, and their read-back and revert."""

import copy

import pytest
import torch

from model_garage.surgery import (
    AblateEdit,
    EditError,
    ExchangeEdit,
    IdentityEdit,
    NoiseEdit,
    PartRef,
    ShapeMismatch,
    SwapEdit,
    changed_params,
    detect_layout,
    make_probe,
    param_table,
    resolve,
    run_probe,
    run_selfcheck,
    state_checksums,
)
from tests.unit._tiny import KINDS, states_equal, tiny


@pytest.mark.parametrize("kind", KINDS)
def test_swapping_a_layer_copies_exactly_that_layer_and_revert_restores(kind):
    donor, target = tiny(kind, 1), tiny(kind, 2)
    original = copy.deepcopy(target)
    before = state_checksums(target)
    edit = SwapEdit(donor, [PartRef.whole_layer(1)])
    receipt = edit.apply(target)

    prefix = detect_layout(target).layer_path(1) + "."
    moved = changed_params(before, state_checksums(target))
    assert moved and all(name.startswith(prefix) for name in moved)
    donor_table, target_table = param_table(donor), param_table(target)
    assert all(torch.equal(donor_table[n], target_table[n]) for n in moved)
    assert not receipt.noop and receipt.changed_elements > 0
    assert edit.readback(target).ok
    assert edit.readback(target).method == "exact match with the donor"

    edit.revert(target)
    assert states_equal(target, original)


@pytest.mark.parametrize("kind", KINDS)
def test_swapping_the_one_head_that_differs_makes_the_models_identical(kind):
    donor = tiny(kind, 3)
    target = copy.deepcopy(donor)
    ref = PartRef.head(1, 2)
    NoiseEdit([ref], relative=0.5, seed=0).apply(target)  # target now differs in one head only
    assert not states_equal(target, donor)

    wrong = SwapEdit(donor, [PartRef.head(1, 1)])
    wrong.apply(target)
    assert not states_equal(target, donor)
    wrong.revert(target)

    SwapEdit(donor, [ref]).apply(target)
    assert states_equal(target, donor)
    probe = make_probe(donor)
    assert torch.equal(run_probe(target, probe), run_probe(donor, probe))


@pytest.mark.parametrize("kind", KINDS)
def test_exchanging_whole_heads_and_neurons_keeps_the_function(kind):
    # Also runs the negative control: a partial exchange must change the outputs.
    report = run_selfcheck(tiny(kind, 4))
    assert report["passed"], report


def test_exchange_matches_a_hand_built_permutation():
    model = tiny("llama", 5)
    hand = copy.deepcopy(model)
    attn = hand.model.layers[1].self_attn
    perm = torch.arange(32)
    perm[0:8], perm[24:32] = torch.arange(24, 32), torch.arange(0, 8)
    with torch.no_grad():
        for name in ("q_proj", "k_proj", "v_proj"):
            proj = getattr(attn, name)
            proj.weight.copy_(proj.weight[perm].clone())
        attn.o_proj.weight.copy_(attn.o_proj.weight[:, perm].clone())
    ExchangeEdit([(PartRef.head(1, 0), PartRef.head(1, 3))]).apply(model)
    assert states_equal(model, hand)


def test_readback_catches_a_weight_that_is_not_what_the_edit_wrote():
    donor, target = tiny("llama", 1), tiny("llama", 2)
    edit = SwapEdit(donor, [PartRef.head(0, 1)])
    edit.apply(target)
    assert edit.readback(target).ok
    with torch.no_grad():
        target.model.layers[0].self_attn.q_proj.weight[9, 3] += 1.0  # inside head 1's rows
    result = edit.readback(target)
    assert not result.ok and result.mismatches

    noise = NoiseEdit([PartRef.mlp(2)], relative=0.1, seed=1)
    noise.apply(target)
    assert noise.readback(target).ok
    with torch.no_grad():
        target.model.layers[2].mlp.down_proj.weight[0, 0] += 1.0
    assert not noise.readback(target).ok


def test_readback_fails_when_the_edit_is_not_applied():
    target = tiny("llama", 2)
    edit = SwapEdit(tiny("llama", 1), [PartRef.mlp(0)])
    assert not edit.readback(target).ok


def test_edits_cannot_be_applied_twice_or_reverted_unapplied():
    donor, target = tiny("llama", 1), tiny("llama", 2)
    edit = SwapEdit(donor, [PartRef.mlp(0)])
    with pytest.raises(EditError):
        edit.revert(target)
    edit.apply(target)
    with pytest.raises(EditError):
        edit.apply(target)
    edit.revert(target)
    edit.apply(target)  # usable again after a revert
    edit.revert(target)


def test_mismatched_shapes_and_dtypes_are_refused():
    target = tiny("llama", 2)
    before = state_checksums(target)
    with pytest.raises(ShapeMismatch):
        SwapEdit(tiny("llama", 1, hidden=64), [PartRef.mlp(0)]).apply(target)
    with pytest.raises(ShapeMismatch):
        SwapEdit(tiny("llama", 1, dtype=torch.float32), [PartRef.mlp(0)]).apply(target)
    with pytest.raises(ShapeMismatch):
        SwapEdit(tiny("phi3", 1), [PartRef.mlp(0)]).apply(target)
    assert changed_params(before, state_checksums(target)) == []  # nothing was half-written


def test_a_part_can_move_to_another_place_of_the_same_shape():
    donor, target = tiny("llama", 1), tiny("llama", 2)
    SwapEdit(donor, mapping=[(PartRef.head(0, 1), PartRef.head(2, 3))]).apply(target)
    d = donor.model.layers[0].self_attn
    t = target.model.layers[2].self_attn
    assert torch.equal(t.q_proj.weight[24:32], d.q_proj.weight[8:16])
    assert torch.equal(t.o_proj.weight[:, 24:32], d.o_proj.weight[:, 8:16])
    assert not torch.equal(t.q_proj.weight[0:8], d.q_proj.weight[0:8])


def test_alpha_blends_between_target_and_donor():
    donor, target = tiny("llama", 1), tiny("llama", 2)
    old = target.model.layers[1].mlp.up_proj.weight.clone()
    edit = SwapEdit(donor, [PartRef.mlp(1)], alpha=0.5)
    edit.apply(target)
    expected = 0.5 * old + 0.5 * donor.model.layers[1].mlp.up_proj.weight
    assert torch.allclose(target.model.layers[1].mlp.up_proj.weight, expected, atol=1e-14)
    assert edit.readback(target).ok
    edit.revert(target)
    assert SwapEdit(donor, [PartRef.mlp(1)], alpha=0.0).apply(target).noop


def test_identity_edit_changes_nothing():
    model = tiny("gemma3", 6)
    probe = make_probe(model)
    reference = run_probe(model, probe)
    before = state_checksums(model)
    edit = IdentityEdit([PartRef.head(1, 0), PartRef.mlp(2)])
    receipt = edit.apply(model)
    assert receipt.noop and receipt.numel > 0
    assert torch.equal(run_probe(model, probe), reference)
    assert changed_params(before, state_checksums(model)) == []
    edit.revert(model)


@pytest.mark.parametrize("kind", ["gpt2", "llama", "gemma3"])
def test_ablating_every_head_leaves_only_the_shared_bias(kind):
    model = tiny(kind, 7)
    layout = detect_layout(model)
    refs = [PartRef.head(1, h) for h in range(layout.attention.n_heads)]
    AblateEdit(refs, roles=["o"]).apply(model)
    seen = {}
    attn = model.get_submodule(layout.attn_path(1))
    handle = attn.register_forward_hook(lambda m, i, o: seen.update(out=o[0].detach()))
    run_probe(model, make_probe(model))
    handle.remove()
    bias = getattr(attn, "c_proj", getattr(attn, "o_proj", None)).bias
    expected = torch.zeros_like(seen["out"]) if bias is None else bias.expand_as(seen["out"])
    assert torch.allclose(seen["out"], expected, atol=1e-12)


def test_noise_edit_has_the_requested_size_and_is_seeded():
    model = tiny("llama", 8)
    ref = PartRef.head(0, 2)
    n_slices = len(resolve(model, ref).slices)
    norms = [0.25 + 0.1 * i for i in range(n_slices)]
    first = NoiseEdit([ref], norms=norms, seed=3)
    receipt = first.apply(model)
    assert receipt.delta_norm == pytest.approx(sum(n * n for n in norms) ** 0.5, rel=1e-9)
    state_a = copy.deepcopy(model)
    first.revert(model)

    again = NoiseEdit([ref], norms=norms, seed=3)
    again.apply(model)
    assert states_equal(model, state_a)
    again.revert(model)

    other = NoiseEdit([ref], norms=norms, seed=4)
    other.apply(model)
    assert not states_equal(model, state_a)

    with pytest.raises(ShapeMismatch):
        NoiseEdit([ref], norms=[1.0], seed=0).apply(tiny("llama", 8))


def test_planned_delta_norms_match_what_the_swap_then_does():
    donor, target = tiny("phi3", 1), tiny("phi3", 2)
    edit = SwapEdit(donor, [PartRef.head(1, 1), PartRef.neuron(0, 5)])
    planned = edit.planned_delta_norms(target)
    before = state_checksums(target)
    assert changed_params(before, state_checksums(target)) == []  # planning writes nothing
    receipt = edit.apply(target)
    assert receipt.delta_norm == pytest.approx(sum(n * n for n in planned) ** 0.5, rel=1e-9)


def test_overlapping_parts_revert_cleanly():
    donor, target = tiny("llama-gqa", 1), tiny("llama-gqa", 2)
    original = copy.deepcopy(target)
    # Heads 0 and 1 share key/value head 0, so the two parts overlap on those rows.
    refs = [PartRef.head(1, 0, with_shared_kv=True), PartRef.head(1, 1, with_shared_kv=True)]
    edit = SwapEdit(donor, refs)
    edit.apply(target)
    assert edit.readback(target).ok
    edit.revert(target)
    assert states_equal(target, original)
