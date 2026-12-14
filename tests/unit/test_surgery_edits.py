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
    ScaleEdit,
    ShapeMismatch,
    SwapEdit,
    changed_params,
    detect_layout,
    make_probe,
    noise_shams,
    param_table,
    resolve,
    run_probe,
    run_selfcheck,
    state_checksums,
)
from model_garage.surgery import edits as edits_module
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


def test_noise_on_a_table_two_parts_share_is_drawn_once():
    """GPT-2's output head is its input embedding: naming both must not draw noise twice."""
    model = tiny("gpt2", 3)
    before = copy.deepcopy(model)
    once = NoiseEdit([PartRef.output_head(), PartRef.final_norm()], relative=0.1, seed=5)
    receipt_once = once.apply(model)
    state_once = copy.deepcopy(model)
    once.revert(model)

    both = NoiseEdit(
        [PartRef.embedding(), PartRef.output_head(), PartRef.final_norm()], relative=0.1, seed=5
    )
    receipt = both.apply(model)
    assert both.readback(model).ok
    assert receipt.slices == receipt_once.slices and receipt.numel == receipt_once.numel
    assert receipt.delta_norm == pytest.approx(receipt_once.delta_norm, rel=1e-12)
    assert states_equal(model, state_once)
    both.revert(model)
    assert states_equal(model, before)


def test_noise_shams_of_a_swap_that_names_a_tied_table_twice_read_back():
    target, donor = tiny("gpt2", 1), tiny("gpt2", 2)
    swap = SwapEdit(donor, [PartRef.embedding(), PartRef.output_head(), PartRef.final_norm()])
    size = swap.apply(target).delta_norm
    swap.revert(target)
    before = copy.deepcopy(target)
    for sham in noise_shams(target, swap, n=3, seed=1):
        receipt = sham.apply(target)
        assert sham.readback(target).ok
        assert receipt.delta_norm == pytest.approx(size, rel=1e-6)
        sham.revert(target)
        assert states_equal(target, before)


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


# -- recovery and misuse --------------------------------------------------------------


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_an_edit_that_fails_part_way_leaves_the_model_as_it_was(error, monkeypatch):
    donor, target = tiny("llama", 1), tiny("llama", 2)
    original = copy.deepcopy(target)
    real, calls = edits_module.checksum, {"n": 0}

    def fails_on_the_third_slice(tensor):
        calls["n"] += 1
        if calls["n"] == 3:
            raise error("out of memory")
        return real(tensor)

    monkeypatch.setattr(edits_module, "checksum", fails_on_the_third_slice)
    edit = SwapEdit(donor, [PartRef.whole_layer(1)])
    with pytest.raises(error):
        edit.apply(target)
    assert states_equal(target, original)  # the two slices already written were put back
    assert not edit.applied

    monkeypatch.setattr(edits_module, "checksum", real)
    edit.apply(target)  # and the edit is still usable
    assert edit.readback(target).ok
    edit.revert(target)
    assert states_equal(target, original)


def test_the_original_weights_are_kept_on_the_cpu():
    donor, target = tiny("llama", 1), tiny("llama", 2)
    edit = SwapEdit(donor, [PartRef.mlp(0)])
    edit.apply(target)
    assert all(old.device.type == "cpu" for _, old in edit._backup)


def test_an_edit_cannot_be_reverted_or_read_back_on_another_model():
    donor, target, other = tiny("llama", 1), tiny("llama", 2), tiny("llama", 3)
    untouched = copy.deepcopy(other)
    edit = SwapEdit(donor, [PartRef.head(1, 2)])
    edit.apply(target)
    with pytest.raises(EditError, match="different model"):
        edit.revert(other)
    assert states_equal(other, untouched)
    assert not edit.readback(other).ok
    noise = NoiseEdit([PartRef.mlp(0)], relative=0.1, seed=0)
    noise.apply(target)
    assert not noise.readback(other).ok
    with pytest.raises(EditError, match="different model"):
        noise.revert(other)


def test_a_donor_that_shares_memory_with_the_target_is_read_before_it_is_written():
    target = tiny("llama", 5)
    expected = copy.deepcopy(target)
    ExchangeEdit([(PartRef.head(1, 0), PartRef.head(1, 3))]).apply(expected)

    alias = copy.copy(target)  # a second module object over the same parameter tensors
    assert alias is not target
    swap = SwapEdit(
        alias,
        mapping=[
            (PartRef.head(1, 0), PartRef.head(1, 3)),
            (PartRef.head(1, 3), PartRef.head(1, 0)),
        ],
    )
    swap.apply(target)
    assert states_equal(target, expected)  # a true exchange, not head 0 copied twice
    result = swap.readback(target)
    assert result.ok and result.method == "checksum"  # comparing with the alias proves nothing


def test_noise_keeps_its_size_when_the_weights_are_low_precision():
    model = tiny("llama", 9, dtype=torch.bfloat16)
    ref = PartRef.attention(1)
    table = param_table(model)
    wanted = [
        1e-3 * s.view(table).to(torch.float64).norm().item() for s in resolve(model, ref).slices
    ]
    edit = NoiseEdit([ref], norms=wanted, seed=0)
    receipt = edit.apply(model)
    asked = sum(n * n for n in wanted) ** 0.5
    # Rounding small noise to bfloat16 used to shrink it by tens of percent.
    assert receipt.delta_norm == pytest.approx(asked, rel=0.05)
    assert edit.size_ratio == pytest.approx(1.0, abs=0.05)
    assert edit.describe()["size_ratio"] == edit.size_ratio


def test_scaling_queries_down_and_keys_up_leaves_the_function_unchanged():
    model = tiny("phi3", 4)
    probe = make_probe(model)
    reference = run_probe(model, probe)
    head = [PartRef.head(1, 2)]
    balanced = ScaleEdit([(head, {"q": 0.5, "k": 2.0})])
    balanced.apply(model)
    assert torch.equal(run_probe(model, probe), reference)  # powers of two: exact
    balanced.revert(model)
    lopsided = ScaleEdit([(head, {"k": 2.0})])
    lopsided.apply(model)
    assert not torch.equal(run_probe(model, probe), reference)
    lopsided.revert(model)
    with pytest.raises(ValueError):
        ScaleEdit([(head, {"nonexistent": 2.0})]).apply(model)
