"""Tests for the harness's supporting pieces: checksums, recompile, tasks, statistics, shams."""

import copy
import hashlib
import math
import struct

import pytest
import torch

from model_garage.surgery import (
    CallableTask,
    ChoiceTask,
    LogProbTask,
    NoiseEdit,
    PartRef,
    SwapEdit,
    UnsupportedArchitecture,
    changed_params,
    checksum,
    detect_layout,
    location_shams,
    make_probe,
    noise_shams,
    random_refs_like,
    recompile_check,
    run_probe,
    state_checksums,
    stats,
    weights_digest,
)
from tests.unit._tiny import ToyTokenizer, items, tiny

# -- checksums and recompile ---------------------------------------------------------


def test_checksum_sees_a_single_changed_element_and_a_reordering():
    t = torch.arange(1000, dtype=torch.float32).reshape(10, 100)
    same = t.clone()
    assert checksum(t) == checksum(same)
    same[3, 7] += 1e-3
    assert checksum(t) != checksum(same)
    swapped = t.clone()
    swapped[0, 0], swapped[0, 1] = t[0, 1], t[0, 0]  # same sum and squares, other order
    assert checksum(t) != checksum(swapped)


def test_changed_params_names_only_what_moved():
    model = tiny("llama", 1)
    before = state_checksums(model)
    with torch.no_grad():
        model.model.layers[2].mlp.up_proj.weight[1, 1] += 1.0
    assert changed_params(before, state_checksums(model)) == ["model.layers.2.mlp.up_proj.weight"]


def test_probe_is_reproducible():
    model = tiny("gpt2", 1)
    a, b = make_probe(model, seed=5), make_probe(model, seed=5)
    assert torch.equal(a.input_ids, b.input_ids)
    assert torch.equal(run_probe(model, a), run_probe(model, b))
    assert not torch.equal(a.input_ids, make_probe(model, seed=6).input_ids)


@pytest.mark.parametrize("kind", ["gpt2", "llama", "gemma3"])
def test_an_edited_model_survives_save_and_reload(kind, tmp_path):
    donor, target = tiny(kind, 1), tiny(kind, 2)
    SwapEdit(donor, [PartRef.attention(1)]).apply(target)
    report = recompile_check(target, directory=str(tmp_path))
    assert report["equal"] and report["state_equal"], report


def test_recompile_check_fails_when_the_reloaded_model_differs(tmp_path):
    target = tiny("llama", 2)

    def tampered(path):
        model = type(target).from_pretrained(path, dtype=torch.float64)
        with torch.no_grad():
            model.model.layers[0].mlp.up_proj.weight[0, 0] += 0.5
        return model

    report = recompile_check(target, directory=str(tmp_path), loader=tampered)
    assert not report["equal"]
    assert report["mismatched"] == ["model.layers.0.mlp.up_proj.weight"]


# -- tasks ---------------------------------------------------------------------------


def _manual_logprob(model, tokenizer, prompt, target):
    p = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    t = tokenizer(target, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p + t])
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0].to(torch.float32)
    log_probs = torch.log_softmax(logits, dim=-1)
    return [log_probs[len(p) - 1 + j, tok].item() for j, tok in enumerate(t)]


@pytest.mark.parametrize("kind", ["gpt2", "llama", "gemma3"])
def test_logprob_task_matches_a_manual_computation(kind):
    model, tok = tiny(kind, 1), ToyTokenizer()
    data = items(7)
    mean_scores = LogProbTask(tok, data, batch_size=3).score(model)
    sum_scores = LogProbTask(tok, data, batch_size=3, reduction="sum").score(model)
    for i, (prompt, target) in enumerate(data):
        manual = _manual_logprob(model, tok, prompt, target)
        assert mean_scores[i].item() == pytest.approx(sum(manual) / len(manual), abs=1e-5)
        assert sum_scores[i].item() == pytest.approx(sum(manual), abs=1e-5)


def test_logprob_task_does_not_depend_on_batching_or_padding():
    model, tok = tiny("llama", 1), ToyTokenizer()
    data = items(9)
    one = LogProbTask(tok, data, batch_size=1).score(model)
    many = LogProbTask(tok, data, batch_size=4).score(model)
    assert torch.allclose(one, many, atol=1e-5)
    assert torch.equal(many, LogProbTask(tok, data, batch_size=4).score(model))


def test_logprob_task_refuses_bad_items_instead_of_truncating():
    tok = ToyTokenizer()
    with pytest.raises(ValueError, match="never truncated"):
        LogProbTask(tok, [("a long prompt here", " target")], max_tokens=5)
    with pytest.raises(ValueError, match="no tokens"):
        LogProbTask(tok, [("prompt", "")])
    with pytest.raises(ValueError):
        LogProbTask(tok, [])


def test_task_fingerprint_follows_the_items():
    tok = ToyTokenizer()
    a = LogProbTask(tok, items(5))
    assert a.fingerprint() == LogProbTask(tok, items(5)).fingerprint()
    assert a.fingerprint() != LogProbTask(tok, items(6)).fingerprint()
    assert a.fingerprint() != LogProbTask(tok, items(5), reduction="sum").fingerprint()


def test_choice_task_scores_by_the_text_of_the_choice_and_ties_are_wrong():
    model, tok = tiny("llama", 1), ToyTokenizer()
    data = [("q one", [" red", " green", " blue"], 1), ("q two", [" up", " down"], 0)]
    flat = LogProbTask(tok, [(p, c) for p, cs, _ in data for c in cs]).score(model)
    accuracy = ChoiceTask(tok, data).score(model)
    margin = ChoiceTask(tok, data, metric="margin").score(model)
    assert accuracy[0].item() == float(flat[1] > max(flat[0], flat[2]))
    assert margin[0].item() == pytest.approx((flat[1] - max(flat[0], flat[2])).item())
    assert accuracy[1].item() == float(flat[3] > flat[4])
    assert ChoiceTask(tok, data).binary and not ChoiceTask(tok, data, metric="margin").binary

    tie = ChoiceTask(tok, [("q", [" same", " same"], 0)]).score(model)
    assert tie[0].item() == 0.0
    with pytest.raises(ValueError):
        ChoiceTask(tok, [("q", [" only"], 0)])
    with pytest.raises(ValueError):
        ChoiceTask(tok, [("q", [" a", " b"], 2)])


def test_callable_task_wraps_a_function():
    task = CallableTask("fixed", 3, lambda model: [1.0, 2.0, 3.0], binary=False)
    assert task.score(tiny("gpt2")).tolist() == [1.0, 2.0, 3.0]


# -- statistics ----------------------------------------------------------------------


def test_permutation_test_is_exact_on_small_samples():
    assert stats.paired_permutation_p([1.0, 1.0, 1.0, 1.0]) == pytest.approx(2 / 16)
    assert stats.paired_permutation_p([0.0, 0.0, 0.0]) == 1.0
    assert stats.paired_permutation_p([1.0, -1.0, 1.0, -1.0]) == 1.0
    assert stats.paired_permutation_p([]) == 1.0


def test_permutation_test_monte_carlo_agrees_with_theory():
    torch.manual_seed(0)
    strong = torch.full((40,), 1.0) + 0.1 * torch.randn(40)
    assert stats.paired_permutation_p(strong) <= 2 / 10001 + 1e-12
    null = torch.randn(40, generator=torch.Generator().manual_seed(1))
    assert stats.paired_permutation_p(null) > 0.05
    assert stats.paired_permutation_p(null, seed=3) == stats.paired_permutation_p(null, seed=3)


def test_bootstrap_interval_brackets_the_mean():
    d = torch.linspace(-1.0, 3.0, 50)
    lo, hi = stats.bootstrap_ci(d)
    assert lo < d.mean().item() < hi
    assert stats.bootstrap_ci(torch.full((10,), 2.5)) == (2.5, 2.5)
    assert all(math.isnan(x) for x in stats.bootstrap_ci([]))


def test_mcnemar_exact():
    base = [0, 0, 0, 0, 0, 1, 1]
    treated = [1, 1, 1, 1, 1, 1, 1]
    result = stats.mcnemar_exact(base, treated)
    assert (result["gained"], result["lost"]) == (5, 0)
    assert result["p"] == pytest.approx(2 / 32)
    assert stats.mcnemar_exact([1, 0], [1, 0])["p"] == 1.0
    assert stats.mcnemar_exact([1, 0, 1, 0], [0, 1, 0, 1])["p"] == 1.0


def test_empirical_p_counts_shams_at_least_as_extreme():
    null = [0.1, -0.2, 0.05, 0.0, 0.15, -0.1, 0.02, 0.07, -0.03]
    assert stats.empirical_p(0.5, null) == pytest.approx(1 / 10)
    assert stats.empirical_p(0.15, null) == pytest.approx(3 / 10)  # 0.15 and -0.2
    assert stats.empirical_p(0.15, null, two_sided=False) == pytest.approx(2 / 10)
    assert math.isnan(stats.empirical_p(0.5, []))


# -- shams ---------------------------------------------------------------------------


def test_random_refs_are_the_same_kind_and_count_and_avoid_the_treatment():
    model = tiny("llama", 1)
    refs = [PartRef.head(0, 1), PartRef.head(0, 2), PartRef.head(2, 0)]
    drawn = random_refs_like(model, refs, seed=1)
    assert len(drawn) == 3 and all(r.kind == "attention_head" for r in drawn)
    assert not set(drawn) & set(refs)
    assert drawn == random_refs_like(model, refs, seed=1)
    assert drawn != random_refs_like(model, refs, seed=2)

    matched = random_refs_like(model, refs, seed=1, same_layers=True)
    assert sorted(r.layer for r in matched) == [0, 0, 2]
    assert not set(matched) & set(refs)


def test_random_refs_refuse_when_there_is_nowhere_else():
    model = tiny("llama", 1)
    every_layer = [PartRef.mlp(i) for i in range(3)]
    with pytest.raises(ValueError):
        random_refs_like(model, every_layer, seed=0)
    with pytest.raises(ValueError):
        random_refs_like(model, [PartRef.head(0, h) for h in range(4)], seed=0, same_layers=True)
    with pytest.raises(ValueError):
        random_refs_like(model, [PartRef.output_head()], seed=0)
    with pytest.raises(ValueError):
        random_refs_like(model, [PartRef.mlp(0), PartRef.head(0, 0)], seed=0)


def test_location_shams_are_distinct_and_run_out_honestly():
    donor, model = tiny("llama", 1), tiny("llama", 2)
    shams = location_shams(donor, model, [PartRef.head(1, 1)], n=6, seed=0)
    places = [tuple(r.label for r in s.target_refs()) for s in shams]
    assert len(shams) == 6 and len(set(places)) == 6
    assert ("L1.H1",) not in places
    # One layer out of three leaves only two other layers.
    assert len(location_shams(donor, model, [PartRef.mlp(1)], n=10, seed=0)) == 2


def test_noise_shams_change_the_same_place_by_the_same_amount():
    donor, model = tiny("llama", 1), tiny("llama", 2)
    swap = SwapEdit(donor, [PartRef.head(1, 1)])
    size = sum(n * n for n in swap.planned_delta_norms(model)) ** 0.5
    shams = noise_shams(model, swap, n=3, seed=0)
    assert all(isinstance(s, NoiseEdit) for s in shams)
    reference = copy.deepcopy(model)
    for sham in shams:
        receipt = sham.apply(model)
        assert receipt.delta_norm == pytest.approx(size, rel=1e-9)
        assert receipt.parts == ["L1.H1"]
        sham.revert(model)
    assert all(
        torch.equal(a, b) for a, b in zip(model.parameters(), reference.parameters(), strict=True)
    )


# -- found by review ------------------------------------------------------------------


def test_checksum_sees_two_elements_trading_places_at_any_distance():
    t = torch.arange(20000, dtype=torch.float32)
    for distance in (1, 8191, 16382, 4096):
        swapped = t.clone()
        swapped[5], swapped[5 + distance] = t[5 + distance], t[5]
        assert checksum(t) != checksum(swapped), distance


# -- the identifier of the weights that goes into a result file -------------------------


def _reference_digest(model) -> str:
    """The definition, written out a second time without the harness."""
    digest = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda item: item[0]):
        digest.update(f"{name}|{param.dtype}|{tuple(param.shape)}|".encode())
        array = param.detach().cpu().numpy()
        digest.update(array.astype(array.dtype.newbyteorder("<")).tobytes())
    return digest.hexdigest()[:16]


def test_weights_digest_is_pinned_byte_for_byte():
    # The identifier is written into result files, so its definition must not drift:
    # name, dtype, shape, then the IEEE-754 bytes, little-endian, in order of name.
    layer = torch.nn.Linear(2, 1)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.5, -2.0]]))
        layer.bias.copy_(torch.tensor([0.25]))
    by_hand = hashlib.sha256(
        b"bias|torch.float32|(1,)|"
        + struct.pack("<f", 0.25)
        + b"weight|torch.float32|(1, 2)|"
        + struct.pack("<2f", 1.5, -2.0)
    ).hexdigest()[:16]
    assert weights_digest(layer) == by_hand == "3f0b67f69c75cff3"


@pytest.mark.parametrize("kind", ["gpt2", "llama-gqa", "phi3", "gemma3"])
def test_weights_digest_is_the_hash_of_the_stored_bytes(kind):
    model = tiny(kind, 3)
    assert weights_digest(model) == _reference_digest(model)
    assert weights_digest(model) == weights_digest(copy.deepcopy(model))


def test_weights_digest_does_not_depend_on_the_number_of_threads():
    # Large enough for torch to add it up in parallel: the float checksums may differ
    # between thread counts, and the digest must not.
    torch.manual_seed(0)
    model = torch.nn.Linear(2048, 1024)
    threads = torch.get_num_threads()
    try:
        digests = set()
        for n in (1, 2, 4):
            torch.set_num_threads(n)
            digests.add(weights_digest(model))
    finally:
        torch.set_num_threads(threads)
    assert len(digests) == 1


def test_weights_digest_sees_every_kind_of_difference():
    model = tiny("gpt2", 3)
    reference = weights_digest(model)
    name, param = next(iter(model.named_parameters()))

    one_bit = copy.deepcopy(model)
    with torch.no_grad():
        flat = next(iter(one_bit.parameters())).view(-1)
        flat[7] = torch.nextafter(flat[7], flat[7] + 1)  # the smallest change a float can make
    assert weights_digest(one_bit) != reference

    swapped = copy.deepcopy(model)
    with torch.no_grad():
        flat = next(iter(swapped.parameters())).view(-1)
        assert flat[3] != flat[900]
        flat[3], flat[900] = flat[900].clone(), flat[3].clone()
    assert weights_digest(swapped) != reference

    signed_zero = copy.deepcopy(model)
    with torch.no_grad():
        flat = next(iter(signed_zero.parameters())).view(-1)
        flat[0] = 0.0
        plus = weights_digest(signed_zero)
        flat[0] = -0.0
    assert weights_digest(signed_zero) != plus  # equal as numbers, different as stored

    assert weights_digest(copy.deepcopy(model).to(torch.float32)) != reference  # another dtype
    assert weights_digest(tiny("gpt2", 4)) != reference  # another model


def test_weights_digest_covers_half_precision_and_does_not_touch_the_model():
    model = tiny("gpt2", 3, dtype=torch.bfloat16)
    before = [p.clone() for p in model.parameters()]
    first = weights_digest(model)
    assert first == weights_digest(model)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
    with torch.no_grad():
        flat = next(iter(model.parameters())).view(-1)
        flat[5] = flat[5] + 1.0
    assert weights_digest(model) != first


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_weights_digest_is_the_same_on_a_gpu():
    model = tiny("gpt2", 3, dtype=torch.float32)
    on_cpu = weights_digest(model)
    assert weights_digest(model.to("cuda")) == on_cpu


def test_mcnemar_does_not_overflow_on_large_tasks():
    base = [0.0] * 1500
    all_gained = stats.mcnemar_exact(base, [1.0] * 1500)
    assert all_gained["gained"] == 1500 and 0.0 <= all_gained["p"] < 1e-300
    half = [1.0] * 750 + [0.0] * 750
    even = stats.mcnemar_exact(half, half[::-1])
    assert (even["gained"], even["lost"]) == (750, 750) and even["p"] == 1.0
    lopsided = stats.mcnemar_exact([0.0] * 1100 + [1.0] * 100, [1.0] * 1100 + [0.0] * 100)
    assert (lopsided["gained"], lopsided["lost"]) == (1100, 100) and lopsided["p"] < 1e-100


def test_bootstrap_with_no_resamples_gives_no_interval():
    assert all(math.isnan(x) for x in stats.bootstrap_ci([1.0, 2.0], n_resamples=0))


def test_a_sham_never_shares_a_key_value_head_with_the_treatment():
    model = tiny("llama-gqa", 1)  # heads 0,1 read key/value head 0; heads 2,3 read head 1
    refs = [PartRef.head(1, 0, with_shared_kv=True)]
    for seed in range(60):
        drawn = random_refs_like(model, refs, seed=seed)
        assert (drawn[0].layer, drawn[0].index) not in {(1, 0), (1, 1)}, seed
        assert drawn[0].with_shared_kv
    # Without the shared key/value head, the neighbour is a fair place for a sham.
    plain = {
        (r.layer, r.index)
        for seed in range(200)
        for r in random_refs_like(model, [PartRef.head(1, 0)], seed=seed)
    }
    assert (1, 1) in plain and (1, 0) not in plain


def test_a_model_whose_layers_differ_in_shape_is_refused():
    model = tiny("llama", 1)
    mlp = model.model.layers[2].mlp
    mlp.gate_proj = torch.nn.Linear(32, 64, bias=False, dtype=torch.float64)
    mlp.up_proj = torch.nn.Linear(32, 64, bias=False, dtype=torch.float64)
    mlp.down_proj = torch.nn.Linear(64, 32, bias=False, dtype=torch.float64)
    with pytest.raises(UnsupportedArchitecture, match="layer 2"):
        detect_layout(model)


def test_layout_is_read_once_per_model():
    model = tiny("gpt2", 1)
    assert detect_layout(model) is detect_layout(model)
    assert detect_layout(tiny("gpt2", 2)) is not detect_layout(model)


def test_logprob_task_takes_token_ids_as_they_are():
    model, tok = tiny("llama", 1), ToyTokenizer()
    data = items(6)
    from_text = LogProbTask(tok, data, batch_size=3)
    as_ids = [
        (
            tok(p, add_special_tokens=True)["input_ids"],
            tok(t, add_special_tokens=False)["input_ids"],
        )
        for p, t in data
    ]
    from_ids = LogProbTask(tok, as_ids, batch_size=3)
    assert torch.equal(from_text.score(model), from_ids.score(model))
    assert from_text.fingerprint() == from_ids.fingerprint()
    mixed = LogProbTask(tok, [(data[0][0], as_ids[0][1])])
    assert mixed.score(model)[0].item() == from_text.score(model)[0].item()
    with pytest.raises(ValueError, match="no tokens"):
        LogProbTask(tok, [("prompt", [])])
