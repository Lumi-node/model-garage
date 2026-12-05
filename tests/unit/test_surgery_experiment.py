"""
Tests for the experiment runner.

Half of these break something on purpose (an edit that is never applied, a scorer that
scores another model, an edit that touches a weight it did not declare) and check that
the runner reports the result as invalid. A check that cannot fail proves nothing.
"""

import copy
import json

import pytest
import torch

from model_garage.surgery import (
    CallableTask,
    ChoiceTask,
    Experiment,
    LogProbTask,
    NoiseEdit,
    PartRef,
    SurgeryIntegrityError,
    SwapEdit,
    location_shams,
    noise_shams,
)
from model_garage.surgery.parts import param_table
from tests.unit._tiny import ToyTokenizer, items, states_equal, tiny


def _experiment(model, task=None, **kwargs):
    task = task or LogProbTask(ToyTokenizer(), items(12), batch_size=4)
    return Experiment(model, task, name="test", part="attention_layer", operation="swap", **kwargs)


@pytest.mark.parametrize("kind", ["gpt2", "llama-gqa", "phi3", "gemma3"])
def test_a_full_run_has_every_arm_and_leaves_the_model_untouched(kind, tmp_path):
    donor, target = tiny(kind, 1), tiny(kind, 2)
    original = copy.deepcopy(target)
    refs = [PartRef.attention(1)]
    treatment = SwapEdit(donor, refs, donor_name="donor")
    shams = location_shams(donor, target, refs, n=2, seed=0) + noise_shams(
        target, treatment, n=2, seed=0
    )
    result = _experiment(target, source="donor", target="target").run(
        treatment, shams=shams, folds=3, recompile=True
    )

    assert result.valid, result.checks
    assert result.checks["failed"] == []
    assert result.checks["baseline_repeatable"] and result.noise_floor == 0.0
    assert result.checks["treatment_changed_weights"] and result.checks["treatment_changed_outputs"]
    assert result.evidence == {
        "n_items": 12,
        "seeds": 1,  # one run of a deterministic edit; folds are not seeds
        "replication": result.evidence["replication"],
        "item_folds": 3,
        "fold_sign_consistent": result.stats["fold_sign_consistent"],
        "deterministic": True,
        "baseline": True,
        "sham_control": True,
        "readback": True,
        "identity": True,
        "recompile": True,
        "trained": False,
    }
    assert "not counted as seeds" in result.evidence["replication"]
    assert result.checks["shams_that_changed_nothing"] == 0
    assert states_equal(target, original)

    # The identity arm scored exactly what the baseline scored.
    assert torch.equal(result.identity.scores, result.baseline.scores)
    assert result.identity.probe_max_abs_diff == 0.0
    assert not torch.equal(result.treatment.scores, result.baseline.scores)

    pooled = result.stats["pooled"]
    assert pooled["effect"] == pytest.approx(
        (result.treatment.scores - result.baseline.scores).mean().item()
    )
    assert pooled["ci95"][0] <= pooled["effect"] <= pooled["ci95"][1]
    assert len(pooled["sham_effect_values"]) == 4
    assert 1 / 5 <= pooled["p_vs_shams"] <= 1.0
    assert len(result.stats["folds"]) == 3
    assert sum(f["n_items"] for f in result.stats["folds"]) == 12

    path = result.save(tmp_path / "out" / "result.json")
    saved = json.loads(path.read_text())
    assert saved["schema"] == "model-garage.surgery.result/1"
    assert saved["valid"] is True
    assert saved["evidence"]["seeds"] == 1 and saved["evidence"]["item_folds"] == 3
    assert len(saved["arms"]["treatment"]["scores"]) == 12
    assert saved["arms"]["treatment"]["readback_after_scoring"]["ok"] is True
    assert "valid: True" in result.summary()


def test_binary_tasks_get_mcnemar():
    donor, target = tiny("llama", 1), tiny("llama", 2)
    data = [(f"question {i}", [" yes", " no", " maybe"], i % 3) for i in range(10)]
    task = ChoiceTask(ToyTokenizer(), data)
    result = _experiment(target, task).run(SwapEdit(donor, [PartRef.whole_layer(0)]))
    assert result.valid
    assert set(result.stats["pooled"]["mcnemar"]) == {"gained", "lost", "p"}
    assert result.evidence["sham_control"] is False and result.evidence["seeds"] == 1
    assert result.evidence["item_folds"] == 1


@pytest.mark.parametrize("alpha", [1.0, 0.0])
def test_a_treatment_that_changes_nothing_is_not_a_valid_result(alpha):
    # Donor identical to the target, or a blend of zero: every arm runs cleanly and the
    # effect is exactly 0. Without this rule that would be a "valid" null with read-back.
    target = tiny("llama", 2)
    donor = copy.deepcopy(target) if alpha == 1.0 else tiny("llama", 1)
    refs = [PartRef.attention(1)]
    result = _experiment(target).run(SwapEdit(donor, refs, alpha=alpha), folds=2)
    assert not result.valid
    assert result.checks["failed"] == ["treatment_changed_weights"]
    assert result.evidence["readback"] is False
    assert result.stats["pooled"]["effect"] == 0.0
    assert "nothing was tested" in result.summary()


def test_shams_that_change_nothing_are_not_counted_as_controls():
    # The donor differs from the target in one layer only (like a fine-tune that left
    # the other layers frozen), so the same swap at any other layer is a no-op.
    target = tiny("llama", 2)
    donor = copy.deepcopy(target)
    refs = [PartRef.attention(1)]
    NoiseEdit(refs, relative=0.3, seed=0).apply(donor)
    treatment = SwapEdit(donor, refs)
    idle = location_shams(donor, target, refs, n=5, seed=0)
    assert len(idle) == 2

    only_idle = _experiment(target).run(treatment, shams=idle)
    assert only_idle.valid
    assert only_idle.checks["shams_that_changed_nothing"] == 2
    assert only_idle.evidence["sham_control"] is False
    assert "sham_effects" not in only_idle.stats["pooled"]
    assert "2 changed nothing and are not counted" in only_idle.summary()

    mixed = _experiment(target).run(treatment, shams=idle + noise_shams(target, treatment, n=3))
    assert mixed.checks["shams_that_changed_nothing"] == 2
    assert mixed.evidence["sham_control"] is True
    assert len(mixed.stats["pooled"]["sham_effect_values"]) == 3


def test_folds_do_not_buy_seeds():
    donor, target = tiny("llama", 1), tiny("llama", 2)
    for folds in (1, 2, 4):
        result = _experiment(target).run(SwapEdit(donor, [PartRef.mlp(0)]), folds=folds)
        assert result.evidence["seeds"] == 1
        assert result.evidence["item_folds"] == folds


def test_the_model_keeps_its_training_mode_even_when_the_run_fails():
    donor, target = tiny("llama", 1), tiny("llama", 2)
    target.train()
    crash = CallableTask("crash", 12, lambda model: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        _experiment(target, crash).run(SwapEdit(donor, [PartRef.mlp(0)]))
    assert target.training is True
    _experiment(target).run(SwapEdit(donor, [PartRef.mlp(0)]))
    assert target.training is True


# -- mutation tests: break one thing, the result must say so --------------------------


class NeverApplied(SwapEdit):
    """Claims to swap, but puts the original weights straight back."""

    def apply(self, model):
        receipt = super().apply(model)
        table = param_table(model)
        with torch.no_grad():
            for target_slice, old in self._backup:
                target_slice.view(table).copy_(old)
        return receipt


def test_an_edit_that_was_never_applied_is_caught_by_the_readback():
    donor, target = tiny("llama", 1), tiny("llama", 2)
    result = _experiment(target).run(NeverApplied(donor, [PartRef.attention(1)]))
    assert not result.valid
    assert "treatment_readback" in result.checks["failed"]
    assert result.evidence["readback"] is False
    # Without the read-back this would have looked like a clean null result.
    assert result.stats["pooled"]["effect"] == 0.0
    assert "failed: treatment_readback" in result.summary()


def test_a_scorer_that_scores_another_model_is_caught():
    donor, target = tiny("llama", 1), tiny("llama", 2)
    bystander = copy.deepcopy(target)
    inner = LogProbTask(ToyTokenizer(), items(12), batch_size=4)
    wrong_model = CallableTask("wrong-model", 12, lambda model: inner.score(bystander))
    result = _experiment(target, wrong_model).run(SwapEdit(donor, [PartRef.attention(1)]))
    assert not result.valid
    assert "treatment_modules_ran" in result.checks["failed"]
    assert result.treatment.module_calls == {"model.layers.1.self_attn": 0}
    assert result.evidence["readback"] is False


def test_a_scorer_that_resets_the_weights_is_caught_after_scoring():
    donor, target = tiny("llama", 1), tiny("llama", 2)
    pristine = copy.deepcopy(target).state_dict()
    inner = LogProbTask(ToyTokenizer(), items(12), batch_size=4)

    def reload_then_score(model):
        model.load_state_dict(pristine)
        return inner.score(model)

    task = CallableTask("reloads", 12, reload_then_score)
    result = _experiment(target, task).run(SwapEdit(donor, [PartRef.attention(1)]))
    assert not result.valid
    assert result.treatment.readback_after_apply["ok"] is True
    assert result.treatment.readback_after_scoring["ok"] is False
    assert "treatment_readback" in result.checks["failed"]


class TouchesMore(SwapEdit):
    """Also changes a weight outside the part it declares, and restores it on revert."""

    def apply(self, model):
        receipt = super().apply(model)
        with torch.no_grad():
            model.lm_head.weight[0, 0] += 1.0
        return receipt

    def revert(self, model):
        with torch.no_grad():
            model.lm_head.weight[0, 0] -= 1.0
        super().revert(model)


def test_an_edit_that_changes_a_weight_it_did_not_declare_is_caught():
    donor, target = tiny("llama", 1, dtype=torch.float32), tiny("llama", 2, dtype=torch.float32)
    with torch.no_grad():
        target.lm_head.weight[0, 0] = 1.0  # so that +1 then -1 restores it exactly
    result = _experiment(target).run(TouchesMore(donor, [PartRef.attention(1)]))
    assert not result.valid
    assert "no_undeclared_changes" in result.checks["failed"]
    assert result.treatment.undeclared_changes == ["lm_head.weight"]

    # The cheaper mode cannot see it, and says which mode it ran in.
    quick = _experiment(target, verify_state="touched").run(
        TouchesMore(donor, [PartRef.attention(1)])
    )
    assert quick.checks["no_undeclared_changes"] is None
    assert quick.env["verify_state"] == "touched"


class LeavesAMess(SwapEdit):
    """Its revert forgets one weight."""

    def revert(self, model):
        super().revert(model)
        with torch.no_grad():
            model.model.layers[1].self_attn.q_proj.weight[0, 0] += 1.0


@pytest.mark.parametrize("verify_state", ["full", "touched"])
def test_a_model_left_modified_stops_the_experiment(verify_state):
    donor, target = tiny("llama", 1), tiny("llama", 2)
    with pytest.raises(SurgeryIntegrityError, match="not back to its original state"):
        _experiment(target, verify_state=verify_state).run(
            LeavesAMess(donor, [PartRef.attention(1)])
        )


def test_a_failing_scorer_still_reverts_the_edit():
    donor, target = tiny("llama", 1), tiny("llama", 2)
    original = copy.deepcopy(target)
    calls = {"n": 0}
    inner = LogProbTask(ToyTokenizer(), items(12), batch_size=4)

    def fails_on_the_treatment(model):
        calls["n"] += 1
        if calls["n"] == 4:  # baseline, repeat, identity, then the treatment
            raise RuntimeError("scorer crashed")
        return inner.score(model)

    with pytest.raises(RuntimeError, match="scorer crashed"):
        _experiment(target, CallableTask("crashes", 12, fails_on_the_treatment)).run(
            SwapEdit(donor, [PartRef.attention(1)])
        )
    assert states_equal(target, original)


def test_a_noisy_scorer_is_reported_with_its_noise_floor():
    donor, target = tiny("llama", 1), tiny("llama", 2)
    inner = LogProbTask(ToyTokenizer(), items(12), batch_size=4)
    generator = torch.Generator().manual_seed(0)

    def noisy(model):
        return inner.score(model) + 1e-3 * torch.randn(12, generator=generator, dtype=torch.float64)

    result = _experiment(target, CallableTask("noisy", 12, noisy)).run(
        SwapEdit(donor, [PartRef.attention(1)])
    )
    assert result.checks["baseline_repeatable"] is False
    assert result.noise_floor > 0.0


def test_scorers_must_return_one_finite_score_per_item():
    target = tiny("llama", 2)
    donor = tiny("llama", 1)
    short = CallableTask("short", 12, lambda model: [0.0] * 11)
    with pytest.raises(ValueError, match="11 scores for 12 items"):
        _experiment(target, short).run(SwapEdit(donor, [PartRef.mlp(0)]))
    nan = CallableTask("nan", 12, lambda model: [float("nan")] * 12)
    with pytest.raises(ValueError, match="not a finite number"):
        _experiment(target, nan).run(SwapEdit(donor, [PartRef.mlp(0)]))


def test_folds_need_enough_items():
    donor, target = tiny("llama", 1), tiny("llama", 2)
    with pytest.raises(ValueError, match="folds"):
        _experiment(target).run(SwapEdit(donor, [PartRef.mlp(0)]), folds=7)
    with pytest.raises(ValueError):
        _experiment(target).run(SwapEdit(donor, [PartRef.mlp(0)]), folds=0)


def test_folds_are_disjoint_and_cover_every_item():
    folds = Experiment._folds(25, 4, seed=0)
    joined = torch.cat(folds).sort().values
    assert joined.tolist() == list(range(25))
    assert [len(f) for f in folds] == [7, 6, 6, 6]
    assert not torch.equal(folds[0], Experiment._folds(25, 4, seed=1)[0])
