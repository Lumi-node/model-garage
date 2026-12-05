"""Tests that the self-check fails when it should: wrong slicing, and a control that cannot fire."""

import pytest
import torch

from model_garage.surgery import parts, run_selfcheck
from model_garage.surgery.selfcheck import _format, main
from tests.unit._tiny import KINDS, tiny


@pytest.mark.parametrize("kind", KINDS)
def test_selfcheck_passes_and_recompiles(kind):
    report = run_selfcheck(tiny(kind, 3), recompile=True)
    assert report["passed"], _format(report)
    names = [c["check"] for c in report["checks"]]
    assert names.count("head exchange") == 3 and names.count("neuron exchange") == 3
    assert names[-2:] == ["state restored", "recompile"]
    assert "selfcheck: PASS" in _format(report)


@pytest.mark.parametrize("kind", ["gpt2", "llama", "phi3"])
def test_a_wrongly_sliced_head_is_reported(kind, monkeypatch):
    real = parts._key_value_slices

    def wrong_keys_and_values(layout, table, layer, group):
        # Hand each head the keys and values of its neighbour.
        return real(layout, table, layer, (group + 1) % layout.attention.n_kv_heads)

    monkeypatch.setattr(parts, "_key_value_slices", wrong_keys_and_values)
    report = run_selfcheck(tiny(kind, 3))
    assert not report["passed"]
    failed = [c for c in report["checks"] if not c["passed"]]
    assert failed and all(c["check"] == "head exchange" for c in failed)
    assert all(c["invariant"] is False for c in failed)
    assert "selfcheck: FAIL" in _format(report)


def test_an_off_by_one_head_boundary_is_reported(monkeypatch):
    real = parts._query_output_slices

    def shifted(layout, table, layer, head):
        slices = real(layout, table, layer, head)
        moved = []
        for s in slices:
            if s.role != "o":
                moved.append(s)
                continue
            # Shift the output columns by one, wrapping inside the matrix.
            index = tuple(
                r if r is None else ((r[0] + 1) % 32, (r[0] + 1) % 32 + 1) for r in s.index
            )
            moved.append(parts.ParamSlice(s.name, index, s.role))
        return moved

    monkeypatch.setattr(parts, "_query_output_slices", shifted)
    report = run_selfcheck(tiny("llama", 3))
    assert not report["passed"]
    assert any(c["check"] == "coverage" and not c["passed"] for c in report["checks"])


def test_a_control_that_cannot_fire_fails_the_check():
    model = tiny("llama", 3)
    with torch.no_grad():
        model.model.layers[1].mlp.down_proj.weight.zero_()  # every neuron of layer 1 is dead
    report = run_selfcheck(model, layers=[1])
    neuron = next(c for c in report["checks"] if c["check"] == "neuron exchange")
    assert neuron["invariant"] is True
    assert neuron["control_fired"] is False
    assert neuron["passed"] is False and report["passed"] is False


def test_command_line_returns_the_verdict_as_its_exit_code(tmp_path, capsys):
    model = tiny("llama", 3, dtype=torch.float32)
    model.save_pretrained(tmp_path / "model")
    out = tmp_path / "report.json"
    assert main([str(tmp_path / "model"), "--layers", "0", "2", "--out", str(out)]) == 0
    assert "selfcheck: PASS" in capsys.readouterr().out
    assert out.exists()
