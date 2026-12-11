"""The garage command line, run in process on GPT-2."""

import pytest
from typer.testing import CliRunner

import model_garage
from model_garage.cli.app import app

runner = CliRunner()


def run(*args):
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


def test_version():
    assert model_garage.__version__ in run("--version")


def test_open_prints_the_model_card():
    out = run("open", "gpt2", "--device", "cpu")
    assert "GPT2LMHeadModel" in out
    assert "124,439,808" in out


@pytest.mark.parametrize("args", [("--all",), ()])
def test_extract_lists_every_component(args):
    out = run("extract", "gpt2", *args)
    assert "51 extractable components" in out
    assert "self_attention.6" in out
    assert "feed_forward.11" in out


def test_extract_one_layer():
    out = run("extract", "gpt2", "--layer", "6")
    assert "4 components from layer 6" in out
    assert "self_attention: 2,362,368 params" in out


def test_extract_one_component_to_a_directory(tmp_path):
    out = run(
        "extract", "gpt2", "--layer", "6", "--component", "self_attention", "-o", str(tmp_path)
    )
    assert "Extracted self_attention.6" in out
    assert (tmp_path / "self_attention.6.pt").exists()


def test_analyze_prints_one_row_per_layer():
    out = run("analyze", "gpt2", "--prompt", "The meaning of life is")
    assert "Activation Analysis" in out
    assert "Sparsity" in out
