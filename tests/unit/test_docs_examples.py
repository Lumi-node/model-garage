"""The head swap shown in the README, the quick start and the notebook is the example script."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "06_head_swap.py"


def _example_body() -> str:
    return EXAMPLE.read_text().split('"""\n\n', 1)[1].rstrip()


@pytest.mark.parametrize("page", ["README.md", "docs/getting-started/quick-start.md"])
def test_page_shows_the_example_script(page):
    path = ROOT / page
    if not path.exists():  # a source distribution carries no docs
        pytest.skip(f"{page} is not in this tree")
    assert _example_body() in path.read_text()


def test_notebook_is_the_example_script():
    """Every line of the example is in the notebook's code cells, in the same order."""
    path = ROOT / "examples" / "quick_start.ipynb"
    if not path.exists():
        pytest.skip("the notebook is not in this tree")
    cells = json.loads(path.read_text())["cells"]
    lines = iter(
        line
        for cell in cells
        if cell["cell_type"] == "code"
        for line in "".join(cell["source"]).splitlines()
    )
    wanted = [line for line in _example_body().splitlines() if line.strip()]
    missing = [line for line in wanted if line not in lines]
    assert not missing, f"not in the notebook, or out of order: {missing[:3]}"


def test_notebook_was_run_without_errors():
    """The notebook is published with its outputs, and none of them is an error."""
    path = ROOT / "examples" / "quick_start.ipynb"
    if not path.exists():
        pytest.skip("the notebook is not in this tree")
    cells = [c for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]
    outputs = [out for cell in cells for out in cell["outputs"]]
    assert any("image/png" in out.get("data", {}) for out in outputs), "the chart is missing"
    assert not [out for out in outputs if out["output_type"] == "error"]


def test_version_is_single_sourced():
    import model_garage
    from model_garage.core.serialization import _toolkit_version

    assert _toolkit_version() == model_garage.__version__
