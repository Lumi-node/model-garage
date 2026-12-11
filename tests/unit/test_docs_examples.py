"""The head swap shown in the README and the quick start is the example script, word for word."""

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


def test_version_is_single_sourced():
    import model_garage
    from model_garage.core.serialization import _toolkit_version

    assert _toolkit_version() == model_garage.__version__
