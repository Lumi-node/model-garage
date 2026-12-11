#!/usr/bin/env python3
"""Run the Python examples in the README, the documentation and the notebooks.

Each page's ``python`` blocks are run in order, in one namespace, in an empty working
directory, the way a reader would paste them. A block that raises fails the check. A
notebook's code cells are run the same way, without their ``%`` and ``!`` lines.

    python scripts/check_docs_examples.py              # README, getting started, guides, notebooks
    python scripts/check_docs_examples.py docs/guides/surgery.md

A page that reads a file another example writes says so in a comment, and that example is
run first, in the page's working directory:

    <!-- docs-check: run examples/06_head_swap.py -->

The examples download three small public models (gpt2, distilgpt2, lvwerra/gpt2-imdb) and
run on a CPU.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import runpy
import subprocess
import sys
import tempfile
import textwrap
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOCK = re.compile(r"```python\n(.*?)\n[ \t]*```", re.S)
SETUP = re.compile(r"<!--\s*docs-check:\s*run\s+(\S+)\s*-->")


def default_pages() -> list[Path]:
    pages = [ROOT / "README.md"]
    pages += sorted((ROOT / "docs" / "getting-started").glob("*.md"))
    pages += sorted((ROOT / "docs" / "guides").glob("*.md"))
    pages = [p for p in pages if BLOCK.search(p.read_text())]
    return pages + sorted((ROOT / "examples").glob("*.ipynb"))


def page_blocks(page: Path) -> list[str]:
    """The code of a page, block by block: fenced blocks, or a notebook's code cells."""
    if page.suffix != ".ipynb":
        return [textwrap.dedent(b) for b in BLOCK.findall(page.read_text())]
    blocks = []
    for cell in json.loads(page.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        lines = "".join(cell["source"]).splitlines()
        code = [line for line in lines if not line.lstrip().startswith(("%", "!"))]
        if any(line.strip() for line in code):
            blocks.append("\n".join(code))
    return blocks


def run_page(page: Path) -> int:
    """Run one page's blocks in this process. Returns the number that failed."""
    for script in [] if page.suffix == ".ipynb" else SETUP.findall(page.read_text()):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(ROOT / script), run_name="__main__")
        except Exception as error:
            print(f"  FAIL  setup {script}: {type(error).__name__}: {str(error)[:300]}")
            return 1
        print(f"  ok    setup {script}")
    blocks = page_blocks(page)
    namespace: dict = {"__name__": "__docs__"}
    failed = 0
    for number, block in enumerate(blocks, 1):
        label = f"{page.name} block {number}"
        printed = io.StringIO()
        try:
            with contextlib.redirect_stdout(printed):
                exec(compile(block, label, "exec"), namespace)
        except Exception as error:
            failed += 1
            frames = [f for f in traceback.extract_tb(error.__traceback__) if f.filename == label]
            line = frames[-1].lineno if frames else None
            source = block.splitlines()[line - 1].strip() if line else ""
            print(f"  FAIL  block {number}, line {line}: {source}")
            print(f"        {type(error).__name__}: {str(error)[:300]}")
        else:
            print(f"  ok    block {number} ({len(block.splitlines())} lines)")
    return failed


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "--one":
        return 1 if run_page(Path(argv[1])) else 0

    pages = [Path(a).resolve() for a in argv] or default_pages()
    bad = []
    for page in pages:
        print(f"{page.relative_to(ROOT) if page.is_relative_to(ROOT) else page}", flush=True)
        started = time.time()
        with tempfile.TemporaryDirectory() as workdir:
            code = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--one", str(page)],
                cwd=workdir,
                env={**os.environ, "TRANSFORMERS_VERBOSITY": "error", "MPLBACKEND": "Agg"},
            ).returncode
        print(f"  {time.time() - started:.0f} s", flush=True)
        if code:
            bad.append(page.name)
    if bad:
        print(f"\nexamples failed in: {', '.join(bad)}")
        return 1
    print(f"\nevery example ran: {len(pages)} pages")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
