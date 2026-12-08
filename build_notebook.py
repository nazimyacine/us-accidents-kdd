"""Assemble the parts/*.py files (jupytext percent format) into the final notebook.

Usage:
    python build_notebook.py                        # full notebook, executed -> Bougadoum_notebook.ipynb
    python build_notebook.py --no-exec              # full notebook, not executed
    python build_notebook.py --test --parts 00,01,03
        # only the listed parts, with RUN_PART_TESTS = True (each part runs its own test block),
        # written to build/test_notebook.ipynb so the final notebook is never touched
"""
import argparse
import os
import sys
from pathlib import Path

import jupytext
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent
PARTS_DIR = ROOT / "parts"
FINAL_NOTEBOOK = ROOT / "Bougadoum_notebook.ipynb"
TEST_NOTEBOOK = ROOT / "build" / "test_notebook.ipynb"


# Function: select_parts
# Goal: list the part files to assemble, in numeric order
# Input: prefixes (list of str or None), e.g. ["00", "01"]; None means every part
# Output: sorted list of Path objects
def select_parts(prefixes):
    files = sorted(PARTS_DIR.glob("[0-9][0-9]_*.py"))  # 00_intro.py, 01_data.py, ...
    if prefixes:
        files = [f for f in files if f.name[:2] in prefixes]
    if not files:
        sys.exit("No part file found.")
    return files


# Function: assemble
# Goal: merge every part into a single notebook
# Input: files (list of Path), test_mode (bool)
# Output: nbformat NotebookNode
def assemble(files, test_mode):
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for f in files:
        part = jupytext.read(f, fmt="py:percent")  # parse "# %%" cells
        nb.cells.extend(part.cells)
        # right after the intro, switch the test flag on when asked
        if test_mode and f.name.startswith("00"):
            nb.cells.append(nbformat.v4.new_code_cell("RUN_PART_TESTS = True  # injected by build_notebook.py --test"))
    return nb


# Function: execute
# Goal: run the notebook top to bottom, like "Restart & Run All"
# Input: nb (NotebookNode)
# Output: executed NotebookNode (raises if a cell fails)
def execute(nb):
    os.environ["NO_DASHBOARD"] = "1"  # the kernel inherits it: main() does not start the web server
    ep = ExecutePreprocessor(timeout=1800, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": str(ROOT)}})  # run from the repo root
    return nb


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-exec", action="store_true", help="assemble without executing")
    parser.add_argument("--test", action="store_true", help="run each part's test block")
    parser.add_argument("--parts", default=None, help="comma-separated prefixes, e.g. 00,01,03")
    args = parser.parse_args()

    prefixes = args.parts.split(",") if args.parts else None
    files = select_parts(prefixes)
    print("Parts:", ", ".join(f.name for f in files))

    nb = assemble(files, args.test)
    if not args.no_exec:
        nb = execute(nb)

    out = TEST_NOTEBOOK if args.test else FINAL_NOTEBOOK
    out.parent.mkdir(exist_ok=True)
    nbformat.write(nb, out)
    print("Written:", out.relative_to(ROOT))
