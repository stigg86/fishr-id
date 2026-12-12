#!/usr/bin/env python3
"""Convert a percent-format .py notebook (# %% cells) into a .ipynb.

    python tools/py2ipynb.py notebooks/train_kaggle.py

Writes notebooks/train_kaggle.ipynb next to the source. The .py file is the
one to edit and review; the .ipynb is generated for Kaggle's importer.
"""

import json
import sys
from pathlib import Path


def convert(src: Path) -> dict:
    cells, cur, kind = [], [], None

    def flush():
        if kind is None:
            return
        lines = cur[:]
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#")
                     for l in lines]
        if not lines:
            return
        text = [l + "\n" for l in lines]
        text[-1] = text[-1].rstrip("\n")
        cell = {"cell_type": kind, "metadata": {}, "source": text}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    header = True
    for line in src.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            if not header:
                flush()
            header = False
            kind = "markdown" if "[markdown]" in line else "code"
            cur = []
        elif not header:
            cur.append(line)
    flush()
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "gpu", "isInternetEnabled": True},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    src = Path(sys.argv[1])
    nb = convert(src)
    dst = src.with_suffix(".ipynb")
    dst.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"wrote {dst} ({len(nb['cells'])} cells)")
