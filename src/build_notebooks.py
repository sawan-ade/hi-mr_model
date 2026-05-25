"""
build_notebooks.py
==================
Convert Jupytext-style Python files (# %% markers) to proper .ipynb files.

Usage:
    python build_notebooks.py              # Convert all notebooks
    python build_notebooks.py --nb 02     # Convert single notebook

Run this ONCE after cloning the repo to generate the .ipynb files.
The .py source files are version-control friendly (no JSON noise).
"""

import os
import sys
import json
import argparse
import re

NOTEBOOK_DIR = os.path.join(os.path.dirname(__file__), "notebooks")
IPYNB_DIR    = NOTEBOOK_DIR   # Output .ipynb alongside .py files


def py_to_ipynb(py_path: str, ipynb_path: str) -> None:
    """
    Convert a # %% / # %% [markdown] annotated Python file to .ipynb.

    Cell delimiters:
        # %% [markdown]  → Markdown cell
        # %%             → Code cell
        (file start without delimiter) → First code cell
    """
    with open(py_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Split on cell markers
    # Pattern: line starting with # %% (optionally followed by [markdown] or other tags)
    pattern = re.compile(r"^# %%( \[markdown\])?.*$", re.MULTILINE)
    splits   = list(pattern.finditer(content))

    cells = []

    # Everything before the first marker is a code cell (usually empty or imports)
    if splits:
        preamble = content[:splits[0].start()].strip()
        if preamble:
            cells.append({"type": "code", "source": preamble})
    else:
        # No markers at all — single code cell
        cells.append({"type": "code", "source": content.strip()})
        splits = []

    for i, match in enumerate(splits):
        is_markdown = bool(match.group(1))
        # Content = from end of this marker to start of next (or end of file)
        start = match.end()
        end   = splits[i+1].start() if i + 1 < len(splits) else len(content)
        source = content[start:end].strip()

        if is_markdown:
            # Strip leading # from each line
            md_lines = []
            for line in source.split("\n"):
                if line.startswith("# "):
                    md_lines.append(line[2:])
                elif line == "#":
                    md_lines.append("")
                else:
                    md_lines.append(line)
            cells.append({"type": "markdown", "source": "\n".join(md_lines)})
        else:
            if source:
                cells.append({"type": "code", "source": source})

    # Build nbformat 4 notebook JSON
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
            "colab": {
                "provenance": [],
                "gpuType": "T4",
            },
            "accelerator": "GPU",
        },
        "cells": [],
    }

    for i, cell in enumerate(cells):
        source_lines = cell["source"].split("\n")
        # Add newlines to all lines except the last (nbformat convention)
        source_with_nl = [
            line + "\n" if j < len(source_lines) - 1 else line
            for j, line in enumerate(source_lines)
        ]

        if cell["type"] == "markdown":
            nb["cells"].append({
                "cell_type": "markdown",
                "id": f"md-{i:04d}",
                "metadata": {},
                "source": source_with_nl,
            })
        else:
            nb["cells"].append({
                "cell_type": "code",
                "execution_count": None,
                "id": f"code-{i:04d}",
                "metadata": {},
                "outputs": [],
                "source": source_with_nl,
            })

    with open(ipynb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    print(f"  ✓ {os.path.basename(py_path):35s} → {os.path.basename(ipynb_path)}  ({len(nb['cells'])} cells)")


def main():
    parser = argparse.ArgumentParser(description="Convert AdiVaani .py notebooks to .ipynb")
    parser.add_argument("--nb", type=str, default=None,
                        help="Notebook number to convert (e.g. '02'). Omit for all.")
    args = parser.parse_args()

    py_files = sorted([
        f for f in os.listdir(NOTEBOOK_DIR)
        if f.endswith(".py") and re.match(r"0\d_", f)
    ])

    if args.nb:
        py_files = [f for f in py_files if f.startswith(f"0{args.nb}") or f.startswith(args.nb)]

    if not py_files:
        print("No matching .py notebook files found.")
        return

    print(f"Converting {len(py_files)} notebook(s)...")
    for py_file in py_files:
        py_path    = os.path.join(NOTEBOOK_DIR, py_file)
        ipynb_path = os.path.join(IPYNB_DIR, py_file.replace(".py", ".ipynb"))
        try:
            py_to_ipynb(py_path, ipynb_path)
        except Exception as e:
            print(f"  ✗ {py_file}: {e}")

    print(f"\nDone. .ipynb files created in: {IPYNB_DIR}")
    print("\nTo open in Colab:")
    print("  File → Upload notebook → select the .ipynb file")
    print("\nTo open in JupyterLab/VS Code:")
    print("  Just open the .ipynb file directly.")


if __name__ == "__main__":
    main()
