"""Append cells to the END of the notebook without touching any existing cell or output.

Usage:  python tools/add_cells.py cells.json
cells.json = a list of {"type": "markdown" | "code", "source": "<text>" or "@path/to/file"}.
"@path" reads the cell text from a file (relative to cells.json), handy for code tested locally first.
"""
import json
import secrets
import sys
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent.parent / "Gittens_FP2_Probabilistic_LSTM.ipynb"


def to_lines(text):
    lines = text.strip("\n").split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def main(spec_path):
    spec_path = Path(spec_path)
    nb = json.loads(NOTEBOOK.read_text())
    before = len(nb["cells"])
    for cell in json.loads(spec_path.read_text()):
        text = cell["source"]
        if text.startswith("@"):
            text = (spec_path.parent / text[1:]).read_text()
        new = {"cell_type": cell["type"], "metadata": {"id": secrets.token_urlsafe(9)[:12]}, "source": to_lines(text)}
        if cell["type"] == "code":
            new.update({"execution_count": None, "outputs": []})
        nb["cells"].append(new)
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, separators=(",", ":")))
    print(f"cells: {before} -> {len(nb['cells'])}")


if __name__ == "__main__":
    main(sys.argv[1])
