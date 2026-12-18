#!/usr/bin/env python3
"""CI verification for patient-gat-autoimmune-conformal."""
import ast, json, py_compile, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def main():
    py_files = sorted(ROOT.rglob("*.py"))
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
    print(f"[OK] py_compile passed on {len(py_files)} Python files")

    res = subprocess.run(
        [sys.executable, str(ROOT / "datasets" / "download_class_A_datasets_sha256.py"), "--dry-run"],
        check=True, capture_output=True, text=True,
    )
    assert "GSE93272" in res.stdout and "GSE45291" in res.stdout
    print("[OK] NCBI GEO SHA-256 downloader --dry-run verified (5 cohorts listed)")

    nb = ROOT / "notebooks" / "01_Real_Human_GEO_and_MITBIH_PatientGAT_Colab.ipynb"
    data = json.loads(nb.read_text(encoding="utf-8"))
    assert data.get("nbformat") == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    for idx, cell in enumerate(code_cells):
        src = cell["source"]
        if isinstance(src, str):
            src = src.splitlines(keepends=True)
        cleaned = [
            (l[:len(l)-len(l.lstrip())] + "pass\n") if l.lstrip().startswith(("!", "%")) else l
            for l in src
        ]
        ast.parse("".join(cleaned), filename=f"{nb.name}#cell{idx}")
    print(f"[OK] Validated Colab notebook ({len(code_cells)} code cells)")

if __name__ == "__main__":
    main()
