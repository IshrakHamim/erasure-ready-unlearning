"""Regenerate paper_elements/: a self-contained, editable single-file copy of paper/ (for co-authors / Overleaf).

- inlines every \\input{sections/..} and \\input{tables/..}
- replaces every macro from paper/generated/macros.tex by its value (numbers as plain text), mimicking TeX's
  space handling after a control word (so the text renders exactly as paper/main.pdf)
- embeds the formatted bibliography (paper/main.bbl) instead of \\bibliography{refs}
- redraws the TikZ previews of Figs. 1-2; with --figs also copies figs/*.pdf (Figs. 3-5) + PNG previews
Usage: .venv/bin/python -m src.flatten_paper   [--figs]   (needs tectonic, pdftoppm)
"""
import re
import tempfile
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "paper"
OUT = ROOT / "paper_elements"


def macros():
    m = {}
    for line in (P / "generated" / "macros.tex").read_text().splitlines():
        r = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", line)
        if r:
            m[r.group(1)] = r.group(2)
    return m


def inline(text):
    def sub(mt):
        name = mt.group(1)
        f = P / (name if name.endswith(".tex") else name + ".tex")
        return inline(f.read_text()).rstrip("\n")
    return re.sub(r"\\input\{((?:sections|tables)/[^}]+)\}", sub, text)


def expand(text, m):
    for name in sorted(m, key=len, reverse=True):
        val = m[name].replace("\\", "\\\\")
        text = re.sub(r"\\" + name + r"\{\}", val, text)
        # TeX skips spaces (and one end of line) after a control word
        text = re.sub(r"\\" + name + r"(?![A-Za-z])[ \t]*(?:\n[ \t]*(?=\S))?", val, text)
    return text


def main():
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    src = (P / "main.tex").read_text()
    src = src.replace("\\InputIfFileExists{generated/macros.tex}{}{}\n", "")
    src = re.sub(r"% Numbers in the text come from generated/macros.tex.*\n", "", src)
    src = inline(src)
    src = expand(src, macros())
    left = re.findall(r"\\(?:Sthree|Szero|Ds|Route|Frozen|Noisy|Ruler|Scale|Budget|Gate|Mps|Old)[A-Za-z]*", src)
    assert not left, f"unexpanded macros: {sorted(set(left))[:10]}"
    pass
    with tempfile.TemporaryDirectory() as td:  # tectonic drops main.bbl unless intermediates are kept
        subprocess.run(["tectonic", "-X", "compile", "--keep-intermediates", "--outdir", td, "main.tex"], cwd=P,
                       check=True, capture_output=True)
        bbl = (Path(td) / "main.bbl").read_text()
    src = src.replace("\\bibliographystyle{IEEEtran}\n\\bibliography{refs}", bbl.strip())
    figs = sorted(set(re.findall(r"\{\.\./figs/([^}]+)\.pdf\}", src)))
    src = src.replace("{../figs/", "{figures/")
    head = (f"% Self-contained LaTeX source of the paper (snapshot of erasure-ready-unlearning, commit {commit} + this regeneration).\n"
            "% Compile: pdflatex main.tex (twice; or upload this file + the figures/ folder to Overleaf), or tectonic main.tex.\n"
            "% Figures 1-2 are TikZ drawings below; Figures 3-5 are figures/*.pdf (drawn by src/plots.py in the repo).\n"
            "% All numbers are written out as plain text. IEEE SysCon limit: 8 pages including references.\n")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "main.tex").write_text(head + src)
    shutil.copy(P / "refs.bib", OUT / "refs.bib")
    # Figures 3-5: paper_elements keeps its own editable copies drawn by figures/make_figures.py (same data);
    # copy the repo's PDFs only when --figs is given (e.g. after the plotted data changed).
    import sys
    if "--figs" in sys.argv:
        for f in figs:
            shutil.copy(ROOT / "figs" / f"{f}.pdf", OUT / "figures" / f"{f}.pdf")
            subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(OUT / "figures" / f"{f}.pdf"),
                            str(OUT / "figures" / f)], check=False)
    # previews of the two TikZ figures (standalone compile with the paper's fonts and libraries)
    pre = src.split("\\begin{document}")[0]
    pre = pre.replace("\\documentclass[conference]{IEEEtran}", "\\documentclass[border=2pt]{standalone}")
    pre = pre.replace("\\IEEEoverridecommandlockouts\n", "").replace("\\usepackage{cite}\n", "")
    tikz = re.findall(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", src, flags=re.S)
    for name, body in zip(("fig1_architecture_preview", "fig2_placement_preview"), tikz):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / f"{name}.tex").write_text(pre + "\\begin{document}\n" + body + "\n\\end{document}\n")
            r = subprocess.run(["tectonic", "-X", "compile", f"{name}.tex"], cwd=td, capture_output=True, text=True)
            if r.returncode == 0:
                shutil.copy(Path(td) / f"{name}.pdf", OUT / "figures" / f"{name}.pdf")
                subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(OUT / "figures" / f"{name}.pdf"),
                                str(OUT / "figures" / name)], check=False)
            else:
                print("preview failed:", name, r.stderr[-500:])
    print("wrote", OUT / "main.tex", "figures:", figs)


if __name__ == "__main__":
    main()
