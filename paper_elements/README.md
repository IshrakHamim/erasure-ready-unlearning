# Paper elements (editable copy of the paper)

A self-contained copy of the SysCon 2027 paper for co-authors to edit. It is generated from `paper/` by
`.venv/bin/python -m src.flatten_paper` (rerun it after any change in `paper/`). `main.pdf` is the compiled result:
8 pages, same text as `paper/main.pdf`. Figures 3-5 here are drawn by `figures/make_figures.py` from the same
numbers as the repo's `figs/`.

| File | What it is |
|---|---|
| `main.tex` | The whole paper in one file: text, tables, the two TikZ figures and the formatted bibliography. All numbers are written out as plain text. |
| `figures/*.pdf` | Figures 3–5, as included by `main.tex`. |
| `figures/*.svg` | The same figures with editable text (Inkscape, Illustrator, Figma). |
| `figures/*.png` | 300-dpi previews of all five figures (for slides and documents). |
| `figures/make_figures.py` | Redraws Figures 3–5. The measured numbers are at the top; labels, colours and sizes are in the functions below them. |
| `refs.bib` | The references as BibTeX, in case you switch from the embedded bibliography to BibTeX. |

## Compile
- **Overleaf:** upload `main.tex` and the `figures/` folder, and keep the default compiler (pdfLaTeX).
- **Local:** run `pdflatex main.tex` twice, or `tectonic main.tex`.

This copy was checked with Tectonic. After any edit, check that the paper is still **8 pages including
references** (the SysCon limit).

## Editing the text
- Every number in the text is plain text here, copied from the measured results. Rephrase freely, but do not change
  a number, a table entry or a claim's scope (e.g. "exact", "at least as accurate") without checking with Ishrak:
  each one is generated from `results/raw/` in the repo.
- One manual layout fix: a `\newpage` line with a `% LAYOUT:` comment in Section VI ends the left column of page 6.
  Delete it as soon as you edit any text before it, then check pages 5-7 for gaps.
- Lines are wrapped at about 120 characters; a single line break is a space in LaTeX, a blank line starts a new
  paragraph, and `%` starts a comment.

## Where to edit
| Figure | Source | Placement in `main.tex` |
|---|---|---|
| Fig. 1, architecture | TikZ code in `main.tex` (section IV) | `\begin{figure}[t]` |
| Fig. 2, placement policies | TikZ code in `main.tex` (section IV) | `\begin{figure}[t]` |
| Fig. 3, original-system audit | `figures/original_audit.pdf` ← `make_figures.py` | section VI |
| Fig. 4, TTC per class | `figures/per_class_ttc.pdf` ← `make_figures.py` | section VI |
| Fig. 5, accuracy vs. TTC | `figures/pareto.pdf` ← `make_figures.py` | section VI |

To move a figure, move its `\begin{figure}...\end{figure}` block in the text, or change `[t]` (top of the
column) to `[b]` (bottom) or `[h]` (here). For a figure that spans both columns, use `figure*`. Width is set by
`\includegraphics[width=0.8\columnwidth]` (Fig. 5: `0.84\columnwidth`).

To change a chart, edit `figures/make_figures.py` and run `python3 make_figures.py` inside `figures/`
(needs `pip install matplotlib numpy`). It rewrites the PDF, SVG and PNG files. If you edit a chart's SVG by hand
instead, export it as a PDF under the same name. The `*_preview` images of Figures 1–2 are only pictures; the TikZ
code in `main.tex` is the real source.

## Keep in sync
The repo's `paper/` folder is still the main source: its numbers are generated from `results/raw/`. Edits made here
must be carried back to `paper/` (or the other way round) before submission, so the two copies don't diverge.
