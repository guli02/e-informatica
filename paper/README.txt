*********************************************************************
*  e-Informatica Software Engineering Journal - paper pack          *
*  Development of an Explainable Adaptive Artificial Intelligence   *
*  Model for Assessing, Forecasting, and Managing Enterprise        *
*  Economic Sustainability in the Context of Digital Transformation *
*********************************************************************

This folder keeps the file set of the journal's AuthorGuide template
(2026) and fills it with the paper.

Files
- README.txt               this file
- eisej_paper.tex          the paper in British English (submit this one)
- eisej_paper.bib          bibliography; every entry with a DOI carries it
- eisej_paper.dist.pdf     compiled eisej_paper.tex
- eisej_paper_ru.tex/.pdf  full Russian translation (same sections, tables,
                           figures and numbers); for the authors, not for submission
- fig_*.pdf                figures, produced by experiments/make_figures.py
- tables/tab_*.tex         table rows produced by experiments/make_tables.py
                           (already pasted into the .tex files)
- cover_letter.txt         draft cover letter with the link to the closest
                           state-of-the-art paper, as the journal requires
- einformatica.cls, IEEEtran_for_EI.bst, *.png, by.pdf, ORCID.pdf
                           unchanged template files
- template_tutorial.*      unchanged template tutorial

How to compile (TeX Live 2023 or newer; needs mwcls, minted + Pygments):
  lualatex -shell-escape eisej_paper.tex
  bibtex eisej_paper
  lualatex -shell-escape eisej_paper.tex
  lualatex -shell-escape eisej_paper.tex
The Russian file needs the CMU fonts (fonts-cmu) and babel-russian.

Replication package: https://doi.org/10.5281/zenodo.24867679 (Zenodo)
Source code: https://github.com/guli02/e-informatica
