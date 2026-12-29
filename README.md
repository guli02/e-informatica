# Replication packages of the Elebesova et al. studies

* **`fsamt/`: Domain-informed metamorphic testing of hybrid econometric and machine-learning
  financial assessment software (mutation analysis on Kyrgyz Stock Exchange disclosure data).**
  See [`fsamt/README.md`](fsamt/README.md).
* Root folders (`xaes/`, `experiments/`, ...): the earlier XAES study, archived on Zenodo
  (https://doi.org/10.5281/zenodo.25004533). The Polish data in `data/polish` are used by both.

---

# XAES — Explainable Adaptive AI for Enterprise Economic Sustainability

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25004533.svg)](https://doi.org/10.5281/zenodo.25004533)


Replication package for the article

> G. Elebesova, A. Dzhekshenova, G. Kenenbaeva, V. Zhamalova, C. Askarova and N. Usupova, *Development of an
> Explainable Adaptive Artificial Intelligence Model for Assessing, Forecasting, and Managing
> Enterprise Economic Sustainability in the Context of Digital Transformation: Regression Testing
> and Robust Recourse for Evolving ML Components*, submitted to the e-Informatica Software
> Engineering Journal.

XAES is an open-source decision-support component that (i) scores the probability that an
enterprise falls into financial distress within h = 1, 2 or 3 years, (ii) adapts to concept
drift with an ADWIN-controlled time-decay retraining scheme, (iii) explains every score with
exact TreeSHAP and monitors how stable those explanations are over time, and (iv) proposes
short counterfactual "management plans" whose robustness to the next model update is measured.

## Repository layout

```
xaes/                    library code
  data.py                loaders, SHA-256 checks, integrity tests, multi-horizon targets
  models.py              XGBoost core, logistic baseline, time-decay weights, ADWIN controller
  explain.py             TreeSHAP, Kendall-tau rank stability, attribution shift
  recourse.py            SHAP-guided counterfactual search with safety margin, effort, repair
  updatetest.py          update gate: explanation-regression, alert-churn and recourse-regression oracles
  metrics.py             ROC-AUC, PR-AUC, Brier, ECE, recall@5%FPR, Cliff's delta, A12, Holm
experiments/
  run_us_prequential.py  Experiment 1: year-by-year prequential evaluation (American data)
  run_ablation.py        Ablation/sensitivity of the update rule (ADWIN switch, half-lives)
  run_polish_cv.py       Experiment 2: 10-fold CV and horizon shift (Polish data)
  run_update_testing.py  Experiment 3: 42 yearly releases, update oracles, margin-aware recourse, repair
  analyse.py             Friedman, Wilcoxon + Holm, A12, recourse and SHAP summaries
  analyse_update.py      gate statistics, McNemar for margins, threshold sensitivity
  make_tables.py         LaTeX tables of the paper, generated from results/
  make_figures.py        all figures of the paper (PDF)
tests/                   15 unit, property and metamorphic tests (pytest)
scripts/                 data download + checksums
data/                    the two CC BY 4.0 datasets (see data/README.md)
results/                 every number reported in the paper (CSV/JSON)
figures/                 every figure in the paper
tables/                  every table in the paper (LaTeX rows)
```

## Reproduce everything (a few minutes on a 2-core machine)

```bash
python -m pip install -r requirements.txt
python -m pytest -q --cov=xaes tests
python experiments/run_us_prequential.py
python experiments/run_ablation.py
python experiments/run_polish_cv.py
python experiments/run_update_testing.py
python experiments/analyse.py
python experiments/analyse_update.py
python experiments/make_tables.py
python experiments/make_figures.py
```

All random seeds are fixed (`SEED = 42`); a second run of `run_us_prequential.py` reproduced
all result files byte for byte. The results in `results/` were produced with Python 3.13
and the package versions pinned in `requirements.txt`.

## Data and licences

* American bankruptcy dataset — G. Lombardo et al., *Future Internet* 14(8):244, 2022,
  doi:10.3390/fi14080244; file taken from github.com/sowide/bankruptcy_dataset at commit
  8bcd8db; licence CC BY 4.0.
* Polish companies bankruptcy data — S. Tomczak, UCI Machine Learning Repository, 2016,
  doi:10.24432/C5F600; licence CC BY 4.0.

Code: MIT licence (see `LICENSE`).

## Note on tools

Parts of the code were written with the help of an AI assistant (Claude, Anthropic) and were
reviewed by the authors; all modules are covered by the tests in `tests/`.

## Archived version

Version 1.1.0, used in the article (update gate, margin-aware recourse, Experiment 3), is archived on
Zenodo: https://doi.org/10.5281/zenodo.25004533. The earlier version 1.0.0 is https://doi.org/10.5281/zenodo.24867679.
