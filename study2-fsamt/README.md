# FSA-MT: domain-informed metamorphic testing of hybrid financial assessment software

Replication package for the article

> G. Elebesova, A. Dzhekshenova, G. Kenenbaeva, V. Zhamalova, C. Askarova and N. Usupova,
> *Domain-Informed Metamorphic Testing of Hybrid Econometric and Machine-Learning Financial
> Assessment Software: A Mutation Analysis on Kyrgyz Disclosure Data*, submitted to the
> e-Informatica Software Engineering Journal.

The study asks how well metamorphic relations (MRs) derived from accounting identities,
measurement invariance and econometric sign expectations detect faults in software that
integrates an econometric model with a machine-learning model, compared with accuracy tests,
unit tests, generic MRs and a golden regression test. Faults are injected by mutation analysis
(206 generated mutants and 20 seeded realistic faults). Test inputs are real statements of
issuers on the Kyrgyz Stock Exchange (KSE) and statements derived from the Polish bankruptcy data.

## Layout

```
fsa/                      subject system (about 250 lines)
  parsing.py              amounts typed by issuers -> numbers; KSE form line items
  ratios.py               seven ratios (definitions of the Polish data)
  models.py               sign-constrained logit + monotone XGBoost
  assess.py               integration: probability, rating A-D, rank
mt/                       testing approach
  inputs.py               KSE firm-years, Polish-derived statements, number rendering
  suites.py               ACC_PL, ACC_KG, UNIT, GEN, DOM (11 domain MRs), REG
  mutate.py               AST mutation operators + 20 seeded faults
  harness.py              runs all suites on one version in its own process
experiments/
  collect_kse.py          downloads the reports from the KSE Disclosure Center
  prepare_data.py         builds data/kse/kse_reports.csv and data/polish_split.npz
  run_mutation.py         runs the harness on every mutant (resumable)
  analyse.py              scores, Wilson intervals, McNemar + Holm, contributions (RQ1-RQ3)
  rq4_real_issues.py      data checks and design alternatives (RQ4)
  cost_and_power.py       suite run times, bootstrap intervals of the reference AUC
  make_tables.py          LaTeX tables (EN and RU)
  make_figures.py         figures (FIG_LANG=ru for Russian labels)
data/kse/
  reports/<id>.json       1,175 reports, collected 29 Dec 2026, signature metadata removed
  index.csv               issuer code, report id, period, year
  fieldmap.json           field codes of the form (annex 2-1) -> line labels
  kse_reports.csv         parsed line items and raw cell texts
results/                  every number in the paper comes from these files
figures/, tables/         generated
tests/test_fsa.py         automated tests (pytest)
```

## Reproduce

Python 3.13, packages in `requirements.txt`. Run all commands from this folder (`study2-fsamt/`).
The Polish data (CC BY 4.0) are in `../data/polish`, with SHA-256 checksums in `../data/checksums.sha256`.

```
pip install -r requirements.txt
python -m pytest -q tests
python experiments/prepare_data.py data/kse/reports ../data/polish
python -m mt.harness --build-context
python -m mt.harness . results/original.json
python -m mt.mutate /tmp/mutants
python experiments/run_mutation.py /tmp/mutants 2
python experiments/analyse.py
python experiments/rq4_real_issues.py
python experiments/cost_and_power.py
python experiments/make_tables.py
python experiments/make_figures.py; FIG_LANG=ru python experiments/make_figures.py
```

To collect the KSE reports again (the disclosure system changes over time):
`python experiments/collect_kse.py data/kse`.

## Main results

| Suite (173 mutants that ran) | killed | score |
|---|---|---|
| Accuracy, Polish holdout | 16 | 9.2% |
| Accuracy, KSE labels | 58 | 33.5% |
| Generic MRs | 35 | 20.2% |
| Unit tests | 77 | 44.5% |
| Domain MRs | 91 | 52.6% |
| Unit + all MRs | 110 | 63.6% |
| Golden regression (needs a trusted version) | 137 | 79.2% |

Seeded faults detected: accuracy (Polish) 0/20, unit + accuracy 8/20, unit + MRs 17/20.

## Data and licences

KSE reports are public disclosures of the Kyrgyz Stock Exchange (https://kse.kg/disclosure,
https://oi.kse.kg); we removed the electronic-signature metadata before publishing them.
Polish data: Tomczak (2016), UCI repository, CC BY 4.0, https://doi.org/10.24432/C5F600.
Code: MIT licence (see `../LICENSE`).
