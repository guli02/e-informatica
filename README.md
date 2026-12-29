# Replication packages of the Elebesova et al. studies

This repository holds the code and data of two separate studies. Each study lives in its own
folder with its own README, requirements and tests. The open datasets used by both are in `data/`.

```
data/                    shared open datasets (CC BY 4.0), download script, SHA-256 checksums
  polish/                Polish companies bankruptcy data (used by both studies)
  american_bankruptcy_dataset.csv   American bankruptcy data (study 1)
study2-fsamt/            Study 2 (current): domain-informed metamorphic testing
study1-xaes/             Study 1 (earlier): explainable adaptive model, XAES
LICENSE                  MIT licence for all code
CITATION.cff             how to cite the current study
```

## Study 2 (current): metamorphic testing of hybrid financial assessment software

> G. Elebesova, A. Dzhekshenova, G. Kenenbaeva, V. Zhamalova, C. Askarova and N. Usupova,
> *Domain-Informed Metamorphic Testing of Hybrid Econometric and Machine-Learning Financial
> Assessment Software: A Mutation Analysis on Kyrgyz Disclosure Data*.

Folder [`study2-fsamt/`](study2-fsamt/README.md): subject system, test suites, mutation tool,
KSE disclosure data collected on 29 December 2026, experiments and all results.

## Study 1 (earlier): XAES

> *Development of an Explainable Adaptive Artificial Intelligence Model for Assessing,
> Forecasting, and Managing Enterprise Economic Sustainability in the Context of Digital
> Transformation: Regression Testing and Robust Recourse for Evolving ML Components*.

Folder [`study1-xaes/`](study1-xaes/README.md). Version 1.1.0 is archived on Zenodo,
https://doi.org/10.5281/zenodo.25004533 (that archive uses the earlier, flat folder layout).

## Data

See [`data/README.md`](data/README.md). To download the datasets again and check them:
`bash data/get_data.sh`.
