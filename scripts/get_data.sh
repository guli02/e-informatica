#!/usr/bin/env bash
# Download the two public datasets and verify their SHA-256 checksums.
# Both datasets are distributed under CC BY 4.0; please cite them (see README).
set -euo pipefail
cd "$(dirname "$0")/../data"

# 1) American bankruptcy dataset (Lombardo et al., 2022), pinned commit
US_COMMIT=8bcd8db3b432b1fa6d65e26753b5c9fc6567438d
curl -L -o american_bankruptcy_dataset.csv \
  "https://raw.githubusercontent.com/sowide/bankruptcy_dataset/${US_COMMIT}/american_bankruptcy_dataset.csv"

# 2) Polish companies bankruptcy data (Tomczak, 2016), UCI id 365, doi:10.24432/C5F600
mkdir -p polish
if [ ! -f polish/1year.arff ]; then
  curl -L -o polish.zip "https://archive.ics.uci.edu/static/public/365/polish+companies+bankruptcy+data.zip"
  unzip -o -j polish.zip "*.arff" -d polish && rm polish.zip
fi

sha256sum -c ../scripts/checksums.sha256
