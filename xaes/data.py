"""Data loading, integrity checks and target construction.

Two public datasets are used (both CC BY 4.0):
  * American bankruptcy dataset (Lombardo et al., 2022, doi:10.3390/fi14080244),
    file ``american_bankruptcy_dataset.csv`` from github.com/sowide/bankruptcy_dataset;
  * Polish companies bankruptcy data (Tomczak, 2016, doi:10.24432/C5F600),
    files ``1year.arff`` ... ``5year.arff``.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

# Variable names as documented for the American dataset (X1..X18).
US_NAMES = {
    "X1": "current_assets", "X2": "cost_of_goods_sold", "X3": "depreciation_amortisation",
    "X4": "ebitda", "X5": "inventory", "X6": "net_income", "X7": "total_receivables",
    "X8": "market_value", "X9": "net_sales", "X10": "total_assets",
    "X11": "long_term_debt", "X12": "ebit", "X13": "gross_profit",
    "X14": "current_liabilities", "X15": "retained_earnings", "X16": "total_revenue",
    "X17": "total_liabilities", "X18": "operating_expenses",
}

# SHA-256 checksums of the exact files used in the paper (reproducibility).
CHECKSUMS = {
    "1year.arff": "978ce71a4809e964dda43d46a368c27a1a36df1e0b6345f215473ec9c3b12add",
    "2year.arff": "ec67460055735857b84a73d961193e2b7313147c1b93d900f08400e4071bdb7c",
    "3year.arff": "662617d2f90bfd17223595e50a0ac7007f9ee7915cfb519dee0422b31dd13ebc",
    "4year.arff": "ae11434f0823d6208142ac5a4e83b4f3d7bcf4e827b330a798fdd6590bd9f5cb",
    "5year.arff": "cb3f6f250ac46bd8d18e9a222f489fe8ee3e396fcec18959f5a0ef8e8169b2fc",
}


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- American data
def integrity_report(df: pd.DataFrame) -> dict:
    """Automated consistency checks (treated as a testable requirement).

    Returns the share of records that satisfy simple accounting identities.
    A low share is reported, not silently 'repaired'.
    """
    r = {}
    r["n_records"] = len(df)
    r["n_ids"] = df["company_name"].nunique()
    r["missing_cells"] = int(df.isna().sum().sum())
    r["share_X14_equals_X17"] = float(np.isclose(df.X14, df.X17).mean())
    r["share_current_assets_le_total_assets"] = float((df.X1 <= df.X10).mean())
    r["share_ebitda_eq_ebit_plus_da"] = float(np.isclose(df.X4, df.X12 + df.X3, rtol=1e-3).mean())
    r["share_gp_eq_sales_minus_cogs"] = float(np.isclose(df.X13, df.X9 - df.X2, rtol=1e-3).mean())
    return r


def load_us(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["fyear"] = df["fyear"].astype(int)
    df = df.sort_values(["company_name", "fyear"]).reset_index(drop=True)
    return df


def add_horizon_targets(df: pd.DataFrame, horizons=(1, 2, 3)) -> pd.DataFrame:
    """Construct multi-horizon distress targets.

    In the public release the status label is constant per company ('failed'
    on every row of a company that later filed under Chapter 7/11). The last
    observed fiscal year of a failed company is the year before filing, so
    y_h(t)=1 iff the company failed and t >= last_year - (h-1).
    """
    df = df.copy()
    last = df.groupby("company_name")["fyear"].transform("max")
    failed = df["status_label"].eq("failed")
    for h in horizons:
        df[f"y{h}"] = (failed & (df["fyear"] >= last - (h - 1))).astype(int)
    return df


def us_features(df: pd.DataFrame) -> pd.DataFrame:
    """Scale-free features: every item divided by total assets, plus size.

    X17 is dropped because it is identical to X14 in all public records.
    """
    ta = df["X10"].clip(lower=1e-3)
    out = pd.DataFrame(index=df.index)
    for k, name in US_NAMES.items():
        if k in ("X10", "X17"):
            continue
        out[f"{name}/TA"] = df[k] / ta
    out["log_total_assets"] = np.log1p(df["X10"].clip(lower=0))
    out["market_value/current_liab"] = df["X8"] / df["X14"].abs().clip(lower=1e-3)
    # winsorise heavy tails at the 1st/99th percentile of the pooled data
    for c in out.columns:
        lo, hi = out[c].quantile([0.01, 0.99])
        out[c] = out[c].clip(lo, hi)
    out["division"] = df["Division"].astype("category").cat.codes
    return out


# ---------------------------------------------------------------- Polish data
def load_polish(folder: str | Path, verify: bool = True) -> dict[int, pd.DataFrame]:
    """Return {file_index: DataFrame}. File i (iyear.arff) has horizon 6-i years."""
    out = {}
    for i in range(1, 6):
        p = Path(folder) / f"{i}year.arff"
        if verify:
            got = sha256(p)
            if got != CHECKSUMS[p.name]:
                raise ValueError(f"checksum mismatch for {p.name}")
        data, _ = arff.loadarff(p)
        d = pd.DataFrame(data)
        d["y"] = d.pop("class").astype(str).str.contains("1").astype(int)
        d.columns = [c.replace("Attr", "X") for c in d.columns]
        out[i] = d
    return out
