"""Ablation and sensitivity of the S3 update rule (American data, all horizons).

Variants: (half_life_stable, half_life_drift)
  (4, 1.5)  proposed default
  (4, 4)    time decay only, ADWIN switch disabled (ablation)
  (2, 1)    faster forgetting
  (8, 2)    slower forgetting
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xaes import data as D  # noqa: E402
from xaes import metrics as M  # noqa: E402
from xaes import models as MD  # noqa: E402

VARIANTS = {"default (4, 1.5)": (4.0, 1.5), "no ADWIN switch (4, 4)": (4.0, 4.0),
            "fast (2, 1)": (2.0, 1.0), "slow (8, 2)": (8.0, 2.0)}


def main(path="../data/american_bankruptcy_dataset.csv", out="results"):
    df = D.add_horizon_targets(D.load_us(path))
    X, yr = D.us_features(df), df["fyear"].values
    rows = []
    for name, (hs, hd) in VARIANTS.items():
        for h in (1, 2, 3):
            y = df[f"y{h}"].values
            ctrl, pred = MD.DriftController(hs, hd), {}
            for T in range(2004, 2019):
                ref = T - h
                if ref in pred:
                    ctrl.update((pred[ref] - y[yr == ref]) ** 2, ref)
                tr, te = yr <= ref, yr == T
                w = MD.decay_weights(yr[tr], ref, ctrl.half_life())
                mdl = MD.make_xgb().fit(X[tr], y[tr], sample_weight=w)
                pred[T] = mdl.predict_proba(X[te])[:, 1]
                rows.append(dict(variant=name, h=h, year=T, **M.evaluate(y[te], pred[T])))
        print(name, "done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(Path(out) / "us_ablation.csv", index=False)
    s = r.groupby("variant")[["auc", "prauc", "brier", "ece"]].mean()
    base = r[r.variant == "default (4, 1.5)"].set_index(["h", "year"])
    for v in VARIANTS:
        other = r[r.variant == v].set_index(["h", "year"])
        s.loc[v, "p_auc_vs_default"] = M.wilcoxon(base.auc, other.auc) if v != "default (4, 1.5)" else np.nan
    s.to_csv(Path(out) / "us_ablation_summary.csv")
    print(s.round(4))


if __name__ == "__main__":
    main()
