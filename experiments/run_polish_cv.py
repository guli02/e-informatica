"""Experiment 2: comparability with Zieba et al. (2016) and horizon shift (Polish data).

(a) 10-fold stratified CV per file, AUC/PR-AUC/Brier/ECE for XGBoost and logit.
(b) Horizon-shift matrix: train on file i, test on file j (i != j).
(c) Global TreeSHAP importance per horizon and rank stability across horizons.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xaes import data as D  # noqa: E402
from xaes import explain as E  # noqa: E402
from xaes import metrics as M  # noqa: E402
from xaes import models as MD  # noqa: E402

# AUCs reported by Zieba et al. (2016), EXGB, files 1..5
ZIEBA_EXGB = {1: 0.959, 2: 0.944, 3: 0.940, 4: 0.941, 5: 0.955}


def prep(d: pd.DataFrame):
    X = d.drop(columns="y").astype(float).replace([np.inf, -np.inf], np.nan)
    return X, d["y"].values


def main(folder: str, out: str = "results") -> None:
    out = Path(out); out.mkdir(exist_ok=True)
    data = D.load_polish(folder)
    cv_rows, shift_rows, imps = [], [], {}
    for i, d in data.items():
        X, y = prep(d)
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=MD.SEED)
        for fold, (a, b) in enumerate(skf.split(X, y)):
            xgb = MD.make_xgb().fit(X.iloc[a], y[a])  # XGBoost handles NaN natively
            lg = make_pipeline(SimpleImputer(strategy="median"), MD.make_logit())
            Xa = X.iloc[a].clip(X.iloc[a].quantile(0.01), X.iloc[a].quantile(0.99), axis=1)
            Xb = X.iloc[b].clip(X.iloc[a].quantile(0.01), X.iloc[a].quantile(0.99), axis=1)
            lg.fit(Xa, y[a])
            for name, p in (("XGBoost", xgb.predict_proba(X.iloc[b])[:, 1]),
                            ("Logit", lg.predict_proba(Xb)[:, 1])):
                cv_rows.append(dict(file=i, horizon_years=6 - i, fold=fold, model=name,
                                    **M.evaluate(y[b], p)))
        full = MD.make_xgb().fit(X, y)
        imps[i] = E.global_importance(E.shap_values(full, X))
        for j, d2 in data.items():
            if j == i:
                continue
            X2, y2 = prep(d2)
            shift_rows.append(dict(train_file=i, test_file=j, **M.evaluate(y2, full.predict_proba(X2)[:, 1])))
        print("file", i, "done", flush=True)
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(out / "pl_cv_folds.csv", index=False)
    summ = cv.groupby(["file", "horizon_years", "model"]).agg(["mean", "std"]).drop(columns="fold")
    summ.to_csv(out / "pl_cv_summary.csv")
    pd.DataFrame(shift_rows).to_csv(out / "pl_horizon_shift.csv", index=False)
    imp = pd.DataFrame(imps)
    imp.to_csv(out / "pl_shap_importance.csv")
    taus = {f"{a}-{b}": E.rank_stability(imp[a], imp[b]) for a in imp for b in imp if a < b}
    pd.Series(taus).to_csv(out / "pl_shap_kendall.csv")
    print(summ.xs("auc", axis=1, level=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/polish")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.data, a.out)
