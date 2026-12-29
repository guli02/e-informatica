"""Experiment 1 (RQ1-RQ3): temporal, prequential evaluation on the American data.

Usage:  python experiments/run_us_prequential.py --data ../data/american_bankruptcy_dataset.csv
Outputs CSV files in results/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from river import tree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xaes import data as D  # noqa: E402
from xaes import explain as E  # noqa: E402
from xaes import metrics as M  # noqa: E402
from xaes import models as MD  # noqa: E402
from xaes import recourse as R  # noqa: E402

FIRST_TEST, LAST_TEST, WINDOW = 2004, 2018, 5
NON_ACTIONABLE = {"log_total_assets", "division", "market_value/TA", "market_value/current_liab"}


def main(path: str, out: str = "results") -> None:
    t0 = time.time()
    out = Path(out); out.mkdir(exist_ok=True)
    raw = D.load_us(path)
    json.dump(D.integrity_report(raw), open(out / "us_integrity.json", "w"), indent=2)
    df = D.add_horizon_targets(raw)
    X = D.us_features(df)
    feats = list(X.columns)
    yr = df["fyear"].values
    desc = {f"h{h}": dict(pos=int(df[f"y{h}"].sum()), n=len(df)) for h in (1, 2, 3)}
    json.dump(desc, open(out / "us_targets.json", "w"), indent=2)

    rows, shap_rows, drift_rows, plan_rows = [], [], [], []
    for h in (1, 2, 3):
        y = df[f"y{h}"].values
        ctrl = MD.DriftController()
        s3_pred: dict[int, np.ndarray] = {}
        static_model = None
        prev_imp = None
        prev_model, prev_tau, prev_plans = None, None, []
        hat = tree.HoeffdingAdaptiveTreeClassifier(seed=MD.SEED)
        hat_seen = FIRST_TEST - h  # rows with t <= this are already learnt
        for t in range(1999, hat_seen + 1):
            for xi, yi in zip(X[yr == t].to_dict("records"), y[yr == t]):
                hat.learn_one(xi, int(yi))
        for T in range(FIRST_TEST, LAST_TEST + 1):
            ref = T - h
            tr = yr <= ref
            te = yr == T
            Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]

            # S3 drift controller: losses of the S3 model on the newly resolved year
            if ref in s3_pred:
                losses = (s3_pred[ref] - y[yr == ref]) ** 2
                if ctrl.update(losses, ref):
                    drift_rows.append(dict(h=h, resolved_year=ref, detected_at=T))
            hl = ctrl.half_life()

            preds = {}
            if static_model is None:
                static_model = MD.make_xgb().fit(Xtr, ytr)
            preds["S0_static"] = static_model.predict_proba(Xte)[:, 1]
            m1 = MD.make_xgb().fit(Xtr, ytr)
            preds["S1_expanding"] = m1.predict_proba(Xte)[:, 1]
            sw = (yr > ref - WINDOW) & tr
            m2 = MD.make_xgb().fit(X[sw], y[sw])
            preds["S2_sliding"] = m2.predict_proba(Xte)[:, 1]
            w = MD.decay_weights(yr[tr], ref, hl)
            m3 = MD.make_xgb().fit(Xtr, ytr, sample_weight=w)
            preds["S3_XAES"] = m3.predict_proba(Xte)[:, 1]
            s3_pred[T] = preds["S3_XAES"]
            lg = MD.make_logit().fit(Xtr, ytr)
            preds["L1_logit"] = lg.predict_proba(Xte)[:, 1]
            # online learner: predict year T, then learn the newly resolved year
            preds["O1_HAT"] = np.array([hat.predict_proba_one(xi).get(1, 0.0)
                                        for xi in Xte.to_dict("records")])
            for xi, yi in zip(X[yr == ref].to_dict("records"), y[yr == ref]):
                hat.learn_one(xi, int(yi))

            for name, p in preds.items():
                rows.append(dict(h=h, year=T, model=name, n=int(te.sum()),
                                 pos=int(yte.sum()), half_life=hl if name == "S3_XAES" else np.nan,
                                 **M.evaluate(yte, p)))

            # explanation stability for S3
            sv = E.shap_values(m3, Xte)
            imp = E.global_importance(sv)
            rec = dict(h=h, year=T, **{f"imp::{k}": v for k, v in imp.items()})
            if prev_imp is not None:
                rec["kendall_tau_prev"] = E.rank_stability(prev_imp, imp)
                rec["attr_shift_prev"] = E.attribution_shift(prev_imp, imp)
            shap_rows.append(rec)
            prev_imp = imp

            # prescriptive layer (h = 1 only)
            if h == 1:
                # temporal robustness of last year's plans under this year's model
                for pr in prev_plans:
                    pr["valid_next_model"] = R.still_valid(m3, pr.pop("_x"), pr.pop("_plan"), prev_tau)
                    plan_rows.append(pr)
                prev_plans = []
                ptr = m3.predict_proba(Xtr)[:, 1]
                tau = float(np.quantile(ptr, 0.95))
                healthy = Xtr[ytr == 0]
                med = healthy.median()
                iqr = (healthy.quantile(0.75) - healthy.quantile(0.25)).replace(0, 1e-9)
                actionable = [f for f in feats if f not in NON_ACTIONABLE]
                flagged = np.where(preds["S3_XAES"] > tau)[0]
                rng = np.random.default_rng(MD.SEED + T)
                pick = rng.choice(flagged, size=min(40, len(flagged)), replace=False) if len(flagged) else []
                svp = E.shap_values(m3, Xte.iloc[pick]) if len(pick) else None
                for j in pick:
                    xj = Xte.iloc[j]
                    plan = R.counterfactual(m3, xj, svp.loc[xj.name], med, actionable, iqr, tau)
                    prev_plans.append(dict(year=T, valid=plan.valid, p_before=plan.p_before,
                                           p_after=plan.p_after, sparsity=plan.sparsity,
                                           proximity_iqr=R.proximity(plan, iqr),
                                           features=";".join(plan.changes), distressed=int(yte[j]),
                                           tau=tau, _x=xj, _plan=plan))
                prev_tau = tau
            print(f"h={h} T={T} done ({time.time()-t0:.0f}s)", flush=True)
        for pr in prev_plans:  # last year: no next model
            pr.pop("_x"); pr.pop("_plan"); pr["valid_next_model"] = np.nan
            plan_rows.append(pr)
        # final S3 model global SHAP on all data of the last year for figures
        if h == 1:
            sv.to_csv(out / "us_shap_last_year_h1.csv")
            Xte.loc[sv.index].to_csv(out / "us_X_last_year_h1.csv")

    pd.DataFrame(rows).to_csv(out / "us_prequential_metrics.csv", index=False)
    pd.DataFrame(shap_rows).to_csv(out / "us_shap_stability.csv", index=False)
    pd.DataFrame(drift_rows).to_csv(out / "us_drift_events.csv", index=False)
    pd.DataFrame(plan_rows).to_csv(out / "us_recourse_plans.csv", index=False)
    print(f"finished in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/american_bankruptcy_dataset.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.data, a.out)
