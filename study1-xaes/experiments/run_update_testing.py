"""Experiment 3 (RQ4-RQ5): update regression testing and margin-aware recourse.

For every yearly release of the XAES model (same training procedure as in
run_us_prequential.py, so the models are identical), this script

1. runs the update oracles of ``xaes.updatetest`` on the model in service
   (old) and the retrained model (new), both applied to the same current
   inputs: explanation regression, alert churn and recourse regression;
2. records, post hoc, the accuracy gain of the update on the new year
   (ROC-AUC of new minus old model), i.e. what an accuracy-only release
   check would see;
3. (h = 1) issues counterfactual plans with safety margins
   m in {0, 0.1, 0.25, 0.5} for the same sampled firms, checks them against the
   next model, and repairs plans that the next model rejects.

Usage:  python experiments/run_update_testing.py
Outputs: results/us_update_oracles.csv, results/us_margin_plans.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xaes import data as D  # noqa: E402
from xaes import explain as E  # noqa: E402
from xaes import metrics as M  # noqa: E402
from xaes import models as MD  # noqa: E402
from xaes import recourse as R  # noqa: E402
from xaes import updatetest as U  # noqa: E402

FIRST_TEST, LAST_TEST = 2004, 2018
NON_ACTIONABLE = {"log_total_assets", "division", "market_value/TA", "market_value/current_liab"}
MARGINS = (0.0, 0.1, 0.25, 0.5)


def main(path: str, out: str = "results") -> None:
    t0 = time.time()
    out = Path(out); out.mkdir(exist_ok=True)
    df = D.add_horizon_targets(D.load_us(path))
    X = D.us_features(df)
    feats = list(X.columns)
    actionable = [f for f in feats if f not in NON_ACTIONABLE]
    yr = df["fyear"].values

    orc_rows, plan_rows = [], []
    for h in (1, 2, 3):
        y = df[f"y{h}"].values
        ctrl = MD.DriftController()
        s3_pred: dict[int, np.ndarray] = {}
        old = None  # (model, tau) in service
        open_plans: list[dict] = []
        for T in range(FIRST_TEST, LAST_TEST + 1):
            ref = T - h
            tr, te = yr <= ref, yr == T
            Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
            if ref in s3_pred:
                ctrl.update((s3_pred[ref] - y[yr == ref]) ** 2, ref)
            hl = ctrl.half_life()
            m = MD.make_xgb().fit(Xtr, ytr, sample_weight=MD.decay_weights(yr[tr], ref, hl))
            p_new = m.predict_proba(Xte)[:, 1]
            s3_pred[T] = p_new
            tau = float(np.quantile(m.predict_proba(Xtr)[:, 1], 0.95))

            if old is not None:
                m_old, tau_old = old
                p_old = m_old.predict_proba(Xte)[:, 1]
                r = dict(h=h, year=T, **U.explanation_regression(m_old, m, Xte),
                         churn=U.alert_churn(p_old, tau_old, p_new, tau),
                         auc_old=M.evaluate(yte, p_old)["auc"], auc_new=M.evaluate(yte, p_new)["auc"])
                r["auc_gain"] = r["auc_new"] - r["auc_old"]
                if h == 1:
                    base = [pl for pl in open_plans if pl["margin"] == 0.0]
                    r["recourse_loss"] = U.recourse_regression(m, [pl["_xa"] for pl in base], tau_old)
                    # durability of every open plan + repair of the rejected ones
                    sv_rep = None
                    med_new = Xtr[ytr == 0].median()
                    iqr_new = (Xtr[ytr == 0].quantile(0.75) - Xtr[ytr == 0].quantile(0.25)).replace(0, 1e-9)
                    for pl in open_plans:
                        xa = pl.pop("_xa")
                        p_next = float(m.predict_proba(xa.to_frame().T)[0, 1])
                        pl["p_next"] = p_next
                        pl["durable"] = bool(p_next < tau_old)
                        pl["repaired"], pl["repair_effort"], pl["repair_features"] = np.nan, np.nan, np.nan
                        if pl["valid"] and not pl["durable"]:
                            if sv_rep is None:
                                sv_rep = {}
                            s_row = E.shap_values(m, xa.to_frame().T).iloc[0]
                            rp = R.counterfactual(m, xa, s_row, med_new, actionable, iqr_new, tau_old)
                            pl["repaired"] = bool(rp.valid)
                            pl["repair_effort"] = R.effort(rp, xa, med_new)
                            pl["repair_features"] = rp.sparsity
                        plan_rows.append(pl)
                    open_plans = []
                orc_rows.append(r)

            if h == 1:
                # plans for the same firms as in run_us_prequential.py, for each margin
                med = Xtr[ytr == 0].median()
                iqr = (Xtr[ytr == 0].quantile(0.75) - Xtr[ytr == 0].quantile(0.25)).replace(0, 1e-9)
                flagged = np.where(p_new > tau)[0]
                rng = np.random.default_rng(MD.SEED + T)
                pick = rng.choice(flagged, size=min(40, len(flagged)), replace=False) if len(flagged) else []
                svp = E.shap_values(m, Xte.iloc[pick]) if len(pick) else None
                for j in pick:
                    xj = Xte.iloc[j]
                    for mg in MARGINS:
                        plan = R.counterfactual(m, xj, svp.loc[xj.name], med, actionable, iqr, tau, margin=mg)
                        open_plans.append(dict(year=T, firm=str(xj.name), margin=mg, valid=plan.valid,
                                               p_before=plan.p_before, p_after=plan.p_after, tau=tau,
                                               sparsity=plan.sparsity, effort=R.effort(plan, xj, med),
                                               _xa=R.apply(xj, plan)))
            old = (m, tau)
            print(f"h={h} T={T} ({time.time()-t0:.0f}s)", flush=True)
        for pl in open_plans:  # plans of the last year have no next model
            pl.pop("_xa")
            pl.update(p_next=np.nan, durable=np.nan, repaired=np.nan, repair_effort=np.nan, repair_features=np.nan)
            plan_rows.append(pl)

    pd.DataFrame(orc_rows).to_csv(out / "us_update_oracles.csv", index=False)
    pd.DataFrame(plan_rows).to_csv(out / "us_margin_plans.csv", index=False)
    print(f"finished in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/american_bankruptcy_dataset.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.data, a.out)
