"""Statistics for Experiment 3: update gate and margin-aware recourse.

Reads results/us_update_oracles.csv and results/us_margin_plans.csv, writes
results/us_update_summary.json and results/us_gate_sensitivity.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr, wilcoxon

R = Path(__file__).resolve().parents[1] / "results"


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact McNemar test for paired binary outcomes (b better than a)."""
    n01 = int(((a == 0) & (b == 1)).sum())  # fixed by b
    n10 = int(((a == 1) & (b == 0)).sum())  # broken by b
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return dict(gained=n01, lost=n10, p=float(p))


def main() -> None:
    o = pd.read_csv(R / "us_update_oracles.csv")
    pl = pd.read_csv(R / "us_margin_plans.csv")
    out: dict = {}

    # ---------------- oracles
    out["n_updates"] = int(len(o))
    out["auc_gain_positive"] = int((o.auc_gain > 0).sum())
    out["auc_gain_mean"] = float(o.auc_gain.mean())
    out["kendall_mean"], out["kendall_min"] = float(o.kendall.mean()), float(o.kendall.min())
    out["churn_mean"], out["churn_min"], out["churn_max"] = float(o.churn.mean()), float(o.churn.min()), float(o.churn.max())
    out["top_changed"] = int(o.top_changed.sum())
    h1 = o[o.h == 1]
    out["recourse_loss_mean"] = float(h1.recourse_loss.mean())
    out["recourse_loss_min"], out["recourse_loss_max"] = float(h1.recourse_loss.min()), float(h1.recourse_loss.max())
    for k in ("kendall", "churn"):
        r, p = spearmanr(o[k], o.auc_gain)
        out[f"spearman_{k}_vs_aucgain"] = dict(rho=float(r), p=float(p), n=int(len(o)))
    r, p = spearmanr(h1.recourse_loss, h1.auc_gain)
    out["spearman_recourse_vs_aucgain"] = dict(rho=float(r), p=float(p), n=int(len(h1)))
    r, p = spearmanr(o.kendall, o.churn)
    out["spearman_kendall_vs_churn"] = dict(rho=float(r), p=float(p), n=int(len(o)))

    # gate with default thresholds: updates that pass the accuracy check but fail another oracle
    acc_ok = o.auc_gain > 0
    f_expl = o.kendall < 0.6
    f_churn = o.churn > 0.5
    f_rec = (o.recourse_loss > 0.1).fillna(False)
    any_other = f_expl | f_churn | f_rec
    out["gate_default"] = dict(acc_pass=int(acc_ok.sum()),
                               acc_pass_fail_expl=int((acc_ok & f_expl).sum()),
                               acc_pass_fail_churn=int((acc_ok & f_churn).sum()),
                               acc_pass_fail_recourse=int((acc_ok & f_rec).sum()),
                               h1_acc_pass=int((acc_ok & (o.h == 1)).sum()),
                               acc_pass_fail_any=int((acc_ok & any_other).sum()))
    rows = []
    for kmin in (0.5, 0.6, 0.7):
        for cmax in (0.4, 0.5, 0.6):
            fail = (o.kendall < kmin) | (o.churn > cmax)
            rows.append(dict(min_kendall=kmin, max_churn=cmax,
                             acc_pass=int(acc_ok.sum()), acc_pass_but_fail=int((acc_ok & fail).sum())))
    pd.DataFrame(rows).to_csv(R / "us_gate_sensitivity.csv", index=False)

    # ---------------- margin-aware recourse (plans that have a next model)
    q = pl[pl.durable.notna()].copy()
    q["durable"] = q.durable.astype(int)
    piv = q.pivot_table(index=["year", "firm"], columns="margin", values="durable")
    eff = q.pivot_table(index=["year", "firm"], columns="margin", values="effort")
    out["n_plans"] = int(len(piv))
    m = {}
    for mg in sorted(q.margin.unique()):
        s = q[q.margin == mg]
        m[str(mg)] = dict(valid=float(s.valid.mean()), durable=float(s.durable.mean()),
                          durable_n=int(s.durable.sum()), effort_mean=float(s.effort.mean()),
                          effort_median=float(s.effort.median()), sparsity=float(s.sparsity.mean()))
        if mg > 0:
            m[str(mg)]["mcnemar_vs_0"] = mcnemar_exact(piv[0.0].values, piv[mg].values)
            m[str(mg)]["wilcoxon_effort_vs_0_p"] = float(wilcoxon(eff[mg], eff[0.0]).pvalue)
    out["margins"] = m
    yearly = q.groupby(["year", "margin"]).durable.mean().unstack()
    out["years_margin025_better"] = int((yearly[0.25] > yearly[0.0]).sum())
    out["years_margin025_equal"] = int((yearly[0.25] == yearly[0.0]).sum())
    out["n_years"] = int(len(yearly))

    rep = q[(q.margin == 0.0) & q.repaired.notna()]
    out["repair"] = dict(n=int(len(rep)), success=float(rep.repaired.mean()),
                         success_n=int(rep.repaired.sum()),
                         effort_median=float(rep.repair_effort.median()),
                         features_mean=float(rep.repair_features.mean()))
    json.dump(out, open(R / "us_update_summary.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
