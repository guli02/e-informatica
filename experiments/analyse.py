"""Statistical analysis (Friedman, Wilcoxon + Holm, Vargha-Delaney A12) and summary tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xaes import metrics as M  # noqa: E402

R = Path("results")
m = pd.read_csv(R / "us_prequential_metrics.csv")
models = ["S3_XAES", "S1_expanding", "S2_sliding", "S0_static", "L1_logit", "O1_HAT"]
out = {}
for metric, higher in (("auc", True), ("prauc", True), ("brier", False), ("ece", False)):
    piv = m.pivot_table(index=["h", "year"], columns="model", values=metric)[models]
    fr = stats.friedmanchisquare(*[piv[c] for c in models])
    ranks = (piv if higher else -piv).rank(axis=1, ascending=False).mean()
    pv, eff = {}, {}
    for b in models[1:]:
        pv[b] = M.wilcoxon(piv["S3_XAES"], piv[b])
        a = M.a12(piv["S3_XAES"], piv[b]) if higher else M.a12(-piv["S3_XAES"], -piv[b])
        eff[b] = a
    out[metric] = dict(friedman_chi2=fr.statistic, friedman_p=fr.pvalue,
                       mean_rank=ranks.round(2).to_dict(), wilcoxon_p=pv,
                       holm_p=M.holm(pv), a12=eff,
                       wins_S3_vs=dict(((b, int(((piv["S3_XAES"] > piv[b]) if higher else (piv["S3_XAES"] < piv[b])).sum()))
                                        for b in models[1:])), n_blocks=len(piv))
json.dump(out, open(R / "us_stats.json", "w"), indent=2, default=float)

summ = m.groupby(["h", "model"])[["auc", "prauc", "brier", "ece", "rec5"]].agg(["mean", "std"])
summ.to_csv(R / "us_summary.csv")

# pre/post 2008 regime split for S1 vs S3
m["period"] = np.where(m.year <= 2008, "2004-2008", np.where(m.year <= 2013, "2009-2013", "2014-2018"))
m.groupby(["period", "model"])[["auc", "prauc"]].mean().unstack().to_csv(R / "us_by_period.csv")

p = pd.read_csv(R / "us_recourse_plans.csv")
rec = dict(n_plans=len(p), validity=p.valid.mean(), mean_sparsity=p.sparsity.mean(),
           median_proximity_iqr=p.proximity_iqr.median(),
           temporal_robustness=p.valid_next_model.mean(), n_robust_eval=int(p.valid_next_model.notna().sum()),
           median_p_before=p.p_before.median(), median_p_after=p.p_after.median(),
           share_truly_distressed=p.distressed.mean(),
           robust_by_sparsity=p.groupby("sparsity").valid_next_model.mean().to_dict(),
           top_features=p.features.str.split(";").explode().value_counts().head(8).to_dict())
json.dump(rec, open(R / "us_recourse_summary.json", "w"), indent=2, default=float)

s = pd.read_csv(R / "us_shap_stability.csv")
auc = m[m.model == "S3_XAES"].set_index(["h", "year"]).auc
s = s.set_index(["h", "year"])
s["auc"] = auc
s["d_auc"] = s.groupby(level=0).auc.diff()
sub = s.dropna(subset=["attr_shift_prev", "d_auc"])
rho = stats.spearmanr(sub.attr_shift_prev, sub.d_auc.abs())
json.dump(dict(kendall_mean=s.kendall_tau_prev.mean(), kendall_min=s.kendall_tau_prev.min(),
               shift_mean=s.attr_shift_prev.mean(),
               spearman_shift_vs_abs_dauc=rho.statistic, spearman_p=rho.pvalue, n=len(sub),
               max_shift_years=s.attr_shift_prev.groupby(level=0).idxmax().astype(str).to_dict()),
          open(R / "us_shap_summary.json", "w"), indent=2, default=float)
print(json.dumps(out, indent=1, default=float)[:3000])
print(json.dumps(rec, indent=1, default=float))
print(open(R / "us_shap_summary.json").read())
print(pd.read_csv(R / "us_by_period.csv").to_string())
