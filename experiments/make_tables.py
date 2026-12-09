"""LaTeX tables for the paper, generated directly from results/ (no manual copying)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

R, T = Path("results"), Path("tables")
T.mkdir(exist_ok=True)
NAMES = {"S3_XAES": "S3 XAES (proposed)", "S1_expanding": "S1 Expanding retrain",
         "S2_sliding": "S2 Sliding window", "S0_static": "S0 Static",
         "L1_logit": "L1 Logistic ratios", "O1_HAT": "O1 Hoeffding adaptive tree"}
ORDER = list(NAMES)

m = pd.read_csv(R / "us_prequential_metrics.csv")
g = m.groupby(["h", "model"])[["auc", "prauc", "brier", "ece", "rec5"]].mean()
lines = []
for h in (1, 2, 3):
    sub = g.loc[h].reindex(ORDER)
    best = {c: (sub[c].idxmin() if c in ("brier", "ece") else sub[c].idxmax()) for c in sub.columns}
    for i, k in enumerate(ORDER):
        cells = []
        for c in sub.columns:
            v = sub.loc[k, c]
            s = f"{v:.4f}" if c in ("brier", "ece") else f"{v:.3f}"
            cells.append(f"\\textbf{{{s}}}" if best[c] == k else s)
        lead = f"\\multirow{{6}}{{*}}{{{h}}}" if i == 0 else ""
        lines.append(f"{lead} & {NAMES[k]} & " + " & ".join(cells) + r" \\")
    if h < 3:
        lines.append(r"\midrule")
(T / "tab_us_metrics.tex").write_text("\n".join(lines) + "\n")

st = json.load(open(R / "us_stats.json"))
rows = []
for b in ORDER[1:]:
    cells = []
    for met in ("auc", "prauc", "brier", "ece"):
        p = st[met]["holm_p"][b]
        ps = "$<$0.001" if p < 0.001 else f"{p:.3f}"
        cells.append(f"{ps} & {st[met]['a12'][b]:.2f}")
    rows.append(f"{NAMES[b]} & " + " & ".join(cells) + r" \\")
(T / "tab_us_stats.tex").write_text("\n".join(rows) + "\n")

cv = pd.read_csv(R / "pl_cv_folds.csv")
gg = cv.groupby(["horizon_years", "model"])[["auc", "prauc", "brier", "ece"]].agg(["mean", "std"])
rows = []
for hy in (5, 4, 3, 2, 1):
    x, lg = gg.loc[(hy, "XGBoost")], gg.loc[(hy, "Logit")]
    rows.append(f"{6 - hy}year.arff & {hy} & {x[('auc','mean')]:.3f} ({x[('auc','std')]:.3f}) & "
                f"{lg[('auc','mean')]:.3f} & {x[('prauc','mean')]:.3f} & {x[('brier','mean')]:.4f} & "
                f"{x[('ece','mean')]:.4f}" + r" \\")
(T / "tab_polish.tex").write_text("\n".join(rows) + "\n")
print(*(p.read_text() for p in sorted(T.glob("*.tex"))), sep="\n----\n")

# ablation / sensitivity of the S3 update rule (from run_ablation.py)
ab = pd.read_csv(R / "us_ablation_summary.csv", index_col=0)
order = ["default (4, 1.5)", "no ADWIN switch (4, 4)", "fast (2, 1)", "slow (8, 2)"]
label = {"default (4, 1.5)": "Proposed: 4 / 1.5 (ADWIN switch on)",
         "no ADWIN switch (4, 4)": "Ablation: 4 / 4 (switch off)",
         "fast (2, 1)": "Faster forgetting: 2 / 1", "slow (8, 2)": "Slower forgetting: 8 / 2"}
rows = []
for v in order:
    r = ab.loc[v]
    p = "--" if pd.isna(r.p_auc_vs_default) else f"{r.p_auc_vs_default:.3f}"
    rows.append(f"{label[v]} & {r.auc:.4f} & {r.prauc:.4f} & {r.brier:.5f} & {r.ece:.5f} & {p}" + r" \\")
(T / "tab_ablation.tex").write_text("\n".join(rows) + "\n")

# margin-aware recourse (Experiment 3)
import json as _json
us = _json.load(open(R / "us_update_summary.json"))
rows = []
for mg, v in us["margins"].items():
    mc = v.get("mcnemar_vs_0")
    mc_txt = "--" if mc is None else (f"+{mc['gained']} / $-${mc['lost']}, " +
                                      ("$p<0.001$" if mc["p"] < 0.001 else f"$p={mc['p']:.3f}$"))
    rows.append(f"{float(mg):g} & {100*v['valid']:.1f} & {100*v['durable']:.1f} ({v['durable_n']}) & {mc_txt} & "
                f"{v['effort_mean']:.2f} & {v['effort_median']:.2f} & {v['sparsity']:.2f}" + r" \\")
(T / "tab_margin.tex").write_text("\n".join(rows) + "\n")

# update gate sensitivity
gs = pd.read_csv(R / "us_gate_sensitivity.csv")
rows = []
for kmin, g in gs.groupby("min_kendall"):
    cells = " & ".join(f"{int(r.acc_pass_but_fail)}" for r in g.sort_values("max_churn").itertuples())
    rows.append(f"{kmin:.1f} & {cells}" + r" \\")
(T / "tab_gate.tex").write_text("\n".join(rows) + "\n")
