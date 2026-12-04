"""Figures for the paper (PDF, vector). Run after run_us_prequential.py, run_polish_cv.py, analyse.py."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

R, F = Path("results"), Path("figures")
F.mkdir(exist_ok=True)
# categorical slots in fixed order (reference palette, light mode)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 1.6})
LABEL = {"S3_XAES": "S3 XAES (adaptive)", "S1_expanding": "S1 expanding retrain",
         "S2_sliding": "S2 sliding window", "S0_static": "S0 static",
         "L1_logit": "L1 logistic (ratios)", "O1_HAT": "O1 Hoeffding adaptive tree"}
COL = {"S3_XAES": C[0], "S1_expanding": C[1], "S2_sliding": C[2], "S0_static": C[3],
       "L1_logit": C[4], "O1_HAT": C[6]}


def architecture():
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")
    boxes = [
        (1, 24, 15, 12, "Data layer\ningestion,\nchecksums,\nintegrity tests"),
        (20, 24, 15, 12, "Feature layer\nscale-free ratios,\nwinsorising,\nhorizon targets"),
        (39, 24, 17, 12, "Predictive core\nXGBoost, time-decay\nweights, horizons\nh = 1, 2, 3"),
        (60, 24, 17, 12, "Drift controller\nADWIN on per-firm\nBrier losses →\nforgetting rate"),
        (81, 24, 18, 12, "Monitoring\nmetrics, calibration,\nlogs, model\nversions"),
        (39, 3, 17, 12, "Explanation layer\nTreeSHAP, rank\nstability (Kendall τ),\nattribution shift"),
        (60, 3, 17, 12, "Prescriptive layer\nSHAP-guided\ncounterfactual plans,\ntemporal robustness"),
        (81, 3, 18, 12, "Decision support\nrisk band, drivers,\nmanagement plan\nfor the analyst"),
    ]
    for x, y, w, h, t in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc="#f3f7fd", ec=C[0], lw=1.0))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7, color=TXT)
    arrows = [((16.4, 30), (19.6, 30)), ((35.4, 30), (38.6, 30)), ((56.4, 30), (59.6, 30)),
              ((77.4, 30), (80.6, 30)), ((47.5, 23.6), (47.5, 15.4)), ((56.4, 9), (59.6, 9)),
              ((77.4, 9), (80.6, 9))]
    for a, b in arrows:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=TXT2, lw=1))
    # feedback loop: drift controller back to predictive core
    ax.annotate("", xy=(52, 36.6), xytext=(66, 36.6),
                arrowprops=dict(arrowstyle="-|>", color=C[1], lw=1.1, connectionstyle="arc3,rad=0.35"))
    ax.text(59, 41, "half-life update on drift", ha="center", fontsize=7, color=TXT2)
    fig.savefig(F / "fig_architecture.pdf", bbox_inches="tight"); plt.close(fig)


def auc_by_year():
    m = pd.read_csv(R / "us_prequential_metrics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, h in zip(axes, (1, 2, 3)):
        sub = m[m.h == h]
        for k in ["S0_static", "L1_logit", "S1_expanding", "S2_sliding", "S3_XAES"]:
            s = sub[sub.model == k]
            ax.plot(s.year, s.auc, color=COL[k], lw=2.0 if k == "S3_XAES" else 1.2,
                    marker="o" if k == "S3_XAES" else None, ms=3, label=LABEL[k])
        ax.axvline(2013, color=TXT2, ls=":", lw=1)
        ax.text(2013.2, 0.47, "ADWIN\nsignal", fontsize=6.5, color=TXT2)
        ax.set_title(f"Horizon h = {h} year{'s' if h > 1 else ''}", fontsize=8.5, color=TXT)
        ax.set_xticks([2004, 2008, 2012, 2016]); ax.set_ylim(0.45, 1.0)
    axes[0].set_ylabel("ROC-AUC (test year)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(F / "fig_auc_by_year.pdf", bbox_inches="tight"); plt.close(fig)


def shap_stability():
    s = pd.read_csv(R / "us_shap_stability.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for i, h in enumerate((1, 2, 3)):
        t = s[s.h == h].dropna(subset=["kendall_tau_prev"])
        axes[0].plot(t.year, t.kendall_tau_prev, color=C[i], marker="o", ms=3, label=f"h = {h}")
    axes[0].set_ylabel("Kendall τ vs previous year"); axes[0].set_ylim(0, 1)
    axes[0].set_title("Stability of SHAP feature ranking", fontsize=8.5); axes[0].legend(fontsize=7)
    cols = [c for c in s.columns if c.startswith("imp::")]
    h1 = s[s.h == 1].set_index("year")[cols]
    rank = h1.rank(axis=1, ascending=False)
    top = rank.loc[2018].sort_values().index[:5]
    for i, c in enumerate(top):
        axes[1].plot(rank.index, rank[c], color=C[i], marker="o", ms=3, label=c[5:])
    axes[1].invert_yaxis(); axes[1].set_ylabel("Rank of mean |SHAP| (h = 1)")
    axes[1].set_title("Top-5 drivers in 2018, traced back", fontsize=8.5)
    axes[1].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    for a in axes: a.set_xticks([2005, 2009, 2013, 2017])
    fig.tight_layout(); fig.savefig(F / "fig_shap_stability.pdf", bbox_inches="tight"); plt.close(fig)


def shap_bar():
    sv = pd.read_csv(R / "us_shap_last_year_h1.csv", index_col=0)
    imp = sv.abs().mean().sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    ax.barh(imp.index, imp.values, color=C[0], height=0.6)
    for y, v in enumerate(imp.values):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=6.5, color=TXT)
    ax.set_xlabel("Mean |SHAP| (log-odds), test year 2018, h = 1")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(F / "fig_shap_global.pdf", bbox_inches="tight"); plt.close(fig)


def polish():
    cv = pd.read_csv(R / "pl_cv_folds.csv")
    g = cv[cv.model == "XGBoost"].groupby("horizon_years").auc.agg(["mean", "std"])
    gl = cv[cv.model == "Logit"].groupby("horizon_years").auc.agg(["mean", "std"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    x = np.array(sorted(g.index)); w = 0.36
    axes[0].bar(x - w / 2, gl.loc[x, "mean"], w, yerr=gl.loc[x, "std"], color=C[4],
                capsize=2, error_kw=dict(lw=0.8), label="Logistic regression (ratios)")
    axes[0].bar(x + w / 2, g.loc[x, "mean"], w, yerr=g.loc[x, "std"], color=C[0],
                capsize=2, error_kw=dict(lw=0.8), label="XAES core (XGBoost)")
    axes[0].set_ylim(0.6, 1.02); axes[0].set_xlabel("Forecast horizon (years)")
    axes[0].set_ylabel("ROC-AUC, 10-fold CV"); axes[0].legend(fontsize=6.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    axes[0].grid(axis="x", visible=False)
    sh = pd.read_csv(R / "pl_horizon_shift.csv")
    sh["tr"] = 6 - sh.train_file; sh["te"] = 6 - sh.test_file
    piv = sh.pivot(index="tr", columns="te", values="auc").sort_index().sort_index(axis=1)
    im = axes[1].imshow(piv.values, cmap="Blues", vmin=0.78, vmax=1.0)
    for i in range(5):
        for j in range(5):
            v = piv.values[i, j]
            axes[1].text(j, i, "—" if np.isnan(v) else f"{v:.2f}", ha="center", va="center",
                         fontsize=6.5, color="white" if (not np.isnan(v) and v > 0.93) else TXT)
    axes[1].set_xticks(range(5), piv.columns); axes[1].set_yticks(range(5), piv.index)
    axes[1].set_xlabel("Test horizon (years)"); axes[1].set_ylabel("Training horizon (years)")
    axes[1].grid(False); axes[1].set_title("Cross-horizon ROC-AUC", fontsize=8.5)
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout(); fig.savefig(F / "fig_polish.pdf", bbox_inches="tight"); plt.close(fig)


def recourse():
    p = pd.read_csv(R / "us_recourse_plans.csv").dropna(subset=["valid_next_model"])
    g = p.groupby("year").valid_next_model.mean()
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    ax.plot(g.index, g.values, color=C[0], marker="o", ms=3)
    ax.axhline(g.mean(), color=TXT2, ls="--", lw=0.9)
    ax.text(g.index.min(), g.mean() + 0.02, f"mean {g.mean():.2f}", fontsize=7, color=TXT2)
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("Share of plans still valid\nunder next year's model")
    ax.set_xlabel("Year the plan was issued"); ax.set_xticks([2005, 2009, 2013, 2017])
    fig.tight_layout(); fig.savefig(F / "fig_recourse.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    architecture(); auc_by_year(); shap_stability(); shap_bar(); polish(); recourse()
    print("figures written to", F)
