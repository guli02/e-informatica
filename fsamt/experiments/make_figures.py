"""Figures for the paper (vector PDF). Run after analyse.py and rq4_real_issues.py."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R, F = ROOT / "results", ROOT / "figures"
F.mkdir(exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "legend.frameon": False})
import os
LANG = os.environ.get("FIG_LANG", "en")
SUF = "" if LANG == "en" else "_" + LANG
RU = json.loads((ROOT / "experiments/figure_labels_ru.json").read_text(encoding="utf8"))


def tr(text):
    return RU.get(text, text) if LANG == "ru" else text


A = json.loads((R / "analysis.json").read_text(encoding="utf8"))
Q = json.loads((R / "rq4.json").read_text(encoding="utf8"))
NAMES = {"ACC_PL": "Accuracy (Polish)", "ACC_KG": "Accuracy (KSE)", "UNIT": "Unit tests",
         "GEN_KG": "Generic MRs", "DOM_KG": "Domain MRs", "REG": "Regression (golden)",
         "UNIT+ACC_PL+ACC_KG": "Unit + accuracy", "UNIT+GEN_KG+DOM_KG": "Unit + MRs"}


def box(ax, x, y, w, h, text, fill="#ffffff", edge=TXT2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fill, ec=edge, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6,
            fontweight="bold" if bold else "normal", color=TXT)


def arrow(ax, x1, y1, x2, y2, color=TXT2, style="-|>"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=1.0, shrinkA=2, shrinkB=2))


def approach():
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
    ax.text(1, 48, tr("Subject system (FSA)"), fontsize=8.5, fontweight="bold", color=TXT)
    y = 32
    stages = [(1, "KSE report\n(JSON form,\nfree-typed cells)"), (20, "Parser\namounts, line\nitems"),
              (39, "Ratios\nX1, X2, X3, X4,\nX7, X10, X18"), (58, "Econometric\nsign-constrained\nlogit"),
              (58, "ML component\nmonotone\nXGBoost"), (80, "Integration\nscore, rating,\nrank")]
    box(ax, 1, y, 15, 11, tr(stages[0][1]), fill=tr("#eef4fc"))
    box(ax, 20, y, 15, 11, tr(stages[1][1]))
    box(ax, 39, y, 15, 11, tr(stages[2][1]))
    box(ax, 57, y + 6.5, 19, 8.5, tr("Econometric: sign-\nconstrained logit"))
    box(ax, 57, y - 2.5, 19, 8.5, tr("ML component:\nmonotone XGBoost"))
    box(ax, 80, y, 18, 11, tr(stages[5][1]))
    for x1, x2 in [(16, 20), (35, 39)]:
        arrow(ax, x1 + 0.4, y + 5.5, x2 - 0.4, y + 5.5)
    arrow(ax, 54.4, y + 5.5, 56.6, y + 10.5); arrow(ax, 54.4, y + 5.5, 56.6, y + 1.5)
    arrow(ax, 76.4, y + 10.5, 79.6, y + 6.5); arrow(ax, 76.4, y + 1.5, 79.6, y + 4.5)
    ax.text(1, 21, tr("Testing approach"), fontsize=8.5, fontweight="bold", color=TXT)
    box(ax, 1, 4, 20, 13, tr("Source inputs\nreal KSE statements\n(196 firm-years)\nor Polish-derived"), fill="#eef4fc")
    box(ax, 26, 4, 22, 13, tr("Domain transformation\nunits, number format,\nreclassification, totals,\nleverage, profit"), fill="#fff4ec", bold=False)
    box(ax, 53, 4, 20, 13, tr("Follow-up run\nof the system\n(no labels needed)"))
    box(ax, 78, 4, 20, 13, tr("Relation check\ninvariance,\nmonotonicity,\nconvexity"), fill="#eafaf5")
    arrow(ax, 21.4, 10.5, 25.6, 10.5); arrow(ax, 48.4, 10.5, 52.6, 10.5); arrow(ax, 73.4, 10.5, 77.6, 10.5)
    arrow(ax, 11, 17.4, 11, 31.6, color=C[0], style="-|>")
    arrow(ax, 66, 17.4, 66, 29.1, color=C[0], style="-|>")
    ax.text(12, 24, tr("source run"), fontsize=7, color=C[0])
    ax.text(67, 21.5, tr("follow-up run"), fontsize=7, color=C[0])
    fig.savefig(F / f"fig_approach{SUF}.pdf", bbox_inches="tight"); plt.close(fig)


def scores():
    order = ["ACC_PL", "ACC_KG", "GEN_KG", "UNIT", "DOM_KG", "UNIT+ACC_PL+ACC_KG", "UNIT+GEN_KG+DOM_KG", "REG"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"width_ratios": [1, 1]})
    for ax, grp, title in zip(axes, ["non-crashing", "seeded"],
                              ["Generated and seeded mutants that run", "Seeded realistic faults"]):
        s = A["scores"][grp]
        vals = [s[k]["score"] for k in order]
        lo = [s[k]["score"] - s[k]["ci"][0] for k in order]
        hi = [s[k]["ci"][1] - s[k]["score"] for k in order]
        cols = [C[3], C[3], C[6], C[1], C[0], C[1], C[0], "#9a9a9a"]
        y = np.arange(len(order))
        ax.barh(y, vals, xerr=[lo, hi], color=cols, error_kw=dict(ecolor=TXT2, lw=0.8, capsize=2))
        for yi, k in zip(y, order):
            ax.text(s[k]["ci"][1] + 0.02, yi, f'{s[k]["killed"]}/{s[k]["n"]}', va="center", fontsize=7, color=TXT)
        ax.set_yticks(y, [tr(NAMES[k]) for k in order])
        if ax is axes[0]:
            ax.invert_yaxis()
        ax.set_xlim(0, 1.25); ax.set_xlabel(tr("Mutation score")); ax.set_title(tr(title), fontsize=8.5, color=TXT)
        ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(F / f"fig_scores{SUF}.pdf", bbox_inches="tight"); plt.close(fig)


def inputs():
    rel = A["relations_split"]
    order = ["mr_scale_thousands", "mr_fmt_plain_dot", "mr_reclass", "mr_total", "mr_leverage",
             "mr_profit", "mr_convex", "mr_perm", "mr_dup"]
    lab = ["Scale\n(thousands)", "Format\n(dot decimal)", "Reclassi-\nfication", "Total\nliabilities",
           "Leverage", "Profit", "Convexity", "Permu-\ntation*", "Dupli-\ncates*"]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    x = np.arange(len(order)); w = 0.38
    for off, pool, col, name in [(-w / 2, "KG", C[0], "real KSE inputs"), (w / 2, "PL", C[3], "Polish-derived inputs")]:
        v = [rel[k][pool]["violation"] for k in order]
        e = [rel[k][pool]["exception"] for k in order]
        ax.bar(x + off, v, w, color=col, label=tr(f"relation violated, {name}"))
        ax.bar(x + off, e, w, bottom=v, color=col, alpha=0.35, label=tr(f"exception on input, {name}"))
    ax.set_xticks(x, [tr(l) for l in lab], fontsize=7.5); ax.set_ylabel(tr("Mutants killed"))
    ax.legend(loc="upper left", fontsize=7, ncol=2); ax.set_ylim(0, 80); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(F / f"fig_inputs{SUF}.pdf", bbox_inches="tight"); plt.close(fig)


def data_issues():
    d = Q["data"]
    items = [("Balance: TA = TL + EQ", d["identities"]["TA = TL + EQ"]),
             ("Assets: TA = sum of four groups", d["identities"]["TA = CA + NCA + LTR + STR"]),
             ("Liabilities: TL = CL + LTL", d["identities"]["TL = CL + LTL"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    y = np.arange(len(items))
    share = [v["violated"] / v["checked"] for _, v in items]
    ax.barh(y, share, color=C[7])
    for yi, (_, v) in zip(y, items):
        ax.text(v["violated"] / v["checked"] + 0.01, yi, f'{v["violated"]}/{v["checked"]}', va="center", fontsize=7)
    ax.set_yticks(y, [tr(n) for n, _ in items]); ax.invert_yaxis(); ax.set_xlim(0, 0.4)
    ax.set_xlabel(tr("Share of reports violating (gap > 1%)")); ax.grid(axis="y", visible=False)
    ax = axes[1]
    c = d["cells"]["styles"]
    labels = ["Plain, comma decimal", "Plain integer", "Space thousands", "Dot decimal", "Other"]
    keys = ["plain, comma decimal", "plain integer", "space thousands", "dot decimal", "other"]
    ax.barh(range(5), [c[k] for k in keys], color=[C[0], C[2], C[6], C[3], C[7]])
    ax.set_yticks(range(5), [tr(l) for l in labels], fontsize=7.5); ax.invert_yaxis()
    ax.set_xlabel(tr("Non-empty amount cells")); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(F / f"fig_data_issues{SUF}.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    approach(); scores(); inputs(); data_issues()
    print("figures written to", F)
