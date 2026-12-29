"""RQ4: what the relations reveal on real data, without seeded faults.

1. Data-level checks of all KSE reports: accounting identities, number
   formats that the reference parser rejects, and unit jumps between
   consecutive reports of the same issuer (the data analogue of MR-SCALE).
2. Relation violations of design alternatives of the subject system that
   a developer could plausibly have shipped: an unconstrained logit and a
   rank computation without tie handling.
"""
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fsa import train_system, assess_batch, extract_items  # noqa: E402
from fsa.parsing import parse_amount  # noqa: E402
from fsa.ratios import RATIO_NAMES  # noqa: E402


def rel_gap(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1.0)


def data_checks():
    d = pd.read_csv(ROOT / "data/kse/kse_reports.csv")
    out = {"reports": int(len(d)), "issuers": int(d.company_id.nunique()),
           "annual": int((d.period == 5).sum()), "years": sorted(int(y) for y in d.year.dropna().unique())}
    checks = {
        "TA = CA + NCA + LTR + STR": lambda r: (r.TA, r.CA + r.NCA + r.LTR + r.STR),
        "TL = CL + LTL": lambda r: (r.TL, r.CL + r.LTL),
        "TA = TL + EQ": lambda r: (r.TA, r.TL + r.EQ),
    }
    res = {}
    for name, f in checks.items():
        n = viol = 0
        for _, r in d.iterrows():
            a, b = f(r)
            if pd.isna(a) or pd.isna(b):
                continue
            n += 1
            viol += rel_gap(a, b) > 0.01
        res[name] = {"checked": n, "violated": int(viol)}
    out["identities"] = res
    # raw cell formats
    raw_cols = [c for c in d.columns if c.startswith("raw_")]
    cells = d[raw_cols].fillna("").astype(str).to_numpy().ravel()
    nonempty = [c for c in cells if c.strip() != ""]
    unparsed = [c for c in nonempty if parse_amount(c) is None]
    styles = {"space thousands": r"-?\d{1,3}( \d{3})+(,\d+)?", "plain, comma decimal": r"-?\d+,\d+",
              "plain integer": r"-?\d+", "dot decimal": r"-?\d+\.\d+"}
    counts = {k: int(sum(bool(re.fullmatch(p, c.strip())) for c in nonempty)) for k, p in styles.items()}
    counts["other"] = int(len(nonempty) - sum(counts.values()))
    irregular = [c for c in nonempty if re.fullmatch(r"-?\d+( \d+)+(,\d+)?", c.strip())
                 and not re.fullmatch(r"-?\d{1,3}( \d{3})+(,\d+)?", c.strip())]
    out["cells"] = {"nonempty": len(nonempty), "unparsed": len(unparsed), "styles": counts,
                    "irregular_grouping": len(irregular),
                    "unparsed_examples": sorted(set(unparsed))[:12],
                    "irregular_examples": sorted(set(irregular))[:8]}
    # unit jumps between consecutive reports of one issuer
    jumps = 0
    pairs = 0
    issuers = set()
    for cid, g in d.dropna(subset=["TA"]).sort_values(["year", "period", "report_id"]).groupby("company_id"):
        ta = g.TA.to_numpy()
        for a, b in zip(ta, ta[1:]):
            if a > 0 and b > 0:
                pairs += 1
                if max(a / b, b / a) >= 500:
                    jumps += 1
                    issuers.add(cid)
    out["unit_jumps"] = {"pairs": pairs, "jumps": jumps, "issuers": len(issuers)}
    empty = d[(d.period == 5)][["TA", "TL", "EQ", "NI"]].isna().all(axis=1) | (d[(d.period == 5)].TA == 0)
    out["annual_without_usable_assets"] = int(empty.sum())
    return out


def design_alternatives():
    ctx = pickle.load(open(ROOT / "results/context.pkl", "rb"))
    system = train_system(ctx["X_train"], ctx["y_train"])
    items = [extract_items(c, ctx["fieldmap"]) for c in ctx["KG_contents"]]
    out = {}
    # unconstrained logit in place of the sign-constrained one
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(system.prep.standardise(ctx["X_train"]), ctx["y_train"])
    out["unconstrained_logit_coef"] = dict(zip(RATIO_NAMES, [round(float(c), 3) for c in lr.coef_[0]]))
    from sklearn.metrics import roc_auc_score
    out["auc_holdout_unconstrained"] = float(roc_auc_score(ctx["y_hold"], lr.predict_proba(system.prep.standardise(ctx["X_hold"]))[:, 1]))
    out["auc_holdout_constrained"] = float(roc_auc_score(ctx["y_hold"], system.p_econ(ctx["X_hold"])))
    from fsa.assess import ratio_matrix

    def p_unc(batch):
        return lr.predict_proba(system.prep.standardise(ratio_matrix(batch)))[:, 1]

    for pool, batch in [("KG", items), ("PL", [extract_items(c, ctx["fieldmap"]) for c in ctx["PL_contents"]])]:
        src = p_unc(batch)
        idx, fol = [], []
        for i, it in enumerate(batch):
            if None in (it.get("TA"), it.get("EQ"), it.get("TL"), it.get("LTL")) or it["TA"] <= 0:
                continue
            dlt = 0.1 * it["TA"]
            idx.append(i)
            fol.append({**it, "EQ": it["EQ"] - dlt, "LTL": it["LTL"] + dlt, "TL": it["TL"] + dlt})
        p2 = p_unc(fol)
        viol = int(sum(p2[j] < src[i] - 1e-12 for j, i in enumerate(idx)))
        out[f"leverage_violations_unconstrained_{pool}"] = {"firms": len(idx), "violations": viol}
    # ranks without tie handling (argsort), as in the first version
    p = np.array([o["p"] for o in assess_batch(system, items)])
    vals, counts = np.unique(np.round(p, 12), return_counts=True)
    out["tied_groups_KG"] = int((counts > 1).sum())
    out["tied_firms_KG"] = int(counts[counts > 1].sum())
    plp = np.array([o["p"] for o in assess_batch(system, [extract_items(c, ctx["fieldmap"]) for c in ctx["PL_contents"]])])
    out["tied_groups_PL"] = int((np.unique(np.round(plp, 12), return_counts=True)[1] > 1).sum())
    # firms without usable data still receive a rating
    nodata = [i for i, it in enumerate(items) if not it.get("TA")]
    outs = assess_batch(system, items)
    out["no_asset_data_firms"] = len(nodata)
    out["no_asset_data_ratings"] = sorted({outs[i]["rating"] for i in nodata})
    return out


if __name__ == "__main__":
    res = {"data": data_checks(), "design": design_alternatives()}
    (ROOT / "results/rq4.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf8")
    print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
