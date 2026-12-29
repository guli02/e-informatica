"""Test inputs: real KSE statements and inputs derived from Polish ratios."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Frozen copy of the form layout, so that test inputs never depend on the
# (possibly mutated) code under test.
REF_ITEMS = {
    "CA": ("financial_statements", "010"), "NCA": ("financial_statements", "020"),
    "LTR": ("financial_statements", "030"), "STR": ("financial_statements", "040"),
    "TA": ("financial_statements", "050"), "CL": ("financial_statements", "060"),
    "LTL": ("financial_statements", "070"), "TL": ("financial_statements", "080"),
    "EQ": ("financial_statements", "090"), "GP": ("financial_statements_2", "010"),
    "OP": ("financial_statements_2", "040"), "EBT": ("financial_statements_2", "060"),
    "NI": ("financial_statements_2", "100"),
}
ITEM_NAMES = ["CA", "NCA", "LTR", "STR", "TA", "CL", "LTL", "TL", "EQ", "GP", "OP", "EBT", "NI"]


def _clean(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def kse_annual():
    """Annual reports of KSE issuers: (item dicts, raw contents, labels).

    The label is a distress proxy: negative equity or a net loss in the
    next year's annual report; None when that report is missing.
    """
    d = pd.read_csv(ROOT / "data/kse/kse_reports.csv")
    a = d[d.period == 5].sort_values(["company_id", "year", "report_id"])
    a = a.drop_duplicates(["company_id", "year"], keep="last").reset_index(drop=True)
    items = [{k: _clean(r[k]) for k in ITEM_NAMES} for _, r in a.iterrows()]
    contents = []
    for rid in a.report_id:
        j = json.loads((ROOT / f"data/kse/reports/{rid}.json").read_text(encoding="utf8"))
        contents.append(j["content"])
    nxt = {(r.company_id, r.year): r for _, r in a.iterrows()}
    labels = []
    for _, r in a.iterrows():
        n = nxt.get((r.company_id, r.year + 1))
        if n is None or pd.isna(n.EQ) or pd.isna(n.NI):
            labels.append(None)
        else:
            labels.append(int(n.EQ < 0 or n.NI < 0))
    return items, contents, labels, a


def polish_derived(n=200, seed=11):
    """Item dicts reconstructed from Polish holdout ratios (TA = 1e6)."""
    z = np.load(ROOT / "data/polish_split.npz")
    X = z["X_hold"]
    rng = np.random.default_rng(seed)
    out = []
    for i in rng.permutation(len(X)):
        x1, x2, x3, x4, x7, x10, x18 = X[i]
        if np.any(np.isnan(X[i])) or not (1.05 < x4 < 50) or x3 <= 0:
            continue
        ta = 1e6
        cl = x3 * ta / (x4 - 1)
        ca = x4 * cl
        tl = x2 * ta
        if not (0 <= cl <= tl and ca <= ta):
            continue
        out.append({"CA": ca, "NCA": ta - ca, "LTR": 0.0, "STR": 0.0, "TA": ta,
                    "CL": cl, "LTL": tl - cl, "TL": tl, "EQ": x10 * ta,
                    "GP": x18 * ta, "OP": x7 * ta, "EBT": x7 * ta, "NI": x1 * ta})
        if len(out) == n:
            break
    return out


def render(value, style):
    """Render an amount as an issuer might type it."""
    if value is None:
        return ""
    neg = value < 0
    v = abs(value)
    if style == "plain_dot":
        s = f"{v:.2f}"
    elif style == "plain_comma":
        s = f"{v:.2f}".replace(".", ",")
    elif style == "space_comma":
        s = f"{v:,.2f}".replace(",", " ").replace(".", ",")
    elif style == "nbsp_comma":
        s = f"{v:,.2f}".replace(",", "\u00a0").replace(".", ",")
    else:
        raise ValueError(style)
    return "-" + s if neg else s


def contents_from_items(items_list, fieldmap):
    """Build KSE-like contents (space_comma style) from item dicts."""
    out = []
    for items in items_list:
        c = {}
        for name, (block, code) in REF_ITEMS.items():
            _, _, end_f = fieldmap[f"{block}:{code}"]
            c[end_f] = render(items.get(name), "space_comma")
        out.append(c)
    return out
