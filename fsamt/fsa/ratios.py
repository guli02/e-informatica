"""Financial ratios used by both components.

The ratios follow the definitions of the Polish bankruptcy data
(Tomczak 2016), so that models trained there can be applied to
statements of Kyrgyz issuers.
"""
import math

RATIO_NAMES = ["X1", "X2", "X3", "X4", "X7", "X10", "X18"]
# X1 net profit / total assets      X2 total liabilities / total assets
# X3 working capital / total assets X4 current assets / current liabilities
# X7 EBIT / total assets            X10 equity / total assets
# X18 gross profit / total assets


def _div(a, b):
    if a is None or b is None or b == 0:
        return math.nan
    return a / b


def total_liabilities(items):
    if items.get("TL") is not None:
        return items["TL"]
    if items.get("CL") is None or items.get("LTL") is None:
        return None
    return items["CL"] + items["LTL"]


def compute_ratios(items):
    """Return a dict of ratios; missing inputs give NaN."""
    ta = items.get("TA")
    tl = total_liabilities(items)
    ca, cl = items.get("CA"), items.get("CL")
    wc = None if ca is None or cl is None else ca - cl
    return {
        "X1": _div(items.get("NI"), ta),
        "X2": _div(tl, ta),
        "X3": _div(wc, ta),
        "X4": _div(ca, cl),
        "X7": _div(items.get("OP"), ta),
        "X10": _div(items.get("EQ"), ta),
        "X18": _div(items.get("GP"), ta),
    }
