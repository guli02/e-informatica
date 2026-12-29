"""Test suites applied to the system under test (SUT).

Each test returns True when it passes. A test that raises fails.
Suites:
  ACC_PL  accuracy acceptance test on the Polish holdout
  ACC_KG  accuracy acceptance test on labelled KSE firm-years
  UNIT    example-based unit tests, as a developer would write them
  GEN     generic metamorphic relations (domain-agnostic)
  DOM     domain-informed metamorphic relations
  REG     golden-output regression test (needs a trusted earlier version)
"""
import copy
import math

import numpy as np
from sklearn.metrics import roc_auc_score

from .inputs import render, REF_ITEMS

TOL = 1e-9


def _close(a, b, tol=TOL):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _same_outputs(o1, o2):
    if len(o1) != len(o2):
        return False
    for a, b in zip(o1, o2):
        if a["rating"] != b["rating"] or not _close(a["p"], b["p"]):
            return False
        if not (_close(a["p_econ"], b["p_econ"]) and _close(a["p_ml"], b["p_ml"])):
            return False
    return True


def _guard(fn):
    try:
        return bool(fn())
    except Exception:
        return False


# ---------------------------------------------------------------- accuracy
def acc_tests(sut, system, ctx, kg_items):
    def pl():
        p = system.p_integrated(ctx["X_hold"])
        return np.all(np.isfinite(p)) and roc_auc_score(ctx["y_hold"], p) >= ctx["auc_pl_ref"] - 0.02

    def kg():
        idx = [i for i, y in enumerate(ctx["kg_labels"]) if y is not None]
        out = sut["assess_batch"](system, [kg_items[i] for i in idx])
        p = [o["p"] for o in out]
        y = [ctx["kg_labels"][i] for i in idx]
        return np.all(np.isfinite(p)) and roc_auc_score(y, p) >= ctx["auc_kg_ref"] - 0.05

    return {"ACC_PL": {"acc_pl": _guard(pl)}, "ACC_KG": {"acc_kg": _guard(kg)}}


# ---------------------------------------------------------------- unit
TOY = {"CA": 50.0, "NCA": 40.0, "LTR": 0.0, "STR": 10.0, "TA": 100.0, "CL": 25.0,
       "LTL": 35.0, "TL": 60.0, "EQ": 40.0, "GP": 20.0, "OP": 8.0, "EBT": 7.0, "NI": 5.0}


def unit_tests(sut, system, ctx):
    pa, cr, rt, ab = sut["parse_amount"], sut["compute_ratios"], sut["rating"], sut["assess_batch"]
    t = {}
    t["u_parse_space_comma"] = _guard(lambda: pa("1 234,50") == 1234.5)
    t["u_parse_negative"] = _guard(lambda: pa("-25 556 148,00") == -25556148.0)
    t["u_parse_empty"] = _guard(lambda: pa("") is None and pa(None) is None)
    t["u_parse_dot"] = _guard(lambda: pa("1234.5") == 1234.5)
    t["u_parse_text"] = _guard(lambda: pa("Отсутствуют") is None)

    def ratios_toy():
        r = cr(TOY)
        exp = {"X1": 0.05, "X2": 0.6, "X3": 0.25, "X4": 2.0, "X7": 0.08, "X10": 0.4, "X18": 0.2}
        return all(_close(r[k], v) for k, v in exp.items())
    t["u_ratios_toy"] = _guard(ratios_toy)
    t["u_ratios_missing_ta"] = _guard(lambda: math.isnan(cr({**TOY, "TA": None})["X1"]))
    t["u_tl_fallback"] = _guard(lambda: _close(cr({**TOY, "TL": None})["X2"], 0.6))
    t["u_rating"] = _guard(lambda: rt(0.01) == "A" and rt(0.10) == "B" and rt(0.2) == "C" and rt(0.9) == "D")
    t["u_assess_empty"] = _guard(lambda: ab(system, []) == [])

    def assess_toy():
        out = ab(system, [TOY, {**TOY, "NI": -20.0, "EQ": 5.0}, {**TOY, "TL": 95.0}])
        ok = all(0 <= o["p"] <= 1 and 0 <= o["p_econ"] <= 1 and 0 <= o["p_ml"] <= 1 for o in out)
        return ok and sorted(o["rank"] for o in out) == [1, 2, 3]
    t["u_assess_range_rank"] = _guard(assess_toy)

    def extract_one():
        items = sut["extract_items"](ctx["kg_contents"][0], ctx["fieldmap"])
        return _close(items["TA"], ctx["kg_items"][0]["TA"])
    t["u_extract_known_report"] = _guard(extract_one)
    return {"UNIT": t}


# ---------------------------------------------------------------- MRs
def _assess(sut, system, batch):
    return sut["assess_batch"](system, batch)


def generic_mrs(sut, system, items, src):
    t = {}

    def perm():
        rng = np.random.default_rng(5)
        order = rng.permutation(len(items))
        o1 = src
        o2 = _assess(sut, system, [items[i] for i in order])
        back = [None] * len(items)
        for pos, i in enumerate(order):
            back[i] = o2[pos]
        return _same_outputs(o1, back) and all(o1[i]["rank"] == back[i]["rank"] for i in range(len(items)))
    t["mr_perm"] = _guard(perm)

    def dup():
        extra = [copy.deepcopy(items[i]) for i in range(min(10, len(items)))]
        o2 = _assess(sut, system, items + extra)[: len(items)]
        return _same_outputs(src, o2)
    t["mr_dup"] = _guard(dup)
    return t


def _scaled(items, k):
    return [{key: (None if v is None else v * k) for key, v in it.items()} for it in items]


def domain_mrs(sut, system, items, contents, values, fieldmap, src):
    """values: reference numeric values of the cells in contents (for re-rendering)."""
    t = {}
    for k, name in [(1e-3, "thousands"), (1 / 87.45, "usd"), (1e3, "units")]:
        t[f"mr_scale_{name}"] = _guard(lambda k=k: _same_outputs(src, _assess(sut, system, _scaled(items, k))))

    def fmt(style):
        def run():
            ext = sut["extract_items"]
            base = [ext(c, fieldmap) for c in contents]
            alt_contents = []
            for c, vals in zip(contents, values):
                c2 = dict(c)
                for name, (block, code) in REF_ITEMS.items():
                    end_f = fieldmap[f"{block}:{code}"][2]
                    if vals.get(name) is not None:
                        c2[end_f] = render(vals[name], style)
                alt_contents.append(c2)
            alt = [ext(c, fieldmap) for c in alt_contents]
            return _same_outputs(_assess(sut, system, base), _assess(sut, system, alt))
        return run
    for style in ["plain_dot", "plain_comma", "nbsp_comma"]:
        t[f"mr_fmt_{style}"] = _guard(fmt(style))

    def reclass():
        follow = []
        for it in items:
            it2 = dict(it)
            if it2.get("NCA") is not None and it2["NCA"] > 0:
                moved = 0.3 * it2["NCA"]
                it2["NCA"] -= moved
                it2["LTR"] = (it2.get("LTR") or 0.0) + moved
            follow.append(it2)
        return _same_outputs(src, _assess(sut, system, follow))
    t["mr_reclass"] = _guard(reclass)

    def total():
        idx = [i for i, it in enumerate(items)
               if None not in (it.get("TL"), it.get("CL"), it.get("LTL")) and it["TL"] == it["CL"] + it["LTL"]]
        follow = [{**items[i], "TL": None} for i in idx]
        return _same_outputs([src[i] for i in idx], _assess(sut, system, follow))
    t["mr_total"] = _guard(total)

    def lev():
        idx, follow = [], []
        for i, it in enumerate(items):
            if None in (it.get("TA"), it.get("EQ"), it.get("TL"), it.get("LTL")) or it["TA"] <= 0:
                continue
            d = 0.1 * it["TA"]
            idx.append(i)
            follow.append({**it, "EQ": it["EQ"] - d, "LTL": it["LTL"] + d, "TL": it["TL"] + d})
        o2 = _assess(sut, system, follow)
        return all(o2[j]["p"] >= src[i]["p"] - 1e-12 and o2[j]["p_ml"] >= src[i]["p_ml"] - 1e-12
                   and o2[j]["p_econ"] >= src[i]["p_econ"] - 1e-12 for j, i in enumerate(idx))
    t["mr_leverage"] = _guard(lev)

    def prof():
        idx, follow = [], []
        for i, it in enumerate(items):
            need = ("TA", "EQ", "TL", "LTL", "NI", "OP", "GP", "EBT")
            if any(it.get(k) is None for k in need) or it["TA"] <= 0 or it["LTL"] <= 0:
                continue
            d = min(0.05 * it["TA"], it["LTL"])
            idx.append(i)
            follow.append({**it, "NI": it["NI"] + d, "OP": it["OP"] + d, "GP": it["GP"] + d,
                           "EBT": it["EBT"] + d, "EQ": it["EQ"] + d,
                           "LTL": it["LTL"] - d, "TL": it["TL"] - d})
        o2 = _assess(sut, system, follow)
        return all(o2[j]["p"] <= src[i]["p"] + 1e-12 and o2[j]["p_ml"] <= src[i]["p_ml"] + 1e-12
                   and o2[j]["p_econ"] <= src[i]["p_econ"] + 1e-12 for j, i in enumerate(idx))
    t["mr_profit"] = _guard(prof)

    def convex():
        order = sorted(range(len(src)), key=lambda i: src[i]["p"])
        grades = "ABCD"
        mono = all(grades.index(src[a]["rating"]) <= grades.index(src[b]["rating"])
                   for a, b in zip(order, order[1:]))
        inside = all(min(o["p_econ"], o["p_ml"]) - 1e-12 <= o["p"] <= max(o["p_econ"], o["p_ml"]) + 1e-12 for o in src)
        return mono and inside
    t["mr_convex"] = _guard(convex)
    return t


def regression_test(sut, system, ctx, kg_items):
    def run():
        out = _assess(sut, system, kg_items[:20])
        return _same_outputs(out, ctx["golden"])
    return {"REG": {"reg_golden": _guard(run)}}


def run_suites(sut, system, ctx):
    """Run every suite on both input pools; returns {suite: {test: bool}}."""
    res = {}
    parsed = {}
    for pool in ("KG", "PL"):
        try:
            parsed[pool] = [sut["extract_items"](c, ctx["fieldmap"]) for c in ctx[f"{pool}_contents"]]
        except Exception:
            parsed[pool] = None
    kg = parsed["KG"] if parsed["KG"] is not None else []
    res.update(acc_tests(sut, system, ctx, kg))
    res.update(unit_tests(sut, system, ctx))
    res.update(regression_test(sut, system, ctx, kg))
    for pool in ("KG", "PL"):
        items, contents, values = parsed[pool], ctx[f"{pool}_contents"], ctx[f"{pool}_values"]
        try:
            src = _assess(sut, system, items)
        except Exception:
            src = None
        res[f"INFO_{pool}"] = {"source_assessment_failed": src is None or items is None or len(src) != len(items)}
        if src is None or items is None or len(src) != len(items):
            res[f"GEN_{pool}"] = {"mr_perm": False, "mr_dup": False}
            res[f"DOM_{pool}"] = {k: False for k in DOMAIN_TESTS}
            continue
        res[f"GEN_{pool}"] = generic_mrs(sut, system, items, src)
        res[f"DOM_{pool}"] = domain_mrs(sut, system, items, contents, values, ctx["fieldmap"], src)
    return res


DOMAIN_TESTS = ["mr_scale_thousands", "mr_scale_usd", "mr_scale_units", "mr_fmt_plain_dot",
                "mr_fmt_plain_comma", "mr_fmt_nbsp_comma", "mr_reclass", "mr_total",
                "mr_leverage", "mr_profit", "mr_convex"]
