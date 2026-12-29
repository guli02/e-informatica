"""Execution cost of each suite and the statistical resolution of the
accuracy tests (bootstrap confidence intervals of the reference AUC)."""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mt.harness import _load_sut  # noqa: E402
from mt import suites as S  # noqa: E402


def bootstrap_auc(y, p, reps=2000, seed=3):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ctx = pickle.load(open(ROOT / "results/context.pkl", "rb"))
    sut = _load_sut(ROOT)
    t = time.perf_counter()
    system = sut["train_system"](ctx["X_train"], ctx["y_train"])
    train_s = time.perf_counter() - t
    kg = [sut["extract_items"](c, ctx["fieldmap"]) for c in ctx["KG_contents"]]
    pl = [sut["extract_items"](c, ctx["fieldmap"]) for c in ctx["PL_contents"]]
    timing = {}
    reps = 5
    jobs = {
        "ACC_PL+ACC_KG": lambda: S.acc_tests(sut, system, ctx, kg),
        "UNIT": lambda: S.unit_tests(sut, system, ctx),
        "REG": lambda: S.regression_test(sut, system, ctx, kg),
        "GEN_KG": lambda: S.generic_mrs(sut, system, kg, sut["assess_batch"](system, kg)),
        "DOM_KG": lambda: S.domain_mrs(sut, system, kg, ctx["KG_contents"], ctx["KG_values"], ctx["fieldmap"],
                                       sut["assess_batch"](system, kg)),
    }
    for name, fn in jobs.items():
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        timing[name] = float(np.median(ts))
    idx = [i for i, y in enumerate(ctx["kg_labels"]) if y is not None]
    pk = [o["p"] for o in sut["assess_batch"](system, [kg[i] for i in idx])]
    yk = [ctx["kg_labels"][i] for i in idx]
    out = {"train_seconds": train_s, "suite_seconds_median": timing,
           "auc_pl": ctx["auc_pl_ref"], "auc_pl_ci": bootstrap_auc(ctx["y_hold"], system.p_integrated(ctx["X_hold"])),
           "auc_kg": ctx["auc_kg_ref"], "auc_kg_ci": bootstrap_auc(yk, pk),
           "kg_labelled": len(idx), "kg_positive": int(sum(yk)), "pl_holdout": int(len(ctx["y_hold"])),
           "pl_holdout_positive": int(ctx["y_hold"].sum())}
    (ROOT / "results/cost_power.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
