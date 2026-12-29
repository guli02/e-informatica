"""Run the test suites against one version of the subject system.

Usage (one version per process, so that mutants cannot affect each other):
    python -m mt.harness <dir containing package fsa> <output.json>
The context (inputs and reference values) is built once with
    python -m mt.harness --build-context
"""
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CTX_FILE = ROOT / "results/context.pkl"


def _load_sut(pkg_dir):
    sys.path.insert(0, str(pkg_dir))
    import fsa  # noqa: F401  (the version under test)
    from fsa import parsing, ratios, models, assess
    assert Path(fsa.__file__).resolve().parent.parent == Path(pkg_dir).resolve(), fsa.__file__
    return {"parse_amount": parsing.parse_amount, "extract_items": parsing.extract_items,
            "compute_ratios": ratios.compute_ratios, "train_system": models.train_system,
            "assess_batch": assess.assess_batch, "rating": assess.rating}


def build_context():
    from mt.inputs import kse_annual, polish_derived, contents_from_items
    sys.path.insert(0, str(ROOT))
    sut = _load_sut(ROOT)
    fieldmap = json.loads((ROOT / "data/kse/fieldmap.json").read_text(encoding="utf8"))
    kg_items, kg_contents, kg_labels, _ = kse_annual()
    pl_items = polish_derived()
    z = np.load(ROOT / "data/polish_split.npz")
    ctx = {"fieldmap": fieldmap, "kg_items": kg_items, "kg_contents": kg_contents,
           "kg_labels": kg_labels, "X_train": z["X_train"], "y_train": z["y_train"],
           "X_hold": z["X_hold"], "y_hold": z["y_hold"],
           "KG_contents": kg_contents, "KG_values": kg_items,
           "PL_contents": contents_from_items(pl_items, fieldmap), "PL_values": pl_items}
    from sklearn.metrics import roc_auc_score
    system = sut["train_system"](ctx["X_train"], ctx["y_train"])
    ctx["auc_pl_ref"] = float(roc_auc_score(ctx["y_hold"], system.p_integrated(ctx["X_hold"])))
    idx = [i for i, y in enumerate(kg_labels) if y is not None]
    parsed = [sut["extract_items"](c, fieldmap) for c in kg_contents]
    out = sut["assess_batch"](system, [parsed[i] for i in idx])
    ctx["auc_kg_ref"] = float(roc_auc_score([kg_labels[i] for i in idx], [o["p"] for o in out]))
    ctx["golden"] = sut["assess_batch"](system, parsed[:20])
    raw = sorted({str(v) for c in kg_contents for k, v in c.items()
                  if k.startswith("financial_stat") and isinstance(v, str)})
    ctx["raw_cells"] = raw
    CTX_FILE.parent.mkdir(exist_ok=True)
    with open(CTX_FILE, "wb") as fh:
        pickle.dump(ctx, fh)
    print("context: KG", len(kg_items), "labelled", len(idx), "positives",
          sum(kg_labels[i] for i in idx), "PL", len(pl_items), "raw cells", len(raw),
          "AUC PL", round(ctx["auc_pl_ref"], 4), "AUC KG", round(ctx["auc_kg_ref"], 4))


def _round(x):
    return None if x is None else float(f"{x:.10g}")


def fingerprint(sut, system, ctx):
    """Observable behaviour of a version, used to detect equivalent mutants."""
    parts = []
    for c in ("KG_contents", "PL_contents"):
        items = [sut["extract_items"](x, ctx["fieldmap"]) for x in ctx[c]]
        parts.append([[_round(v) if isinstance(v, float) else v for v in sorted(i.items())] for i in items])
        out = sut["assess_batch"](system, items)
        parts.append([[_round(o["p"]), _round(o["p_econ"]), _round(o["p_ml"]), o["rating"], o["rank"]] for o in out])
    parts.append([_round(sut["parse_amount"](s)) if sut["parse_amount"](s) is not None else None for s in ctx["raw_cells"]])
    parts.append([sut["rating"](p) for p in np.linspace(0, 1, 201)])
    parts.append([_round(float(v)) for v in system.p_integrated(ctx["X_hold"][:2000])])
    return hashlib.md5(json.dumps(parts, default=str).encode()).hexdigest()


def run(pkg_dir, out_file):
    from mt.suites import run_suites
    t0 = time.time()
    result = {"dir": str(pkg_dir)}
    try:
        with open(CTX_FILE, "rb") as fh:
            ctx = pickle.load(fh)
        sut = _load_sut(pkg_dir)
        system = sut["train_system"](ctx["X_train"], ctx["y_train"])
        result["tests"] = run_suites(sut, system, ctx)
        try:
            result["fingerprint"] = fingerprint(sut, system, ctx)
        except Exception as e:  # behaviour differs: crashes on some input
            result["fingerprint"] = "crash:" + type(e).__name__
        result["status"] = "ok"
    except Exception as e:
        result["status"] = "crash"
        result["error"] = f"{type(e).__name__}: {e}"[:300]
    result["seconds"] = round(time.time() - t0, 2)
    Path(out_file).write_text(json.dumps(result), encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1] == "--build-context":
        build_context()
    else:
        run(Path(sys.argv[1]), sys.argv[2])
