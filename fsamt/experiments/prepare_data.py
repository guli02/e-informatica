"""Build the two data sets of the study.

1. data/kse/kse_reports.csv: all reports of KSE issuers with the line
   items parsed by the reference parser, plus the raw cell texts, so that
   data checks (RQ4) can look at what issuers actually typed.
2. data/polish_split.npz: Polish ratios (training / holdout split).

Usage: python experiments/prepare_data.py <kse_reports_dir> <polish_dir>
"""
import csv, glob, json, sys
from pathlib import Path

import numpy as np
from scipy.io import arff
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fsa.parsing import ITEMS, parse_amount  # noqa: E402
from fsa.ratios import RATIO_NAMES  # noqa: E402

FIELDMAP = json.loads((ROOT / "data/kse/fieldmap.json").read_text(encoding="utf8"))


def kse(report_dir):
    rows = []
    for f in sorted(glob.glob(str(Path(report_dir) / "*.json")), key=lambda p: int(Path(p).stem)):
        d = json.loads(Path(f).read_text(encoding="utf8"))
        ct = d.get("content") or {}
        if "financial_statements_21" not in ct:
            continue
        row = {"report_id": int(Path(f).stem), "company_id": d.get("companyId"),
               "company": (d.get("company") or {}).get("name"),
               "activity": ct.get("issuer_data_main_activity"),
               "period": ct.get("period"), "year": ct.get("year"),
               "confirm_date": d.get("confirm_date")}
        for name, (block, code) in ITEMS.items():
            _, start_f, end_f = FIELDMAP[f"{block}:{code}"]
            raw = ct.get(end_f)
            row[f"raw_{name}"] = "" if raw is None else str(raw)
            row[name] = parse_amount(raw)
        rows.append(row)
    out = ROOT / "data/kse/kse_reports.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("KSE reports:", len(rows), "->", out)


def polish(folder):
    frames = []
    for i in range(1, 6):
        data, _ = arff.loadarff(Path(folder) / f"{i}year.arff")
        d = pd.DataFrame(data)
        d["y"] = d.pop("class").astype(str).str.contains("1").astype(int)
        d.columns = [c.replace("Attr", "X") for c in d.columns]
        d["file"] = i
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    X = d[RATIO_NAMES].to_numpy(float)
    y = d["y"].to_numpy(int)
    rng = np.random.default_rng(2027)
    idx = rng.permutation(len(y))
    cut = int(0.7 * len(y))
    tr, ho = idx[:cut], idx[cut:]
    np.savez(ROOT / "data/polish_split.npz", X_train=X[tr], y_train=y[tr], X_hold=X[ho], y_hold=y[ho])
    print("Polish:", len(y), "records; train", len(tr), "holdout", len(ho), "failures", int(y.sum()))


if __name__ == "__main__":
    kse(sys.argv[1])
    polish(sys.argv[2])
