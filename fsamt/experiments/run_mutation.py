"""Run the test harness on every mutant (resumable, two worker processes).

Usage: python experiments/run_mutation.py <mutant_dir> [workers]
Writes results/mutants/<id>.json and results/mutation_results.json.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/mutants"
TIMEOUT = 180


def run_one(mdir):
    out = OUT / f"{mdir.name}.json"
    if out.exists():
        return
    try:
        subprocess.run([sys.executable, "-m", "mt.harness", str(mdir), str(out)], cwd=ROOT,
                       timeout=TIMEOUT, capture_output=True)
    except subprocess.TimeoutExpired:
        out.write_text(json.dumps({"status": "timeout"}))
    if not out.exists():
        out.write_text(json.dumps({"status": "crash", "error": "process died"}))


def main(mutant_dir, workers=2):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(mutant_dir) / "mutants.json").read_text(encoding="utf8"))
    dirs = [Path(mutant_dir) / m["id"] for m in meta]
    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(run_one, dirs), 1):
            if k % 20 == 0:
                print(k, "/", len(dirs), flush=True)
    results = {}
    for m in meta:
        r = json.loads((OUT / f"{m['id']}.json").read_text(encoding="utf8"))
        results[m["id"]] = {**m, **{k: v for k, v in r.items() if k != "dir"}}
    (ROOT / "results/mutation_results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False),
                                                        encoding="utf8")
    print("done", len(results))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
