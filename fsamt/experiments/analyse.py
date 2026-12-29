"""Mutation scores, statistics and per-relation contributions (RQ1-RQ3)."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
SUITES = ["ACC_PL", "ACC_KG", "UNIT", "GEN_KG", "DOM_KG", "GEN_PL", "DOM_PL", "REG"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar(a, b):
    """Exact McNemar test on paired kill vectors a, b (lists of bool)."""
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n = n01 + n10
    p = 1.0 if n == 0 else binomtest(min(n01, n10), n, 0.5).pvalue
    return n10, n01, p


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    m = len(ps)
    run = 0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    R = json.loads((ROOT / "results/mutation_results.json").read_text(encoding="utf8"))
    orig = json.loads((ROOT / "results/original.json").read_text(encoding="utf8"))
    equivalent = [k for k, r in R.items() if r.get("fingerprint") == orig["fingerprint"]]
    live = [k for k in R if k not in equivalent]
    crash = [k for k in live if R[k]["status"] != "ok"]

    def killed_by(k, suite, test=None):
        r = R[k]
        if r["status"] != "ok":
            return True
        t = r["tests"][suite]
        return (not t[test]) if test else not all(t.values())

    def kills(keys, suites):
        return [any(killed_by(k, s) for s in suites) for k in keys]

    groups = {"all": live, "generated": [k for k in live if R[k]["family"] == "generated"],
              "seeded": [k for k in live if R[k]["family"] == "seeded"],
              "non-crashing": [k for k in live if R[k]["status"] == "ok"]}
    combos = {s: [s] for s in SUITES}
    combos["UNIT+GEN_KG+DOM_KG"] = ["UNIT", "GEN_KG", "DOM_KG"]
    combos["UNIT+ACC_PL+ACC_KG"] = ["UNIT", "ACC_PL", "ACC_KG"]
    combos["GEN_KG+DOM_KG"] = ["GEN_KG", "DOM_KG"]
    scores = {}
    for g, keys in groups.items():
        scores[g] = {}
        for name, ss in combos.items():
            v = kills(keys, ss)
            k = int(sum(v))
            lo, hi = wilson(k, len(keys))
            scores[g][name] = {"killed": k, "n": len(keys), "score": k / len(keys) if keys else np.nan,
                               "ci": [lo, hi]}
    # pairwise tests on non-crashing mutants (crashes are killed by every suite)
    nc = groups["non-crashing"]
    pairs = [("DOM_KG", s) for s in ["ACC_PL", "ACC_KG", "UNIT", "GEN_KG", "DOM_PL"]]
    pairs += [("UNIT+GEN_KG+DOM_KG", "UNIT+ACC_PL+ACC_KG"), ("UNIT+GEN_KG+DOM_KG", "REG")]
    tests = []
    for a, b in pairs:
        n10, n01, p = mcnemar(kills(nc, combos[a]), kills(nc, combos[b]))
        tests.append({"a": a, "b": b, "only_a": n10, "only_b": n01, "p": p})
    adj = holm(np.array([t["p"] for t in tests]))
    for t, q in zip(tests, adj):
        t["p_holm"] = float(q)
    # per-test contributions among label-free suites on non-crashing mutants
    label_free = [("UNIT", t) for t in R[nc[0]]["tests"]["UNIT"]] + \
                 [("GEN_KG", t) for t in R[nc[0]]["tests"]["GEN_KG"]] + \
                 [("DOM_KG", t) for t in R[nc[0]]["tests"]["DOM_KG"]]
    vec = {f"{s}:{t}": [killed_by(k, s, t) for k in nc] for s, t in label_free}
    union = [any(v[i] for v in vec.values()) for i in range(len(nc))]
    contrib = {}
    for name, v in vec.items():
        others = [any(vec[o][i] for o in vec if o != name) for i in range(len(nc))]
        contrib[name] = {"kills": int(sum(v)), "unique": int(sum(1 for i in range(len(nc)) if v[i] and not others[i]))}
    # greedy minimal subset reaching the union
    chosen, covered = [], [False] * len(nc)
    while sum(covered) < sum(union):
        best = max(vec, key=lambda n: sum(1 for i in range(len(nc)) if vec[n][i] and not covered[i]))
        chosen.append(best)
        covered = [c or vec[best][i] for i, c in enumerate(covered)]
    # per relation, KG vs PL inputs
    rel = {}
    for t in R[nc[0]]["tests"]["DOM_KG"]:
        a = [killed_by(k, "DOM_KG", t) for k in nc]
        b = [killed_by(k, "DOM_PL", t) for k in nc]
        rel[t] = {"KG": int(sum(a)), "PL": int(sum(b)), "p": mcnemar(a, b)[2]}
    for t in R[nc[0]]["tests"]["GEN_KG"]:
        a = [killed_by(k, "GEN_KG", t) for k in nc]
        b = [killed_by(k, "GEN_PL", t) for k in nc]
        rel[t] = {"KG": int(sum(a)), "PL": int(sum(b)), "p": mcnemar(a, b)[2]}
    # by operator / category
    ops = {}
    for k in live:
        op = R[k]["operator"]
        ops.setdefault(op, []).append(k)
    by_op = {op: {"n": len(ks), **{s: int(sum(kills(ks, combos[s]))) for s in
                                    ["ACC_PL", "ACC_KG", "UNIT", "GEN_KG", "DOM_KG", "UNIT+GEN_KG+DOM_KG", "REG"]}}
             for op, ks in sorted(ops.items())}
    survivors = [{"id": k, "family": R[k]["family"], "operator": R[k]["operator"], "file": R[k]["file"],
                  "desc": R[k]["desc"]} for k in live if not any(killed_by(k, s) for s in SUITES)]
    seeded = [{"id": k, "desc": R[k]["desc"], "category": R[k]["operator"],
               "killed": [s for s in SUITES if killed_by(k, s)]} for k in groups["seeded"]]
    out = {"n_mutants": len(R), "equivalent": len(equivalent), "live": len(live), "crash": len(crash),
           "scores": scores, "tests": tests, "contrib": contrib, "minimal_set": chosen,
           "relations_KG_vs_PL": rel, "by_operator": by_op, "survivors": survivors, "seeded": seeded,
           "seconds_median": float(np.median([R[k]["seconds"] for k in live if "seconds" in R[k]]))}
    (ROOT / "results/analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf8")
    for g in scores:
        print(g, {n: f'{v["killed"]}/{v["n"]}' for n, v in scores[g].items()})
    for t in tests:
        print(t)
    print("minimal", chosen)
    print("relations", rel)
    print("survivors", len(survivors))


if __name__ == "__main__":
    main()
