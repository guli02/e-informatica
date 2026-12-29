"""Mutant generation for the subject system.

Two families:
  * generated mutants: classical operators applied by AST rewriting
    (AOR, ROR, LCR, UOI, CRP, SDL) and a field-reference operator (FRS)
    that replaces a line-item key by the next key of the form;
  * seeded faults: hand-written faults modelled on mistakes that occur
    when financial statements are processed (units, columns, signs,
    batch dependence, constraint errors).
Usage: python -m mt.mutate <out_dir>
"""
import ast
import copy
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["parsing.py", "ratios.py", "models.py", "assess.py"]
ITEM_KEYS = ["CA", "NCA", "LTR", "STR", "TA", "CL", "LTL", "TL", "EQ", "GP", "OP", "EBT", "NI"]
SKIP_KEYWORDS = {"random_state", "n_jobs", "eval_metric", "max_iter", "method", "dtype", "kind"}

AOR = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}
ROR = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq,
       ast.NotEq: ast.Eq, ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.In: ast.NotIn, ast.NotIn: ast.In}
LCR = {ast.And: ast.Or, ast.Or: ast.And}


def _docstring_nodes(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                out.add(id(first.value))
    return out


def _skipped_constants(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in SKIP_KEYWORDS:
            for sub in ast.walk(node.value):
                out.add(id(sub))
    return out


def candidates(tree):
    """Yield (path_to_node, operator, description, mutate_fn) for one module."""
    docs, skipped = _docstring_nodes(tree), _skipped_constants(tree)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and type(node.op) in AOR:
            found.append((node, "AOR", f"{type(node.op).__name__}->{AOR[type(node.op)].__name__}",
                          lambda n: setattr(n, "op", AOR[type(n.op)]())))
        if isinstance(node, ast.Compare):
            for k, op in enumerate(node.ops):
                if type(op) in ROR:
                    found.append((node, "ROR", f"{type(op).__name__}->{ROR[type(op)].__name__}#{k}",
                                  lambda n, k=k: n.ops.__setitem__(k, ROR[type(n.ops[k])]())))
        if isinstance(node, ast.BoolOp):
            found.append((node, "LCR", f"{type(node.op).__name__}->{LCR[type(node.op)].__name__}",
                          lambda n: setattr(n, "op", LCR[type(n.op)]())))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.Not)):
            found.append((node, "UOI", f"remove {type(node.op).__name__}", None))
        if isinstance(node, ast.Constant) and id(node) not in docs and id(node) not in skipped:
            v = node.value
            if isinstance(v, bool):
                found.append((node, "CRP", f"{v}->{not v}", lambda n: setattr(n, "value", not n.value)))
            elif isinstance(v, (int, float)):
                new = 1 if v == 0 else (0 if v == 1 else (v + 1 if isinstance(v, int) else round(v * 1.5, 12)))
                found.append((node, "CRP", f"{v}->{new}", lambda n, new=new: setattr(n, "value", new)))
            elif isinstance(v, str) and v in ITEM_KEYS:
                nxt = ITEM_KEYS[(ITEM_KEYS.index(v) + 1) % len(ITEM_KEYS)]
                found.append((node, "FRS", f"'{v}'->'{nxt}'", lambda n, nxt=nxt: setattr(n, "value", nxt)))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef,)):
            for stmt in ast.walk(node):
                for field in ("body", "orelse"):
                    body = getattr(stmt, field, None)
                    if isinstance(body, list):
                        for k, s in enumerate(body):
                            if isinstance(s, (ast.Assign, ast.AugAssign, ast.Expr)) and id(getattr(s, "value", None)) not in docs:
                                found.append((stmt, "SDL", f"delete {field}[{k}] line {s.lineno}",
                                              lambda n, f=field, k=k: getattr(n, f).__setitem__(k, ast.Pass())))
    return found


def _index(tree):
    return {id(n): i for i, n in enumerate(ast.walk(tree))}


def generate(out_dir):
    out_dir = Path(out_dir)
    meta = []
    for fname in FILES:
        src = (ROOT / "fsa" / fname).read_text(encoding="utf8")
        tree = ast.parse(src)
        idx = _index(tree)
        for node, op, desc, fn in candidates(tree):
            t2 = copy.deepcopy(tree)
            target = list(ast.walk(t2))[idx[id(node)]]
            if op == "UOI":
                parent = None
                for p in ast.walk(t2):
                    for name, value in ast.iter_fields(p):
                        if value is target:
                            parent, attr, pos = p, name, None
                        elif isinstance(value, list) and target in value:
                            parent, attr, pos = p, name, value.index(target)
                if parent is None:
                    continue
                if pos is None:
                    setattr(parent, attr, target.operand)
                else:
                    getattr(parent, attr)[pos] = target.operand
            else:
                fn(target)
            ast.fix_missing_locations(t2)
            try:
                code = ast.unparse(t2)
                compile(code, fname, "exec")
            except Exception:
                continue
            if code == ast.unparse(tree):
                continue
            mid = f"G{len(meta) + 1:04d}"
            line = getattr(node, "lineno", None)
            meta.append({"id": mid, "family": "generated", "file": fname, "operator": op,
                         "line": line, "desc": desc, "code": code})
    for k, sf in enumerate(SEEDED, 1):
        src = (ROOT / "fsa" / sf["file"]).read_text(encoding="utf8")
        assert src.count(sf["old"]) == 1, sf["name"]
        meta.append({"id": f"S{k:02d}", "family": "seeded", "file": sf["file"], "operator": sf["category"],
                     "line": None, "desc": sf["name"], "code": src.replace(sf["old"], sf["new"])})
    for m in meta:
        d = out_dir / m["id"]
        shutil.copytree(ROOT / "fsa", d / "fsa", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
        (d / "fsa" / m["file"]).write_text(m.pop("code"), encoding="utf8")
    (out_dir / "mutants.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf8")
    print("mutants:", len(meta))


# Seeded faults: realistic mistakes in statement processing.
SEEDED = [
    {"name": "decimal comma read as thousands separator", "category": "parsing", "file": "parsing.py",
     "old": '    elif "," in s:\n        s = s.replace(",", ".")', "new": '    elif "," in s:\n        s = s.replace(",", "")'},
    {"name": "minus sign ignored", "category": "parsing", "file": "parsing.py",
     "old": "    return -value if negative else value", "new": "    return value"},
    {"name": "start-of-period column used", "category": "parsing", "file": "parsing.py",
     "old": "out[name] = parse_amount(content.get(end_field))", "new": "out[name] = parse_amount(content.get(start_field))"},
    {"name": "non-breaking space not removed", "category": "parsing", "file": "parsing.py",
     "old": '_SPACES = re.compile(r"[\\s\\u00a0\\u202f\']")', "new": '_SPACES = re.compile(r"[ \']")'},
    {"name": "current ratio inverted", "category": "ratios", "file": "ratios.py",
     "old": '"X4": _div(ca, cl),', "new": '"X4": _div(cl, ca),'},
    {"name": "working capital uses total liabilities", "category": "ratios", "file": "ratios.py",
     "old": "wc = None if ca is None or cl is None else ca - cl", "new": "wc = None if ca is None or tl is None else ca - tl"},
    {"name": "net profit replaced by profit before tax", "category": "ratios", "file": "ratios.py",
     "old": '"X1": _div(items.get("NI"), ta),', "new": '"X1": _div(items.get("EBT"), ta),'},
    {"name": "total liabilities fallback ignores long-term debt", "category": "ratios", "file": "ratios.py",
     "old": '    return items["CL"] + items["LTL"]', "new": '    return items["CL"]'},
    {"name": "gross profit taken in thousands", "category": "units", "file": "ratios.py",
     "old": '"X18": _div(items.get("GP"), ta),', "new": '"X18": _div(items.get("GP"), ta / 1000 if ta else ta),'},
    {"name": "ratios scaled by a fixed currency rate", "category": "units", "file": "ratios.py",
     "old": '"X7": _div(items.get("OP"), ta),', "new": '"X7": _div(items.get("OP"), ta) if ta is None or abs(ta) < 1e9 else _div(items.get("OP") / 87.45, ta),'},
    {"name": "winsorisation limits refitted on each batch", "category": "batch", "file": "models.py",
     "old": "    def transform(self, X):\n        return self._clip(X)",
     "new": "    def transform(self, X):\n        lo = np.nanquantile(X, LOWER_Q, axis=0) if len(X) > 30 else self.lo\n        return np.clip(np.where(np.isnan(X), self.med, X), lo, self.hi)"},
    {"name": "missing values imputed with batch medians", "category": "batch", "file": "models.py",
     "old": "        Z = np.where(np.isnan(X), self.med, X)",
     "new": "        med = np.where(np.isnan(np.nanmedian(X, axis=0)), self.med, np.nanmedian(X, axis=0)) if len(X) > 30 else self.med\n        Z = np.where(np.isnan(X), med, X)"},
    {"name": "monotone constraint of leverage flipped", "category": "constraints", "file": "models.py",
     "old": 'DIRECTION = {"X1": -1, "X2": 1,', "new": 'DIRECTION = {"X1": -1, "X2": -1,'},
    {"name": "monotone constraints not passed to the learner", "category": "constraints", "file": "models.py",
     "old": "monotone_constraints=constraints, ", "new": ""},
    {"name": "sign constraints dropped in the econometric component", "category": "constraints", "file": "models.py",
     "old": "bounds = [(None, None)] + [(0, None) if s > 0 else (None, 0) for s in self.signs]",
     "new": "bounds = [(None, None)] * (k + 1)"},
    {"name": "econometric component fed unstandardised ratios", "category": "integration", "file": "models.py",
     "old": "        return self.econ.predict_proba(self.prep.standardise(X))[:, 1]",
     "new": "        return self.econ.predict_proba(self.prep.transform(X))[:, 1]"},
    {"name": "integration uses econometric probability twice", "category": "integration", "file": "assess.py",
     "old": "    pm = system.p_ml(X)", "new": "    pm = system.p_econ(X)"},
    {"name": "rank computed in descending order of risk", "category": "integration", "file": "assess.py",
     "old": 'ranks = np.searchsorted(np.sort(p), p, side="left") + 1',
     "new": 'ranks = len(p) - np.searchsorted(np.sort(p), p, side="right") + 1'},
    {"name": "rating thresholds applied to econometric probability", "category": "integration", "file": "assess.py",
     "old": '"rating": rating(p[i]),', "new": '"rating": rating(pe[i]),'},
    {"name": "ratio order differs between training and assessment", "category": "integration", "file": "assess.py",
     "old": "return np.array([[r[n] for n in RATIO_NAMES] for r in rows], dtype=float)",
     "new": "return np.array([[r[n] for n in sorted(RATIO_NAMES)] for r in rows], dtype=float)"},
]

if __name__ == "__main__":
    generate(sys.argv[1])
