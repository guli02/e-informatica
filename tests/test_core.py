"""Unit, property and metamorphic tests for the XAES components (run: pytest -q)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xaes import data as D  # noqa: E402
from xaes import explain as E  # noqa: E402
from xaes import metrics as M  # noqa: E402
from xaes import models as MD  # noqa: E402
from xaes import recourse as R  # noqa: E402

rng = np.random.default_rng(0)


def toy(n=1500):
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n)})
    y = (X.a + 0.5 * X.b + rng.normal(scale=0.5, size=n) > 1.5).astype(int).values
    return X, y


# ---------------- metrics
def test_ece_perfectly_calibrated_is_small():
    p = rng.uniform(size=20000)
    y = (rng.uniform(size=20000) < p).astype(int)
    assert M.ece(y, p) < 0.02


def test_cliffs_delta_bounds_and_symmetry():
    a, b = rng.normal(size=30), rng.normal(size=30) + 1
    d = M.cliffs_delta(a, b)
    assert -1 <= d <= 1 and np.isclose(d, -M.cliffs_delta(b, a))
    assert M.cliffs_delta(b + 100, a) == 1.0


def test_holm_monotone_and_bounded():
    adj = M.holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert adj["x"] <= adj["z"] <= adj["y"] <= 1


def test_metamorphic_auc_invariant_to_monotone_transform():
    y = rng.integers(0, 2, 500); p = rng.uniform(size=500)
    assert np.isclose(M.evaluate(y, p)["auc"], M.evaluate(y, p ** 3)["auc"])


# ---------------- data
def test_horizon_targets_nested():
    df = pd.DataFrame({"company_name": ["A"] * 5 + ["B"] * 3,
                       "fyear": [2000, 2001, 2002, 2003, 2004, 2000, 2001, 2002],
                       "status_label": ["failed"] * 5 + ["alive"] * 3})
    t = D.add_horizon_targets(df)
    assert t.y1.tolist() == [0, 0, 0, 0, 1, 0, 0, 0]
    assert t.y3.tolist() == [0, 0, 1, 1, 1, 0, 0, 0]
    assert (t.y1 <= t.y2).all() and (t.y2 <= t.y3).all()


def test_decay_weights():
    w = MD.decay_weights(np.array([2010, 2009, 2006]), 2010, 2.0)
    assert np.allclose(w, [1.0, 0.5 ** 0.5, 0.25])


# ---------------- drift
def test_drift_controller_detects_abrupt_change():
    c = MD.DriftController()
    assert not c.update(np.full(2000, 0.01) + rng.normal(0, 0.001, 2000), 2000)
    assert c.update(np.full(2000, 0.30) + rng.normal(0, 0.001, 2000), 2001)
    assert c.half_life() == c.hl_d


# ---------------- explanations
def test_shap_additivity():
    X, y = toy()
    m = MD.make_xgb().fit(X, y)
    sv = E.shap_values(m, X.iloc[:50])
    margin = m.predict(X.iloc[:50], output_margin=True)
    base = margin - sv.sum(axis=1).values
    assert np.allclose(base, base[0], atol=1e-3)  # local accuracy: constant expected value


def test_rank_stability_identity():
    s = pd.Series([3.0, 2.0, 1.0], index=list("abc"))
    assert E.rank_stability(s, s) == pytest.approx(1.0)
    assert E.attribution_shift(s, s) == pytest.approx(0.0)


# ---------------- recourse
def test_counterfactual_lowers_risk_and_respects_immutables():
    X, y = toy()
    m = MD.make_xgb().fit(X, y)
    p = m.predict_proba(X)[:, 1]
    i = int(np.argmax(p))
    sv = E.shap_values(m, X.iloc[[i]]).iloc[0]
    med = X[y == 0].median()
    iqr = X.quantile(0.75) - X.quantile(0.25)
    plan = R.counterfactual(m, X.iloc[i], sv, med, actionable=["a", "b"], scale=iqr, tau=0.2)
    assert plan.p_after <= plan.p_before
    assert "c" not in plan.changes
    if plan.valid:
        assert R.still_valid(m, X.iloc[i], plan, 0.2)


# ---------------- data files (skipped when the data are not downloaded)
ROOT = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (ROOT / "polish" / "1year.arff").exists(), reason="Polish data not downloaded")
def test_polish_counts_match_uci():
    d = D.load_polish(ROOT / "polish")
    assert sum(len(v) for v in d.values()) == 43405
    assert sum(int(v.y.sum()) for v in d.values()) == 2091


@pytest.mark.skipif(not (ROOT / "american_bankruptcy_dataset.csv").exists(), reason="US data not downloaded")
def test_us_integrity_and_features():
    raw = D.load_us(ROOT / "american_bankruptcy_dataset.csv")
    rep = D.integrity_report(raw)
    assert rep["n_records"] == 78682 and rep["missing_cells"] == 0
    X = D.us_features(D.add_horizon_targets(raw))
    assert X.shape == (78682, 19) and not X.isna().any().any()


# ---------------- update regression testing and margin-aware recourse
from xaes import updatetest as U  # noqa: E402


def test_alert_churn_bounds():
    p = rng.uniform(size=500)
    assert U.alert_churn(p, 0.9, p, 0.9) == 0.0
    assert U.alert_churn(p, 0.9, 1 - p, 0.9) == 1.0


def test_identical_models_have_no_explanation_regression():
    X, y = toy()
    m = MD.make_xgb().fit(X, y)
    r = U.explanation_regression(m, m, X)
    assert np.isclose(r["kendall"], 1.0) and np.isclose(r["shift"], 0.0) and not r["top_changed"]


def test_margin_reaches_lower_target_and_costs_more_effort():
    X, y = toy()
    m = MD.make_xgb().fit(X, y)
    p = m.predict_proba(X)[:, 1]
    tau = float(np.quantile(p, 0.9))
    sv = E.shap_values(m, X)
    med = X[y == 0].median()
    iqr = X.quantile(0.75) - X.quantile(0.25)
    j = int(np.argmax(p))
    x = X.iloc[j]
    p0 = R.counterfactual(m, x, sv.loc[x.name], med, ["a", "b"], iqr, tau, margin=0.0)
    p5 = R.counterfactual(m, x, sv.loc[x.name], med, ["a", "b"], iqr, tau, margin=0.5)
    assert p5.p_after <= p0.p_after + 1e-12
    assert R.effort(p5, x, med) >= R.effort(p0, x, med) - 1e-12
    assert 0.0 <= R.effort(p0, x, med) <= 2.0
