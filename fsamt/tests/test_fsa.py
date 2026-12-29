"""Tests of the subject system, the inputs and the mutation tool."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fsa import parse_amount, compute_ratios, train_system, assess_batch  # noqa: E402
from mt.inputs import render  # noqa: E402
from mt import mutate  # noqa: E402


@pytest.mark.parametrize("text,value", [("1 524 606 444,58", 1524606444.58), ("16517121,44", 16517121.44),
                                        ("-25 556 148,00", -25556148.0), ("1524606.58", 1524606.58),
                                        ("(100)", -100.0), ("1\u00a0234,5", 1234.5)])
def test_parse_amount(text, value):
    assert parse_amount(text) == pytest.approx(value)


@pytest.mark.parametrize("text", ["", "-", "Отсутствуют", None])
def test_parse_amount_none(text):
    assert parse_amount(text) is None


@pytest.mark.parametrize("style", ["plain_dot", "plain_comma", "space_comma", "nbsp_comma"])
def test_render_roundtrip(style):
    for v in [0.0, 1234.5, -987654.32, 1e9 + 0.25]:
        assert parse_amount(render(v, style)) == pytest.approx(v)


def test_ratios():
    r = compute_ratios({"TA": 100.0, "TL": 60.0, "CA": 50.0, "CL": 25.0, "NI": 5.0, "OP": 8.0, "EQ": 40.0, "GP": 20.0})
    assert r["X3"] == pytest.approx(0.25) and r["X4"] == pytest.approx(2.0)
    assert math.isnan(compute_ratios({"TA": 0.0})["X1"])


def test_system_monotone_and_ties():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 7))
    y = (X[:, 1] - X[:, 0] + rng.normal(size=600) > 1).astype(int)
    s = train_system(X, y)
    assert np.all(s.econ.coef_ * np.array([-1, 1, -1, -1, -1, -1, -1]) >= 0)
    firm = {"TA": 100.0, "TL": 60.0, "CL": 25.0, "LTL": 35.0, "CA": 50.0, "NI": 5.0, "OP": 8.0, "EQ": 40.0, "GP": 20.0}
    out = assess_batch(s, [firm, dict(firm)])
    assert out[0]["rank"] == out[1]["rank"] == 1


def test_mutant_generation(tmp_path):
    mutate.generate(tmp_path)
    meta = (tmp_path / "mutants.json").read_text(encoding="utf8")
    assert '"seeded"' in meta and '"generated"' in meta
    for k in ["G0001", "S01"]:
        assert (tmp_path / k / "fsa" / "parsing.py").exists()
