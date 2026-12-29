"""TreeSHAP attributions and explanation-stability monitoring."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from scipy.stats import kendalltau


def shap_values(model, X: pd.DataFrame, max_rows: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Exact TreeSHAP values (log-odds scale) for up to `max_rows` rows."""
    Xs = X.sample(min(max_rows, len(X)), random_state=seed) if len(X) > max_rows else X
    sv = shap.TreeExplainer(model).shap_values(Xs)
    return pd.DataFrame(sv, columns=X.columns, index=Xs.index)


def global_importance(sv: pd.DataFrame) -> pd.Series:
    return sv.abs().mean().sort_values(ascending=False)


def rank_stability(imp_a: pd.Series, imp_b: pd.Series, top_k: int | None = None) -> float:
    """Kendall tau between two global importance vectors (same feature set)."""
    cols = imp_a.index if top_k is None else imp_a.index[:top_k].union(imp_b.index[:top_k])
    tau, _ = kendalltau(imp_a[cols].values, imp_b[cols].values)
    return float(tau)


def attribution_shift(imp_a: pd.Series, imp_b: pd.Series) -> float:
    """L1 distance between normalised importance profiles (0 = identical, 2 = disjoint)."""
    a = imp_a / imp_a.sum()
    b = imp_b[a.index] / imp_b.sum()
    return float(np.abs(a - b).sum())
