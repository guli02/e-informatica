"""Update regression testing for ML components (the "update gate").

When a retrained model is about to replace the model in service, accuracy on
new data is usually the only acceptance check.  For an explainable component
that also gives advice, an update can break more than accuracy: the reasons
shown to users can change, the set of alerted firms can churn, and advice that
users are already following can become invalid.  This module provides oracles
for these three regression types.  All of them can be computed at release time,
before outcomes of the new year are known, because they only compare the old
and the new model on the same current inputs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from xaes import explain as E


def explanation_regression(old_model, new_model, X: pd.DataFrame, max_rows: int = 3000) -> dict:
    """Compare global SHAP profiles of the two models on the same inputs."""
    imp_old = E.global_importance(E.shap_values(old_model, X, max_rows))
    imp_new = E.global_importance(E.shap_values(new_model, X, max_rows))
    top_old, top_new = imp_old.index[0], imp_new.index[0]
    return dict(kendall=E.rank_stability(imp_old, imp_new),
                shift=E.attribution_shift(imp_old, imp_new),
                top_changed=bool(top_old != top_new),
                top3_overlap=len(set(imp_old.index[:3]) & set(imp_new.index[:3])))


def alert_churn(p_old: np.ndarray, tau_old: float, p_new: np.ndarray, tau_new: float) -> float:
    """Jaccard distance between the sets of alerted firms (0 = same set, 1 = disjoint)."""
    a, b = p_old > tau_old, p_new > tau_new
    union = (a | b).sum()
    return float((a ^ b).sum() / union) if union else 0.0


def recourse_regression(new_model, plans: list, tau: float) -> float:
    """Share of open plans (firm state after the plan) that the new model no longer accepts."""
    if not plans:
        return 0.0
    bad = [float(new_model.predict_proba(xa.to_frame().T)[0, 1]) >= tau for xa in plans]
    return float(np.mean(bad))


@dataclass
class Gate:
    """Release thresholds.  An update 'fails' an oracle when it crosses its threshold."""
    min_auc_gain: float = 0.0      # accuracy oracle (needs outcomes; used post hoc only)
    min_kendall: float = 0.6       # explanation regression
    max_churn: float = 0.5         # alert churn
    max_recourse_loss: float = 0.1 # recourse regression

    def verdict(self, r: dict) -> dict:
        return dict(fail_expl=r["kendall"] < self.min_kendall,
                    fail_churn=r["churn"] > self.max_churn,
                    fail_recourse=(r.get("recourse_loss", 0.0) or 0.0) > self.max_recourse_loss)
