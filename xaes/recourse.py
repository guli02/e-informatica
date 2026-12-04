"""Prescriptive layer: SHAP-guided constrained counterfactual search.

For a firm whose predicted distress probability exceeds a threshold tau, the
search moves *actionable* features, in the order of their SHAP contribution to
risk, step by step towards the median of healthy firms, until the predicted
probability falls below tau or the change budget is exhausted. Immutable
features (e.g. industry) are never changed. The result is a short, readable
management plan: which ratios to move, in which direction and by how much.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Plan:
    valid: bool
    p_before: float
    p_after: float
    changes: dict = field(default_factory=dict)  # feature -> (old, new)

    @property
    def sparsity(self) -> int:
        return len(self.changes)


def counterfactual(model, x: pd.Series, shap_row: pd.Series, healthy_median: pd.Series,
                   actionable: list[str], scale: pd.Series, tau: float,
                   max_features: int = 3, n_steps: int = 10) -> Plan:
    x0 = x.copy()
    p0 = float(model.predict_proba(x0.to_frame().T)[0, 1])
    if p0 < tau:
        return Plan(True, p0, p0, {})
    # features that push risk up, most harmful first
    cand = [f for f in shap_row.sort_values(ascending=False).index
            if f in actionable and shap_row[f] > 0][:max_features]
    xc, p = x0.copy(), p0
    changes = {}
    for f in cand:
        target = healthy_median[f]
        for s in range(1, n_steps + 1):
            trial = xc.copy()
            trial[f] = x0[f] + (target - x0[f]) * s / n_steps
            pt = float(model.predict_proba(trial.to_frame().T)[0, 1])
            if pt < p:
                xc, p = trial, pt
                changes[f] = (float(x0[f]), float(trial[f]))
            if p < tau:
                return Plan(True, p0, p, changes)
    return Plan(p < tau, p0, p, changes)


def proximity(plan: Plan, scale: pd.Series) -> float:
    """Mean absolute change in robust-scale (IQR) units."""
    if not plan.changes:
        return 0.0
    return float(np.mean([abs(n - o) / max(scale[f], 1e-9) for f, (o, n) in plan.changes.items()]))


def still_valid(model, x: pd.Series, plan: Plan, tau: float) -> bool:
    """Temporal robustness: is the plan still valid under an updated model?"""
    xc = x.copy()
    for f, (_, new) in plan.changes.items():
        xc[f] = new
    return float(model.predict_proba(xc.to_frame().T)[0, 1]) < tau
