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
                   max_features: int = 3, n_steps: int = 10, margin: float = 0.0) -> Plan:
    """Search a plan whose predicted risk falls below ``tau * (1 - margin)``.

    ``margin = 0`` reproduces the plain search.  A positive margin asks for a
    safety buffer below the alert threshold, so that the plan is more likely to
    survive the next model update (margin-aware recourse).  Validity is always
    judged against the alert threshold ``tau`` itself.
    """
    target_p = tau * (1.0 - margin)
    x0 = x.copy()
    p0 = float(model.predict_proba(x0.to_frame().T)[0, 1])
    if p0 < target_p:
        return Plan(p0 < tau, p0, p0, {})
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
            if p < target_p:
                return Plan(p < tau, p0, p, changes)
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


def effort(plan: Plan, x: pd.Series, healthy_median: pd.Series) -> float:
    """Share of the distance to the healthy median travelled, summed over changed features.

    0 = no change; 1 = one feature moved all the way to the healthy median; at
    most ``max_features``.  Unlike ``proximity`` it does not depend on the
    spread of the feature, so it is comparable across features and years.
    """
    tot = 0.0
    for f, (old, new) in plan.changes.items():
        d = abs(healthy_median[f] - x[f])
        tot += abs(new - old) / d if d > 1e-12 else 0.0
    return float(tot)


def apply(x: pd.Series, plan: Plan) -> pd.Series:
    """The firm's feature vector after the plan has been carried out."""
    xc = x.copy()
    for f, (_, new) in plan.changes.items():
        xc[f] = new
    return xc
