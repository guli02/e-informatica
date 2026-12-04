"""Model factory and the four update strategies compared in the paper.

S0 static            : trained once on the initial window, never updated.
S1 expanding         : retrained every year on all resolved history.
S2 sliding           : retrained every year on the last W resolved years.
S3 adaptive (XAES)   : retrained every year with exponential time-decay
                       weights whose half-life is shortened when the ADWIN
                       detector signals drift in the stream of per-firm
                       losses of the model in service.
"""
from __future__ import annotations

import numpy as np
from river import drift
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42

XGB_PARAMS = dict(
    n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
    eval_metric="logloss", tree_method="hist", random_state=SEED, n_jobs=2,
)


def make_xgb() -> XGBClassifier:
    return XGBClassifier(**XGB_PARAMS)


def make_logit():
    """Altman/Ohlson-style linear baseline on the same ratios."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))


def decay_weights(years: np.ndarray, ref_year: int, half_life: float) -> np.ndarray:
    """w = 0.5 ** ((ref_year - year) / half_life); newest resolved year has weight 1."""
    return np.power(0.5, (ref_year - years) / half_life)


class DriftController:
    """Feeds per-firm Brier losses to ADWIN and chooses the forgetting rate.

    half_life_stable is used while no drift is detected; after a detection the
    controller switches to half_life_drift for the next `cooldown` updates.
    """

    def __init__(self, half_life_stable=4.0, half_life_drift=1.5, delta=0.002, cooldown=2):
        self.hl_s, self.hl_d, self.cooldown = half_life_stable, half_life_drift, cooldown
        self.adwin = drift.ADWIN(delta=delta)
        self.remaining = 0
        self.events: list[int] = []

    def update(self, losses: np.ndarray, year: int) -> bool:
        detected = False
        for x in losses:
            self.adwin.update(float(x))
            if self.adwin.drift_detected:
                detected = True
        if detected:
            self.events.append(year)
            self.remaining = self.cooldown
        return detected

    def half_life(self) -> float:
        if self.remaining > 0:
            self.remaining -= 1
            return self.hl_d
        return self.hl_s
