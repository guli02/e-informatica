"""Econometric and machine-learning components.

The econometric component is a logit model on winsorised, standardised
ratios whose coefficients are constrained to the expected sign of each
ratio. The machine-learning component is gradient boosting (XGBoost)
with monotone constraints that encode the same signs.
"""
import numpy as np
from scipy.optimize import minimize
from xgboost import XGBClassifier

from .ratios import RATIO_NAMES

# Expected direction of each ratio on the risk of failure (+1 raises risk).
DIRECTION = {"X1": -1, "X2": 1, "X3": -1, "X4": -1, "X7": -1, "X10": -1, "X18": -1}
LOWER_Q, UPPER_Q = 0.01, 0.99


class Preprocessor:
    """Winsorise each ratio at training quantiles and impute medians."""

    def fit(self, X):
        self.lo = np.nanquantile(X, LOWER_Q, axis=0)
        self.hi = np.nanquantile(X, UPPER_Q, axis=0)
        self.med = np.nanmedian(X, axis=0)
        Z = self._clip(X)
        self.mean = Z.mean(axis=0)
        self.std = Z.std(axis=0) + 1e-12
        return self

    def _clip(self, X):
        Z = np.where(np.isnan(X), self.med, X)
        return np.clip(Z, self.lo, self.hi)

    def transform(self, X):
        return self._clip(X)

    def standardise(self, X):
        return (self.transform(X) - self.mean) / self.std


class SignConstrainedLogit:
    """L2-penalised logit with sign constraints on the coefficients."""

    def __init__(self, signs, alpha=1.0):
        self.signs = np.asarray(signs, dtype=float)
        self.alpha = alpha

    def fit(self, Z, y):
        n, k = Z.shape
        y = np.asarray(y, dtype=float)

        def loss(theta):
            b0, b = theta[0], theta[1:]
            eta = b0 + Z @ b
            nll = np.sum(np.logaddexp(0, eta) - y * eta) / n
            grad_eta = (1 / (1 + np.exp(-eta)) - y) / n
            g0 = grad_eta.sum()
            g = Z.T @ grad_eta + self.alpha * b / n
            return nll + 0.5 * self.alpha * b @ b / n, np.concatenate([[g0], g])

        bounds = [(None, None)] + [(0, None) if s > 0 else (None, 0) for s in self.signs]
        res = minimize(loss, np.zeros(k + 1), jac=True, method="L-BFGS-B", bounds=bounds)
        self.intercept_, self.coef_ = res.x[0], res.x[1:]
        return self

    def predict_proba(self, Z):
        p = 1 / (1 + np.exp(-(self.intercept_ + Z @ self.coef_)))
        return np.column_stack([1 - p, p])


class System:
    """The trained assessment system: two components and their weight."""

    def __init__(self, prep, econ, ml, weight):
        self.prep, self.econ, self.ml, self.weight = prep, econ, ml, weight

    def p_econ(self, X):
        return self.econ.predict_proba(self.prep.standardise(X))[:, 1]

    def p_ml(self, X):
        return self.ml.predict_proba(self.prep.transform(X))[:, 1]

    def p_integrated(self, X):
        w = self.weight
        return w * self.p_econ(X) + (1 - w) * self.p_ml(X)


def train_system(X, y, weight=0.5, seed=7):
    """Fit both components on ratio matrix X (columns RATIO_NAMES)."""
    X = np.asarray(X, dtype=float)
    prep = Preprocessor().fit(X)
    constraints = tuple(DIRECTION[n] for n in RATIO_NAMES)
    econ = SignConstrainedLogit(constraints).fit(prep.standardise(X), y)
    ml = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                       subsample=0.8, colsample_bytree=0.8,
                       monotone_constraints=constraints, random_state=seed,
                       n_jobs=1, eval_metric="logloss")
    ml.fit(prep.transform(X), y)
    return System(prep, econ, ml, weight)
