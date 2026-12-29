"""Integration of the components into scores, ratings and a batch report."""
import numpy as np

from .ratios import compute_ratios, RATIO_NAMES

# Rating classes by integrated probability of failure.
THRESHOLDS = [(0.05, "A"), (0.15, "B"), (0.35, "C")]


def rating(p):
    for limit, label in THRESHOLDS:
        if p < limit:
            return label
    return "D"


def ratio_matrix(batch):
    rows = [compute_ratios(items) for items in batch]
    return np.array([[r[n] for n in RATIO_NAMES] for r in rows], dtype=float)


def assess_batch(system, batch):
    """Assess a list of firms (dicts of line items).

    Returns a list of dicts with the probabilities of both components,
    the integrated probability, the rating and the rank of the firm in
    the batch (1 = lowest risk; tied firms share the lower rank).
    """
    if len(batch) == 0:
        return []
    X = ratio_matrix(batch)
    pe = system.p_econ(X)
    pm = system.p_ml(X)
    p = system.weight * pe + (1 - system.weight) * pm
    ranks = np.searchsorted(np.sort(p), p, side="left") + 1
    return [{"p_econ": float(pe[i]), "p_ml": float(pm[i]), "p": float(p[i]),
             "rating": rating(p[i]), "rank": int(ranks[i])}
            for i in range(len(p))]
