"""FSA: a small financial-sustainability assessment system.

It is the subject system of the study. The pipeline has four stages:
parsing of disclosed statements (parsing.py), computation of financial
ratios (ratios.py), an econometric component and a machine-learning
component (models.py), and their integration into a score and a rating
(assess.py).
"""
from .parsing import parse_amount, extract_items
from .ratios import compute_ratios, RATIO_NAMES
from .models import train_system
from .assess import assess_batch

__all__ = ["parse_amount", "extract_items", "compute_ratios", "RATIO_NAMES",
           "train_system", "assess_batch"]
