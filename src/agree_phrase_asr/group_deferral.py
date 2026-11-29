"""Prompt-weighted calibration used in the isolated deferral experiment (Sec. III-D)."""
from collections import defaultdict
from fractions import Fraction
from math import isfinite
import numpy as np

def calibrate_prompt_loss(observations, alpha=0.06):
    """Input: (prompt ID, frozen margin, phrase has more word edits than Whole).
    Returns (first admissible threshold or None, complete finite-grid bound curve).
    A None return supplies no finite-sample certificate at the requested alpha.
    """
    groups = defaultdict(list)
    for group, margin, harmful in observations:
        if group is None or not isfinite(margin) or margin < 0:
            raise ValueError("Missing prompt or invalid frozen score margin")
        groups[group].append((margin, bool(harmful)))
    if not groups or not 0 < alpha < 1:
        raise ValueError("Nonempty calibration groups and 0 < alpha < 1 required")
    target = Fraction(str(alpha))
    grid = np.concatenate(([0.0], np.geomspace(1e-4,25.0,200), [1e6]))
    curve = []
    for threshold in grid:
        losses = sum(Fraction(sum(h and m >= threshold for m,h in obs),len(obs))
                     for obs in groups.values())
        bound = (1 + losses)/(len(groups) + 1)
        curve.append((float(threshold), bound))
    return next((x for x,b in curve if b<=target), None), curve
