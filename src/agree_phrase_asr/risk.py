"""Conformal Risk Control (CRC) calibration, deferral, and anti-symmetry utilities."""
from __future__ import annotations

from typing import Callable, Iterable, Sequence
import numpy as np
from .align import lev_dist


def antisymmetric_delta(
    predictor: Callable[[np.ndarray], np.ndarray],
    f_a: np.ndarray,
    f_b: np.ndarray,
) -> float:
    """Evaluate strictly anti-symmetric delta g(f_b - f_a, (f_a + f_b)/2).

    Guarantees g(f_a, f_b) == -g(f_b, f_a) identically for any underlying regressor.
    """
    f_a = np.asarray(f_a, dtype=np.float64)
    f_b = np.asarray(f_b, dtype=np.float64)
    mid = 0.5 * (f_a + f_b)
    xf = np.concatenate([f_b - f_a, mid])[None, :]
    xr = np.concatenate([f_a - f_b, mid])[None, :]
    return float(0.5 * (predictor(xf)[0] - predictor(xr)[0]))


def crc_calibrate_lambda(
    cal_uids: Sequence[str],
    phrase_preds: dict[str, str],
    whole_preds: dict[str, str],
    margins: dict[str, float],
    meta: dict[str, dict],
    alpha: float,
    lambda_grid: Iterable[float],
) -> float:
    """Select smallest threshold lambda satisfying the finite-sample CRC harm bound:

        (1 + sum_{i=1}^{n} H_i(lambda)) / (n + 1) <= alpha,

    where H_i(lambda) = 1 iff phrase_preds[i] is emitted (margin >= lambda) and incurs
    strictly more word errors than whole_preds[i]. Falls back to max(lambda_grid).
    """
    n = len(cal_uids)
    if n == 0:
        return float("inf")
    harm_flags = np.array(
        [
            1
            if lev_dist(phrase_preds[u].split(), meta[u]["reference"].split())
            > lev_dist(whole_preds[u].split(), meta[u]["reference"].split())
            else 0
            for u in cal_uids
        ],
        dtype=np.int32,
    )
    m_arr = np.array([float(margins[u]) for u in cal_uids], dtype=np.float64)
    grid = sorted(float(v) for v in lambda_grid)
    for lam in grid:
        emitted = m_arr >= lam
        n_harm = int(np.sum(harm_flags & emitted))
        if (1.0 + n_harm) / (n + 1.0) <= alpha:
            return lam
    return grid[-1]


def eval_deferral_metrics(
    uids: Sequence[str],
    preds: dict[str, str],
    whole_preds: dict[str, str],
    meta: dict[str, dict],
) -> dict[str, float]:
    """Compute empirical harm rate, repair rate, defer rate, and repair-to-harm ratio."""
    n = max(1, len(uids))
    harm = repair = same = 0
    for u in uids:
        if preds[u] == whole_preds[u]:
            same += 1
            continue
        rw = meta[u]["reference"].split()
        dp = lev_dist(preds[u].split(), rw)
        dw = lev_dist(whole_preds[u].split(), rw)
        if dp > dw:
            harm += 1
        elif dp < dw:
            repair += 1
    return {
        "empirical_harm_rate": harm / n,
        "empirical_repair_rate": repair / n,
        "defer_rate": same / n,
        "repair_to_harm": repair / max(1, harm),
        "n_harm": harm,
        "n_repair": repair,
        "n_total": len(uids),
    }
