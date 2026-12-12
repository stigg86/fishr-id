"""Temperature scaling, calibration error and the abstain threshold."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    lp = log_softmax(logits / temperature, axis=1)
    return float(-lp[np.arange(len(labels)), labels].mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Single scalar T > 0 minimising validation NLL (Guo et al. 2017)."""
    res = minimize_scalar(lambda lt: nll(logits, labels, float(np.exp(lt))),
                          bounds=(np.log(0.05), np.log(20.0)),
                          method="bounded")
    return float(np.exp(res.x))


def probs_from_logits(logits: np.ndarray, temperature: float = 1.0):
    return softmax(logits / temperature, axis=1)


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray,
                               n_bins: int = 15) -> float:
    conf = probs.max(1)
    correct = probs.argmax(1) == labels
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def abstain_mask(probs: np.ndarray, threshold: float,
                 other_idx: int | None = None) -> np.ndarray:
    """True where the app should say 'not sure'."""
    m = probs.max(1) < threshold
    if other_idx is not None:
        m |= probs.argmax(1) == other_idx
    return m


def choose_abstain_threshold(probs, labels, target_accuracy=0.90,
                             other_idx=None, grid=None) -> dict:
    """Lowest threshold whose non-abstained top-1 accuracy >= target.

    Chosen on the validation split only; report coverage alongside.
    """
    grid = np.round(np.arange(0.20, 0.96, 0.01), 2) if grid is None else grid
    best = None
    for t in grid:
        ab = abstain_mask(probs, t, other_idx)
        kept = ~ab
        if kept.sum() == 0:
            continue
        acc = float((probs[kept].argmax(1) == labels[kept]).mean())
        row = {"threshold": float(t), "coverage": float(kept.mean()),
               "selective_accuracy": acc}
        if acc >= target_accuracy:
            return row
        best = row
    return {**(best or {"threshold": float(grid[-1]), "coverage": 0.0,
                        "selective_accuracy": float("nan")}),
            "note": "target accuracy not reached; highest threshold used"}
