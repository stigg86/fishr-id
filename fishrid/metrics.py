"""Evaluation metrics for the model card. All inputs are NumPy arrays."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from .calib import abstain_mask, expected_calibration_error


def topk_accuracy(probs: np.ndarray, labels: np.ndarray, k: int) -> float:
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float((topk == labels[:, None]).any(1).mean())


def wilson_interval(successes: int, n: int, z: float = 1.96):
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def evaluate(probs: np.ndarray, labels: np.ndarray, class_names: list,
             abstain_threshold: float | None = None,
             other_idx: int | None = None) -> dict:
    n = len(labels)
    pred = probs.argmax(1)
    top1 = float((pred == labels).mean()) if n else float("nan")
    top3 = topk_accuracy(probs, labels, 3) if n else float("nan")
    present = np.unique(labels)
    out = {
        "n": int(n),
        "top1": top1,
        "top1_ci95": wilson_interval(int((pred == labels).sum()), n),
        "top3": top3,
        "top3_ci95": wilson_interval(int(round(top3 * n)), n),
        "macro_f1": float(f1_score(labels, pred, labels=present,
                                   average="macro", zero_division=0)),
        "ece": expected_calibration_error(probs, labels) if n else None,
        "per_class": {},
        "confusion": confusion_matrix(
            labels, pred, labels=np.arange(len(class_names))).tolist(),
        "class_names": list(class_names),
    }
    for c, name in enumerate(class_names):
        m = labels == c
        if m.any():
            out["per_class"][name] = {
                "n": int(m.sum()),
                "recall_top1": float((pred[m] == c).mean()),
                "recall_top3": topk_accuracy(probs[m], labels[m], 3),
            }
    if abstain_threshold is not None and n:
        ab = abstain_mask(probs, abstain_threshold, other_idx)
        kept = ~ab
        out["abstain"] = {
            "threshold": abstain_threshold,
            "abstain_rate": float(ab.mean()),
            "accuracy_when_answering": (float((pred[kept] == labels[kept])
                                              .mean()) if kept.any()
                                        else float("nan")),
        }
    return out


def top_confusions(result: dict, k: int = 10):
    cm = np.array(result["confusion"])
    names = result["class_names"]
    np.fill_diagonal(cm, 0)
    idx = np.dstack(np.unravel_index(np.argsort(-cm, axis=None), cm.shape))[0]
    out = []
    for t, p in idx[:k]:
        if cm[t, p] == 0:
            break
        out.append({"true": names[t], "predicted": names[p],
                    "count": int(cm[t, p])})
    return out
