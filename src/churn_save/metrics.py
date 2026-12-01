"""Holdout metrics, calibration bins, and decile lift."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


def clip_probabilities(probabilities: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)


def classification_metrics(outcomes: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    outcomes = np.asarray(outcomes, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    return {
        "rocAuc": float(roc_auc_score(outcomes, probabilities)),
        "prAuc": float(average_precision_score(outcomes, probabilities)),
        "brier": float(brier_score_loss(outcomes, probabilities)),
        "logLoss": float(log_loss(outcomes, clip_probabilities(probabilities))),
    }


def calibration_bins(
    outcomes: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, float | int | None]]:
    """Uniform bins on [0, 1]. Empty bins stay in the list so the chart can show gaps."""
    outcomes = np.asarray(outcomes, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float | int | None]] = []
    for index in range(n_bins):
        lo = float(edges[index])
        hi = float(edges[index + 1])
        if index == n_bins - 1:
            mask = (probabilities >= lo) & (probabilities <= hi)
        else:
            mask = (probabilities >= lo) & (probabilities < hi)
        count = int(mask.sum())
        rows.append(
            {
                "lo": lo,
                "hi": hi,
                "count": count,
                "meanPred": float(probabilities[mask].mean()) if count else None,
                "obsRate": float(outcomes[mask].mean()) if count else None,
            }
        )
    return rows


def decile_table(outcomes: np.ndarray, probabilities: np.ndarray) -> list[dict[str, float | int]]:
    """Decile 1 is the highest predicted risk."""
    outcomes = np.asarray(outcomes, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    order = np.argsort(-probabilities, kind="mergesort")
    folds = np.array_split(order, 10)
    base = float(outcomes.mean())
    rows: list[dict[str, float | int]] = []
    for index, fold in enumerate(folds, start=1):
        rate = float(outcomes[fold].mean()) if len(fold) else 0.0
        rows.append(
            {
                "decile": index,
                "count": int(len(fold)),
                "meanPred": float(probabilities[fold].mean()) if len(fold) else 0.0,
                "obsRate": rate,
                "lift": (rate / base) if base > 0 else 0.0,
            }
        )
    return rows
