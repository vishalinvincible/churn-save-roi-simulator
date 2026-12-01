"""Save-offer economics.

Expected value of offering to one customer is `p * r * V - C`.

- V is the annual margin kept when a churner is saved.
- C is the cost of making the offer.
- r is the assumed save rate, the share of would-be churners who stay because of the offer.
- p is the calibrated probability they churn if you do nothing.

The offer pays for itself when p >= C / (r * V). That cutoff is p*.
Profit of a policy is the sum of expected value over the customers it targets.
Doing nothing is the baseline, so its profit lift is 0.
"""

from __future__ import annotations

import math

import numpy as np


def break_even_threshold(cost: float, save_rate: float, margin: float) -> float:
    """Return p*. Infinity means the offer cannot create value, so target nobody."""
    if save_rate <= 0 or margin <= 0:
        return math.inf
    return float(cost) / (float(save_rate) * float(margin))


def expected_value(probability: float, save_rate: float, margin: float, cost: float) -> float:
    return float(probability) * float(save_rate) * float(margin) - float(cost)


def threshold_mask(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    """Target customers with p >= threshold. A non-finite threshold targets nobody."""
    probabilities = np.asarray(probabilities, dtype=float)
    if not math.isfinite(threshold):
        return np.zeros(len(probabilities), dtype=bool)
    return probabilities >= threshold


def top_decile_count(n: int) -> int:
    if n <= 0:
        return 0
    return max(1, int(round(n * 0.1)))


def top_decile_mask(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=float)
    mask = np.zeros(len(probabilities), dtype=bool)
    k = top_decile_count(len(probabilities))
    if k == 0:
        return mask
    order = np.argsort(-probabilities, kind="mergesort")
    mask[order[:k]] = True
    return mask


def everyone_mask(n: int) -> np.ndarray:
    return np.ones(n, dtype=bool)


def nobody_mask(n: int) -> np.ndarray:
    return np.zeros(n, dtype=bool)


def expected_profit(
    probabilities: np.ndarray,
    mask: np.ndarray,
    save_rate: float,
    margin: float,
    cost: float,
) -> float:
    probabilities = np.asarray(probabilities, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return 0.0
    return float(np.sum(probabilities[mask] * save_rate * margin - cost))


def realized_profit(
    outcomes: np.ndarray,
    mask: np.ndarray,
    save_rate: float,
    margin: float,
    cost: float,
) -> float:
    """Holdout backtest. A targeted churner contributes r*V - C. A targeted stayer contributes -C."""
    outcomes = np.asarray(outcomes, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return 0.0
    return float(np.sum(outcomes[mask] * save_rate * margin - cost))


def expected_saves(probabilities: np.ndarray, mask: np.ndarray, save_rate: float) -> float:
    probabilities = np.asarray(probabilities, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return 0.0
    return float(np.sum(probabilities[mask] * save_rate))


def expected_roi(
    probabilities: np.ndarray,
    mask: np.ndarray,
    save_rate: float,
    margin: float,
    cost: float,
) -> float | None:
    """Expected profit divided by offer spend. None when there is nothing to divide by."""
    mask = np.asarray(mask, dtype=bool)
    spend = float(mask.sum()) * float(cost)
    if spend <= 0:
        return None
    profit = expected_profit(probabilities, mask, save_rate, margin, cost)
    return profit / spend


def policy_summary(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    mask: np.ndarray,
    save_rate: float,
    margin: float,
    cost: float,
) -> dict[str, float | int | None]:
    probabilities = np.asarray(probabilities, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    targeted = int(mask.sum())
    n = int(len(probabilities))
    return {
        "targeted": targeted,
        "targetedShare": (targeted / n) if n else 0.0,
        "expectedProfit": expected_profit(probabilities, mask, save_rate, margin, cost),
        "realizedProfit": realized_profit(outcomes, mask, save_rate, margin, cost),
        "expectedSaves": expected_saves(probabilities, mask, save_rate),
        "roi": expected_roi(probabilities, mask, save_rate, margin, cost),
    }
