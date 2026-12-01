"""Calibration bins and decile lift."""

from __future__ import annotations

import numpy as np

from churn_save.metrics import calibration_bins, classification_metrics, decile_table


def test_perfect_scores_have_zero_brier_and_auc_one() -> None:
    outcomes = np.array([0, 0, 1, 1])
    probabilities = np.array([0.0, 0.0, 1.0, 1.0])
    metrics = classification_metrics(outcomes, probabilities)
    assert metrics["brier"] == 0
    assert metrics["rocAuc"] == 1
    assert metrics["prAuc"] == 1


def test_calibration_bins_cover_every_row_once() -> None:
    outcomes = np.array([0, 1, 1, 0, 1])
    probabilities = np.array([0.05, 0.15, 0.55, 0.95, 1.0])
    rows = calibration_bins(outcomes, probabilities, n_bins=10)
    assert len(rows) == 10
    assert sum(int(row["count"]) for row in rows) == 5
    assert rows[0]["count"] == 1
    assert rows[-1]["count"] == 2
    assert rows[0]["obsRate"] == 0
    assert rows[-1]["meanPred"] == np.mean([0.95, 1.0])


def test_top_decile_is_the_riskiest_group() -> None:
    rng = np.random.default_rng(0)
    probabilities = np.linspace(0.01, 0.99, 100)
    outcomes = (rng.random(100) < probabilities).astype(float)
    rows = decile_table(outcomes, probabilities)
    assert len(rows) == 10
    assert sum(int(row["count"]) for row in rows) == 100
    assert rows[0]["meanPred"] > rows[-1]["meanPred"]
    assert rows[0]["decile"] == 1
