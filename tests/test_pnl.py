"""Break-even cutoff and save-offer profit, including the edges."""

from __future__ import annotations

import math

import numpy as np
import pytest

from churn_save.pnl import (
    break_even_threshold,
    expected_profit,
    expected_roi,
    expected_saves,
    expected_value,
    realized_profit,
    threshold_mask,
    top_decile_count,
    top_decile_mask,
)


def test_default_break_even_is_one_third() -> None:
    threshold = break_even_threshold(cost=50, save_rate=0.25, margin=600)
    assert threshold == pytest.approx(50 / 150)
    assert threshold == pytest.approx(0.3333333333333333)


def test_break_even_rises_with_cost_and_falls_with_save_rate() -> None:
    base = break_even_threshold(50, 0.25, 600)
    assert break_even_threshold(100, 0.25, 600) > base
    assert break_even_threshold(50, 0.5, 600) < base
    assert break_even_threshold(50, 0.25, 1200) < base


def test_zero_save_rate_or_margin_targets_nobody() -> None:
    probabilities = np.array([0.2, 0.9, 1.0])
    for save_rate, margin in ((0.0, 600.0), (0.25, 0.0), (-0.1, 600.0)):
        threshold = break_even_threshold(50, save_rate, margin)
        assert math.isinf(threshold)
        mask = threshold_mask(probabilities, threshold)
        assert mask.sum() == 0
        assert expected_profit(probabilities, mask, save_rate, margin, 50) == 0


def test_costless_offer_targets_everyone() -> None:
    probabilities = np.array([0.0, 0.2, 0.8])
    threshold = break_even_threshold(0, 0.25, 600)
    assert threshold == 0
    assert threshold_mask(probabilities, threshold).tolist() == [True, True, True]


def test_threshold_includes_the_boundary_customer() -> None:
    probabilities = np.array([0.3333333333333333, 0.3333333333333332])
    mask = threshold_mask(probabilities, 1 / 3)
    assert mask.tolist() == [True, False]


def test_optimal_threshold_beats_other_cutoffs() -> None:
    rng = np.random.default_rng(7)
    probabilities = rng.random(500)
    save_rate, margin, cost = 0.25, 600.0, 50.0
    threshold = break_even_threshold(cost, save_rate, margin)
    best = expected_profit(probabilities, threshold_mask(probabilities, threshold), save_rate, margin, cost)
    for cutoff in np.linspace(0, 1, 21):
        profit = expected_profit(
            probabilities,
            threshold_mask(probabilities, float(cutoff)),
            save_rate,
            margin,
            cost,
        )
        assert profit <= best + 1e-6


def test_negative_ev_customers_are_left_out() -> None:
    probabilities = np.array([0.1, 0.9])
    save_rate, margin, cost = 0.25, 600.0, 50.0
    mask = threshold_mask(probabilities, break_even_threshold(cost, save_rate, margin))
    assert mask.tolist() == [False, True]
    assert expected_value(0.1, save_rate, margin, cost) < 0
    assert expected_profit(probabilities, mask, save_rate, margin, cost) == pytest.approx(
        expected_value(0.9, save_rate, margin, cost)
    )


def test_realized_backtest_uses_outcomes_not_probabilities() -> None:
    outcomes = np.array([1.0, 0.0, 1.0])
    probabilities = np.array([0.8, 0.2, 0.5])
    mask = np.array([True, True, True])
    # Churners contribute r*V - C = 40. Stayers contribute -C = -10.
    assert realized_profit(outcomes, mask, 0.5, 100, 10) == pytest.approx(70)
    assert expected_profit(probabilities, mask, 0.5, 100, 10) == pytest.approx(45)
    assert expected_saves(probabilities, mask, 0.5) == pytest.approx(0.75)


def test_roi_is_undefined_without_spend() -> None:
    probabilities = np.array([0.4, 0.8])
    empty = np.array([False, False])
    assert expected_roi(probabilities, empty, 0.25, 600, 50) is None
    free = np.array([True, False])
    assert expected_roi(probabilities, free, 0.25, 600, 0) is None
    paid = np.array([True, False])
    profit = expected_profit(probabilities, paid, 0.25, 600, 50)
    assert expected_roi(probabilities, paid, 0.25, 600, 50) == pytest.approx(profit / 50)


def test_top_decile_count_and_order() -> None:
    assert top_decile_count(0) == 0
    assert top_decile_count(1409) == 141
    assert top_decile_count(5) == 1
    probabilities = np.array([0.2, 0.9, 0.4, 0.9, 0.1, 0.3, 0.8, 0.05, 0.5, 0.6])
    mask = top_decile_mask(probabilities)
    assert mask.sum() == 1
    assert mask.tolist() == [False, True, False, False, False, False, False, False, False, False]


def test_do_nothing_profit_is_zero() -> None:
    probabilities = np.array([0.2, 0.8, 0.4])
    mask = np.zeros(3, dtype=bool)
    assert expected_profit(probabilities, mask, 0.25, 600, 50) == 0
    assert realized_profit(np.array([1, 1, 0]), mask, 0.25, 600, 50) == 0
