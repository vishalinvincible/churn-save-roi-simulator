"""Grouped linear contributions and plain-English drivers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from churn_save.config import CATEGORICAL_FEATURES, FEATURE_LABELS, NUMERIC_FEATURES
from churn_save.phrases import describe


def group_of(feature_name: str) -> str:
    if feature_name in NUMERIC_FEATURES:
        return feature_name
    match = ""
    for feature in CATEGORICAL_FEATURES:
        if feature_name.startswith(feature + "_") and len(feature) > len(match):
            match = feature
    if not match:
        raise KeyError(f"Cannot group transformed feature {feature_name}")
    return match


def level_of(feature_name: str, group: str) -> str:
    prefix = group + "_"
    if not feature_name.startswith(prefix):
        raise KeyError(feature_name)
    return feature_name[len(prefix) :]


def grouped_contributions(
    row: np.ndarray,
    coefficients: np.ndarray,
    feature_names: list[str],
) -> dict[str, float]:
    groups: dict[str, float] = {}
    for name, value, coef in zip(feature_names, row, coefficients, strict=True):
        group = group_of(name)
        groups[group] = groups.get(group, 0.0) + float(value) * float(coef)
    return groups


def top_reason_phrases(
    groups: dict[str, float],
    raw: pd.Series,
    k: int = 3,
) -> tuple[list[str], list[str]]:
    """Highest positive contributions push risk up. Lowest negative ones pull it down."""
    seen: set[str] = set()
    up: list[str] = []
    for feature, contribution in sorted(groups.items(), key=lambda item: (-item[1], item[0])):
        if contribution <= 1e-8:
            break
        phrase = describe(feature, raw[feature])
        if phrase in seen:
            continue
        seen.add(phrase)
        up.append(phrase)
        if len(up) == k:
            break
    down: list[str] = []
    for feature, contribution in sorted(groups.items(), key=lambda item: (item[1], item[0])):
        if contribution >= -1e-8:
            break
        phrase = describe(feature, raw[feature])
        if phrase in seen:
            continue
        seen.add(phrase)
        down.append(phrase)
        if len(down) == k:
            break
    return up, down


def reason_table(
    frame: pd.DataFrame,
    matrix: np.ndarray,
    coefficients: np.ndarray,
    feature_names: list[str],
) -> list[tuple[list[str], list[str]]]:
    rows: list[tuple[list[str], list[str]]] = []
    for index in range(len(frame)):
        groups = grouped_contributions(matrix[index], coefficients, feature_names)
        rows.append(top_reason_phrases(groups, frame.iloc[index]))
    return rows


def _numeric_detail(feature: str, coef: float) -> str:
    if feature == "tenure":
        direction = "lower" if coef < 0 else "higher"
        return f"Longer tenure lines up with {direction} churn risk."
    if feature == "MonthlyCharges":
        direction = "higher" if coef > 0 else "lower"
        return f"Higher monthly charges line up with {direction} churn risk."
    if feature == "SeniorCitizen":
        direction = "higher" if coef > 0 else "lower"
        return f"Senior citizens line up with {direction} churn risk."
    return f"{FEATURE_LABELS.get(feature, feature)} has a small role in the score."


def _categorical_detail(feature: str, coef_by_level: dict[str, float]) -> str:
    higher = max(coef_by_level, key=lambda level: (coef_by_level[level], level))
    lower = min(coef_by_level, key=lambda level: (coef_by_level[level], level))
    high_phrase = describe(feature, higher)
    low_phrase = describe(feature, lower)
    if higher == lower:
        return f"{high_phrase} is the only level in this feature."
    return f"Higher risk: {high_phrase}. Lower risk: {low_phrase}."


def global_drivers(
    matrix: np.ndarray,
    coefficients: np.ndarray,
    feature_names: list[str],
    limit: int = 8,
) -> list[dict[str, object]]:
    """Rank original features by mean absolute contribution on the test matrix."""
    totals = {feature: [] for feature in NUMERIC_FEATURES + CATEGORICAL_FEATURES}
    numeric_coef: dict[str, float] = {}
    categorical_coef: dict[str, dict[str, float]] = {feature: {} for feature in CATEGORICAL_FEATURES}
    for row in matrix:
        groups = grouped_contributions(row, coefficients, feature_names)
        for feature, value in groups.items():
            totals[feature].append(abs(value))
    for name, coef in zip(feature_names, coefficients, strict=True):
        group = group_of(name)
        if group in NUMERIC_FEATURES:
            numeric_coef[group] = float(coef)
        else:
            categorical_coef[group][level_of(name, group)] = float(coef)

    ranked = []
    for feature, values in totals.items():
        importance = float(np.mean(values)) if values else 0.0
        if feature in NUMERIC_FEATURES:
            detail = _numeric_detail(feature, numeric_coef.get(feature, 0.0))
        else:
            detail = _categorical_detail(feature, categorical_coef.get(feature) or {"": 0.0})
        ranked.append(
            {
                "feature": feature,
                "label": FEATURE_LABELS.get(feature, feature),
                "importance": importance,
                "detail": detail,
            }
        )
    ranked.sort(key=lambda item: (-float(item["importance"]), str(item["feature"])))
    positive = [item for item in ranked if float(item["importance"]) > 0]
    return positive[:limit]


def grouped_model_importance(importances: np.ndarray, feature_names: list[str]) -> list[str]:
    """Return original feature names ordered by summed model importance."""
    totals: dict[str, float] = {}
    for name, value in zip(feature_names, importances, strict=True):
        group = group_of(name)
        totals[group] = totals.get(group, 0.0) + float(value)
    ordered = sorted(totals, key=lambda feature: (-totals[feature], feature))
    return ordered


def driver_agreement_note(logistic_order: list[str], gbdt_order: list[str], gbdt_label: str) -> str:
    logistic_top = logistic_order[:3]
    gbdt_top = set(gbdt_order[:3])
    shared = [feature for feature in logistic_top if feature in gbdt_top]
    if len(shared) >= 2:
        names = ", ".join(FEATURE_LABELS[feature].lower() for feature in shared)
        return f"{gbdt_label} puts weight on the same ideas. Shared leaders include {names}."
    leader = FEATURE_LABELS.get(gbdt_order[0], gbdt_order[0]).lower() if gbdt_order else "a different feature"
    return f"{gbdt_label} orders the drivers differently. Its top signal is {leader}."
