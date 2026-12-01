"""The committed simulator JSON stays small, valid, and self-consistent."""

from __future__ import annotations

import json

import numpy as np
import pytest

from churn_save.config import DATASET_ROWS, EXPORT_PATH
from churn_save.pnl import break_even_threshold, top_decile_count

pytestmark = pytest.mark.skipif(
    not EXPORT_PATH.exists(),
    reason="Run uv run churn-save train before checking the exported JSON",
)


def _load() -> dict:
    return json.loads(EXPORT_PATH.read_text(encoding="utf-8"))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _decode(payload: dict, row: list) -> tuple[dict[str, object], dict[str, object], list[str], list[str]]:
    columns = payload["customerSchema"]["columns"]
    record = dict(zip(columns, row, strict=True))
    model = payload["inspectorModel"]
    features: dict[str, object] = {}
    for spec in model["numeric"]:
        features[spec["name"]] = record[spec["name"]]
    categories = {spec["name"]: spec["categories"] for spec in model["categorical"]}
    for name, levels in categories.items():
        index = int(record[name])
        features[name] = levels[index] if index >= 0 else None
    lexicon = payload["customerSchema"]["reasonLexicon"]
    up = [lexicon[int(index)] for index in record["up"]]
    down = [lexicon[int(index)] for index in record["down"]]
    return record, features, up, down


def _manual_probability(payload: dict, features: dict[str, object]) -> float:
    """Independent copy of the browser formula. Keep this aligned with web/src/model.ts."""
    model = payload["inspectorModel"]
    transformed: list[float] = []
    for spec in model["numeric"]:
        transformed.append((float(features[spec["name"]]) - spec["mean"]) / spec["scale"])
    for spec in model["categorical"]:
        value = features[spec["name"]]
        for category in spec["categories"]:
            transformed.append(1.0 if value == category else 0.0)
    decision = float(model["intercept"]) + float(np.dot(model["coefficients"], transformed))
    calibration = model["calibration"]
    score = decision
    if calibration["input"] == "probability":
        score = float(_sigmoid(np.array([decision]))[0])
    elif calibration["input"] != "decision":
        raise AssertionError(calibration["input"])
    if calibration["method"] == "sigmoid":
        probability = float(_sigmoid(np.array([calibration["a"] * score + calibration["b"]]))[0])
    elif calibration["method"] == "isotonic":
        probability = float(np.interp(score, calibration["x"], calibration["y"]))
    else:
        raise AssertionError(calibration["method"])
    return probability


def _walk_strings(value: object):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_strings(item)


def test_json_is_under_one_megabyte() -> None:
    size = EXPORT_PATH.stat().st_size
    assert size < 1_000_000
    assert size > 10_000


def test_schema_counts_and_probability_bounds() -> None:
    payload = _load()
    for key in (
        "meta",
        "summary",
        "assumptions",
        "models",
        "check",
        "calibrationCurves",
        "deciles",
        "drivers",
        "scores",
        "inspectorModel",
        "customerSchema",
        "customers",
    ):
        assert key in payload
    summary = payload["summary"]
    assert summary["rows"] == DATASET_ROWS
    assert summary["train"] + summary["validation"] + summary["test"] == summary["rows"]
    assert summary["churnRate"] == pytest.approx(summary["churners"] / summary["rows"])
    customers = payload["customers"]
    assert len(customers) == summary["test"]
    assert summary["topDecileCount"] == top_decile_count(summary["test"])
    scores = payload["scores"]
    for key in ("y", "logisticRaw", "logisticCal", "gbdtRaw", "gbdtCal"):
        assert len(scores[key]) == summary["test"]
        if key == "y":
            assert set(scores[key]) <= {0, 1}
            continue
        column = np.asarray(scores[key], dtype=float)
        assert np.isfinite(column).all()
        assert column.min() >= 0
        assert column.max() <= 1
    for name in ("logisticRaw", "logisticCal", "gbdtRaw", "gbdtCal"):
        assert sum(row["count"] for row in payload["calibrationCurves"][name]) == summary["test"]
        assert sum(row["count"] for row in payload["deciles"][name]) == summary["test"]
        assert [row["decile"] for row in payload["deciles"][name]] == list(range(1, 11))
    assert payload["assumptions"]["pStar"] == pytest.approx(break_even_threshold(50, 0.25, 600))
    assert payload["meta"]["primaryScore"] in scores


def test_exported_weights_reproduce_customer_probabilities() -> None:
    payload = _load()
    for row in payload["customers"]:
        record, features, up, down = _decode(payload, row)
        probability = _manual_probability(payload, features)
        assert 0 <= probability <= 1
        assert probability == pytest.approx(float(record["p"]), abs=1e-5)
        assert up or down
        assert not set(up) & set(down)
        for phrase in up + down:
            assert phrase
            assert "\u2014" not in phrase
            assert "\u2013" not in phrase


def test_calibration_choice_is_the_better_validation_brier() -> None:
    payload = _load()
    for model in payload["models"].values():
        selected = model["calibrationMethod"]
        other = "isotonic" if selected == "sigmoid" else "sigmoid"
        assert model["validationBrier"][selected] <= model["validationBrier"][other] + 1e-9
        for metrics in (model["uncalibrated"], model["calibrated"]):
            assert 0 < metrics["rocAuc"] < 1
            assert 0 < metrics["brier"] < 0.5


def test_optimal_policy_is_best_on_expected_value() -> None:
    payload = _load()
    check = payload["check"]
    optimal = check["optimal"]["expectedProfit"]
    assert optimal + 0.05 >= check["everyone"]["expectedProfit"]
    assert optimal + 0.05 >= check["topDecile"]["expectedProfit"]
    assert optimal + 0.05 >= check["doNothing"]["expectedProfit"]
    assert check["doNothing"]["expectedProfit"] == 0
    assert check["doNothing"]["targeted"] == 0


def test_public_copy_has_no_dashes_used_as_punctuation() -> None:
    payload = _load()
    for text in _walk_strings(payload):
        assert "\u2014" not in text
        assert "\u2013" not in text
