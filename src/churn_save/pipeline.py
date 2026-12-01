"""Train, calibrate, evaluate, and build the browser payload."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from churn_save.config import (
    CATEGORICAL_FEATURES,
    DATASET_CHURNERS,
    DATASET_ROWS,
    DATASET_SHA256,
    DEFAULT_C,
    DEFAULT_R,
    DEFAULT_V,
    EXPORT_PATH,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    SEED,
)
from churn_save.data import clean_frame, load_raw_csv, split_frame
from churn_save.explain import (
    driver_agreement_note,
    global_drivers,
    grouped_model_importance,
    reason_table,
)
from churn_save.metrics import calibration_bins, decile_table
from churn_save.modeling import (
    ModelBundle,
    fit_gbdt,
    fit_logistic,
    manual_logistic_probabilities,
    score_model,
)
from churn_save.phrases import LEVEL_PHRASES
from churn_save.pnl import (
    break_even_threshold,
    everyone_mask,
    nobody_mask,
    policy_summary,
    threshold_mask,
    top_decile_count,
    top_decile_mask,
)
from churn_save.preprocess import fit_preprocessor

CUSTOMER_COLUMNS = ["id", "y", "p", *FEATURE_COLUMNS, "up", "down"]
SCORE_KEYS = ("logisticRaw", "logisticCal", "gbdtRaw", "gbdtCal")


def _round(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _round_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {key: _round(value) for key, value in metrics.items()}


def _model_block(bundle: ModelBundle) -> dict[str, object]:
    return {
        "key": bundle.key,
        "label": bundle.label,
        "backend": bundle.backend,
        "params": bundle.params,
        "calibrationMethod": bundle.calibration_method,
        "validationBrier": {name: _round(value) for name, value in bundle.validation_brier.items()},
        "uncalibrated": _round_metrics(bundle.uncalibrated),
        "calibrated": _round_metrics(bundle.calibrated),
    }


def _bins(outcomes: np.ndarray, probabilities: np.ndarray) -> list[dict[str, object]]:
    rows = []
    for row in calibration_bins(outcomes, probabilities):
        rows.append(
            {
                "lo": _round(float(row["lo"]), 4),
                "hi": _round(float(row["hi"]), 4),
                "count": int(row["count"]),
                "meanPred": None if row["meanPred"] is None else _round(float(row["meanPred"])),
                "obsRate": None if row["obsRate"] is None else _round(float(row["obsRate"])),
            }
        )
    return rows


def _deciles(outcomes: np.ndarray, probabilities: np.ndarray) -> list[dict[str, object]]:
    rows = []
    for row in decile_table(outcomes, probabilities):
        rows.append(
            {
                "decile": int(row["decile"]),
                "count": int(row["count"]),
                "meanPred": _round(float(row["meanPred"])),
                "obsRate": _round(float(row["obsRate"])),
                "lift": _round(float(row["lift"]), 4),
            }
        )
    return rows


def _inspector_specs(preprocessor, logistic) -> tuple[list[dict[str, object]], list[dict[str, object]], float, list[float]]:
    scaler = preprocessor.named_transformers_["num"]
    encoder = preprocessor.named_transformers_["cat"]
    numeric = []
    for name, mean, scale in zip(NUMERIC_FEATURES, scaler.mean_, scaler.scale_, strict=True):
        numeric.append(
            {
                "name": name,
                "mean": float(mean),
                "scale": float(scale if scale else 1.0),
            }
        )
    categorical = []
    for name, categories in zip(CATEGORICAL_FEATURES, encoder.categories_, strict=True):
        categorical.append({"name": name, "categories": [str(value) for value in categories]})
    intercept = float(logistic.intercept_[0])
    coefficients = [float(value) for value in np.asarray(logistic.coef_).ravel()]
    return numeric, categorical, intercept, coefficients


def _rebuild_matrix(
    frame: pd.DataFrame,
    numeric: list[dict[str, object]],
    categorical: list[dict[str, object]],
) -> np.ndarray:
    columns: list[np.ndarray] = []
    for spec in numeric:
        values = frame[str(spec["name"])].to_numpy(dtype=float)
        columns.append((values - float(spec["mean"])) / float(spec["scale"]))
    for spec in categorical:
        raw = frame[str(spec["name"])].astype(str).to_numpy()
        for category in spec["categories"]:
            columns.append((raw == category).astype(float))
    return np.column_stack(columns)


def _charge_caveat(drivers: list[dict[str, object]]) -> str:
    details = {str(item["feature"]): str(item["detail"]) for item in drivers}
    charge = details.get("MonthlyCharges", "")
    internet = details.get("InternetService", "")
    if "lower churn risk" in charge and "Fiber optic" in internet:
        return (
            " Monthly charges move together with fiber optic service. "
            "In this logistic model the fiber level carries the higher risk, and the charge weight points the other way. "
            "That is an association, not a reason to change the bill."
        )
    return ""


def _money(value: float) -> float:
    return round(float(value), 2)


def _policy_block(summary: dict[str, float | int | None]) -> dict[str, object]:
    roi = summary["roi"]
    return {
        "targeted": int(summary["targeted"]),
        "targetedShare": _round(float(summary["targetedShare"])),
        "expectedProfit": _money(float(summary["expectedProfit"])),
        "realizedProfit": _money(float(summary["realizedProfit"])),
        "expectedSaves": _round(float(summary["expectedSaves"])),
        "roi": None if roi is None else _round(float(roi), 6),
    }


def build_payload(raw_path) -> dict[str, object]:
    frame = clean_frame(load_raw_csv(raw_path))
    if len(frame) != DATASET_ROWS or int(frame["Churn"].sum()) != DATASET_CHURNERS:
        raise RuntimeError("Cleaned sample does not match the IBM telco row and churn counts")
    train, validation, test = split_frame(frame)
    preprocessor = fit_preprocessor(train)
    x_train = preprocessor.transform(train)
    x_val = preprocessor.transform(validation)
    x_test = preprocessor.transform(test)
    y_train = train["Churn"].to_numpy(dtype=int)
    y_val = validation["Churn"].to_numpy(dtype=int)
    y_test = test["Churn"].to_numpy(dtype=int)

    logistic, chosen_c = fit_logistic(x_train, y_train, x_val, y_val)
    gbdt, backend, gbdt_params = fit_gbdt(x_train, y_train, x_val, y_val)
    gbdt_label = "LightGBM" if backend == "lightgbm" else "Histogram gradient boosting"

    logistic_bundle = score_model(
        "logistic",
        "Logistic regression",
        "sklearn",
        {"C": chosen_c, "solver": "lbfgs", "l1_ratio": 0.0},
        logistic,
        x_val,
        y_val,
        x_test,
        y_test,
    )
    gbdt_bundle = score_model(
        "gbdt",
        gbdt_label,
        backend,
        gbdt_params,
        gbdt,
        x_val,
        y_val,
        x_test,
        y_test,
    )
    primary = (
        logistic_bundle
        if logistic_bundle.validation_brier_selected <= gbdt_bundle.validation_brier_selected
        else gbdt_bundle
    )

    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    numeric_specs, categorical_specs, intercept, coefficients = _inspector_specs(preprocessor, logistic)
    if len(coefficients) != len(feature_names):
        raise RuntimeError("Coefficient vector does not match transformed feature names")
    rebuilt = _rebuild_matrix(test, numeric_specs, categorical_specs)
    if not np.allclose(rebuilt, x_test, atol=1e-6):
        raise RuntimeError("Exported scaler and one-hot spec do not rebuild the test matrix")
    manual = manual_logistic_probabilities(
        rebuilt,
        intercept,
        np.asarray(coefficients, dtype=float),
        logistic_bundle.calibration,
    )
    if not np.allclose(manual, logistic_bundle.test_calibrated, atol=1e-5):
        gap = float(np.max(np.abs(manual - logistic_bundle.test_calibrated)))
        raise RuntimeError(f"Exported logistic weights do not reproduce calibrated probabilities (max gap {gap})")

    coef = np.asarray(coefficients, dtype=float)
    reasons = reason_table(test, x_test, coef, feature_names)
    drivers = global_drivers(x_test, coef, feature_names)
    driver_total = sum(float(item["importance"]) for item in drivers) or 1.0
    for item in drivers:
        raw_importance = float(item["importance"])
        item["importance"] = _round(raw_importance)
        item["share"] = _round(raw_importance / driver_total)
    gbdt_importance = _model_importance(gbdt, len(feature_names))
    gbdt_order = grouped_model_importance(gbdt_importance, feature_names)
    logistic_order = [str(item["feature"]) for item in drivers]
    note = driver_agreement_note(logistic_order, gbdt_order, gbdt_label) + _charge_caveat(drivers)

    lexicon: list[str] = []
    lexicon_index: dict[str, int] = {}

    def intern(phrase: str) -> int:
        if phrase not in lexicon_index:
            lexicon_index[phrase] = len(lexicon)
            lexicon.append(phrase)
        return lexicon_index[phrase]

    category_index = {
        spec["name"]: {category: index for index, category in enumerate(spec["categories"])}
        for spec in categorical_specs
    }
    logistic_probs = logistic_bundle.test_calibrated
    customers: list[list[object]] = []
    for position, (_, raw) in enumerate(test.iterrows()):
        up, down = reasons[position]
        row: list[object] = [
            str(raw["customerID"]),
            int(raw["Churn"]),
            _round(float(logistic_probs[position])),
        ]
        for name in FEATURE_COLUMNS:
            value = raw[name]
            if name in NUMERIC_FEATURES:
                if name == "MonthlyCharges":
                    row.append(round(float(value), 2))
                else:
                    row.append(int(value))
            else:
                row.append(int(category_index[name].get(str(value), -1)))
        row.append([intern(phrase) for phrase in up])
        row.append([intern(phrase) for phrase in down])
        customers.append(row)

    rounded_scores = {
        "logisticRaw": [_round(value) for value in logistic_bundle.test_raw],
        "logisticCal": [_round(value) for value in logistic_bundle.test_calibrated],
        "gbdtRaw": [_round(value) for value in gbdt_bundle.test_raw],
        "gbdtCal": [_round(value) for value in gbdt_bundle.test_calibrated],
    }
    primary_score_name = "logisticCal" if primary.key == "logistic" else "gbdtCal"
    primary_probs = np.asarray(rounded_scores[primary_score_name], dtype=float)
    p_star = break_even_threshold(DEFAULT_C, DEFAULT_R, DEFAULT_V)
    check_policies = {
        "doNothing": policy_summary(primary_probs, y_test, nobody_mask(len(y_test)), DEFAULT_R, DEFAULT_V, DEFAULT_C),
        "everyone": policy_summary(primary_probs, y_test, everyone_mask(len(y_test)), DEFAULT_R, DEFAULT_V, DEFAULT_C),
        "topDecile": policy_summary(primary_probs, y_test, top_decile_mask(primary_probs), DEFAULT_R, DEFAULT_V, DEFAULT_C),
        "optimal": policy_summary(primary_probs, y_test, threshold_mask(primary_probs, p_star), DEFAULT_R, DEFAULT_V, DEFAULT_C),
    }
    blank_total = int(((frame["tenure"] == 0) & (frame["TotalCharges"] == 0)).sum())
    payload: dict[str, object] = {
        "meta": {
            "title": "Churn & Save-Offer ROI Simulator",
            "author": "Vishal Mehta",
            "authorUrl": "https://vishalmehta.me",
            "seed": SEED,
            "split": "60/20/20 stratified",
            "datasetName": "IBM Telco Customer Churn",
            "datasetMirror": "https://github.com/IBM/telco-customer-churn-on-icp4d",
            "datasetLicense": "Apache-2.0",
            "datasetSha256": DATASET_SHA256,
            "datasetNote": (
                "Public IBM telco sample, fetched from the telco-customer-churn-on-icp4d mirror. "
                "Used here for demonstration."
            ),
            "gbdtBackend": backend,
            "primaryModel": primary.key,
            "primaryScore": primary_score_name,
            "droppedFeature": "TotalCharges",
            "droppedFeatureReason": "It mostly restates tenure times monthly charges, so the what-if levers stay independent.",
        },
        "summary": {
            "rows": int(len(frame)),
            "churners": int(frame["Churn"].sum()),
            "churnRate": _round(float(frame["Churn"].mean())),
            "blankTotalChargesFilled": blank_total,
            "train": int(len(train)),
            "validation": int(len(validation)),
            "test": int(len(test)),
            "trainChurnRate": _round(float(train["Churn"].mean())),
            "validationChurnRate": _round(float(validation["Churn"].mean())),
            "testChurnRate": _round(float(test["Churn"].mean())),
            "topDecileCount": top_decile_count(len(test)),
            "featureCount": len(FEATURE_COLUMNS),
        },
        "assumptions": {
            "V": DEFAULT_V,
            "C": DEFAULT_C,
            "r": DEFAULT_R,
            "pStar": None if not math.isfinite(p_star) else p_star,
            "label": "illustrative",
            "note": "Defaults are illustrative assumptions, not a client result and not a quote.",
        },
        "models": {
            "logistic": _model_block(logistic_bundle),
            "gbdt": _model_block(gbdt_bundle),
        },
        "check": {
            "V": DEFAULT_V,
            "C": DEFAULT_C,
            "r": DEFAULT_R,
            "pStar": None if not math.isfinite(p_star) else p_star,
            "score": primary_score_name,
            "doNothing": _policy_block(check_policies["doNothing"]),
            "everyone": _policy_block(check_policies["everyone"]),
            "topDecile": _policy_block(check_policies["topDecile"]),
            "optimal": _policy_block(check_policies["optimal"]),
        },
        "calibrationCurves": {
            "logisticRaw": _bins(y_test, logistic_bundle.test_raw),
            "logisticCal": _bins(y_test, logistic_bundle.test_calibrated),
            "gbdtRaw": _bins(y_test, gbdt_bundle.test_raw),
            "gbdtCal": _bins(y_test, gbdt_bundle.test_calibrated),
        },
        "deciles": {
            "logisticRaw": _deciles(y_test, logistic_bundle.test_raw),
            "logisticCal": _deciles(y_test, logistic_bundle.test_calibrated),
            "gbdtRaw": _deciles(y_test, gbdt_bundle.test_raw),
            "gbdtCal": _deciles(y_test, gbdt_bundle.test_calibrated),
        },
        "drivers": drivers,
        "driverNote": note,
        "scores": {
            "y": [int(value) for value in y_test],
            **rounded_scores,
        },
        "inspectorModel": {
            "label": "Calibrated logistic regression",
            "numeric": numeric_specs,
            "categorical": categorical_specs,
            "featureNames": feature_names,
            "intercept": intercept,
            "coefficients": coefficients,
            "calibration": logistic_bundle.calibration.as_dict(),
            "phrases": LEVEL_PHRASES,
        },
        "customerSchema": {
            "columns": CUSTOMER_COLUMNS,
            "reasonLexicon": lexicon,
        },
        "customers": customers,
    }
    _assert_customer_alignment(payload, manual)
    return payload


def _model_importance(model: object, n_features: int) -> np.ndarray:
    booster = getattr(model, "booster_", None)
    if booster is not None:
        return np.asarray(booster.feature_importance(importance_type="gain"), dtype=float)
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_, dtype=float)
    return np.zeros(n_features, dtype=float)


def _assert_customer_alignment(payload: dict[str, object], manual: np.ndarray) -> None:
    customers = payload["customers"]
    scores = payload["scores"]
    if not isinstance(customers, list) or not isinstance(scores, dict):
        raise RuntimeError("Payload customers or scores have the wrong type")
    count = len(customers)
    for key in ("y", *SCORE_KEYS):
        column = scores[key]
        if not isinstance(column, list) or len(column) != count:
            raise RuntimeError(f"Score column {key} does not match the customer list")
    for index, row in enumerate(customers):
        if not isinstance(row, list):
            raise RuntimeError("Customer row is not a list")
        if abs(float(row[2]) - round(float(manual[index]), 6)) > 1e-6:
            raise RuntimeError(f"Customer {row[0]} probability does not match the logistic export")
        for key in SCORE_KEYS:
            probability = float(scores[key][index])
            if not 0.0 <= probability <= 1.0:
                raise RuntimeError(f"Probability out of range in {key}")


def write_payload(payload: dict[str, object], path=EXPORT_PATH) -> int:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    pretty = json.dumps(payload, indent=2, allow_nan=False)
    compact = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    text = pretty if len(pretty.encode("utf-8")) < 1_000_000 else compact
    size = len(text.encode("utf-8"))
    if size >= 1_000_000:
        raise RuntimeError(f"Simulator JSON is {size} bytes, above the 1 MB cap")
    path.write_text(text, encoding="utf-8")
    return size


def format_report(payload: dict[str, object]) -> str:
    summary = payload["summary"]
    models = payload["models"]
    check = payload["check"]
    meta = payload["meta"]
    lines = [
        "Dataset",
        f"  rows: {summary['rows']}",
        f"  churn rate: {summary['churnRate']:.2%}",
        f"  blank TotalCharges filled: {summary['blankTotalChargesFilled']}",
        f"  split: train {summary['train']} / validation {summary['validation']} / test {summary['test']}",
        "",
        "Models (test set)",
    ]
    for key in ("logistic", "gbdt"):
        model = models[key]
        lines.append(f"  {model['label']} [{model['calibrationMethod']}]")
        raw = model["uncalibrated"]
        cal = model["calibrated"]
        lines.append(
            "    uncalibrated  "
            f"ROC-AUC {raw['rocAuc']:.3f}  PR-AUC {raw['prAuc']:.3f}  "
            f"Brier {raw['brier']:.3f}  log loss {raw['logLoss']:.3f}"
        )
        lines.append(
            "    calibrated    "
            f"ROC-AUC {cal['rocAuc']:.3f}  PR-AUC {cal['prAuc']:.3f}  "
            f"Brier {cal['brier']:.3f}  log loss {cal['logLoss']:.3f}"
        )
        val = model["validationBrier"]
        lines.append(
            f"    validation Brier  sigmoid {val['sigmoid']:.4f}  isotonic {val['isotonic']:.4f}"
        )
    lines.extend(
        [
            "",
            f"Primary model for the simulator: {models[meta['primaryModel']]['label']}",
            "Illustrative test-set P&L (V=600, C=50, r=25%)",
            f"  do nothing: ${check['doNothing']['expectedProfit']:,.2f}",
            f"  target everyone: ${check['everyone']['expectedProfit']:,.2f}",
            f"  top decile: ${check['topDecile']['expectedProfit']:,.2f}",
            f"  profit-optimal expected: ${check['optimal']['expectedProfit']:,.2f}",
            f"  profit-optimal holdout backtest: ${check['optimal']['realizedProfit']:,.2f}",
            f"  optimal targeted: {check['optimal']['targeted']}",
            "",
            payload["driverNote"],
        ]
    )
    return "\n".join(lines)


def run_training(raw_path, export_path=EXPORT_PATH) -> dict[str, object]:
    payload = build_payload(raw_path)
    size = write_payload(payload, export_path)
    print(format_report(payload))
    print(f"\nWrote {export_path} ({size:,} bytes)")
    return payload
