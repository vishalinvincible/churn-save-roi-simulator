"""Train the logistic baseline and the gradient boosting challenger, then calibrate both."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import brier_score_loss

from churn_save.config import LGBM_PARAMS, LOGISTIC_C_GRID, SEED
from churn_save.metrics import classification_metrics


@dataclass
class CalibrationSpec:
    method: str
    input: str
    a: float | None = None
    b: float | None = None
    x: list[float] | None = None
    y: list[float] | None = None

    def as_dict(self) -> dict[str, object]:
        if self.method == "sigmoid":
            return {"method": "sigmoid", "input": self.input, "a": self.a, "b": self.b}
        return {"method": "isotonic", "input": self.input, "x": self.x, "y": self.y}


@dataclass
class ModelBundle:
    key: str
    label: str
    backend: str
    params: dict[str, object]
    calibration_method: str
    validation_brier: dict[str, float]
    uncalibrated: dict[str, float]
    calibrated: dict[str, float]
    validation_brier_selected: float
    test_raw: np.ndarray
    test_calibrated: np.ndarray
    calibration: CalibrationSpec
    estimator: object = field(repr=False)
    calibrated_estimator: object = field(repr=False)


def positive_proba(model: object, matrix: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(matrix)
    return np.asarray(probabilities, dtype=float)[:, 1]


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def apply_calibration(spec: CalibrationSpec, scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if spec.method == "sigmoid":
        return _sigmoid(spec.a * scores + spec.b)
    return np.interp(scores, np.asarray(spec.x, dtype=float), np.asarray(spec.y, dtype=float))


def decision_scores(model: object, matrix: np.ndarray) -> np.ndarray | None:
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(matrix), dtype=float)
    return None


def _candidate_calibrators(calibrated: CalibratedClassifierCV) -> list[object]:
    classifiers = list(calibrated.calibrated_classifiers_)
    if len(classifiers) != 1:
        raise RuntimeError(f"Expected one frozen calibrator, found {len(classifiers)}")
    inner = classifiers[0]
    calibrators = getattr(inner, "calibrators", None)
    if calibrators is None:
        calibrators = getattr(inner, "calibrators_", None)
    if isinstance(calibrators, (list, tuple)):
        return list(calibrators)
    return [calibrators]


def _spec_from_calibrator(calibrator: object, source: str) -> CalibrationSpec | None:
    if hasattr(calibrator, "a_") and hasattr(calibrator, "b_"):
        a = float(np.ravel(calibrator.a_)[0])
        b = float(np.ravel(calibrator.b_)[0])
        return CalibrationSpec(method="sigmoid", input=source, a=a, b=b)
    if hasattr(calibrator, "X_thresholds_") and hasattr(calibrator, "y_thresholds_"):
        return CalibrationSpec(
            method="isotonic",
            input=source,
            x=[float(value) for value in np.asarray(calibrator.X_thresholds_).ravel()],
            y=[float(value) for value in np.asarray(calibrator.y_thresholds_).ravel()],
        )
    return None


def extract_calibration(
    calibrated: CalibratedClassifierCV,
    base: object,
    matrix: np.ndarray,
    target: np.ndarray,
) -> CalibrationSpec:
    """Find the calibrator parameters that reproduce predict_proba on this matrix."""
    raw = positive_proba(base, matrix)
    decision = decision_scores(base, matrix)
    sources: list[tuple[str, np.ndarray]] = [("probability", raw)]
    if decision is not None:
        sources.insert(0, ("decision", decision))
    best: tuple[float, CalibrationSpec] | None = None
    for calibrator in _candidate_calibrators(calibrated):
        for source_name, source_values in sources:
            spec = _spec_from_calibrator(calibrator, source_name)
            if spec is None:
                continue
            # Sigmoid sign is not stable across sklearn versions. Try both orientations.
            candidates = [spec]
            if spec.method == "sigmoid":
                candidates.append(
                    CalibrationSpec(method="sigmoid", input=source_name, a=-spec.a, b=-spec.b)
                )
            for candidate in candidates:
                error = float(np.max(np.abs(apply_calibration(candidate, source_values) - target)))
                if best is None or error < best[0]:
                    best = (error, candidate)
    if best is None or best[0] > 1e-5:
        error = None if best is None else best[0]
        raise RuntimeError(f"Could not export calibration parameters (error={error})")
    return best[1]


def fit_logistic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[LogisticRegression, float]:
    best_model: LogisticRegression | None = None
    best_c = LOGISTIC_C_GRID[0]
    best_loss = math.inf
    for c_value in LOGISTIC_C_GRID:
        model = LogisticRegression(C=c_value, solver="lbfgs", max_iter=1000, random_state=SEED)
        model.fit(x_train, y_train)
        loss = float(classification_metrics(y_val, positive_proba(model, x_val))["logLoss"])
        if loss < best_loss - 1e-12 or (math.isclose(loss, best_loss) and c_value < best_c):
            best_loss = loss
            best_c = c_value
            best_model = model
    if best_model is None:
        raise RuntimeError("Logistic search did not fit a model")
    return best_model, float(best_c)


def fit_gbdt(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[object, str, dict[str, object]]:
    """Prefer LightGBM. Fall back to histogram gradient boosting if the wheel cannot train."""
    try:
        import lightgbm as lgb

        params = dict(LGBM_PARAMS)
        model = lgb.LGBMClassifier(**params)
        model.fit(
            x_train,
            y_train,
            eval_X=x_val,
            eval_y=y_val,
            callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)],
        )
        fitted = {
            **params,
            "best_iteration": int(getattr(model, "best_iteration_", params["n_estimators"]) or 0),
        }
        return model, "lightgbm", fitted
    except Exception as exc:
        fallback = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.06,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=SEED,
        )
        fallback.fit(x_train, y_train)
        return fallback, "hist_gradient_boosting", {"fallback_reason": str(exc), "max_iter": 200}


def _calibrate(base: object, x_val: np.ndarray, y_val: np.ndarray, method: str) -> CalibratedClassifierCV:
    calibrated = CalibratedClassifierCV(FrozenEstimator(base), method=method)
    calibrated.fit(x_val, y_val)
    return calibrated


def score_model(
    key: str,
    label: str,
    backend: str,
    params: dict[str, object],
    estimator: object,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> ModelBundle:
    validation_brier: dict[str, float] = {}
    fitted: dict[str, CalibratedClassifierCV] = {}
    for method in ("sigmoid", "isotonic"):
        model = _calibrate(estimator, x_val, y_val, method)
        fitted[method] = model
        validation_brier[method] = float(brier_score_loss(y_val, positive_proba(model, x_val)))
    selected = min(validation_brier, key=lambda method: (validation_brier[method], 0 if method == "sigmoid" else 1))
    chosen = fitted[selected]
    test_raw = positive_proba(estimator, x_test)
    test_calibrated = positive_proba(chosen, x_test)
    calibration = extract_calibration(chosen, estimator, x_test, test_calibrated)
    return ModelBundle(
        key=key,
        label=label,
        backend=backend,
        params=params,
        calibration_method=selected,
        validation_brier=validation_brier,
        uncalibrated=classification_metrics(y_test, test_raw),
        calibrated=classification_metrics(y_test, test_calibrated),
        validation_brier_selected=validation_brier[selected],
        test_raw=test_raw,
        test_calibrated=test_calibrated,
        calibration=calibration,
        estimator=estimator,
        calibrated_estimator=chosen,
    )


def manual_logistic_probabilities(
    matrix: np.ndarray,
    intercept: float,
    coefficients: np.ndarray,
    calibration: CalibrationSpec,
) -> np.ndarray:
    decision = intercept + matrix @ coefficients
    scores = decision
    if calibration.input == "probability":
        scores = _sigmoid(decision)
    elif calibration.input != "decision":
        raise ValueError(f"Unknown calibration input {calibration.input}")
    return apply_calibration(calibration, scores)
