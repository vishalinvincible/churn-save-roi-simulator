"""Leakage-free stratified splits and train-only preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from churn_save.config import RAW_PATH
from churn_save.data import clean_frame, load_raw_csv, split_frame
from churn_save.preprocess import fit_preprocessor
from tests.conftest import make_frame


def test_split_is_stratified_and_disjoint() -> None:
    frame = make_frame(n=500, seed=4, churn_rate=0.25)
    train, validation, test = split_frame(frame)
    assert len(train) + len(validation) + len(test) == len(frame)
    ids = [set(part["customerID"]) for part in (train, validation, test)]
    assert ids[0].isdisjoint(ids[1])
    assert ids[0].isdisjoint(ids[2])
    assert ids[1].isdisjoint(ids[2])
    assert abs(len(train) / len(frame) - 0.60) < 0.02
    assert abs(len(validation) / len(frame) - 0.20) < 0.02
    assert abs(len(test) / len(frame) - 0.20) < 0.02
    rates = [part["Churn"].mean() for part in (train, validation, test)]
    assert max(rates) - min(rates) < 0.02


def test_scaler_is_fit_on_train_and_does_not_refit_on_transform() -> None:
    train = make_frame(n=180, seed=1, tenure=10)
    other = make_frame(n=180, seed=2, tenure=70)
    preprocessor = fit_preprocessor(train)
    scaler = preprocessor.named_transformers_["num"]
    tenure_index = 0
    assert scaler.mean_[tenure_index] == pytest.approx(10)
    mean_before = scaler.mean_.copy()
    preprocessor.transform(other)
    assert np.allclose(scaler.mean_, mean_before)
    assert scaler.mean_[tenure_index] != pytest.approx(other["tenure"].mean())


def test_unseen_category_is_not_learned_from_later_rows() -> None:
    train = make_frame(n=80, seed=3)
    holdout = train.copy()
    holdout["Contract"] = "Special"
    preprocessor = fit_preprocessor(train)
    names = list(preprocessor.get_feature_names_out())
    assert not any("Special" in name for name in names)
    transformed = preprocessor.transform(holdout)
    assert transformed.shape[0] == len(holdout)


@pytest.mark.skipif(not RAW_PATH.exists(), reason="Run uv run churn-save download to check the full sample")
def test_real_split_preserves_every_customer_once() -> None:
    frame = clean_frame(load_raw_csv(RAW_PATH))
    train, validation, test = split_frame(frame)
    assert len(train) + len(validation) + len(test) == len(frame)
    combined = set(train["customerID"]) | set(validation["customerID"]) | set(test["customerID"])
    assert combined == set(frame["customerID"])
    rates = [part["Churn"].mean() for part in (train, validation, test)]
    assert max(rates) - min(rates) < 0.015
