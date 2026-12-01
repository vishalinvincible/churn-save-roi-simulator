"""Cleaning rules for the telco sample, including blank TotalCharges."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from churn_save.config import DATASET_CHURNERS, DATASET_ROWS, RAW_COLUMNS, RAW_PATH
from churn_save.data import clean_frame, load_raw_csv

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_telco.csv"


def _row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "customerID": "0000-TEST",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": "29.85",
        "Churn": "No",
    }
    base.update(overrides)
    return base


def test_blank_total_charges_are_filled_and_rows_kept() -> None:
    frame = pd.DataFrame(
        [
            _row(customerID="A", tenure=0, TotalCharges=" ", Churn="No"),
            _row(customerID="B", tenure=0, TotalCharges="", Churn="Yes"),
            _row(customerID="C", tenure=5, TotalCharges=" 70.50 ", Churn="Yes"),
        ]
    )
    cleaned = clean_frame(frame)
    assert len(cleaned) == 3
    assert cleaned.loc[cleaned["customerID"] == "A", "TotalCharges"].item() == 0
    assert cleaned.loc[cleaned["customerID"] == "B", "TotalCharges"].item() == 0
    assert cleaned.loc[cleaned["customerID"] == "C", "TotalCharges"].item() == pytest.approx(70.5)
    assert cleaned["Churn"].tolist() == [0, 1, 1]
    assert cleaned["Contract"].tolist() == ["Month-to-month"] * 3


def test_unknown_churn_label_is_rejected() -> None:
    frame = pd.DataFrame([_row(Churn="Maybe")])
    with pytest.raises(ValueError, match="Churn"):
        clean_frame(frame)


def test_duplicate_customer_id_is_rejected() -> None:
    frame = pd.DataFrame([_row(customerID="A"), _row(customerID="A")])
    with pytest.raises(ValueError, match="customerID"):
        clean_frame(frame)


def test_fixture_csv_loads() -> None:
    cleaned = clean_frame(load_raw_csv(FIXTURE))
    assert list(cleaned.columns) == RAW_COLUMNS
    assert len(cleaned) == 2
    assert cleaned["TotalCharges"].tolist() == [0, 29.85]
    assert cleaned["Churn"].tolist() == [0, 1]


@pytest.mark.skipif(not RAW_PATH.exists(), reason="Run uv run churn-save download to check the full sample")
def test_real_sample_profile() -> None:
    cleaned = clean_frame(load_raw_csv(RAW_PATH))
    assert len(cleaned) == DATASET_ROWS
    assert int(cleaned["Churn"].sum()) == DATASET_CHURNERS
    tenure_zero = cleaned.loc[cleaned["tenure"] == 0]
    assert len(tenure_zero) == 11
    assert (tenure_zero["TotalCharges"] == 0).all()
    assert cleaned["customerID"].is_unique
