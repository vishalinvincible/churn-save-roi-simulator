"""Download, clean, and split the IBM telco churn sample."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from churn_save.config import (
    DATASET_SHA256,
    DATASET_URLS,
    RAW_COLUMNS,
    RAW_PATH,
    SEED,
)

STRING_COLUMNS = [
    "customerID",
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "Churn",
]


def download_dataset(destination: Path = RAW_PATH, urls: tuple[str, ...] = DATASET_URLS) -> Path:
    """Fetch the public CSV and refuse a file that does not match the known sample."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for url in urls:
        tmp = destination.with_suffix(".partial")
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "churn-save-roi-simulator/1.0"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read()
            digest = hashlib.sha256(payload).hexdigest()
            if digest != DATASET_SHA256:
                errors.append(f"{url} sha256 {digest} did not match the IBM sample")
                continue
            tmp.write_bytes(payload)
            tmp.replace(destination)
            return destination
        except Exception as exc:  # network or filesystem, try the next mirror
            errors.append(f"{url} failed: {exc}")
            if tmp.exists():
                tmp.unlink()
    joined = "; ".join(errors)
    raise RuntimeError(f"Could not download the telco churn sample. {joined}")


def ensure_dataset(path: Path = RAW_PATH) -> Path:
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == DATASET_SHA256:
        return path
    return download_dataset(path)


def load_raw_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    return frame.loc[:, RAW_COLUMNS].copy()


def clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Strip categories, map churn to 0/1, and fill blank TotalCharges with 0.

    Blank TotalCharges shows up on customers with tenure 0. They have not been
    billed yet. TotalCharges is kept for the audit trail and is not a model feature.
    """
    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Frame is missing columns: {missing}")
    cleaned = frame.loc[:, RAW_COLUMNS].copy()
    for column in STRING_COLUMNS:
        cleaned[column] = cleaned[column].astype("string").str.strip().fillna("")
    cleaned["SeniorCitizen"] = pd.to_numeric(cleaned["SeniorCitizen"], errors="raise").astype(int)
    cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="raise").astype(int)
    cleaned["MonthlyCharges"] = pd.to_numeric(cleaned["MonthlyCharges"], errors="raise").astype(float)
    total = pd.to_numeric(cleaned["TotalCharges"], errors="coerce").fillna(0.0)
    cleaned["TotalCharges"] = total.astype(float)
    mapped = cleaned["Churn"].map({"Yes": 1, "No": 0})
    if mapped.isna().any():
        bad = sorted(set(cleaned.loc[mapped.isna(), "Churn"]))
        raise ValueError(f"Churn must be Yes or No. Found: {bad}")
    cleaned["Churn"] = mapped.astype(int)
    if cleaned["customerID"].eq("").any() or not cleaned["customerID"].is_unique:
        raise ValueError("customerID values must be present and unique")
    return cleaned


def split_frame(
    frame: pd.DataFrame,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 60% train, 20% validation, 20% test. The test set is untouched until scoring."""
    if "Churn" not in frame.columns:
        raise ValueError("Churn column is required")
    train, temp = train_test_split(
        frame,
        test_size=0.40,
        random_state=seed,
        stratify=frame["Churn"],
    )
    validation, test = train_test_split(
        temp,
        test_size=0.50,
        random_state=seed,
        stratify=temp["Churn"],
    )
    return train, validation, test
