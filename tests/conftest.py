"""Synthetic telco frames for split and preprocessing tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from churn_save.config import RAW_COLUMNS

CATEGORIES = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


def make_frame(n: int = 400, seed: int = 0, tenure: int | None = None, churn_rate: float = 0.25) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_pos = int(round(n * churn_rate))
    churn = np.array([1] * n_pos + [0] * (n - n_pos))
    rng.shuffle(churn)
    tenure_values = np.full(n, tenure, dtype=int) if tenure is not None else rng.integers(0, 73, n)
    monthly = rng.uniform(20, 120, n).round(2)
    data: dict[str, object] = {
        "customerID": [f"C{index:05d}" for index in range(n)],
        "SeniorCitizen": rng.integers(0, 2, n),
        "tenure": tenure_values,
        "MonthlyCharges": monthly,
        "TotalCharges": (tenure_values * monthly).round(2),
        "Churn": churn,
    }
    for column, choices in CATEGORIES.items():
        data[column] = rng.choice(choices, n)
    frame = pd.DataFrame(data)
    return frame.loc[:, RAW_COLUMNS].copy()
