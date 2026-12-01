"""Plain-English phrases for feature levels. Shared with the browser via JSON."""

from __future__ import annotations

from churn_save.config import FEATURE_LABELS

LEVEL_PHRASES: dict[str, dict[str, str]] = {
    "gender": {"Female": "Female", "Male": "Male"},
    "Partner": {"Yes": "Has a partner", "No": "No partner"},
    "Dependents": {"Yes": "Has dependents", "No": "No dependents"},
    "PhoneService": {"Yes": "Has phone service", "No": "No phone service"},
    "MultipleLines": {
        "Yes": "Multiple phone lines",
        "No": "Single phone line",
        "No phone service": "No phone service",
    },
    "InternetService": {
        "DSL": "DSL internet",
        "Fiber optic": "Fiber optic internet",
        "No": "No internet service",
    },
    "OnlineSecurity": {
        "Yes": "Has online security",
        "No": "No online security",
        "No internet service": "No internet service",
    },
    "OnlineBackup": {
        "Yes": "Has online backup",
        "No": "No online backup",
        "No internet service": "No internet service",
    },
    "DeviceProtection": {
        "Yes": "Has device protection",
        "No": "No device protection",
        "No internet service": "No internet service",
    },
    "TechSupport": {
        "Yes": "Has tech support",
        "No": "No tech support",
        "No internet service": "No internet service",
    },
    "StreamingTV": {
        "Yes": "Streams TV",
        "No": "Does not stream TV",
        "No internet service": "No internet service",
    },
    "StreamingMovies": {
        "Yes": "Streams movies",
        "No": "Does not stream movies",
        "No internet service": "No internet service",
    },
    "Contract": {
        "Month-to-month": "Month-to-month contract",
        "One year": "One-year contract",
        "Two year": "Two-year contract",
    },
    "PaperlessBilling": {"Yes": "Paperless billing", "No": "Paper bills"},
    "PaymentMethod": {
        "Electronic check": "Pays by electronic check",
        "Mailed check": "Pays by mailed check",
        "Bank transfer (automatic)": "Automatic bank transfer",
        "Credit card (automatic)": "Automatic credit card",
    },
}


def describe(feature: str, value: object) -> str:
    """Describe one raw feature value. The sign of the contribution lives elsewhere."""
    if feature == "tenure":
        months = int(round(float(value)))
        unit = "month" if months == 1 else "months"
        return f"Tenure: {months} {unit}"
    if feature == "MonthlyCharges":
        return f"Monthly charges: ${float(value):.0f}"
    if feature == "SeniorCitizen":
        return "Senior citizen" if int(value) == 1 else "Not a senior citizen"
    phrase = LEVEL_PHRASES.get(feature, {}).get(str(value))
    if phrase is not None:
        return phrase
    label = FEATURE_LABELS.get(feature, feature)
    return f"{label}: {value}"
