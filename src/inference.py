"""Inference helpers shared by the Streamlit app and future integrations.

Loads the fitted pipelines and metadata once, validates a single customer
record, and returns a churn probability, threshold-based decision, and risk band.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    MODELS_DIR,
    MODEL_METADATA_FILE,
    MONTHLY_CHARGES_COL,
    SENIOR_COL,
    TENURE_COL,
    TOTAL_CHARGES_COL,
)

DEFAULT_MODEL_KEY = "random_forest"


def load_inference_artifacts(
    models_dir: str | Path = MODELS_DIR,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load all fitted model pipelines and the metadata JSON."""
    models_dir = Path(models_dir)
    metadata_path = models_dir / MODEL_METADATA_FILE
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at '{metadata_path}'. Run `python -m src.run_pipeline` first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    models: dict[str, Any] = {}
    for key, info in metadata["models"].items():
        artifact_path = models_dir / info["artifact"]
        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at '{artifact_path}'. Re-run the training pipeline."
            )
        models[key] = joblib.load(artifact_path)
    return models, metadata


def validate_customer_record(
    customer: Mapping[str, Any], metadata: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate and coerce one raw customer record into pipeline-ready values."""
    numeric_features: Sequence[str] = metadata["features"]["numeric"]
    categorical_features: Sequence[str] = metadata["features"]["categorical"]
    required = list(numeric_features) + list(categorical_features)
    missing = [feature for feature in required if feature not in customer]
    if missing:
        raise ValueError(f"Missing customer field(s): {missing}")

    record: dict[str, Any] = {}
    for feature in required:
        value = customer[feature]
        if value is None or (isinstance(value, float) and np.isnan(value)):
            raise ValueError(f"Customer field '{feature}' must not be empty.")
        if feature == SENIOR_COL:
            record[feature] = int(value)
        elif feature == TENURE_COL:
            record[feature] = int(value)
        elif feature in (MONTHLY_CHARGES_COL, TOTAL_CHARGES_COL):
            record[feature] = float(value)
        elif feature in numeric_features:
            record[feature] = float(value)
        else:
            record[feature] = str(value).strip()

    if record[SENIOR_COL] not in (0, 1):
        raise ValueError("SeniorCitizen must be 0 (No) or 1 (Yes).")
    if not 0 <= record[TENURE_COL] <= 120:
        raise ValueError("Tenure must be between 0 and 120 months.")
    if not 0 <= record[MONTHLY_CHARGES_COL] <= 1000:
        raise ValueError("MonthlyCharges must be between 0 and 1,000.")
    if not 0 <= record[TOTAL_CHARGES_COL] <= 200000:
        raise ValueError("TotalCharges must be between 0 and 200,000.")
    return record


def build_customer_frame(
    customer: Mapping[str, Any], metadata: Mapping[str, Any]
) -> pd.DataFrame:
    """Return a one-row DataFrame with the exact feature names seen in training."""
    record = validate_customer_record(customer, metadata)
    feature_order = list(metadata["features"]["numeric"]) + list(metadata["features"]["categorical"])
    return pd.DataFrame([[record[feature] for feature in feature_order]], columns=feature_order)


def assign_risk_band(probability: float, threshold: float) -> tuple[str, str]:
    """Map a probability to a simple, threshold-relative risk band."""
    if probability >= threshold:
        return (
            "High",
            "At or above the model's churn threshold; the customer would be flagged for retention outreach.",
        )
    if probability >= threshold * 0.60:
        return (
            "Moderate",
            "Below the churn threshold but still elevated; proactive engagement may be worthwhile.",
        )
    return ("Low", "Well below the churn threshold; routine engagement is likely sufficient.")


def predict_churn(
    customer: Mapping[str, Any],
    *,
    model_key: str = DEFAULT_MODEL_KEY,
    models: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    models_dir: str | Path = MODELS_DIR,
) -> dict[str, Any]:
    """Predict churn probability and risk band for a single customer record.

    Predictions are statistical estimates from historical patterns, not
    guarantees about any individual customer's behaviour.
    """
    if models is None or metadata is None:
        loaded_models, loaded_metadata = load_inference_artifacts(models_dir)
        models = models if models is not None else loaded_models
        metadata = metadata if metadata is not None else loaded_metadata

    if model_key not in models:
        raise KeyError(f"Unknown model_key '{model_key}'. Available: {sorted(models)}")

    frame = build_customer_frame(customer, metadata)
    model = models[model_key]
    probability = float(model.predict_proba(frame)[:, 1][0])
    threshold = float(metadata["models"][model_key]["threshold"])
    prediction = int(probability >= threshold)
    risk_level, risk_description = assign_risk_band(probability, threshold)

    return {
        "model_key": model_key,
        "model_name": metadata["models"][model_key]["display_name"],
        "churn_probability": probability,
        "threshold": threshold,
        "prediction": prediction,
        "prediction_label": "Likely to churn" if prediction == 1 else "Likely to stay",
        "risk_level": risk_level,
        "risk_description": risk_description,
        "estimated_annual_revenue_at_risk": round(probability * float(frame[MONTHLY_CHARGES_COL].iloc[0]) * 12, 2),
    }
