"""Central configuration for the telecom customer churn project.

All scripts, the notebook, and the Streamlit app import paths and constants
from this module so the project can be relocated without code changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# Paths (relative to the repository root, resolved from this file)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"
FIGURES_DIR: Final[Path] = REPORTS_DIR / "figures"
METRICS_DIR: Final[Path] = REPORTS_DIR / "metrics"
TABLES_DIR: Final[Path] = REPORTS_DIR / "tables"

RAW_DATA_PATH: Final[Path] = DATA_DIR / "telco_customer_churn.csv"

# ---------------------------------------------------------------------------
# Dataset and modelling constants
# ---------------------------------------------------------------------------
RANDOM_STATE: Final[int] = 42
TEST_SIZE: Final[float] = 0.2
CV_FOLDS: Final[int] = 5

TARGET_COL: Final[str] = "Churn"
ID_COL: Final[str] = "customerID"
TENURE_COL: Final[str] = "tenure"
MONTHLY_CHARGES_COL: Final[str] = "MonthlyCharges"
TOTAL_CHARGES_COL: Final[str] = "TotalCharges"
SENIOR_COL: Final[str] = "SeniorCitizen"

POSITIVE_LABEL: Final[str] = "Yes"
NEGATIVE_LABEL: Final[str] = "No"

# SeniorCitizen is stored as 0/1 but is conceptually a categorical attribute.
CATEGORICAL_OVERRIDES: Final[tuple[str, ...]] = (SENIOR_COL,)

# Model artifact file names
LOGISTIC_MODEL_FILE: Final[str] = "logistic_regression.joblib"
RANDOM_FOREST_MODEL_FILE: Final[str] = "random_forest.joblib"
MODEL_METADATA_FILE: Final[str] = "model_metadata.json"

# ---------------------------------------------------------------------------
# Dataset source (IBM Telco Customer Churn sample dataset)
# ---------------------------------------------------------------------------
DATA_URL: Final[str] = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATA_SOURCE_PAGE: Final[str] = (
    "https://github.com/IBM/telco-customer-churn-on-icp4d"
)
EXPECTED_DATA_SHA256: Final[str] = (
    "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
)
EXPECTED_ROW_COUNT: Final[int] = 7043

# ---------------------------------------------------------------------------
# Visual identity (used consistently across EDA, evaluation, and dashboard)
# ---------------------------------------------------------------------------
COLORS: Final[dict[str, str]] = {
    "retained": "#1F4E79",   # deep blue
    "churned": "#E07A5F",    # warm coral
    "accent": "#3D8361",     # green
    "neutral": "#8D99AE",    # slate grey
    "text": "#1F2937",
    "grid": "#D9DEE7",
    "background": "#FFFFFF",
}
CHURN_PALETTE: Final[dict[str, str]] = {
    NEGATIVE_LABEL: COLORS["retained"],
    POSITIVE_LABEL: COLORS["churned"],
}

# Chart output configuration
FIGURE_DPI: Final[int] = 160


def ensure_output_dirs() -> None:
    """Create output directories if they do not already exist."""
    for directory in (DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, METRICS_DIR, TABLES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
