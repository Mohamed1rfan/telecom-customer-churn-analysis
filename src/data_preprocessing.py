"""Data loading, validation, cleaning, and feature preparation.

The module contains reusable functions plus a ``ChurnDataPreprocessor`` class
that turns the raw IBM Telco Customer Churn CSV into stratified train/test
splits. Preprocessing that learns from data (imputation, scaling, one-hot
encoding) is deliberately *not* fitted here; it lives inside scikit-learn
pipelines so it is fitted only on training data or training folds.
"""

from __future__ import annotations

import io
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Allow ``python src/data_preprocessing.py`` as well as ``python -m src...``.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    CATEGORICAL_OVERRIDES,
    ID_COL,
    MONTHLY_CHARGES_COL,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COL,
    TENURE_COL,
    TEST_SIZE,
    TOTAL_CHARGES_COL,
)


class DataValidationError(ValueError):
    """Raised when the input dataset does not meet the expected schema."""


@dataclass
class DataBundle:
    """Container holding the cleaned data, model-ready splits, and metadata."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    clean_df: pd.DataFrame
    numeric_features: list[str]
    categorical_features: list[str]
    profile: dict[str, Any]
    cleaning_report: dict[str, Any]

    @property
    def train_size(self) -> int:
        return len(self.X_train)

    @property
    def test_size(self) -> int:
        return len(self.X_test)


def load_raw_data(data_path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV from disk and fail with an actionable error if missing."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Download it with "
            "`python -m src.download_data` or follow data/README.md."
        )
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - defensive file handling
        raise DataValidationError(f"Could not read CSV file '{path}': {exc}") from exc
    if df.empty:
        raise DataValidationError(f"Dataset at '{path}' is empty.")
    return df


class ChurnDataPreprocessor:
    """Clean the telco dataset and create leakage-safe train/test splits.

    Parameters
    ----------
    data_path:
        Location of the raw CSV. Defaults to ``data/telco_customer_churn.csv``.
    target_col, id_col:
        Names of the target and identifier columns.
    test_size, random_state:
        Stratified train/test split configuration.
    categorical_overrides:
        Numeric-looking columns that should be treated as categorical.
    """

    def __init__(
        self,
        data_path: str | Path = RAW_DATA_PATH,
        target_col: str = TARGET_COL,
        id_col: str = ID_COL,
        test_size: float = TEST_SIZE,
        random_state: int = RANDOM_STATE,
        categorical_overrides: Sequence[str] = CATEGORICAL_OVERRIDES,
    ) -> None:
        self.data_path = Path(data_path)
        self.target_col = target_col
        self.id_col = id_col
        self.test_size = test_size
        self.random_state = random_state
        self.categorical_overrides = tuple(categorical_overrides)
        self.numeric_features: list[str] = []
        self.categorical_features: list[str] = []
        self.cleaning_report_: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Profiling and validation
    # ------------------------------------------------------------------
    def validate_schema(self, df: pd.DataFrame, stage: str = "raw") -> None:
        """Check required columns and target labels are present."""
        required = [
            self.target_col,
            TENURE_COL,
            MONTHLY_CHARGES_COL,
            TOTAL_CHARGES_COL,
        ]
        missing = [column for column in required if column not in df.columns]
        if missing:
            raise DataValidationError(
                f"[{stage}] Missing required column(s): {missing}. "
                "Check that the IBM Telco Customer Churn dataset is being used."
            )

    def profile_data(self, df: pd.DataFrame) -> dict[str, Any]:
        """Return a serialisable profile of the raw dataset."""
        self.validate_schema(df, stage="raw")

        info_buffer = io.StringIO()
        df.info(buf=info_buffer)

        target_counts = (
            df[self.target_col].value_counts(dropna=False).rename_axis("Churn").to_dict()
        )
        target_counts = {str(key): int(value) for key, value in target_counts.items()}
        missing_by_column = {
            str(column): int(count)
            for column, count in df.isna().sum().items()
            if count > 0
        }

        duplicate_ids: int | None = None
        if self.id_col in df.columns:
            duplicate_ids = int(df[self.id_col].duplicated().sum())

        profile: dict[str, Any] = {
            "source_path": str(self.data_path),
            "n_rows": int(df.shape[0]),
            "n_columns": int(df.shape[1]),
            "columns": list(df.columns),
            "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
            "info_text": info_buffer.getvalue(),
            "missing_by_column": missing_by_column,
            "total_missing_cells": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "duplicate_customer_ids": duplicate_ids,
            "target_distribution": target_counts,
            "churn_rate": float(
                (df[self.target_col].astype(str).str.strip() == POSITIVE_LABEL).mean()
            ),
            "numeric_summary": df.describe().to_dict(),
        }
        return profile

    # ------------------------------------------------------------------
    # Cleaning
    # ------------------------------------------------------------------
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply deterministic cleaning steps and return a cleaned copy.

        Steps
        -----
        1. Strip surrounding whitespace from text columns.
        2. Convert ``TotalCharges`` to numeric (non-numeric values -> NaN).
        3. Fill missing ``TotalCharges`` with 0 for customers with ``tenure == 0``
           (new customers have not been billed yet). Any other missing values are
           deliberately left for the in-pipeline imputer so they cannot leak
           information from the test set.
        4. Drop exact duplicate rows.
        5. Drop the identifier column, which has no generalisable predictive value.
        6. Validate that the target contains only ``Yes`` / ``No``.
        """
        self.validate_schema(df, stage="raw")
        cleaned = df.copy()
        initial_shape = cleaned.shape

        # 1. Whitespace normalisation for text columns.
        text_columns = cleaned.select_dtypes(include=["object", "string"]).columns
        for column in text_columns:
            cleaned[column] = cleaned[column].str.strip()

        # 2. TotalCharges -> numeric.
        total_charges_numeric = pd.to_numeric(
            cleaned[TOTAL_CHARGES_COL], errors="coerce"
        )
        missing_total_charges_before = int(total_charges_numeric.isna().sum())
        cleaned[TOTAL_CHARGES_COL] = total_charges_numeric.astype(float)

        non_positive_tenure = cleaned[TENURE_COL] <= 0
        zero_fill_mask = cleaned[TOTAL_CHARGES_COL].isna() & non_positive_tenure
        zero_filled_count = int(zero_fill_mask.sum())
        cleaned.loc[zero_fill_mask, TOTAL_CHARGES_COL] = 0.0

        # Any other missing TotalCharges values remain NaN for pipeline imputation.
        remaining_total_charges_missing = int(cleaned[TOTAL_CHARGES_COL].isna().sum())

        # 3. Duplicate removal (exact duplicate rows only).
        duplicate_rows = int(cleaned.duplicated().sum())
        if duplicate_rows > 0:
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        else:
            cleaned = cleaned.reset_index(drop=True)

        # 4. Target validation and normalisation (Yes/No -> title case).
        if cleaned[self.target_col].isna().any():
            raise DataValidationError("Target column contains missing values.")
        cleaned[self.target_col] = cleaned[self.target_col].astype(str).str.strip().str.capitalize()
        invalid_labels = set(cleaned[self.target_col].unique()) - {POSITIVE_LABEL, NEGATIVE_LABEL}
        if invalid_labels:
            raise DataValidationError(
                f"Unexpected target labels: {sorted(invalid_labels)}. Expected "
                f"'{POSITIVE_LABEL}'/'{NEGATIVE_LABEL}'."
            )

        # 5. Drop identifier column.
        dropped_columns: list[str] = []
        if self.id_col in cleaned.columns:
            cleaned = cleaned.drop(columns=[self.id_col])
            dropped_columns.append(self.id_col)

        # 6. Basic numeric sanity checks (do not remove genuine extreme values).
        for column in (TENURE_COL, MONTHLY_CHARGES_COL, TOTAL_CHARGES_COL):
            if (cleaned[column].dropna() < 0).any():
                raise DataValidationError(f"Negative values found in '{column}'.")

        self.cleaning_report_ = {
            "initial_shape": [int(initial_shape[0]), int(initial_shape[1])],
            "final_shape": [int(cleaned.shape[0]), int(cleaned.shape[1])],
            "duplicate_rows_detected": duplicate_rows,
            "duplicate_rows_removed": duplicate_rows,
            "total_charges_missing_before": missing_total_charges_before,
            "total_charges_zero_filled_at_zero_tenure": zero_filled_count,
            "total_charges_remaining_missing_for_pipeline": remaining_total_charges_missing,
            "remaining_missing_by_column": {
                str(column): int(count)
                for column, count in cleaned.isna().sum().items()
                if count > 0
            },
            "remaining_missing_cells": int(cleaned.isna().sum().sum()),
            "dropped_columns": dropped_columns,
            "target_values": {
                str(label): int(count)
                for label, count in cleaned[self.target_col].value_counts().items()
            },
        }
        return cleaned

    def identify_feature_types(
        self, clean_df: pd.DataFrame
    ) -> tuple[list[str], list[str]]:
        """Infer numeric and categorical feature lists from the cleaned data."""
        if self.target_col not in clean_df.columns:
            raise DataValidationError(
                f"Target column '{self.target_col}' is missing from the cleaned data."
            )
        features = clean_df.drop(columns=[self.target_col])
        overrides = [c for c in self.categorical_overrides if c in features.columns]

        numeric = [
            column
            for column in features.select_dtypes(include=[np.number]).columns
            if column not in overrides
        ]
        categorical = [column for column in features.columns if column not in numeric]

        if not numeric or not categorical:
            raise DataValidationError(
                "Expected both numeric and categorical features after cleaning."
            )
        self.numeric_features = numeric
        self.categorical_features = categorical
        return numeric, categorical

    # ------------------------------------------------------------------
    # Target encoding and splitting
    # ------------------------------------------------------------------
    def encode_target(self, y: pd.Series) -> pd.Series:
        """Map ``No`` -> 0 and ``Yes`` -> 1 with validation."""
        values = pd.Series(y, index=y.index).astype(str).str.strip().str.capitalize()
        unknown = set(values.unique()) - {NEGATIVE_LABEL, POSITIVE_LABEL}
        if unknown:
            raise DataValidationError(f"Unexpected target labels: {sorted(unknown)}")
        encoded = values.map({NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1}).astype(int)
        encoded.name = self.target_col
        return encoded

    def split_data(
        self, clean_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Create a stratified train/test split and return X/y objects."""
        features = clean_df.drop(columns=[self.target_col])
        target = self.encode_target(clean_df[self.target_col])

        X_train, X_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=target,
        )
        return X_train, X_test, y_train, y_test

    # ------------------------------------------------------------------
    # Leakage-safe preprocessing pipeline
    # ------------------------------------------------------------------
    def build_preprocessor(
        self,
        numeric_features: Sequence[str] | None = None,
        categorical_features: Sequence[str] | None = None,
    ) -> ColumnTransformer:
        """Build the unfitted preprocessing transformer.

        Numeric features: median imputation + standardisation.
        Categorical features: most-frequent imputation + one-hot encoding
        (first category dropped to avoid the dummy-variable trap and to give
        logistic-regression coefficients a clear reference group).
        """
        numeric = list(numeric_features if numeric_features is not None else self.numeric_features)
        categorical = list(
            categorical_features if categorical_features is not None else self.categorical_features
        )
        if not numeric or not categorical:
            raise DataValidationError(
                "Numeric and categorical feature lists must be populated before "
                "building the preprocessor."
            )

        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        drop="first",
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )
        return ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric),
                ("cat", categorical_transformer, categorical),
            ],
            remainder="drop",
        )

    # ------------------------------------------------------------------
    # End-to-end preparation
    # ------------------------------------------------------------------
    def prepare(self, data_path: str | Path | None = None) -> DataBundle:
        """Load, profile, clean, encode, and split the dataset."""
        path = Path(data_path) if data_path is not None else self.data_path
        self.data_path = path
        raw_df = load_raw_data(path)
        profile = self.profile_data(raw_df)
        clean_df = self.clean_data(raw_df)
        numeric, categorical = self.identify_feature_types(clean_df)
        X_train, X_test, y_train, y_test = self.split_data(clean_df)

        return DataBundle(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            clean_df=clean_df,
            numeric_features=numeric,
            categorical_features=categorical,
            profile=profile,
            cleaning_report=self.cleaning_report_,
        )


def prepare_data(
    data_path: str | Path = RAW_DATA_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DataBundle:
    """Convenience wrapper returning a fully prepared ``DataBundle``."""
    preprocessor = ChurnDataPreprocessor(
        data_path=data_path, test_size=test_size, random_state=random_state
    )
    return preprocessor.prepare()


def main() -> None:
    """Print a concise summary of the prepared dataset when run as a script."""
    bundle = prepare_data()
    profile, report = bundle.profile, bundle.cleaning_report

    print("=" * 72)
    print("TELCO CUSTOMER CHURN - DATA PREPARATION SUMMARY")
    print("=" * 72)
    print(f"Raw dataset shape         : {profile['n_rows']:,} rows x {profile['n_columns']} columns")
    print(f"Raw duplicate rows        : {profile['duplicate_rows']}")
    print(f"Raw missing cells         : {profile['total_missing_cells']}")
    print(f"Target distribution (raw) : {profile['target_distribution']}")
    print(f"Churn rate (raw)          : {profile['churn_rate']:.2%}")
    print("-" * 72)
    print(f"TotalCharges coerced to 0 for new customers : {report['total_charges_zero_filled_at_zero_tenure']}")
    print(f"Remaining missing cells after cleaning      : {report['remaining_missing_cells']}")
    print(f"Dropped columns                             : {report['dropped_columns']}")
    print(f"Clean dataset shape                         : {report['final_shape']}")
    print(f"Numeric features ({len(bundle.numeric_features)})   : {bundle.numeric_features}")
    print(f"Categorical features ({len(bundle.categorical_features)}) : {bundle.categorical_features}")
    print("-" * 72)
    print(f"Train shape : {bundle.X_train.shape} | churn rate: {bundle.y_train.mean():.2%}")
    print(f"Test shape  : {bundle.X_test.shape}  | churn rate: {bundle.y_test.mean():.2%}")
    print("Data preparation completed successfully.")


if __name__ == "__main__":
    main()
