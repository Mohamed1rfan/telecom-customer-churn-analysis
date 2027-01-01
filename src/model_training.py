"""Train, tune, and persist the churn classification models.

The module builds two fully self-contained scikit-learn pipelines:

* Logistic Regression (L2 regularised, ``class_weight="balanced"``)
* Random Forest (``class_weight`` tuned over balanced variants)

Hyperparameters are selected with 5-fold stratified cross-validation on the
training set only, using ROC-AUC (a threshold-independent ranking metric).
Decision thresholds are then tuned on out-of-fold training predictions to
maximise F1-score, and the held-out test set is never touched during training.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    CV_FOLDS,
    LOGISTIC_MODEL_FILE,
    MODELS_DIR,
    MODEL_METADATA_FILE,
    RANDOM_FOREST_MODEL_FILE,
    RANDOM_STATE,
    TABLES_DIR,
    TEST_SIZE,
    ensure_output_dirs,
)
from src.data_preprocessing import DataBundle, prepare_data  # noqa: E402

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
}
MODEL_ARTIFACTS: dict[str, str] = {
    "logistic_regression": LOGISTIC_MODEL_FILE,
    "random_forest": RANDOM_FOREST_MODEL_FILE,
}

LR_PARAM_GRID: dict[str, list[Any]] = {
    "classifier__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
}

RF_PARAM_DISTRIBUTIONS: dict[str, list[Any]] = {
    "classifier__n_estimators": [300, 500, 700],
    "classifier__max_depth": [None, 8, 12, 16, 20],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4, 8],
    "classifier__max_features": ["sqrt", "log2", 0.3, 0.5],
    "classifier__class_weight": ["balanced", "balanced_subsample"],
}
RF_SEARCH_ITERATIONS = 30
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def build_logistic_regression_pipeline(preprocessor: Any) -> Pipeline:
    """Return an untuned Logistic Regression classification pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    solver="lbfgs",
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_random_forest_pipeline(preprocessor: Any) -> Pipeline:
    """Return an untuned Random Forest classification pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    n_jobs=1,
                ),
            ),
        ]
    )


def _threshold_metrics(
    y_true: pd.Series, probabilities: np.ndarray, threshold: float
) -> dict[str, float]:
    """Compute classification metrics at a given probability threshold."""
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
    }


def select_f1_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
    grid: np.ndarray = THRESHOLD_GRID,
) -> tuple[float, pd.DataFrame]:
    """Choose the probability cut-off that maximises F1 on OOF predictions."""
    rows = []
    for threshold in grid:
        metrics = _threshold_metrics(y_true, probabilities, float(threshold))
        rows.append(metrics)
    table = pd.DataFrame(rows)
    best_row = table.loc[table["f1"].idxmax()]
    return float(best_row["threshold"]), table


def _tune_logistic_regression(
    preprocessor: Any, X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[GridSearchCV, float]:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        estimator=build_logistic_regression_pipeline(preprocessor),
        param_grid=LR_PARAM_GRID,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=False,
    )
    start = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    return search, elapsed


def _tune_random_forest(
    preprocessor: Any, X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[RandomizedSearchCV, float]:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=build_random_forest_pipeline(preprocessor),
        param_distributions=RF_PARAM_DISTRIBUTIONS,
        n_iter=RF_SEARCH_ITERATIONS,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
        random_state=RANDOM_STATE,
        return_train_score=False,
    )
    start = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    return search, elapsed


def _positive_class_probability(probabilities: np.ndarray) -> np.ndarray:
    """Return P(class=1) from a predict_proba array."""
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError("Expected binary predict_proba output with two columns.")
    return probabilities[:, 1]


def _make_estimator_for_oof(model: Pipeline) -> Pipeline:
    """Clone a fitted pipeline and keep Random Forest single-threaded per fold."""
    estimator = clone(model)
    classifier = estimator.named_steps["classifier"]
    # Only tree ensembles need this guard; LogisticRegression no longer uses n_jobs.
    if isinstance(classifier, RandomForestClassifier):
        classifier.set_params(n_jobs=1)
    return estimator


def _json_safe(value: Any) -> Any:
    """Convert NumPy scalars and similar objects into plain JSON types."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def train_models(
    bundle: DataBundle,
    models_dir: str | Path = MODELS_DIR,
) -> dict[str, Any]:
    """Tune, fit, evaluate on out-of-fold predictions, and save both models."""
    ensure_output_dirs()
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train = bundle.X_train, bundle.y_train
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models: dict[str, Pipeline] = {}
    model_metadata: dict[str, dict[str, Any]] = {}
    tuning_rows: list[dict[str, Any]] = []

    print("=" * 72)
    print("MODEL TRAINING AND HYPERPARAMETER TUNING")
    print("=" * 72)
    print(
        f"Training rows: {len(X_train):,} | features before encoding: {X_train.shape[1]} | "
        f"positive class rate: {y_train.mean():.2%}"
    )

    # ------------------------------------------------------------------
    # Logistic Regression
    # ------------------------------------------------------------------
    print("\n[1/2] Logistic Regression: 5-fold CV grid search over C ...")
    preprocessor = _build_preprocessor_from_bundle(bundle)
    lr_search, lr_seconds = _tune_logistic_regression(preprocessor, X_train, y_train)
    lr_model = lr_search.best_estimator_
    models["logistic_regression"] = lr_model

    # ------------------------------------------------------------------
    # Random Forest
    # ------------------------------------------------------------------
    print(f"[2/2] Random Forest: 5-fold CV randomized search ({RF_SEARCH_ITERATIONS} candidates) ...")
    preprocessor = _build_preprocessor_from_bundle(bundle)
    rf_search, rf_seconds = _tune_random_forest(preprocessor, X_train, y_train)
    rf_model = rf_search.best_estimator_
    rf_model.set_params(classifier__n_jobs=-1)
    models["random_forest"] = rf_model

    # ------------------------------------------------------------------
    # Out-of-fold evaluation and threshold selection (training data only)
    # ------------------------------------------------------------------
    searches: dict[str, tuple[Any, float]] = {
        "logistic_regression": (lr_search, lr_seconds),
        "random_forest": (rf_search, rf_seconds),
    }

    for key, model in models.items():
        search, elapsed = searches[key]
        oof_estimator = _make_estimator_for_oof(model)
        oof_probabilities = _positive_class_probability(
            cross_val_predict(
                oof_estimator,
                X_train,
                y_train,
                cv=cv,
                method="predict_proba",
                n_jobs=-1,
            )
        )
        threshold, threshold_table = select_f1_threshold(y_train, oof_probabilities)
        oof_auc = float(roc_auc_score(y_train, oof_probabilities))
        oof_at_threshold = _threshold_metrics(y_train, oof_probabilities, threshold)
        oof_at_default = _threshold_metrics(y_train, oof_probabilities, 0.5)
        classifier = model.named_steps["classifier"]
        preprocessor_fitted = model.named_steps["preprocessor"]
        encoded_feature_names = list(preprocessor_fitted.get_feature_names_out())

        params = _json_safe(search.best_params_)
        cv_results = pd.DataFrame(search.cv_results_)
        best_index = int(search.best_index_)
        metadata = {
            "display_name": MODEL_DISPLAY_NAMES[key],
            "artifact": MODEL_ARTIFACTS[key],
            "threshold": float(threshold),
            "default_threshold": 0.5,
            "best_params": params,
            "cv_roc_auc_mean": float(search.best_score_),
            "cv_roc_auc_std": float(cv_results.loc[best_index, "std_test_score"]),
            "cv_rank": int(cv_results.loc[best_index, "rank_test_score"]),
            "oof_roc_auc": oof_auc,
            "oof_metrics_at_threshold": oof_at_threshold,
            "oof_metrics_at_default_threshold": oof_at_default,
            "search_time_seconds": round(float(elapsed), 2),
            "n_train_rows": int(len(X_train)),
            "n_features_after_preprocessing": len(encoded_feature_names),
            "encoded_feature_names": encoded_feature_names,
            "classifier_class": classifier.__class__.__name__,
        }
        model_metadata[key] = _json_safe(metadata)

        tuning_rows.append(
            {
                "model_key": key,
                "model": MODEL_DISPLAY_NAMES[key],
                "best_params": json.dumps(params, sort_keys=True),
                "cv_roc_auc_mean": round(metadata["cv_roc_auc_mean"], 4),
                "cv_roc_auc_std": round(metadata["cv_roc_auc_std"], 4),
                "oof_roc_auc": round(oof_auc, 4),
                "threshold_f1_optimal": round(threshold, 2),
                "oof_f1_at_threshold": round(oof_at_threshold["f1"], 4),
                "oof_recall_at_threshold": round(oof_at_threshold["recall"], 4),
                "oof_precision_at_threshold": round(oof_at_threshold["precision"], 4),
                "oof_accuracy_at_threshold": round(oof_at_threshold["accuracy"], 4),
                "search_time_seconds": round(float(elapsed), 2),
            }
        )

        print(f"\n  {MODEL_DISPLAY_NAMES[key]}")
        print(f"    Best parameters        : {params}")
        print(
            f"    CV ROC-AUC             : {metadata['cv_roc_auc_mean']:.4f} "
            f"(+/- {metadata['cv_roc_auc_std']:.4f})"
        )
        print(f"    OOF ROC-AUC            : {oof_auc:.4f}")
        print(
            f"    F1-optimal threshold   : {threshold:.2f} | OOF accuracy "
            f"{oof_at_threshold['accuracy']:.4f}, precision {oof_at_threshold['precision']:.4f}, "
            f"recall {oof_at_threshold['recall']:.4f}, F1 {oof_at_threshold['f1']:.4f}"
        )

    # ------------------------------------------------------------------
    # Model selection and persistence
    # ------------------------------------------------------------------
    best_key = max(
        model_metadata, key=lambda key: model_metadata[key]["cv_roc_auc_mean"]
    )
    model_metadata_all = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "positive_class": "Churn = Yes (1)",
        "selection_metric": "Mean 5-fold stratified CV ROC-AUC on the training set",
        "threshold_strategy": (
            "Maximise F1-score on 5-fold out-of-fold training predictions; "
            "the test set is not used for tuning."
        ),
        "features": {
            "numeric": bundle.numeric_features,
            "categorical": bundle.categorical_features,
        },
        "models": model_metadata,
        "best_model": best_key,
        "best_model_display_name": MODEL_DISPLAY_NAMES[best_key],
    }

    for key, model in models.items():
        artifact_path = models_dir / MODEL_ARTIFACTS[key]
        joblib.dump(model, artifact_path, compress=3)

    metadata_path = models_dir / MODEL_METADATA_FILE
    metadata_path.write_text(json.dumps(model_metadata_all, indent=2), encoding="utf-8")

    tuning_table = pd.DataFrame(tuning_rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tuning_table.to_csv(TABLES_DIR / "hyperparameter_tuning.csv", index=False)

    print("\n" + "-" * 72)
    print(
        f"Selected best model by CV ROC-AUC: {MODEL_DISPLAY_NAMES[best_key]} "
        f"({model_metadata[best_key]['cv_roc_auc_mean']:.4f})"
    )
    print(f"Saved model artifacts to: {models_dir}")
    print(f"Saved metadata to       : {metadata_path}")
    print(f"Saved tuning table to   : {TABLES_DIR / 'hyperparameter_tuning.csv'}")

    return {
        "models": models,
        "thresholds": {key: meta["threshold"] for key, meta in model_metadata.items()},
        "metadata": model_metadata_all,
        "metadata_path": metadata_path,
        "tuning_table": tuning_table,
    }


def _build_preprocessor_from_bundle(bundle: DataBundle) -> Any:
    """Create a fresh, unfitted preprocessor that matches the data split."""
    from src.data_preprocessing import ChurnDataPreprocessor

    processor = ChurnDataPreprocessor()
    return processor.build_preprocessor(
        numeric_features=bundle.numeric_features,
        categorical_features=bundle.categorical_features,
    )


def main() -> None:
    bundle = prepare_data()
    train_models(bundle)


if __name__ == "__main__":
    main()
