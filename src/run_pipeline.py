"""Run the complete churn analytics pipeline end-to-end.

Steps
-----
1. Download/verify the raw dataset if it is missing.
2. Load, profile, clean, and split the data.
3. Generate EDA figures and summary tables.
4. Tune and train Logistic Regression and Random Forest pipelines.
5. Evaluate both on the untouched test set and compute feature importance.
6. Write a reproducibility manifest with versions, hashes, and runtime.

Usage
-----
    python -m src.run_pipeline
    python src/run_pipeline.py
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    EXPECTED_DATA_SHA256,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    REPORTS_DIR,
    TABLES_DIR,
    TEST_SIZE,
    ensure_output_dirs,
)
from src.data_preprocessing import prepare_data  # noqa: E402
from src.download_data import download_dataset  # noqa: E402
from src.exploratory_data_analysis import run_eda  # noqa: E402
from src.model_evaluation import evaluate_models  # noqa: E402
from src.model_training import train_models  # noqa: E402

TRACKED_PACKAGES = [
    "numpy",
    "pandas",
    "matplotlib",
    "seaborn",
    "scikit-learn",
    "joblib",
    "streamlit",
    "nbformat",
    "nbclient",
    "ipykernel",
]


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    from src.config import PROJECT_ROOT

    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def run_pipeline() -> dict[str, Any]:
    """Execute every pipeline stage and return the run manifest."""
    start = time.perf_counter()
    ensure_output_dirs()

    print("=" * 72)
    print("TELECOM CUSTOMER CHURN - END-TO-END PIPELINE")
    print("=" * 72)
    print("[1/6] Verifying dataset ...")
    if not RAW_DATA_PATH.exists():
        download_dataset(RAW_DATA_PATH)
    data_hash = _sha256_file(RAW_DATA_PATH)
    if data_hash != EXPECTED_DATA_SHA256:
        print(
            "WARNING: dataset checksum differs from the verified IBM file. "
            "Results may not be comparable to the README."
        )

    print("[2/6] Loading, cleaning, and splitting data ...")
    bundle = prepare_data()

    print("[3/6] Running exploratory data analysis ...")
    eda_stats = run_eda(bundle.clean_df)

    print("[4/6] Training and tuning models ...")
    training = train_models(bundle)

    print("[5/6] Evaluating models on the held-out test set ...")
    evaluation = evaluate_models(bundle=bundle)

    print("[6/6] Writing reproducibility manifest ...")
    elapsed = time.perf_counter() - start
    summary = evaluation["summary"]
    best_key = summary["best_model_key"]
    best_metrics = summary["models"][best_key]["test_metrics"]

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(elapsed, 2),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": _package_versions(),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "dataset": {
            "path": _relative(RAW_DATA_PATH),
            "sha256": data_hash,
            "expected_sha256": EXPECTED_DATA_SHA256,
            "matches_expected_hash": data_hash == EXPECTED_DATA_SHA256,
            "rows": eda_stats["overall"]["customers"],
            "churn_rate_pct": eda_stats["overall"]["churn_rate_pct"],
        },
        "split": {
            "train_rows": bundle.train_size,
            "test_rows": bundle.test_size,
            "train_churn_rate_pct": round(float(bundle.y_train.mean() * 100), 3),
            "test_churn_rate_pct": round(float(bundle.y_test.mean() * 100), 3),
        },
        "best_model_key": best_key,
        "best_model_name": summary["best_model_name"],
        "best_model_test_metrics": {
            "accuracy": round(best_metrics["accuracy"], 4),
            "precision": round(best_metrics["precision"], 4),
            "recall": round(best_metrics["recall"], 4),
            "f1_score": round(best_metrics["f1_score"], 4),
            "roc_auc": round(best_metrics["roc_auc"], 4),
            "threshold": best_metrics["threshold"],
        },
        "top_3_predictors": [item["feature"] for item in summary["top_3_predictors"]],
        "artifacts": {
            "figures_dir": _relative(FIGURES_DIR),
            "metrics_dir": _relative(METRICS_DIR),
            "tables_dir": _relative(TABLES_DIR),
            "models_dir": _relative(MODELS_DIR),
            "reports_dir": _relative(REPORTS_DIR),
        },
        "commands": {
            "full_pipeline": "python -m src.run_pipeline",
            "notebook": "jupyter notebook notebooks/customer_churn_analysis.ipynb",
            "dashboard": "streamlit run app/streamlit_app.py",
        },
    }
    (METRICS_DIR / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print("-" * 72)
    print("PIPELINE COMPLETE")
    print(
        f"Best model: {summary['best_model_name']} | "
        f"accuracy={best_metrics['accuracy']:.4f} | precision={best_metrics['precision']:.4f} | "
        f"recall={best_metrics['recall']:.4f} | F1={best_metrics['f1_score']:.4f} | "
        f"ROC-AUC={best_metrics['roc_auc']:.4f}"
    )
    print("Top 3 predictors: " + ", ".join(item["feature"] for item in summary["top_3_predictors"]))
    print(f"Total runtime: {elapsed:.1f} seconds")
    print(f"Manifest: {METRICS_DIR / 'run_manifest.json'}")
    return manifest


if __name__ == "__main__":
    run_pipeline()
