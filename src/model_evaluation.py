"""Evaluate trained churn models on the held-out test set.

Outputs
-------
* reports/metrics/model_comparison.csv / .json / .md
* reports/metrics/classification_report_<model>.txt
* reports/metrics/test_predictions.csv
* reports/metrics/feature_importance_*.csv
* reports/metrics/evaluation_summary.json
* reports/metrics/threshold_sensitivity_test.csv
* reports/figures/13_... through 21_... evaluation charts

All metrics are computed from actual predictions on the untouched 20% test set
created with ``random_state=42``. No test observation is used for fitting,
feature selection, hyperparameter tuning, or threshold selection.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    COLORS,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    MODEL_METADATA_FILE,
    RANDOM_STATE,
    TEST_SIZE,
    ensure_output_dirs,
)
from src.data_preprocessing import DataBundle, prepare_data  # noqa: E402
from src.exploratory_data_analysis import finish_figure, save_figure  # noqa: E402

MODEL_ORDER = ["logistic_regression", "random_forest"]
MODEL_COLORS = {
    "logistic_regression": COLORS["retained"],
    "random_forest": COLORS["churned"],
}
IMPORTANCE_COLUMNS = [
    "rf_impurity_importance",
    "lr_total_abs_coefficient",
    "permutation_importance_roc_auc",
]
RANK_COLUMNS = ["rf_rank", "lr_rank", "permutation_rank"]
PERMUTATION_REPEATS = 20


def _json_safe(value: Any) -> Any:
    """Recursively convert NumPy values into JSON-serialisable Python types."""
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


def load_model_artifacts(
    models_dir: str | Path = MODELS_DIR,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load saved pipelines and metadata; raise an actionable error if absent."""
    models_dir = Path(models_dir)
    metadata_path = models_dir / MODEL_METADATA_FILE
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at '{metadata_path}'. "
            "Run `python -m src.model_training` (or `python -m src.run_pipeline`) first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    models: dict[str, Any] = {}
    for key in MODEL_ORDER:
        artifact_path = models_dir / metadata["models"][key]["artifact"]
        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at '{artifact_path}'. "
                "Re-run `python -m src.model_training`."
            )
        models[key] = joblib.load(artifact_path)
    return models, metadata


def _encoded_display_name(encoded_name: str) -> str:
    """Strip the ColumnTransformer prefix (``num__`` / ``cat__``)."""
    return encoded_name.split("__", 1)[-1]


def _raw_feature_names(
    encoded_names: list[str],
    categorical_features: list[str],
    numeric_features: list[str],
) -> list[str]:
    """Map every encoded column back to its original raw feature name."""
    categorical_set = set(categorical_features)
    numeric_set = set(numeric_features)
    raw_names: list[str] = []
    for encoded in encoded_names:
        prefix, body = encoded.split("__", 1) if "__" in encoded else ("", encoded)
        if prefix == "num" or body in numeric_set:
            raw_names.append(body)
        elif prefix == "cat" or body not in numeric_set:
            # OneHotEncoder names are f"{column}_{category}". Match the longest
            # column name so underscores inside column names are handled safely.
            candidates = [
                column
                for column in categorical_set
                if body == column or body.startswith(f"{column}_")
            ]
            raw_names.append(max(candidates, key=len) if candidates else body.split("_", 1)[0])
        else:
            raw_names.append(body)
    return raw_names


def _metric_row(
    y_true: pd.Series, probabilities: np.ndarray, threshold: float
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Compute all reported metrics, predictions, and the confusion matrix."""
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    metrics: dict[str, Any] = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "specificity": float(specificity),
        "balanced_accuracy": float((recall_score(y_true, predictions) + specificity) / 2),
        "predicted_churn_rate": float(predictions.mean()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return metrics, predictions, confusion_matrix(y_true, predictions, labels=[0, 1])


def _plot_confusion_matrix(
    cm: np.ndarray,
    *,
    model_name: str,
    threshold: float,
    recall: float,
    output_path: Path,
) -> None:
    """Save an annotated confusion-matrix heatmap."""
    tn, fp, fn, tp = cm.ravel()
    annot = np.array(
        [
            [f"TN\n{tn:,}", f"FP\n{fp:,}"],
            [f"FN\n{fn:,}", f"TP\n{tp:,}"],
        ],
        dtype=object,
    )
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        linewidths=2,
        linecolor="white",
        cbar_kws={"label": "Number of customers"},
        annot_kws={"fontsize": 13, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_xticklabels(["Predicted: Retained", "Predicted: Churned"])
    ax.set_yticklabels(["Actual: Retained", "Actual: Churned"], rotation=0, va="center")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    insight = (
        f"Catches {tp:,} of {tp + fn:,} churners (recall {recall:.1%}); "
        f"{fp:,} of {tn + fp:,} retained customers are flagged (false positive rate "
        f"{fp / (tn + fp):.1%})."
    )
    finish_figure(
        fig,
        f"Confusion Matrix - {model_name} (threshold = {threshold:.2f})",
        insight,
        wrap_width=105,
    )
    save_figure(fig, output_path)


def _plot_roc_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    model_metrics: dict[str, dict[str, Any]],
    metadata: dict[str, Any],
    output_path: Path,
) -> None:
    """Save the overlaid ROC curves with operating points marked."""
    fig, ax = plt.subplots(figsize=(9.2, 6.9))
    for key in MODEL_ORDER:
        fpr, tpr, _ = curves[key]
        name = metadata["models"][key]["display_name"]
        auc_value = model_metrics[key]["roc_auc"]
        color = MODEL_COLORS[key]
        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2.4,
            label=f"{name} (AUC = {auc_value:.3f})",
        )
        tn, fp, fn, tp = (
            model_metrics[key]["tn"],
            model_metrics[key]["fp"],
            model_metrics[key]["fn"],
            model_metrics[key]["tp"],
        )
        ax.scatter(
            fp / (fp + tn),
            tp / (tp + fn),
            s=80,
            color=color,
            edgecolor="white",
            linewidth=1.4,
            zorder=5,
        )
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color=COLORS["neutral"],
        linewidth=1.5,
        label="No-skill classifier (AUC = 0.500)",
    )
    handles, labels = ax.get_legend_handles_labels()
    handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="white",
            markeredgecolor=COLORS["text"],
            markersize=9,
            label="Operating point at selected threshold",
        )
    )
    labels.append("Operating point at selected threshold")
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity / recall)")
    ax.legend(handles=handles, labels=labels, loc="lower right", frameon=True, title="Model")
    best_key = metadata["best_model"]
    best_name = metadata["models"][best_key]["display_name"]
    insight = (
        f"Both models rank churn risk well above chance; {best_name} has the higher AUC "
        f"({model_metrics[best_key]['roc_auc']:.3f}), so it separates churners from retained "
        "customers best across all thresholds."
    )
    finish_figure(fig, "ROC Curves - Test Set Performance", insight, wrap_width=110)
    save_figure(fig, output_path)


def _plot_model_comparison(
    comparison: pd.DataFrame,
    metadata: dict[str, Any],
    output_path: Path,
) -> None:
    """Grouped bar chart comparing the five headline metrics."""
    metric_columns = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    x = np.arange(len(metric_columns))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11.2, 5.9))
    for offset, key in zip((-width / 2, width / 2), MODEL_ORDER):
        row = comparison.loc[comparison["model_key"] == key].iloc[0]
        values = [row[column] for column in metric_columns]
        name = row["model"]
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            color=MODEL_COLORS[key],
            edgecolor="white",
            label=name,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                color=COLORS["text"],
            )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Evaluation metric")
    ax.set_ylabel("Score (0-1)")
    ax.grid(axis="x", visible=False)
    ax.legend(title="Model", loc="upper right", ncol=2, frameon=True)

    best_key = metadata["best_model"]
    best_name = metadata["models"][best_key]["display_name"]
    best_row = comparison.loc[comparison["model_key"] == best_key].iloc[0]
    best_f1_row = comparison.loc[comparison["f1_score"].idxmax()]
    best_recall_row = comparison.loc[comparison["recall"].idxmax()]
    if best_f1_row["model_key"] == best_recall_row["model_key"]:
        leader_text = (
            f"{best_f1_row['model']} leads on both F1 ({best_f1_row['f1_score']:.3f}) "
            f"and recall ({best_f1_row['recall']:.3f})"
        )
    else:
        leader_text = (
            f"{best_f1_row['model']} leads on F1 ({best_f1_row['f1_score']:.3f}), while "
            f"{best_recall_row['model']} leads on recall ({best_recall_row['recall']:.3f})"
        )
    insight = (
        f"{leader_text}. The CV-selected best model is {best_name}: accuracy "
        f"{best_row['accuracy']:.3f}, ROC-AUC {best_row['roc_auc']:.3f} at threshold "
        f"{best_row['threshold']:.2f}."
    )
    finish_figure(fig, "Model Comparison on the Held-Out Test Set", insight, wrap_width=140)
    save_figure(fig, output_path)


def _compute_feature_importance(
    models: dict[str, Any],
    metadata: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    metrics_dir: Path,
    figures_dir: Path,
) -> dict[str, Any]:
    """Compute RF impurity, LR coefficients, permutation importance, and consensus."""
    rf_model = models["random_forest"]
    lr_model = models["logistic_regression"]
    rf_preprocessor = rf_model.named_steps["preprocessor"]
    lr_preprocessor = lr_model.named_steps["preprocessor"]

    rf_encoded = list(rf_preprocessor.get_feature_names_out())
    lr_encoded = list(lr_preprocessor.get_feature_names_out())
    categorical = metadata["features"]["categorical"]
    numeric = metadata["features"]["numeric"]

    rf_raw = _raw_feature_names(rf_encoded, categorical, numeric)
    lr_raw = _raw_feature_names(lr_encoded, categorical, numeric)

    # 1. Random Forest impurity-based importance (training data).
    rf_values = np.asarray(rf_model.named_steps["classifier"].feature_importances_, dtype=float)
    rf_df = pd.DataFrame(
        {
            "feature": [_encoded_display_name(name) for name in rf_encoded],
            "raw_feature": rf_raw,
            "importance": rf_values,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)
    rf_df.insert(0, "rank", np.arange(1, len(rf_df) + 1))
    rf_df.to_csv(metrics_dir / "feature_importance_random_forest.csv", index=False)

    # 2. Logistic Regression coefficients (standardised numeric, reference-coded dummies).
    lr_values = np.asarray(lr_model.named_steps["classifier"].coef_[0], dtype=float)
    lr_df = pd.DataFrame(
        {
            "feature": [_encoded_display_name(name) for name in lr_encoded],
            "raw_feature": lr_raw,
            "coefficient": lr_values,
            "odds_ratio": np.exp(lr_values),
            "abs_coefficient": np.abs(lr_values),
            "direction": np.where(lr_values >= 0, "Increases churn odds", "Decreases churn odds"),
        }
    ).sort_values("abs_coefficient", ascending=False, ignore_index=True)
    lr_df.insert(0, "rank", np.arange(1, len(lr_df) + 1))
    lr_df.to_csv(metrics_dir / "logistic_regression_coefficients.csv", index=False)

    # 3. Permutation importance on the test set using the Random Forest pipeline.
    permutation = permutation_importance(
        rf_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "raw_feature": list(X_test.columns),
            "importance_mean": permutation.importances_mean,
            "importance_std": permutation.importances_std,
        }
    ).sort_values("importance_mean", ascending=False, ignore_index=True)
    perm_df.insert(0, "rank", np.arange(1, len(perm_df) + 1))
    perm_df.to_csv(metrics_dir / "feature_importance_permutation.csv", index=False)

    # 4. Consensus table at raw-feature level (robust to encoding differences).
    rf_group = (
        rf_df.groupby("raw_feature")["importance"].sum().rename("rf_impurity_importance")
    )
    lr_group = (
        lr_df.groupby("raw_feature")["abs_coefficient"]
        .sum()
        .rename("lr_total_abs_coefficient")
    )
    perm_group = (
        perm_df.set_index("raw_feature")[["importance_mean", "importance_std"]]
        .rename(
            columns={
                "importance_mean": "permutation_importance_roc_auc",
                "importance_std": "permutation_importance_std",
            }
        )
    )
    consensus = pd.concat([rf_group, lr_group, perm_group], axis=1).fillna(0.0)
    consensus["rf_rank"] = (
        consensus["rf_impurity_importance"].rank(ascending=False, method="min").astype(int)
    )
    consensus["lr_rank"] = (
        consensus["lr_total_abs_coefficient"].rank(ascending=False, method="min").astype(int)
    )
    consensus["permutation_rank"] = (
        consensus["permutation_importance_roc_auc"]
        .rank(ascending=False, method="min")
        .astype(int)
    )
    consensus["average_rank"] = consensus[RANK_COLUMNS].mean(axis=1)
    consensus = consensus.reset_index().sort_values(
        ["average_rank", "rf_impurity_importance", "raw_feature"],
        ascending=[True, False, True],
        ignore_index=True,
    )
    consensus.insert(0, "consensus_rank", np.arange(1, len(consensus) + 1))
    consensus.to_csv(metrics_dir / "feature_importance_consensus.csv", index=False)

    # ------------------------------------------------------------------
    # Importance charts
    # ------------------------------------------------------------------
    # 13. Random Forest impurity importance.
    top_rf = rf_df.nlargest(15, "importance").sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(10.2, 6.4))
    bars = ax.barh(top_rf["feature"], top_rf["importance"], color=COLORS["retained"], height=0.66)
    max_imp = float(rf_df["importance"].max()) if len(rf_df) else 1.0
    for bar, value in zip(bars, top_rf["importance"]):
        ax.text(
            bar.get_width() + max_imp * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            ha="left",
            fontsize=9,
            color=COLORS["text"],
        )
    ax.set_xlim(0, max_imp * 1.16)
    ax.set_xlabel("Mean decrease in impurity (normalised importance)")
    ax.set_ylabel("Encoded feature")
    ax.grid(axis="y", visible=False)
    ax.legend(
        handles=[Patch(facecolor=COLORS["retained"], label="Impurity-based importance")],
        title="Measure",
        loc="lower right",
        frameon=True,
    )
    top_rf_names = [str(item) for item in rf_df.head(3)["feature"]]
    insight = (
        f"Top three encoded features: {top_rf_names[0]}, {top_rf_names[1]}, {top_rf_names[2]}. "
        "Impurity importance describes how the trained forest splits, not a causal effect."
    )
    finish_figure(
        fig,
        "Random Forest Feature Importance (Impurity-Based, Top 15)",
        insight,
        wrap_width=112,
        insight_prefix="Interpretation",
    )
    save_figure(fig, figures_dir / "13_feature_importance_random_forest.png")

    # 14. Logistic Regression coefficients.
    top_lr = lr_df.nlargest(15, "abs_coefficient").sort_values("abs_coefficient", ascending=True)
    bar_colors = [
        COLORS["churned"] if value > 0 else COLORS["retained"] for value in top_lr["coefficient"]
    ]
    fig, ax = plt.subplots(figsize=(10.2, 6.4))
    bars = ax.barh(top_lr["feature"], top_lr["coefficient"], color=bar_colors, height=0.66)
    ax.axvline(0, color=COLORS["text"], linewidth=0.9)
    span = float(lr_df["abs_coefficient"].max()) if len(lr_df) else 1.0
    for bar, value in zip(bars, top_lr["coefficient"]):
        offset = span * 0.03
        if value >= 0:
            ax.text(value + offset, bar.get_y() + bar.get_height() / 2, f"{value:+.2f}", va="center", ha="left", fontsize=8.8)
        else:
            ax.text(value - offset, bar.get_y() + bar.get_height() / 2, f"{value:+.2f}", va="center", ha="right", fontsize=8.8)
    x_min = float(top_lr["coefficient"].min())
    x_max = float(top_lr["coefficient"].max())
    left_limit = x_min - span * 0.32 if x_min < 0 else -span * 0.08
    right_limit = x_max + span * 0.32 if x_max > 0 else span * 0.08
    ax.set_xlim(left_limit, right_limit)
    ax.set_xlabel("Coefficient (log-odds; positive = higher churn odds)")
    ax.set_ylabel("Encoded feature")
    ax.grid(axis="y", visible=False)
    ax.legend(
        handles=[
            Patch(facecolor=COLORS["churned"], label="Increases churn odds"),
            Patch(facecolor=COLORS["retained"], label="Decreases churn odds"),
        ],
        title="Direction",
        loc="lower right",
        frameon=True,
    )
    top_positive = str(lr_df.loc[lr_df["coefficient"].idxmax(), "feature"])
    top_negative = str(lr_df.loc[lr_df["coefficient"].idxmin(), "feature"])
    insight = (
        f"Largest positive association: {top_positive} ({lr_df['coefficient'].max():+.2f}); "
        f"largest negative: {top_negative} ({lr_df['coefficient'].min():+.2f}). Numeric features "
        "are standardised; dummies are relative to their dropped reference category."
    )
    finish_figure(
        fig,
        "Logistic Regression Coefficients (Top 15 by Absolute Magnitude)",
        insight,
        wrap_width=118,
        insight_prefix="Interpretation",
    )
    save_figure(fig, figures_dir / "14_feature_importance_logistic_regression.png")

    # 15. Permutation importance.
    top_perm = perm_df.nlargest(12, "importance_mean").sort_values(
        "importance_mean", ascending=True
    )
    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    ax.barh(
        top_perm["raw_feature"],
        top_perm["importance_mean"],
        xerr=top_perm["importance_std"],
        color=COLORS["accent"],
        height=0.62,
        capsize=3,
        error_kw={"ecolor": COLORS["text"], "elinewidth": 1.0},
    )
    max_perm = float(perm_df["importance_mean"].max()) if len(perm_df) else 1.0
    ax.set_xlim(min(0.0, float(top_perm["importance_mean"].min()) * 1.2), max_perm * 1.2)
    ax.axvline(0, color=COLORS["text"], linewidth=0.9)
    ax.set_xlabel("Mean decrease in ROC-AUC when the feature is shuffled")
    ax.set_ylabel("Raw feature")
    ax.grid(axis="y", visible=False)
    ax.legend(
        handles=[
            Patch(
                facecolor=COLORS["accent"],
                label=f"Permutation importance (mean +/- 1 SD, {PERMUTATION_REPEATS} repeats)",
            )
        ],
        title="Measure",
        loc="lower right",
        frameon=True,
    )
    top_perm_names = [str(item) for item in perm_df.head(3)["raw_feature"]]
    insight = (
        f"Shuffling {top_perm_names[0]}, {top_perm_names[1]}, or {top_perm_names[2]} reduces "
        "test ROC-AUC the most, confirming they carry the strongest predictive signal."
    )
    finish_figure(
        fig,
        "Permutation Importance - Random Forest (Test Set, ROC-AUC)",
        insight,
        wrap_width=112,
        insight_prefix="Interpretation",
    )
    save_figure(fig, figures_dir / "15_feature_importance_permutation.png")

    # 16. Consensus importance across methods (normalised within method).
    top_consensus = consensus.head(10).sort_values("consensus_rank", ascending=False).copy()
    normalised = top_consensus[IMPORTANCE_COLUMNS].copy()
    for column in IMPORTANCE_COLUMNS:
        column_max = float(consensus[column].max())
        normalised[column] = normalised[column] / column_max if column_max > 0 else 0.0
    y = np.arange(len(top_consensus))
    height = 0.26
    fig, ax = plt.subplots(figsize=(10.4, 6.5))
    ax.barh(
        y - height,
        normalised["rf_impurity_importance"],
        height=height,
        color=COLORS["retained"],
        label="Random Forest impurity (grouped)",
    )
    ax.barh(
        y,
        normalised["lr_total_abs_coefficient"],
        height=height,
        color=COLORS["accent"],
        label="Logistic Regression |coefficient| (grouped)",
    )
    ax.barh(
        y + height,
        normalised["permutation_importance_roc_auc"],
        height=height,
        color=COLORS["churned"],
        label="Permutation ROC-AUC drop",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(top_consensus["raw_feature"].astype(str))
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Normalised importance (0-1 within each method)")
    ax.set_ylabel("Raw feature (top 10 by average rank)")
    ax.grid(axis="y", visible=False)
    ax.legend(title="Importance method", loc="lower right", frameon=True)
    top3 = consensus.head(3)
    top3_text = ", ".join(
        f"{row.raw_feature} (avg rank {row.average_rank:.1f})"
        for row in top3.itertuples(index=False)
    )
    insight = (
        f"Top three raw features by average rank across methods: {top3_text}. "
        "Scores are normalised within each method so different scales can be compared."
    )
    finish_figure(
        fig,
        "Consensus Feature Importance Across Three Methods (Top 10)",
        insight,
        wrap_width=118,
        insight_prefix="Interpretation",
    )
    save_figure(fig, figures_dir / "16_consensus_feature_importance.png")

    return {
        "rf_importance": rf_df,
        "lr_coefficients": lr_df,
        "permutation_importance": perm_df,
        "consensus": consensus,
        "rf_encoded_names": rf_encoded,
        "lr_encoded_names": lr_encoded,
    }


def _threshold_sensitivity(
    y_test: pd.Series,
    probabilities: dict[str, np.ndarray],
    metadata: dict[str, Any],
    metrics_dir: Path,
    figures_dir: Path,
) -> pd.DataFrame:
    """Describe test metrics across thresholds (diagnostic only, never for tuning)."""
    grid = np.round(np.arange(0.10, 0.901, 0.02), 2)
    rows: list[dict[str, Any]] = []
    for key in MODEL_ORDER:
        for threshold in grid:
            metrics, _, _ = _metric_row(y_test, probabilities[key], float(threshold))
            rows.append(
                {
                    "model_key": key,
                    "model": metadata["models"][key]["display_name"],
                    "threshold": float(threshold),
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1_score": metrics["f1_score"],
                    "predicted_churn_rate": metrics["predicted_churn_rate"],
                }
            )
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(metrics_dir / "threshold_sensitivity_test.csv", index=False)

    best_key = metadata["best_model"]
    best_name = metadata["models"][best_key]["display_name"]
    best_threshold = float(metadata["models"][best_key]["threshold"])
    subset = sensitivity.loc[sensitivity["model_key"] == best_key]
    fig, ax = plt.subplots(figsize=(10.4, 6.0))
    line_specs = [
        ("accuracy", "Accuracy", COLORS["retained"]),
        ("precision", "Precision", COLORS["accent"]),
        ("recall", "Recall", COLORS["churned"]),
        ("f1_score", "F1-score", "#B07D2B"),
    ]
    for column, label, color in line_specs:
        ax.plot(
            subset["threshold"],
            subset[column],
            color=color,
            linewidth=2.2,
            marker="o",
            markersize=3.6,
            label=label,
        )
    ax.axvline(
        best_threshold,
        color=COLORS["text"],
        linestyle="--",
        linewidth=1.4,
        label=f"Selected OOF-F1 threshold = {best_threshold:.2f}",
    )
    ax.set_xlim(0.1, 0.9)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Probability threshold for predicting churn")
    ax.set_ylabel("Test-set score")
    ax.legend(title="Metric / reference", loc="lower left", frameon=True)
    insight = (
        "Moving the threshold trades recall for precision; the selected cut-off was chosen on "
        "training OOF predictions only, and this test-set view is descriptive, not used for tuning."
    )
    finish_figure(
        fig,
        f"Decision-Threshold Sensitivity - {best_name} (Test Set)",
        insight,
        wrap_width=120,
        insight_prefix="How to read",
    )
    save_figure(fig, figures_dir / f"21_threshold_sensitivity_{best_key}.png")
    return sensitivity


def _write_model_comparison_markdown(
    comparison: pd.DataFrame, path: Path, test_rows: int, metadata: dict[str, Any]
) -> None:
    """Write a compact Markdown comparison table with the best value in bold."""
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    best_values = {metric: comparison[metric].max() for metric in metrics}
    lines = [
        "| Model | Threshold | Accuracy | Precision | Recall | F1-score | ROC-AUC | CV ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in comparison.iterrows():
        cells = []
        for metric in metrics:
            value = row[metric]
            text = f"{value:.4f}"
            if np.isclose(value, best_values[metric]):
                text = f"**{text}**"
            cells.append(text)
        lines.append(
            f"| {row['model']} | {row['threshold']:.2f} | "
            + " | ".join(cells)
            + f" | {row['cv_roc_auc']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"*Test set: {test_rows:,} customers (20% stratified hold-out, random_state="
            f"{metadata['random_state']}). Bold marks the higher value for each metric. "
            "Thresholds were selected on out-of-fold training predictions; the test set was "
            "not used for tuning.*",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_models(
    bundle: DataBundle | None = None,
    models_dir: str | Path = MODELS_DIR,
    figures_dir: str | Path = FIGURES_DIR,
    metrics_dir: str | Path = METRICS_DIR,
) -> dict[str, Any]:
    """Evaluate saved models on the test split and write all reports/figures."""
    ensure_output_dirs()
    metrics_dir = Path(metrics_dir)
    figures_dir = Path(figures_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if bundle is None:
        bundle = prepare_data()
    models, metadata = load_model_artifacts(models_dir)
    X_test, y_test = bundle.X_test, bundle.y_test
    if len(y_test) == 0:
        raise ValueError("The test set is empty; check the preprocessing split.")

    # Safety check: metadata must correspond to the same random seed/split.
    if metadata.get("random_state") != RANDOM_STATE or not np.isclose(
        metadata.get("test_size", TEST_SIZE), TEST_SIZE
    ):
        raise ValueError(
            "Model metadata does not match the project's configured split. Re-train the models."
        )

    print("=" * 72)
    print("MODEL EVALUATION ON HELD-OUT TEST SET")
    print("=" * 72)
    print(
        f"Test rows: {len(y_test):,} | actual churners: {int(y_test.sum()):,} "
        f"({y_test.mean():.2%}) | retained: {int((1 - y_test).sum()):,}"
    )

    model_rows: list[dict[str, Any]] = []
    model_metrics: dict[str, dict[str, Any]] = {}
    probabilities: dict[str, np.ndarray] = {}
    predictions: dict[str, np.ndarray] = {}
    curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    figures_written: list[str] = []

    for key in MODEL_ORDER:
        model = models[key]
        display_name = metadata["models"][key]["display_name"]
        threshold = float(metadata["models"][key]["threshold"])
        proba = model.predict_proba(X_test)[:, 1]
        metrics, pred, cm = _metric_row(y_test, proba, threshold)
        probabilities[key] = proba
        predictions[key] = pred
        model_metrics[key] = metrics

        fpr, tpr, roc_thresholds = roc_curve(y_test, proba)
        curves[key] = (fpr, tpr, roc_thresholds)

        # Classification report text.
        report_text = classification_report(
            y_test,
            pred,
            labels=[0, 1],
            target_names=["Retained (No)", "Churned (Yes)"],
            digits=4,
            zero_division=0,
        )
        report_path = metrics_dir / f"classification_report_{key}.txt"
        report_path.write_text(
            f"Classification Report - {display_name}\n"
            f"Threshold: {threshold:.2f} | Test rows: {len(y_test):,} | Random state: {RANDOM_STATE}\n\n"
            f"{report_text}",
            encoding="utf-8",
        )

        # Confusion matrix figure.
        figure_index = 17 if key == "logistic_regression" else 18
        cm_path = figures_dir / f"{figure_index}_confusion_matrix_{key}.png"
        _plot_confusion_matrix(
            cm,
            model_name=display_name,
            threshold=threshold,
            recall=metrics["recall"],
            output_path=cm_path,
        )
        figures_written.append(str(cm_path.relative_to(figures_dir.parent.parent)))

        model_rows.append(
            {
                "model_key": key,
                "model": display_name,
                "threshold": threshold,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "roc_auc": metrics["roc_auc"],
                "specificity": metrics["specificity"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "predicted_churn_rate": metrics["predicted_churn_rate"],
                "tn": metrics["tn"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "tp": metrics["tp"],
                "cv_roc_auc": float(metadata["models"][key]["cv_roc_auc_mean"]),
                "oof_roc_auc": float(metadata["models"][key]["oof_roc_auc"]),
                "oof_f1_at_threshold": float(metadata["models"][key]["oof_metrics_at_threshold"]["f1"]),
            }
        )
        print(f"\n{display_name} (threshold = {threshold:.2f})")
        print(
            f"  Accuracy {metrics['accuracy']:.4f} | Precision {metrics['precision']:.4f} | "
            f"Recall {metrics['recall']:.4f} | F1 {metrics['f1_score']:.4f} | "
            f"ROC-AUC {metrics['roc_auc']:.4f}"
        )
        print(
            f"  Confusion matrix: TN={metrics['tn']} FP={metrics['fp']} "
            f"FN={metrics['fn']} TP={metrics['tp']}"
        )

    comparison = pd.DataFrame(model_rows)
    comparison.to_csv(metrics_dir / "model_comparison.csv", index=False)
    (metrics_dir / "model_comparison.json").write_text(
        json.dumps(_json_safe(comparison.to_dict(orient="records")), indent=2),
        encoding="utf-8",
    )
    _write_model_comparison_markdown(
        comparison, metrics_dir / "model_comparison.md", len(y_test), metadata
    )

    # Test predictions for reproducibility / further analysis.
    predictions_frame = pd.DataFrame(
        {"test_row_index": X_test.index.astype(int), "actual_churn": y_test.astype(int).values}
    )
    for key in MODEL_ORDER:
        slug = key
        predictions_frame[f"{slug}_probability"] = probabilities[key].round(6)
        predictions_frame[f"{slug}_prediction"] = predictions[key].astype(int)
    predictions_frame.to_csv(metrics_dir / "test_predictions.csv", index=False)

    # ROC curves and model comparison figures.
    roc_path = figures_dir / "19_roc_curves.png"
    _plot_roc_curves(curves, model_metrics, metadata, roc_path)
    figures_written.append(str(roc_path.relative_to(figures_dir.parent.parent)))

    comparison_path = figures_dir / "20_model_comparison.png"
    _plot_model_comparison(comparison, metadata, comparison_path)
    figures_written.append(str(comparison_path.relative_to(figures_dir.parent.parent)))

    # Feature importance.
    importance = _compute_feature_importance(
        models, metadata, X_test, y_test, metrics_dir, figures_dir
    )
    for filename in (
        "13_feature_importance_random_forest.png",
        "14_feature_importance_logistic_regression.png",
        "15_feature_importance_permutation.png",
        "16_consensus_feature_importance.png",
    ):
        figures_written.append(str((figures_dir / filename).relative_to(figures_dir.parent.parent)))

    consensus = importance["consensus"]
    top3 = consensus.head(3).copy()
    top3_records = [
        {
            "rank": int(row.consensus_rank),
            "feature": str(row.raw_feature),
            "average_rank": round(float(row.average_rank), 2),
            "rf_rank": int(row.rf_rank),
            "lr_rank": int(row.lr_rank),
            "permutation_rank": int(row.permutation_rank),
            "rf_impurity_importance_grouped": round(float(row.rf_impurity_importance), 4),
            "lr_total_abs_coefficient_grouped": round(float(row.lr_total_abs_coefficient), 4),
            "permutation_importance_roc_auc": round(float(row.permutation_importance_roc_auc), 4),
        }
        for row in top3.itertuples(index=False)
    ]

    # Threshold sensitivity (descriptive test-set analysis only).
    sensitivity = _threshold_sensitivity(
        y_test, probabilities, metadata, metrics_dir, figures_dir
    )
    best_key = metadata["best_model"]
    sensitivity_path = figures_dir / f"21_threshold_sensitivity_{best_key}.png"
    figures_written.append(str(sensitivity_path.relative_to(figures_dir.parent.parent)))

    lr_df = importance["lr_coefficients"]
    top_positive = [
        {"feature": str(row.feature), "coefficient": round(float(row.coefficient), 4)}
        for row in lr_df.sort_values("coefficient", ascending=False).head(5).itertuples(index=False)
    ]
    top_negative = [
        {"feature": str(row.feature), "coefficient": round(float(row.coefficient), 4)}
        for row in lr_df.sort_values("coefficient", ascending=True).head(5).itertuples(index=False)
    ]

    summary = {
        "best_model_key": best_key,
        "best_model_name": metadata["best_model_display_name"],
        "random_state": RANDOM_STATE,
        "threshold_strategy": metadata["threshold_strategy"],
        "test_set": {
            "rows": int(len(y_test)),
            "actual_churners": int(y_test.sum()),
            "actual_retained": int((1 - y_test).sum()),
            "churn_rate_pct": round(float(y_test.mean() * 100), 3),
        },
        "models": {
            key: {
                "display_name": metadata["models"][key]["display_name"],
                "threshold": float(metadata["models"][key]["threshold"]),
                "test_metrics": model_metrics[key],
                "cv_roc_auc_mean": float(metadata["models"][key]["cv_roc_auc_mean"]),
                "oof_roc_auc": float(metadata["models"][key]["oof_roc_auc"]),
                "best_params": metadata["models"][key]["best_params"],
            }
            for key in MODEL_ORDER
        },
        "top_3_predictors": top3_records,
        "top_positive_lr_drivers": top_positive,
        "top_negative_lr_drivers": top_negative,
        "consensus_top_10": [
            {
                "consensus_rank": int(row.consensus_rank),
                "raw_feature": str(row.raw_feature),
                "average_rank": round(float(row.average_rank), 2),
                "rf_rank": int(row.rf_rank),
                "lr_rank": int(row.lr_rank),
                "permutation_rank": int(row.permutation_rank),
                "rf_impurity_importance": round(float(row.rf_impurity_importance), 4),
                "lr_total_abs_coefficient": round(float(row.lr_total_abs_coefficient), 4),
                "permutation_importance_roc_auc": round(float(row.permutation_importance_roc_auc), 4),
            }
            for row in consensus.head(10).itertuples(index=False)
        ],
        "figures": figures_written,
        "files": {
            "model_comparison_csv": "reports/metrics/model_comparison.csv",
            "model_comparison_markdown": "reports/metrics/model_comparison.md",
            "classification_report_logistic_regression": "reports/metrics/classification_report_logistic_regression.txt",
            "classification_report_random_forest": "reports/metrics/classification_report_random_forest.txt",
            "test_predictions": "reports/metrics/test_predictions.csv",
            "feature_importance_consensus": "reports/metrics/feature_importance_consensus.csv",
            "feature_importance_random_forest": "reports/metrics/feature_importance_random_forest.csv",
            "logistic_regression_coefficients": "reports/metrics/logistic_regression_coefficients.csv",
            "feature_importance_permutation": "reports/metrics/feature_importance_permutation.csv",
            "threshold_sensitivity": "reports/metrics/threshold_sensitivity_test.csv",
        },
    }
    summary = _json_safe(summary)
    (metrics_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n" + "-" * 72)
    print("Top 3 churn predictors (consensus across RF, LR, permutation):")
    for item in top3_records:
        print(
            f"  {item['rank']}. {item['feature']} (average rank {item['average_rank']:.2f}; "
            f"RF rank {item['rf_rank']}, LR rank {item['lr_rank']}, "
            f"permutation rank {item['permutation_rank']})"
        )
    print(f"\nEvaluation charts saved to: {figures_dir}")
    print(f"Evaluation reports saved to: {metrics_dir}")

    return {
        "model_comparison": comparison,
        "model_metrics": model_metrics,
        "feature_importance": importance,
        "consensus": consensus,
        "top_3_predictors": top3,
        "threshold_sensitivity": sensitivity,
        "summary": summary,
    }


def main() -> None:
    bundle = prepare_data()
    evaluate_models(bundle=bundle)


if __name__ == "__main__":
    main()
