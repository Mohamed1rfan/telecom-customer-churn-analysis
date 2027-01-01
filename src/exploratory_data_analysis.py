"""Exploratory data analysis and reusable chart builders.

Running this module creates the EDA figures in ``reports/figures/`` and the
supporting summary tables in ``reports/tables/``. Chart builder functions
return Matplotlib figures so the Streamlit app can reuse them on filtered data.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # Headless, deterministic rendering for scripts and CI.

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    CHURN_PALETTE,
    COLORS,
    FIGURE_DPI,
    FIGURES_DIR,
    MONTHLY_CHARGES_COL,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    SENIOR_COL,
    TABLES_DIR,
    TARGET_COL,
    TENURE_COL,
    TOTAL_CHARGES_COL,
)

CHURN_ORDER = [NEGATIVE_LABEL, POSITIVE_LABEL]
MONTHLY_BAND_BINS = [0, 35, 65, 95, np.inf]
MONTHLY_BAND_LABELS = ["Under $35", "$35-$64.99", "$65-$94.99", "$95+"]

sns.set_theme(
    context="notebook",
    style="whitegrid",
    font_scale=1.0,
    rc={
        "axes.edgecolor": "#B8C0CC",
        "axes.labelcolor": COLORS["text"],
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "xtick.color": COLORS["text"],
        "ytick.color": COLORS["text"],
        "text.color": COLORS["text"],
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.7,
    },
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def finish_figure(
    fig: plt.Figure,
    title: str,
    insight: str,
    *,
    wrap_width: int = 150,
    insight_prefix: str = "Business insight",
) -> plt.Figure:
    """Add a consistent title and a business-insight footer, then lay out."""
    fig.suptitle(
        title,
        x=0.01,
        y=0.985,
        ha="left",
        va="top",
        fontsize=15.5,
        fontweight="bold",
        color=COLORS["text"],
    )
    footer = textwrap.fill(f"{insight_prefix}: {insight}", width=wrap_width)
    lines = footer.count("\n") + 1
    bottom = 0.075 + 0.045 * (lines - 1)
    fig.text(
        0.01,
        0.015,
        footer,
        ha="left",
        va="bottom",
        fontsize=9.6,
        color="#374151",
    )
    fig.tight_layout(rect=(0, bottom, 1, 0.945))
    return fig


def _prepare_churn_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise the minimal columns required for EDA."""
    required = [TARGET_COL, SENIOR_COL, TENURE_COL, MONTHLY_CHARGES_COL, TOTAL_CHARGES_COL]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"EDA requires columns {required}; missing: {missing}")

    data = df.copy()
    data[TARGET_COL] = data[TARGET_COL].astype(str).str.strip().str.capitalize()
    invalid = set(data[TARGET_COL].unique()) - set(CHURN_ORDER)
    if invalid:
        raise ValueError(f"Unexpected churn labels: {sorted(invalid)}")
    return data


def make_tenure_band(series: pd.Series) -> pd.Series:
    """Create readable, data-driven 12-month tenure bands (first band 0-12)."""
    numeric = pd.to_numeric(series, errors="coerce")
    upper = max(12, int(np.ceil(numeric.max() / 12.0) * 12))
    edges = [-1] + list(range(12, upper, 12)) + [upper]
    labels: list[str] = []
    start = 0
    for edge in edges[1:]:
        labels.append(f"{start}-{edge} mo")
        start = edge + 1
    return pd.cut(numeric, bins=edges, labels=labels)


def make_quantile_band(
    series: pd.Series, q: int = 5, prefix: str = "$"
) -> tuple[pd.Series, list[str]]:
    """Create quantile bands with human-readable currency range labels."""
    binned, edges = pd.qcut(series, q=q, retbins=True, duplicates="drop")
    n_bins = len(edges) - 1
    labels: list[str] = []
    for index in range(n_bins):
        low = int(np.floor(edges[0])) if index == 0 else int(np.floor(edges[index])) + 1
        high = int(np.floor(edges[index + 1]))
        if index == n_bins - 1:
            high = int(np.ceil(edges[-1]))
        labels.append(f"{prefix}{low:,}-{prefix}{high:,}")
    binned = binned.cat.rename_categories(labels)
    return binned, labels


def _segment_stats(
    data: pd.DataFrame, column: str, order: Sequence[str]
) -> tuple[pd.DataFrame, pd.Series, float]:
    """Return counts (No/Yes), churn rate in %, and overall churn rate in %."""
    subset = data[[column, TARGET_COL]].dropna()
    counts = (
        pd.crosstab(subset[column], subset[TARGET_COL])
        .reindex(columns=CHURN_ORDER, fill_value=0)
        .reindex(order, fill_value=0)
    )
    totals = counts.sum(axis=1)
    rates = (counts[POSITIVE_LABEL] / totals.replace(0, np.nan) * 100).fillna(0.0)
    overall_rate = float((subset[TARGET_COL] == POSITIVE_LABEL).mean() * 100)
    return counts, rates, overall_rate


def _rates_for_table(
    data: pd.DataFrame, column: str, order: Sequence[str]
) -> dict[str, dict[str, float | int]]:
    counts, rates, _ = _segment_stats(data, column, order)
    output: dict[str, dict[str, float | int]] = {}
    for segment in order:
        total = int(counts.loc[segment].sum())
        churned = int(counts.loc[segment, POSITIVE_LABEL])
        output[str(segment)] = {
            "customers": total,
            "churned": churned,
            "retained": int(counts.loc[segment, NEGATIVE_LABEL]),
            "churn_rate_pct": round(float(rates.loc[segment]), 2),
        }
    return output


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------
def plot_churn_distribution(
    df: pd.DataFrame, *, title: str = "Overall Customer Churn Distribution"
) -> plt.Figure:
    """Bar chart of overall retained vs churned customers."""
    data = _prepare_churn_frame(df)
    counts = data[TARGET_COL].value_counts().reindex(CHURN_ORDER, fill_value=0)
    total = int(counts.sum())
    percentages = counts / total * 100 if total else counts * 0.0
    colors = [CHURN_PALETTE[label] for label in CHURN_ORDER]

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    bars = ax.bar(
        ["Retained (No)", "Churned (Yes)"],
        counts.values,
        color=colors,
        width=0.56,
        edgecolor="white",
        linewidth=1.2,
    )
    for bar, count, percentage in zip(bars, counts.values, percentages.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{int(count):,}\n({percentage:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=COLORS["text"],
        )
    ax.set_ylim(0, max(counts.max() * 1.24, 1))
    ax.set_xlabel("Churn status")
    ax.set_ylabel("Number of customers")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x", visible=False)
    handles = [
        Patch(facecolor=CHURN_PALETTE[NEGATIVE_LABEL], label="Retained (No)"),
        Patch(facecolor=CHURN_PALETTE[POSITIVE_LABEL], label="Churned (Yes)"),
    ]
    ax.legend(handles=handles, title="Customer status", loc="upper right", frameon=True)
    insight = (
        f"{int(counts[POSITIVE_LABEL]):,} of {total:,} customers churned "
        f"({percentages[POSITIVE_LABEL]:.1f}%), while {int(counts[NEGATIVE_LABEL]):,} "
        f"({percentages[NEGATIVE_LABEL]:.1f}%) were retained."
    )
    return finish_figure(fig, title, insight, wrap_width=125)


def plot_churn_by_category(
    df: pd.DataFrame,
    column: str,
    *,
    title: str,
    category_axis_label: str,
    order: Sequence[Any] | None = None,
    figsize: tuple[float, float] = (13.2, 5.6),
) -> plt.Figure:
    """Two-panel view of customer counts and churn rate by a categorical field.

    If ``order`` is omitted, categories are sorted by churn rate (highest first)
    so the riskiest segments are easiest to read.
    """
    data = _prepare_churn_frame(df)
    subset = data[[column, TARGET_COL]].dropna()
    if subset.empty:
        raise ValueError(f"No data available for column '{column}'.")

    counts = pd.crosstab(subset[column], subset[TARGET_COL]).reindex(
        columns=CHURN_ORDER, fill_value=0
    )
    totals = counts.sum(axis=1)
    rates = counts[POSITIVE_LABEL] / totals.replace(0, np.nan) * 100
    rates = rates.fillna(0.0)

    if order is None:
        ordered = list(rates.sort_values(ascending=False).index)
    else:
        ordered = [category for category in order if category in counts.index]
        ordered += [category for category in counts.index if category not in ordered]

    counts = counts.reindex(ordered, fill_value=0)
    rates = rates.reindex(ordered, fill_value=0.0)
    overall_rate = float((subset[TARGET_COL] == POSITIVE_LABEL).mean() * 100)

    positions = np.arange(len(ordered))
    height = 0.36
    fig, (ax_count, ax_rate) = plt.subplots(
        1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.12, 1.0]}
    )

    # Left panel: volume by churn status.
    retained_bars = ax_count.barh(
        positions - height / 2,
        counts[NEGATIVE_LABEL].values,
        height=height,
        color=COLORS["retained"],
        edgecolor="white",
        label="Retained",
    )
    churned_bars = ax_count.barh(
        positions + height / 2,
        counts[POSITIVE_LABEL].values,
        height=height,
        color=COLORS["churned"],
        edgecolor="white",
        label="Churned",
    )
    max_count = max(int(counts.values.max()), 1)
    for bars in (retained_bars, churned_bars):
        for bar in bars:
            width = bar.get_width()
            if width > 0:
                ax_count.text(
                    width + max_count * 0.012,
                    bar.get_y() + bar.get_height() / 2,
                    f"{int(width):,}",
                    va="center",
                    ha="left",
                    fontsize=8.8,
                    color=COLORS["text"],
                )
    ax_count.set_yticks(positions)
    ax_count.set_yticklabels([str(item) for item in ordered])
    ax_count.invert_yaxis()
    ax_count.set_xlim(0, max_count * 1.36)
    ax_count.set_xlabel("Number of customers")
    ax_count.set_ylabel(category_axis_label)
    ax_count.set_title("Customer counts by churn status", loc="left")
    ax_count.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax_count.grid(axis="y", visible=False)
    ax_count.legend(title="Churn", loc="lower right", frameon=True)

    # Right panel: churn rate with overall reference line.
    rate_bars = ax_rate.barh(
        positions,
        rates.values,
        height=0.58,
        color=COLORS["churned"],
        edgecolor="white",
        label="Segment churn rate",
    )
    max_rate = float(rates.max()) if len(rates) else 0.0
    x_upper = max(max_rate * 1.38, overall_rate * 1.40, 10.0)
    for bar, rate in zip(rate_bars, rates.values):
        ax_rate.text(
            bar.get_width() + x_upper * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{rate:.1f}%",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=COLORS["text"],
        )
    ax_rate.axvline(
        overall_rate,
        color=COLORS["retained"],
        linestyle="--",
        linewidth=1.8,
        label=f"Overall churn rate ({overall_rate:.1f}%)",
    )
    ax_rate.set_yticks(positions)
    ax_rate.set_yticklabels([str(item) for item in ordered])
    ax_rate.invert_yaxis()
    ax_rate.set_xlim(0, x_upper)
    ax_rate.set_xlabel("Churn rate (%)")
    ax_rate.set_ylabel(category_axis_label)
    ax_rate.set_title("Churn rate by segment", loc="left")
    ax_rate.grid(axis="y", visible=False)
    rate_handles = [
        Patch(facecolor=COLORS["churned"], label="Segment churn rate"),
        plt.Line2D(
            [0],
            [0],
            color=COLORS["retained"],
            linestyle="--",
            linewidth=1.8,
            label=f"Overall churn rate ({overall_rate:.1f}%)",
        ),
    ]
    # When the chart is ordered from low to high churn rate (top row low), the
    # top-right corner is empty; otherwise the bottom-right corner is safer.
    rate_legend_loc = "upper right" if rates.iloc[0] < overall_rate else "lower right"
    ax_rate.legend(handles=rate_handles, loc=rate_legend_loc, frameon=True)

    highest_segment = str(rates.idxmax())
    lowest_segment = str(rates.idxmin())
    insight = (
        f"{highest_segment} has the highest churn rate ({rates.max():.1f}%) and "
        f"{lowest_segment} the lowest ({rates.min():.1f}%); overall is {overall_rate:.1f}%."
    )
    return finish_figure(fig, title, insight, wrap_width=150)


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Pearson correlation heatmap for numeric fields and the churn flag."""
    data = _prepare_churn_frame(df)
    numeric = data.select_dtypes(include=[np.number]).copy()
    churn_column = "Churn (Yes=1)"
    numeric[churn_column] = (data[TARGET_COL] == POSITIVE_LABEL).astype(int)
    corr = numeric.corr(method="pearson")

    fig, ax = plt.subplots(figsize=(9.2, 6.9))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=1.0,
        linecolor="white",
        annot_kws={"fontsize": 10.5},
        cbar_kws={"label": "Pearson correlation coefficient", "shrink": 0.82},
        ax=ax,
    )
    ax.set_xlabel("Feature")
    ax.set_ylabel("Feature")
    ax.tick_params(axis="x", rotation=25)
    ax.tick_params(axis="y", rotation=0)
    corr_with_churn = corr[churn_column].drop(churn_column)
    most_negative = str(corr_with_churn.idxmin())
    most_positive = str(corr_with_churn.idxmax())
    insight = (
        f"Churn is most negatively correlated with {most_negative} "
        f"({corr_with_churn.min():.2f}) and most positively with {most_positive} "
        f"({corr_with_churn.max():.2f}); these are associations, not causal effects."
    )
    return finish_figure(
        fig, "Correlation Heatmap of Numeric Features and Churn", insight, wrap_width=130
    )


def plot_tenure_distribution(df: pd.DataFrame) -> plt.Figure:
    """Histogram of customer tenure with summary reference lines."""
    data = _prepare_churn_frame(df)
    tenure = pd.to_numeric(data[TENURE_COL], errors="coerce").dropna()
    churned_tenure = pd.to_numeric(
        data.loc[data[TARGET_COL] == POSITIVE_LABEL, TENURE_COL], errors="coerce"
    ).dropna()
    retained_tenure = pd.to_numeric(
        data.loc[data[TARGET_COL] == NEGATIVE_LABEL, TENURE_COL], errors="coerce"
    ).dropna()

    max_tenure = int(np.ceil(tenure.max() / 12.0) * 12)
    bins = np.arange(0, max_tenure + 4, 3)

    fig, ax = plt.subplots(figsize=(10.2, 5.9))
    sns.histplot(
        tenure,
        bins=bins,
        color=COLORS["retained"],
        edgecolor="white",
        alpha=0.88,
        ax=ax,
    )
    mean_value, median_value = float(tenure.mean()), float(tenure.median())
    mean_line = ax.axvline(
        mean_value,
        color=COLORS["accent"],
        linestyle="--",
        linewidth=1.9,
        label=f"Mean tenure: {mean_value:.1f} months",
    )
    median_line = ax.axvline(
        median_value,
        color=COLORS["churned"],
        linestyle="-",
        linewidth=2.3,
        label=f"Median tenure: {median_value:.0f} months",
    )
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Number of customers")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlim(0, max_tenure + 2)
    ax.legend(
        handles=[mean_line, median_line],
        labels=[mean_line.get_label(), median_line.get_label()],
        title="Distribution summary",
        loc="upper right",
        frameon=True,
    )
    insight = (
        f"Median tenure is {median_value:.0f} months overall: {churned_tenure.median():.0f} "
        f"months for churners versus {retained_tenure.median():.0f} months for retained "
        f"customers, highlighting early-life churn risk."
    )
    return finish_figure(fig, "Customer Tenure Distribution", insight, wrap_width=125)


def plot_monthly_charges_distribution(df: pd.DataFrame) -> plt.Figure:
    """Overlapping monthly-charge distributions for retained and churned customers."""
    data = _prepare_churn_frame(df)
    charges = pd.to_numeric(data[MONTHLY_CHARGES_COL], errors="coerce")
    overall_mean = float(charges.mean())
    overall_median = float(charges.median())
    churner_median = float(charges[data[TARGET_COL] == POSITIVE_LABEL].median())
    retained_median = float(charges[data[TARGET_COL] == NEGATIVE_LABEL].median())
    mean_churner = float(charges[data[TARGET_COL] == POSITIVE_LABEL].mean())
    mean_retained = float(charges[data[TARGET_COL] == NEGATIVE_LABEL].mean())

    fig, ax = plt.subplots(figsize=(10.2, 5.9))
    sns.histplot(
        data=data,
        x=MONTHLY_CHARGES_COL,
        hue=TARGET_COL,
        hue_order=CHURN_ORDER,
        palette=CHURN_PALETTE,
        stat="density",
        common_norm=False,
        bins=32,
        kde=True,
        alpha=0.38,
        edgecolor="white",
        line_kws={"linewidth": 2.0},
        ax=ax,
    )
    mean_line = ax.axvline(
        overall_mean,
        color=COLORS["accent"],
        linestyle="--",
        linewidth=1.8,
        label=f"Overall mean: ${overall_mean:.2f}",
    )
    median_line = ax.axvline(
        overall_median,
        color=COLORS["text"],
        linestyle=":",
        linewidth=2.0,
        label=f"Overall median: ${overall_median:.2f}",
    )
    seaborn_legend = ax.get_legend()
    hue_handles: list[Any] = []
    hue_labels: list[str] = []
    if seaborn_legend is not None:
        # Matplotlib 3.8+ exposes legend_handles; fall back for older versions.
        hue_handles = list(
            getattr(seaborn_legend, "legend_handles", getattr(seaborn_legend, "legendHandles", []))
        )
        hue_labels = [text.get_text() for text in seaborn_legend.get_texts()]
        seaborn_legend.remove()
    cleaned_labels = []
    for label in hue_labels:
        if label == NEGATIVE_LABEL:
            cleaned_labels.append("Retained (No)")
        elif label == POSITIVE_LABEL:
            cleaned_labels.append("Churned (Yes)")
        else:
            cleaned_labels.append(label)
    ax.legend(
        handles=hue_handles + [mean_line, median_line],
        labels=cleaned_labels + [mean_line.get_label(), median_line.get_label()],
        title="Churn status / summary",
        loc="upper right",
        frameon=True,
    )
    ax.set_xlabel("Monthly charges (USD)")
    ax.set_ylabel("Density")
    ax.set_xlim(15, float(charges.max()) * 1.05)
    insight = (
        f"Churners pay more per month on average (${mean_churner:.2f} vs ${mean_retained:.2f}); "
        f"median monthly charge is ${churner_median:.2f} for churners and ${retained_median:.2f} "
        "for retained customers."
    )
    return finish_figure(
        fig, "Monthly Charges Distribution by Churn Status", insight, wrap_width=130
    )


# ---------------------------------------------------------------------------
# End-to-end EDA runner
# ---------------------------------------------------------------------------
def save_figure(fig: plt.Figure, path: str | Path, dpi: int = FIGURE_DPI) -> Path:
    """Save a figure as a white-background PNG and close it."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def run_eda(
    df: pd.DataFrame,
    output_dir: str | Path = FIGURES_DIR,
    tables_dir: str | Path = TABLES_DIR,
    *,
    generate_figures: bool = True,
) -> dict[str, Any]:
    """Run the full EDA, save charts/tables, and return JSON-serialisable stats."""
    data = _prepare_churn_frame(df.copy())
    output_dir = Path(output_dir)
    tables_dir = Path(tables_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Derived, display-friendly columns -------------------------------------
    data["SeniorCitizenLabel"] = (
        data[SENIOR_COL]
        .map({0: "Non-senior", 1: "Senior", "0": "Non-senior", "1": "Senior"})
        .fillna("Unknown")
    )
    data["tenure_band"] = make_tenure_band(data[TENURE_COL])
    data["monthly_charge_band"] = pd.cut(
        pd.to_numeric(data[MONTHLY_CHARGES_COL], errors="coerce"),
        bins=MONTHLY_BAND_BINS,
        labels=MONTHLY_BAND_LABELS,
        right=False,
    )
    total_band, total_labels = make_quantile_band(
        pd.to_numeric(data[TOTAL_CHARGES_COL], errors="coerce"), q=5
    )
    data["total_charge_band"] = total_band

    # Segment definitions: (stats key, display column, label, explicit order) -
    segment_specs: list[tuple[str, str, str, list[str] | None]] = [
        ("gender", "gender", "Gender", ["Female", "Male"]),
        (
            "senior_citizen",
            "SeniorCitizenLabel",
            "Senior citizen status",
            ["Senior", "Non-senior"],
        ),
        (
            "contract",
            "Contract",
            "Contract type",
            ["Month-to-month", "One year", "Two year"],
        ),
        ("payment_method", "PaymentMethod", "Payment method", None),
        ("internet_service", "InternetService", "Internet service", None),
        ("tenure_band", "tenure_band", "Tenure band", list(data["tenure_band"].cat.categories)),
        (
            "monthly_charges_band",
            "monthly_charge_band",
            "Monthly charges band",
            MONTHLY_BAND_LABELS,
        ),
        ("total_charges_band", "total_charge_band", "Total charges band", total_labels),
    ]

    overall_counts = data[TARGET_COL].value_counts().reindex(CHURN_ORDER, fill_value=0)
    total_customers = int(overall_counts.sum())
    stats: dict[str, Any] = {
        "overall": {
            "customers": total_customers,
            "retained": int(overall_counts[NEGATIVE_LABEL]),
            "churned": int(overall_counts[POSITIVE_LABEL]),
            "churn_rate_pct": round(float(overall_counts[POSITIVE_LABEL] / total_customers * 100), 2),
        },
        "churn_rate_by": {},
        "summary_stats": {},
        "correlations": {},
        "figures": [],
    }

    segment_rates: list[dict[str, Any]] = []
    for key, column, label, order in segment_specs:
        valid = data[column].dropna().astype(str)
        if order is None:
            temp = data.assign(**{column: data[column].astype(str)})
            rate_series = (
                temp.groupby(column, observed=True)[TARGET_COL]
                .apply(lambda values: (values == POSITIVE_LABEL).mean() * 100)
                .sort_values(ascending=False)
            )
            resolved_order = list(rate_series.index)
        else:
            resolved_order = [str(item) for item in order if str(item) in set(valid)]
        stats["churn_rate_by"][key] = _rates_for_table(data, column, resolved_order)
        for segment, values in stats["churn_rate_by"][key].items():
            segment_rates.append(
                {
                    "dimension": key,
                    "dimension_label": label,
                    "segment": segment,
                    **values,
                }
            )

    # Summary statistics ------------------------------------------------------
    tenure = pd.to_numeric(data[TENURE_COL], errors="coerce")
    monthly = pd.to_numeric(data[MONTHLY_CHARGES_COL], errors="coerce")
    total = pd.to_numeric(data[TOTAL_CHARGES_COL], errors="coerce")
    churn_mask = data[TARGET_COL] == POSITIVE_LABEL
    stats["summary_stats"] = {
        "tenure": {
            "mean": round(float(tenure.mean()), 2),
            "median": round(float(tenure.median()), 2),
            "q1": round(float(tenure.quantile(0.25)), 2),
            "q3": round(float(tenure.quantile(0.75)), 2),
            "min": int(tenure.min()),
            "max": int(tenure.max()),
            "churner_median": round(float(tenure[churn_mask].median()), 2),
            "retained_median": round(float(tenure[~churn_mask].median()), 2),
            "churner_mean": round(float(tenure[churn_mask].mean()), 2),
            "retained_mean": round(float(tenure[~churn_mask].mean()), 2),
        },
        "monthly_charges": {
            "mean": round(float(monthly.mean()), 2),
            "median": round(float(monthly.median()), 2),
            "min": round(float(monthly.min()), 2),
            "max": round(float(monthly.max()), 2),
            "churner_mean": round(float(monthly[churn_mask].mean()), 2),
            "retained_mean": round(float(monthly[~churn_mask].mean()), 2),
            "churner_median": round(float(monthly[churn_mask].median()), 2),
            "retained_median": round(float(monthly[~churn_mask].median()), 2),
        },
        "total_charges": {
            "mean": round(float(total.mean()), 2),
            "median": round(float(total.median()), 2),
            "min": round(float(total.min()), 2),
            "max": round(float(total.max()), 2),
            "churner_median": round(float(total[churn_mask].median()), 2),
            "retained_median": round(float(total[~churn_mask].median()), 2),
        },
    }

    # Correlations ------------------------------------------------------------
    correlation_frame = data.select_dtypes(include=[np.number]).copy()
    correlation_frame["Churn (Yes=1)"] = churn_mask.astype(int)
    corr = correlation_frame.corr(method="pearson")
    stats["correlations"] = {
        "matrix": {
            str(row): {str(col): round(float(value), 4) for col, value in values.items()}
            for row, values in corr.to_dict(orient="index").items()
        },
        "with_churn": {
            str(feature): round(float(value), 4)
            for feature, value in corr["Churn (Yes=1)"].drop("Churn (Yes=1)").items()
        },
    }

    # Figures -----------------------------------------------------------------
    if generate_figures:
        figure_jobs: list[tuple[str, plt.Figure]] = [
            ("01_churn_distribution.png", plot_churn_distribution(data)),
            (
                "02_churn_by_gender.png",
                plot_churn_by_category(
                    data,
                    "gender",
                    title="Churn by Gender",
                    category_axis_label="Gender",
                    order=["Female", "Male"],
                ),
            ),
            (
                "03_churn_by_senior_citizen.png",
                plot_churn_by_category(
                    data,
                    "SeniorCitizenLabel",
                    title="Churn by Senior Citizen Status",
                    category_axis_label="Senior citizen status",
                    order=["Senior", "Non-senior"],
                ),
            ),
            (
                "04_churn_by_contract.png",
                plot_churn_by_category(
                    data,
                    "Contract",
                    title="Churn by Contract Type",
                    category_axis_label="Contract type",
                    order=["Month-to-month", "One year", "Two year"],
                ),
            ),
            (
                "05_churn_by_payment_method.png",
                plot_churn_by_category(
                    data,
                    "PaymentMethod",
                    title="Churn by Payment Method",
                    category_axis_label="Payment method",
                ),
            ),
            (
                "06_churn_by_internet_service.png",
                plot_churn_by_category(
                    data,
                    "InternetService",
                    title="Churn by Internet Service",
                    category_axis_label="Internet service",
                ),
            ),
            (
                "07_churn_by_tenure.png",
                plot_churn_by_category(
                    data,
                    "tenure_band",
                    title="Churn by Tenure Band",
                    category_axis_label="Tenure band",
                    order=list(data["tenure_band"].cat.categories),
                ),
            ),
            (
                "08_churn_by_monthly_charges.png",
                plot_churn_by_category(
                    data,
                    "monthly_charge_band",
                    title="Churn by Monthly Charges Band",
                    category_axis_label="Monthly charges band",
                    order=MONTHLY_BAND_LABELS,
                ),
            ),
            (
                "09_churn_by_total_charges.png",
                plot_churn_by_category(
                    data,
                    "total_charge_band",
                    title="Churn by Total Charges Band (Quantiles)",
                    category_axis_label="Total charges band",
                    order=total_labels,
                ),
            ),
            ("10_correlation_heatmap.png", plot_correlation_heatmap(data)),
            ("11_tenure_distribution.png", plot_tenure_distribution(data)),
            ("12_monthly_charges_distribution.png", plot_monthly_charges_distribution(data)),
        ]
        for filename, figure in figure_jobs:
            saved_path = save_figure(figure, output_dir / filename)
            stats["figures"].append(str(saved_path.relative_to(output_dir.parent.parent)))
    else:
        stats["figures"] = []

    # Persist tables ----------------------------------------------------------
    segment_table = pd.DataFrame(segment_rates)
    segment_table.to_csv(tables_dir / "churn_rate_by_segment.csv", index=False)
    (tables_dir / "eda_summary.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )

    return stats


def _print_summary(stats: dict[str, Any]) -> None:
    overall = stats["overall"]
    print("=" * 72)
    print("EXPLORATORY DATA ANALYSIS SUMMARY")
    print("=" * 72)
    print(
        f"Customers: {overall['customers']:,} | Retained: {overall['retained']:,} | "
        f"Churned: {overall['churned']:,} | Churn rate: {overall['churn_rate_pct']:.2f}%"
    )
    for key in ("contract", "internet_service", "payment_method", "tenure_band"):
        rates = stats["churn_rate_by"][key]
        items = sorted(rates.items(), key=lambda item: item[1]["churn_rate_pct"], reverse=True)
        highest, lowest = items[0], items[-1]
        print(
            f"{key:18s} highest: {highest[0]} ({highest[1]['churn_rate_pct']:.1f}%) | "
            f"lowest: {lowest[0]} ({lowest[1]['churn_rate_pct']:.1f}%)"
        )
    print("-" * 72)
    print(f"Saved {len(stats['figures'])} figures to {FIGURES_DIR}")


def main() -> None:
    """Run EDA on the cleaned dataset and save all outputs."""
    from src.data_preprocessing import load_raw_data, ChurnDataPreprocessor

    processor = ChurnDataPreprocessor()
    raw = load_raw_data()
    clean = processor.clean_data(raw)
    stats = run_eda(clean)
    _print_summary(stats)


if __name__ == "__main__":
    main()
