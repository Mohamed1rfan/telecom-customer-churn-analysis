"""Interactive Streamlit dashboard for the Telecom Customer Churn project.

Run from the repository root:
    streamlit run app/streamlit_app.py

The dashboard has five tabs:
1. Overview         - KPIs, churn distribution, and interactive segmentation
2. Churn Analysis   - contract, internet, tenure, payment, and distribution views
3. Model Metrics    - held-out metrics, comparison table, ROC, confusion matrices
4. Drivers          - top predictors, feature importance, business recommendations
5. Predict Churn    - single-customer scoring form with probability and risk band

Everything is loaded from artifacts produced by ``python -m src.run_pipeline``.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Make the project root importable when running ``streamlit run app/streamlit_app.py``.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    COLORS,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    MONTHLY_CHARGES_COL,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    RAW_DATA_PATH,
    SENIOR_COL,
    TABLES_DIR,
    TARGET_COL,
    TENURE_COL,
    TOTAL_CHARGES_COL,
)
from src.data_preprocessing import ChurnDataPreprocessor, load_raw_data  # noqa: E402
from src.exploratory_data_analysis import (  # noqa: E402
    MONTHLY_BAND_BINS,
    MONTHLY_BAND_LABELS,
    finish_figure,
    make_quantile_band,
    make_tenure_band,
    plot_churn_by_category,
    plot_churn_distribution,
    plot_correlation_heatmap,
    plot_monthly_charges_distribution,
    plot_tenure_distribution,
)
from src.inference import load_inference_artifacts, predict_churn  # noqa: E402

CONTRACT_ORDER = ["Month-to-month", "One year", "Two year"]
FEATURE_DISPLAY_NAMES = {
    "Contract": "Contract type",
    "InternetService": "Internet service",
    "tenure": "Tenure",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "PaymentMethod": "Payment method",
    "MultipleLines": "Multiple lines",
    "StreamingMovies": "Streaming movies",
    "StreamingTV": "Streaming TV",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "PaperlessBilling": "Paperless billing",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Partner",
    "Dependents": "Dependents",
    "PhoneService": "Phone service",
    "gender": "Gender",
}
GENDER_OPTIONS = ["Female", "Male"]
YES_NO_OPTIONS = ["No", "Yes"]
ADDON_OPTIONS = ["No", "Yes", "No internet service"]

# ---------------------------------------------------------------------------
# Page configuration and visual styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Telecom Customer Churn | Analytics Dashboard",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_CSS = """
<style>
:root {
    --navy: #1F4E79;
    --navy-dark: #12324F;
    --coral: #E07A5F;
    --coral-dark: #B9543D;
    --green: #2F6F4E;
    --ink: #1F2937;
    --muted: #5B6575;
    --line: #E3E8EF;
}
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1480px;
}
.hero {
    background: linear-gradient(118deg, #12324F 0%, #1F4E79 58%, #2F6F8F 100%);
    color: #FFFFFF;
    padding: 1.35rem 1.5rem 1.3rem 1.5rem;
    border-radius: 18px;
    margin-bottom: 1.15rem;
    box-shadow: 0 8px 22px rgba(18, 50, 79, 0.18);
}
.hero .eyebrow {
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #F5C6B5;
    margin-bottom: 0.35rem;
}
.hero h1 {
    color: #FFFFFF !important;
    font-size: clamp(1.5rem, 2.6vw, 2.05rem);
    font-weight: 750;
    line-height: 1.18;
    margin: 0 0 0.5rem 0;
    padding: 0;
}
.hero p {
    color: #E7EEF5;
    font-size: 0.98rem;
    line-height: 1.5;
    margin: 0 0 0.85rem 0;
    max-width: 980px;
}
.hero-meta {
    color: #D6E2EE;
    font-size: 0.82rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 12px 13px 11px 13px;
    min-height: 104px;
    box-shadow: 0 1px 3px rgba(16, 24, 40, 0.05);
}
.kpi-label {
    color: var(--muted);
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.035em;
    text-transform: uppercase;
    overflow-wrap: normal;
    word-break: normal;
}
.kpi-value {
    color: var(--navy-dark);
    font-size: clamp(1.25rem, 1.75vw, 1.72rem);
    font-weight: 760;
    line-height: 1.2;
    margin-top: 6px;
    letter-spacing: -0.02em;
    white-space: nowrap;
}
.kpi-note {
    color: #6B7280;
    font-size: 0.72rem;
    margin-top: 3px;
    line-height: 1.35;
}
.callout {
    background: #F4F7FB;
    border-left: 5px solid var(--navy);
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    color: var(--ink);
    font-size: 0.93rem;
    line-height: 1.5;
    margin: 0.4rem 0 0.9rem 0;
}
.callout.warning {
    background: #FFF8EC;
    border-left-color: #C98A1B;
}
.driver-card {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-top: 4px solid var(--coral);
    border-radius: 14px;
    padding: 17px 18px 15px 18px;
    min-height: 205px;
    box-shadow: 0 1px 3px rgba(16, 24, 40, 0.05);
}
.driver-rank {
    color: var(--coral-dark);
    font-size: 0.74rem;
    font-weight: 800;
    letter-spacing: 0.09em;
    text-transform: uppercase;
}
.driver-name {
    color: var(--navy-dark);
    font-size: 1.25rem;
    font-weight: 760;
    margin: 4px 0 6px 0;
}
.driver-meta {
    color: var(--muted);
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 8px;
}
.driver-evidence {
    color: var(--ink);
    font-size: 0.9rem;
    line-height: 1.48;
}
.rec-card {
    display: flex;
    gap: 16px;
    align-items: flex-start;
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 15px 18px;
    margin-bottom: 11px;
    box-shadow: 0 1px 3px rgba(16, 24, 40, 0.04);
}
.rec-num {
    flex: 0 0 auto;
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: #FBE9E3;
    color: var(--coral-dark);
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 0.95rem;
}
.rec-title {
    color: var(--navy-dark);
    font-size: 1.02rem;
    font-weight: 750;
    margin-bottom: 4px;
}
.rec-text {
    color: var(--ink);
    font-size: 0.9rem;
    line-height: 1.5;
}
.rec-label {
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    font-size: 0.7rem;
    letter-spacing: 0.06em;
    margin-right: 4px;
}
.result-card {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-left: 7px solid var(--risk-color, #E07A5F);
    border-radius: 16px;
    padding: 20px 24px 18px 24px;
    box-shadow: 0 3px 10px rgba(16, 24, 40, 0.06);
    margin-top: 0.5rem;
}
.result-topline {
    color: var(--muted);
    font-size: 0.77rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.result-grid {
    display: flex;
    align-items: center;
    gap: 26px;
    flex-wrap: wrap;
    margin-top: 8px;
}
.result-prob {
    font-size: 2.9rem;
    font-weight: 800;
    line-height: 1;
    color: var(--risk-color, #E07A5F);
}
.result-prob-label {
    color: var(--muted);
    font-size: 0.8rem;
    margin-top: 4px;
}
.result-body {
    flex: 1 1 360px;
}
.risk-badge {
    display: inline-block;
    background: var(--risk-bg, #FBEAE5);
    color: var(--risk-color, #B9543D);
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.78rem;
    font-weight: 800;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}
.result-headline {
    color: var(--navy-dark);
    font-size: 1.15rem;
    font-weight: 750;
    margin: 7px 0 4px 0;
}
.result-desc {
    color: var(--ink);
    font-size: 0.9rem;
    line-height: 1.48;
    margin: 0;
}
.result-exposure {
    color: var(--muted);
    font-size: 0.82rem;
    margin-top: 9px;
}
.sidebar-brand {
    color: var(--navy-dark);
    font-size: 1.15rem;
    font-weight: 800;
    letter-spacing: -0.01em;
    margin-bottom: 0;
}
.sidebar-sub {
    color: var(--muted);
    font-size: 0.8rem;
    margin-top: 0;
}
div[data-testid="stTabs"] button[data-baseweb="tab"] {
    padding-left: 8px;
    padding-right: 8px;
}
div[data-testid="stTabs"] button[data-baseweb="tab"] p {
    font-size: 0.8rem;
    font-weight: 650;
    white-space: nowrap;
}
div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
    gap: 2px;
}

/* Responsive layout: give charts and saved figures full width on laptop screens */
@media (max-width: 1480px) {
    div[data-testid="stHorizontalBlock"]:has(div[data-testid="stFullScreenFrame"]),
    div[data-testid="stHorizontalBlock"]:has(.driver-card) {
        flex-wrap: wrap !important;
    }
    div[data-testid="stHorizontalBlock"]:has(div[data-testid="stFullScreenFrame"]) > div[data-testid="stColumn"],
    div[data-testid="stHorizontalBlock"]:has(.driver-card) > div[data-testid="stColumn"] {
        flex: 1 1 100% !important;
        width: 100% !important;
        min-width: 100% !important;
    }
}

/* Two-column form layout on narrow screens */
@media (max-width: 1100px) {
    div[data-testid="stHorizontalBlock"]:has(div[data-testid="stSelectbox"]):not(:has(div[data-testid="stFullScreenFrame"])) {
        flex-wrap: wrap !important;
    }
    div[data-testid="stHorizontalBlock"]:has(div[data-testid="stSelectbox"]):not(:has(div[data-testid="stFullScreenFrame"])) > div[data-testid="stColumn"] {
        flex: 1 1 calc(50% - 0.75rem) !important;
        width: calc(50% - 0.75rem) !important;
        min-width: 230px !important;
    }
}

/* Two-up KPI cards on small screens */
@media (max-width: 900px) {
    div[data-testid="stHorizontalBlock"]:not(:has(div[data-testid="stFullScreenFrame"])):not(:has(div[data-testid="stSelectbox"])):not(:has(div[data-testid="stRadio"])) {
        flex-wrap: wrap !important;
    }
    div[data-testid="stHorizontalBlock"]:not(:has(div[data-testid="stFullScreenFrame"])):not(:has(div[data-testid="stSelectbox"])):not(:has(div[data-testid="stRadio"])) > div[data-testid="stColumn"] {
        flex: 1 1 calc(50% - 0.75rem) !important;
        width: calc(50% - 0.75rem) !important;
        min-width: 150px !important;
    }
}
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached data / artifact loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dashboard_data(data_path: str) -> pd.DataFrame:
    """Load and clean the raw dataset once per Streamlit session."""
    processor = ChurnDataPreprocessor(data_path=data_path)
    raw = load_raw_data(data_path)
    return processor.clean_data(raw)


@st.cache_resource(show_spinner=False)
def load_models_cached(models_dir: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load both fitted pipelines and the metadata JSON once."""
    return load_inference_artifacts(models_dir)


@st.cache_data(show_spinner=False)
def read_json_cached(path_str: str) -> dict[str, Any] | None:
    """Read a JSON artifact, returning ``None`` if it has not been generated yet."""
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_text_file(path: Path) -> str | None:
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Small formatting and chart helpers
# ---------------------------------------------------------------------------
def pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}%"


def add_display_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Add segment label columns used by interactive dashboard charts."""
    data = df.copy()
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
    return data, total_labels


def build_segment_specs(
    tenure_labels: Sequence[str], total_labels: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Definitions for the interactive segment explorer."""
    return {
        "Contract type": {
            "column": "Contract",
            "axis_label": "Contract type",
            "order": CONTRACT_ORDER,
        },
        "Internet service": {
            "column": "InternetService",
            "axis_label": "Internet service",
            "order": None,
        },
        "Payment method": {
            "column": "PaymentMethod",
            "axis_label": "Payment method",
            "order": None,
        },
        "Tenure band": {
            "column": "tenure_band",
            "axis_label": "Tenure band",
            "order": list(tenure_labels),
        },
        "Senior citizen status": {
            "column": "SeniorCitizenLabel",
            "axis_label": "Senior citizen status",
            "order": ["Senior", "Non-senior"],
        },
        "Monthly charges band": {
            "column": "monthly_charge_band",
            "axis_label": "Monthly charges band",
            "order": list(MONTHLY_BAND_LABELS),
        },
        "Total charges band": {
            "column": "total_charge_band",
            "axis_label": "Total charges band",
            "order": list(total_labels),
        },
        "Gender": {
            "column": "gender",
            "axis_label": "Gender",
            "order": GENDER_OPTIONS,
        },
    }


def segment_counts_and_rates(
    df: pd.DataFrame, column: str, order: Sequence[str] | None
) -> tuple[pd.DataFrame, pd.Series, float, list[str]]:
    """Return counts, churn-rate %, overall churn-rate %, and resolved order."""
    subset = df[[column, TARGET_COL]].dropna()
    counts = pd.crosstab(subset[column], subset[TARGET_COL]).reindex(
        columns=[NEGATIVE_LABEL, POSITIVE_LABEL], fill_value=0
    )
    totals = counts.sum(axis=1)
    rates = (counts[POSITIVE_LABEL] / totals.replace(0, np.nan) * 100).fillna(0.0)
    if order is None:
        resolved = list(rates.sort_values(ascending=False).index)
    else:
        resolved = [item for item in order if item in rates.index]
        resolved += [item for item in rates.index if item not in resolved]
    resolved = [item for item in resolved if int(totals.get(item, 0)) > 0]
    overall = float((subset[TARGET_COL] == POSITIVE_LABEL).mean() * 100) if len(subset) else 0.0
    return counts.reindex(resolved, fill_value=0), rates.reindex(resolved, fill_value=0.0), overall, resolved


def segment_rate_table(
    df: pd.DataFrame, spec: dict[str, Any]
) -> pd.DataFrame:
    counts, rates, _, resolved = segment_counts_and_rates(
        df, spec["column"], spec.get("order")
    )
    rows = []
    for segment in resolved:
        total = int(counts.loc[segment].sum())
        churned = int(counts.loc[segment, POSITIVE_LABEL])
        rows.append(
            {
                spec["axis_label"].title(): str(segment),
                "Customers": total,
                "Churned": churned,
                "Retained": int(counts.loc[segment, NEGATIVE_LABEL]),
                "Churn rate": f"{rates.loc[segment]:.1f}%",
            }
        )
    return pd.DataFrame(rows)


def plot_segment_rate_chart(
    df: pd.DataFrame,
    spec: dict[str, Any],
    *,
    figsize: tuple[float, float] = (7.4, 5.2),
) -> plt.Figure:
    """Compact horizontal bar chart of churn rates with high-risk highlighting."""
    counts, rates, overall, resolved = segment_counts_and_rates(
        df, spec["column"], spec.get("order")
    )
    positions = np.arange(len(resolved))
    colors = [
        COLORS["churned"] if rate > overall else COLORS["retained"] for rate in rates.values
    ]
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(positions, rates.values, color=colors, height=0.58, edgecolor="white")
    ax.invert_yaxis()
    max_rate = float(rates.max()) if len(rates) else 0.0
    x_upper = max(max_rate * 1.28, overall * 1.4, 10.0)
    for bar, rate, segment in zip(bars, rates.values, resolved):
        ax.text(
            bar.get_width() + x_upper * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{rate:.1f}%",
            va="center",
            ha="left",
            fontsize=9.6,
            fontweight="bold",
            color=COLORS["text"],
        )
    ax.axvline(overall, color=COLORS["retained"], linestyle="--", linewidth=1.8)
    ax.set_yticks(positions)
    ax.set_yticklabels([str(item) for item in resolved])
    ax.set_xlim(0, x_upper)
    ax.set_xlabel("Churn rate (%)")
    ax.set_ylabel(spec["axis_label"])
    ax.grid(axis="y", visible=False)
    ax.legend(
        handles=[
            Patch(facecolor=COLORS["churned"], label="Above overall churn rate"),
            Patch(facecolor=COLORS["retained"], label="At or below overall"),
            Line2D([0], [0], color=COLORS["retained"], linestyle="--", linewidth=1.8, label=f"Overall ({overall:.1f}%)"),
        ],
        loc="lower right",
        frameon=True,
        fontsize=8.4,
    )
    if len(rates):
        insight = (
            f"Highest: {resolved[int(np.argmax(rates.values))]} at {rates.max():.1f}% | "
            f"lowest: {resolved[int(np.argmin(rates.values))]} at {rates.min():.1f}% | "
            f"overall: {overall:.1f}%."
        )
    else:
        insight = "No customers match the current filters."
    title = f"Churn Rate by {spec['axis_label'].title()}"
    finish_figure(fig, title, insight, wrap_width=98, insight_prefix="Read-out")
    return fig


def show_figure(fig: plt.Figure, caption: str | None = None) -> None:
    """Render a Matplotlib figure in Streamlit and close it to free memory."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    if caption:
        st.caption(caption)


def show_saved_image(filename: str, caption: str | None = None) -> None:
    """Display a pre-generated figure from reports/figures if available."""
    path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(
            f"Figure '{filename}' is not available yet. Run `python -m src.run_pipeline` "
            "to generate all figures."
        )


def kpi_card(label: str, value: str, note: str = "", accent: str | None = None) -> None:
    """Render a compact KPI card."""
    style = f' style="border-top: 4px solid {accent};"' if accent else ""
    st.markdown(
        f'<div class="kpi-card"{style}>'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-note">{html.escape(note)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _rates_lookup(df: pd.DataFrame, column: str) -> dict[str, float]:
    """Churn rate (%) per category for business-insight text."""
    subset = df[[column, TARGET_COL]].dropna().copy()
    subset[column] = subset[column].astype(str)
    return (
        subset.groupby(column)[TARGET_COL]
        .apply(lambda values: float((values == POSITIVE_LABEL).mean() * 100))
        .to_dict()
    )


def _tenure_band_rates(df: pd.DataFrame) -> dict[str, float]:
    bands = make_tenure_band(df[TENURE_COL]).astype(str)
    temp = pd.DataFrame({"band": bands, "churn": df[TARGET_COL].values})
    return (
        temp.groupby("band")["churn"]
        .apply(lambda values: float((values == POSITIVE_LABEL).mean() * 100))
        .to_dict()
    )


def evidence_for_feature(feature: str, data: pd.DataFrame) -> str:
    """Build a plain-language, data-grounded note for a top model predictor."""
    if feature == "Contract":
        rates = _rates_lookup(data, "Contract")
        return (
            f"Month-to-month customers churn at {rates.get('Month-to-month', 0):.1f}%, versus "
            f"{rates.get('One year', 0):.1f}% on one-year and {rates.get('Two year', 0):.1f}% on "
            "two-year contracts."
        )
    if feature == "InternetService":
        rates = _rates_lookup(data, "InternetService")
        return (
            f"Fiber optic customers churn at {rates.get('Fiber optic', 0):.1f}%, compared with "
            f"{rates.get('DSL', 0):.1f}% for DSL and {rates.get('No', 0):.1f}% for customers with "
            "no internet service."
        )
    if feature == "tenure":
        rates = _tenure_band_rates(data)
        low_key, high_key = next(iter(rates), ""), next(reversed(rates), "")
        return (
            f"Customers in their first 12 months churn at {rates.get(low_key, 0):.1f}%, versus "
            f"{rates.get(high_key, 0):.1f}% for customers with 61-72 months of tenure."
        )
    if feature == "MonthlyCharges":
        churned = data.loc[data[TARGET_COL] == POSITIVE_LABEL, MONTHLY_CHARGES_COL].mean()
        retained = data.loc[data[TARGET_COL] == NEGATIVE_LABEL, MONTHLY_CHARGES_COL].mean()
        return (
            f"Churners pay ${churned:.2f} per month on average, versus ${retained:.2f} for "
            "retained customers. In the logistic model its coefficient is negative after "
            "controlling for service type and total charges (a multicollinearity effect)."
        )
    if feature == "TotalCharges":
        churned = data.loc[data[TARGET_COL] == POSITIVE_LABEL, TOTAL_CHARGES_COL].median()
        retained = data.loc[data[TARGET_COL] == NEGATIVE_LABEL, TOTAL_CHARGES_COL].median()
        return (
            f"Median lifetime charges are ${churned:,.0f} for churners versus "
            f"${retained:,.0f} for retained customers, reflecting their shorter tenure."
        )
    if feature == "PaymentMethod":
        rates = _rates_lookup(data, "PaymentMethod")
        return (
            f"Electronic-check customers churn at {rates.get('Electronic check', 0):.1f}%, versus "
            f"{rates.get('Credit card (automatic)', 0):.1f}% for credit-card autopay and "
            f"{rates.get('Bank transfer (automatic)', 0):.1f}% for bank-transfer autopay."
        )
    return (
        "This feature ranks among the strongest signals across impurity, coefficient, and "
        "permutation importance. Importance reflects predictive association, not causation."
    )


def render_driver_card(rank: int, feature: str, average_rank: float, evidence: str) -> None:
    display = FEATURE_DISPLAY_NAMES.get(feature, feature)
    st.markdown(
        f'<div class="driver-card">'
        f'<div class="driver-rank">Driver #{rank}</div>'
        f'<div class="driver-name">{html.escape(display)}</div>'
        f'<div class="driver-meta">Average importance rank: {average_rank:.2f} across three methods</div>'
        f'<div class="driver-evidence">{html.escape(evidence)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_recommendation(number: int, title: str, evidence: str, action: str) -> None:
    st.markdown(
        f'<div class="rec-card">'
        f'<div class="rec-num">{number:02d}</div>'
        f'<div><div class="rec-title">{html.escape(title)}</div>'
        f'<div class="rec-text"><span class="rec-label">Evidence</span>{html.escape(evidence)}</div>'
        f'<div class="rec-text" style="margin-top:4px;"><span class="rec-label">Action</span>{html.escape(action)}</div>'
        f"</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
def get_sidebar_filters(data: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    contract_values = [value for value in CONTRACT_ORDER if value in set(data["Contract"])]
    internet_values = sorted(data["InternetService"].dropna().unique().tolist())
    tenure_min, tenure_max = int(data[TENURE_COL].min()), int(data[TENURE_COL].max())

    with st.sidebar:
        st.markdown('<div class="sidebar-brand">📉 Churn Intelligence</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-sub">Telecom retention analytics</div>', unsafe_allow_html=True)
        st.divider()
        st.markdown("#### Filters")
        st.caption("Applied to the Overview and Churn Analysis tabs.")
        selected_contracts = st.multiselect(
            "Contract type", contract_values, default=contract_values, key="filter_contracts"
        )
        selected_internet = st.multiselect(
            "Internet service", internet_values, default=internet_values, key="filter_internet"
        )
        selected_tenure = st.slider(
            "Tenure range (months)",
            min_value=tenure_min,
            max_value=tenure_max,
            value=(tenure_min, tenure_max),
            step=1,
            key="filter_tenure",
        )

        if not selected_contracts or not selected_internet:
            filtered = data.copy()
            warning = (
                "No contract or internet option is selected, so the full customer base is shown."
            )
        else:
            mask = (
                data["Contract"].isin(selected_contracts)
                & data["InternetService"].isin(selected_internet)
                & data[TENURE_COL].between(selected_tenure[0], selected_tenure[1])
            )
            filtered = data.loc[mask].copy()
            warning = None
            if filtered.empty:
                filtered = data.copy()
                warning = "No customers match the current filters, so the full customer base is shown."

        st.divider()
        st.markdown("#### In view")
        share = len(filtered) / len(data) if len(data) else 0.0
        st.markdown(f"**{len(filtered):,}** of {len(data):,} customers")
        st.progress(min(max(share, 0.0), 1.0))
        st.caption(
            f"{share:.1%} of the customer base. Model metrics and predictions always use the "
            "full trained artifacts."
        )
        st.divider()
        st.caption("Dataset: IBM Telco Customer Churn")
        st.caption("Random seed 42 · 80/20 stratified split")
    return filtered, warning


# ---------------------------------------------------------------------------
# Tab 1: Overview
# ---------------------------------------------------------------------------
def render_overview(
    filtered: pd.DataFrame,
    specs: dict[str, dict[str, Any]],
) -> None:
    total = len(filtered)
    churned = int((filtered[TARGET_COL] == POSITIVE_LABEL).sum())
    retained = int((filtered[TARGET_COL] == NEGATIVE_LABEL).sum())
    churn_rate = churned / total * 100 if total else 0.0
    avg_tenure = float(filtered[TENURE_COL].mean()) if total else 0.0
    avg_monthly = float(filtered[MONTHLY_CHARGES_COL].mean()) if total else 0.0
    monthly_at_risk = float(filtered.loc[filtered[TARGET_COL] == POSITIVE_LABEL, MONTHLY_CHARGES_COL].sum())

    row1 = st.columns(4)
    cards1 = [
        ("Customers in view", f"{total:,}", "After sidebar filters", COLORS["retained"]),
        ("Churn rate", pct(churn_rate), f"{churned:,} churned customers", COLORS["churned"]),
        ("Retained customers", f"{retained:,}", f"{retained / total:.1%} of customers in view" if total else "No customers", COLORS["retained"]),
        ("Churned customers", f"{churned:,}", f"{churn_rate:.1f}% of customers in view" if total else "No customers", COLORS["churned"]),
    ]
    for column, (label, value, note, accent) in zip(row1, cards1):
        with column:
            kpi_card(label, value, note, accent)

    st.write("")
    row2 = st.columns(3)
    cards2 = [
        ("Average tenure", f"{avg_tenure:.1f} mo", "Mean months with the company", COLORS["accent"]),
        ("Average monthly charges", f"${avg_monthly:,.2f}", "Mean recurring charge per customer", COLORS["accent"]),
        ("Monthly charges at risk", f"${monthly_at_risk:,.0f}", "Recurring charges of churned customers in view", COLORS["churned"]),
    ]
    for column, (label, value, note, accent) in zip(row2, cards2):
        with column:
            kpi_card(label, value, note, accent)

    st.write("")
    left, right = st.columns([1.0, 1.02], gap="large")
    with left:
        st.markdown("##### Churn distribution")
        show_figure(
            plot_churn_distribution(
                filtered, title="Churn Distribution for the Current Selection"
            )
        )
    with right:
        st.markdown("##### Segment explorer")
        overview_options = [
            "Contract type",
            "Internet service",
            "Payment method",
            "Tenure band",
            "Senior citizen status",
        ]
        selected_segment = st.selectbox(
            "Segment the customer base by",
            options=overview_options,
            key="overview_segment",
            label_visibility="collapsed",
        )
        spec = specs[selected_segment]
        show_figure(plot_segment_rate_chart(filtered, spec))

    with st.expander("Segment details (customers in view)"):
        spec = specs[st.session_state.get("overview_segment", "Contract type")]
        st.dataframe(
            segment_rate_table(filtered, spec),
            width="stretch",
            hide_index=True,
            column_config={
                "Customers": st.column_config.NumberColumn(format="%d"),
                "Churned": st.column_config.NumberColumn(format="%d"),
                "Retained": st.column_config.NumberColumn(format="%d"),
            },
        )
        st.caption("Churn rate is computed on the customers remaining after sidebar filters.")


# ---------------------------------------------------------------------------
# Tab 2: Churn Analysis
# ---------------------------------------------------------------------------
def render_analysis(
    filtered: pd.DataFrame,
    specs: dict[str, dict[str, Any]],
) -> None:
    st.markdown("#### Segment patterns")
    st.caption(
        "Compact churn-rate views respond to the sidebar filters. Full two-panel charts with "
        "counts, rates, and business read-outs are available in the detailed view below."
    )
    top_row = st.columns(2, gap="large")
    with top_row[0]:
        show_figure(plot_segment_rate_chart(filtered, specs["Contract type"]))
    with top_row[1]:
        show_figure(plot_segment_rate_chart(filtered, specs["Internet service"]))
    second_row = st.columns(2, gap="large")
    with second_row[0]:
        show_figure(plot_segment_rate_chart(filtered, specs["Tenure band"]))
    with second_row[1]:
        show_figure(plot_segment_rate_chart(filtered, specs["Payment method"]))

    st.markdown("#### Detailed breakdown")
    detail_options = list(specs.keys())
    selected_detail = st.selectbox(
        "Choose a dimension for the detailed counts-and-rates view",
        options=detail_options,
        index=detail_options.index("Monthly charges band"),
        key="detail_segment",
    )
    detail_spec = specs[selected_detail]
    detailed_figure = plot_churn_by_category(
        filtered,
        detail_spec["column"],
        title=f"Churn by {detail_spec['axis_label'].title()}",
        category_axis_label=detail_spec["axis_label"],
        order=detail_spec.get("order"),
    )
    show_figure(detailed_figure)

    st.markdown("#### Distributions and correlations")
    distribution_columns = st.columns(2, gap="large")
    with distribution_columns[0]:
        show_figure(plot_tenure_distribution(filtered))
    with distribution_columns[1]:
        show_figure(plot_monthly_charges_distribution(filtered))

    with st.expander("Correlation heatmap (numeric features and churn flag)"):
        show_figure(plot_correlation_heatmap(filtered))

    st.caption(
        "All chart statistics are recalculated from the customers in view. Associations shown "
        "here are descriptive and should not be read as causal effects."
    )


# ---------------------------------------------------------------------------
# Tab 3: Model Performance
# ---------------------------------------------------------------------------
def render_model_performance(
    summary: dict[str, Any] | None,
    metadata: dict[str, Any] | None,
) -> None:
    if not isinstance(summary, dict):
        st.warning(
            "Evaluation artifacts have not been generated yet. Run `python -m src.run_pipeline` "
            "from the project root, then reload this page."
        )
        return

    models = summary["models"]
    model_keys = list(models.keys())
    best_key = summary["best_model_key"]
    best_metrics = models[best_key]["test_metrics"]
    lr_metrics = models.get("logistic_regression", {}).get("test_metrics", {})
    rf_metrics = models.get("random_forest", {}).get("test_metrics", {})

    st.markdown("#### Held-out test performance")
    st.markdown(
        f'<div class="callout warning"><b>Benchmark transparency.</b> The project brief set a '
        f"reference target of approximately 84% accuracy. Actual test accuracy is "
        f"<b>{rf_metrics.get('accuracy', float('nan')):.1%}</b> for Random Forest and "
        f"<b>{lr_metrics.get('accuracy', float('nan')):.1%}</b> for Logistic Regression, while "
        f"ROC-AUC reaches <b>{rf_metrics.get('roc_auc', float('nan')):.1%}</b> and "
        f"<b>{lr_metrics.get('roc_auc', float('nan')):.1%}</b>. The accuracy target was not met, "
        f"and results are reported exactly as computed from the untouched test set. No test-set "
        f"tuning, resampling, or metric manipulation was applied.</div>",
        unsafe_allow_html=True,
    )

    selected_key = st.radio(
        "Show detailed metrics for",
        options=model_keys,
        index=model_keys.index(best_key) if best_key in model_keys else 0,
        format_func=lambda key: models[key]["display_name"]
        + (" · CV-selected best model" if key == best_key else ""),
        horizontal=True,
        key="perf_model_radio",
    )
    selected = models[selected_key]
    metrics = selected["test_metrics"]

    cards = [
        ("Accuracy", f"{metrics['accuracy']:.1%}", "Share of all test predictions correct", COLORS["retained"]),
        ("Precision", f"{metrics['precision']:.1%}", "Flagged customers who truly churned", COLORS["accent"]),
        ("Recall", f"{metrics['recall']:.1%}", "Actual churners successfully flagged", COLORS["churned"]),
        ("F1-score", f"{metrics['f1_score']:.3f}", "Harmonic mean of precision and recall", "#B07D2B"),
        ("ROC-AUC", f"{metrics['roc_auc']:.3f}", "Ranking quality across all thresholds", COLORS["retained"]),
        ("Threshold", f"{selected['threshold']:.2f}", "Chosen on OOF training predictions", COLORS["neutral"]),
    ]
    # Two rows of three cards keeps values and notes readable at every width.
    for start in range(0, len(cards), 3):
        kpi_columns = st.columns(3)
        for column, (label, value, note, accent) in zip(kpi_columns, cards[start : start + 3]):
            with column:
                kpi_card(label, value, note, accent)
        if start + 3 < len(cards):
            st.write("")

    st.write("")
    st.markdown("##### What these numbers mean")
    tp, fn = int(metrics["tp"]), int(metrics["fn"])
    fp, tn = int(metrics["fp"]), int(metrics["tn"])
    total_churners = tp + fn
    total_retained = tn + fp
    st.markdown(
        f"- **Recall {metrics['recall']:.1%}:** the model flags {tp:,} of "
        f"{total_churners:,} actual churners and misses {fn:,}.\n"
        f"- **Precision {metrics['precision']:.1%}:** of {tp + fp:,} customers flagged "
        f"for outreach, {tp:,} truly churned ({fp:,} false alarms).\n"
        f"- **Specificity {metrics['specificity']:.1%}:** {tn:,} of {total_retained:,} "
        "retained customers are correctly left unflagged.\n"
        f"- **ROC-AUC {metrics['roc_auc']:.3f}:** discrimination is similar to the "
        "validation estimate; accuracy is lower because balanced class weights and the "
        "F1-optimal threshold deliberately trade some accuracy for churner recall."
    )
    st.markdown("##### Threshold strategy")
    st.markdown(
        f'<div class="callout">Decision threshold <b>{selected["threshold"]:.2f}</b> '
        "was selected by maximising F1-score on 5-fold out-of-fold predictions from the "
        "training set. The test set was used once, for the final evaluation shown here."
        "</div>",
        unsafe_allow_html=True,
    )

    comparison_rows = []
    for key in model_keys:
        info = models[key]
        m = info["test_metrics"]
        comparison_rows.append(
            {
                "Model": info["display_name"],
                "Threshold": info["threshold"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-score": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
                "CV ROC-AUC": info["cv_roc_auc_mean"],
            }
        )
    comparison_df = pd.DataFrame(comparison_rows)
    st.markdown("##### Model comparison (held-out test set)")
    st.dataframe(
        comparison_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Threshold": st.column_config.NumberColumn(format="%.2f"),
            **{
                column: st.column_config.NumberColumn(format="%.4f")
                for column in ("Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "CV ROC-AUC")
            },
        },
    )
    st.caption(
        f"Test set: {summary['test_set']['rows']:,} customers "
        f"({summary['test_set']['actual_churners']:,} churners, "
        f"{summary['test_set']['churn_rate_pct']:.2f}% churn rate). "
        "Thresholds and hyperparameters were selected without using test labels."
    )

    image_row = st.columns(2, gap="large")
    with image_row[0]:
        show_saved_image("20_model_comparison.png", "Headline metric comparison on the test set.")
    with image_row[1]:
        show_saved_image("19_roc_curves.png", "ROC curves with selected operating points marked.")
    cm_row = st.columns(2, gap="large")
    with cm_row[0]:
        show_saved_image(
            "17_confusion_matrix_logistic_regression.png",
            "Logistic Regression confusion matrix on the test set.",
        )
    with cm_row[1]:
        show_saved_image(
            "18_confusion_matrix_random_forest.png",
            "Random Forest confusion matrix on the test set.",
        )

    report_relative = summary.get("files", {}).get(
        f"classification_report_{selected_key}"
    )
    if report_relative:
        report_text = read_text_file(PROJECT_ROOT / report_relative)
        if report_text:
            with st.expander(f"Classification report - {selected['display_name']}"):
                st.code(report_text, language="text")


# ---------------------------------------------------------------------------
# Tab 4: Drivers & Actions
# ---------------------------------------------------------------------------
def render_drivers(
    base_data: pd.DataFrame,
    summary: dict[str, Any] | None,
) -> None:
    if not isinstance(summary, dict):
        st.warning(
            "Feature-importance artifacts have not been generated yet. Run "
            "`python -m src.run_pipeline` from the project root, then reload this page."
        )
        return

    st.markdown("#### Top 3 churn predictors")
    st.caption(
        "Consensus ranking across Random Forest impurity importance, Logistic Regression "
        "coefficient magnitude, and permutation importance (ROC-AUC drop)."
    )
    driver_columns = st.columns(3, gap="large")
    for column, item in zip(driver_columns, summary["top_3_predictors"]):
        with column:
            render_driver_card(
                int(item["rank"]),
                str(item["feature"]),
                float(item["average_rank"]),
                evidence_for_feature(str(item["feature"]), base_data),
            )
    st.caption(
        "Feature importance identifies predictive associations, not causal effects. "
        "Each method gives a slightly different ordering; the consensus average rank combines "
        "the three views rather than relying on any single method."
    )

    st.markdown("#### Consensus importance table (top 10 raw features)")
    consensus_df = pd.DataFrame(summary["consensus_top_10"]).rename(
        columns={
            "consensus_rank": "Consensus rank",
            "raw_feature": "Feature",
            "average_rank": "Average rank",
            "rf_rank": "RF rank",
            "lr_rank": "LR rank",
            "permutation_rank": "Permutation rank",
            "rf_impurity_importance": "RF impurity importance",
            "lr_total_abs_coefficient": "LR total |coef|",
            "permutation_importance_roc_auc": "Permutation ROC-AUC drop",
        }
    )
    st.dataframe(
        consensus_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Consensus rank": st.column_config.NumberColumn(format="%d"),
            "Average rank": st.column_config.NumberColumn(format="%.2f"),
            "RF rank": st.column_config.NumberColumn(format="%d"),
            "LR rank": st.column_config.NumberColumn(format="%d"),
            "Permutation rank": st.column_config.NumberColumn(format="%d"),
            "RF impurity importance": st.column_config.NumberColumn(format="%.4f"),
            "LR total |coef|": st.column_config.NumberColumn(format="%.4f"),
            "Permutation ROC-AUC drop": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    st.caption(
        "Lower average rank means more influential. RF and LR scores are grouped by raw feature "
        "(sum of encoded columns); permutation importance is already measured per raw feature."
    )

    st.markdown("#### Feature importance visualisations")
    figure_options = {
        "Consensus view": (
            "16_consensus_feature_importance.png",
            "Normalised importance across all three methods for the top 10 raw features.",
        ),
        "Random Forest impurity": (
            "13_feature_importance_random_forest.png",
            "Impurity-based importance from the trained Random Forest (top 15 encoded features).",
        ),
        "Permutation importance": (
            "15_feature_importance_permutation.png",
            "Drop in test ROC-AUC when each raw feature is shuffled (20 repeats).",
        ),
        "Logistic Regression coefficients": (
            "14_feature_importance_logistic_regression.png",
            "Signed log-odds coefficients; positive values increase predicted churn odds.",
        ),
    }
    selected_view = st.radio(
        "Choose an importance view",
        options=list(figure_options.keys()),
        horizontal=True,
        key="importance_view",
    )
    filename, caption = figure_options[selected_view]
    show_saved_image(filename, caption)

    st.markdown("#### Business recommendations")
    rates_contract = _rates_lookup(base_data, "Contract")
    rates_internet = _rates_lookup(base_data, "InternetService")
    rates_payment = _rates_lookup(base_data, "PaymentMethod")
    rates_tenure = _tenure_band_rates(base_data)
    tenure_keys = list(rates_tenure.keys())
    first_band, last_band = (tenure_keys[0], tenure_keys[-1]) if tenure_keys else ("", "")
    churner_monthly = base_data.loc[base_data[TARGET_COL] == POSITIVE_LABEL, MONTHLY_CHARGES_COL].mean()
    retained_monthly = base_data.loc[base_data[TARGET_COL] == NEGATIVE_LABEL, MONTHLY_CHARGES_COL].mean()
    churner_tenure = base_data.loc[base_data[TARGET_COL] == POSITIVE_LABEL, TENURE_COL].median()
    retained_tenure = base_data.loc[base_data[TARGET_COL] == NEGATIVE_LABEL, TENURE_COL].median()
    churner_charges = base_data.loc[base_data[TARGET_COL] == POSITIVE_LABEL, MONTHLY_CHARGES_COL].median()
    retained_charges = base_data.loc[base_data[TARGET_COL] == NEGATIVE_LABEL, MONTHLY_CHARGES_COL].median()

    render_recommendation(
        1,
        "Turn month-to-month flexibility into a structured upgrade path",
        f"Month-to-month customers churn at {rates_contract.get('Month-to-month', 0):.1f}% versus "
        f"{rates_contract.get('One year', 0):.1f}% on one-year and "
        f"{rates_contract.get('Two year', 0):.1f}% on two-year contracts; Contract is the "
        "top-ranked predictor by average importance rank.",
        "Offer personalised one- and two-year upgrade incentives (for example, a loyalty credit "
        "or plan review) after the first 60-90 days, and use contract type as a primary "
        "segmentation field for retention campaigns.",
    )
    render_recommendation(
        2,
        "Invest in an early-life onboarding and first-bill programme",
        f"Customers with 0-12 months of tenure churn at {rates_tenure.get(first_band, 0):.1f}% "
        f"versus {rates_tenure.get(last_band, 0):.1f}% for 61-72 months. Median tenure is "
        f"{churner_tenure:.0f} months for churners and {retained_tenure:.0f} months for retained "
        "customers.",
        "Run 30/60/90-day check-ins for new customers, simplify activation and first-bill "
        "explanations, and trigger a proactive service review when usage or payment behaviour "
        "suggests early disengagement.",
    )
    render_recommendation(
        3,
        "Audit the fiber-optic value proposition and service experience",
        f"Fiber optic customers churn at {rates_internet.get('Fiber optic', 0):.1f}% versus "
        f"{rates_internet.get('DSL', 0):.1f}% for DSL and {rates_internet.get('No', 0):.1f}% "
        "for no internet service; InternetService is a top-three predictor in every method.",
        "Combine technical diagnostics, installation-quality reviews, and price-to-value "
        "positioning for fiber plans. Test retention offers for high-risk fiber segments before "
        "scaling discounts.",
    )
    render_recommendation(
        4,
        "Use value-based retention offers for higher-bill customers",
        f"Churners pay ${churner_monthly:.2f} per month on average versus ${retained_monthly:.2f} "
        f"for retained customers (median ${churner_charges:.2f} vs ${retained_charges:.2f}). "
        "Higher-charge bands show elevated churn rates.",
        "Prioritise plan-right-sizing and bundled-value reviews over blanket discounts. Offer "
        "autopay or bundle savings where they improve perceived value, and test offers against "
        "a control group before broad rollout.",
    )
    render_recommendation(
        5,
        "Reduce payment friction and encourage automatic payment",
        f"Electronic-check customers churn at {rates_payment.get('Electronic check', 0):.1f}% "
        f"compared with {rates_payment.get('Bank transfer (automatic)', 0):.1f}% for automatic "
        f"bank transfer and {rates_payment.get('Credit card (automatic)', 0):.1f}% for "
        "automatic credit card.",
        "Promote autopay with a small, clearly communicated incentive, send proactive payment "
        "reminders before due dates, and examine whether electronic-check customers need "
        "additional billing support.",
    )
    st.caption(
        "Recommendations are grounded in the observed patterns and are framed as testable "
        "retention actions. Causal impact should be validated with controlled experiments."
    )


# ---------------------------------------------------------------------------
# Tab 5: Predict Churn
# ---------------------------------------------------------------------------
def render_prediction_tab(
    models: dict[str, Any] | None,
    metadata: dict[str, Any] | None,
) -> None:
    if models is None or metadata is None:
        st.warning(
            "Trained models are not available yet. Run `python -m src.run_pipeline` from the "
            "project root, then reload this page."
        )
        return

    st.markdown("#### Score an individual customer")
    st.caption(
        "Enter a customer profile to receive an estimated churn probability and risk band from "
        "the saved scikit-learn pipeline. Predictions are estimates, not guarantees."
    )

    model_keys = list(metadata["models"].keys())
    best_key = metadata.get("best_model", model_keys[0])
    with st.form("churn_prediction_form", clear_on_submit=False):
        st.markdown("##### Customer profile")
        col1, col2, col3 = st.columns(3, gap="large")

        with col1:
            gender = st.selectbox("Gender", GENDER_OPTIONS, index=0, key="pred_gender")
            senior_label = st.selectbox("Senior citizen", YES_NO_OPTIONS, index=0, key="pred_senior")
            partner = st.selectbox("Partner", YES_NO_OPTIONS, index=0, key="pred_partner")
            dependents = st.selectbox("Dependents", YES_NO_OPTIONS, index=0, key="pred_dependents")
            tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12, step=1, key="pred_tenure")
            monthly_charges = st.number_input(
                "Monthly charges (USD)", min_value=0.0, max_value=500.0, value=95.0, step=1.0,
                format="%.2f", key="pred_monthly",
            )

        with col2:
            phone_service = st.selectbox("Phone service", YES_NO_OPTIONS, index=1, key="pred_phone")
            multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"], index=0, key="pred_lines")
            internet_service = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"], index=0, key="pred_internet")
            online_security = st.selectbox("Online security", ADDON_OPTIONS, index=0, key="pred_security")
            online_backup = st.selectbox("Online backup", ADDON_OPTIONS, index=0, key="pred_backup")
            device_protection = st.selectbox("Device protection", ADDON_OPTIONS, index=0, key="pred_protection")
            tech_support = st.selectbox("Tech support", ADDON_OPTIONS, index=0, key="pred_support")

        with col3:
            streaming_tv = st.selectbox("Streaming TV", ADDON_OPTIONS, index=1, key="pred_tv")
            streaming_movies = st.selectbox("Streaming movies", ADDON_OPTIONS, index=1, key="pred_movies")
            contract = st.selectbox("Contract type", CONTRACT_ORDER, index=0, key="pred_contract")
            paperless_billing = st.selectbox("Paperless billing", YES_NO_OPTIONS, index=1, key="pred_paperless")
            payment_method = st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                index=0,
                key="pred_payment",
            )
            total_charges = st.number_input(
                "Total charges to date (USD)", min_value=0.0, max_value=50000.0, value=1140.0,
                step=10.0, format="%.2f", key="pred_total",
            )
            model_key = st.selectbox(
                "Scoring model",
                options=model_keys,
                index=model_keys.index(best_key) if best_key in model_keys else 0,
                format_func=lambda key: metadata["models"][key]["display_name"]
                + (" (CV-selected best)" if key == best_key else ""),
                key="pred_model",
            )

        submitted = st.form_submit_button("Calculate churn risk", type="primary", width="stretch")

    st.caption(
        "Form defaults show an illustrative high-risk month-to-month fiber profile; edit any "
        "field to score a different customer. Total charges should reflect the customer's "
        "billing history (for example, 0 if tenure is 0)."
    )

    if submitted:
        customer = {
            "gender": gender,
            "SeniorCitizen": 1 if senior_label == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges),
        }
        try:
            result = predict_churn(
                customer, model_key=model_key, models=models, metadata=metadata
            )
            st.session_state["last_prediction"] = result
        except Exception as exc:  # pragma: no cover - defensive UI error handling
            st.error(f"Could not score this customer profile: {exc}")

    result = st.session_state.get("last_prediction")
    if result:
        risk_styles = {
            "High": ("#B9543D", "#FBEAE5"),
            "Moderate": ("#A36A12", "#FDF3DC"),
            "Low": ("#2F6F4E", "#E8F3EC"),
        }
        risk_color, risk_bg = risk_styles.get(
            result["risk_level"], (COLORS["churned"], "#FBEAE5")
        )
        probability = float(result["churn_probability"])
        st.markdown(
            f'<div class="result-card" style="--risk-color:{risk_color}; --risk-bg:{risk_bg};">'
            f'<div class="result-topline">{html.escape(result["model_name"])} · decision threshold {result["threshold"]:.2f}</div>'
            f'<div class="result-grid">'
            f'<div><div class="result-prob">{probability:.1%}</div>'
            f'<div class="result-prob-label">estimated churn probability</div></div>'
            f'<div class="result-body"><span class="risk-badge" style="--risk-color:{risk_color}; --risk-bg:{risk_bg};">{html.escape(result["risk_level"])} risk</span>'
            f'<div class="result-headline">{html.escape(result["prediction_label"])}</div>'
            f'<p class="result-desc">{html.escape(result["risk_description"])}</p>'
            f'<div class="result-exposure">Illustrative annual charges at risk: '
            f'<b>${result["estimated_annual_revenue_at_risk"]:,.0f}</b> '
            f'(probability × monthly charges × 12; an exposure illustration, not a loss forecast).</div>'
            f"</div></div></div>",
            unsafe_allow_html=True,
        )
        st.progress(int(round(min(max(probability, 0.0), 1.0) * 100)), text=f"Churn probability score: {probability:.1%}")
        st.markdown(
            '<div class="callout warning"><b>Important:</b> This is a statistical estimate based '
            "on historical patterns, not a guarantee that a customer will churn or stay. Use it "
            "to prioritise human review and supportive retention outreach; do not use it as the "
            "sole basis for denying service or making adverse decisions.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info("Complete the form and select **Calculate churn risk** to see the prediction.")


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
def main() -> None:
    try:
        base_df = load_dashboard_data(str(RAW_DATA_PATH))
    except Exception as exc:
        st.error(
            "The dataset could not be loaded. Download it with `python -m src.download_data` "
            "or follow data/README.md, then reload this page."
        )
        st.code("python -m src.download_data\npython -m src.run_pipeline", language="bash")
        st.caption(f"Details: {exc}")
        st.stop()

    data_with_segments, total_band_labels = add_display_columns(base_df)
    tenure_labels = list(data_with_segments["tenure_band"].cat.categories)
    specs = build_segment_specs(tenure_labels, total_band_labels)

    models: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    model_error: str | None = None
    try:
        models, metadata = load_models_cached(str(MODELS_DIR))
    except Exception as exc:
        model_error = str(exc)

    summary = read_json_cached(str(METRICS_DIR / "evaluation_summary.json"))
    filtered, filter_warning = get_sidebar_filters(data_with_segments)

    overall_churn_rate = (base_df[TARGET_COL] == POSITIVE_LABEL).mean() * 100
    n_features = base_df.shape[1] - 1
    n_models = len(metadata["models"]) if metadata else 2
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">Customer Retention Intelligence</div>
            <h1>Telecom Customer Churn Dashboard</h1>
            <p>Explore who churns and why, compare Logistic Regression and Random Forest on a
            held-out test set, inspect the strongest predictive signals, and score individual
            customers with saved scikit-learn pipelines.</p>
            <div class="hero-meta">{len(base_df):,} customers &nbsp;·&nbsp; {overall_churn_rate:.1f}% overall churn rate
            &nbsp;·&nbsp; {n_features} features &nbsp;·&nbsp; {n_models} classification models &nbsp;·&nbsp; random_state = 42</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if filter_warning:
        st.warning(filter_warning)

    tab_overview, tab_analysis, tab_models, tab_drivers, tab_predict = st.tabs(
        [
            "Overview",
            "Churn Analysis",
            "Model Metrics",
            "Drivers",
            "Predict Churn",
        ]
    )

    with tab_overview:
        render_overview(filtered, specs)
    with tab_analysis:
        render_analysis(filtered, specs)
    with tab_models:
        if models is None and model_error:
            st.info(f"Model artifacts were not loaded: {model_error}")
        render_model_performance(summary if isinstance(summary, dict) else None, metadata)
    with tab_drivers:
        render_drivers(base_df, summary if isinstance(summary, dict) else None)
    with tab_predict:
        render_prediction_tab(models, metadata)

    st.divider()
    best_auc_text = ""
    if isinstance(summary, dict):
        best_key = summary.get("best_model_key", "")
        best_metrics = summary.get("models", {}).get(best_key, {}).get("test_metrics", {})
        if best_metrics:
            best_auc_text = f" · Best model ROC-AUC: {best_metrics.get('roc_auc', 0):.3f}"
    st.caption(
        "Built with Python, pandas, scikit-learn, Matplotlib, Seaborn, and Streamlit. "
        f"Dataset: IBM Telco Customer Churn (7,043 customers){best_auc_text}. "
        "Predictions are estimates, not guarantees."
    )


if __name__ == "__main__":
    main()
