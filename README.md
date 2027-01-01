# Telecom Customer Churn Analysis and Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.59-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2F6F4E)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Mohamed%20Irfan%20S-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/mohamed-irfan-529184302/)
[![GitHub](https://img.shields.io/badge/GitHub-Mohamed1rfan-181717?logo=github&logoColor=white)](https://github.com/Mohamed1rfan)

An end-to-end, reproducible data science project that explains **who churns, when, and why** at a telecom provider, compares tuned **Logistic Regression** and **Random Forest** classifiers, and turns the findings into business actions, a machine-readable prediction helper, and an interactive **Streamlit dashboard**.

> **Honest results notice.** All metrics below come from actual predictions on a held-out 20% test set that was never used for fitting, tuning, or threshold selection. The CV-selected Random Forest reaches **77.2% accuracy** and **0.845 ROC-AUC** — below the ~84% accuracy figure sometimes referenced for this dataset. The gap is explained transparently in [§7](#7-evaluation-on-the-held-out-test-set); no metric was tuned, resampled, or reported selectively to hit a target.

![Telecom churn dashboard overview](docs/dashboard_overview.png)

---

## 1. Project overview

| | |
|---|---|
| **Business question** | Which customers are likely to churn, what predicts churn, and what retention actions follow? |
| **Dataset** | IBM Telco Customer Churn — 7,043 customers × 21 columns ([source](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)) |
| **Target** | `Churn` — 1,869 churned (26.54%) vs 5,174 retained (73.46%) |
| **Approach** | Audit & clean → EDA → leakage-safe preprocessing pipelines → 5-fold CV tuning → OOF threshold selection → single evaluation on the untouched test set → three-method feature importance → recommendations & dashboard |
| **Models** | Logistic Regression (L2, balanced) and Random Forest (balanced) |
| **Best model** | **Random Forest** — CV ROC-AUC 0.8474, test ROC-AUC **0.8452**, accuracy **0.7722**, recall **0.7326**, F1 **0.6306** |
| **Top 3 predictors** | **Contract**, **InternetService**, **tenure** (consensus across RF impurity, LR coefficients, and test-set permutation importance) |
| **Reproducibility** | `random_state=42` everywhere, verified dataset SHA-256, pinned requirements, 14 unit tests, executed notebook |

### Results at a glance

| Model | Threshold | Accuracy | Precision | Recall | F1-score | ROC-AUC | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.60 | 0.7630 | 0.5408 | 0.7086 | 0.6134 | 0.8408 | 0.7826 |
| **Random Forest** | **0.56** | **0.7722** | **0.5535** | **0.7326** | **0.6306** | **0.8452** | **0.7865** |

**Test set:** 1,409 customers, 374 churners (26.54%) and 1,035 retained. Thresholds were chosen by maximising F1 on 5-fold out-of-fold *training* predictions.

---

## 2. Dataset

* **Source:** IBM Telco Customer Churn sample dataset — <https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv>
* **Local file:** [`data/telco_customer_churn.csv`](data/telco_customer_churn.csv) (970,457 bytes, committed so the dashboard works immediately after cloning)
* **SHA-256:** `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
* **Refresh:** `python -m src.download_data` (verifies the checksum; `--force` re-downloads)

**Data-quality findings (verified by `src/data_preprocessing.py` and unit tests):**

* 7,043 rows × 21 columns; **0 duplicate rows**, 0 duplicate customer IDs, 0 pandas `NaN` cells.
* `TotalCharges` is stored as **text** and contains **11 blank strings** — all for customers with `tenure = 0`. They are structural zeros and are set to `0.0`; any other missing numeric value would be handled by the pipeline's median imputer (none remain).
* `customerID` is a unique identifier and is dropped. `SeniorCitizen` (0/1) is treated as a **categorical** feature, not a numeric increment.
* Class imbalance (26.54% churn) drives the choice of balanced class weights, F1-optimal thresholds, and recall/F1/ROC-AUC reporting.

See [`data/README.md`](data/README.md) for the full schema, download instructions, and usage notes.

---

## 3. Repository structure

```text
telecom-customer-churn-analysis/
├── app/
│   └── streamlit_app.py            # 5-tab interactive dashboard (EDA, metrics, scoring)
├── data/
│   ├── README.md                   # Source, checksum, schema, cleaning notes
│   └── telco_customer_churn.csv    # Raw IBM dataset (7,043 × 21)
├── docs/
│   ├── dashboard_overview.png      # Dashboard previews used in this README
│   └── dashboard_metrics.png
├── models/
│   ├── README.md                   # Artifacts, parameters, loading guide
│   ├── logistic_regression.joblib  # Fitted preprocessor + classifier pipeline
│   ├── random_forest.joblib        # Fitted preprocessor + classifier pipeline
│   └── model_metadata.json         # Feature lists, thresholds, CV/OOF scores
├── notebooks/
│   └── customer_churn_analysis.ipynb  # Executed notebook: EDA → models → findings
├── reports/
│   ├── figures/                    # 21 saved PNG figures (01–21)
│   ├── metrics/                    # Comparison tables, reports, predictions, manifest
│   └── tables/                     # EDA segment tables, tuning results
├── src/
│   ├── config.py                   # Paths, seeds, colours, source URL, checksums
│   ├── data_preprocessing.py       # Profiling, cleaning, feature typing, split, pipeline
│   ├── download_data.py            # Checksum-verified dataset download
│   ├── exploratory_data_analysis.py# 12 reusable EDA chart builders + run_eda()
│   ├── model_training.py           # CV tuning, OOF threshold selection, Joblib saving
│   ├── model_evaluation.py         # Test metrics, charts, feature importance, reports
│   ├── inference.py                # Single-customer validation & prediction helper
│   └── run_pipeline.py             # Orchestrates all stages + run manifest
├── tests/
│   └── test_project.py             # 14 unit tests (unittest)
├── .gitignore
├── .streamlit/config.toml          # Dashboard theme
├── LICENSE                         # MIT
├── README.md
└── requirements.txt                # Pinned, tested versions
```

---

## 4. Quick start

Tested on **Python 3.14.6 on Windows 11**; the pinned `requirements.txt` matches the verified environment (macOS/Linux should also work).

```bash
# 1. Clone and enter the project
git clone https://github.com/Mohamed1rfan/telecom-customer-churn-analysis.git
cd telecom-customer-churn-analysis

# 2. Create an isolated environment and install dependencies
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt

# 3. Verify the dataset (already committed; re-downloads only if missing/invalid)
python -m src.download_data

# 4. Reproduce everything end-to-end: cleaning, EDA, tuning, training, evaluation
python -m src.run_pipeline

# 5. Launch the interactive dashboard
streamlit run app/streamlit_app.py

# 6. (Optional) Open the executed notebook
jupyter notebook notebooks/customer_churn_analysis.ipynb

# 7. Run the test suite
python -m unittest discover -s tests -v
```

The committed model artifacts and reports mean **step 5 works immediately after step 2**; step 4 rebuilds them deterministically (about 3 minutes on the tested machine, dominated by Random Forest cross-validation). If you change dependencies and Joblib complains about version compatibility, re-run `python -m src.model_training`.

### Useful individual commands

| Command | What it does |
|---|---|
| `python -m src.run_pipeline` | Full pipeline + `reports/metrics/run_manifest.json` (versions, runtime, checksums) |
| `python -m src.download_data [--force]` | Checksum-verified download to `data/telco_customer_churn.csv` |
| `python -m src.data_preprocessing` | Print the data preparation summary |
| `python -m src.exploratory_data_analysis` | Regenerate the 12 EDA figures + tables |
| `python -m src.model_training` | Tune/train both pipelines, save artifacts + tuning CSV |
| `python -m src.model_evaluation` | Regenerate test metrics, importance tables, figures 13–21 |
| `streamlit run app/streamlit_app.py` | Dashboard at `http://localhost:8501` |

Each script can also be run directly (`python src/model_evaluation.py`) because it adds the project root to `sys.path`.

---

## 5. Methodology

```mermaid
flowchart LR
    A[Raw CSV<br/>7,043 × 21] --> B[Audit & clean<br/>drop ID, blanks → 0]
    B --> C[EDA<br/>12 figures + tables]
    B --> D[Stratified 80/20 split<br/>random_state=42]
    D --> E[5-fold CV on train<br/>GridSearch / RandomizedSearch<br/>score = ROC-AUC]
    E --> F[OOF F1 threshold<br/>training only]
    F --> G[Fit final pipelines on full train]
    G --> H[Single evaluation on test<br/>metrics · ROC · confusion matrices]
    H --> I[3-method feature importance<br/>+ consensus top 3]
    I --> J[Business recommendations]
    G --> K[Joblib artifacts]
    K --> L[Streamlit dashboard<br/>+ inference helper]
    H --> L
```

### 5.1 Preprocessing (leakage-safe)

All preprocessing lives inside scikit-learn `Pipeline` objects, so it is fitted **within each CV fold** and again on the full training split:

* **Numeric** (`tenure`, `MonthlyCharges`, `TotalCharges`) → `SimpleImputer(median)` → `StandardScaler`.
* **Categorical** (16 columns including `SeniorCitizen`) → `SimpleImputer(most_frequent)` → `OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)`.
* **Encoded dimensionality:** 3 numeric + 27 dummies = 30 features; dropping the first category avoids the dummy-variable trap and gives logistic coefficients a clear reference group.

### 5.2 Models and tuning

Both models use `class_weight="balanced"` and `random_state=42`, tuned with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the 5,634-row training split. Selection metric: **mean CV ROC-AUC**.

| | Logistic Regression | Random Forest |
|---|---|---|
| Search | `GridSearchCV`: `C ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10}` | `RandomizedSearchCV`: 30 candidates over `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `class_weight` |
| Best parameters | `C = 10.0` | `n_estimators=500`, `max_depth=8`, `min_samples_split=2`, `min_samples_leaf=8`, `max_features=0.3`, `class_weight="balanced"` |
| Mean CV ROC-AUC | 0.8462 ± 0.0127 | **0.8474 ± 0.0113** |
| OOF ROC-AUC | 0.8457 | **0.8468** |
| OOF-selected F1 threshold | 0.60 | 0.56 |
| OOF metrics @ threshold | Acc 0.7826 · P 0.5717 · R 0.7197 · F1 0.6373 | Acc 0.7817 · P 0.5685 · R 0.7351 · F1 0.6412 |

**Why a custom threshold?** With balanced class weights and a 26.5% positive rate, 0.5 over-predicts churn. For each model the threshold in `[0.05, 0.95]` that maximises F1 on **out-of-fold training probabilities** is stored in `models/model_metadata.json` and used consistently by evaluation and the dashboard. The test set plays no part in training, tuning, or threshold choice.

Full tuning log: [`reports/tables/hyperparameter_tuning.csv`](reports/tables/hyperparameter_tuning.csv).

---

## 6. Exploratory data analysis

`src/exploratory_data_analysis.py` generates 12 figures under `reports/figures/` (every chart has a title, axis labels, colours, legend, and a business interpretation) plus `reports/tables/eda_summary.json` and `churn_rate_by_segment.csv`.

### Churn rates by segment (actual data)

| Dimension | Segment | Customers | Churn rate |
|---|---|---:|---:|
| **Overall** | All customers | 7,043 | **26.5%** |
| Contract | Month-to-month | 3,875 | **42.7%** |
| | One year | 1,473 | 11.3% |
| | Two year | 1,695 | **2.8%** |
| Internet service | Fiber optic | 3,096 | **41.9%** |
| | DSL | 2,421 | 19.0% |
| | No internet | 1,526 | 7.4% |
| Payment method | Electronic check | 2,365 | **45.3%** |
| | Mailed check | 1,612 | 19.1% |
| | Bank transfer (automatic) | 1,544 | 16.7% |
| | Credit card (automatic) | 1,522 | **15.2%** |
| Tenure band | 0–12 months | 2,186 | **47.4%** |
| | 13–24 months | 1,024 | 28.7% |
| | 25–36 months | 832 | 21.6% |
| | 37–48 months | 762 | 19.0% |
| | 49–60 months | 832 | 14.4% |
| | 61–72 months | 1,407 | **6.6%** |
| Monthly charges band | Under $35 | 1,731 | 10.9% |
| | $35–$64.99 | 1,408 | 23.2% |
| | $65–$94.99 | 2,596 | **35.9%** |
| | $95+ | 1,308 | 32.3% |
| Senior citizen | Senior | 1,142 | **41.7%** |
| | Non-senior | 5,901 | 23.6% |
| Gender | Female | 3,488 | 26.9% |
| | Male | 3,555 | 26.2% |

**Numeric signals:** median tenure is **10 months for churners vs 38 months for retained** customers; churners pay **$74.44/month on average vs $61.27** (median $79.65 vs $64.43); median TotalCharges are **$703.55 vs $1,679.53**. Correlations with churn: `tenure` −0.35, `TotalCharges` −0.20, `MonthlyCharges` +0.19, `SeniorCitizen` +0.15. `tenure` and `TotalCharges` are highly collinear (r = 0.83) and `MonthlyCharges`–`TotalCharges` r = 0.65 — important when interpreting linear coefficients.

### Selected figures

| Churn by contract | Churn by internet service |
|---|---|
| ![Churn by contract](reports/figures/04_churn_by_contract.png) | ![Churn by internet service](reports/figures/06_churn_by_internet_service.png) |
| **Churn by tenure band** | **Churn by payment method** |
| ![Churn by tenure](reports/figures/07_churn_by_tenure.png) | ![Churn by payment method](reports/figures/05_churn_by_payment_method.png) |
| **Correlation heatmap** | **Monthly charges distribution** |
| ![Correlation heatmap](reports/figures/10_correlation_heatmap.png) | ![Monthly charges distribution](reports/figures/12_monthly_charges_distribution.png) |

All 12 EDA figures: `01_churn_distribution.png`, `02_churn_by_gender.png`, `03_churn_by_senior_citizen.png`, `04_churn_by_contract.png`, `05_churn_by_payment_method.png`, `06_churn_by_internet_service.png`, `07_churn_by_tenure.png`, `08_churn_by_monthly_charges.png`, `09_churn_by_total_charges.png`, `10_correlation_heatmap.png`, `11_tenure_distribution.png`, `12_monthly_charges_distribution.png`.

---

## 7. Evaluation on the held-out test set

All metrics are computed by `src/model_evaluation.py` from actual predictions of the saved pipelines on the untouched 1,409-customer test set (374 churners, 1,035 retained). Full outputs live in [`reports/metrics/`](reports/metrics/) and figures 13–21 in [`reports/figures/`](reports/figures/).

### 7.1 Headline metrics

| Model | Threshold | Accuracy | Precision | Recall | F1-score | ROC-AUC | Specificity | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.60 | 0.7630 | 0.5408 | 0.7086 | 0.6134 | 0.8408 | 0.7826 | 810 | 225 | 109 | 265 |
| **Random Forest** | **0.56** | **0.7722** | **0.5535** | **0.7326** | **0.6306** | **0.8452** | **0.7865** | 814 | 221 | 100 | 274 |

The test metrics closely match the out-of-fold training estimates (Random Forest OOF: accuracy 0.7817, F1 0.6412, ROC-AUC 0.8468), indicating stable generalisation with no material overfitting. Random Forest is the CV-selected best model and leads on every headline metric, though the margin is modest.

### 7.2 Why accuracy alone is insufficient

* **73.5% accuracy is free:** predicting "no churn" for everyone would score 73.5% accuracy while catching **zero** churners. Accuracy hides performance on the minority class that matters commercially.
* **Asymmetric costs:** missing a churner loses future revenue and acquisition cost; a false-positive retention offer costs only the incentive margin. The models therefore favour recall at the expense of precision.
* **Balanced trade-off:** at the OOF-selected thresholds the Random Forest flags 495 customers (274 true churners + 221 false positives): it catches **73.3% of churners** while correctly leaving **78.6% of retained customers** unflagged. Accuracy (77.2%) is lower than it would be at a conservative threshold, but it is far more useful for retention outreach than a 73.5%-accurate "nobody churns" rule or an accuracy-maximising model that ignores churners.
* **Threshold-free view:** ROC-AUC (0.845) shows strong ranking ability across all thresholds; the [threshold-sensitivity chart](reports/figures/21_threshold_sensitivity_random_forest.png) shows how precision, recall, and F1 move if the business prefers a different operating point.

### 7.3 Benchmark transparency — the ~84% accuracy reference

The project brief referenced approximately **84% accuracy**. The actual test accuracies here are **77.2% (Random Forest)** and **76.3% (Logistic Regression)**, while **ROC-AUC is 0.845 / 0.841** — the ~0.84 level sits on ROC-AUC, not accuracy, for this modelling design.

Why the gap is expected and left unmanipulated:

1. **Class-balanced training + F1-optimal thresholds trade accuracy for recall.** With `class_weight="balanced"`, the model is penalised equally for false positives and false negatives, and thresholds 0.56/0.60 flag **35.1% and 34.8%** of test customers as churners against a 26.5% base rate. That raises recall to 71–73% but lowers accuracy relative to a more conservative, majority-biased operating point. For reference, at the default 0.50 cut-off the class-weighted Random Forest's OOF accuracy drops to 76.0% while recall rises to 78.7%; moving the threshold upward trades recall back for accuracy. Accuracy can always be pushed higher by predicting "retained" more often, but churner recall falls accordingly.
2. **The achievable accuracy ceiling on this dataset is around 80–81%** for sensible models; ~84% accuracy on the canonical IBM Telco data with this validation protocol is not expected. Published results in that range often refer to ROC-AUC or to different data splits/leakage setups.
3. **No test-set tuning, resampling, or leakage was used.** The test set was scored once with thresholds fixed on training OOF predictions; we did not cherry-pick metrics or optimise on test data to approach the reference.

If leadership prefers accuracy over recall, that is an explicit business trade-off: raise the threshold (see §7.4) and evaluate the lost churner coverage and revenue at risk against the saved incentive spend.

### 7.4 Comparison, ROC, and threshold figures

| ROC curves | Model comparison |
|---|---|
| ![ROC curves](reports/figures/19_roc_curves.png) | ![Model comparison](reports/figures/20_model_comparison.png) |
| **Random Forest confusion matrix** | **Threshold sensitivity (test diagnostic)** |
| ![RF confusion matrix](reports/figures/18_confusion_matrix_random_forest.png) | ![Threshold sensitivity](reports/figures/21_threshold_sensitivity_random_forest.png) |

Classification reports: [`classification_report_random_forest.txt`](reports/metrics/classification_report_random_forest.txt), [`classification_report_logistic_regression.txt`](reports/metrics/classification_report_logistic_regression.txt). Machine-readable results: [`model_comparison.csv`](reports/metrics/model_comparison.csv), [`evaluation_summary.json`](reports/metrics/evaluation_summary.json), [`test_predictions.csv`](reports/metrics/test_predictions.csv). The threshold plot is a descriptive test-set diagnostic only; the deployed threshold was fixed earlier from training OOF predictions.

---

## 8. Feature importance and top predictors

`src/model_evaluation.py` compares three complementary methods:

1. **Random Forest impurity importance** (mean decrease in Gini impurity, training data).
2. **Logistic Regression coefficients** (signed log-odds; standardised numeric features, reference-coded dummies) with odds ratios.
3. **Permutation importance** on the test set (20 shuffles, drop in ROC-AUC, raw features, `random_state=42`).

Encoded columns are grouped back to raw features and ranks are averaged into a consensus.

### Consensus top 10 raw features

| Rank | Feature | Avg. rank | RF rank | LR rank | Perm rank | RF impurity (grouped) | LR Σ\|coef\| (grouped) | Perm ROC-AUC drop |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Contract** | **1.33** | 1 | 2 | 1 | 0.2252 | 2.1742 | 0.0475 |
| **2** | **InternetService** | **2.33** | 3 | 1 | 3 | 0.1218 | 2.7497 | 0.0299 |
| **3** | **tenure** | **3.67** | 2 | 7 | 2 | 0.1953 | 1.1845 | 0.0432 |
| 4 | MonthlyCharges | 5.33 | 6 | 3 | 7 | 0.0758 | 1.9724 | 0.0014 |
| 5 | TotalCharges | 5.67 | 4 | 9 | 4 | 0.1157 | 0.5204 | 0.0166 |
| 6 | PaymentMethod | 7.33 | 5 | 12 | 5 | 0.0760 | 0.4490 | 0.0040 |
| 7 | StreamingMovies | 7.33 | 9 | 5 | 8 | 0.0212 | 1.2438 | 0.0010 |
| 8 | MultipleLines | 9.00 | 14 | 4 | 9 | 0.0093 | 1.7259 | 0.0010 |
| 9 | OnlineSecurity | 9.67 | 7 | 11 | 11 | 0.0343 | 0.4509 | 0.0010 |
| 10 | StreamingTV | 10.00 | 12 | 6 | 12 | 0.0178 | 1.2184 | 0.0007 |

**Top 3 predictors: Contract, InternetService, and tenure.** They occupy the top three positions in all three methods (order varies slightly), and shuffling any one of them reduces test ROC-AUC more than shuffling almost any other feature. `MonthlyCharges` and `TotalCharges` follow, then `PaymentMethod`.

**Logistic Regression direction highlights:**

* Largest **positive** coefficients (higher churn odds): `InternetService_Fiber optic` (+2.40; odds ratio ≈ 11.0 vs the dropped reference), `StreamingMovies_Yes` (+0.89), `StreamingTV_Yes` (+0.87), `MultipleLines_Yes` (+0.56), `TotalCharges` (+0.52).
* Largest **negative** coefficients (lower churn odds): `MonthlyCharges` (−1.97), `Contract_Two year` (−1.45), `tenure` (−1.18), `MultipleLines_No phone service` (−1.16), `Contract_One year` (−0.73).
* The negative `MonthlyCharges` coefficient is a **multicollinearity/suppression effect** after controlling for tenure and total charges — not evidence that higher bills reduce churn. Univariate EDA shows the opposite (churners pay more on average). Tree-based and permutation importances are less affected, which is why three views are reported.

> **Association is not causation.** Feature importance reflects predictive signal in observational data. Contract, internet service, and tenure are associated with churn, but changing them may not cause the estimated change in churn risk. Retention actions should be validated experimentally.

| Importance consensus | Permutation importance |
|---|---|
| ![Consensus importance](reports/figures/16_consensus_feature_importance.png) | ![Permutation importance](reports/figures/15_feature_importance_permutation.png) |
| **Random Forest impurity** | **Logistic Regression coefficients** |
| ![RF importance](reports/figures/13_feature_importance_random_forest.png) | ![LR coefficients](reports/figures/14_feature_importance_logistic_regression.png) |

Tables: [`feature_importance_consensus.csv`](reports/metrics/feature_importance_consensus.csv), [`feature_importance_random_forest.csv`](reports/metrics/feature_importance_random_forest.csv), [`logistic_regression_coefficients.csv`](reports/metrics/logistic_regression_coefficients.csv), [`feature_importance_permutation.csv`](reports/metrics/feature_importance_permutation.csv).

---

## 9. Business recommendations

Each recommendation is tied to actual findings; treat expected impact as a hypothesis to test with a pilot and control group.

| # | Recommendation | Evidence | Suggested action |
|---|---|---|---|
| 1 | **Turn month-to-month flexibility into a committed plan path** | Month-to-month churn 42.7% vs 11.3% (one year) and 2.8% (two year); Contract = top consensus predictor | Offer personalised one-/two-year upgrade incentives (loyalty credit, plan review) after 60–90 days; use contract type as a primary segmentation field |
| 2 | **Invest in early-life onboarding and first-bill experience** | 0–12 month churn 47.4% vs 6.6% at 61–72 months; median tenure 10 months for churners vs 38 for retained; tenure = #3 predictor | 30/60/90-day check-ins, clearer activation and first-bill communication, proactive service review on early disengagement signals |
| 3 | **Audit fiber-optic value and service experience** | Fiber churn 41.9% vs 19.0% DSL and 7.4% no internet; InternetService is a top-3 predictor in every method | Review installation quality, outages, and price-to-value for fiber plans; test offers on high-risk fiber segments before scaling |
| 4 | **Use value-based offers for higher-bill customers** | Churners pay $74.44/month on average vs $61.27 retained; $65–$94.99 band has highest band churn (35.9%); MonthlyCharges = #4 consensus | Prefer plan-right-sizing and bundle-value reviews over blanket discounts; test offers against a control group |
| 5 | **Reduce payment friction and encourage autopay** | Electronic-check churn 45.3% vs 16.7% (bank transfer auto) and 15.2% (credit card auto); PaymentMethod = #6 consensus | Promote autopay with a small, clearly explained incentive; proactive payment reminders; extra billing support for electronic-check customers |
| 6 | **Design senior-friendly retention** | Senior churn 41.7% vs 23.6% non-senior | Simplified plan options, assisted onboarding, dedicated support; test messaging with senior-customer panels |
| 7 | **Operate the model as decision support, not an oracle** | Precision 0.55 at the recall-oriented operating point; threshold trade-off in §7.4 | Combine predicted risk with human judgement; choose threshold against outreach capacity and offer cost; monitor drift and retrain periodically |

---

## 10. Streamlit dashboard

Launch with:

```bash
streamlit run app/streamlit_app.py
```

The dashboard reuses the project's EDA builders and loads the saved pipelines and metadata; it has five tabs:

| Overview | Model Metrics |
|---|---|
| ![Dashboard overview](docs/dashboard_overview.png) | ![Model metrics tab](docs/dashboard_metrics.png) |

| Tab | What you can do |
|---|---|
| **Overview** | KPI cards (customers, churn rate, retained/churned, average tenure, average monthly charges, monthly charges at risk), churn distribution, and an interactive segment explorer with a detail table |
| **Churn Analysis** | Compact churn-rate charts for contract, internet, tenure band, and payment method; a selectable detailed counts-and-rates view; tenure/monthly-charge distributions; correlation heatmap |
| **Model Metrics** | Headline test metrics for either model, interpretation notes, comparison table, ROC curves, model-comparison chart, both confusion matrices, and the raw classification report |
| **Drivers** | Top-3 predictor cards with evidence, consensus importance table, selectable importance figures, and the business recommendations |
| **Predict Churn** | Form to score one customer with either model: estimated churn probability, threshold-based label, risk band, and an illustrative annual-charges-at-risk figure |

**Sidebar filters** (contract type, internet service, tenure range) update the Overview and Churn Analysis views live; model metrics and predictions always use the full trained artifacts. A persistent disclaimer states that predictions are statistical estimates, not guarantees, and should support human review rather than drive adverse decisions. Theme settings are in `.streamlit/config.toml`.

---

## 11. Notebook

[`notebooks/customer_churn_analysis.ipynb`](notebooks/customer_churn_analysis.ipynb) is committed with **executed outputs** (tables, printed metrics, and figures):

1. Setup and project configuration
2. Data loading and profiling
3. Cleaning and validation
4. Leakage-safe preprocessing and split
5. Exploratory data analysis with all 12 figures and interpretations
6. Model training and tuning (loads saved metadata/tuning results; reruns evaluation)
7. Held-out test evaluation: comparison table, classification reports, confusion matrices, ROC, threshold sensitivity, and the benchmark discussion
8. Feature importance and top predictors
9. Evidence-linked business recommendations
10. Limitations, future work, reproducibility, and conclusion

It locates the project root automatically, so it runs from either the repository root or `notebooks/`. To refresh the executed outputs, run all cells (about 20–30 seconds, since training/tuning is not repeated — `evaluate_models` recomputes test reports and permutation importance).

---

## 12. Reproducibility and tests

* **Seeds:** `random_state=42` for the train/test split, `StratifiedKFold`, Logistic Regression, Random Forest search, and permutation importance.
* **Environment:** pinned versions in `requirements.txt` (Python 3.14.6, numpy 2.5.1, pandas 3.0.3, scikit-learn 1.9.0, matplotlib 3.11.2, seaborn 0.13.2, joblib 1.5.3, streamlit 1.59.1, nbformat 5.11.1, nbclient 0.11.0, ipykernel 7.4.0, notebook 7.7.0, jupyter 1.1.1).
* **Manifest:** `python -m src.run_pipeline` writes [`reports/metrics/run_manifest.json`](reports/metrics/run_manifest.json) with package versions, platform, runtime, dataset checksum, split sizes, and the headline test metrics from that run.
* **Unit tests:** `python -m unittest discover -s tests -v` — 14 tests covering checksum/shape, data-quality findings, cleaning, feature typing, split reproducibility/disjointness, threshold selection, metadata contract, exact reproduction of stored test metrics from the saved pipelines, inference validation/risk ordering, figure presence, consensus top-3, and internal consistency of the comparison table.

---

## 13. Limitations and future work

* **Observational, single-snapshot data:** no causal claims and no churn timing; the IBM dataset is a public benchmark and may not reflect any live operator's base.
* **Moderate accuracy / modest precision:** 77.2% accuracy and 55.3% precision at the recall-oriented threshold. Only 374 churners are in the test set, so metric estimates carry roughly ±2–3 percentage points of sampling uncertainty.
* **Coarse features:** no usage, support-ticket, competitor-offer, or lifecycle data, and `MonthlyCharges`/`TotalCharges`/`tenure` are collinear, complicating linear interpretation.
* **Single population threshold:** segment-specific thresholds or expected-value optimisation (probability × customer value) may be better for operations.
* **Future work:** gradient boosting (HistGradientBoosting/XGBoost) with probability calibration, cost-sensitive learning, SHAP for local explanations, uplift modelling and randomised controlled trials for retention offers, and drift monitoring with scheduled retraining.

---

## 14. License, attribution, and contact

* **Code and documentation:** [MIT License](LICENSE).
* **Dataset:** IBM Telco Customer Churn sample dataset; see IBM's sample-dataset terms and [`data/README.md`](data/README.md). It is fictional sample data, not live customer records; the MIT license does not supersede any dataset terms.
* **Author:** [Mohamed Irfan S](https://www.linkedin.com/in/mohamed-irfan-529184302/) — B.Tech AI & Data Science '26 · [GitHub](https://github.com/Mohamed1rfan) · [LinkedIn](https://www.linkedin.com/in/mohamed-irfan-529184302/)
* If you find this project useful, a star on GitHub is appreciated.

---

## 15. Repository and publishing updates

* **GitHub repository:** <https://github.com/Mohamed1rfan/telecom-customer-churn-analysis>
* The dataset, trained artifacts, reports and executed notebook are committed so the dashboard works immediately after cloning. `.gitignore` keeps virtual environments, caches, secrets and IDE files out of version control.

For later changes:

```bash
git add .
git commit -m "Describe your change"
git push
```

If you fork the project and publish your own version, update the repository URL in this section and in the Quick start clone command.

