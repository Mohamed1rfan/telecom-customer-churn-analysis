# Data — IBM Telco Customer Churn

## Source

| Property | Value |
|---|---|
| Dataset | Telco Customer Churn (sample dataset published by IBM) |
| Direct URL | <https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv> |
| Mirror / documentation | <https://www.ibm.com/communities/analytics/watson-analytics-blog/guide-to-sample-datasets/> (IBM sample datasets) |
| Local file | `data/telco_customer_churn.csv` (included in this repository) |
| Size on disk | 970,457 bytes |
| Rows × columns | 7,043 × 21 |
| SHA-256 | `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` |
| Task | Predict `Churn` (binary classification) |

The raw CSV is committed so the project runs immediately after cloning. The downloader verifies the SHA-256 checksum above before saving.

## Download / refresh

```bash
# from the repository root; verifies checksum and skips if already valid
python -m src.download_data

# force a fresh download
python -m src.download_data --force
```

Manual download (if you are offline or the URL changes):

1. Open the direct URL in a browser and save the file as `telco_customer_churn.csv` into this `data/` folder.
2. Confirm its SHA-256 matches the value above, e.g. `certutil -hashfile data\telco_customer_churn.csv SHA256` on Windows or `sha256sum data/telco_customer_churn.csv` on macOS/Linux.
3. Continue with `python -m src.run_pipeline`.

## Schema

| Column | Raw type | Role | Notes |
|---|---|---|---|
| `customerID` | string | Identifier | Dropped before modelling (unique per row, no predictive value) |
| `gender` | string | Categorical feature | `Female`, `Male` |
| `SeniorCitizen` | integer (0/1) | Categorical feature | Treated as a category, not a linear number |
| `Partner`, `Dependents` | string | Categorical features | `Yes`, `No` |
| `tenure` | integer | Numeric feature | Months with the company (0–72) |
| `PhoneService`, `PaperlessBilling` | string | Categorical features | `Yes`, `No` |
| `MultipleLines` | string | Categorical feature | `Yes`, `No`, `No phone service` |
| `InternetService` | string | Categorical feature | `DSL`, `Fiber optic`, `No` |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | string | Categorical features | `Yes`, `No`, `No internet service` |
| `Contract` | string | Categorical feature | `Month-to-month`, `One year`, `Two year` |
| `PaymentMethod` | string | Categorical feature | `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)` |
| `MonthlyCharges` | float | Numeric feature | Current monthly bill in USD |
| `TotalCharges` | string → float | Numeric feature | Lifetime charges in USD; stored as text in the raw file |
| `Churn` | string | **Target** | `Yes` = churned (encoded as `1`), `No` = retained (`0`) |

## Data quality findings

* **No duplicate rows** and **no duplicate customer IDs**.
* **No pandas `NaN` cells** in the raw CSV.
* **`TotalCharges` is text** in the raw file and contains **11 blank strings** (a single space each). All 11 belong to customers with `tenure = 0` — they have not been billed yet — so they are treated as structural zeros (`0.0`). The cleaning report records this explicitly.
* **Class imbalance:** 1,869 churned customers (26.54%) vs 5,174 retained (73.46%). Accuracy alone is therefore misleading; the models use balanced class weights and report precision, recall, F1, and ROC-AUC alongside accuracy.
* **Service encoding:** add-on columns use the value `No internet service` (or `No phone service` for `MultipleLines`) rather than `No`. All categories are treated as valid categorical levels.

## Usage terms and citation

The dataset is a public IBM sample dataset widely used for churn analytics education. It describes a fictional telecommunications company; it is **not** live customer data. Review IBM's sample-dataset terms before redistributing or using it commercially. When citing it, reference IBM's "Telco Customer Churn" sample dataset and the IBM watson-analytics sample datasets page. The project code is licensed under the MIT License (see the repository root `LICENSE`); that license does not supersede any terms attached to the dataset.
