# Models — Trained Artifacts

Trained scikit-learn pipelines are saved with Joblib. Each artifact contains the **fitted preprocessor and classifier together**, so preprocessing is always applied identically at inference time.

## Artifacts

| File | Size | Contents |
|---|---:|---|
| `logistic_regression.joblib` | ~2.5 KB | `Pipeline(steps=[("preprocessor", ColumnTransformer), ("classifier", LogisticRegression)])` |
| `random_forest.joblib` | ~2.9 MB | `Pipeline(steps=[("preprocessor", ColumnTransformer), ("classifier", RandomForestClassifier)])` |
| `model_metadata.json` | ~6 KB | Feature lists, best hyperparameters, CV scores, OOF scores, decision thresholds, encoded feature names, best model key |

The committed artifacts let the Streamlit dashboard and CP1 inference helper run immediately after cloning. Regenerate them at any time with `python -m src.run_pipeline` or `python -m src.model_training` (deterministic, `random_state=42`).

## Preprocessing pipeline

* **Numeric** (`tenure`, `MonthlyCharges`, `TotalCharges`): median imputation → `StandardScaler`.
* **Categorical** (16 columns, including `SeniorCitizen` treated as a category): most-frequent imputation → `OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)`.
* **Result:** 30 encoded features (3 numeric + 27 dummies).

Imputers, scaler, and encoder are fitted **inside each cross-validation fold** and once more on the full training split for the final estimator. The test set is not used at any fitting stage.

## Tuning and model selection

Both models use `class_weight="balanced"` and were tuned with **5-fold `StratifiedKFold(shuffle=True, random_state=42)`** on the 5,634-row training split, scoring by **ROC-AUC**. The test set (1,409 rows) was untouched until final evaluation.

| | Logistic Regression | Random Forest |
|---|---|---|
| Search | `GridSearchCV` over `C` | `RandomizedSearchCV`, 30 candidates |
| Best parameters | `C = 10.0` | `n_estimators = 500`, `min_samples_split = 2`, `min_samples_leaf = 8`, `max_features = 0.3`, `max_depth = 8`, `class_weight = balanced` |
| Mean CV ROC-AUC | 0.8462 ± 0.0127 | **0.8474 ± 0.0113** |
| OOF ROC-AUC | 0.8457 | **0.8468** |
| Decision threshold | 0.60 | 0.56 |

**Decision thresholds** were chosen by maximising F1-score on 5-fold out-of-fold **training** probabilities (`cross_val_predict`) — never on the test set. The probability is compared with the stored threshold to produce the hard churn/stay label.

**CV-selected best model:** Random Forest (higher mean CV ROC-AUC).

## Held-out test performance (1,409 customers, 374 churners)

| Model | Threshold | Accuracy | Precision | Recall | F1-score | ROC-AUC | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.60 | 0.7630 | 0.5408 | 0.7086 | 0.6134 | 0.8408 | 0.7826 |
| Random Forest | 0.56 | **0.7722** | **0.5535** | **0.7326** | **0.6306** | **0.8452** | **0.7865** |

All values are computed from actual predictions; full reports are in `reports/metrics/`.

## Loading a model

```python
import joblib
import pandas as pd
from src.config import MODELS_DIR
from src.inference import load_inference_artifacts, predict_churn

models, metadata = load_inference_artifacts()
model = models["random_forest"]           # pipeline: raw 19-feature DataFrame -> probability
metadata["models"]["random_forest"]["threshold"]  # 0.56

customer = {
    "gender": "Female", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0, "TotalCharges": 190.0,
}
result = predict_churn(customer)          # probability, label, risk band, threshold
```

The input must be a DataFrame with the **raw** feature columns in their original form; the saved pipeline handles imputation, scaling, and encoding internally. See `src/inference.py` for validation rules.

## Compatibility and caveats

* Trained with the pinned versions in `requirements.txt` (Python 3.14.6, scikit-learn 1.9.0, pandas 3.0.3, numpy 2.5.1, joblib 1.5.3). Loading Joblib artifacts across major scikit-learn versions may emit warnings or fail; re-run `python -m src.model_training` in a fresh environment if needed.
* Predictions are statistical estimates of churn **probability** from observational patterns. They are not causal effects and not guarantees. At the selected thresholds the models deliberately favour recall over precision, so roughly 45% of flagged customers are expected false positives on this test set.
* Accuracy on the test set is 77.2% (Random Forest), below the ~84% figure mentioned in the project brief. ROC-AUC (0.845) is at that level; see the root README for a transparent discussion. No test-set tuning was performed to chase a target number.
