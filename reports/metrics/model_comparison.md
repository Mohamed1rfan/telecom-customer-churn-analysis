| Model | Threshold | Accuracy | Precision | Recall | F1-score | ROC-AUC | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.60 | 0.7630 | 0.5408 | 0.7086 | 0.6134 | 0.8408 | 0.8462 |
| Random Forest | 0.56 | **0.7722** | **0.5535** | **0.7326** | **0.6306** | **0.8452** | 0.8474 |

*Test set: 1,409 customers (20% stratified hold-out, random_state=42). Bold marks the higher value for each metric. Thresholds were selected on out-of-fold training predictions; the test set was not used for tuning.*
