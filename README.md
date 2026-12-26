# Customer Churn Prediction

Predicts whether a telecom customer is likely to discontinue the service.

## Run
1. Put `churn-bigml-80.csv` and `churn-bigml-20.csv` in `data/`.
2. `pip install -r requirements.txt`
3. `python train.py`
4. `streamlit run app.py`

## How it works
- **Data:** the 80% file is used for training, the 20% file only for final testing.
- **Cleaning:** duplicates removed, missing values checked. Charge columns are dropped because they are calculated from minutes. State and Area code are left out to keep the model and form simple.
- **Preprocessing:** plan columns are encoded, numeric columns scaled, all inside one pipeline so no test information leaks into training.
- **EDA:** class balance, correlations, churn rate by plan and service calls (see `results/`).
- **Models:** Logistic Regression, Decision Tree, Random Forest, XGBoost, compared by 5-fold cross-validated F1. F1 is used because churners are the minority, so accuracy alone can mislead.
- **Optimisation:** grid search on the best model.
- **Evaluation:** accuracy, precision, recall, F1 and confusion matrices (`results/metrics.csv`, `results/cm_*.png`).
- **Important features:** permutation importance (`results/feature_importance.png`).

## Results (test file, 667 customers)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.777 | 0.364 | 0.758 | 0.491 |
| Decision Tree | 0.919 | 0.716 | 0.716 | 0.716 |
| Random Forest | 0.945 | 0.953 | 0.642 | 0.767 |
| XGBoost | 0.960 | 0.925 | 0.779 | 0.846 |
| XGBoost (tuned) | 0.957 | 0.934 | 0.747 | 0.830 |

- XGBoost had the best cross-validated F1, so it was selected and tuned. The app uses the tuned model.
- Tuning did not improve the test score (F1 0.846 before, 0.830 after).
- Only 14.6% of training customers churned, so F1 and recall matter more than accuracy.
- Churn rate with an international plan is 43.7%, without it 11.3%.
- Churn rate with 4 or more service calls is 52.9%, otherwise 11.3%.
- Important features: see results/feature_importance.png.