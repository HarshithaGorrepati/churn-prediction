"""Churn prediction: cleaning, EDA, model comparison, tuning, evaluation."""
from pathlib import Path
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

out = Path("results"); out.mkdir(exist_ok=True)

# 1. Load and clean
train = pd.read_csv("data/churn-bigml-80.csv").drop_duplicates()
test = pd.read_csv("data/churn-bigml-20.csv")
print("Train/test shape:", train.shape, test.shape)
print("Missing values:", int(train.isna().sum().sum()))

def split(df):
    y = df["Churn"].astype(str).str.lower().eq("true").astype(int)
    # Charges duplicate minutes exactly; State and Area code are left out for simplicity
    drop = ["Churn", "State", "Area code"] + [c for c in df if c.endswith("charge")]
    return df.drop(columns=drop), y

X, y = split(train)
X_test, y_test = split(test)

# 2. EDA (training data only)
y.value_counts().rename({0: "Stayed", 1: "Churned"}).plot.bar(rot=0, title="Class balance")
plt.tight_layout(); plt.savefig(out / "class_balance.png"); plt.close()
plt.figure(figsize=(11, 9))
sns.heatmap(train.select_dtypes("number").corr(), cmap="coolwarm", center=0)
plt.tight_layout(); plt.savefig(out / "correlation.png"); plt.close()
for col in ["International plan", "Voice mail plan", "Customer service calls"]:
    y.groupby(train[col]).mean().plot.bar(rot=0, title=f"Churn rate by {col}")
    plt.tight_layout(); plt.savefig(out / f"churn_by_{col.replace(' ', '_')}.png"); plt.close()

# 3. Preprocessing and models
cat = ["International plan", "Voice mail plan"]
num = [c for c in X if c not in cat]
prep = ColumnTransformer([("cat", OneHotEncoder(drop="if_binary"), cat),
                          ("num", StandardScaler(), num)])
models = {
    "Logistic Regression": (LogisticRegression(max_iter=1000, class_weight="balanced"),
                            {"model__C": [0.01, 0.1, 1, 10]}),
    "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=42),
                      {"model__max_depth": [3, 5, 7, 10], "model__min_samples_leaf": [1, 5, 20]}),
    "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=42),
                      {"model__max_depth": [None, 10, 20], "model__min_samples_leaf": [1, 3, 5],
                       "model__class_weight": [None, "balanced"]}),
}
try:
    from xgboost import XGBClassifier
    models["XGBoost"] = (XGBClassifier(random_state=42, eval_metric="logloss"),
                         {"model__max_depth": [3, 5], "model__learning_rate": [0.05, 0.1],
                          "model__n_estimators": [100, 300]})
except Exception:
    print("xgboost not installed, skipping")

cv = StratifiedKFold(5, shuffle=True, random_state=42)
pipes = {n: Pipeline([("prep", prep), ("model", m)]) for n, (m, _) in models.items()}
scores = {n: cross_val_score(p, X, y, cv=cv, scoring="f1").mean() for n, p in pipes.items()}
best_name = max(scores, key=scores.get)

# 4. Tune the best model (chosen by cross-validation, not by test data)
search = GridSearchCV(pipes[best_name], models[best_name][1], cv=cv, scoring="f1", n_jobs=-1)
search.fit(X, y)

# 5. Evaluate on the untouched test file
rows = []
fitted = {n: p.fit(X, y) for n, p in pipes.items()}
fitted[f"{best_name} (tuned)"] = search.best_estimator_
for name, m in fitted.items():
    pred = m.predict(X_test)
    rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
                 "Precision": precision_score(y_test, pred, zero_division=0),
                 "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred)})
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Stayed", "Churned"])
    plt.title(name); plt.tight_layout()
    plt.savefig(out / f"cm_{name.replace(' ', '_')}.png"); plt.close()
table = pd.DataFrame(rows).round(3)
table.to_csv(out / "metrics.csv", index=False)
print(table.to_string(index=False))
print("Best:", best_name, search.best_params_)

# 6. Feature importance
imp = permutation_importance(search.best_estimator_, X_test, y_test, scoring="f1",
                             n_repeats=10, random_state=42)
pd.Series(imp.importances_mean, index=X.columns).sort_values().plot.barh(
    title="Feature importance (drop in F1)", figsize=(9, 6))
plt.tight_layout(); plt.savefig(out / "feature_importance.png"); plt.close()

joblib.dump({"model": search.best_estimator_, "name": best_name,
             "defaults": X.mode().iloc[0].to_dict()}, "model.joblib")
print("Saved model.joblib and results/")
