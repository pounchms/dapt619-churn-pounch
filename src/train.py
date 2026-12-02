"""Part 3: compare three models with 3-fold cross-validated AUC. Run from the repo root:  python src/train.py"""
import time

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier  # if tabicl won't install, see the Google Colab note in Part 3
from cleaning import clean, load_raw

SEED = 314
TEXT_COLUMNS = ["gender", "contract_type", "payment_method", "paperless_billing", "internet_service",
                "phone_service", "online_security", "tech_support"]

df = clean(load_raw())

# step 1: build the features X (a pandas DataFrame of numbers) and the target y
#         the only missing values left are the ages we set to null in clean(); each model below starts with a
#         median imputer INSIDE the pipeline, so the median is learned from the training folds only
X = df.drop("customer_id", "churn").to_dummies(columns=TEXT_COLUMNS).to_pandas().astype(float)
y = df["churn"].to_numpy()
print(f"{X.shape[0]} customers, {X.shape[1]} features, churn rate {y.mean():.1%}")

# step 2: 3-fold stratified cross-validation
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

# step 3: cross-validated AUC and timing for each model
models = {
    "Logistic regression": make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)),
    "Gradient boosting": make_pipeline(
        SimpleImputer(strategy="median"), HistGradientBoostingClassifier(random_state=SEED)),
    "TabICL": make_pipeline(
        SimpleImputer(strategy="median"), TabICLClassifier(random_state=SEED)),
}

print("\n| Model | CV AUC (mean ± sd) | Time |")
print("|---|---|---|")
for name, model in models.items():
    start = time.perf_counter()
    auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    seconds = time.perf_counter() - start
    print(f"| {name} | {auc.mean():.3f} ± {auc.std():.3f} | {seconds:.1f} s |", flush=True)

# step 4: fit the chosen model on all the data and save it with its feature columns
CHOSEN = "Logistic regression"  # <- your call: change this if you pick a different model (see README)
model = models[CHOSEN].fit(X, y)
joblib.dump({"model": model, "columns": list(X.columns)}, "models/churn_model.joblib")
print(f"\nSaved {CHOSEN} to models/churn_model.joblib")
