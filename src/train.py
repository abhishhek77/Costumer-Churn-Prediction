"""Train, compare and evaluate churn models; choose a cost-based threshold."""
import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             ConfusionMatrixDisplay, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Business assumptions (edit these!)
RETENTION_OFFER_COST = 20      # cost of a discount/call per contacted customer
CUSTOMER_VALUE_SAVED = 300     # value of keeping a customer who would have left
OFFER_SUCCESS_RATE = 0.5       # fraction of true churners the offer actually saves

for d in ("models", "reports"):
    os.makedirs(d, exist_ok=True)

# ---------- 1. Load & clean ----------
df = pd.read_csv("data/churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
y = (df.pop("Churn") == "Yes").astype(int)
df = df.drop(columns="customerID")

# Feature engineering
df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
df["IsNewCustomer"] = (df["tenure"] <= 6).astype(int)

num = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend"]
cat = list(df.select_dtypes(exclude="number").columns)
pre = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
], remainder="passthrough")

X_train, X_test, y_train, y_test = train_test_split(
    df, y, test_size=0.2, stratify=y, random_state=42)

# ---------- 2. Compare models with cross-validation ----------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced",
                                            random_state=42, n_jobs=-1),
    "Gradient Boosting": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05,
                                                        random_state=42),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
results = {}
for name, m in models.items():
    pipe = Pipeline([("pre", pre), ("model", m)])
    s = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    results[name] = (s.mean(), s.std())
    print(f"{name:22s} CV ROC-AUC = {s.mean():.3f} +/- {s.std():.3f}")

best_name = max(results, key=lambda k: results[k][0])
print("Best:", best_name)
best = Pipeline([("pre", pre), ("model", models[best_name])]).fit(X_train, y_train)

# ---------- 3. Test-set evaluation ----------
proba = best.predict_proba(X_test)[:, 1]
roc, pr = roc_auc_score(y_test, proba), average_precision_score(y_test, proba)
print(f"\nTest ROC-AUC {roc:.3f} | PR-AUC {pr:.3f}")

# ---------- 4. Business-driven threshold ----------
thresholds = np.linspace(0.05, 0.95, 91)
profits = []
for t in thresholds:
    flag = proba >= t
    tp = (flag & (y_test == 1)).sum()
    profits.append(tp * OFFER_SUCCESS_RATE * CUSTOMER_VALUE_SAVED - flag.sum() * RETENTION_OFFER_COST)
best_t = float(thresholds[int(np.argmax(profits))])
flag = proba >= best_t
contact_all = y_test.sum() * OFFER_SUCCESS_RATE * CUSTOMER_VALUE_SAVED - len(y_test) * RETENTION_OFFER_COST
print(f"Profit-optimal threshold {best_t:.2f} -> net profit ${max(profits):,.0f} on test set "
      f"(vs ${contact_all:,.0f} contacting everyone, $0 doing nothing)")
print(classification_report(y_test, flag, target_names=["Stay", "Churn"]))

# ---------- 5. Plots ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].plot(thresholds, profits); ax[0].axvline(best_t, ls="--", c="r")
ax[0].set(title="Net profit vs. decision threshold", xlabel="Threshold", ylabel="Profit ($)")
ConfusionMatrixDisplay.from_predictions(y_test, flag, ax=ax[1], colorbar=False)
ax[1].set_title(f"Confusion matrix @ {best_t:.2f}")
imp = permutation_importance(best, X_test, y_test, n_repeats=8, scoring="roc_auc",
                             random_state=42, n_jobs=-1)
order = imp.importances_mean.argsort()[-8:]
ax[2].barh(X_test.columns[order], imp.importances_mean[order])
ax[2].set(title="Top drivers of churn (permutation importance)", xlabel="Drop in ROC-AUC")
plt.tight_layout(); plt.savefig("reports/evaluation.png", dpi=130)

# ---------- 6. Save ----------
joblib.dump(best, "models/churn_model.joblib")
json.dump({"model": best_name, "test_roc_auc": roc, "test_pr_auc": pr, "threshold": best_t,
           "cv": {k: v[0] for k, v in results.items()},
           "top_features": list(X_test.columns[imp.importances_mean.argsort()[::-1][:5]]),
           "max_profit": float(max(profits)), "contact_all_profit": float(contact_all),
           "assumptions": {"offer_cost": RETENTION_OFFER_COST, "value": CUSTOMER_VALUE_SAVED,
                           "success_rate": OFFER_SUCCESS_RATE}},
          open("models/metrics.json", "w"), indent=2)
