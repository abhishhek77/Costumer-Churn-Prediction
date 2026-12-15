"""Generate a synthetic telecom customer dataset (Telco-style schema).

Swap this out for the real IBM Telco dataset from Kaggle by saving it as
data/churn.csv with the same column names (see README).
"""
import os
import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)
rng = np.random.default_rng(42)
N = 7000

contract = rng.choice(["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.21, 0.24])
internet = rng.choice(["DSL", "Fiber optic", "No"], N, p=[0.34, 0.44, 0.22])
tenure = np.where(contract == "Month-to-month", rng.integers(1, 40, N),
                  rng.integers(6, 73, N))
payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
                     N, p=[0.34, 0.23, 0.22, 0.21])
paperless = rng.choice(["Yes", "No"], N, p=[0.6, 0.4])
senior = rng.choice([0, 1], N, p=[0.84, 0.16])
tech_support = np.where(internet == "No", "No internet service",
                        rng.choice(["Yes", "No"], N, p=[0.35, 0.65]))
online_security = np.where(internet == "No", "No internet service",
                           rng.choice(["Yes", "No"], N, p=[0.35, 0.65]))
streaming = np.where(internet == "No", "No internet service",
                     rng.choice(["Yes", "No"], N, p=[0.45, 0.55]))
base = np.select([internet == "DSL", internet == "Fiber optic"], [45, 85], default=20)
monthly = np.round(base + (streaming == "Yes") * 10 + rng.normal(0, 6, N), 2).clip(18)
total = np.round(monthly * tenure + rng.normal(0, 20, N), 2).clip(18)

# Hidden churn logic (what the model has to discover)
z = (-1.2
     + 1.4 * (contract == "Month-to-month") - 1.1 * (contract == "Two year")
     + 0.7 * (internet == "Fiber optic")
     + 0.6 * (payment == "Electronic check")
     + 0.3 * (paperless == "Yes") + 0.3 * senior
     - 0.6 * (tech_support == "Yes") - 0.5 * (online_security == "Yes")
     - 0.035 * tenure + 0.008 * (monthly - 60))
churn = rng.random(N) < 1 / (1 + np.exp(-z))

df = pd.DataFrame({
    "customerID": [f"C{100000+i}" for i in range(N)],
    "SeniorCitizen": senior, "tenure": tenure, "Contract": contract,
    "InternetService": internet, "TechSupport": tech_support,
    "OnlineSecurity": online_security, "StreamingTV": streaming,
    "PaperlessBilling": paperless, "PaymentMethod": payment,
    "MonthlyCharges": monthly, "TotalCharges": total,
    "Churn": np.where(churn, "Yes", "No"),
})
# Realistic mess: a few blank TotalCharges stored as strings
df["TotalCharges"] = df["TotalCharges"].astype(object)
df.loc[rng.choice(N, 11, replace=False), "TotalCharges"] = " "
df.to_csv("data/churn.csv", index=False)
print(df.shape, "churn rate:", round(churn.mean(), 3))
