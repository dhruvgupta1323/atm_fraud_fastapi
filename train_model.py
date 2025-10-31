# train_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# ---- Create synthetic dataset ----
np.random.seed(42)
n = 1500

data = pd.DataFrame({
    "transaction_amount": np.random.uniform(100, 100000, n),
    "account_balance": np.random.uniform(1000, 500000, n),
    "transaction_hour": np.random.randint(0, 24, n),
    "num_transactions_today": np.random.randint(1, 25, n),
    "card_swipes_last_24h": np.random.randint(0, 15, n)
})

# Fraud logic (no ATM distance)
data["fraud"] = np.where(
    (data["transaction_amount"] > 70000)
    | ((data["transaction_hour"] >= 22) | (data["transaction_hour"] <= 5))
    | (data["num_transactions_today"] > 15)
    | (data["card_swipes_last_24h"] > 10),
    1, 0
)

# Train-test split
X = data.drop("fraud", axis=1)
y = data["fraud"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=120, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "model/fraud_model.pkl")
print("✅ Model trained and saved successfully at model/fraud_model.pkl")
