# main.py

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI(title="ATM Fraud Detection API")

# Mount static and template directories
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Load model
model_path = os.path.join("model", "fraud_model.pkl")
model = joblib.load(model_path)

# Input schema
class Transaction(BaseModel):
    transaction_amount: float
    account_balance: float
    transaction_hour: int
    num_transactions_today: int
    card_swipes_last_24h: int

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
def predict_fraud(txn: Transaction):
    data = np.array([[
        txn.transaction_amount,
        txn.account_balance,
        txn.transaction_hour,
        txn.num_transactions_today,
        txn.card_swipes_last_24h
    ]])

    prediction = model.predict(data)[0]
    result = "🚨 Fraudulent Transaction" if prediction == 1 else "✅ Legit Transaction"
    return {"prediction": int(prediction), "result": result}
