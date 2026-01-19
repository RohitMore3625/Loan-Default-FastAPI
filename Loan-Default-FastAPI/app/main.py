from fastapi import FastAPI
import joblib
from app.schemas import LoanInput
from app.preprocess import preprocess_input

app = FastAPI(
    title="Loan Default Prediction API",
    version="1.0",
    description="End-to-end ML deployment using FastAPI"
)

# Load ML artifacts
model = joblib.load("model/loan_default_model.pkl")
scaler = joblib.load("model/scaler.pkl")
encoders = joblib.load("model/encoders.pkl")

@app.get("/")
def home():
    return {"status": "API is running successfully"}

@app.post("/predict")
def predict(data: LoanInput):
    try:
        processed_data = preprocess_input(data.dict(), encoders, scaler)
    except ValueError as e:
        return {"error": str(e)}


    prediction = model.predict(processed_data)[0]
    probability = model.predict_proba(processed_data)[0][1]

    return {
        "loan_default": int(prediction),
        "default_probability": round(float(probability), 3)
    }
