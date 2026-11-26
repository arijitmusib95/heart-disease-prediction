"""Predict heart disease risk for one patient.

Run from the project root:  python src/predict.py
(or import predict_patient() from your own code)
"""
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL = joblib.load(ROOT / "models" / "heart_disease_model.pkl")


def risk_category(p):
    return "Low Risk" if p < 0.30 else "Medium Risk" if p < 0.70 else "High Risk"


def predict_patient(patient: dict):
    proba = MODEL.predict_proba(pd.DataFrame([patient]))[0, 1]
    return {"heart_disease": int(proba >= 0.5),
            "probability": round(float(proba), 4),
            "risk": risk_category(proba)}


if __name__ == "__main__":
    example = {
        "Age": 62, "Gender": "Male", "Cholesterol": 270, "Blood Pressure": 140,
        "Heart Rate": 80, "Smoking": "Former", "Alcohol Intake": "None",
        "Exercise Hours": 2, "Family History": "Yes", "Diabetes": "No",
        "Obesity": "Yes", "Stress Level": 6, "Blood Sugar": 120,
        "Exercise Induced Angina": "No", "Chest Pain Type": "Typical Angina",
    }
    print(predict_patient(example))
