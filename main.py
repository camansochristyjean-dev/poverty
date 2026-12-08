import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="ISLE Poverty & Decent Work Analytics API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = os.path.join("..", "ml_pipeline", "models")
DATA_PATH = os.path.join("..", "data", "Integrated_Survey_on_Labor_and_Employment_Cleaned.csv")
OUTPUT_DIR = os.path.join("..", "ml_pipeline", "outputs")

class WorkerProfile(BaseModel):
    age: int
    sex: str
    city_municipality: int
    industry: str
    occupation: str
    educational_attainment: str
    employment_status: str
    hours_worked_per_week: int

def load_artifacts():
    if not os.path.exists(os.path.join(MODEL_DIR, "scaler.joblib")):
        return None, None, None
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.joblib"))
    models = {
        key: joblib.load(os.path.join(MODEL_DIR, f"best_{key}.joblib"))
        for key in ["poverty", "fair_income", "social_protection", "decent_hours", "training"]
    }
    return scaler, encoders, models

@app.get("/api/v1/health")
def health_check():
    return {"status": "online", "service": "ISLE Poverty & Decent Work API"}

@app.get("/api/v1/descriptive")
def get_descriptive_analytics():
    df = pd.read_csv(DATA_PATH)
    df["Salary_Num"] = df["Monthly_Salary_PHP"].astype(str).str.replace(",", "").astype(float)
    
    regional = (
        df.groupby("City_Municipality")["Salary_Num"]
        .mean()
        .round(2)
        .reset_index()
        .rename(columns={"Salary_Num": "avg_salary"})
        .to_dict(orient="records")
    )
    employment = df["Employment_Status"].value_counts().to_dict()
    scatter = df[["Hours_Worked_Per_Week", "Salary_Num", "Sex", "With_SSS_PhilHealth_PagIBIG"]].to_dict(orient="records")
    
    return {
        "total_records": len(df),
        "regional_bar_data": regional,
        "employment_donut_data": employment,
        "salary_hours_scatter": scatter
    }

@app.get("/api/v1/evaluation")
def get_model_evaluation():
    matrix_path = os.path.join(OUTPUT_DIR, "comparison_matrix.csv")
    if not os.path.exists(matrix_path):
        raise HTTPException(status_code=404, detail="Run ml_pipeline/train_models.py first.")
    df_matrix = pd.read_csv(matrix_path)
    return {"comparison_matrix": df_matrix.to_dict(orient="records")}

@app.post("/api/v1/predict")
def predict_worker_status(profile: WorkerProfile):
    scaler, encoders, models = load_artifacts()
    if models is None:
        raise HTTPException(status_code=503, detail="Models not trained yet. Run train_models.py first.")
    
    def safe_encode(col_name, val):
        le = encoders[col_name]
        return int(le.transform([val])[0]) if val in le.classes_ else 0

    features = np.array([[
        profile.age,
        safe_encode("Sex", profile.sex),
        profile.city_municipality,
        safe_encode("Industry", profile.industry),
        safe_encode("Occupation", profile.occupation),
        safe_encode("Educational_Attainment", profile.educational_attainment),
        safe_encode("Employment_Status", profile.employment_status),
        profile.hours_worked_per_week
    ]])
    scaled = scaler.transform(features)
    
    results = {}
    for key, model in models.items():
        pred = int(model.predict(scaled)[0])
        prob = float(model.predict_proba(scaled)[0][1])
        results[key] = {"prediction": pred, "probability": round(prob, 4)}
        
    return {"status": "success", "predictions": results}
