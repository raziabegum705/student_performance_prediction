"""
app.py
FastAPI inference service for Student Performance Prediction.

Run:
  pip install fastapi uvicorn
  uvicorn app:app --reload --port 8000

Endpoints:
  GET  /              → health check
  POST /predict       → single student risk score
  POST /predict/batch → batch CSV scoring
  GET  /metrics       → model evaluation metrics
"""
import os, json
from typing import Optional
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from predict import predict_student, DEMO_STUDENT

MODEL_FILE   = "model.joblib"
METRICS_FILE = "metrics.json"

app = FastAPI(
    title="Student Performance Prediction API",
    description="Predict student pass/fail risk and surface targeted interventions.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once at startup
_model = None

def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_FILE):
            raise HTTPException(status_code=503, detail="Model not found. Run train.py first.")
        _model = joblib.load(MODEL_FILE)
    return _model


class StudentInput(BaseModel):
    prior_gpa:           float = Field(..., ge=0, le=4,   description="Prior semester GPA (0-4)")
    attendance_pct:      float = Field(..., ge=0, le=100, description="Attendance percentage")
    quiz_avg:            float = Field(..., ge=0, le=100, description="Average quiz score")
    assign_avg:          float = Field(..., ge=0, le=100, description="Average assignment score")
    midterm:             float = Field(..., ge=0, le=100, description="Midterm exam score")
    study_hours_wk:      float = Field(..., ge=0, le=80,  description="Study hours per week")
    on_time_submit_pct:  float = Field(..., ge=0, le=100, description="On-time submission %")
    lms_logins_wk:       float = Field(..., ge=0, le=50,  description="LMS logins per week")
    forum_posts:         float = Field(0,   ge=0,          description="Forum posts this semester")
    commute_min:         float = Field(30,  ge=0, le=300,  description="Daily commute (minutes)")
    gender:              str   = Field("M",                description="M / F / Other")
    school_type:         str   = Field("Govt",             description="Govt / Private / Online")
    parent_edu:          str   = Field("UG",               description="None / HS / UG / PG")


@app.get("/", tags=["Health"])
def health():
    return {"status": "ok", "model_loaded": os.path.exists(MODEL_FILE)}


@app.post("/predict", tags=["Inference"])
def predict(student: StudentInput):
    model = get_model()
    result = predict_student(student.model_dump(), model)
    return result


@app.post("/predict/demo", tags=["Inference"])
def predict_demo():
    model = get_model()
    result = predict_student(DEMO_STUDENT, model)
    return {"input": DEMO_STUDENT, **result}


@app.get("/metrics", tags=["Model"])
def get_metrics():
    if not os.path.exists(METRICS_FILE):
        raise HTTPException(status_code=404, detail="metrics.json not found. Run train.py.")
    with open(METRICS_FILE) as f:
        return json.load(f)
