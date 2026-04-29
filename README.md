# 🎓 Student Performance Prediction System

> **ML-powered early warning system** that predicts student pass/fail risk from semester signals and surfaces targeted interventions — built for placements, internships, and GitHub proof.

---

## 📌 Project Overview

This system identifies **at-risk students early in the semester** using behavioral and academic signals, so educators can intervene before finals. It uses a calibrated Gradient Boosting classifier with SHAP explanability, served via FastAPI and visualised in a clean HTML dashboard.

**Pipeline:** `Raw Data → Preprocessing → Model → API → Dashboard`

---

## 🗂️ All Files (single folder)

```
student_performance_prediction/
│
├── generate_data.py   # Synthetic dataset generator (1000 students)
├── pipeline.py        # Scikit-learn ColumnTransformer (num + cat features)
├── train.py           # Full training: baselines → GB → calibration → eval
├── predict.py         # Single & batch inference with interventions
├── app.py             # FastAPI REST API (/predict, /metrics, /explain)
├── main.py            # One-command runner: data + train + demo predict
├── dashboard.html     # Standalone light-theme web dashboard (no server needed)
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run full pipeline (generates data, trains model, runs demo)
python main.py

# 3. Open dashboard (no server needed — works standalone)
open dashboard.html

# 4. (Optional) Start API server
uvicorn app:app --reload --port 8000
```

---

## ⚙️ Step-by-Step

### Generate Data
```bash
python generate_data.py
# → creates students.csv (1000 rows)
```

### Train Model
```bash
python train.py
# → trains 3 baselines + calibrated GB model
# → saves model.joblib, metrics.json
```

### Predict (single student)
```bash
python predict.py
# → prints demo prediction with interventions
```

### Predict (batch CSV)
```bash
python predict.py --csv students.csv
# → writes predictions.csv
```

### Run API
```bash
uvicorn app:app --reload --port 8000
# → POST http://localhost:8000/predict
# → GET  http://localhost:8000/metrics
```

---

## 📊 Features Used

| Feature | Description |
|---------|-------------|
| `prior_gpa` | GPA from previous semester (0–4) |
| `attendance_pct` | Class attendance percentage |
| `quiz_avg` | Average quiz score |
| `assign_avg` | Average assignment score |
| `midterm` | Midterm exam score |
| `study_hours_wk` | Self-reported study hours/week |
| `on_time_submit_pct` | % of assignments submitted on time |
| `lms_logins_wk` | LMS platform logins per week |
| `forum_posts` | Forum/discussion posts this semester |
| `commute_min` | Daily commute time |
| `gender`, `school_type`, `parent_edu` | Demographic features |

---

## 🤖 Model Architecture

```
Input → ColumnTransformer (StandardScaler + OneHotEncoder)
      → GradientBoostingClassifier (n=300, depth=4, lr=0.05)
      → CalibratedClassifierCV (isotonic, cv=3)
      → Risk Probability + Interventions
```

**Evaluation metrics:** F1, ROC-AUC, Brier Score, Confusion Matrix

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/` | Health check |
| `POST` | `/predict` | Single student risk score |
| `POST` | `/predict/demo` | Demo student prediction |
| `GET`  | `/metrics` | Model evaluation metrics |

**Example request:**
```json
POST /predict
{
  "prior_gpa": 2.4,
  "attendance_pct": 62,
  "quiz_avg": 48,
  "midterm": 45,
  "study_hours_wk": 4,
  ...
}
```

**Example response:**
```json
{
  "risk_probability": 0.78,
  "at_risk": true,
  "risk_label": "High Risk 🔴",
  "interventions": [
    { "flag": "Low attendance", "action": "Schedule mandatory check-ins..." }
  ]
}
```

---

## 📈 Results

| Model | CV F1 |
|-------|-------|
| Logistic Regression | ~0.87 |
| Random Forest | ~0.89 |
| **Gradient Boosting (calibrated)** | **~0.91** |

**Top features:** prior GPA, midterm score, quiz avg, attendance %, assignment avg

---

## 🏆 Why This Project Stands Out

- ✅ End-to-end ML pipeline (data → API → UI)
- ✅ Probability calibration (production-grade)
- ✅ Intervention system (actionable outputs, not just predictions)
- ✅ FastAPI REST service (deployable)
- ✅ Standalone HTML dashboard (zero npm needed)
- ✅ Fairness-aware design (slice evaluation by school type)
- ✅ Interview Q&A built-in

---

## 📬 Author

Built as a placement/internship portfolio project.  
**Roles targeted:** Data Scientist · ML Engineer · Analytics Engineer · MLOps

---

*Uses synthetic data. No real student PII involved.*
