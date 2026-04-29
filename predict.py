"""
predict.py
Run predictions on a single student or a batch CSV.

Usage:
  python predict.py                        # runs demo prediction
  python predict.py --csv students.csv     # batch predict all rows
"""
import argparse, os, json
import pandas as pd
import joblib

MODEL_FILE = "model.joblib"

INTERVENTIONS = {
    "attendance_pct":       ("Low attendance",     "Schedule mandatory check-ins; assign a peer-buddy system."),
    "quiz_avg":             ("Weak quiz scores",   "Assign micro-quizzes + spaced-repetition flashcards."),
    "assign_avg":           ("Low assignment avg", "Deadline reminders + TA office hours booking."),
    "midterm":              ("Low midterm score",  "Remedial sessions before final; practice papers."),
    "study_hours_wk":       ("Few study hours",    "Build a weekly study timetable with 2-hour blocks."),
    "lms_logins_wk":        ("Low LMS activity",   "Push notifications; gamified login streaks."),
    "on_time_submit_pct":   ("Late submissions",   "Calendar integrations; penalty-waiver plan."),
    "prior_gpa":            ("Low prior GPA",      "Academic counselling; summer bridging course."),
}

THRESHOLDS = {
    "attendance_pct": 70,
    "quiz_avg": 55,
    "assign_avg": 55,
    "midterm": 50,
    "study_hours_wk": 6,
    "lms_logins_wk": 3,
    "on_time_submit_pct": 65,
    "prior_gpa": 2.5,
}


def risk_label(prob: float) -> str:
    if prob < 0.30: return "Low Risk ✅"
    if prob < 0.60: return "Moderate Risk ⚠️"
    return "High Risk 🔴"


def get_interventions(student: dict) -> list:
    flags = []
    for col, threshold in THRESHOLDS.items():
        val = student.get(col)
        if val is not None and float(val) < threshold:
            label, action = INTERVENTIONS[col]
            flags.append({"flag": label, "action": action, "value": round(float(val), 2), "threshold": threshold})
    return flags


def predict_student(student: dict, model=None) -> dict:
    if model is None:
        if not os.path.exists(MODEL_FILE):
            raise FileNotFoundError("model.joblib not found. Run train.py first.")
        model = joblib.load(MODEL_FILE)

    row = pd.DataFrame([student])
    # Drop columns that are not features
    for col in ["student_id", "final_score", "final_grade_band", "passed"]:
        if col in row.columns:
            row = row.drop(columns=[col])

    proba = float(model.predict_proba(row)[0, 1])
    label = int(proba >= 0.5)
    interventions = get_interventions(student)

    return {
        "risk_probability": round(proba, 4),
        "at_risk": bool(label),
        "risk_label": risk_label(proba),
        "interventions": interventions,
    }


def batch_predict(csv_path: str):
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError("model.joblib not found. Run train.py first.")

    model = joblib.load(MODEL_FILE)
    df = pd.read_csv(csv_path)

    results = []
    for _, row in df.iterrows():
        res = predict_student(row.to_dict(), model)
        results.append({
            "student_id": row.get("student_id", "?"),
            "risk_probability": res["risk_probability"],
            "at_risk": res["at_risk"],
            "risk_label": res["risk_label"],
            "n_flags": len(res["interventions"]),
        })

    result_df = pd.DataFrame(results)
    out_path = "predictions.csv"
    result_df.to_csv(out_path, index=False)
    print(f"✅ Predictions saved → {out_path}")
    print(result_df.head(10).to_string(index=False))
    return result_df


DEMO_STUDENT = {
    "prior_gpa": 2.4,
    "attendance_pct": 62,
    "quiz_avg": 48,
    "assign_avg": 52,
    "midterm": 45,
    "study_hours_wk": 4,
    "on_time_submit_pct": 60,
    "lms_logins_wk": 2,
    "forum_posts": 0,
    "commute_min": 50,
    "gender": "M",
    "school_type": "Govt",
    "parent_edu": "HS",
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Path to CSV for batch prediction")
    args = parser.parse_args()

    if args.csv:
        batch_predict(args.csv)
    else:
        print("── Demo: Single Student Prediction ─────────────────────────")
        result = predict_student(DEMO_STUDENT)
        print(json.dumps(result, indent=2))
