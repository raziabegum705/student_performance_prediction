"""
main.py
One-command runner: generate data → train model → demo prediction → print summary.

Run: python main.py
"""
import json
from generate_data import *  # creates students.csv
from train import train_and_evaluate
from predict import predict_student, DEMO_STUDENT

if __name__ == "__main__":
    print("\n" + "═" * 60)
    print("  🎓 Student Performance Prediction System")
    print("═" * 60)

    # Step 1: Generate data
    print("\n[1/3] Generating synthetic student data...")

    # Step 2: Train model
    print("\n[2/3] Training model...\n")
    model, metrics = train_and_evaluate()

    # Step 3: Demo prediction
    print("\n[3/3] Running a demo prediction...")
    result = predict_student(DEMO_STUDENT, model)

    print("\n── Demo Student Profile ─────────────────────────────────────")
    for k, v in DEMO_STUDENT.items():
        print(f"  {k:<25} {v}")

    print("\n── Prediction Result ────────────────────────────────────────")
    print(f"  Risk Probability  : {result['risk_probability']*100:.1f}%")
    print(f"  Risk Label        : {result['risk_label']}")
    print(f"  At Risk           : {result['at_risk']}")

    if result["interventions"]:
        print("\n── Recommended Interventions ────────────────────────────────")
        for i, inv in enumerate(result["interventions"], 1):
            print(f"  {i}. [{inv['flag']}] {inv['action']}")

    print("\n── Model Performance Summary ────────────────────────────────")
    print(f"  ROC-AUC : {metrics['roc_auc']}")
    print(f"  F1      : {metrics['f1']}")
    print(f"  Brier   : {metrics['brier']}")

    print("\n" + "═" * 60)
    print("  ✅ All done! Files created:")
    print("     • students.csv    — synthetic dataset")
    print("     • model.joblib    — trained model")
    print("     • metrics.json    — evaluation metrics")
    print("\n  To launch API:  uvicorn app:app --reload --port 8000")
    print("  To open UI:     open dashboard.html in browser")
    print("═" * 60 + "\n")
