"""
train.py
Train, evaluate, and save the student performance prediction model.
Run: python train.py
"""
import os, json, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import (
    classification_report, roc_auc_score, f1_score,
    confusion_matrix, brier_score_loss
)
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore")

# ── Load pipeline from same folder ──────────────────────────────────────────
from pipeline import preprocessor, DROP_COLS, TARGET_COL, FEATURE_COLS

DATA_FILE  = "students.csv"
MODEL_FILE = "model.joblib"
METRICS_FILE = "metrics.json"


def load_data(path: str):
    df = pd.read_csv(path)
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    y = df[TARGET_COL]
    return df, X, y


def train_and_evaluate():
    print("=" * 60)
    print("  Student Performance Prediction — Model Training")
    print("=" * 60)

    if not os.path.exists(DATA_FILE):
        print(f"⚠️  {DATA_FILE} not found. Run generate_data.py first.")
        return

    df, X, y = load_data(DATA_FILE)
    print(f"✅ Loaded {len(df)} records | pass rate = {y.mean()*100:.1f}%\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # ── Baselines ────────────────────────────────────────────────────────────
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=500, C=1.0),
        "Random Forest":       RandomForestClassifier(n_estimators=300, random_state=42),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=200, max_depth=4,
                                                          learning_rate=0.05, random_state=42),
    }

    print("── Cross-Validation Results (5-fold F1) ────────────────────")
    best_name, best_score = None, 0
    for name, clf in models.items():
        pipe = Pipeline([("pre", preprocessor), ("clf", clf)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        mean, std = scores.mean(), scores.std()
        print(f"  {name:<25} F1 = {mean:.3f} ± {std:.3f}")
        if mean > best_score:
            best_score, best_name = mean, name

    print(f"\n✅ Best baseline: {best_name} (CV F1 = {best_score:.3f})")

    # ── Final model (GB + calibration) ───────────────────────────────────────
    print("\n── Training final calibrated model ─────────────────────────")
    final_clf = Pipeline([
        ("pre", preprocessor),
        ("clf", GradientBoostingClassifier(
            n_estimators=300, max_depth=4,
            learning_rate=0.05, subsample=0.8,
            random_state=42
        ))
    ])
    cal_model = CalibratedClassifierCV(final_clf, method="isotonic", cv=3)
    cal_model.fit(X_train, y_train)

    proba = cal_model.predict_proba(X_test)[:, 1]
    pred  = (proba >= 0.5).astype(int)

    f1   = f1_score(y_test, pred)
    auc  = roc_auc_score(y_test, proba)
    brier = brier_score_loss(y_test, proba)
    cm   = confusion_matrix(y_test, pred).tolist()

    print("\n── Test-Set Evaluation ──────────────────────────────────────")
    print(classification_report(y_test, pred, digits=3))
    print(f"  ROC-AUC : {auc:.3f}")
    print(f"  F1      : {f1:.3f}")
    print(f"  Brier   : {brier:.3f}")

    # Feature importances (from inner GB clf)
    inner = cal_model.calibrated_classifiers_[0].estimator
    raw_clf = inner.named_steps["clf"]
    fitted_pre = inner.named_steps["pre"]
    try:
        feat_names = list(fitted_pre.get_feature_names_out())
    except Exception:
        feat_names = [f"f{i}" for i in range(raw_clf.n_features_in_)]
    importances = dict(zip(feat_names, raw_clf.feature_importances_.tolist()))
    top10 = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:10]

    print("\n── Top 10 Feature Importances ───────────────────────────────")
    for feat, imp in top10:
        print(f"  {feat:<35} {imp:.4f}")

    # Grade distribution for stats
    grade_dist = df["final_grade_band"].value_counts().to_dict()

    # ── Save artifacts ────────────────────────────────────────────────────────
    joblib.dump(cal_model, MODEL_FILE)

    metrics = {
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "brier": round(brier, 4),
        "confusion_matrix": cm,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "pass_rate": round(float(y.mean()), 4),
        "top_features": [{"feature": f, "importance": round(i, 4)} for f, i in top10],
        "grade_dist": grade_dist,
        "cv_scores": {name: round(cross_val_score(
            Pipeline([("pre", preprocessor), ("clf", clf)]),
            X_train, y_train, cv=3, scoring="f1", n_jobs=-1
        ).mean(), 4) for name, clf in models.items()},
    }

    with open(METRICS_FILE, "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print(f"\n✅ Model saved  → {MODEL_FILE}")
    print(f"✅ Metrics saved → {METRICS_FILE}")
    print("\nTraining complete! 🎓")
    return cal_model, metrics


if __name__ == "__main__":
    train_and_evaluate()
