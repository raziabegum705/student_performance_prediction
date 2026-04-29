"""
pipeline.py
Scikit-learn preprocessing ColumnTransformer for numeric + categorical features.
"""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Feature columns (excluding targets and student_id)
NUM = [
    "prior_gpa", "attendance_pct", "quiz_avg", "assign_avg",
    "midterm", "study_hours_wk", "on_time_submit_pct",
    "lms_logins_wk", "forum_posts", "commute_min"
]

CAT = ["gender", "school_type", "parent_edu"]

FEATURE_COLS = NUM + CAT
TARGET_COL = "passed"
DROP_COLS = ["student_id", "final_score", "final_grade_band", "passed"]

# Numeric: median impute + standard scale
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])

# Categorical: most_frequent impute + one-hot encode
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

# Combined preprocessor
preprocessor = ColumnTransformer([
    ("num", num_pipe, NUM),
    ("cat", cat_pipe, CAT),
], remainder="drop")
