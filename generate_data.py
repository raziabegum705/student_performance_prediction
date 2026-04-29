"""
generate_data.py
Generates synthetic student performance data and saves to students.csv
Run: python generate_data.py
"""
import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 1000

genders = np.random.choice(["M", "F", "Other"], size=N, p=[0.48, 0.48, 0.04])
school_types = np.random.choice(["Govt", "Private", "Online"], size=N, p=[0.45, 0.40, 0.15])
parent_edus = np.random.choice(["None", "HS", "UG", "PG"], size=N, p=[0.15, 0.25, 0.40, 0.20])

prior_gpa = np.clip(np.random.normal(2.8, 0.7, N), 0, 4.0)
attendance_pct = np.clip(np.random.normal(75, 15, N), 0, 100)
quiz_avg = np.clip(np.random.normal(60, 18, N), 0, 100)
assign_avg = np.clip(np.random.normal(65, 16, N), 0, 100)
midterm = np.clip(np.random.normal(58, 20, N), 0, 100)
study_hours_wk = np.clip(np.random.normal(8, 4, N), 0, 40)
on_time_submit_pct = np.clip(np.random.normal(72, 20, N), 0, 100)
lms_logins_wk = np.clip(np.random.normal(4, 2.5, N), 0, 20)
forum_posts = np.clip(np.random.poisson(3, N).astype(float), 0, 30)
commute_min = np.clip(np.random.normal(35, 20, N), 0, 120)

# Final score based on features with realistic noise
final_score = (
    0.20 * prior_gpa * 25
    + 0.15 * attendance_pct
    + 0.20 * quiz_avg
    + 0.15 * assign_avg
    + 0.20 * midterm
    + 0.10 * study_hours_wk * 2.5
    + np.random.normal(0, 6, N)
)
final_score = np.clip(final_score, 0, 100)

def score_to_grade(s):
    if s >= 85: return "A"
    elif s >= 70: return "B"
    elif s >= 55: return "C"
    elif s >= 40: return "D"
    else: return "F"

final_grade_band = [score_to_grade(s) for s in final_score]
passed = (final_score >= 40).astype(int)

student_ids = [f"STU{str(i+1).zfill(4)}" for i in range(N)]

df = pd.DataFrame({
    "student_id": student_ids,
    "gender": genders,
    "school_type": school_types,
    "prior_gpa": prior_gpa.round(2),
    "attendance_pct": attendance_pct.round(1),
    "quiz_avg": quiz_avg.round(1),
    "assign_avg": assign_avg.round(1),
    "midterm": midterm.round(1),
    "study_hours_wk": study_hours_wk.round(1),
    "on_time_submit_pct": on_time_submit_pct.round(1),
    "lms_logins_wk": lms_logins_wk.round(1),
    "forum_posts": forum_posts,
    "parent_edu": parent_edus,
    "commute_min": commute_min.round(0),
    "final_score": final_score.round(1),
    "final_grade_band": final_grade_band,
    "passed": passed,
})

df.to_csv("students.csv", index=False)
print(f"✅ Generated {N} student records → students.csv")
print(f"   Pass rate: {passed.mean()*100:.1f}%")
print(f"   Grade distribution: {pd.Series(final_grade_band).value_counts().to_dict()}")
