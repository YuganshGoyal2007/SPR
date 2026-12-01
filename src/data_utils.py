"""Dataset loading, cleaning and synthetic sample generation."""
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = [
    "attendance_pct", "study_hours_per_day", "assignment_avg",
    "previous_marks", "sleep_hours", "class_participation"
]
TARGET_REG = "final_marks"
TARGET_CLF = "pass_status"

def make_sample_data(n=500, seed=42):
    """Create fictional student data; not based on real students."""
    rng = np.random.default_rng(seed)
    attendance = np.clip(rng.normal(82, 11, n), 35, 100)
    study = np.clip(rng.normal(3.2, 1.25, n), 0.2, 9)
    assignment = np.clip(rng.normal(72, 15, n), 15, 100)
    previous = np.clip(rng.normal(68, 14, n), 10, 100)
    sleep = np.clip(rng.normal(7, 1.1, n), 3, 10)
    participation = np.clip(rng.normal(3.2, 1.0, n), 1, 5)
    noise = rng.normal(0, 7, n)
    marks = (0.20*attendance + 2.8*study + 0.22*assignment
             + 0.20*previous + 1.2*sleep + 1.8*participation
             - 39 + noise)
    marks = np.clip(marks, 0, 100).round(1)
    df = pd.DataFrame({
        "student_id": [f"STU{i+1:04d}" for i in range(n)],
        "attendance_pct": attendance.round(1),
        "study_hours_per_day": study.round(1),
        "assignment_avg": assignment.round(1),
        "previous_marks": previous.round(1),
        "sleep_hours": sleep.round(1),
        "class_participation": participation.round(1),
        "final_marks": marks,
    })
    # Introduce a small number of missing feature values for cleaning practice.
    for col in ["attendance_pct", "study_hours_per_day", "assignment_avg"]:
        idx = rng.choice(n, size=max(1, n//50), replace=False)
        df.loc[idx, col] = np.nan
    df["pass_status"] = np.where(df["final_marks"] >= 40, "Pass", "Needs Support")
    # Deliberate duplicate row for drop_duplicates() demonstration.
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    return df

def load_dataset(path=None):
    """Load CSV if present; otherwise generate sample data."""
    if path and Path(path).exists():
        return pd.read_csv(path)
    default = Path(__file__).resolve().parents[1] / "data" / "student_performance.csv"
    if default.exists():
        return pd.read_csv(default)
    return make_sample_data()

def clean_dataset(df):
    """Return cleaned copy: remove duplicates, impute numeric missing values."""
    out = df.copy()
    out = out.drop_duplicates()
    numeric = out.select_dtypes(include="number").columns
    for col in numeric:
        out[col] = out[col].fillna(out[col].median())
    if "pass_status" not in out and TARGET_REG in out:
        out["pass_status"] = np.where(out[TARGET_REG] >= 40, "Pass", "Needs Support")
    return out
