"""
Step 9 (assignment) / Step 8 (this session): Train a simple ML model using
Feast-retrieved historical features.

Target: priority_flag (HIGH / MEDIUM / LOW) -- whether a skill needs urgent
curriculum attention.

Feature selection note: curriculum_coverage, industry_demand, skill_gap, and
skill_gap_score are EXCLUDED from the model inputs because priority_flag was
derived directly from them in feature engineering (Step 2) -- including them
would leak the label. Only curriculum_hours, curriculum_coverage_norm,
industry_demand_norm, demand_to_coverage_ratio, and hours_per_demand_point
are used, since these carry the same signal without being a direct restatement
of the label's own definition.
"""

import pandas as pd
from sklearn.model_selection import cross_val_score, LeaveOneOut
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/historical_features_output.csv")

feature_cols = [
    "curriculum_hours",
    "curriculum_coverage_norm",
    "industry_demand_norm",
    "demand_to_coverage_ratio",
    "hours_per_demand_point",
]
target_col = "priority_flag"

X = df[feature_cols].fillna(0)
y = df[target_col]

le = LabelEncoder()
y_enc = le.fit_transform(y)

model = RandomForestClassifier(n_estimators=200, random_state=42)

# Dataset is only 35 rows -> leave-one-out CV gives the most honest accuracy
# estimate rather than a single small train/test split.
loo = LeaveOneOut()
scores = cross_val_score(model, X, y_enc, cv=loo)
print(f"Leave-one-out CV accuracy: {scores.mean():.3f} ({int(scores.sum())}/{len(scores)} correct)")

# Fit final model on all data for use in online prediction (Step 11)
model.fit(X, y_enc)

import joblib
joblib.dump(model, "data/priority_model.joblib")
joblib.dump(le, "data/priority_label_encoder.joblib")
joblib.dump(feature_cols, "data/priority_model_features.joblib")
print("Model, label encoder, and feature list saved to data/")

# Feature importances
importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\nFeature importances:")
print(importances.to_string())
