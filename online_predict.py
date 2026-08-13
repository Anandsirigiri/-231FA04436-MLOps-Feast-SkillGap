"""
Step 10 (this session): Online feature retrieval + final prediction.

Pulls features for every skill from the SQLite ONLINE store (fast,
single-key lookups -- as opposed to Step 7's offline point-in-time join),
then feeds them into the model trained in Step 8 to produce a priority
prediction for each skill. This mirrors how a real serving pipeline would
work: online store -> feature vector -> model.predict().
"""

import joblib
import pandas as pd
from feast import FeatureStore

store = FeatureStore(repo_path=".")

skill_ids = [f"S{n:02d}" for n in range(1, 36)]

# The model needs these specific features, in this order (Step 8)
feature_cols = joblib.load("data/priority_model_features.joblib")
model = joblib.load("data/priority_model.joblib")
le = joblib.load("data/priority_label_encoder.joblib")

# Also fetch skill_name for readability, and the "official" priority_flag
# (already computed in Step 2) to compare against the model's prediction
online_feature_refs = [f"skill_gap_features:{c}" for c in feature_cols] + [
    "skill_gap_features:priority_flag",
]

entity_rows = [{"skill_id": sid} for sid in skill_ids]

online_resp = store.get_online_features(
    features=online_feature_refs,
    entity_rows=entity_rows,
).to_df()

X_online = online_resp[feature_cols].fillna(0)
pred_enc = model.predict(X_online)
online_resp["predicted_priority"] = le.inverse_transform(pred_enc)

print(online_resp[["skill_id", "priority_flag", "predicted_priority"] + feature_cols].to_string())

mismatches = online_resp[online_resp["priority_flag"] != online_resp["predicted_priority"]]
print(f"\nMismatches between stored label and model prediction: {len(mismatches)}")
if len(mismatches):
    print(mismatches[["skill_id", "priority_flag", "predicted_priority"]].to_string())

online_resp.to_csv("data/online_predictions_output.csv", index=False)
print("\nSaved to data/online_predictions_output.csv")

# --- One final single-skill prediction, as the README "Results" section asks for ---
print("\n--- Final single prediction example (skill S17: Transformers/LLMs) ---")
single = store.get_online_features(
    features=online_feature_refs,
    entity_rows=[{"skill_id": "S17"}],
).to_df()
X_single = single[feature_cols].fillna(0)
pred = le.inverse_transform(model.predict(X_single))[0]
print(f"skill_id=S17 | stored priority_flag={single['priority_flag'].iloc[0]} | model predicted_priority={pred}")
