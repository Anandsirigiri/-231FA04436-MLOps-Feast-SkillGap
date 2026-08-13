"""
Step 7: Historical feature retrieval.

Builds an entity dataframe (skill_id + event_timestamp) representing "which
skills, as of when" we want features for, then asks Feast to join in the
point-in-time-correct feature values from the offline store (the Parquet
file registered in Step 4/6). This is the training-time retrieval path --
the output here is what would feed a model's training set (Step 9).
"""

from datetime import datetime, timezone

import pandas as pd
from feast import FeatureStore

store = FeatureStore(repo_path=".")

# Entity dataframe: all 35 skills, queried "as of now" (must be >= each
# feature row's event_timestamp for Feast to include it in the join)
skill_ids = [f"S{n:02d}" for n in range(1, 36)]
entity_df = pd.DataFrame(
    {
        "skill_id": skill_ids,
        "event_timestamp": [datetime.now(timezone.utc)] * len(skill_ids),
    }
)

feature_refs = [
    "skill_gap_features:curriculum_hours",
    "skill_gap_features:curriculum_coverage",
    "skill_gap_features:industry_demand",
    "skill_gap_features:skill_gap",
    "skill_gap_features:curriculum_coverage_norm",
    "skill_gap_features:industry_demand_norm",
    "skill_gap_features:demand_to_coverage_ratio",
    "skill_gap_features:skill_gap_score",
    "skill_gap_features:hours_per_demand_point",
    "skill_gap_features:priority_flag",
]

training_df = store.get_historical_features(
    entity_df=entity_df,
    features=feature_refs,
).to_df()

print(f"Retrieved {len(training_df)} rows, {len(training_df.columns)} columns")
print(training_df.sort_values("skill_gap_score", ascending=False).head(10).to_string())

training_df.to_csv("data/historical_features_output.csv", index=False)
print("\nSaved to data/historical_features_output.csv")
