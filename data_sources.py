"""
Data source definition for the Curriculum-Industry Skill Gap Feature Store.

A data source tells Feast WHERE the offline feature data lives and WHICH
column marks the event time, so Feast can perform point-in-time-correct
joins during historical retrieval (Step 8).

We use a FileSource backed by the Parquet file produced in the feature
engineering step (Step 2) -- this is Feast's local/file-based offline store.
"""

from feast import FileSource

skill_gap_source = FileSource(
    name="skill_gap_source",
    path="data/skill_gap_features.parquet",
    timestamp_field="event_timestamp",
    description="Engineered curriculum-industry skill-gap features, "
                 "one row per skill, derived from the skill_gap_features.parquet "
                 "file produced during feature engineering.",
)
