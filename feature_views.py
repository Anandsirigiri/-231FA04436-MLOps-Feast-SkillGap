"""
FeatureView definition for the Curriculum-Industry Skill Gap Feature Store.

A FeatureView ties an Entity (Step 3) to a DataSource (Step 4) and declares
exactly which columns are served as features -- both for historical
retrieval (Step 8) and, after materialization (Step 10), online retrieval
(Step 11).

Raw/original columns (skill_name, category, source, pct_postings_mentioning,
num_job_postings) are intentionally left OUT of the FeatureView: they're
descriptive/lookup metadata, not model-ready features. Only the engineered,
numeric-ready columns from Step 2 are exposed here.
"""

from datetime import timedelta

from feast import FeatureView, Field
from feast.types import Float32, Int64, String

from entities import skill
from data_sources import skill_gap_source

skill_gap_features_view = FeatureView(
    name="skill_gap_features",
    entities=[skill],
    ttl=timedelta(days=365),  # how far back a feature value is still considered valid
    schema=[
        Field(name="curriculum_hours", dtype=Int64),
        Field(name="curriculum_coverage", dtype=Int64),
        Field(name="industry_demand", dtype=Int64),
        Field(name="skill_gap", dtype=Int64),
        Field(name="curriculum_coverage_norm", dtype=Float32),
        Field(name="industry_demand_norm", dtype=Float32),
        Field(name="demand_to_coverage_ratio", dtype=Float32),
        Field(name="skill_gap_score", dtype=Float32),
        Field(name="hours_per_demand_point", dtype=Float32),
        Field(name="priority_flag", dtype=String),
    ],
    source=skill_gap_source,
    online=True,  # allow this view to be materialized into the online store (Step 10)
    description="Engineered features describing the gap between curriculum "
                 "coverage and real industry demand for each skill.",
)
