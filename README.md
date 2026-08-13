# Curriculum-Industry Skill Feature Store Using Feast

## Student Details

- **Name:** Sirigiri Anand Prabhu Das
- **Register Number:** 231FA04436
- **Section:** 03

## Problem Statement

Computer science curricula and real-world industry hiring needs drift apart over time — some skills are taught extensively but rarely asked for in job postings, while others (e.g. cloud platforms, big data tools, LLMs/transformers) are heavily in demand but barely covered in coursework. This project quantifies that gap for a Data Science curriculum by comparing self-assessed curriculum coverage against real industry demand signals, then exposes the result as a reusable **Feast feature store** so the gap analysis can be consumed consistently by both offline analysis and online/real-time applications (e.g. a curriculum-advising tool).

## Dataset

- **Number of skills:** 35
- **Dataset columns (original, pre-feature-engineering):** `skill_id`, `skill_name`, `category`, `curriculum_hours`, `curriculum_coverage` (0–5), `industry_demand` (0–5), `pct_postings_mentioning`, `num_job_postings`, `skill_gap`, `source`
- **Target:** `priority_flag` (HIGH / MEDIUM / LOW) — whether a skill needs urgent curriculum attention, derived from the gap between demand and coverage
- **How the entries were created:**
  - `curriculum_hours` and `curriculum_coverage` are a self-assessment based on a Data Science course syllabus (hours spent per topic, depth of coverage on a 0–5 scale)
  - `industry_demand`, `pct_postings_mentioning`, and `num_job_postings` are **computed from a real dataset** — the Kaggle "LinkedIn Job Postings" dataset (`job_skills.csv`, 12,217 postings). Each of the 35 curriculum skills was matched against posting text via keyword/alias search (e.g. "xgboost", "lightgbm", "gradient boosting" → *Gradient Boosting*), counted, and then converted into a 0–5 score via quantile-based ranking across all 35 skills (since raw mention rates ranged from 0.04% to 46%, a linear percentage-to-5 mapping would have flattened most skills to 0)

## Feature Engineering

All features below live in the `skill_gap_features` FeatureView, keyed by `skill_id`:

| Feature | Meaning |
|---|---|
| `curriculum_hours` | Hours the curriculum spends on this skill |
| `curriculum_coverage` | 0–5 self-assessed depth of curriculum coverage |
| `industry_demand` | 0–5 score derived from real job-posting mention frequency |
| `skill_gap` | `industry_demand − curriculum_coverage` (raw gap) |
| `curriculum_coverage_norm` | `curriculum_coverage / 5`, scaled to 0–1 |
| `industry_demand_norm` | `industry_demand / 5`, scaled to 0–1 |
| `demand_to_coverage_ratio` | `industry_demand / curriculum_coverage` (0-coverage skills use a 0.5 floor to avoid division by zero) |
| `skill_gap_score` | `skill_gap × (1 + pct_postings_mentioning/100)` — weights the raw gap by how often the skill actually appears in real postings, so widely-demanded under-taught skills rank above rarely-mentioned ones with the same raw gap |
| `hours_per_demand_point` | `curriculum_hours / industry_demand` — curriculum time invested per unit of real-world demand |
| `priority_flag` | HIGH if `industry_demand ≥ 4` and `curriculum_coverage ≤ 2`; MEDIUM if `skill_gap ≥ 2`; else LOW |

`skill_name`, `category`, `source`, `pct_postings_mentioning`, and `num_job_postings` are kept in the raw dataset for readability/provenance but are **not** included in the FeatureView schema — they're descriptive metadata, not model-ready numeric features.

## Feast Architecture

```
Original Dataset (35 skills, self-assessed + Kaggle-derived)
        ↓
Feature Engineering (norms, ratios, skill_gap_score, priority_flag)
        ↓
Parquet Offline Data (skill_gap_features.parquet)
        ↓
Feast FeatureView (skill_gap_features, keyed by skill_id entity)
        ↓
    ┌─────────────────────┐
    ↓                      ↓
Historical Features   Materialization
    ↓                      ↓
Model Training         Online Store (SQLite)
    ↓                      ↓
                    Online Retrieval
                            ↓
                       Prediction
```

## Implementation

- **Entity:** `skill_id` (STRING) — one row per curriculum skill; the join key for all features.
- **Data source:** `FileSource` pointing at `data/skill_gap_features.parquet`, with `event_timestamp` as the timestamp field for point-in-time correctness.
- **FeatureView:** `skill_gap_features` — ties the entity and source together, exposes 10 engineered fields (see Feature Engineering table above), `ttl=365 days`, `online=True`.
- **Historical retrieval:** `store.get_historical_features(entity_df, features=[...])` — builds an entity dataframe of all 35 `skill_id`s and pulls point-in-time-correct feature values from the offline Parquet source. Used to build the model's training set.
- **Model:** `RandomForestClassifier` (scikit-learn) predicting `priority_flag` from `curriculum_hours`, `curriculum_coverage_norm`, `industry_demand_norm`, `demand_to_coverage_ratio`, and `hours_per_demand_point`. `curriculum_coverage`, `industry_demand`, `skill_gap`, and `skill_gap_score` are deliberately excluded from the model inputs because `priority_flag` was directly derived from them — including them would leak the label.
- **Online retrieval:** `store.get_online_features(features=[...], entity_rows=[{"skill_id": ...}])` — fast, single-key lookups against the materialized SQLite online store, used to feed the trained model for prediction.

## Results

### Historical feature output (top 5 by skill_gap_score)

| skill_id | curriculum_coverage | industry_demand | skill_gap_score | priority_flag |
|---|---|---|---|---|
| S27 (Cloud Platforms) | 1 | 5 | 5.262 | HIGH |
| S29 (Data Warehousing) | 1 | 4 | 3.664 | HIGH |
| S28 (Big Data Tools) | 1 | 4 | 3.621 | HIGH |
| S25 (Kubernetes) | 0 | 3 | 3.147 | MEDIUM |
| S17 (Transformers/LLMs) | 0 | 3 | 3.126 | MEDIUM |

Full output: `data/historical_features_output.csv`

### Model accuracy

**97.1% (34/35 correct)** — evaluated via **leave-one-out cross-validation** rather than a single train/test split, since the dataset has only 35 rows and a single split would be too noisy to trust.

Feature importances: `demand_to_coverage_ratio` (35.1%) > `industry_demand_norm` (25.8%) > `hours_per_demand_point` (18.9%) > `curriculum_coverage_norm` (11.0%) > `curriculum_hours` (9.2%)

### Online feature output

All 35 skills retrieved from the materialized SQLite online store; predictions matched the stored ground-truth `priority_flag` for **all 35/35 skills** (0 mismatches between offline-derived labels and online-served model predictions).

Full output: `data/online_predictions_output.csv`

### Final prediction example

```
skill_id=S17 (Transformers / LLMs)
stored priority_flag   = MEDIUM
model predicted_priority = MEDIUM
```

---

## Required Analysis

**1. What is the entity in your Feast implementation?**
`skill_id` — a string identifier (e.g. `S01`, `S27`) for each of the 35 curriculum skills. It's the join key every feature is attached to.

**2. List the features stored in your FeatureView.**
`curriculum_hours`, `curriculum_coverage`, `industry_demand`, `skill_gap`, `curriculum_coverage_norm`, `industry_demand_norm`, `demand_to_coverage_ratio`, `skill_gap_score`, `hours_per_demand_point`, `priority_flag` — see the Feature Engineering table above for definitions.

**3. Explain how one feature was calculated.**
`skill_gap_score = (industry_demand − curriculum_coverage) × (1 + pct_postings_mentioning / 100)`. The raw gap is weighted by how frequently the skill appears in real job postings, so e.g. Cloud Platforms (mentioned in 31.6% of postings, gap of 4) scores much higher than a rarely-mentioned skill with the same raw gap of 4, reflecting that the former is a much more urgent curriculum priority in practice.

**4. What is the difference between your original dataset and the feature dataset?**
The original dataset has 9 raw columns (identifiers, category, raw coverage/demand scores, and provenance notes). The feature dataset adds 7 derived columns (normalized scores, ratios, the weighted gap score, and the priority label) plus the mandatory `event_timestamp` column Feast requires for point-in-time joins — 17 columns total.

**5. What is the purpose of the offline store?**
It holds the full historical feature data (here, a Parquet file) and supports point-in-time-correct joins for generating training datasets via `get_historical_features()` — ensuring a model only sees feature values that would have actually been available at a given timestamp.

**6. What is the purpose of the online store?**
It holds the *latest* materialized feature values in a low-latency key-value store (SQLite here) for fast, single-entity lookups at serving/prediction time via `get_online_features()`.

**7. What is the purpose of `feast apply`?**
It reads the Python object definitions (entity, data source, FeatureView) and registers them into Feast's registry (`registry.db`), which every other Feast operation — historical retrieval, materialization, online retrieval — depends on. It's the step that turns definitions into a usable, persisted feature store.

**8. What does materialization do?**
It copies the latest feature values for a given time range from the offline store into the online store, making them available for fast lookup. Run via `feast materialize <start> <end>`.

**9. What is the advantage of retrieving features through Feast instead of manually calculating them separately during training and prediction?**
Feast guarantees the *same* feature values and definitions are used in both training (offline) and serving (online), eliminating training/serving skew. In this project, all 35 online predictions matched their offline-derived labels exactly — demonstrating that consistency directly. Manually recomputing features separately for training vs. prediction code paths risks subtle mismatches (different logic, different data freshness) that Feast's single source of truth avoids.

**10. State two limitations of your current dataset.**
- Only 35 skills and a single snapshot in time — too small for a statistically robust ML claim, and the 97.1% model accuracy partly reflects a clean labeling rule rather than genuine predictive difficulty.
- `industry_demand` is derived from keyword/alias matching against job posting text, which undercounts skills usually described generically rather than by name (e.g. "machine learning" postings rarely name "Linear Regression" or "SVM" explicitly, deflating their demand scores relative to their real-world usage).

**11. State two ways your feature store could be improved when more curriculum and industry evidence becomes available.**
- Add a temporal dimension — track `curriculum_coverage` and `industry_demand` across multiple semesters/years as separate timestamped rows, so Feast's point-in-time retrieval could show *trends* in the gap rather than a single snapshot.
- Expand `industry_demand` beyond one Kaggle snapshot by combining multiple sources (e.g. Stack Overflow Developer Survey, live job-board APIs) and skill-taxonomy-aware matching (to catch skills described paraphrastically, not just by exact keyword) for a more robust demand signal.
