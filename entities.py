"""
Entity definitions for the Curriculum-Industry Skill Gap Feature Store.

An entity is the object that features are attached to and joined on.
Here, the entity is a single curriculum skill (identified by skill_id),
e.g. "S01" = Python Programming, "S27" = Cloud Platforms.
"""

from feast import Entity, ValueType

skill = Entity(
    name="skill_id",
    value_type=ValueType.STRING,
    description="Unique identifier for a curriculum skill (e.g. S01, S02, ...) "
                 "used as the join key for all skill-gap FeatureViews.",
)
