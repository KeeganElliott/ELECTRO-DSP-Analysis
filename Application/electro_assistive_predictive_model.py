#!/usr/bin/env python3
"""ELECTRO assistive and predictive machine-learning pipeline.

Architecture
------------
1. Elastic-net logistic regression baseline.
2. Complexity/monotonicity-constrained histogram gradient-boosted trees.
3. Experimental complexity-constrained deep/cascade forest.
4. Constrained regression surrogates mapping design variables to simulation
   responses (E/D/P/Q metrics).
5. Counterfactual recommendation search with explicit geometry/physics checks.
6. Perspective-conditioned pass/fail screening and redesign assistance for
   internal stress, surface stress, or a loose/equally weighted interpretation.
7. Per-run selection of E + Q data or E-only data without modifying the source
   input vector.

The script intentionally works with a flexible ELECTRO CSV schema.  It creates
an editable JSON configuration and a schema template, then stores the exact
resolved schema in the trained bundle.

Examples
--------
  python electro_assistive_predictive_model.py
  python electro_assistive_predictive_model.py train
  python electro_assistive_predictive_model.py template --directory electro_template
  python electro_assistive_predictive_model.py train --data simulations.csv --output-dir results
  python electro_assistive_predictive_model.py predict --bundle results/electro_model.joblib --data new.csv
  python electro_assistive_predictive_model.py recommend --bundle results/electro_model.joblib \
      --data candidate.csv --row-index 0 --output results/recommendations.csv
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
import traceback
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

# Give custom classes a stable import path even when this file is executed as a
# script.  This makes joblib bundles loadable from notebooks and other programs.
sys.modules.setdefault("electro_assistive_predictive_model", sys.modules[__name__])

RANDOM_STATE = 42
EPS = 1e-9

PERSPECTIVE_WEIGHTS: dict[str, tuple[str, float, float]] = {
    "1": ("perspective_1_internal_priority", 0.75, 0.25),
    "2": ("perspective_2_surface_priority", 0.25, 0.75),
    "3": ("loose_equal_weight", 0.50, 0.50),
}

RECOMMENDATION_CAVEAT = (
    "Model-based local redesign suggestion only. Learned predictions are combined "
    "with weighted engineering tendencies that are not universal physical laws. "
    "Nonlinear interactions can reverse an expected direction, so every candidate "
    "must be validated in a new ELECTRO simulation before engineering use."
)

# These priors express the attached engineering table as soft tendencies, not
# hard constraints.  Learned classifier/surrogate evidence remains dominant,
# and no candidate is rejected solely for disagreeing with these directions.
DEFAULT_PHYSICS_RULE_WEIGHTS: dict[str, float] = {
    "diameter_stress_redistribution": 1.00,
    "bulb_shed_hotspot_risk": 0.75,
    "creepage_redistribution_uncertainty": 0.35,
}

# Optional expert-informed classifier feature profile.  The values form an
# auditable weighted E-stress summary; they do not replace the original
# predictors or freeze the fitted model's learned coefficients/splits.
DEFAULT_CUSTOM_FEATURE_IMPORTANCE_WEIGHTS: dict[str, float] = {
    "global_e_mean": 0.27,
    "global_e_auc": 0.12,
    "global_e_max": 0.10,
    "global_e_p95": 0.10,
    "top_stress_e_mean": 0.08,
    "top_stress_e_max": 0.07,
    "bottom_stress_e_p95": 0.05,
    "bottom_stress_e_max": 0.04,
    "conductor_e_max": 0.05,
    "shield_e_max": 0.05,
    "e_curve1_max": 0.02,
    "e_curve2_max": 0.02,
    "top_stress_e_wavelet_high_freq_energy_ratio": 0.01,
    "bottom_stress_e_wavelet_high_freq_energy_ratio": 0.01,
    "conductor_e_fft_max_abs_de_dd": 0.005,
    "shield_e_fft_max_abs_de_dd": 0.005,
}

CUSTOM_FEATURE_SCORE_COLUMN = "custom_weighted_e_stress_score"

# Human-readable interpretation of a signed candidate-minus-base change.
# Horizontal directions assume the vector's established positive-x-is-right
# convention. The underlying before/after values and signed delta are always
# included so the instruction remains auditable.
CHANGE_DIRECTION_TEXT: dict[str, tuple[str, str]] = {
    "conductor_diameter_mm": (
        "increase conductor diameter", "decrease conductor diameter"
    ),
    "shield_diameter_mm": (
        "move shield right (increase shield diameter)",
        "move shield left (decrease shield diameter)",
    ),
    "shield_length_mm": (
        "increase shield vertical height", "decrease shield vertical height"
    ),
    "shell_mean_diameter_mm": (
        "increase shell mean diameter", "decrease shell mean diameter"
    ),
    "top_creepage_distance_mm": (
        "increase top creepage distance", "decrease top creepage distance"
    ),
    "bottom_creepage_distance_mm": (
        "increase bottom creepage distance", "decrease bottom creepage distance"
    ),
    "top_bulb_distance_to_nearest_shed_mm": (
        "increase top bulb-to-shed distance", "decrease top bulb-to-shed distance"
    ),
    "bottom_bulb_distance_to_nearest_shed_mm": (
        "increase bottom bulb-to-shed distance", "decrease bottom bulb-to-shed distance"
    ),
    "top_shed_outward_delta_x_mm": (
        "move top shed right (increase x offset)",
        "move top shed left (decrease x offset)",
    ),
    "bottom_shed_outward_delta_x_mm": (
        "move bottom shed right (increase x offset)",
        "move bottom shed left (decrease x offset)",
    ),
    "top_shed_outward_delta_y_mm": (
        "move top shed farther outward from the shield bulb",
        "move top shed inward toward the shield bulb",
    ),
    "bottom_shed_outward_delta_y_mm": (
        "move bottom shed farther outward from the shield bulb",
        "move bottom shed inward toward the shield bulb",
    ),
}

# Recommendation search is intentionally limited to the three redesign families
# that can be acted on directly.  Lower numeric ranks are presented first.  A
# one-feature-at-a-time search makes the recommended physical action auditable
# and avoids attributing a combined geometry package to the wrong control.
REDESIGN_FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "shield": ("shield_diameter_mm", "shield_length_mm"),
    "conductor": ("conductor_diameter_mm",),
    "creepage": ("top_creepage_distance_mm", "bottom_creepage_distance_mm"),
}
REDESIGN_PRIORITY = {"shield": 1, "conductor": 2, "creepage": 3}
REDESIGN_COST_MULTIPLIER = {
    # Shield changes receive a deliberately large economic preference because
    # they are substantially cheaper to implement than conductor or shell/shed
    # changes.  Priority is also enforced lexicographically during final sort.
    "shield": 0.25,
    "conductor": 1.00,
    "creepage": 1.50,
}
REDESIGN_DISPLAY_LABEL = {
    "shield": "Shield adjustment (highest priority)",
    "conductor": "Conductor diameter adjustment",
    "creepage": "Creepage distance adjustment",
}
RECOMMENDATION_RESULT_COUNT = 3


def canonical(name: str) -> str:
    """Normalize column names while preserving familiar snake_case names."""
    text = str(name).strip().lower()
    text = re.sub(r"[%/]+", "_percent_", text)
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def is_q_associated_column(name: str) -> bool:
    """Return True for surface-bound-charge/Q measurements and derivatives.

    Column names are normalized before this check.  Token matching avoids false
    positives from unrelated names that merely contain the letter ``q`` (for
    example, ``frequency``), while still excluding Q statistics, ratios, FFT,
    wavelet, and other DSP columns.
    """
    tokens = set(canonical(name).split("_"))
    return "q" in tokens or "charge" in tokens


def select_field_data_mode(requested: str | None = None) -> str:
    """Resolve whether training uses E + Q fields or E fields only."""
    aliases = {
        "1": "e_and_q", "e+q": "e_and_q", "e_and_q": "e_and_q",
        "e-and-q": "e_and_q", "both": "e_and_q",
        "2": "e_only", "e": "e_only", "e_only": "e_only",
        "e-only": "e_only", "only_e": "e_only",
    }
    if requested is not None:
        resolved = aliases.get(str(requested).strip().lower())
        if resolved:
            return resolved
        raise ValueError("Field-data mode must be 'e-and-q' or 'e-only'.")

    print("\nSelect field data for this ML training run:")
    print("  1. Use both E and Q data")
    print("  2. Use only E data (recommended default; source vector remains unchanged)")
    while True:
        try:
            answer = input("Selection [2]: ").strip().lower()
        except EOFError:
            answer = ""
        if not answer:
            return "e_only"
        resolved = aliases.get(answer)
        if resolved:
            return resolved
        print("Enter 1 for E + Q data or 2 for E-only data.")


def normalize_feature_importance_mode(value: str | None) -> str:
    """Normalize the GUI/config spellings for classifier feature weighting."""
    normalized = canonical(value or "machine_learning")
    aliases = {
        "machine_learning": "machine_learning",
        "machine_learning_only": "machine_learning",
        "ml": "machine_learning",
        "customized_feature_importance": "customized_feature_importance",
        "custom_feature_importance": "customized_feature_importance",
        "customized": "customized_feature_importance",
        "custom": "customized_feature_importance",
    }
    if normalized not in aliases:
        raise ValueError(
            "Feature-importance mode must be 'machine-learning' or "
            "'customized-feature-importance'."
        )
    return aliases[normalized]


def join_text(values: Iterable[Any], separator: str = ", ") -> str:
    """Join mixed CSV-derived values without assuming every item is a string."""
    return separator.join("" if pd.isna(value) else str(value) for value in values)


LABEL_ALIASES = {
    "pass_fail", "pass_fail_code", "passfail", "label", "target", "passed", "is_pass"
}
GROUP_ALIASES = {
    "parent_design_id", "bushing_id", "design_id", "model_id", "geometry_id",
    "part_number", "bushing_design_id"
}
LABEL_SOURCE_ALIASES = {"label_source", "label_provenance", "label_origin", "label_confidence_source"}
TRUE_LABEL_SOURCES = {
    "confirmed",
    "confirmed_borderline",
    # Legacy perspective-neutral assumed label. It participates in both
    # perspective-specific scenarios and the loose scenario without favoring
    # either physical interpretation.
    "assumed_perspective_0",
    "assumed_perspective_1",
    "assumed_perspective_2",
    # Older/partially completed vectors may contain a pass/fail value without
    # provenance.  These rows still participate in the requested equal-weight
    # experiment, but remain visibly distinguishable in saved audit outputs.
    "unspecified_labeled",
}
CONFIRMED_LABEL_SOURCES = {"confirmed", "confirmed_borderline"}
EXCLUDED_LABEL_SOURCES = {"suspect_simulation", "unlabeled"}

# Geometry/design variables that recommendation search may change.  Bounds are
# deliberately local percentages until engineering absolute limits are supplied.
DEFAULT_MUTABLE_RULES: dict[str, dict[str, Any]] = {
    "shield_diameter_mm": {"relative_low": 0.85, "relative_high": 1.15, "monotonic": 0},
    "shield_length_mm": {"relative_low": 0.80, "relative_high": 1.20, "monotonic": 0},
    "conductor_diameter_mm": {"relative_low": 0.85, "relative_high": 1.15, "monotonic": 0},
    "top_creepage_distance_mm": {"relative_low": 0.90, "relative_high": 1.15, "monotonic": 0},
    "bottom_creepage_distance_mm": {"relative_low": 0.90, "relative_high": 1.15, "monotonic": 0},
}

# Practical increments keep recommendations manufacturable and prevent
# floating-point noise from being presented as a geometry redesign.
DEFAULT_ENGINEERING_STEPS_MM: dict[str, float] = {
    "shield_diameter_mm": 2.0,
    "shield_length_mm": 5.0,
    "conductor_diameter_mm": 1.0,
    "top_creepage_distance_mm": 5.0,
    "bottom_creepage_distance_mm": 5.0,
}

# Aliases allow the script to accept both the original human-readable vector and
# the later snake_case automated vector.
FEATURE_ALIASES = {
    "conductor_diameter": "conductor_diameter_mm",
    "shield_diameter": "shield_diameter_mm",
    "shield_length": "shield_length_mm",
    "outer_shell_mean_diameter": "shell_mean_diameter_mm",
    "outer_epoxy_mean_diameter": "shell_mean_diameter_mm",
    "creepage_distance": "creepage_distance_mm",
    "bil_voltage": "bil_voltage_kv",
    "simulation_voltage": "simulation_voltage_kv",
    "top_bulb_distance_to_nearest_shed": "top_bulb_distance_to_nearest_shed_mm",
    "bottom_bulb_distance_to_nearest_shed": "bottom_bulb_distance_to_nearest_shed_mm",
}

DEFAULT_RESPONSE_PATTERNS = [
    r"(^|_)global_[edpq]_(max|mean|p95|auc)$",
    r"(^|_)(conductor|shield|shell|top|bottom).*_[edpq]_(max|mean|p95|auc)$",
    r"surface_(bound_)?q", r"bound_charge", r"charge_(max|min|mean|p95|auc)",
]

# Assistive surrogates must represent a design-to-simulation mapping.  This is
# intentionally a whitelist: a post-simulation E/Q/FFT/wavelet quantity should
# never become an input merely because a new response column was added without
# also updating ``response_patterns``.
DEFAULT_SURROGATE_FEATURE_PATTERNS = [
    r"^(simulation_voltage|applied_voltage|rated_voltage|voltage_rating|bil_voltage).*$",
    r"^simulation_(type|mode).*$",
    r"^(voltage|impulse)_polarity.*$",
    r"^shield_present$",
    r".*_material$",
    r".*(diameter|length|creepage|distance|clearance|position).*",
    r".*(delta_[xyz]|shed_count|number_of_sheds).*",
]

TEMPLATE_COLUMNS = [
    "bushing_id", "simulation_id", "simulation_mode", "impulse_polarity",
    "simulation_voltage_kv", "bil_voltage_kv", "conductor_diameter_mm",
    "conductor_length_mm", "conductor_material", "shield_present",
    "shield_diameter_mm", "shield_length_mm", "shield_top_position_mm",
    "shield_bottom_position_mm", "shield_material",
    "top_bulb_distance_to_nearest_shed_mm", "bottom_bulb_distance_to_nearest_shed_mm",
    "shell_mean_diameter_mm", "shell_material", "creepage_distance_mm",
    "global_E_max", "global_E_mean", "global_E_p95", "global_E_auc",
    "global_E_peak_d_percent", "E_curve1_max", "E_curve1_mean", "E_curve1_p95",
    "E_curve1_auc", "E_curve1_peak_d_percent", "E_curve2_max", "E_curve2_mean",
    "E_curve2_p95", "E_curve2_auc", "E_curve2_peak_d_percent",
    "conductor_E_max", "conductor_E_mean", "conductor_E_p95", "conductor_E_auc",
    "conductor_E_peak_d_percent", "conductor_E_peak_zone_id",
    "conductor_E_max_over_global_E_max", "conductor_E_auc_over_global_E_auc",
    "shield_E_max", "shield_E_mean", "shield_E_p95", "shield_E_auc",
    "top_shed_E_max", "bottom_shed_E_max",
    "global_D_max", "global_P_max", "global_surface_bound_Q_max",
    "global_surface_bound_Q_min", "global_surface_bound_Q_abs_max",
    "conductor_surface_bound_Q_abs_max", "shield_surface_bound_Q_abs_max",
    "pass_fail", "label_source",
]


@dataclass
class ElectroConfig:
    label_column: str = "pass_fail"
    group_column: str = "parent_design_id"
    fold_type: str = "balanced"
    positive_label: Any = 1
    exclude_columns: list[str] = field(default_factory=lambda: [
        "design_id", "simulation_id", "source_file", "notes", "pass_fail_label",
        "label_source", "label_provenance", "label_confidence", "label_weight"
    ])
    immutable_columns: list[str] = field(default_factory=lambda: [
        "parent_design_id", "bushing_id", "simulation_id", "simulation_mode", "impulse_polarity",
        "simulation_voltage_kv", "bil_voltage_kv", "conductor_material",
        "shield_material", "shell_material", "pass_fail"
    ])
    mutable_rules: dict[str, dict[str, Any]] = field(default_factory=lambda: copy.deepcopy(DEFAULT_MUTABLE_RULES))
    response_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_RESPONSE_PATTERNS))
    surrogate_feature_patterns: list[str] = field(
        default_factory=lambda: list(DEFAULT_SURROGATE_FEATURE_PATTERNS)
    )
    surrogate_min_r2: float = 0.10
    surrogate_min_skill_vs_median: float = 0.10
    confirmed_label_weight: float = 1.0
    # A borderline confirmed result remains a real label, but receives slightly
    # less fitting influence because a very small physical margin makes its
    # exact classifier boundary unusually uncertain.
    borderline_confirmed_label_weight: float = 0.75
    # Assumption-derived failures can teach useful stress relationships, but
    # should not have the same fitting influence as physical test outcomes.
    assumed_label_weight: float = 0.5
    monotonic_constraints: dict[str, int] = field(default_factory=lambda: {
        "conductor_diameter_mm": 0,
        # Soft/nonlinear redesign tendencies belong in the physics-prior layer,
        # not in this hard monotonic constraint map.
    })
    required_clearance_mm: float = 1.0
    shell_wall_min_mm: float = 1.0
    recommendation_target_probability: float = 0.80
    # Global mean E-field is the primary recommendation objective.  Classifier
    # probability remains a secondary risk-screening signal because the current
    # data does not establish a confirmed -350 kV passing region.
    recommendation_global_e_mean_weight: float = 0.55
    recommendation_probability_weight: float = 0.05
    recommendation_stress_weight: float = 0.15
    # The table-based guidance has enough influence to break weak/tied learned
    # rankings, while the combined learned terms still hold 75% of the score.
    recommendation_physics_prior_weight: float = 0.25
    physics_rule_weights: dict[str, float] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_PHYSICS_RULE_WEIGHTS)
    )
    # "Aligned" has no universal numeric boundary.  This configurable local
    # warning band is used only as a soft hotspot-risk signal.
    shield_bulb_alignment_tolerance_mm: float = 5.0
    feature_importance_mode: str = "machine_learning"
    custom_feature_importance_weights: dict[str, float] = field(
        default_factory=lambda: copy.deepcopy(
            DEFAULT_CUSTOM_FEATURE_IMPORTANCE_WEIGHTS
        )
    )
    custom_feature_importance_clip: float = 4.0
    max_relative_change_per_feature: float = 0.25
    max_features_changed: int = 2
    engineering_steps_mm: dict[str, float] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_ENGINEERING_STEPS_MM)
    )
    recommendation_grid_fractions: list[float] = field(
        default_factory=lambda: [0.25, 0.50, 0.75, 1.00]
    )
    clearance_target_quantile: float = 0.50
    clearance_critical_quantile: float = 0.10
    clearance_diagnosis_severity_threshold: float = 0.15
    localized_stress_guard_limit: float = -0.25
    probability_projection_min_coverage: float = 0.70
    comparable_neighborhood_fraction: float = 0.10
    comparable_neighborhood_min_rows: int = 3
    recommendation_allow_two_variable_shield: bool = True
    cv_folds: int = 5
    random_state: int = RANDOM_STATE
    future_optimizer: str = "reserved: Bayesian optimization or genetic algorithm after surrogate validation"


def load_config(path: str | None) -> ElectroConfig:
    cfg = ElectroConfig()
    if not path:
        return cfg
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    for key, value in raw.items():
        if not hasattr(cfg, key):
            warnings.warn(f"Ignoring unknown configuration key: {key}")
        else:
            setattr(cfg, key, value)
    cfg.label_column = canonical(cfg.label_column)
    cfg.group_column = canonical(cfg.group_column)
    cfg.exclude_columns = [canonical(x) for x in cfg.exclude_columns]
    cfg.immutable_columns = [canonical(x) for x in cfg.immutable_columns]
    cfg.mutable_rules = {canonical(k): v for k, v in cfg.mutable_rules.items()}
    cfg.monotonic_constraints = {canonical(k): int(v) for k, v in cfg.monotonic_constraints.items()}
    cfg.engineering_steps_mm = {
        canonical(k): float(v) for k, v in cfg.engineering_steps_mm.items()
    }
    if any(value <= 0 for value in cfg.engineering_steps_mm.values()):
        raise ValueError("Every engineering_steps_mm value must be positive.")
    cfg.recommendation_grid_fractions = sorted({
        float(value) for value in cfg.recommendation_grid_fractions
        if 0 < float(value) <= 1.0
    })
    if not cfg.recommendation_grid_fractions:
        raise ValueError("recommendation_grid_fractions must contain a value in (0, 1].")
    cfg.physics_rule_weights = {
        canonical(k): float(v) for k, v in cfg.physics_rule_weights.items()
    }
    cfg.shield_bulb_alignment_tolerance_mm = float(
        cfg.shield_bulb_alignment_tolerance_mm
    )
    if cfg.shield_bulb_alignment_tolerance_mm <= 0:
        raise ValueError("shield_bulb_alignment_tolerance_mm must be positive.")
    cfg.feature_importance_mode = normalize_feature_importance_mode(
        cfg.feature_importance_mode
    )
    cfg.custom_feature_importance_weights = {
        canonical(k): float(v)
        for k, v in cfg.custom_feature_importance_weights.items()
    }
    if any(value < 0 for value in cfg.custom_feature_importance_weights.values()):
        raise ValueError("Custom feature-importance weights cannot be negative.")
    if sum(cfg.custom_feature_importance_weights.values()) <= 0:
        raise ValueError("At least one custom feature-importance weight must be positive.")
    cfg.custom_feature_importance_clip = float(
        cfg.custom_feature_importance_clip
    )
    if cfg.custom_feature_importance_clip <= 0:
        raise ValueError("custom_feature_importance_clip must be positive.")
    return cfg


def normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    renamed = {}
    seen: set[str] = set()
    for col in out.columns:
        new = FEATURE_ALIASES.get(canonical(col), canonical(col))
        if new in seen:
            raise ValueError(f"Columns collide after normalization: {col!r} -> {new!r}")
        renamed[col] = new
        seen.add(new)
    out = out.rename(columns=renamed)
    # Normalize common boolean/category encodings without modifying arbitrary text.
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].astype("string").str.strip()
        out[col] = out[col].replace({"": pd.NA, "N/A": pd.NA, "n/a": pd.NA})
    return out


def create_run_output_directory(parent_directory: str | Path) -> Path:
    """Create a collision-safe timestamped directory for one training run."""
    parent = Path(parent_directory)
    parent.mkdir(parents=True, exist_ok=True)
    base_name = f"run_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    candidate = parent / base_name
    suffix = 2
    while candidate.exists():
        candidate = parent / f"{base_name}_{suffix:02d}"
        suffix += 1
    candidate.mkdir()
    return candidate


def write_main_deliverables(
    run_directory: str | Path,
    report_text: str,
    model_metrics: pd.DataFrame,
    candidate_metrics: pd.DataFrame,
    oof_predictions: pd.DataFrame,
    importance: pd.DataFrame,
    surrogate_metrics: pd.DataFrame | None,
) -> Path:
    """Write the focused evaluation set inside a completed training run."""
    destination = Path(run_directory) / "main deliverables"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "training_report.json").write_text(
        report_text,
        encoding="utf-8",
    )
    model_metrics.to_csv(destination / "model_metrics.csv", index=False)
    candidate_metrics.to_csv(
        destination / "all_candidate_metrics.csv",
        index=False,
    )
    oof_predictions.to_csv(destination / "oof_predictions.csv", index=False)
    importance.to_csv(destination / "permutation_importance.csv", index=False)
    if surrogate_metrics is not None:
        surrogate_metrics.to_csv(
            destination / "surrogate_metrics.csv",
            index=False,
        )
    return destination


def normalize_label_source(series: pd.Series, label_present: pd.Series) -> pd.Series:
    """Normalize label provenance without discarding valid pass/fail labels.

    Missing predictor/measurement cells are ordinary NaNs.  A missing
    ``label_source`` on a labeled row is handled separately: the row remains a
    trainable label and receives the auditable ``unspecified_labeled``
    provenance value.
    """
    aliases = {
        "confirmed": "confirmed", "verified": "confirmed", "tested": "confirmed",
        "ground_truth": "confirmed", "ground truth": "confirmed",
        "confirmed_borderline": "confirmed_borderline",
        "borderline_confirmed": "confirmed_borderline",
        "confirmed_marginal": "confirmed_borderline",
        "marginal_confirmed": "confirmed_borderline",
        "assumed": "assumed_perspective_1", "inferred": "assumed_perspective_1",
        "assumed_stress_rule": "assumed_perspective_1",
        "stress_rule": "assumed_perspective_1",
        "assumed_perspective_0": "assumed_perspective_0",
        "perspective_0": "assumed_perspective_0",
        "assumed_neutral": "assumed_perspective_0",
        "assumed_perspective_1": "assumed_perspective_1",
        "perspective_1": "assumed_perspective_1",
        "assumed_internal_stress": "assumed_perspective_1",
        "assumed_perspective_2": "assumed_perspective_2",
        "perspective_2": "assumed_perspective_2",
        "assumed_surface_stress": "assumed_perspective_2",
        "unspecified_labeled": "unspecified_labeled",
        "unspecified": "unspecified_labeled",
        "suspect_simulation": "suspect_simulation",
        "suspect": "suspect_simulation",
        "exclude_from_classifier": "suspect_simulation",
        "invalid_simulation": "suspect_simulation",
        "unlabeled": "unlabeled", "unknown": "unlabeled", "n/a": "unlabeled",
    }
    raw = series.astype("string").str.strip().str.lower()
    missing_source = raw.isna() | raw.isin({"", "nan", "none", "na", "not available", "unavailable"})
    text = raw.map(aliases)
    text = text.mask(~label_present, "unlabeled")
    missing_labeled = label_present & missing_source
    if missing_labeled.any():
        text = text.mask(missing_labeled, "unspecified_labeled")
        warnings.warn(
            f"{int(missing_labeled.sum())} labeled row(s) have no label_source; "
            "they will be recorded as unspecified_labeled. "
            "Populate label_source later if confirmed/assumption provenance is known."
        )
    unsupported_labeled = label_present & text.isna()
    if unsupported_labeled.any():
        bad = sorted(series[unsupported_labeled].astype(str).unique().tolist())
        raise ValueError(
            "Labeled rows have unsupported nonblank label_source values: " + join_text(bad)
            + ". Supported values are confirmed, confirmed_borderline, "
            "assumed_perspective_0, assumed_perspective_1, assumed_perspective_2, "
            "suspect_simulation, or blank."
        )
    return text


def select_input_vector(title: str = "Select the ELECTRO input vector") -> str:
    """Open a native file picker and return the selected input-vector path."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError(
            "The input-vector selection window is unavailable. Supply the file with --data instead."
        ) from exc

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            parent=root,
            title=title,
            filetypes=[
                ("Input vectors", "*.csv *.xlsx *.xls"),
                ("CSV files", "*.csv"),
                ("Excel workbooks", "*.xlsx *.xls"),
                ("All files", "*.*"),
            ],
        )
    finally:
        root.destroy()
    if not selected:
        raise RuntimeError("No input vector was selected.")
    return selected


def resolve_data_path(path: str | None, title: str = "Select the ELECTRO input vector") -> Path:
    selected = Path(path).expanduser() if path else Path(select_input_vector(title))
    if not selected.is_file():
        raise FileNotFoundError(f"Input vector does not exist: {selected}")
    return selected


def read_input_vector(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Excel vector without changing its source file."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
    else:
        raise ValueError("The input vector must be a .csv, .xlsx, or .xls file.")

    # Excel/CSV saves sometimes add empty index columns. They are not physical
    # model inputs and should never become predictors.
    unnamed = [c for c in frame.columns if canonical(c).startswith("unnamed")]
    if unnamed:
        frame = frame.drop(columns=unnamed)
    # Derived clearance variables are first-class model inputs.  They are
    # recomputed from source geometry rather than trusted as stale CSV values.
    return recompute_derived_geometry(normalize_frame(frame))


def resolve_column(columns: Sequence[str], requested: str, aliases: set[str]) -> str | None:
    requested = canonical(requested)
    if requested in columns:
        return requested
    candidates = [c for c in columns if canonical(c) in aliases]
    return candidates[0] if len(candidates) == 1 else None


def encode_label(series: pd.Series, positive_label: Any = 1) -> np.ndarray:
    if series.isna().any():
        raise ValueError("Labeled training rows contain missing pass/fail values.")
    text = series.astype(str).str.strip().str.lower()
    mapping = {
        "pass": 1, "passed": 1, "true": 1, "yes": 1, "y": 1, "1": 1, "1.0": 1,
        "fail": 0, "failed": 0, "false": 0, "no": 0, "n": 0, "0": 0, "0.0": 0,
    }
    if set(text.unique()).issubset(mapping):
        return text.map(mapping).to_numpy(dtype=int)
    unique = list(pd.unique(series))
    if len(unique) != 2:
        raise ValueError(f"Pass/fail target must contain exactly two classes; found {unique}")
    return (series == positive_label).astype(int).to_numpy()


def infer_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical: list[str] = []
    numeric: list[str] = []
    for col in X.columns:
        s = X[col]
        if pd.api.types.is_bool_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype):
            categorical.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            numeric.append(col)
        else:
            converted = pd.to_numeric(s, errors="coerce")
            if converted.notna().mean() >= 0.90:
                X[col] = converted
                numeric.append(col)
            else:
                categorical.append(col)
    return numeric, categorical


def make_preprocessor(numeric: list[str], categorical: list[str], scale_numeric: bool) -> ColumnTransformer:
    num_steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numeric:
        num_steps.append(("scale", RobustScaler()))
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=2)),
    ])
    return ColumnTransformer([
        ("numeric", Pipeline(num_steps), numeric),
        ("categorical", cat_pipe, categorical),
    ], remainder="drop", verbose_feature_names_out=True)


class CustomFeatureImportanceTransformer(TransformerMixin, BaseEstimator):
    """Append a robust, expert-weighted E-stress score to a feature frame.

    Location and scale are learned only from the current fitting fold, which
    prevents validation-fold information from entering the engineered score.
    The original columns remain unchanged and available to the ML estimator.
    """

    def __init__(
        self,
        feature_weights: dict[str, float],
        clip: float = 4.0,
        output_column: str = CUSTOM_FEATURE_SCORE_COLUMN,
    ):
        self.feature_weights = feature_weights
        self.clip = clip
        self.output_column = output_column

    def fit(self, X, y=None):
        frame = pd.DataFrame(X).copy()
        active = {
            feature: float(weight)
            for feature, weight in self.feature_weights.items()
            if feature in frame.columns and float(weight) > 0
        }
        if not active:
            raise ValueError(
                "Customized feature importance is enabled, but none of its "
                "weighted features are present in the input vector."
            )
        total = sum(active.values())
        self.active_weights_ = {
            feature: weight / total for feature, weight in active.items()
        }
        numeric = frame[list(self.active_weights_)].apply(
            pd.to_numeric, errors="coerce"
        )
        self.medians_ = numeric.median(axis=0)
        q75 = numeric.quantile(0.75)
        q25 = numeric.quantile(0.25)
        scale = (q75 - q25).abs()
        fallback = numeric.std(axis=0).abs()
        resolved_scale = scale.where(scale > EPS, fallback)
        self.scales_ = resolved_scale.where(resolved_scale > EPS, 1.0)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        numeric = frame[list(self.active_weights_)].apply(
            pd.to_numeric, errors="coerce"
        )
        standardized = (
            (numeric - self.medians_) / self.scales_
        ).clip(-float(self.clip), float(self.clip)).fillna(0.0)
        weight_series = pd.Series(self.active_weights_, dtype=float)
        frame[self.output_column] = standardized.mul(
            weight_series, axis="columns"
        ).sum(axis=1)
        return frame

    def get_feature_names_out(self, input_features=None):
        names = (
            np.asarray(input_features, dtype=object)
            if input_features is not None
            else self.feature_names_in_
        )
        return np.append(names, self.output_column)


def make_model_preprocessor(
    numeric: list[str],
    categorical: list[str],
    scale_numeric: bool,
    feature_importance_mode: str,
    custom_feature_weights: dict[str, float],
    custom_feature_clip: float,
):
    """Build ordinary preprocessing or prepend the custom weighted score."""
    if feature_importance_mode == "machine_learning":
        return make_preprocessor(numeric, categorical, scale_numeric)
    weighted_numeric = list(numeric)
    if CUSTOM_FEATURE_SCORE_COLUMN not in weighted_numeric:
        weighted_numeric.append(CUSTOM_FEATURE_SCORE_COLUMN)
    columns = make_preprocessor(
        weighted_numeric, categorical, scale_numeric
    )
    return Pipeline([
        (
            "custom_importance",
            CustomFeatureImportanceTransformer(
                custom_feature_weights,
                clip=custom_feature_clip,
            ),
        ),
        ("columns", columns),
    ])


def transformed_monotonic_vector(preprocessor: ColumnTransformer, feature_constraints: dict[str, int]) -> list[int]:
    names = preprocessor.get_feature_names_out()
    result: list[int] = []
    for name in names:
        direction = 0
        if name.startswith("numeric__"):
            raw = name.removeprefix("numeric__")
            # Missing indicators never receive monotonic constraints.
            if not raw.startswith("missingindicator_"):
                direction = int(feature_constraints.get(raw, 0))
        result.append(direction)
    return result


class CascadeForestClassifier(ClassifierMixin, BaseEstimator):
    """Small-data cascade forest with out-of-fold probability augmentation.

    Constraints are explicit limits on depth, leaves, estimators and cascade
    layers.  This is an experimental challenger, not an implementation of a
    specific proprietary "deep forest" package.
    """

    def __init__(self, n_layers: int = 3, n_estimators: int = 250, max_depth: int = 7,
                 min_samples_leaf: int = 4, inner_folds: int = 3,
                 min_improvement: float = 0.002, random_state: int = RANDOM_STATE):
        self.n_layers = n_layers
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.inner_folds = inner_folds
        self.min_improvement = min_improvement
        self.random_state = random_state

    def _pair(self, layer: int):
        common = dict(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf, class_weight="balanced_subsample",
            max_features="sqrt", n_jobs=1, random_state=self.random_state + layer,
        )
        return RandomForestClassifier(**common), ExtraTreesClassifier(**common)

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.classes_ = np.array([0, 1])
        self.layers_: list[tuple[Any, Any]] = []
        current = X
        class_counts = np.bincount(y, minlength=2)
        folds = max(2, min(self.inner_folds, int(class_counts.min())))
        cv = StratifiedKFold(folds, shuffle=True, random_state=self.random_state)
        best_loss = np.inf
        for layer in range(self.n_layers):
            oof = np.zeros((len(y), 4), dtype=float)
            for train, valid in cv.split(current, y):
                rf, et = self._pair(layer)
                fold_weights = None if weights is None else weights[train]
                rf.fit(current[train], y[train], sample_weight=fold_weights)
                et.fit(current[train], y[train], sample_weight=fold_weights)
                oof[valid, :2] = rf.predict_proba(current[valid])
                oof[valid, 2:] = et.predict_proba(current[valid])
            probability = (oof[:, 1] + oof[:, 3]) / 2
            loss = log_loss(y, np.clip(probability, 1e-6, 1 - 1e-6))
            if layer > 0 and best_loss - loss < self.min_improvement:
                break
            best_loss = min(best_loss, loss)
            rf, et = self._pair(layer)
            rf.fit(current, y, sample_weight=weights)
            et.fit(current, y, sample_weight=weights)
            self.layers_.append((rf, et))
            current = np.column_stack([current, oof])
        self.n_layers_fitted_ = len(self.layers_)
        return self

    def predict_proba(self, X):
        current = np.asarray(X, dtype=float)
        final = None
        for rf, et in self.layers_:
            p_rf, p_et = rf.predict_proba(current), et.predict_proba(current)
            final = (p_rf + p_et) / 2
            current = np.column_stack([current, p_rf, p_et])
        return final

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def normalize_fold_type(value: str | None) -> str:
    """Normalize CLI/config spellings for the supported engineering evaluations."""
    normalized = canonical(value or "balanced").replace("_", "-")
    aliases = {
        "balanced": "balanced",
        "stratifiedgroupkfold": "balanced",
        "stratified-group-k-fold": "balanced",
        "stratified-group-kfold": "balanced",
        "holdout-700": "holdout-700",
        "validate-700": "holdout-700",
        "holdout-non-700": "holdout-non-700",
        "validate-non-700": "holdout-non-700",
    }
    if normalized not in aliases:
        raise ValueError(
            f"Unsupported fold type {value!r}. Choose balanced, holdout-700, "
            "or holdout-non-700."
        )
    return aliases[normalized]


def is_700_parent_group(value: Any) -> bool:
    """Return True when a parent-design identifier contains a distinct 700 token."""
    return bool(re.search(r"(?:^|\D)700(?:\D|$)", str(value).strip(), flags=re.IGNORECASE))


def safe_splits(
    y: np.ndarray,
    groups: np.ndarray | None,
    requested: int,
    seed: int,
    fold_type: str = "balanced",
):
    """Build balanced grouped CV or one directional parent-family holdout.

    The returned evaluation indices identify the rows on which metrics are
    calculated. Balanced CV evaluates every row. Directional holdouts evaluate
    only the selected held-out family while keeping all related designs together.
    """
    fold_type = normalize_fold_type(fold_type)
    min_class = int(np.bincount(y, minlength=2).min())
    if min_class < 2:
        raise ValueError("At least two labeled examples of each class are required.")

    if fold_type != "balanced":
        if groups is None:
            raise ValueError(
                f"{fold_type} requires a usable parent-design group column. "
                "Set group_column to parent_design_id in the configuration."
            )
        group_values = np.asarray(groups, dtype=str)
        family_700 = np.array([is_700_parent_group(value) for value in group_values])
        if not family_700.any() or family_700.all():
            raise ValueError(
                f"{fold_type} requires both 700-family and non-700 parent_design_id values."
            )
        validation_mask = family_700 if fold_type == "holdout-700" else ~family_700
        valid = np.flatnonzero(validation_mask)
        train = np.flatnonzero(~validation_mask)
        if len(np.unique(y[train])) < 2:
            raise ValueError(
                f"{fold_type} training rows contain only one pass/fail class; "
                "the requested directional holdout cannot train a classifier."
            )
        if len(np.unique(y[valid])) < 2:
            raise ValueError(
                f"{fold_type} validation rows contain only one pass/fail class; "
                "ROC-AUC and balanced validation cannot be calculated."
            )
        validation_name = (
            "700 family" if fold_type == "holdout-700" else "non-700 families"
        )
        training_name = (
            "non-700 families" if fold_type == "holdout-700" else "700 family"
        )
        return (
            [(train, valid)],
            f"ParentFamilyHoldout(validate {validation_name}; train {training_name})",
            valid,
        )

    if groups is not None and len(np.unique(groups)) >= 3:
        group_count = len(np.unique(groups))
        n = max(2, min(requested, min_class, group_count))
        splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
        splits = list(splitter.split(np.zeros(len(y)), y, groups))
        # Some tiny grouped data sets cannot put both labels in each fold.
        if all(len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2 for tr, va in splits):
            return splits, f"StratifiedGroupKFold({n})", np.arange(len(y))
        n = max(2, min(requested, group_count))
        splitter2 = GroupKFold(n_splits=n)
        splits = list(splitter2.split(np.zeros(len(y)), y, groups))
        if all(len(np.unique(y[tr])) == 2 for tr, _ in splits):
            return splits, f"GroupKFold({n})", np.arange(len(y))
        warnings.warn("Groups could not produce valid class-balanced training folds; using stratified row CV.")
    n = max(2, min(requested, min_class))
    splitter = StratifiedKFold(n_splits=n, shuffle=True, random_state=seed)
    return (
        list(splitter.split(np.zeros(len(y)), y)),
        f"StratifiedKFold({n})",
        np.arange(len(y)),
    )


def candidate_models(
    numeric: list[str],
    categorical: list[str],
    constraints: dict[str, int],
    seed: int,
    feature_importance_mode: str = "machine_learning",
    custom_feature_weights: dict[str, float] | None = None,
    custom_feature_clip: float = 4.0,
):
    # The two settings per family expose useful bias/variance choices without an
    # expensive search that would be unjustified at ~100 simulations.
    candidates: dict[str, Any] = {}
    for strength, l1 in [(0.10, 0.15), (1.0, 0.50), (10.0, 0.80)]:
        name = f"elastic_net_logistic_C{strength:g}_l1{l1:g}"
        candidates[name] = Pipeline([
            (
                "preprocess",
                make_model_preprocessor(
                    numeric,
                    categorical,
                    True,
                    feature_importance_mode,
                    custom_feature_weights or {},
                    custom_feature_clip,
                ),
            ),
            ("model", LogisticRegression(
                penalty="elasticnet", solver="saga", C=strength, l1_ratio=l1,
                class_weight="balanced", max_iter=10000, random_state=seed,
            )),
        ])

    for leaf, l2 in [(8, 1.0), (15, 3.0), (25, 5.0)]:
        pre = make_model_preprocessor(
            numeric,
            categorical,
            False,
            feature_importance_mode,
            custom_feature_weights or {},
            custom_feature_clip,
        )
        # Fit a disposable preprocessor so transformed feature names and the
        # corresponding constraint vector are known inside each outer fold.
        # A wrapper below replaces the model constraint after preprocessing.
        model = HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=250, max_leaf_nodes=leaf, max_depth=5,
            min_samples_leaf=max(4, leaf // 2), l2_regularization=l2,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
            random_state=seed,
        )
        candidates[f"constrained_gbt_leaves{leaf}_l2{l2:g}"] = ConstraintAwarePipeline(pre, model, constraints)

    for depth, leaf in [(5, 5), (8, 4)]:
        candidates[f"constrained_deep_forest_depth{depth}_leaf{leaf}"] = Pipeline([
            (
                "preprocess",
                make_model_preprocessor(
                    numeric,
                    categorical,
                    False,
                    feature_importance_mode,
                    custom_feature_weights or {},
                    custom_feature_clip,
                ),
            ),
            ("model", CascadeForestClassifier(
                n_layers=3, n_estimators=220, max_depth=depth,
                min_samples_leaf=leaf, inner_folds=3, random_state=seed,
            )),
        ])
    return candidates


class ConstraintAwarePipeline(ClassifierMixin, BaseEstimator):
    """Fits preprocessing first, then applies named monotonic GBT constraints."""

    def __init__(self, preprocess, model, feature_constraints):
        self.preprocess = preprocess
        self.model = model
        self.feature_constraints = feature_constraints

    def fit(self, X, y, sample_weight=None):
        self.preprocess_ = clone(self.preprocess)
        Xt = self.preprocess_.fit_transform(X, y)
        vector = transformed_monotonic_vector(self.preprocess_, self.feature_constraints)
        self.model_ = clone(self.model).set_params(monotonic_cst=vector)
        # HistGradientBoosting's internal stratified validation split is not
        # viable when an outer-CV training fold contains only a few rows.  A
        # one-row validation set cannot contain both classes.  Disable early
        # stopping in that case and reduce the leaf minimum enough to permit a
        # split; the outer grouped CV remains the performance evaluation.
        validation_fraction = self.model_.get_params().get("validation_fraction", 0.1)
        validation_rows = int(math.ceil(len(y) * float(validation_fraction)))
        if validation_rows < len(np.unique(y)):
            self.model_.set_params(early_stopping=False)
        configured_leaf = int(self.model_.get_params().get("min_samples_leaf", 1))
        effective_leaf = max(1, min(configured_leaf, len(y) // 4))
        self.model_.set_params(min_samples_leaf=effective_leaf)
        self.early_stopping_used_ = self.model_.get_params()["early_stopping"]
        self.effective_min_samples_leaf_ = effective_leaf
        self.model_.fit(Xt, y, sample_weight=sample_weight)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(self.preprocess_.transform(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def metric_row(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "log_loss": log_loss(y, p),
        "brier": brier_score_loss(y, p),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision_pass": precision_score(y, pred, zero_division=0),
        "recall_pass": recall_score(y, pred, zero_division=0),
        "recall_fail": recall_score(1 - y, 1 - pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def choose_threshold(y: np.ndarray, p: np.ndarray) -> float:
    # Prefer failure sensitivity when balanced accuracy is tied, then maximize
    # distance from the nearest OOF probability. This avoids selecting the
    # first perfect threshold immediately beside the hardest failure.
    best = (-np.inf, -np.inf, -np.inf, 0.5)
    for threshold in np.linspace(0.10, 0.90, 161):
        pred = (p >= threshold).astype(int)
        score = balanced_accuracy_score(y, pred)
        fail_recall = recall_score(1 - y, 1 - pred, zero_division=0)
        nearest_probability_margin = float(np.min(np.abs(p - threshold)))
        candidate = (score, fail_recall, nearest_probability_margin, float(threshold))
        if candidate[:3] > best[:3]:
            best = candidate
    return best[3]


def bootstrap_intervals(y: np.ndarray, p: np.ndarray, groups: np.ndarray | None,
                        iterations: int = 500, seed: int = RANDOM_STATE):
    rng = np.random.default_rng(seed)
    values = {"roc_auc": [], "pr_auc": [], "balanced_accuracy": [], "brier": []}
    if groups is None:
        units = np.arange(len(y)); unit_rows = {i: np.array([i]) for i in units}
    else:
        units = np.unique(groups); unit_rows = {u: np.flatnonzero(groups == u) for u in units}
    for _ in range(iterations):
        sampled = rng.choice(units, size=len(units), replace=True)
        idx = np.concatenate([unit_rows[u] for u in sampled])
        if len(np.unique(y[idx])) < 2:
            continue
        m = metric_row(y[idx], p[idx])
        for key in values:
            values[key].append(m[key])
    return {key: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
            for key, v in values.items() if v}


def fit_with_sample_weight(estimator, X: pd.DataFrame, y: np.ndarray,
                           sample_weight: np.ndarray | None = None):
    """Fit any candidate while routing weights through sklearn pipelines."""
    if sample_weight is None:
        return estimator.fit(X, y)
    if isinstance(estimator, Pipeline):
        return estimator.fit(X, y, model__sample_weight=sample_weight)
    return estimator.fit(X, y, sample_weight=sample_weight)


def cross_validated_predictions(models: dict[str, Any], X: pd.DataFrame, y: np.ndarray,
                                splits, sample_weight: np.ndarray | None = None,
                                evaluation_indices: np.ndarray | None = None,
                                verbose: bool = True):
    predictions: dict[str, np.ndarray] = {}
    errors: dict[str, str] = {}
    for model_index, (name, estimator) in enumerate(models.items(), 1):
        if verbose:
            print(f"[{model_index}/{len(models)}] Evaluating {name} ...", flush=True)
        oof = np.full(len(y), np.nan)
        try:
            for fold, (train, valid) in enumerate(splits):
                fitted = clone(estimator)
                fold_weights = None if sample_weight is None else sample_weight[train]
                fit_with_sample_weight(fitted, X.iloc[train], y[train], fold_weights)
                oof[valid] = fitted.predict_proba(X.iloc[valid])[:, 1]
            evaluated = (
                np.arange(len(y))
                if evaluation_indices is None
                else np.asarray(evaluation_indices, dtype=int)
            )
            if np.isnan(oof[evaluated]).any():
                raise RuntimeError("OOF prediction coverage is incomplete")
            predictions[name] = oof[evaluated]
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"{name} failed and will be skipped: {errors[name]}")
    if not predictions:
        raise RuntimeError(f"Every predictive model failed: {errors}")
    return predictions, errors


def augmented_predictions_on_confirmed(
    models: dict[str, Any], X_confirmed: pd.DataFrame, y_confirmed: np.ndarray,
    confirmed_splits, confirmed_groups: np.ndarray | None,
    X_assumed: pd.DataFrame, y_assumed: np.ndarray,
    assumed_groups: np.ndarray | None, cfg: ElectroConfig,
):
    """Evaluate assumption-augmented fits only on held-out confirmed outcomes.

    Assumed rows sharing a design group with a confirmed validation fold are
    excluded from that fold's training data to prevent design leakage.
    """
    predictions: dict[str, np.ndarray] = {}
    errors: dict[str, str] = {}
    for model_index, (name, estimator) in enumerate(models.items(), 1):
        print(f"[{model_index}/{len(models)}] Evaluating augmented {name} ...", flush=True)
        oof = np.full(len(y_confirmed), np.nan)
        try:
            for train, valid in confirmed_splits:
                keep_assumed = np.ones(len(y_assumed), dtype=bool)
                if confirmed_groups is not None and assumed_groups is not None:
                    validation_groups = set(confirmed_groups[valid])
                    keep_assumed = np.array([g not in validation_groups for g in assumed_groups])
                X_train = pd.concat(
                    [X_confirmed.iloc[train], X_assumed.loc[keep_assumed]], ignore_index=True
                )
                y_train = np.concatenate([y_confirmed[train], y_assumed[keep_assumed]])
                weights = np.concatenate([
                    np.full(len(train), cfg.confirmed_label_weight, dtype=float),
                    np.full(int(keep_assumed.sum()), cfg.assumed_label_weight, dtype=float),
                ])
                fitted = clone(estimator)
                fit_with_sample_weight(fitted, X_train, y_train, weights)
                oof[valid] = fitted.predict_proba(X_confirmed.iloc[valid])[:, 1]
            if np.isnan(oof).any():
                raise RuntimeError("OOF prediction coverage is incomplete")
            predictions[name] = oof
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"Augmented {name} failed and will be skipped: {errors[name]}")
    return predictions, errors


def add_hybrid_candidates(predictions: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = dict(predictions)
    baseline = max((k for k in predictions if k.startswith("elastic_net")),
                   key=lambda k: np.var(predictions[k]), default=None)
    gbt = max((k for k in predictions if k.startswith("constrained_gbt")),
              key=lambda k: np.var(predictions[k]), default=None)
    forest = max((k for k in predictions if k.startswith("constrained_deep")),
                 key=lambda k: np.var(predictions[k]), default=None)
    if baseline and gbt:
        for weight in (0.25, 0.50, 0.75):
            out[f"hybrid_logistic_{1-weight:.2f}_gbt_{weight:.2f}"] = (
                (1 - weight) * predictions[baseline] + weight * predictions[gbt]
            )
    if baseline and gbt and forest:
        out["hybrid_three_model_equal"] = (
            predictions[baseline] + predictions[gbt] + predictions[forest]
        ) / 3
    return out


def family(name: str) -> str:
    if name.startswith("elastic_net"): return "predictive_baseline"
    if name.startswith("constrained_gbt"): return "primary_nonlinear"
    if name.startswith("constrained_deep"): return "experimental_challenger"
    return "hybrid"


def select_models(
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
    groups=None,
    confirmed_mask: np.ndarray | None = None,
):
    """Rank candidates with confirmed false-pass safety ahead of soft metrics."""
    rows = []
    if confirmed_mask is None:
        confirmed_mask = np.ones(len(y), dtype=bool)
    confirmed_mask = np.asarray(confirmed_mask, dtype=bool)
    for name, p in predictions.items():
        threshold = choose_threshold(y, p)
        row = {"model": name, "family": family(name), "threshold": threshold}
        row.update(metric_row(y, p, threshold))
        confirmed_fail_mask = confirmed_mask & (y == 0)
        confirmed_pass_mask = confirmed_mask & (y == 1)
        predicted = (p >= threshold).astype(int)
        row["confirmed_false_passes"] = int(
            np.sum(predicted[confirmed_fail_mask] == 1)
        )
        row["confirmed_false_fails"] = int(
            np.sum(predicted[confirmed_pass_mask] == 0)
        )
        row["confirmed_fail_recall"] = (
            float(np.mean(predicted[confirmed_fail_mask] == 0))
            if confirmed_fail_mask.any() else np.nan
        )
        row["confirmed_pass_recall"] = (
            float(np.mean(predicted[confirmed_pass_mask] == 1))
            if confirmed_pass_mask.any() else np.nan
        )
        # Ranking rewards discrimination and calibration; PR-AUC is emphasized
        # because pass/fail data may be imbalanced.
        row["selection_score"] = (
            0.40 * row["pr_auc"] + 0.25 * row["roc_auc"] +
            0.20 * row["balanced_accuracy"] + 0.15 * (1 - row["brier"])
        )
        rows.append(row)
    # In a high-voltage screening application, a confirmed failure predicted as
    # passing is more serious than a small improvement in AUC or calibration.
    # The remaining metrics decide among models with equal confirmed safety.
    metrics = pd.DataFrame(rows).sort_values(
        [
            "confirmed_false_passes", "confirmed_fail_recall",
            "selection_score", "pr_auc", "brier",
        ],
        ascending=[True, False, False, False, True],
    ).reset_index(drop=True)
    best_name = str(metrics.iloc[0]["model"])
    intervals = bootstrap_intervals(y, predictions[best_name], groups)
    return metrics, best_name, intervals


class ProbabilityEnsemble(ClassifierMixin, BaseEstimator):
    def __init__(self, components: list[tuple[Any, float]], threshold: float, name: str):
        self.components = components
        total = sum(w for _, w in components)
        self.weights = [w / total for _, w in components]
        self.threshold = float(threshold)
        self.name = name
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None):
        """Compatibility method: components are deliberately pre-fitted."""
        return self

    def predict_proba(self, X):
        p = sum(w * model.predict_proba(X)[:, 1]
                for (model, _), w in zip(self.components, self.weights))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


def parse_hybrid(name: str, base_models: dict[str, Any], best_by_family: dict[str, str], threshold: float):
    if name.startswith("hybrid_logistic"):
        match = re.search(r"logistic_([0-9.]+)_gbt_([0-9.]+)", name)
        w1, w2 = float(match.group(1)), float(match.group(2))
        return ProbabilityEnsemble([
            (base_models[best_by_family["predictive_baseline"]], w1),
            (base_models[best_by_family["primary_nonlinear"]], w2),
        ], threshold, name)
    if name == "hybrid_three_model_equal":
        return ProbabilityEnsemble([
            (base_models[best_by_family[f]], 1.0) for f in
            ("predictive_baseline", "primary_nonlinear", "experimental_challenger")
        ], threshold, name)
    return base_models[name]


def label_source_weights(sources: pd.Series, cfg: ElectroConfig) -> np.ndarray:
    """Convert auditable label provenance into conservative fitting weights."""
    normalized = sources.astype(str)
    return np.select(
        [
            normalized.eq("confirmed_borderline"),
            normalized.isin({"assumed_perspective_1", "assumed_perspective_2"}),
        ],
        [cfg.borderline_confirmed_label_weight, cfg.assumed_label_weight],
        default=cfg.confirmed_label_weight,
    ).astype(float)


def fit_prediction_scenario(
    scenario_name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    sources: pd.Series,
    groups: np.ndarray | None,
    candidates: dict[str, Any],
    cfg: ElectroConfig,
    fold_type: str,
) -> dict[str, Any]:
    """Evaluate and fit one provenance-defined pass/fail interpretation."""
    splits, cv_name, evaluation_indices = safe_splits(
        y, groups, cfg.cv_folds, cfg.random_state, fold_type
    )
    weights = label_source_weights(sources, cfg)
    base_predictions, errors = cross_validated_predictions(
        candidates,
        X,
        y,
        splits,
        sample_weight=weights,
        evaluation_indices=evaluation_indices,
    )
    evaluation_y = y[evaluation_indices]
    evaluation_sources = sources.iloc[evaluation_indices].reset_index(drop=True)
    evaluation_groups = (
        groups[evaluation_indices] if groups is not None else None
    )
    confirmed_mask = evaluation_sources.isin(CONFIRMED_LABEL_SOURCES).to_numpy()
    candidate_metrics, _, _ = select_models(
        evaluation_y,
        base_predictions,
        evaluation_groups,
        confirmed_mask=confirmed_mask,
    )
    best_by_family: dict[str, str] = {}
    for model_family in (
        "predictive_baseline", "primary_nonlinear", "experimental_challenger"
    ):
        subset = candidate_metrics[candidate_metrics.family == model_family]
        if not subset.empty:
            best_by_family[model_family] = str(subset.iloc[0].model)
    family_predictions = {
        name: base_predictions[name] for name in best_by_family.values()
    }
    predictions = add_hybrid_candidates(family_predictions)
    metrics, best_name, intervals = select_models(
        evaluation_y,
        predictions,
        evaluation_groups,
        confirmed_mask=confirmed_mask,
    )
    fitted_components: dict[str, Any] = {}
    for name in set(best_by_family.values()):
        fitted_components[name] = fit_with_sample_weight(
            clone(candidates[name]), X, y, weights
        )
    threshold = float(
        metrics.loc[metrics.model == best_name, "threshold"].iloc[0]
    )
    model = parse_hybrid(best_name, fitted_components, best_by_family, threshold)
    if not best_name.startswith("hybrid"):
        model.threshold = threshold
    return {
        "scenario": scenario_name,
        "model": model,
        "model_name": best_name,
        "threshold": threshold,
        "metrics": metrics,
        "candidate_metrics": candidate_metrics,
        "predictions": predictions,
        "intervals": intervals,
        "best_by_family": best_by_family,
        "fitted_components": fitted_components,
        "cv_method": cv_name,
        "fold_type": fold_type,
        "evaluation_indices": evaluation_indices,
        "evaluation_row_count": int(len(evaluation_indices)),
        "row_count": int(len(y)),
        "class_counts": {"fail": int((1 - y).sum()), "pass": int(y.sum())},
        "label_source_counts": {
            str(k): int(v) for k, v in sources.value_counts().items()
        },
        "errors": errors,
    }


def match_response_columns(columns: Iterable[str], patterns: Sequence[str]) -> list[str]:
    compiled = [re.compile(p, re.I) for p in patterns]
    return [c for c in columns if any(p.search(c) for p in compiled)]


def match_surrogate_feature_columns(columns: Iterable[str], patterns: Sequence[str]) -> list[str]:
    """Return only true pre-simulation design and operating-condition fields."""
    compiled = [re.compile(p, re.I) for p in patterns]
    return [c for c in columns if any(p.search(c) for p in compiled)]


def regression_splits(groups: np.ndarray | None, n_rows: int, requested: int, seed: int):
    """Create design-grouped surrogate folds, with an explicit no-group fallback."""
    if groups is not None:
        unique_groups = np.unique(groups)
        if len(unique_groups) >= 2:
            folds = min(requested, len(unique_groups))
            splitter = GroupKFold(n_splits=folds)
            return list(splitter.split(np.zeros(n_rows), groups=groups)), f"GroupKFold({folds})", len(unique_groups)
        warnings.warn("Surrogate validation has fewer than two design groups; using row-level KFold.")
    folds = min(requested, max(2, n_rows // 10))
    folds = min(folds, n_rows)
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(n_rows))), f"KFold({folds}; no usable groups)", 0


class SurrogateSet:
    """One constrained GBT regressor per post-simulation response."""
    def __init__(self, models: dict[str, Any], feature_columns: list[str], response_columns: list[str],
                 validation: pd.DataFrame):
        self.models = models
        self.feature_columns = feature_columns
        self.response_columns = response_columns
        self.validation = validation

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reindex(columns=self.feature_columns)
        return pd.DataFrame({name: model.predict(X) for name, model in self.models.items()}, index=X.index)


# Stable class locations for portable joblib serialization.
for _portable_class in (
    ElectroConfig, CascadeForestClassifier, ConstraintAwarePipeline,
    ProbabilityEnsemble, SurrogateSet,
):
    _portable_class.__module__ = "electro_assistive_predictive_model"


def fit_surrogates(df: pd.DataFrame, surrogate_features: list[str], response_columns: list[str],
                   cfg: ElectroConfig, group_column: str | None) -> SurrogateSet | None:
    # Surrogate inputs are independently whitelisted from the complete data set.
    # They do not inherit the classifier schema and never include E/Q/DSP fields.
    surrogate_features = [
        c for c in surrogate_features
        if c not in response_columns and not df[c].isna().all() and df[c].nunique(dropna=True) > 1
    ]
    if not response_columns or len(surrogate_features) < 2:
        return None
    X = df[surrogate_features].copy()
    numeric, categorical = infer_feature_types(X)
    validation_rows = []
    models: dict[str, Any] = {}
    for response in response_columns:
        y = pd.to_numeric(df[response], errors="coerce")
        known = y.notna().to_numpy()
        if known.sum() < max(20, 4 * max(1, len(surrogate_features) // 10)) or y[known].nunique() < 4:
            continue
        Xk, yk = X.loc[known], y.loc[known].to_numpy(float)
        response_groups = None
        if group_column:
            response_groups = (
                df.loc[known, group_column]
                .fillna("__missing_group__")
                .astype(str)
                .to_numpy()
            )
        response_splits, validation_name, group_count = regression_splits(
            response_groups, len(yk), cfg.cv_folds, cfg.random_state
        )
        oof = np.full(len(yk), np.nan)
        baseline_oof = np.full(len(yk), np.nan)
        for tr, va in response_splits:
            pre = make_preprocessor(numeric, categorical, False)
            Xt = pre.fit_transform(Xk.iloc[tr])
            vector = transformed_monotonic_vector(pre, cfg.monotonic_constraints)
            reg = HistGradientBoostingRegressor(
                learning_rate=0.05, max_iter=250, max_leaf_nodes=15, max_depth=5,
                min_samples_leaf=max(5, min(15, len(tr) // 6)), l2_regularization=3.0,
                monotonic_cst=vector, early_stopping=True, random_state=cfg.random_state,
            )
            reg.fit(Xt, yk[tr]); oof[va] = reg.predict(pre.transform(Xk.iloc[va]))
            baseline_oof[va] = np.median(yk[tr])
        rmse = float(np.sqrt(np.mean((yk - oof) ** 2)))
        mae = float(np.mean(np.abs(yk - oof)))
        baseline_mae = float(np.mean(np.abs(yk - baseline_oof)))
        r2 = float(1 - np.sum((yk - oof) ** 2) / max(EPS, np.sum((yk - yk.mean()) ** 2)))
        skill = 1 - mae / max(EPS, baseline_mae)
        validation_rows.append({
            "response": response, "n": len(yk), "design_groups": group_count,
            "validation": validation_name, "mae": mae, "rmse": rmse,
            "r2": r2, "median_baseline_mae": baseline_mae,
            "skill_vs_median": skill,
            "recommendation_ready": bool(
                r2 >= cfg.surrogate_min_r2
                and skill >= cfg.surrogate_min_skill_vs_median
            ),
        })
        pre = make_preprocessor(numeric, categorical, False)
        Xt = pre.fit_transform(Xk)
        vector = transformed_monotonic_vector(pre, cfg.monotonic_constraints)
        reg = HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=250, max_leaf_nodes=15, max_depth=5,
            min_samples_leaf=max(5, min(15, len(yk) // 6)), l2_regularization=3.0,
            monotonic_cst=vector, early_stopping=True, random_state=cfg.random_state,
        )
        reg.fit(Xt, yk)
        models[response] = Pipeline([("preprocess", pre), ("model", reg)])
    if not models:
        return None
    validation = pd.DataFrame(validation_rows).sort_values("skill_vs_median", ascending=False)
    return SurrogateSet(models, surrogate_features, list(models), validation)


def check_physics(row: pd.Series, cfg: ElectroConfig) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    def value(name):
        return pd.to_numeric(pd.Series([row.get(name, np.nan)]), errors="coerce").iloc[0]
    positive_names = [
        name for name, rule in cfg.mutable_rules.items()
        if name in row.index and rule.get("positive", True)
    ]
    for name in positive_names:
        v = value(name)
        if pd.notna(v) and v <= 0:
            reasons.append(f"{name} must be positive")
    conductor, shield = value("conductor_diameter_mm"), value("shield_diameter_mm")
    shell = value("shell_mean_diameter_mm")
    if pd.notna(conductor) and pd.notna(shield) and shield < conductor + 2 * cfg.required_clearance_mm:
        reasons.append("shield diameter violates conductor radial clearance")
    inner = shield if pd.notna(shield) else conductor
    if pd.notna(inner) and pd.notna(shell) and shell < inner + 2 * cfg.shell_wall_min_mm:
        reasons.append("shell diameter violates minimum wall/clearance")
    shield_len, conductor_len = value("shield_length_mm"), value("conductor_length_mm")
    if pd.notna(shield_len) and pd.notna(conductor_len) and shield_len >= conductor_len:
        reasons.append("shield length must be shorter than conductor length")
    return not reasons, reasons


def local_bounds(row: pd.Series, df_reference: pd.DataFrame, cfg: ElectroConfig):
    result = {}
    for name, rule in cfg.mutable_rules.items():
        if name not in row or name not in df_reference:
            continue
        current = pd.to_numeric(pd.Series([row[name]]), errors="coerce").iloc[0]
        observed = pd.to_numeric(df_reference[name], errors="coerce").dropna()
        if pd.isna(current) or observed.empty:
            continue
        span = max(EPS, observed.max() - observed.min())
        if "span_fraction" in rule:
            delta = float(rule["span_fraction"]) * span
            low, high = current - delta, current + delta
        else:
            low = rule.get("absolute_low", current * rule.get("relative_low", 1 - cfg.max_relative_change_per_feature))
            high = rule.get("absolute_high", current * rule.get("relative_high", 1 + cfg.max_relative_change_per_feature))
        observed_low = float(observed.min())
        observed_high = float(observed.max())
        margin_low = observed_low - 0.05 * span
        margin_high = observed_high + 0.05 * span
        if observed_low <= current <= observed_high:
            # Ordinary cases stay close to the observed domain.
            low = max(float(low), margin_low)
            high = min(float(high), margin_high)
        elif current < observed_low:
            # An already out-of-domain deficient design must be allowed to move
            # toward the training domain rather than producing empty bounds.
            low = min(float(low), float(current))
            high = min(max(float(high), observed_low), margin_high)
        else:
            low = max(min(float(low), observed_high), margin_low)
            high = max(float(high), float(current))
        if high > low:
            result[name] = (low, high, float(current), float(max(EPS, observed.std())))
    return result


def diagnose_geometry(
    row: pd.Series,
    reference: pd.DataFrame,
    cfg: ElectroConfig,
) -> dict[str, Any]:
    """Diagnose the current geometry before selecting a redesign control."""
    base = recompute_derived_geometry(pd.DataFrame([row])).iloc[0]
    ref = recompute_derived_geometry(reference.copy())
    current_clearance = pd.to_numeric(
        pd.Series([base.get("conductor_to_shield_radial_clearance_mm", np.nan)]),
        errors="coerce",
    ).iloc[0]
    conductor = pd.to_numeric(
        pd.Series([base.get("conductor_diameter_mm", np.nan)]), errors="coerce"
    ).iloc[0]
    clearance_reference = pd.to_numeric(
        ref.get("conductor_to_shield_radial_clearance_mm", pd.Series(dtype=float)),
        errors="coerce",
    ).dropna()
    clearance_reference = clearance_reference[clearance_reference > 0]
    target = float(cfg.required_clearance_mm)
    critical = float(cfg.required_clearance_mm)
    if not clearance_reference.empty:
        target = max(
            target,
            float(clearance_reference.quantile(cfg.clearance_target_quantile)),
        )
        critical = max(
            float(cfg.required_clearance_mm),
            float(clearance_reference.quantile(cfg.clearance_critical_quantile)),
        )
    severity = 0.0
    if pd.notna(current_clearance) and current_clearance < target:
        denominator = max(target - critical, 0.25 * target, EPS)
        severity = float(np.clip((target - float(current_clearance)) / denominator, 0.0, 1.0))
    normalized = (
        float(current_clearance) / float(conductor)
        if pd.notna(current_clearance) and pd.notna(conductor) and abs(float(conductor)) > EPS
        else np.nan
    )
    radial_deficiency = severity >= float(cfg.clearance_diagnosis_severity_threshold)
    if radial_deficiency:
        primary_control = "shield_diameter_mm"
        preferred_direction = 1
        diagnosis = (
            "conductor-to-shield radial clearance is below the reference target; "
            "increase radial shield position before evaluating secondary controls"
        )
    else:
        primary_control = ""
        preferred_direction = 0
        diagnosis = (
            "no severe radial-clearance deficiency was detected; compare shield controls "
            "using learned regional-stress response and alignment checks"
        )
    correction_delta = (
        max(0.0, 2.0 * (target - float(current_clearance)))
        if pd.notna(current_clearance) else 0.0
    )
    return {
        "primary_diagnosis": diagnosis,
        "primary_control": primary_control,
        "preferred_direction": preferred_direction,
        "clearance_deficiency_detected": radial_deficiency,
        "clearance_current_mm": float(current_clearance) if pd.notna(current_clearance) else np.nan,
        "clearance_target_mm": target,
        "clearance_critical_mm": critical,
        "normalized_clearance": normalized,
        "deficiency_severity": severity,
        "target_control_delta_mm": correction_delta,
    }


def _snap_candidate_value(value: float, current: float, step: float) -> float:
    delta = value - current
    snapped = np.sign(delta) * max(step, round(abs(delta) / step) * step)
    return float(current + snapped)


def generate_counterfactuals(
    row: pd.Series,
    bounds: dict[str, tuple[float, float, float, float]],
    n: int,
    max_changed: int,
    seed: int,
    cfg: ElectroConfig | None = None,
    diagnosis: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Generate a deterministic, manufacturable engineering grid.

    ``seed`` is retained for call compatibility; grid generation is deliberate
    rather than random.  The candidate count is now an evaluation budget.
    """
    del seed
    cfg = cfg or ElectroConfig()
    diagnosis = diagnosis or {}
    candidates: list[pd.Series] = []
    values_by_feature: dict[str, list[float]] = {}
    fractions = list(cfg.recommendation_grid_fractions)

    for name, (low, high, current, _) in bounds.items():
        step = float(cfg.engineering_steps_mm.get(name, 1.0))
        values: set[float] = set()
        for direction, endpoint in ((-1.0, low), (1.0, high)):
            available = abs(float(endpoint) - current)
            if available + EPS < step:
                continue
            for fraction in fractions:
                proposed = current + direction * available * fraction
                snapped = _snap_candidate_value(proposed, current, step)
                if low - EPS <= snapped <= high + EPS and abs(snapped - current) >= step - EPS:
                    values.add(round(snapped, 10))

        if name == diagnosis.get("primary_control"):
            preferred = int(diagnosis.get("preferred_direction", 0))
            correction = float(diagnosis.get("target_control_delta_mm", 0.0))
            for fraction in fractions:
                proposed = current + preferred * max(step, correction * fraction)
                snapped = _snap_candidate_value(proposed, current, step)
                if low - EPS <= snapped <= high + EPS:
                    values.add(round(snapped, 10))

        values_by_feature[name] = sorted(values, key=lambda value: abs(value - current))
        for value in values_by_feature[name]:
            new = row.copy().astype(object)
            new[name] = value
            candidates.append(new)

    if (
        max_changed >= 2
        and cfg.recommendation_allow_two_variable_shield
        and "shield_diameter_mm" in values_by_feature
        and "shield_length_mm" in values_by_feature
    ):
        radial_values = values_by_feature["shield_diameter_mm"]
        if diagnosis.get("clearance_deficiency_detected"):
            radial_values = [
                value for value in radial_values
                if value > bounds["shield_diameter_mm"][2]
            ]
        for radial in radial_values[-2:]:
            for vertical in values_by_feature["shield_length_mm"][:2]:
                new = row.copy().astype(object)
                new["shield_diameter_mm"] = radial
                new["shield_length_mm"] = vertical
                candidates.append(new)

    if not candidates:
        return pd.DataFrame(columns=row.index)
    return pd.DataFrame(candidates).drop_duplicates().head(max(1, int(n)))


def redesign_group_for_feature(feature: str) -> str | None:
    """Return the supported physical redesign family for one mutable feature."""
    name = canonical(feature)
    for group, features in REDESIGN_FEATURE_GROUPS.items():
        if name in features:
            return group
    return None


def redesign_group_for_changes(changes: Sequence[str]) -> str:
    """Classify a candidate; mixed/unsupported packages sort behind known groups."""
    groups = [redesign_group_for_feature(name) for name in changes]
    groups = [group for group in groups if group is not None]
    if groups and len(groups) == len(changes) and len(set(groups)) == 1:
        return groups[0]
    return "other"


def redesign_candidate_type_for_changes(changes: Sequence[str]) -> str:
    """Return the specific geometry control changed by one candidate.

    Candidate diversity is intentionally based on the mutable feature, not the
    broad redesign family or movement direction.  In particular,
    ``shield_length_mm`` (vertical movement) and ``shield_diameter_mm``
    (radial movement) are separate recommendation types.
    """
    canonical_changes = [canonical(name) for name in changes]
    if set(canonical_changes) == {"shield_diameter_mm", "shield_length_mm"}:
        return "combined_shield_movement"
    if len(canonical_changes) != 1:
        return "mixed_or_unknown"
    return {
        "shield_length_mm": "shield_vertical_movement",
        "shield_diameter_mm": "shield_radial_movement",
        "conductor_diameter_mm": "conductor_diameter",
        "top_creepage_distance_mm": "top_creepage_distance",
        "bottom_creepage_distance_mm": "bottom_creepage_distance",
    }.get(canonical_changes[0], canonical_changes[0])


def select_diverse_recommendations(
    ranked: pd.DataFrame,
    n_results: int = RECOMMENDATION_RESULT_COUNT,
) -> pd.DataFrame:
    """Preserve ranked priority while allowing at most two of one type."""
    if ranked.empty or n_results <= 0:
        return ranked.head(0).copy()

    # Candidate frames are assembled from several one-control searches and can
    # therefore contain duplicate pandas index labels.  Selecting stored labels
    # with ``.loc`` can expand one chosen label back into several rows, bypassing
    # the quota below.  Use a unique positional index for the final selection.
    working = ranked.reset_index(drop=True)
    selected_positions: list[int] = []
    type_counts: dict[str, int] = {}

    for position, item in working.iterrows():
        candidate_type = str(item.get("redesign_candidate_type", "")).strip()
        if not candidate_type or candidate_type.lower() == "nan":
            changes = [
                value.strip()
                for value in str(item.get("changed_features", "")).split(",")
                if value.strip()
            ]
            candidate_type = redesign_candidate_type_for_changes(changes)
        if type_counts.get(candidate_type, 0) >= 2:
            continue
        working.at[position, "redesign_candidate_type"] = candidate_type
        selected_positions.append(position)
        type_counts[candidate_type] = type_counts.get(candidate_type, 0) + 1
        if len(selected_positions) >= n_results:
            break

    selected = working.iloc[selected_positions].copy()
    selected_type_counts = selected["redesign_candidate_type"].value_counts()
    if not selected_type_counts.empty and int(selected_type_counts.max()) > 2:
        raise RuntimeError(
            "Recommendation diversity validation failed: more than two "
            "candidates use the same geometry control."
        )
    selected["candidate_rank"] = np.arange(1, len(selected) + 1)
    selected["candidate_selection_role"] = np.where(
        selected["recommendation_qualifies"],
        "model_supported_redesign",
        "diagnostic_diverse_alternative",
    )
    return selected


def find_response_column(columns: Iterable[str], target: str) -> str | None:
    """Find a response by canonical name without assuming source capitalization."""
    wanted = canonical(target)
    return next((column for column in columns if canonical(column) == wanted), None)


def recompute_derived_geometry(frame: pd.DataFrame) -> pd.DataFrame:
    """Synchronize dependent geometry after any counterfactual base change."""
    out = frame.copy()
    def numeric(name: str):
        return pd.to_numeric(out[name], errors="coerce") if name in out else None
    conductor, shield, shell = numeric("conductor_diameter_mm"), numeric("shield_diameter_mm"), numeric("shell_mean_diameter_mm")
    shield_length, conductor_length = numeric("shield_length_mm"), numeric("conductor_length_mm")
    top_creep, bottom_creep = numeric("top_creepage_distance_mm"), numeric("bottom_creepage_distance_mm")
    if conductor is not None and shield is not None:
        out["conductor_to_shield_radial_clearance_mm"] = (shield - conductor) / 2.0
        out["conductor_to_shield_clearance_ratio"] = (
            out["conductor_to_shield_radial_clearance_mm"]
            / conductor.replace(0, np.nan)
        )
    if shield is not None and shell is not None:
        out["shield_to_shell_radial_clearance_mm"] = (shell - shield) / 2.0
    if shield_length is not None and conductor_length is not None:
        out["shield_length_over_conductor_length"] = shield_length / conductor_length.replace(0, np.nan)
    if top_creep is not None and bottom_creep is not None:
        out["total_creepage_distance_mm"] = top_creep + bottom_creep
    return out


def build_confirmed_domain(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Capture the operating-condition domain supported by confirmed labels."""
    domain: dict[str, dict[str, Any]] = {}
    candidates = [
        c for c in df.columns
        if re.search(r"(simulation_voltage|applied_voltage|bil_voltage|simulation_type|simulation_mode|polarity)", c)
    ]
    for col in candidates:
        values = df[col].dropna()
        if values.empty:
            continue
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.notna().all() and values.nunique() > 4:
            domain[col] = {"kind": "range", "min": float(numeric.min()), "max": float(numeric.max())}
        else:
            domain[col] = {"kind": "set", "values": sorted(values.astype(str).unique().tolist())}
    return domain


def outside_domain_reasons(df: pd.DataFrame, domain: dict[str, dict[str, Any]]) -> list[str]:
    per_row: list[list[str]] = [[] for _ in range(len(df))]
    for col, rule in domain.items():
        if col not in df:
            for reasons in per_row:
                reasons.append(f"missing confirmed-domain field: {col}")
            continue
        values = df[col].reset_index(drop=True)
        if rule["kind"] == "range":
            numeric = pd.to_numeric(values, errors="coerce")
            mask = ((numeric < rule["min"]) | (numeric > rule["max"])).fillna(False)
            message = f"{col} outside [{rule['min']}, {rule['max']}]"
        else:
            allowed = set(rule["values"])
            mask = values.notna() & ~values.astype(str).isin(allowed)
            message = f"{col} value absent from confirmed labels"
        for i in np.flatnonzero(mask.to_numpy()):
            per_row[int(i)].append(message)
    return [join_text(reasons, "; ") for reasons in per_row]


def confidence_label(score: float) -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.45:
        return "moderate"
    return "low"


def candidate_domain_support(
    candidate: pd.Series,
    changed_features: Sequence[str],
    reference: pd.DataFrame,
    cfg: ElectroConfig,
) -> tuple[float, int, str]:
    """Estimate local interpolation support using only changed controls."""
    masks: list[np.ndarray] = []
    outside: list[str] = []
    for feature in changed_features:
        if feature not in reference:
            outside.append(f"{feature} absent from training reference")
            continue
        values = pd.to_numeric(reference[feature], errors="coerce")
        current = pd.to_numeric(
            pd.Series([candidate.get(feature, np.nan)]), errors="coerce"
        ).iloc[0]
        known = values.notna()
        if pd.isna(current) or not known.any():
            outside.append(f"{feature} has insufficient numeric support")
            continue
        span = max(float(values[known].max() - values[known].min()), EPS)
        tolerance = max(
            float(cfg.engineering_steps_mm.get(feature, 1.0)),
            float(cfg.comparable_neighborhood_fraction) * span,
        )
        masks.append((known & ((values - float(current)).abs() <= tolerance)).to_numpy())
        if current < values[known].min() or current > values[known].max():
            outside.append(f"{feature} extrapolates beyond observed values")
    if not masks:
        return 0.0, 0, join_text(outside, "; ") or "no comparable geometry fields"
    comparable = int(np.logical_and.reduce(masks).sum())
    minimum = max(1, int(cfg.comparable_neighborhood_min_rows))
    score = float(np.clip(comparable / minimum, 0.0, 1.0))
    if outside:
        score *= 0.35
    note = join_text(outside, "; ") if outside else f"{comparable} comparable training rows"
    return score, comparable, note


def surrogate_outcome_support(
    surrogate: SurrogateSet | None,
    responses: Sequence[str],
) -> float:
    if surrogate is None or surrogate.validation.empty or not responses:
        return 0.0
    validation = surrogate.validation.set_index("response")
    scores: list[float] = []
    for response in responses:
        if response not in validation.index:
            continue
        row = validation.loc[response]
        r2 = max(0.0, float(row.get("r2", 0.0)))
        skill = max(0.0, float(row.get("skill_vs_median", 0.0)))
        scores.append(min(1.0, r2 / 0.60) * min(1.0, skill / 0.50))
    return float(np.mean(scores)) if scores else 0.0


def perspective_definition(choice: str) -> tuple[str, float, float]:
    """Return the perspective name and internal/surface stress weights."""
    key = str(choice).strip().lower()
    aliases = {
        "perspective 1": "1", "perspective_1": "1", "internal": "1",
        "perspective 2": "2", "perspective_2": "2", "surface": "2",
        "loose": "3", "equal": "3", "equal weight": "3", "both": "3",
    }
    key = aliases.get(key, key)
    if key not in PERSPECTIVE_WEIGHTS:
        raise ValueError("Perspective must be 1, 2, or 3 (loose/equal weighting).")
    return PERSPECTIVE_WEIGHTS[key]


def prediction_components_for_perspective(
    bundle: dict[str, Any], perspective: str
) -> tuple[Any, float, str]:
    """Resolve the classifier, threshold, and name for an examination mode."""
    scenario_key = {
        "1": "perspective_1_internal_priority",
        "2": "perspective_2_surface_priority",
        "3": "loose_equal_weight",
    }.get(str(perspective).strip(), "loose_equal_weight")
    scenario = bundle.get("perspective_models", {}).get(scenario_key)
    if scenario:
        return (
            scenario["model"],
            float(scenario["threshold"]),
            str(scenario["model_name"]),
        )
    return (
        bundle["selected_model"],
        float(bundle["selected_threshold"]),
        str(bundle["selected_model_name"]),
    )


def stress_response_family(column: str) -> str | None:
    """Map trusted E-response columns to the internal or surface stress family."""
    name = canonical(column)
    if not re.search(r"_e_(max|mean|p95|auc)$", name):
        return None
    if name.startswith(("conductor_e_", "shield_e_")):
        return "internal"
    if name.startswith(("top_stress_e_", "bottom_stress_e_", "top_shed_e_", "bottom_shed_e_")):
        return "surface"
    return None


def family_stress_improvement(
    candidates: pd.DataFrame,
    base_row: pd.Series,
    response_columns: Sequence[str],
    family: str,
) -> tuple[pd.Series, list[str]]:
    """Calculate normalized stress reduction, averaging roles before metrics."""
    selected = [c for c in response_columns if stress_response_family(c) == family]
    role_values: list[pd.Series] = []
    role_names = ("conductor", "shield") if family == "internal" else (
        "top_stress", "bottom_stress", "top_shed", "bottom_shed"
    )
    for role in role_names:
        role_columns = [c for c in selected if canonical(c).startswith(f"{role}_e_")]
        metric_values: list[pd.Series] = []
        for col in role_columns:
            base = pd.to_numeric(pd.Series([base_row.get(col, np.nan)]), errors="coerce").iloc[0]
            values = pd.to_numeric(candidates[col], errors="coerce")
            if pd.isna(base) or values.isna().all():
                continue
            scale = max(abs(float(base)), float(values.std(skipna=True) or 0.0), EPS)
            # Positive values mean lower predicted stress than the selected design.
            metric_values.append(((float(base) - values) / scale).clip(-2.0, 2.0))
        if metric_values:
            role_values.append(pd.concat(metric_values, axis=1).mean(axis=1))
    if not role_values:
        return pd.Series(np.nan, index=candidates.index, dtype=float), []
    return pd.concat(role_values, axis=1).mean(axis=1), selected


def format_directional_change(
    feature: str,
    current: float,
    candidate: float,
) -> tuple[str, str]:
    """Return a physical direction and an auditable signed numeric change."""
    delta = float(candidate) - float(current)
    increase_text, decrease_text = CHANGE_DIRECTION_TEXT.get(
        feature,
        (f"increase {feature}", f"decrease {feature}"),
    )
    action = increase_text if delta > 0 else decrease_text
    unit = " mm" if canonical(feature).endswith("_mm") else ""
    numeric = (
        f"{feature}: {float(current):.4g}{unit} -> {float(candidate):.4g}{unit} "
        f"(delta {delta:+.4g}{unit})"
    )
    return f"{action}; {numeric}", f"{feature}={delta:+.6g}"


def stress_effect_text(value: float, label: str) -> str:
    """Explain the sign of a normalized surrogate stress-improvement score."""
    if pd.isna(value):
        return f"{label} stress unavailable"
    if value > 1e-6:
        return f"{label} stress predicted lower ({value:+.3f})"
    if value < -1e-6:
        return f"{label} stress predicted higher ({value:+.3f})"
    return f"{label} stress predicted unchanged ({value:+.3f})"


def summarize_local_effects(row: pd.Series) -> str:
    probability_delta = float(row["probability_improvement"])
    if pd.isna(probability_delta):
        probability_text = "candidate pass probability unavailable"
    elif probability_delta > 1e-6:
        probability_text = f"pass probability predicted higher ({probability_delta:+.3f})"
    elif probability_delta < -1e-6:
        probability_text = f"pass probability predicted lower ({probability_delta:+.3f})"
    else:
        probability_text = f"pass probability predicted unchanged ({probability_delta:+.3f})"
    return "; ".join([
        probability_text,
        stress_effect_text(float(row["internal_stress_improvement"]), "internal"),
        stress_effect_text(float(row["surface_stress_improvement"]), "surface"),
        stress_effect_text(float(row["perspective_stress_improvement"]), "weighted"),
    ])


def _normalized_feature_step(
    candidate: pd.Series,
    feature: str,
    bounds: dict[str, tuple[float, float, float, float]],
    *,
    absolute_magnitude: bool = False,
) -> float | None:
    """Return a clipped local change measured in observed-standard-deviation units."""
    if feature not in bounds or feature not in candidate:
        return None
    _, _, current, scale = bounds[feature]
    value = pd.to_numeric(pd.Series([candidate.get(feature)]), errors="coerce").iloc[0]
    if pd.isna(value):
        return None
    if absolute_magnitude:
        delta = abs(float(value)) - abs(float(current))
    else:
        delta = float(value) - float(current)
    if abs(delta) <= 1e-8:
        return None
    return float(np.clip(delta / max(float(scale), EPS), -1.0, 1.0))


def physics_prior_evidence(
    candidate: pd.Series,
    bounds: dict[str, tuple[float, float, float, float]],
    cfg: ElectroConfig,
) -> dict[str, Any]:
    """Score the table's directional relationships as soft local guidance.

    Positive internal/surface values mean the guidance expects lower stress.
    Values are bounded directional evidence, never predicted percentages.  The
    priors affect ranking only: learned responses may override them, and they
    never make a candidate qualify or fail a safety guard by themselves.
    """
    weights = getattr(cfg, "physics_rule_weights", DEFAULT_PHYSICS_RULE_WEIGHTS)

    def rule_weight(name: str, legacy_rank: int) -> float:
        """Read named weights while remaining compatible with older bundles."""
        if name in weights:
            return max(0.0, float(weights[name]))
        legacy_name = f"rank_{legacy_rank}"
        if legacy_name in weights:
            return max(0.0, float(weights[legacy_name]))
        return float(DEFAULT_PHYSICS_RULE_WEIGHTS[name])

    diameter_weight = rule_weight("diameter_stress_redistribution", 1)
    alignment_weight = rule_weight("bulb_shed_hotspot_risk", 2)
    creepage_weight = rule_weight("creepage_redistribution_uncertainty", 3)
    internal_effect = 0.0
    surface_effect = 0.0
    uncertainty_penalty = 0.0
    evidence: list[str] = []

    def local_effect(step: float) -> float:
        # Saturation deliberately prevents a larger geometric jump from making
        # the engineering tendency behave like a hard monotonic law.
        return float(np.tanh(step))

    shield_step = _normalized_feature_step(candidate, "shield_diameter_mm", bounds)
    if shield_step is not None and diameter_weight > 0:
        effect = local_effect(shield_step)
        internal_effect += diameter_weight * effect
        surface_effect -= diameter_weight * effect
        direction = "larger/right" if shield_step > 0 else "smaller/left"
        evidence.append(
            f"{direction} shield diameter: guidance favors lower "
            f"{'internal' if shield_step > 0 else 'surface'} stress and warns of "
            f"higher {'surface' if shield_step > 0 else 'internal'} stress"
        )

    conductor_step = _normalized_feature_step(
        candidate, "conductor_diameter_mm", bounds
    )
    if conductor_step is not None and diameter_weight > 0:
        effect = local_effect(conductor_step)
        internal_effect += diameter_weight * effect
        surface_effect -= diameter_weight * effect
        direction = "larger" if conductor_step > 0 else "smaller"
        evidence.append(
            f"{direction} conductor diameter: guidance favors lower "
            f"{'internal' if conductor_step > 0 else 'surface'} stress and warns "
            "that stress is redistributed rather than reduced everywhere"
        )

    # Alignment is a local surface-hotspot warning, not an internal-stress rule.
    # Use the closest available top/bottom proxy.  The tolerance is configurable
    # because the table intentionally does not claim a universal threshold.
    tolerance = float(getattr(cfg, "shield_bulb_alignment_tolerance_mm", 5.0))
    alignment_distances: list[float] = []
    for side in ("top", "bottom"):
        for name in (
            f"{side}_bulb_distance_to_nearest_shed_mm",
            f"{side}_shed_outward_delta_y_mm",
        ):
            value = pd.to_numeric(
                pd.Series([candidate.get(name, np.nan)]), errors="coerce"
            ).iloc[0]
            if pd.notna(value):
                alignment_distances.append(abs(float(value)))
                break
    alignment_risk = 0.0
    if alignment_distances:
        nearest = min(alignment_distances)
        alignment_risk = float(np.clip(1.0 - nearest / max(tolerance, EPS), 0.0, 1.0))
        if alignment_risk > 0 and alignment_weight > 0:
            # Apply the hotspot warning most directly to shield redesigns.  It
            # remains visible but does not determine pass/fail qualification.
            group = str(candidate.get("redesign_group", ""))
            applicability = 1.0 if group == "shield" else 0.35
            surface_effect -= alignment_weight * applicability * alignment_risk
            evidence.append(
                f"shield bulb is within the {tolerance:g} mm alignment warning "
                "band; check the local surface peak against the nearest shed"
            )

    # The table provides no universal beneficial direction for creepage.  Do
    # not reward either sign.  Instead apply a modest uncertainty penalty so a
    # weak/tied surrogate cannot present creepage redistribution as a guaranteed
    # everywhere stress reduction.
    creepage_steps: list[float] = []
    for feature in (
        "top_creepage_distance_mm",
        "bottom_creepage_distance_mm",
        "creepage_distance_mm",
        "total_creepage_distance_mm",
    ):
        step = _normalized_feature_step(candidate, feature, bounds)
        if step is not None:
            creepage_steps.append(abs(local_effect(step)))
    if creepage_steps and creepage_weight > 0:
        uncertainty_penalty = creepage_weight * float(np.mean(creepage_steps))
        evidence.append(
            "creepage change: guidance treats internal stress as mostly unaffected "
            "and surface stress as redistributed, with no guaranteed net reduction"
        )

    # Normalize against the strongest configured rule, not merely the rule that
    # happened to activate. This preserves the intentionally lower influence of
    # alignment and creepage guidance when either appears alone.
    normalization = max(diameter_weight, alignment_weight, creepage_weight, EPS)
    internal_effect = float(np.clip(internal_effect / normalization, -1.0, 1.0))
    surface_effect = float(np.clip(surface_effect / normalization, -1.0, 1.0))
    uncertainty_penalty = float(np.clip(uncertainty_penalty / normalization, 0.0, 1.0))
    strength = (
        "weighted table guidance activated"
        if evidence else "no table relationship was activated for this change"
    )
    return {
        "internal": internal_effect,
        "surface": surface_effect,
        "uncertainty_penalty": uncertainty_penalty,
        "alignment_hotspot_risk": alignment_risk,
        "evidence": " | ".join(evidence) if evidence else "No configured physics prior was activated.",
        "strength": strength,
    }


def physics_model_agreement(row: pd.Series) -> str:
    """Compare prior directions with learned surrogate directions."""
    comparisons: list[int] = []
    for family in ("internal", "surface"):
        learned = float(row.get(f"{family}_stress_improvement", np.nan))
        prior = float(row.get(f"physics_prior_{family}_effect", 0.0))
        if pd.isna(learned) or abs(learned) <= 1e-3 or abs(prior) <= 1e-3:
            continue
        comparisons.append(1 if learned * prior > 0 else -1)
    if not comparisons:
        return "insufficient comparable learned/prior evidence"
    if all(value > 0 for value in comparisons):
        return "learned surrogates agree with the activated physics prior"
    if all(value < 0 for value in comparisons):
        return "learned surrogates conflict with the activated physics prior"
    return "mixed agreement between learned surrogates and physics priors"


def ensure_recommendation_config(cfg: ElectroConfig) -> ElectroConfig:
    """Add recommendation settings to model bundles created by older versions."""
    defaults = ElectroConfig()
    names = (
        "engineering_steps_mm", "recommendation_grid_fractions",
        "clearance_target_quantile", "clearance_critical_quantile",
        "clearance_diagnosis_severity_threshold", "localized_stress_guard_limit",
        "probability_projection_min_coverage", "comparable_neighborhood_fraction",
        "comparable_neighborhood_min_rows", "recommendation_allow_two_variable_shield",
        "max_features_changed",
    )
    for name in names:
        if not hasattr(cfg, name):
            setattr(cfg, name, copy.deepcopy(getattr(defaults, name)))
    return cfg


def recommend(
    bundle: dict[str, Any],
    row: pd.Series,
    n_candidates: int,
    n_results: int,
    perspective: str = "3",
):
    cfg: ElectroConfig = ensure_recommendation_config(bundle["config"])
    row = normalize_frame(pd.DataFrame([row])).iloc[0]
    features = bundle["feature_columns"]
    for col in features:
        if col not in row:
            row[col] = np.nan
    reference = bundle["training_reference"]
    bounds = local_bounds(row, reference, cfg)
    supported_features = {
        feature for features_in_group in REDESIGN_FEATURE_GROUPS.values()
        for feature in features_in_group
    }
    # Older model bundles may contain the broader mutable-rule set.  Restrict it
    # here as well so the updated recommendation behavior applies immediately
    # without requiring retraining solely to refresh serialized configuration.
    bounds = {name: value for name, value in bounds.items() if name in supported_features}
    if not bounds:
        raise ValueError("No configured mutable numeric feature is present in both this row and training data.")
    diagnosis = diagnose_geometry(row, reference, cfg)
    # A severe clearance deficiency may require a movement beyond the ordinary
    # local surrogate window.  Permit the diagnosed correction as an explicitly
    # low-domain-support evaluation point, capped by available shell clearance.
    primary = str(diagnosis.get("primary_control", ""))
    if primary in bounds and diagnosis.get("clearance_deficiency_detected", False):
        low, high, current, scale = bounds[primary]
        diagnosed_high = current + float(diagnosis.get("target_control_delta_mm", 0.0))
        shell = pd.to_numeric(
            pd.Series([row.get("shell_mean_diameter_mm", np.nan)]), errors="coerce"
        ).iloc[0]
        if pd.notna(shell):
            diagnosed_high = min(
                diagnosed_high,
                float(shell) - 2.0 * float(cfg.shell_wall_min_mm),
            )
        if diagnosed_high > high:
            bounds[primary] = (low, diagnosed_high, current, scale)
    raw = generate_counterfactuals(
        row,
        bounds,
        n_candidates,
        min(2, max(1, int(cfg.max_features_changed))),
        cfg.random_state,
        cfg,
        diagnosis,
    )
    raw = recompute_derived_geometry(raw)
    valid_mask, violation_text = [], []
    for _, candidate in raw.iterrows():
        valid, reasons = check_physics(candidate, cfg)
        valid_mask.append(valid); violation_text.append(join_text(reasons, "; "))
    candidates = raw.loc[valid_mask].copy()
    if candidates.empty:
        raise RuntimeError("Every candidate violated configured geometry/physics constraints.")

    surrogate: SurrogateSet | None = bundle.get("surrogates")
    trusted_responses: list[str] = []
    if surrogate is not None:
        ready = surrogate.validation.set_index("response")["recommendation_ready"].to_dict()
        trusted_responses = [c for c in surrogate.response_columns if ready.get(c, False)]
        if trusted_responses:
            response_predictions = surrogate.predict(candidates)
            for col in trusted_responses:
                candidates[col] = response_predictions[col]

    model, scenario_threshold, scenario_model_name = (
        prediction_components_for_perspective(bundle, perspective)
    )
    base_probability = float(model.predict_proba(pd.DataFrame([row]).reindex(columns=features))[:, 1][0])
    classifier_response_features = [
        feature for feature in features
        if surrogate is not None and feature in surrogate.response_columns
    ]
    updated_classifier_responses = [
        feature for feature in classifier_response_features if feature in trusted_responses
    ]
    projection_coverage = (
        len(updated_classifier_responses) / len(classifier_response_features)
        if classifier_response_features else 0.0
    )
    projected_global_mean = find_response_column(
        updated_classifier_responses, "global_e_mean"
    )
    probability_projection_available = bool(
        projected_global_mean is not None
        and projection_coverage >= float(cfg.probability_projection_min_coverage)
    )
    if probability_projection_available:
        projected_probability = model.predict_proba(
            candidates.reindex(columns=features)
        )[:, 1]
        candidates["predicted_pass_probability"] = projected_probability
        candidates["probability_improvement"] = projected_probability - base_probability
    else:
        candidates["predicted_pass_probability"] = np.nan
        candidates["probability_improvement"] = np.nan
    candidates["probability_projection_available"] = probability_projection_available
    candidates["probability_projection_coverage"] = projection_coverage
    candidates["probability_projection_note"] = (
        "candidate-specific classifier response inputs were updated"
        if probability_projection_available
        else "not shown because recommendation-ready surrogates do not cover enough classifier response inputs"
    )
    changed_lists, direction_lists, delta_lists, costs = [], [], [], []
    redesign_groups, redesign_priorities, action_keys, candidate_types = [], [], [], []
    for _, candidate in candidates.iterrows():
        changes, directions, deltas, cost = [], [], [], 0.0
        for name, (_, _, current, scale) in bounds.items():
            delta = float(candidate[name]) - current
            if abs(delta) > 1e-8:
                changes.append(name)
                direction, numeric_delta = format_directional_change(
                    name, current, float(candidate[name])
                )
                directions.append(direction)
                deltas.append(numeric_delta)
                cost += abs(delta) / scale
        changed_lists.append(join_text(changes))
        direction_lists.append(join_text(directions, "; "))
        delta_lists.append(join_text(deltas, "; "))
        costs.append(cost)
        group = redesign_group_for_changes(changes)
        redesign_groups.append(group)
        redesign_priorities.append(REDESIGN_PRIORITY.get(group, 99))
        candidate_types.append(redesign_candidate_type_for_changes(changes))
        action_keys.append(join_text([
            f"{name}:{'increase' if float(candidate[name]) > bounds[name][2] else 'decrease'}"
            for name in changes
        ], ";"))
    candidates["changed_features"] = changed_lists
    candidates["directional_changes"] = direction_lists
    candidates["signed_feature_deltas"] = delta_lists
    candidates["normalized_change_cost"] = costs
    candidates["redesign_group"] = redesign_groups
    candidates["redesign_priority"] = redesign_priorities
    candidates["redesign_action_key"] = action_keys
    candidates["redesign_candidate_type"] = candidate_types
    candidates["economic_change_cost"] = [
        cost * REDESIGN_COST_MULTIPLIER.get(group, 2.0)
        for cost, group in zip(costs, redesign_groups)
    ]
    meaningful_rows: list[bool] = []
    diagnosis_scores: list[float] = []
    correction_residuals: list[float] = []
    support_scores: list[float] = []
    comparable_counts: list[int] = []
    support_notes: list[str] = []
    for (_, candidate), changes in zip(candidates.iterrows(), changed_lists):
        changed = [value.strip() for value in changes.split(",") if value.strip()]
        meaningful = all(
            abs(float(candidate[name]) - bounds[name][2])
            + EPS >= float(cfg.engineering_steps_mm.get(name, 1.0))
            for name in changed
        )
        meaningful_rows.append(bool(changed) and meaningful)
        primary = str(diagnosis.get("primary_control", ""))
        preferred = int(diagnosis.get("preferred_direction", 0))
        if primary:
            primary_delta = (
                float(candidate[primary]) - bounds[primary][2]
                if primary in changed else 0.0
            )
            match = primary in changed and primary_delta * preferred > 0
            diagnosis_scores.append(1.0 if match else 0.0)
            target_delta = max(float(diagnosis.get("target_control_delta_mm", 0.0)), EPS)
            correction_residuals.append(abs(abs(primary_delta) - target_delta) / target_delta)
        else:
            diagnosis_scores.append(0.5)
            correction_residuals.append(0.0)
        score, count, note = candidate_domain_support(
            candidate, changed, reference, cfg
        )
        support_scores.append(score)
        comparable_counts.append(count)
        support_notes.append(note)
    candidates["meaningful_change_gate_passed"] = meaningful_rows
    candidates["diagnosis_match_score"] = diagnosis_scores
    candidates["target_correction_relative_error"] = correction_residuals
    candidates["domain_support_score"] = support_scores
    candidates["comparable_training_rows"] = comparable_counts
    candidates["domain_support_note"] = support_notes
    for key, value in diagnosis.items():
        candidates[key] = value
    perspective_name, internal_weight, surface_weight = perspective_definition(perspective)
    internal_improvement, internal_columns = family_stress_improvement(
        candidates, row, trusted_responses, "internal"
    )
    surface_improvement, surface_columns = family_stress_improvement(
        candidates, row, trusted_responses, "surface"
    )
    candidates["internal_stress_improvement"] = internal_improvement
    candidates["surface_stress_improvement"] = surface_improvement
    available_weight = (
        internal_weight * internal_improvement.notna().astype(float)
        + surface_weight * surface_improvement.notna().astype(float)
    )
    weighted_stress = (
        internal_weight * internal_improvement.fillna(0.0)
        + surface_weight * surface_improvement.fillna(0.0)
    )
    candidates["perspective_stress_improvement"] = np.where(
        available_weight > 0, weighted_stress / available_weight, 0.0
    )
    candidates["assistance_perspective"] = perspective_name
    candidates["internal_stress_weight"] = internal_weight
    candidates["surface_stress_weight"] = surface_weight
    candidates["internal_stress_responses_used"] = join_text(internal_columns)
    candidates["surface_stress_responses_used"] = join_text(surface_columns)
    prior_rows = [
        physics_prior_evidence(candidate, bounds, cfg)
        for _, candidate in candidates.iterrows()
    ]
    candidates["physics_prior_internal_effect"] = [
        item["internal"] for item in prior_rows
    ]
    candidates["physics_prior_surface_effect"] = [
        item["surface"] for item in prior_rows
    ]
    candidates["physics_prior_score"] = (
        internal_weight * candidates["physics_prior_internal_effect"]
        + surface_weight * candidates["physics_prior_surface_effect"]
    )
    candidates["physics_prior_uncertainty_penalty"] = [
        item["uncertainty_penalty"] for item in prior_rows
    ]
    candidates["physics_alignment_hotspot_risk"] = [
        item["alignment_hotspot_risk"] for item in prior_rows
    ]
    candidates["physics_guidance_adjustment"] = (
        candidates["physics_prior_score"]
        - candidates["physics_prior_uncertainty_penalty"]
    )
    candidates["physics_prior_evidence"] = [
        item["evidence"] for item in prior_rows
    ]
    candidates["physics_prior_strength"] = [
        item["strength"] for item in prior_rows
    ]

    global_mean_column = find_response_column(trusted_responses, "global_e_mean")
    base_global_mean = pd.to_numeric(
        pd.Series([row.get(global_mean_column, np.nan) if global_mean_column else np.nan]),
        errors="coerce",
    ).iloc[0]
    if global_mean_column is not None and pd.notna(base_global_mean):
        predicted_global_mean = pd.to_numeric(
            candidates[global_mean_column], errors="coerce"
        )
        global_scale = max(abs(float(base_global_mean)), EPS)
        candidates["predicted_global_e_mean"] = predicted_global_mean
        candidates["global_e_mean_improvement"] = (
            (float(base_global_mean) - predicted_global_mean) / global_scale
        ).clip(-2.0, 2.0)
        candidates["global_e_mean_percent_change"] = (
            100.0 * (predicted_global_mean - float(base_global_mean)) / global_scale
        )
        candidates["global_e_mean_surrogate_available"] = True
    else:
        candidates["predicted_global_e_mean"] = np.nan
        candidates["global_e_mean_improvement"] = np.nan
        candidates["global_e_mean_percent_change"] = np.nan
        candidates["global_e_mean_surrogate_available"] = False
    candidates["base_global_e_mean"] = base_global_mean

    # Predicted global mean reduction remains the largest learned objective.
    # Table guidance receives 25% by default: enough to influence weak/tied
    # candidates, but never enough to turn guidance into a hard rule.
    global_weight = float(getattr(cfg, "recommendation_global_e_mean_weight", 0.55))
    probability_weight = float(getattr(cfg, "recommendation_probability_weight", 0.05))
    stress_weight = float(getattr(cfg, "recommendation_stress_weight", 0.15))
    physics_weight = float(getattr(cfg, "recommendation_physics_prior_weight", 0.25))
    # Migrate both probability-first legacy bundles and the immediately prior
    # 70/5/15/10 defaults at use time. Retraining is therefore unnecessary just
    # to activate the revised recommendation architecture.
    legacy_default_weights = (
        np.isclose(global_weight, 0.70)
        and np.isclose(probability_weight, 0.05)
        and np.isclose(stress_weight, 0.15)
        and np.isclose(physics_weight, 0.10)
    )
    if probability_weight > 0.20 or global_weight <= probability_weight or legacy_default_weights:
        global_weight, probability_weight = 0.55, 0.05
        stress_weight, physics_weight = 0.15, 0.25
    candidates["recommendation_score"] = (
        global_weight
        * np.tanh(candidates["global_e_mean_improvement"].fillna(0.0))
        + probability_weight
        * np.tanh(5.0 * candidates["probability_improvement"].fillna(0.0))
        + stress_weight
        * np.tanh(candidates["perspective_stress_improvement"])
        + physics_weight
        * np.tanh(candidates["physics_guidance_adjustment"])
        + 0.20
        * float(diagnosis.get("deficiency_severity", 0.0))
        * candidates["diagnosis_match_score"]
        - 0.02 * candidates["economic_change_cost"]
    )
    candidates["meets_probability_target"] = (
        candidates["predicted_pass_probability"] >= cfg.recommendation_target_probability
    )
    candidates["base_pass_probability"] = base_probability
    candidates["scenario_decision_threshold"] = scenario_threshold
    candidates["scenario_model_name"] = scenario_model_name
    candidates["surrogate_updated_responses"] = join_text(trusted_responses)
    base_domain_reasons = outside_domain_reasons(
        pd.DataFrame([row]), bundle.get("confirmed_training_domain", {})
    )[0]
    candidates["base_design_confirmed_domain_warning"] = base_domain_reasons
    probability_gain = candidates["probability_improvement"] > 1e-6
    global_mean_gain = candidates["global_e_mean_improvement"].fillna(-np.inf) > 1e-3
    guard_limit = float(cfg.localized_stress_guard_limit)
    internal_safe = candidates["internal_stress_improvement"].isna() | (
        candidates["internal_stress_improvement"] >= guard_limit
    )
    surface_safe = candidates["surface_stress_improvement"].isna() | (
        candidates["surface_stress_improvement"] >= guard_limit
    )
    candidates["localized_stress_guard_passed"] = internal_safe & surface_safe
    candidates["geometry_constraint_gate_passed"] = True
    diagnosis_gate = (
        candidates["diagnosis_match_score"] > 0.5
        if diagnosis.get("clearance_deficiency_detected", False)
        else pd.Series(True, index=candidates.index)
    )
    candidates["diagnosis_match_gate_passed"] = diagnosis_gate
    candidates["recommendation_qualifies"] = (
        global_mean_gain
        & candidates["meaningful_change_gate_passed"]
        & candidates["localized_stress_guard_passed"]
        & candidates["geometry_constraint_gate_passed"]
        & candidates["diagnosis_match_gate_passed"]
    )
    family_tradeoff = (
        candidates["internal_stress_improvement"].fillna(0.0)
        * candidates["surface_stress_improvement"].fillna(0.0)
    ) < 0
    candidates["recommendation_status"] = np.select(
        [
            candidates["recommendation_qualifies"] & family_tradeoff,
            candidates["recommendation_qualifies"],
            global_mean_gain | probability_gain,
        ],
        [
            "predicted_local_tradeoff_candidate",
            "predicted_local_improvement_candidate",
            "diagnostic_tradeoff_not_recommended",
        ],
        default="diagnostic_no_predicted_benefit",
    )
    candidates["physics_model_agreement"] = candidates.apply(
        physics_model_agreement, axis=1
    )
    outcome_support = surrogate_outcome_support(surrogate, trusted_responses)
    control_scores = np.where(
        diagnosis.get("clearance_deficiency_detected", False),
        0.35 + 0.65 * candidates["diagnosis_match_score"],
        0.45 + 0.25 * candidates["domain_support_score"],
    )
    direction_scores = np.where(
        candidates["diagnosis_match_score"] > 0.5,
        0.85,
        np.where(
            candidates["physics_model_agreement"].str.contains("agree", case=False),
            0.70,
            0.35,
        ),
    )
    correction_closeness = 1.0 / (
        1.0 + candidates["target_correction_relative_error"].clip(lower=0.0)
    )
    magnitude_scores = (
        0.55 * candidates["domain_support_score"]
        + 0.45 * correction_closeness
    )
    predicted_outcome_scores = (
        0.70 * outcome_support + 0.30 * candidates["domain_support_score"]
    )
    candidates["control_selection_confidence"] = [
        confidence_label(float(value)) for value in control_scores
    ]
    candidates["directional_confidence"] = [
        confidence_label(float(value)) for value in direction_scores
    ]
    candidates["magnitude_confidence"] = [
        confidence_label(float(value)) for value in magnitude_scores
    ]
    candidates["predicted_outcome_confidence"] = [
        confidence_label(float(value)) for value in predicted_outcome_scores
    ]
    candidates["domain_support_confidence"] = [
        confidence_label(float(value)) for value in candidates["domain_support_score"]
    ]
    candidates["local_effect_summary"] = candidates.apply(summarize_local_effects, axis=1)
    candidates["recommendation_caveat"] = RECOMMENDATION_CAVEAT
    ranked = candidates.sort_values(
        [
            "recommendation_qualifies", "diagnosis_match_score", "redesign_priority",
            "recommendation_score", "target_correction_relative_error",
            "economic_change_cost",
        ],
        ascending=[False, False, True, False, True, True],
    )
    # Tree surrogates often assign identical predictions to many nearby samples.
    # Keep the least costly representative of each equivalent physical action
    # and learned-effect region instead of returning ten cosmetic duplicates.
    ranked["_effect_signature"] = ranked.apply(
        lambda item: (
            item["redesign_action_key"],
            round(float(item.get("predicted_global_e_mean", np.nan)), 5),
            round(float(item.get("internal_stress_improvement", np.nan)), 3),
            round(float(item.get("surface_stress_improvement", np.nan)), 3),
            round(float(item.get("predicted_pass_probability", np.nan)), 4),
        ),
        axis=1,
    )
    plateau_counts = ranked["_effect_signature"].value_counts()
    ranked["surrogate_plateau_size"] = ranked["_effect_signature"].map(plateau_counts)
    ranked["surrogate_plateau_detected"] = ranked["surrogate_plateau_size"] > 1
    ranked.loc[ranked["surrogate_plateau_detected"], "magnitude_confidence"] = "low"
    ranked = ranked.sort_values(
        ["target_correction_relative_error", "economic_change_cost"],
        ascending=[True, True],
    )
    ranked = ranked.drop_duplicates("_effect_signature", keep="first")
    ranked = ranked.sort_values(
        [
            "recommendation_qualifies", "diagnosis_match_score", "redesign_priority",
            "recommendation_score", "target_correction_relative_error",
            "economic_change_cost",
        ],
        ascending=[False, False, True, False, True, True],
    )
    selected = select_diverse_recommendations(ranked, n_results)
    # Enforce the diversity contract at the final return boundary so future
    # fallback/ranking edits cannot silently reintroduce three identical types.
    if not selected.empty:
        maximum_same_type = int(
            selected["redesign_candidate_type"].value_counts().max()
        )
        if maximum_same_type > 2:
            raise RuntimeError(
                "Final recommendation set contains more than two candidates "
                "of the same geometry type."
            )
    return selected.drop(columns="_effect_signature")


def prompt_yes_no(question: str, default: bool = False) -> bool:
    """Read a yes/no response; EOF safely selects the configured default."""
    suffix = " [Y/n]: " if default else " [y/N]: "
    while True:
        try:
            answer = input(question + suffix).strip().lower()
        except EOFError:
            return default
        if not answer:
            return default
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no", "skip", "s"}:
            return False
        print("Please enter y or n.")


def design_display_columns(df: pd.DataFrame) -> list[str]:
    return [
        c for c in ("design_id", "bushing_id", "simulation_id", "simulation_type_static",
                    "simulation_voltage_kv", "voltage_polarity_negative")
        if c in df.columns
    ]


def print_design_choices(df: pd.DataFrame, indices: Sequence[int] | None = None) -> None:
    selected = df if indices is None else df.loc[list(indices)]
    columns = design_display_columns(df)
    if columns:
        print(selected[columns].to_string(index=True))
    else:
        print(pd.DataFrame({"row_index": selected.index}).to_string(index=False))


def choose_design_row(df: pd.DataFrame) -> int | None:
    """Let the user select a vector row by index, exact ID, or partial text."""
    searchable = design_display_columns(df)
    print(
        "\nChoose a bushing/simulation from the input vector. Enter its row number, "
        "an exact design ID, text to search, 'list' to show all rows, or 'skip'."
    )
    while True:
        try:
            answer = input("Design selection: ").strip()
        except EOFError:
            return None
        if answer.lower() in {"skip", "s", "q", "quit"}:
            return None
        if answer.lower() in {"list", "l"}:
            print_design_choices(df)
            continue
        try:
            index = int(answer)
        except ValueError:
            index = -1
        if index in df.index:
            return int(index)
        if not answer or not searchable:
            print(f"Enter a valid row number from 0 to {len(df) - 1}.")
            continue
        answer_lower = answer.lower()
        exact = pd.Series(False, index=df.index)
        partial = pd.Series(False, index=df.index)
        for col in searchable:
            values = df[col].astype("string").fillna("")
            exact |= values.str.lower().eq(answer_lower)
            partial |= values.str.lower().str.contains(answer_lower, regex=False)
        matches = df.index[exact if exact.any() else partial].tolist()
        if len(matches) == 1:
            return int(matches[0])
        if matches:
            print("Multiple rows match. Select the required simulation by row number:")
            print_design_choices(df, matches)
        else:
            print("No input-vector row matched that selection.")


def design_label(row: pd.Series, index: int) -> str:
    design = row.get("design_id", row.get("bushing_id", f"row_{index}"))
    simulation = row.get("simulation_id", "")
    return f"{design} / {simulation}" if pd.notna(simulation) and str(simulation) else str(design)


def print_recommendation_results(result: pd.DataFrame) -> None:
    """Print a short, decision-oriented redesign summary."""
    if result.empty:
        print("\nNo physically valid candidates were returned.")
        return
    qualifying = bool(result["recommendation_qualifies"].any())
    base_probability = float(result.iloc[0]["base_pass_probability"])
    threshold = float(result.iloc[0]["scenario_decision_threshold"])
    print("\n=== REDESIGN RECOMMENDATION SUMMARY ===")
    print("Primary objective: reduce predicted global mean E-field.")
    print("Priority: shield first, conductor diameter second, creepage third.")
    first = result.iloc[0]
    print(f"Geometry diagnosis: {first.get('primary_diagnosis', 'not available')}.")
    clearance = float(first.get("clearance_current_mm", np.nan))
    target_clearance = float(first.get("clearance_target_mm", np.nan))
    severity = float(first.get("deficiency_severity", 0.0))
    normalized = float(first.get("normalized_clearance", np.nan))
    if np.isfinite(clearance) and np.isfinite(target_clearance):
        ratio_text = f"; normalized ratio {normalized:.3f}" if np.isfinite(normalized) else ""
        print(
            f"Clearance diagnostic: {clearance:.3g} mm current; "
            f"{target_clearance:.3g} mm reference target; severity {severity:.2f}{ratio_text}."
        )
    if qualifying:
        print("Result: model-supported local redesign options were found.")
    else:
        print("Result: no candidate both lowered predicted global mean E-field and passed the localized-stress guard.")
    display = result.sort_values("candidate_rank").head(RECOMMENDATION_RESULT_COUNT)
    for rank, (_, candidate) in enumerate(display.iterrows(), start=1):
        group = str(candidate.get("redesign_group", "other"))
        label = REDESIGN_DISPLAY_LABEL.get(group, "Diagnostic candidate")
        print(f"\n{rank}. {label}")
        if not bool(candidate.get("recommendation_qualifies", False)):
            print("  Status: diagnostic alternative; learned improvement criteria were not met")
        print(f"  Change: {candidate['directional_changes']}")
        print(
            "  Confidence: "
            f"control {candidate.get('control_selection_confidence', 'low')}; "
            f"direction {candidate.get('directional_confidence', 'low')}; "
            f"magnitude {candidate.get('magnitude_confidence', 'low')}; "
            f"predicted result {candidate.get('predicted_outcome_confidence', 'low')}; "
            f"domain support {candidate.get('domain_support_confidence', 'low')}"
        )
        print(
            f"  Data support: {candidate.get('domain_support_note', 'not available')}"
        )
        base_mean = float(candidate.get("base_global_e_mean", np.nan))
        predicted_mean = float(candidate.get("predicted_global_e_mean", np.nan))
        percent = float(candidate.get("global_e_mean_percent_change", np.nan))
        if np.isfinite(base_mean) and np.isfinite(predicted_mean):
            print(
                f"  Global mean E-field: {base_mean:.4g} -> {predicted_mean:.4g} kV/mm "
                f"({percent:+.1f}%)"
            )
        else:
            print("  Global mean E-field: no recommendation-ready surrogate available")
        print(
            "  Regional check: "
            f"{stress_effect_text(float(candidate['internal_stress_improvement']), 'internal')}; "
            f"{stress_effect_text(float(candidate['surface_stress_improvement']), 'surface')}"
        )
        print(
            "  Directional guidance (soft): "
            f"{candidate.get('physics_prior_evidence', 'no table relationship activated')}"
        )
        agreement = str(candidate.get("physics_model_agreement", "")).strip()
        if agreement:
            print(f"  Learned/prior check: {agreement}")
        if bool(candidate.get("probability_projection_available", False)):
            print(
                f"  Surrogate-projected risk screen (secondary): pass probability "
                f"{float(candidate['predicted_pass_probability']):.3f} "
                f"({float(candidate['probability_improvement']):+.3f}); "
                f"decision threshold {threshold:.3f}"
            )
        else:
            print(
                "  Surrogate-projected risk screen: unavailable; "
                f"{candidate.get('probability_projection_note', 'classifier inputs were not updated consistently')}"
            )
        if bool(candidate.get("surrogate_plateau_detected", False)):
            print(
                "  Plateau note: multiple engineering-grid changes produced an "
                "equivalent surrogate response; this representative best matches "
                "the diagnosed correction."
            )
    print("\nNext step: resimulate the first applicable option in ELECTRO before engineering use.")
    print("Localized stress may still govern failure even when global mean E-field decreases.")


def interactive_design_assistance(
    bundle: dict[str, Any],
    df: pd.DataFrame,
    output_directory: str | Path,
    n_candidates: int = 5000,
    n_results: int = 3,
) -> list[Path]:
    """Continuously evaluate designs until the user explicitly exits."""
    print("\n=== Optional design assistance ===")
    if not prompt_yes_no(
        "Would you like to evaluate whether a bushing in the input vector is more likely to pass or fail?"
    ):
        print("Design assistance skipped.")
        return []

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    saved_outputs: list[Path] = []
    features = bundle["feature_columns"]
    print(
        "You may evaluate as many designs as needed. Enter 'quit' at the design "
        "selection prompt when you are finished."
    )

    while True:
        row_index = choose_design_row(df)
        if row_index is None:
            print("Design assistance finished.")
            return saved_outputs
        row = df.loc[row_index].copy()

        print("\nHow should this design be examined?")
        print("  1. Perspective 1: internal conductor and shield stress")
        print("  2. Perspective 2: upper and lower surface stress")
        print("  3. Loose interpretation: consider both perspectives equally")
        while True:
            try:
                perspective = input("Select 1, 2, or 3: ").strip()
            except EOFError:
                print("Design assistance finished.")
                return saved_outputs
            if perspective in PERSPECTIVE_WEIGHTS:
                break
            if perspective.lower() in {"q", "quit", "exit"}:
                print("Design assistance finished.")
                return saved_outputs
            print("Please enter 1, 2, or 3.")

        model, threshold, model_name = prediction_components_for_perspective(
            bundle, perspective
        )
        model_input = pd.DataFrame([row]).reindex(columns=features)
        probability = float(model.predict_proba(model_input)[:, 1][0])
        prediction = "PASS" if probability >= threshold else "FAIL"
        perspective_name = perspective_definition(perspective)[0]
        print(f"\nSelected design: {design_label(row, row_index)} (row {row_index})")
        print(f"Examination mode: {perspective_name}")
        print(f"Scenario model: {model_name}")
        print(
            f"Screening result: more likely to {prediction} "
            f"(pass probability {probability:.3f}; threshold {threshold:.3f})"
        )
        print(
            "Interpretation warning: this is a learned, perspective-conditioned "
            "screening result—not a physical ground truth or test certification."
        )
        warning_text = outside_domain_reasons(
            pd.DataFrame([row]), bundle.get("confirmed_training_domain", {})
        )[0]
        if warning_text:
            print(f"Operating-domain warning: {warning_text}")

        if not prompt_yes_no(
            "Search for possible local design improvements using this same perspective?"
        ):
            print("\nSelect another design, or enter 'quit' when finished.")
            continue

        result = recommend(
            bundle, row, n_candidates=n_candidates, n_results=n_results,
            perspective=perspective,
        )
        output = output_directory / (
            f"design_assistance_row_{row_index}_perspective_{perspective}_"
            f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.csv"
        )
        result.to_csv(output, index=False)
        saved_outputs.append(output)
        print_recommendation_results(result)
        print(f"Saved {output.resolve()}")
        print("\nSelect another design, or enter 'quit' when finished.")


def feature_importance(model, X: pd.DataFrame, y: np.ndarray, seed: int) -> pd.DataFrame:
    try:
        sample_n = min(500, len(X))
        result = permutation_importance(
            model, X.iloc[:sample_n], y[:sample_n], scoring="average_precision",
            n_repeats=15, random_state=seed, n_jobs=1,
        )
        return pd.DataFrame({
            "feature": X.columns, "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }).sort_values("importance_mean", ascending=False)
    except Exception as exc:
        warnings.warn(f"Permutation importance unavailable: {exc}")
        return pd.DataFrame(columns=["feature", "importance_mean", "importance_std"])


def train(args):
    cfg = load_config(args.config)
    fold_type = normalize_fold_type(args.fold_type or cfg.fold_type)
    cfg.fold_type = fold_type
    feature_importance_mode = normalize_feature_importance_mode(
        args.feature_importance_mode or cfg.feature_importance_mode
    )
    cfg.feature_importance_mode = feature_importance_mode
    data_path = resolve_data_path(args.data, "Select the input vector to train the ELECTRO model")
    print(f"Selected input vector: {data_path.resolve()}")
    df = read_input_vector(data_path)
    field_data_mode = select_field_data_mode(args.field_data)
    use_q_data = field_data_mode == "e_and_q"
    q_columns_in_vector = [c for c in df.columns if is_q_associated_column(c)]
    output = create_run_output_directory(args.output_dir)
    if use_q_data:
        print(f"Field-data mode: E + Q ({len(q_columns_in_vector)} Q-associated columns available)")
    else:
        print(
            f"Field-data mode: E only ({len(q_columns_in_vector)} Q-associated columns "
            "ignored in memory; source vector unchanged)"
        )
    label = resolve_column(df.columns, cfg.label_column, LABEL_ALIASES)
    if not label:
        raise ValueError(f"Could not resolve pass/fail label. Columns: {list(df.columns)}")
    group = resolve_column(df.columns, cfg.group_column, GROUP_ALIASES)
    if fold_type != "balanced" and not group:
        raise ValueError(
            f"{fold_type} requires parent_design_id (or another configured parent-family "
            "group column) in the input vector."
        )
    source_column = resolve_column(df.columns, "label_source", LABEL_SOURCE_ALIASES)
    if source_column:
        df[source_column] = normalize_label_source(df[source_column], df[label].notna())
    else:
        source_column = "label_source"
        df[source_column] = np.where(df[label].notna(), "confirmed", "unlabeled")
        warnings.warn(
            "No label_source column was found. Existing labeled rows are being treated as confirmed. "
            "Use the provenance-enabled vector whenever assumed labels are present."
        )
    labeled_all = df[df[label].notna()].reset_index(drop=True)
    unlabeled_count = int(df[label].isna().sum())
    supported_mask = labeled_all[source_column].isin(
        TRUE_LABEL_SOURCES | EXCLUDED_LABEL_SOURCES
    )
    if (~supported_mask).any():
        bad = sorted(
            labeled_all.loc[~supported_mask, source_column].astype(str).unique().tolist()
        )
        raise ValueError(
            "Unsupported label_source values: " + join_text(bad)
        )
    suspect_labeled_count = int(
        labeled_all[source_column].isin(EXCLUDED_LABEL_SOURCES).sum()
    )
    labeled = labeled_all[
        labeled_all[source_column].isin(TRUE_LABEL_SOURCES)
    ].reset_index(drop=True)
    if suspect_labeled_count:
        warnings.warn(
            f"{suspect_labeled_count} labeled row(s) marked suspect/unlabeled were "
            "excluded from classifier training and validation; their simulation "
            "responses remain available to the surrogate workflow."
        )
    y = encode_label(labeled[label], cfg.positive_label)

    # The loose scenario uses every trainable label. Perspective-specific
    # scenarios are constructed below from the same auditable provenance field.
    confirmed = labeled.copy()
    assumed = labeled.iloc[0:0].copy()
    y_confirmed = y.copy()
    y_assumed = y[:0]
    label_source_counts = {
        str(k): int(v) for k, v in confirmed[source_column].value_counts().items()
    }
    if len(y_confirmed) < 20:
        warnings.warn("Fewer than 20 trainable labels: metrics are smoke tests, not evidence of generalization.")
    if len(np.unique(y_confirmed)) < 2:
        raise ValueError("Confirmed labels must include at least one pass and one fail.")
    if min(np.bincount(y_confirmed, minlength=2)) < 5:
        warnings.warn("One class has fewer than five rows; uncertainty will be very high.")

    # Always protect against target leakage even when an older configuration
    # predates pass_fail_label/pass_fail_code.
    label_like = {c for c in labeled.columns if canonical(c) in LABEL_ALIASES}
    provenance_like = {c for c in df.columns if canonical(c) in LABEL_SOURCE_ALIASES}
    excluded = set(cfg.exclude_columns) | label_like | provenance_like | {
        label, "pass_fail_label", "label_confidence", "label_weight"
    }
    if group:
        excluded.add(group)  # group IDs are never predictive inputs
    if not use_q_data:
        excluded.update(q_columns_in_vector)
    feature_columns = [c for c in labeled.columns if c not in excluded and not confirmed[c].isna().all()]
    # The loose scenario defines the common feature schema used by all scenarios.
    constant = [c for c in feature_columns if confirmed[c].nunique(dropna=True) <= 1]
    feature_columns = [c for c in feature_columns if c not in constant]
    X_confirmed = confirmed[feature_columns].copy()
    X_assumed = assumed[feature_columns].copy()
    numeric, categorical = infer_feature_types(X_confirmed)
    # Apply any numeric coercions discovered above to both training partitions.
    for col in numeric:
        X_assumed[col] = pd.to_numeric(X_assumed[col], errors="coerce")
    confirmed_groups = confirmed[group].fillna("__missing_group__").astype(str).to_numpy() if group else None
    assumed_groups = assumed[group].fillna("__missing_group__").astype(str).to_numpy() if group else None

    print(
        f"Loose-scenario labeled rows: {len(confirmed)} ({int(y_confirmed.sum())} pass, "
        f"{int((1-y_confirmed).sum())} fail); provenance: {label_source_counts}"
    )
    print(
        f"Fold type: {fold_type}; group column: {group or 'none (row-level fallback)'}"
    )
    active_custom_weights = {
        feature: weight
        for feature, weight in cfg.custom_feature_importance_weights.items()
        if feature in X_confirmed.columns and weight > 0
    }
    if feature_importance_mode == "customized_feature_importance":
        if not active_custom_weights:
            raise ValueError(
                "Customized feature importance was selected, but no configured "
                "weighted feature exists in the classifier inputs."
            )
        configured_weight_total = sum(
            cfg.custom_feature_importance_weights.values()
        )
        active_weight_total = sum(active_custom_weights.values())
        print(
            "Feature-importance mode: customized feature importance "
            f"({len(active_custom_weights)} active weighted E-stress features; "
            f"{active_weight_total / configured_weight_total:.1%} of configured "
            "weight represented)"
        )
    else:
        print("Feature-importance mode: machine learning (no expert-weighted score)")
    print(f"Features: {len(feature_columns)} ({len(numeric)} numeric, {len(categorical)} categorical)")
    candidates = candidate_models(
        numeric,
        categorical,
        cfg.monotonic_constraints,
        cfg.random_state,
        feature_importance_mode,
        cfg.custom_feature_importance_weights,
        cfg.custom_feature_importance_clip,
    )
    sources = confirmed[source_column].reset_index(drop=True)
    scenario_masks = {
        "perspective_1_internal_priority": sources.isin(
            CONFIRMED_LABEL_SOURCES
            | {
                "unspecified_labeled",
                "assumed_perspective_0",
                "assumed_perspective_1",
            }
        ).to_numpy(),
        "perspective_2_surface_priority": sources.isin(
            CONFIRMED_LABEL_SOURCES
            | {
                "unspecified_labeled",
                "assumed_perspective_0",
                "assumed_perspective_2",
            }
        ).to_numpy(),
        "loose_equal_weight": np.ones(len(confirmed), dtype=bool),
    }
    perspective_models: dict[str, dict[str, Any]] = {}
    for scenario_name, scenario_mask in scenario_masks.items():
        print(f"\nTraining {scenario_name} scenario ...")
        scenario_groups = (
            confirmed_groups[scenario_mask] if confirmed_groups is not None else None
        )
        try:
            perspective_models[scenario_name] = fit_prediction_scenario(
                scenario_name,
                X_confirmed.loc[scenario_mask].reset_index(drop=True),
                y_confirmed[scenario_mask],
                sources.loc[scenario_mask].reset_index(drop=True),
                scenario_groups,
                candidates,
                cfg,
                fold_type,
            )
        except Exception as exc:
            if scenario_name == "loose_equal_weight":
                raise
            warnings.warn(
                f"{scenario_name} classifier could not be trained ({type(exc).__name__}: "
                f"{exc}); interactive use will fall back to the loose model."
            )

    loose = perspective_models["loose_equal_weight"]
    confirmed_metrics = loose["metrics"]
    confirmed_candidate_metrics = loose["candidate_metrics"]
    confirmed_predictions = loose["predictions"]
    confirmed_errors = loose["errors"]
    best_name = loose["model_name"]
    best_threshold = loose["threshold"]
    intervals = loose["intervals"]
    best_by_family = loose["best_by_family"]
    confirmed_model = loose["model"]
    selected_model = loose["model"]
    fitted_augmented = loose["fitted_components"]
    cv_name = loose["cv_method"]
    X_augmented = X_confirmed
    y_augmented = y_confirmed
    print(
        f"Validation: {cv_name}; unlabeled rows retained outside classifier: "
        f"{unlabeled_count}; suspect labeled rows excluded: {suspect_labeled_count}"
    )

    # Build the assistive schema from the complete vector, independently of the
    # labeled-only classifier cleanup.  This preserves simulation type when it
    # varies across all simulations even if it is constant in labeled rows.
    response_columns = match_response_columns(df.columns, cfg.response_patterns)
    q_response_columns_ignored = []
    if not use_q_data:
        q_response_columns_ignored = [c for c in response_columns if is_q_associated_column(c)]
        response_columns = [c for c in response_columns if not is_q_associated_column(c)]
    surrogate_candidates = match_surrogate_feature_columns(
        df.columns, cfg.surrogate_feature_patterns
    )
    surrogate_excluded = set(cfg.exclude_columns) | label_like | provenance_like | {
        label, "pass_fail_label", "label_confidence", "label_weight"
    }
    if group:
        surrogate_excluded.add(group)
    surrogate_features = [c for c in surrogate_candidates if c not in surrogate_excluded]
    print(
        f"Fitting assistive regression surrogates for {len(response_columns)} candidate responses "
        f"using {len(surrogate_features)} pre-simulation features ..."
    )
    # Rows without pass/fail labels cannot train the classifier, but their known
    # simulation responses remain valid supervised labels for assistive surrogates.
    surrogate = fit_surrogates(df, surrogate_features, response_columns, cfg, group)

    importance = feature_importance(confirmed_model, X_confirmed, y_confirmed, cfg.random_state)
    evaluation_indices = np.asarray(loose["evaluation_indices"], dtype=int)
    evaluation_rows = confirmed.iloc[evaluation_indices].reset_index(drop=True)
    oof = pd.DataFrame({
        "evaluation_row_index": evaluation_indices,
        "actual_pass_fail": y_confirmed[evaluation_indices],
        "label_source": evaluation_rows[source_column].astype(str).values,
    })
    if group:
        oof[group] = evaluation_rows[group].values
    for name, values in confirmed_predictions.items():
        oof[f"combined_label_probability__{name}"] = values

    training_reference = df.reindex(columns=feature_columns).copy()
    confirmed_domain_rows = confirmed[
        confirmed[source_column].isin(CONFIRMED_LABEL_SOURCES)
    ].copy()
    portable_perspective_models = {
        name: {
            "model": scenario["model"],
            "model_name": scenario["model_name"],
            "threshold": scenario["threshold"],
            "row_count": scenario["row_count"],
            "class_counts": scenario["class_counts"],
            "label_source_counts": scenario["label_source_counts"],
            "cv_method": scenario["cv_method"],
            "fold_type": scenario["fold_type"],
            "evaluation_row_count": scenario["evaluation_row_count"],
        }
        for name, scenario in perspective_models.items()
    }
    bundle = {
        "format_version": 3,
        "created_unix": time.time(),
        "model_training_mode": "perspective_conditioned_label_scenarios",
        "field_data_mode": field_data_mode,
        "feature_importance_mode": feature_importance_mode,
        "custom_feature_importance": {
            "score_column": CUSTOM_FEATURE_SCORE_COLUMN,
            "configured_weights": cfg.custom_feature_importance_weights,
            "active_weights": active_custom_weights,
            "clip": cfg.custom_feature_importance_clip,
        },
        "uses_q_data": use_q_data,
        "q_columns_ignored": [] if use_q_data else q_columns_in_vector,
        "config": cfg,
        "label_column": label,
        "group_column": group,
        "feature_columns": feature_columns,
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "constant_columns_removed": constant,
        "selected_model_name": best_name,
        "selected_threshold": best_threshold,
        "selected_model": selected_model,
        "perspective_models": portable_perspective_models,
        "architecture_winners": fitted_augmented,
        "best_by_family": best_by_family,
        "surrogates": surrogate,
        "training_reference": training_reference,
        "confirmed_training_domain": build_confirmed_domain(confirmed_domain_rows),
        "class_counts": {"fail": int((1-y_augmented).sum()), "pass": int(y_augmented.sum())},
        "combined_true_label_class_counts": {
            "fail": int((1-y_confirmed).sum()), "pass": int(y_confirmed.sum())
        },
        "label_source_counts": label_source_counts,
        "suspect_labeled_rows_excluded": suspect_labeled_count,
        "cv_method": cv_name,
        "fold_type": fold_type,
        "evaluation_row_count": int(len(evaluation_indices)),
    }
    joblib.dump(bundle, output / "electro_model.joblib", compress=3)
    joblib.dump(bundle, output / "electro_model_combined_labels.joblib", compress=3)
    confirmed_metrics.to_csv(output / "combined_label_metrics.csv", index=False)
    confirmed_candidate_metrics.to_csv(output / "combined_label_candidate_metrics.csv", index=False)
    # Compatibility filenames represent the same combined-label evaluation.
    confirmed_metrics.to_csv(output / "model_metrics.csv", index=False)
    confirmed_candidate_metrics.to_csv(output / "all_candidate_metrics.csv", index=False)
    for scenario_name, scenario in perspective_models.items():
        scenario["metrics"].to_csv(
            output / f"{scenario_name}_metrics.csv", index=False
        )
        scenario["candidate_metrics"].to_csv(
            output / f"{scenario_name}_candidate_metrics.csv", index=False
        )
    oof.to_csv(output / "oof_predictions.csv", index=False)
    importance.to_csv(output / "permutation_importance.csv", index=False)
    if surrogate is not None:
        surrogate.validation.to_csv(output / "surrogate_metrics.csv", index=False)

    report = {
        "selected_model": best_name,
        "model_training_mode": "perspective_conditioned_label_scenarios",
        "field_data_mode": field_data_mode,
        "feature_importance_mode": feature_importance_mode,
        "custom_feature_importance": bundle["custom_feature_importance"],
        "uses_q_data": use_q_data,
        "q_columns_available_in_input_vector": q_columns_in_vector,
        "q_columns_ignored": [] if use_q_data else q_columns_in_vector,
        "q_surrogate_responses_ignored": q_response_columns_ignored,
        "architecture_selection_basis": (
            "loose scenario for compatibility; interactive predictions use the "
            "selected perspective-specific label scenario"
        ),
        "selected_threshold": best_threshold,
        "selected_model_metrics": confirmed_metrics.iloc[0].to_dict(),
        "bootstrap_95_percent_intervals": intervals,
        "architecture_winners": best_by_family,
        "validation": cv_name,
        "fold_type": fold_type,
        "group_column_used_for_validation": group,
        "evaluation_row_count": int(len(evaluation_indices)),
        "input_vector": str(data_path.resolve()),
        "run_folder": str(output.resolve()),
        "run_name": output.name,
        "labeled_rows": len(labeled), "combined_true_label_rows": len(confirmed),
        "unlabeled_rows": unlabeled_count,
        "class_counts": bundle["class_counts"],
        "combined_true_label_class_counts": bundle["combined_true_label_class_counts"],
        "label_source_counts": label_source_counts,
        "suspect_labeled_rows_excluded": suspect_labeled_count,
        "label_weights": {
            "confirmed": 1.0,
            "confirmed_borderline": cfg.borderline_confirmed_label_weight,
            "assumed_perspective_0": cfg.assumed_label_weight,
            "assumed_perspective_1": cfg.assumed_label_weight,
            "assumed_perspective_2": cfg.assumed_label_weight,
        },
        "perspective_models": {
            name: {
                key: value for key, value in scenario.items()
                if key in {
                    "model_name", "threshold", "row_count", "class_counts",
                    "label_source_counts", "cv_method",
                    "fold_type", "evaluation_row_count",
                }
            }
            for name, scenario in perspective_models.items()
        },
        "confirmed_training_domain": bundle["confirmed_training_domain"],
        "feature_count": len(feature_columns),
        "constant_columns_removed": constant,
        "surface_bound_charge_features": [c for c in feature_columns if is_q_associated_column(c)],
        "surrogate_count": 0 if surrogate is None else len(surrogate.models),
        "surrogate_feature_count": 0 if surrogate is None else len(surrogate.feature_columns),
        "surrogate_input_features": [] if surrogate is None else surrogate.feature_columns,
        "surrogate_validation": None if surrogate is None else sorted(
            surrogate.validation["validation"].unique().tolist()
        ),
        "failed_candidates": {"combined_labels": confirmed_errors},
        "important_interpretation": [
            "Interactive pass/fail predictions use the selected Perspective 1, Perspective 2, or loose label scenario.",
            "Model selection prioritizes fewer confirmed false-pass predictions before aggregate ranking and calibration metrics.",
            "Rows marked suspect_simulation are excluded from classifier training and validation but may still support surrogate fitting.",
            "Rows marked confirmed_borderline remain confirmed outcomes with reduced fitting influence.",
            "label_source preserves provenance, but it is excluded from predictors.",
            (
                "Customized feature importance adds one fold-fitted robust weighted "
                "E-stress summary while retaining all original classifier inputs; "
                "machine-learning mode omits that engineered summary."
            ),
            "Scenario metrics measure agreement with confirmed outcomes plus the assumptions applicable to that scenario, not independently verified physical flashover performance.",
            "Hybrid weights and operating threshold are exploratory because they are selected from the same OOF predictions.",
            (
                "Directional parent-family holdout metrics use only the requested held-out "
                "family; after evaluation, the saved deployment model is refit on all "
                "trainable labeled rows."
            ),
            "Counterfactual recommendations primarily minimize predicted global_E_mean and are decision support, not causal proof or engineering approval.",
            "Recommendation order reflects implementation cost: shield diameter/vertical height first, conductor diameter second, and creepage distance third.",
            "Directional counterfactual instructions combine learned predictions with soft physics priors; rerun ELECTRO to validate every candidate and inspect localized stress.",
            "A soft physics prior cannot make a candidate qualify without learned pass-probability or validated-surrogate evidence.",
            "Surrogates use only whitelisted pre-simulation geometry and operating-condition inputs.",
            "Surrogate metrics use design-grouped folds when a usable design ID is available.",
            "Only surrogates meeting configured R2 and median-baseline skill thresholds are propagated into recommendations.",
            cfg.future_optimizer,
        ],
    }
    report_text = json.dumps(report, indent=2, default=str)
    (output / "training_report.json").write_text(report_text, encoding="utf-8")
    # Preserve the complete artifact set in the run root for compatibility,
    # while collecting the routine evaluation files in one focused folder.
    main_deliverables = write_main_deliverables(
        output,
        report_text,
        confirmed_metrics,
        confirmed_candidate_metrics,
        oof,
        importance,
        None if surrogate is None else surrogate.validation,
    )
    print("\nCombined-label model ranking (out-of-fold):")
    print(confirmed_metrics[[
        "model", "family", "confirmed_false_passes", "confirmed_fail_recall",
        "selection_score", "pr_auc", "roc_auc", "balanced_accuracy", "brier",
        "threshold",
    ]].to_string(index=False))
    print(f"\nSelected: {best_name} at pass threshold {best_threshold:.3f}")
    print(f"Saved training artifacts to {output.resolve()}")
    print(f"Main evaluation deliverables: {main_deliverables.resolve()}")
    if not args.skip_assistance:
        interactive_design_assistance(bundle, df, output)


def predict_command(args):
    bundle = joblib.load(args.bundle)
    data_path = resolve_data_path(args.data, "Select the ELECTRO input vector to predict")
    df = read_input_vector(data_path)
    features = bundle["feature_columns"]
    missing = [c for c in features if c not in df]
    for col in missing:
        df[col] = np.nan
    if args.row_index is not None:
        if args.row_index < 0 or args.row_index >= len(df):
            raise IndexError(
                f"row-index {args.row_index} is outside 0..{len(df)-1}"
            )
        # Retain a DataFrame (rather than a Series) so the preprocessing and
        # result-export paths are identical for one-row and batch prediction.
        df = df.iloc[[args.row_index]].copy()
    model, threshold, model_name = prediction_components_for_perspective(
        bundle, args.perspective
    )
    probability = model.predict_proba(df.reindex(columns=features))[:, 1]
    result = df.copy()
    result["predicted_pass_probability"] = probability
    result["predicted_pass_fail"] = (probability >= threshold).astype(int)
    result["predicted_pass_fail_label"] = np.where(
        probability >= threshold, "PASS", "FAIL"
    )
    result["model_name"] = model_name
    perspective_name = perspective_definition(args.perspective)[0]
    result["examination_perspective"] = perspective_name
    result["decision_threshold"] = threshold
    domain_reasons = outside_domain_reasons(df, bundle.get("confirmed_training_domain", {}))
    result["confirmed_domain_warning"] = domain_reasons
    result["outside_confirmed_training_domain"] = [bool(x) for x in domain_reasons]
    if result["outside_confirmed_training_domain"].any():
        warnings.warn(
            "Some predictions are outside the operating-condition domain represented by confirmed labels; "
            "see confirmed_domain_warning in the output."
        )
    output = Path(args.output or "electro_predictions.csv")
    result.to_csv(output, index=False)
    if args.row_index is not None:
        pass_probability = float(probability[0])
        prediction = "PASS" if pass_probability >= threshold else "FAIL"
        selected_label = args.design_label or design_label(
            result.iloc[0], args.row_index
        )
        print(f"\nSelected design: {selected_label} (row {args.row_index})")
        print(f"Examination mode: {perspective_name}")
        print(f"Scenario model: {model_name}")
        print(f"Decision boundary threshold: {threshold:.3f}")
        print(
            f"Screening result: more likely to {prediction} "
            f"(pass probability {pass_probability:.3f}; "
            f"threshold {threshold:.3f})"
        )
        print(
            "Interpretation warning: this is a learned, perspective-conditioned "
            "screening result—not a physical ground truth or test certification."
        )
        warning_text = str(result.iloc[0]["confirmed_domain_warning"]).strip()
        if warning_text:
            print(f"Operating-domain warning: {warning_text}")
    else:
        print(result[[
            "predicted_pass_probability", "predicted_pass_fail_label",
            "decision_threshold", "outside_confirmed_training_domain",
        ]].to_string(index=False))
    print(f"Saved {output.resolve()}")


def recommend_command(args):
    bundle = joblib.load(args.bundle)
    data_path = resolve_data_path(args.data, "Select the ELECTRO design vector")
    df = read_input_vector(data_path)
    if args.row_index < 0 or args.row_index >= len(df):
        raise IndexError(f"row-index {args.row_index} is outside 0..{len(df)-1}")
    result = recommend(
        bundle, df.iloc[args.row_index], args.candidates, args.results, args.perspective
    )
    output = Path(args.output or "electro_recommendations.csv")
    result.to_csv(output, index=False)
    print_recommendation_results(result)
    print(f"Saved {output.resolve()}")


def assist_command(args):
    bundle = joblib.load(args.bundle)
    data_path = resolve_data_path(args.data, "Select the ELECTRO design vector")
    df = read_input_vector(data_path)
    interactive_design_assistance(
        bundle, df, args.output_dir, args.candidates, args.results
    )


def template_command(args):
    directory = Path(args.directory); directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=TEMPLATE_COLUMNS).to_csv(directory / "electro_input_template.csv", index=False)
    cfg = ElectroConfig()
    (directory / "electro_model_config.json").write_text(
        json.dumps(asdict(cfg), indent=2), encoding="utf-8"
    )
    print(f"Created template and editable configuration in {directory.resolve()}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--debug", action="store_true",
        help="show a full traceback if an unexpected error occurs",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("template", help="create an ELECTRO CSV template and editable constraints")
    p.add_argument("--directory", default="electro_template")
    p.set_defaults(func=template_command)
    p = sub.add_parser("train", help="train, compare and save predictive/assistive models")
    p.add_argument(
        "--data",
        help="CSV/Excel input vector; omit this option to choose the file in a selection window",
    )
    p.add_argument("--config", help="optional JSON generated by the template command")
    p.add_argument(
        "--field-data",
        choices=("e-and-q", "e-only"),
        help=(
            "field measurements used for this run; omit to choose interactively. "
            "E-only ignores Q-associated columns without editing the input vector"
        ),
    )
    p.add_argument(
        "--fold-type",
        choices=("balanced", "holdout-700", "holdout-non-700"),
        help=(
            "training validation strategy. balanced (the default) uses grouped, "
            "stratified folds when parent groups are available; holdout-700 trains "
            "on non-700 families and validates on the 700 family; "
            "holdout-non-700 performs the reverse. If omitted, fold_type from the "
            "config is used"
        ),
    )
    p.add_argument(
        "--feature-importance-mode",
        choices=("machine-learning", "customized-feature-importance"),
        help=(
            "classifier feature treatment. machine-learning uses only the "
            "original predictors; customized-feature-importance also adds the "
            "fold-fitted weighted score defined by the JSON config"
        ),
    )
    p.add_argument(
        "--output-dir", default="electro_results",
        help="parent directory; each training run receives a new timestamped subfolder",
    )
    p.add_argument(
        "--skip-assistance", action="store_true",
        help="finish after training without the optional interactive design-assistance prompt",
    )
    p.set_defaults(func=train)
    p = sub.add_parser("predict", help="predict pass/fail probability")
    p.add_argument("--bundle", required=True, help="trained electro_model.joblib")
    p.add_argument("--data", help="CSV/Excel input vector; omit to use the selection window")
    p.add_argument(
        "--row-index", type=int,
        help=(
            "zero-based input-vector row to predict; omit to predict every row"
        ),
    )
    p.add_argument(
        "--design-label",
        help="optional display label for a selected single-row prediction",
    )
    p.add_argument("--output")
    p.add_argument(
        "--perspective", choices=("1", "2", "3"), default="3",
        help="prediction scenario: 1 internal, 2 surface, or 3 loose/equal",
    )
    p.set_defaults(func=predict_command)
    p = sub.add_parser("recommend", help="physics-constrained counterfactual search")
    p.add_argument("--bundle", required=True)
    p.add_argument("--data", help="CSV/Excel design vector; omit to use the selection window")
    p.add_argument("--row-index", type=int, default=0)
    p.add_argument(
        "--candidates", type=int, default=5000,
        help="maximum deterministic engineering-grid candidates to evaluate",
    )
    p.add_argument("--results", type=int, default=3)
    p.add_argument(
        "--perspective", default="3",
        help="recommendation perspective: 1 internal priority, 2 surface priority, or 3 equal",
    )
    p.add_argument("--output")
    p.set_defaults(func=recommend_command)
    p = sub.add_parser("assist", help="interactive pass/fail evaluation and perspective-guided assistance")
    p.add_argument("--bundle", required=True, help="trained electro_model.joblib")
    p.add_argument("--data", help="CSV/Excel design vector; omit to use the selection window")
    p.add_argument(
        "--candidates", type=int, default=5000,
        help="maximum deterministic engineering-grid candidates to evaluate per design",
    )
    p.add_argument("--results", type=int, default=3)
    p.add_argument("--output-dir", default="electro_assistance_results")
    p.set_defaults(func=assist_command)
    return parser


def main():
    # Running the file directly starts the simplest workflow: select the vector
    # and train. All original command-line forms remain available.
    argv = sys.argv[1:] if len(sys.argv) > 1 else ["train"]
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        if getattr(args, "debug", False):
            traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())