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

# These priors express ranked engineering tendencies, not hard constraints.
# Rank 1 receives the most influence and rank 3 the least.  They guide candidate
# ordering while the learned classifier and validated surrogates remain primary.
DEFAULT_PHYSICS_RULE_WEIGHTS: dict[str, float] = {
    "rank_1": 1.00,
    "rank_2": 0.60,
    "rank_3": 0.25,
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
    recommendation_global_e_mean_weight: float = 0.70
    recommendation_probability_weight: float = 0.05
    recommendation_stress_weight: float = 0.15
    recommendation_physics_prior_weight: float = 0.10
    physics_rule_weights: dict[str, float] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_PHYSICS_RULE_WEIGHTS)
    )
    feature_importance_mode: str = "machine_learning"
    custom_feature_importance_weights: dict[str, float] = field(
        default_factory=lambda: copy.deepcopy(
            DEFAULT_CUSTOM_FEATURE_IMPORTANCE_WEIGHTS
        )
    )
    custom_feature_importance_clip: float = 4.0
    max_relative_change_per_feature: float = 0.25
    max_features_changed: int = 1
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
    cfg.physics_rule_weights = {
        canonical(k): float(v) for k, v in cfg.physics_rule_weights.items()
    }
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
    return normalize_frame(frame)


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
        # Do not extrapolate beyond a modest 5% margin of observed training data.
        low = max(float(low), float(observed.min() - 0.05 * span))
        high = min(float(high), float(observed.max() + 0.05 * span))
        if high > low:
            result[name] = (low, high, float(current), float(max(EPS, observed.std())))
    return result


def generate_counterfactuals(row: pd.Series, bounds, n: int, max_changed: int, seed: int):
    rng = np.random.default_rng(seed)
    names = list(bounds)
    candidates = []
    for _ in range(n):
        # Object dtype safely accepts sampled floating-point geometry even when
        # the source CSV happened to infer an all-integer row.
        new = row.copy().astype(object)
        k = int(rng.integers(1, min(max_changed, len(names)) + 1))
        chosen = rng.choice(names, size=k, replace=False)
        for name in chosen:
            low, high, current, _ = bounds[name]
            # Triangular sampling focuses on smaller, manufacturable changes.
            new[name] = rng.triangular(low, current, high)
        candidates.append(new)
    return pd.DataFrame(candidates)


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
    if len(groups) == 1 and len(changes) == 1:
        return groups[0]
    return "other"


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
    if probability_delta > 1e-6:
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
    """Score soft, ranked physics tendencies for one local redesign candidate.

    Positive family effects mean the prior expects stress to decrease.  The
    values are directional evidence only; they are not predicted percentages.
    Each physical rule is averaged across its available top/bottom proxies so a
    design with more populated columns does not receive extra influence.
    """
    # getattr keeps recommendation compatible with bundles trained before this
    # soft-prior layer was added.
    weights = getattr(
        cfg, "physics_rule_weights", DEFAULT_PHYSICS_RULE_WEIGHTS
    )
    internal_parts: list[tuple[float, float]] = []
    surface_parts: list[tuple[float, float]] = []
    evidence: list[str] = []
    applied_ranks: list[int] = []

    def add_rule(
        rank: int,
        internal_effect: float,
        surface_effect: float,
        explanation: str,
    ) -> None:
        weight = float(weights.get(f"rank_{rank}", 0.0))
        if weight <= 0 or (
            abs(internal_effect) <= 1e-8 and abs(surface_effect) <= 1e-8
        ):
            return
        internal_parts.append((weight, float(internal_effect)))
        surface_parts.append((weight, float(surface_effect)))
        evidence.append(f"Rank {rank}: {explanation}")
        applied_ranks.append(rank)

    shield_step = _normalized_feature_step(
        candidate, "shield_diameter_mm", bounds
    )
    if shield_step is not None:
        direction = "larger/right" if shield_step > 0 else "smaller/left"
        add_rule(
            1,
            shield_step,
            -shield_step,
            f"{direction} shield diameter is expected to reduce "
            f"{'internal' if shield_step > 0 else 'surface'} stress while "
            f"increasing {'surface' if shield_step > 0 else 'internal'} stress",
        )

    conductor_step = _normalized_feature_step(
        candidate, "conductor_diameter_mm", bounds
    )
    if conductor_step is not None:
        direction = "larger" if conductor_step > 0 else "smaller"
        add_rule(
            1,
            conductor_step,
            -conductor_step,
            f"{direction} conductor diameter is expected to reduce "
            f"{'internal' if conductor_step > 0 else 'surface'} stress while "
            f"increasing {'surface' if conductor_step > 0 else 'internal'} stress",
        )

    # A larger bulb-to-nearest-shed distance, or a larger absolute outward
    # offset, moves the geometry away from an in-line condition. Prefer the
    # explicit distance fields; use signed outward offsets only as fallbacks.
    alignment_steps: list[float] = []
    for side in ("top", "bottom"):
        distance_name = f"{side}_bulb_distance_to_nearest_shed_mm"
        step = _normalized_feature_step(candidate, distance_name, bounds)
        if step is None:
            step = _normalized_feature_step(
                candidate,
                f"{side}_shed_outward_delta_y_mm",
                bounds,
                absolute_magnitude=True,
            )
        if step is not None:
            alignment_steps.append(step)
    if alignment_steps:
        alignment_effect = float(np.mean(alignment_steps))
        condition = (
            "farther from in-line bulb/shed alignment"
            if alignment_effect > 0
            else "closer to in-line bulb/shed alignment"
        )
        add_rule(
            2,
            0.35 * alignment_effect,
            alignment_effect,
            f"geometry moves {condition}; in-line alignment is treated as "
            "more stress-prone",
        )

    # Creepage is a continuous proxy for shed count in the current vector.  This
    # deliberately remains low weight because the observed response is unstable.
    shed_steps: list[float] = []
    for feature in (
        "top_creepage_distance_mm",
        "bottom_creepage_distance_mm",
        "creepage_distance_mm",
        "total_creepage_distance_mm",
    ):
        step = _normalized_feature_step(candidate, feature, bounds)
        if step is not None:
            shed_steps.append(-step)  # less creepage / fewer sheds -> positive
    if shed_steps:
        shed_effect = float(np.mean(shed_steps))
        direction = "lower" if shed_effect > 0 else "higher"
        add_rule(
            3,
            0.25 * shed_effect,
            shed_effect,
            f"{direction} creepage (shed-count proxy) is tentatively expected "
            "to reduce stress at some locations",
        )

    def weighted_family(parts: list[tuple[float, float]]) -> float:
        if not parts:
            return 0.0
        # Keep the absolute rank influence: a lone Rank 3 rule must remain much
        # weaker than a lone Rank 1 rule. Two Rank 1 slots represent the separate
        # shield- and conductor-diameter tendencies.
        denominator = (
            2.0 * float(weights.get("rank_1", 0.0))
            + float(weights.get("rank_2", 0.0))
            + float(weights.get("rank_3", 0.0))
        )
        return float(
            sum(weight * effect for weight, effect in parts)
            / max(denominator, EPS)
        )

    strongest_rank = min(applied_ranks) if applied_ranks else None
    strength = {
        1: "high-weight tendency present",
        2: "medium-weight tendency present",
        3: "low-weight/unstable tendency only",
    }.get(strongest_rank, "no configured tendency changed")
    return {
        "internal": weighted_family(internal_parts),
        "surface": weighted_family(surface_parts),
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


def recommend(
    bundle: dict[str, Any],
    row: pd.Series,
    n_candidates: int,
    n_results: int,
    perspective: str = "3",
):
    cfg: ElectroConfig = bundle["config"]
    row = normalize_frame(pd.DataFrame([row])).iloc[0]
    features = bundle["feature_columns"]
    for col in features:
        if col not in row:
            row[col] = np.nan
    bounds = local_bounds(row, bundle["training_reference"], cfg)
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
    raw = generate_counterfactuals(
        row, bounds, n_candidates, 1, cfg.random_state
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
    candidates["predicted_pass_probability"] = model.predict_proba(candidates.reindex(columns=features))[:, 1]
    candidates["probability_improvement"] = candidates["predicted_pass_probability"] - base_probability
    changed_lists, direction_lists, delta_lists, costs = [], [], [], []
    redesign_groups, redesign_priorities, action_keys = [], [], []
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
    candidates["economic_change_cost"] = [
        cost * REDESIGN_COST_MULTIPLIER.get(group, 2.0)
        for cost, group in zip(costs, redesign_groups)
    ]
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

    # Predicted global mean reduction is the primary learned objective.  Pass
    # probability is retained only as secondary screening evidence.  Regional
    # and perspective scores guard against hiding a large localized penalty.
    global_weight = float(getattr(cfg, "recommendation_global_e_mean_weight", 0.70))
    probability_weight = float(getattr(cfg, "recommendation_probability_weight", 0.05))
    stress_weight = float(getattr(cfg, "recommendation_stress_weight", 0.15))
    physics_weight = float(getattr(cfg, "recommendation_physics_prior_weight", 0.10))
    # Bundles trained by the preceding script version serialize the old
    # probability-first values (0.65/0.35/0.15).  Migrate those values at use
    # time so an existing trained bundle immediately receives the requested
    # global-E-mean-first behavior.
    if probability_weight > 0.20 or global_weight <= probability_weight:
        global_weight, probability_weight = 0.70, 0.05
        stress_weight, physics_weight = 0.15, 0.10
    candidates["recommendation_score"] = (
        global_weight
        * np.tanh(candidates["global_e_mean_improvement"].fillna(0.0))
        + probability_weight
        * np.tanh(5.0 * candidates["probability_improvement"])
        + stress_weight
        * np.tanh(candidates["perspective_stress_improvement"])
        + physics_weight
        * np.tanh(candidates["physics_prior_score"])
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
    internal_safe = candidates["internal_stress_improvement"].isna() | (
        candidates["internal_stress_improvement"] >= -0.25
    )
    surface_safe = candidates["surface_stress_improvement"].isna() | (
        candidates["surface_stress_improvement"] >= -0.25
    )
    candidates["localized_stress_guard_passed"] = internal_safe & surface_safe
    candidates["recommendation_qualifies"] = (
        global_mean_gain & candidates["localized_stress_guard_passed"]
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
    candidates["local_effect_summary"] = candidates.apply(summarize_local_effects, axis=1)
    candidates["recommendation_caveat"] = RECOMMENDATION_CAVEAT
    ranked = candidates.sort_values(
        [
            "recommendation_qualifies", "redesign_priority",
            "recommendation_score", "economic_change_cost",
        ],
        ascending=[False, True, False, True],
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
    ranked = ranked.drop_duplicates("_effect_signature", keep="first")
    qualifying_ranked = ranked[ranked["recommendation_qualifies"]]
    if not qualifying_ranked.empty:
        # Reserve the first output slots for the best available member of each
        # priority family. This prevents several shield samples from hiding a
        # useful conductor or creepage alternative in a short three-row result.
        family_leaders = qualifying_ranked.groupby(
            "redesign_group", sort=False, as_index=False
        ).head(1)
        remaining = ranked.drop(index=family_leaders.index)
        ranked = pd.concat([family_leaders, remaining], axis=0)
    return ranked.drop(columns="_effect_signature").head(n_results)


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
    if qualifying:
        print("Result: model-supported local redesign options were found.")
        display = (
            result[result["recommendation_qualifies"]]
            .sort_values(["redesign_priority", "recommendation_score"], ascending=[True, False])
            .groupby("redesign_group", sort=False, as_index=False)
            .head(1)
            .head(3)
        )
    else:
        print("Result: no candidate both lowered predicted global mean E-field and passed the localized-stress guard.")
        display = result.head(1)
    for rank, (_, candidate) in enumerate(display.iterrows(), start=1):
        group = str(candidate.get("redesign_group", "other"))
        label = REDESIGN_DISPLAY_LABEL.get(group, "Diagnostic candidate")
        print(f"\n{rank}. {label}")
        print(f"  Change: {candidate['directional_changes']}")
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
            f"  Risk screen (secondary): pass probability "
            f"{float(candidate['predicted_pass_probability']):.3f} "
            f"({float(candidate['probability_improvement']):+.3f}); "
            f"decision threshold {threshold:.3f}"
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
    model, threshold, model_name = prediction_components_for_perspective(
        bundle, args.perspective
    )
    probability = model.predict_proba(df.reindex(columns=features))[:, 1]
    result = df.copy()
    result["predicted_pass_probability"] = probability
    result["predicted_pass_fail"] = (probability >= threshold).astype(int)
    result["model_name"] = model_name
    result["examination_perspective"] = perspective_definition(args.perspective)[0]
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
    print(result[["predicted_pass_probability", "predicted_pass_fail",
                  "outside_confirmed_training_domain"]].to_string(index=False))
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
    p.add_argument("--candidates", type=int, default=5000)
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
    p.add_argument("--candidates", type=int, default=5000)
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
