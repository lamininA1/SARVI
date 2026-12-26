"""SARVI: Structure-Activity Relationship Validation Index."""

from .core import (
    Profile,
    ProfileResult,
    SARVIResult,
    SARVIWarning,
    UndefinedProfileError,
    calculate_sarvi,
    direction_sign,
    score_pairs,
    score_profiles,
)
from .plotting import plot_profiles
from .similarity import (
    gaussian_similarity,
    generalized_tanimoto,
    minmax_scale,
    scale_features,
)
from .streaming import calculate_sarvi_from_features

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Profile",
    "ProfileResult",
    "SARVIResult",
    "SARVIWarning",
    "UndefinedProfileError",
    "calculate_sarvi",
    "calculate_sarvi_from_features",
    "direction_sign",
    "gaussian_similarity",
    "generalized_tanimoto",
    "minmax_scale",
    "plot_profiles",
    "scale_features",
    "score_pairs",
    "score_profiles",
]
