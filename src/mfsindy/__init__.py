"""MF-SINDy: multi-fidelity weak-form SINDy with noise-aware (GLS) weighting.

- ``mfsindy.weighted_weak_pde_library``: the weighted weak library and kappa.
- ``mfsindy.experiments``: the estimator (``BICEnsembleSTLSQ``), the support and
  threshold selection, and the Part I / Part II Monte Carlo loops.
- ``mfsindy.cases``: one module per benchmark (data, true coefficients, configs).
- ``mfsindy.noise_estimation``: pointwise noise variance estimated from data.
- ``mfsindy.plots``: the figures shared by the notebooks.
"""

from . import cases
from .weighted_weak_pde_library import WeightedWeakPDELibrary

__all__ = [
    "cases",
    "WeightedWeakPDELibrary",
]
