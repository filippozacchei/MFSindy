"""Helpers for intra-trajectory (Part 2) GLS experiments."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from mfsindy.weighted_weak_pde_library import weak_system

from .base import (
    EnsembleConfigMixin,
    MonteCarloConfig,
    coefficient_errors,
    run_monte_carlo_experiment,
)
from .selection import save_selection, select_rungs, support_key, support_variants


@dataclass
class IntraTrajectoryGLSData:
    """Inputs required to fit GLS models along a single trajectory."""

    data: Any
    t_argument: Any
    libraries: dict[str, Any]
    true_coefficients: np.ndarray


def fit_intra_trajectory_gls_optimizers(
    cfg: EnsembleConfigMixin,
    artifacts: IntraTrajectoryGLSData | list[IntraTrajectoryGLSData],
    methods: list[str],
) -> dict[str, Any]:
    """Fit each weighting on its weak system and return the fitted optimizers.

    The weak system is assembled directly, as in Part I, rather than through
    ``ps.SINDy``: a library that whitens each equation by its own factor (noise
    given per state component) poses one design matrix per equation, which the
    ensemble optimizer takes as is. With several trajectories, each is whitened
    by its own covariance and the systems are stacked: the noise is independent
    between trajectories, so the joint covariance is block diagonal.
    """

    batch = artifacts if isinstance(artifacts, list) else [artifacts]
    optimizers: dict[str, Any] = {}
    for method in methods:
        systems = []
        for a in batch:
            library = a.libraries[method]
            library.fit([a.data])
            systems.append(weak_system(library, a.data))
        # Rows are the second-to-last axis of theta: (n, p), or (d, n, p) per equation.
        theta = np.concatenate([t for t, _ in systems], axis=-2)
        rhs = np.concatenate([r for _, r in systems], axis=0)
        optimizers[method] = cfg.make_optimizer().fit(theta, rhs)
    return optimizers


def run_intra_trajectory_gls_experiment(
    cfg: MonteCarloConfig,
    *,
    run_builder: Callable[[int, Any], IntraTrajectoryGLSData | list[IntraTrajectoryGLSData]],
    progress_desc: str,
    methods: list[str] | None = None,
    metric1_name: str = "L1",
    metric2_name: str = "L0",
    source_col: str = "method",
    coef_postprocess: Callable[[np.ndarray, str], np.ndarray] | None = None,
    coefficient_error_kwargs: Callable[[str], dict[str, Any]] | dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Shared Monte Carlo loop for part-2 (intra-trajectory GLS) experiments.

    As in Part I, each run is fitted at every support of ``cfg.H_grid`` and each
    rung keeps the support its ensemble is tightest at, with the threshold chosen
    by BIC; the last run's choices are written beside the error table.
    """

    if not isinstance(cfg, EnsembleConfigMixin):
        raise TypeError("cfg must inherit from EnsembleConfigMixin to run GLS experiments.")

    # "Variance diag" keeps the marginal weak variances and drops the
    # correlations, so the ladder separates the two ingredients: Ones GLS is
    # correlations without variance, Variance diag is variance without
    # correlations, Variance GLS is both.
    methods = methods or getattr(cfg, "methods", None) or [
        "No weighting",
        "Ones GLS",
        "Variance diag",
        "Variance GLS",
    ]

    def error_kwargs(method: str) -> dict[str, Any]:
        if coefficient_error_kwargs is None:
            return {}
        if callable(coefficient_error_kwargs):
            return dict(coefficient_error_kwargs(method))
        return dict(coefficient_error_kwargs)

    def single_run(run_idx: int):
        # The bagging draws from the global RNG; seeding it by run makes a run's
        # result independent of the order runs are executed in, and of the worker.
        np.random.seed((int(cfg.seed_base) + run_idx) % 2**32)
        # One fit per support of cfg.H_grid. The builder is seeded by run, so
        # every support sees the same data and only the test functions change.
        fits, true = {}, None
        for variant in support_variants(cfg):
            artifacts = run_builder(run_idx, variant)
            true = (artifacts[0] if isinstance(artifacts, list) else artifacts).true_coefficients
            fits[support_key(variant.H_xt)] = fit_intra_trajectory_gls_optimizers(variant, artifacts, methods)
        coef_map, trace = select_rungs(fits, coef_postprocess)
        errors = {
            method: coefficient_errors(coef_map[method], true, **error_kwargs(method))
            for method in methods
        }
        # Every support is fitted anyway; its errors, kept for each rung, let the
        # accuracy be read against kappa with the rung held fixed.
        post = coef_postprocess or (lambda coef, _method: coef)
        by_support = {m: {H: coefficient_errors(post(np.asarray(f[m].coef_), m), true, **error_kwargs(m))
                          for H, f in fits.items()}
                      for m in methods}
        last = run_idx == cfg.n_runs - 1
        return errors, {"coefs": coef_map, "supports": {m: trace[m]["support"] for m in methods},
                        "by_support": by_support, "true": true, "trace": trace if last else None}

    def collect(extras):
        estimates = {m: [e["coefs"][m] for e in extras] for m in methods}
        supports = {m: [e["supports"][m] for e in extras] for m in methods}
        by_support = {m: {H: np.array([e["by_support"][m][H] for e in extras]) for H in extras[0]["by_support"][m]}
                      for m in methods}
        save_selection(cfg, cfg.n_runs - 1, extras[-1]["true"], extras[-1]["trace"], estimates, supports,
                       by_support)

    return run_monte_carlo_experiment(
        n_runs=cfg.n_runs,
        methods=methods,
        single_run_fn=single_run,
        results_dir=cfg.results_dir,
        results_filename=cfg.results_filename,
        metric1_name=metric1_name,
        metric2_name=metric2_name,
        source_col=source_col,
        progress_desc=progress_desc,
        n_jobs=getattr(cfg, "n_jobs", 1),
        collect=collect,
    )


__all__ = [
    "IntraTrajectoryGLSData",
    "fit_intra_trajectory_gls_optimizers",
    "run_intra_trajectory_gls_experiment",
]
