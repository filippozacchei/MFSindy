"""Part III: forecasting the double pendulum with a polynomial surrogate.

One trajectory of the double pendulum is observed by one high-fidelity and
several low-fidelity sensors (Part II's noise form, at Part I's levels per
fidelity group). Every Part I strategy identifies a bagged polynomial surrogate,
whose degree BIC chooses per equation, and its bags are integrated past the end
of training to score the forecast.

- Dynamics: ``simulate_double_pendulum_trajectory`` (RK4 on the exact equations
  of motion) and ``compute_double_pendulum_derivatives``.
- Data of one run: ``double_pendulum_clean_trajectory``,
  ``double_pendulum_noise_variance``, ``double_pendulum_forecast_batch``
  (the sensors' observations and their variances, true or estimated) and
  ``double_pendulum_forecast_case`` (the true future).
- Scores: ``polynomial_rollout``, ``interval_scores``, ``valid_time`` and
  ``forecast_metrics``.
- Monte Carlo: ``DoublePendulumForecastConfig``, ``run_double_pendulum_forecast``
  (one run) and ``run_double_pendulum_forecast_experiment`` (all runs, as
  ``examples/double_pendulum/main3.py`` calls it).
"""

from __future__ import annotations

import os
import pickle
import warnings
from dataclasses import dataclass
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import pysindy as ps

from mfsindy.experiments import (
    PART1_METHODS,
    BICEnsembleSTLSQ,
    EnsembleConfigMixin,
    MonteCarloConfig,
    MultiTrajectoryGLSData,
)
from mfsindy.experiments.selection import select_rungs, support_key, support_variants
from mfsindy.noise_estimation import estimate_noise_variance

DEFAULT_THETA_RANGE = (-np.pi/3, np.pi/3)
DEFAULT_OMEGA_RANGE = (-0.0, 0.0)


def sample_double_pendulum_initial_condition(
    rng: np.random.Generator,
    *,
    theta_range: tuple[float, float] = DEFAULT_THETA_RANGE,
    omega_range: tuple[float, float] = DEFAULT_OMEGA_RANGE,
) -> np.ndarray:
    """Sample one initial condition for the double pendulum.

    The default ranges keep the angles in a moderately nonlinear regime and the
    angular velocities bounded:

    - theta_1, theta_2 in [-pi/3, pi/3]
    - omega_1, omega_2 in [-1, 1]
    """

    theta_min, theta_max = theta_range
    omega_min, omega_max = omega_range
    return np.array(
        [
            rng.uniform(theta_min, theta_max),
            rng.uniform(omega_min, omega_max),
            rng.uniform(theta_min, theta_max),
            rng.uniform(omega_min, omega_max),
        ],
        dtype=float,
    )


def _double_pendulum_rhs(
    state: np.ndarray,
    *,
    m1: float = 1.0,
    m2: float = 1.0,
    l1: float = 1.0,
    l2: float = 1.0,
    g: float = 9.81,
) -> np.ndarray:
    """Return the time derivative of the planar double pendulum."""

    theta1, omega1, theta2, omega2 = state
    delta = theta2 - theta1

    den1 = (m1 + m2) * l1 - m2 * l1 * np.cos(delta) ** 2
    den2 = (l2 / l1) * den1

    dtheta1 = omega1
    dtheta2 = omega2
    domega1 = (
        m2 * l1 * omega1**2 * np.sin(delta) * np.cos(delta)
        + m2 * g * np.sin(theta2) * np.cos(delta)
        + m2 * l2 * omega2**2 * np.sin(delta)
        - (m1 + m2) * g * np.sin(theta1)
    ) / den1
    domega2 = (
        -m2 * l2 * omega2**2 * np.sin(delta) * np.cos(delta)
        + (m1 + m2)
        * (
            g * np.sin(theta1) * np.cos(delta)
            - l1 * omega1**2 * np.sin(delta)
            - g * np.sin(theta2)
        )
    ) / den2

    return np.array([dtheta1, domega1, dtheta2, domega2], dtype=float)


def _rk4_step(state: np.ndarray, dt: float, **rhs_kwargs) -> np.ndarray:
    """Advance one Runge-Kutta step."""

    k1 = _double_pendulum_rhs(state, **rhs_kwargs)
    k2 = _double_pendulum_rhs(state + 0.5 * dt * k1, **rhs_kwargs)
    k3 = _double_pendulum_rhs(state + 0.5 * dt * k2, **rhs_kwargs)
    k4 = _double_pendulum_rhs(state + dt * k3, **rhs_kwargs)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate_double_pendulum_trajectory(
    *,
    y0: np.ndarray | None = None,
    t_final: float = 12.0,
    dt: float = 0.01,
    theta_range: tuple[float, float] = DEFAULT_THETA_RANGE,
    omega_range: tuple[float, float] = DEFAULT_OMEGA_RANGE,
    seed: int | None = None,
    m1: float = 1.0,
    m2: float = 1.0,
    l1: float = 1.0,
    l2: float = 1.0,
    g: float = 9.81,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate one clean double-pendulum trajectory.

    Parameters
    ----------
    y0
        Initial condition `[theta_1, omega_1, theta_2, omega_2]`. If omitted,
        it is sampled from the default angle and velocity ranges.
    t_final
        Final integration time.
    dt
        Time step.
    theta_range, omega_range
        Sampling ranges used only when `y0` is not provided.
    seed
        RNG seed used for initial-condition sampling.
    """

    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    if t_final <= 0.0:
        raise ValueError("t_final must be positive.")

    rng = np.random.default_rng(seed)
    if y0 is None:
        y0 = sample_double_pendulum_initial_condition(
            rng,
            theta_range=theta_range,
            omega_range=omega_range,
        )
    else:
        y0 = np.asarray(y0, dtype=float)

    n_steps = int(np.round(t_final / dt)) + 1
    t = np.linspace(0.0, t_final, n_steps)
    states = np.zeros((n_steps, 4), dtype=float)
    states[0] = y0

    rhs_kwargs = {"m1": m1, "m2": m2, "l1": l1, "l2": l2, "g": g}
    for k in range(1, n_steps):
        states[k] = _rk4_step(states[k - 1], dt, **rhs_kwargs)

    return t, states


def compute_double_pendulum_derivatives(
    states: np.ndarray,
    *,
    m1: float = 1.0,
    m2: float = 1.0,
    l1: float = 1.0,
    l2: float = 1.0,
    g: float = 9.81,
) -> np.ndarray:
    """Evaluate the true double-pendulum derivatives along a trajectory."""

    states = np.asarray(states, dtype=float)
    if states.ndim != 2 or states.shape[1] != 4:
        raise ValueError("states must have shape (n_steps, 4).")

    rhs_kwargs = {"m1": m1, "m2": m2, "l1": l1, "l2": l2, "g": g}
    return np.stack(
        [_double_pendulum_rhs(state, **rhs_kwargs) for state in states],
        axis=0,
    )


# ---------------------------------------------------------------------------
# Part III under the shared protocol
# ---------------------------------------------------------------------------
#
# As before, one trajectory is observed by one HF and ten LF sensors, which
# differ only in their noise: Part II's heteroscedastic model, at a level per
# fidelity group. The surrogate is identified with Part I's
# procedure: every rung fitted at every support of the ODE ladder, the support chosen by the bagged spread and, per equation, the
# threshold and the polynomial degree chosen together by BIC. The library is
# polynomial and so does not contain the true (rational, trigonometric) right
# side; the surrogate is judged, as before, by forecasting the trajectory past
# the end of its training window.


def polynomial_library_sizes(n_states: int, max_degree: int) -> tuple[int, ...]:
    """Columns of the polynomial libraries of degree 1..max_degree, without bias.

    pysindy orders a polynomial library by degree, so the degree-d library is
    the first of these many columns of the degree-max_degree one.
    """

    return tuple(comb(n_states + d, d) - 1 for d in range(1, max_degree + 1))


@dataclass
class DoublePendulumForecastConfig(MonteCarloConfig, EnsembleConfigMixin):
    """Part III: surrogate forecasting of the double pendulum."""

    # multi-fidelity data: sensors on one trajectory. The noise has Part II's form,
    # sigma_i(t) = level * (s_i + |x_i(t)|) (double_pendulum_noise_variance), a
    # floor plus an error proportional to the reading, both at the level of the
    # sensor's fidelity group: Part I's 1% and 25%.
    n_hf: int = 1
    n_lf: int = 10
    noise_hf_level: float = 0.01
    noise_lf_level: float = 0.25
    # whiten with variances estimated from each sensor's own data
    # (mfsindy.noise_estimation) instead of the true ones
    estimate_noise: bool = False

    # time discretisation, as before: 10 s sampled every 10 ms. The trajectory is
    # longer than Part I's so the surrogate covers the region it forecasts in.
    dt: float = 1e-2
    T_train: float = 10.0

    # physical parameters (point masses on massless rods)
    m1: float = 1.0
    m2: float = 1.0
    l1: float = 1.0
    l2: float = 1.0
    g: float = 9.81
    theta_range: tuple[float, float] = (-np.pi / 3, np.pi / 3)
    omega_range: tuple[float, float] = (-1.0, 1.0)

    # weak SINDy; BIC chooses each equation's degree in 1..poly_degree, and the
    # spread chooses the support on the degree-spread_degree library throughout
    poly_degree: int = 5
    spread_degree: int = 3
    H_xt: float | None = None
    K: int | None = None
    deduplicate: bool = True
    p: int | None = 2

    # forecasting: the trajectory from the end of training, for forecast_horizon,
    # scored over the first h seconds for each h of horizons. valid_error is the
    # error, relative to the trajectory's spread, at which a forecast stops being
    # valid (valid_time).
    forecast_horizon: float = 10.0
    horizons: tuple[float, ...] = (2.5, 5.0, 10.0)
    valid_error: float = 0.2
    forecast_dt: float = 1e-2
    band: tuple[float, float] = (0.05, 0.95)
    max_abs_state: float = 50.0

    methods: tuple[str, ...] = PART1_METHODS
    results_filename: str = "double_pendulum_part3_metrics.csv"

    def make_optimizer(self) -> BICEnsembleSTLSQ:
        return BICEnsembleSTLSQ(
            n_models=self.n_ensemble_models,
            n_thresholds=self.n_thresholds,
            nested_sizes=polynomial_library_sizes(4, self.poly_degree),
            spread_size=polynomial_library_sizes(4, self.spread_degree)[-1],
        )


def double_pendulum_clean_trajectory(cfg: DoublePendulumForecastConfig, run_idx: int,
                                     t_final: float | None = None):
    """The run's trajectory, from its own start, over ``t_final`` (default: training)."""

    rng = np.random.default_rng(cfg.seed_base + run_idx)
    y0 = sample_double_pendulum_initial_condition(
        rng, theta_range=cfg.theta_range, omega_range=cfg.omega_range
    )
    return simulate_double_pendulum_trajectory(
        y0=y0, t_final=cfg.T_train if t_final is None else t_final, dt=cfg.dt,
        m1=cfg.m1, m2=cfg.m2, l1=cfg.l1, l2=cfg.l2, g=cfg.g,
    )


def double_pendulum_noise_variance(X: np.ndarray, level: float) -> np.ndarray:
    """Pointwise noise variance per state component, shape (n_samples, 4).

    Part II's form, sigma_i(t) = level * (s_i + |x_i(t)|): a floor (the sensor's
    resolution) plus an error proportional to the reading, both scaling with the
    sensor's quality. s_i is the spread of component i along the trajectory, so
    the floor is in that component's units and the noise follows each run's own
    trajectory; the ratio between fidelity groups is the same everywhere.
    """

    sigma = level * (np.std(X, axis=0) + np.abs(X))
    return np.maximum(sigma ** 2, 1e-12)


def double_pendulum_forecast_batch(run_idx: int, cfg: DoublePendulumForecastConfig) -> MultiTrajectoryGLSData:
    """The run's observations: the one trajectory seen by each HF and LF sensor,
    each with its own noise, and the noise variances the weighted rungs use --
    the true ones, or with ``cfg.estimate_noise`` each sensor's estimate from its
    own data. The observations are the same either way."""

    t, X = double_pendulum_clean_trajectory(cfg, run_idx)
    rng = np.random.default_rng(cfg.seed_base + 100 + run_idx)
    observed, variance = {}, {}
    for fidelity, n, level in (("hf", cfg.n_hf, cfg.noise_hf_level), ("lf", cfg.n_lf, cfg.noise_lf_level)):
        field = double_pendulum_noise_variance(X, level)
        observed[fidelity] = [X + np.sqrt(field) * rng.standard_normal(X.shape) for _ in range(n)]
        variance[fidelity] = ([estimate_noise_variance(x) for x in observed[fidelity]]
                              if cfg.estimate_noise else [field] * n)
    return MultiTrajectoryGLSData(
        hf=observed["hf"], lf=observed["lf"], t_argument=cfg.dt,
        metadata={"t_grid": t, "weak_seed": cfg.seed_base + 10_000 + run_idx, "variance": variance},
    )


def double_pendulum_forecast_case(cfg: DoublePendulumForecastConfig, run_idx: int):
    """Where the run's forecast starts, and the true states from there.

    The forecast continues the observed trajectory: it starts from its clean
    state at the end of the training window and runs ``forecast_horizon`` on,
    on the forecast grid. The training data never reach this stretch.
    """

    _, X = double_pendulum_clean_trajectory(cfg, run_idx, cfg.T_train + cfg.forecast_horizon)
    truth = X[int(round(cfg.T_train / cfg.dt)):][:: int(round(cfg.forecast_dt / cfg.dt))]
    return truth[0], truth


def polynomial_rollout(coefficients: np.ndarray, y0: np.ndarray, powers: np.ndarray,
                       n_steps: int, dt: float, max_abs_state: float) -> np.ndarray:
    """RK4 rollouts of polynomial models, one per coefficient matrix (B, n_states, p).

    A rollout that leaves |x| <= max_abs_state, or stops being finite, is NaN from
    there on.
    """

    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.ndim == 2:
        coefficients = coefficients[None]
    B = coefficients.shape[0]

    def rhs(X):
        theta = np.prod(X[:, None, :] ** powers[None], axis=2)              # (B, p)
        return np.einsum("bp,bnp->bn", theta, coefficients)

    out = np.full((B, n_steps, y0.size), np.nan)
    X = np.tile(np.asarray(y0, dtype=float), (B, 1))
    out[:, 0] = X
    alive = np.ones(B, dtype=bool)
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(1, n_steps):
            k1 = rhs(X)
            k2 = rhs(X + 0.5 * dt * k1)
            k3 = rhs(X + 0.5 * dt * k2)
            k4 = rhs(X + dt * k3)
            X = X + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            alive &= np.all(np.isfinite(X), axis=1) & (np.max(np.abs(X), axis=1) <= max_abs_state)
            X = np.where(alive[:, None], X, 0.0)
            out[alive, k] = X[alive]
            if not alive.any():
                break
    return out


def interval_scores(estimate: np.ndarray, members: np.ndarray, truth: np.ndarray,
                    band: tuple[float, float]) -> dict[str, float]:
    """Error of ``estimate`` against ``truth`` (n_times, n_states), and the band of
    ``members`` (n_members, n_times, n_states).

    ``rmse`` pools every time and state; ``r2`` is 1 - SS_res / SS_tot per state,
    about that state's mean over the window, averaged over the states, so it does
    not depend on their units. Both are infinite (r2 minus infinite) for a
    non-finite estimate. The band is the ``band`` quantiles of the members:
    ``width`` its mean width, ``coverage`` the share of times and states the truth
    lies in it.
    """

    if np.all(np.isfinite(estimate)):
        residual = np.sum((estimate - truth) ** 2, axis=0)
        total = np.sum((truth - truth.mean(axis=0)) ** 2, axis=0)
        rmse = float(np.sqrt(np.mean((estimate - truth) ** 2)))
        r2 = float(np.mean(1.0 - residual / total))
    else:
        rmse, r2 = np.inf, -np.inf
    if len(members) == 0:
        return {"rmse": rmse, "r2": r2, "width": np.nan, "coverage": 0.0}
    lower, upper = np.quantile(members, band, axis=0)
    return {
        "rmse": rmse,
        "r2": r2,
        "width": float(np.mean(upper - lower)),
        "coverage": float(np.mean((truth >= lower) & (truth <= upper))),
    }


def valid_time(model: np.ndarray, truth: np.ndarray, scale: np.ndarray, dt: float,
               valid_error: float) -> float:
    """How long the forecast stays valid: the first time its error, relative to
    ``scale`` per state and pooled over the states, exceeds ``valid_error`` (or
    the rollout diverges); the whole window if it never does."""

    error = np.sqrt(np.mean(((model - truth) / scale) ** 2, axis=1))
    invalid = ~(error <= valid_error)                                      # NaN counts as invalid
    return float(np.argmax(invalid) * dt) if invalid.any() else float((len(error) - 1) * dt)


def forecast_metrics(model: np.ndarray, bags: np.ndarray, truth: np.ndarray,
                     model_rhs: np.ndarray, bag_rhs: np.ndarray, true_rhs: np.ndarray,
                     cfg: DoublePendulumForecastConfig, scale: np.ndarray) -> dict[str, float]:
    """Scores on the states and on their derivatives, over the first h seconds of
    the forecast for each h of ``cfg.horizons`` (metric names end in ``@h``).

    States (``state_*``): the reported (median-coefficient) model's rollout, and
    the band of the bag rollouts that stay bounded; ``bounded`` is their share.
    Ensemble (``ens_*``): the median of the bag rollouts at each time, a bag
    dropping out once it diverges, as the earlier Part III scored the forecast.
    Derivatives (``deriv_*``): each model's right side evaluated on the true
    states, against the true derivatives, so they score the identified vector
    field without the compounding of a rollout. ``valid_time`` is the model's,
    over the whole window, against the training trajectory's spread ``scale``.
    """

    scores = {"valid_time": valid_time(model, truth, scale, cfg.forecast_dt, cfg.valid_error)}
    for h in cfg.horizons:
        n = int(round(h / cfg.forecast_dt)) + 1
        bounded = np.all(np.isfinite(bags[:, :n]), axis=(1, 2))
        states = interval_scores(model[:n], bags[bounded, :n], truth[:n], cfg.band)
        derivatives = interval_scores(model_rhs[:n], bag_rhs[:, :n], true_rhs[:n], cfg.band)
        scores.update({f"state_{k}@{h:g}": v for k, v in states.items()})
        scores[f"bounded@{h:g}"] = float(np.mean(bounded))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)                # all-NaN times
            ensemble = np.nanmedian(bags[:, :n], axis=0)
        ens = interval_scores(ensemble, bags[:0, :n], truth[:n], cfg.band)
        scores.update({f"ens_{k}@{h:g}": ens[k] for k in ("rmse", "r2")})
        scores.update({f"deriv_{k}@{h:g}": v for k, v in derivatives.items()})
    return scores


def _polynomial_powers(cfg: DoublePendulumForecastConfig) -> np.ndarray:
    library = ps.PolynomialLibrary(degree=cfg.poly_degree, include_bias=False)
    return library.fit(np.zeros((1, 4))).powers_


def run_double_pendulum_forecast(cfg: DoublePendulumForecastConfig, run_idx: int, *,
                                 keep_forecasts: bool = False):
    """One Part III run: identify every rung, then forecast the HF trajectory on.

    Returns the long-format metric rows and a record of what each rung chose;
    with ``keep_forecasts`` the record also holds the truth, the model forecast
    and the bag rollouts, for the figures.
    """

    from mfsindy.cases.pendulum import _pendulum_fit_multi_trajectory_weak_gls_models

    batch = double_pendulum_forecast_batch(run_idx, cfg)
    methods = list(cfg.methods)
    # The weighted rungs read the batch's variance fields, so no scalar noise
    # level is needed (PMF uses unit variance either way).
    fits = {
        support_key(variant.H_xt): _pendulum_fit_multi_trajectory_weak_gls_models(
            batch, variant, variant.make_optimizer, t_argument=batch.t_argument,
            noise_hf_abs=np.nan, noise_lf_abs=np.nan, methods=methods,
        )
        for variant in support_variants(cfg)
    }
    coefs, trace = select_rungs(fits)

    sizes = polynomial_library_sizes(4, cfg.poly_degree)
    powers = _polynomial_powers(cfg)
    y0, truth = double_pendulum_forecast_case(cfg, run_idx)
    n_steps = truth.shape[0]
    true_rhs = compute_double_pendulum_derivatives(
        truth, m1=cfg.m1, m2=cfg.m2, l1=cfg.l1, l2=cfg.l2, g=cfg.g
    )
    theta = np.prod(truth[:, None, :] ** powers[None], axis=2)              # (n_times, p)
    scale = np.std(double_pendulum_clean_trajectory(cfg, run_idx)[1], axis=0)

    rows, record = [], {"run": run_idx, "rungs": {}}
    for rung in methods:
        support = trace[rung]["support"]
        chosen = fits[support][rung].selection_["size"]
        model = polynomial_rollout(coefs[rung][None], y0, powers, n_steps,
                                   cfg.forecast_dt, cfg.max_abs_state)[0]
        bags = polynomial_rollout(trace[rung]["bags"], y0, powers, n_steps,
                                  cfg.forecast_dt, cfg.max_abs_state)
        model_rhs = theta @ coefs[rung].T
        bag_rhs = np.einsum("tp,bnp->btn", theta, trace[rung]["bags"])
        scores = forecast_metrics(model, bags, truth, model_rhs, bag_rhs, true_rhs, cfg, scale)
        scores["terms"] = float(np.count_nonzero(coefs[rung]))
        rows += [{"run": run_idx, "model": rung, "metric": k, "value": v} for k, v in scores.items()]
        record["rungs"][rung] = {
            "support": support,
            "degree": [sizes.index(int(s)) + 1 for s in chosen],
            "coefficients": coefs[rung],
            "forecast": {"truth": truth, "model": model, "bags": bags, "true_rhs": true_rhs,
                         "model_rhs": model_rhs, "bag_rhs": bag_rhs} if keep_forecasts else None,
        }
    return rows, record


def _forecast_run(cfg: DoublePendulumForecastConfig, run_idx: int):
    return run_double_pendulum_forecast(cfg, run_idx, keep_forecasts=run_idx == cfg.n_runs - 1)


def run_double_pendulum_forecast_experiment(cfg: DoublePendulumForecastConfig) -> pd.DataFrame:
    """The Part III Monte Carlo: metric table to ``cfg.results_filename``, and
    beside it every run's choices (support, degree per equation, coefficients),
    with the last run's forecasts."""

    from functools import partial

    from tqdm import tqdm

    from mfsindy.experiments.base import _run_one

    single_run = partial(_forecast_run, cfg)
    if cfg.n_jobs == 1:
        results = (single_run(k) for k in range(cfg.n_runs))
    else:
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=cfg.n_jobs, return_as="generator")(
            delayed(_run_one)(single_run, k, list(warnings.filters)) for k in range(cfg.n_runs)
        )
    rows, records = [], []
    for run_rows, record in tqdm(results, total=cfg.n_runs, desc="Monte Carlo double pendulum"):
        rows.extend(run_rows)
        records.append(record)

    os.makedirs(cfg.results_dir, exist_ok=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(cfg.results_dir, cfg.results_filename), index=False)
    with open(double_pendulum_record_path(cfg), "wb") as fh:
        pickle.dump(records, fh)
    return metrics


def double_pendulum_record_path(cfg: DoublePendulumForecastConfig) -> Path:
    return Path(cfg.results_dir) / f"{Path(cfg.results_filename).stem}_record.pkl"


__all__ = [
    "sample_double_pendulum_initial_condition",
    "simulate_double_pendulum_trajectory",
    "compute_double_pendulum_derivatives",
    "polynomial_library_sizes",
    "DoublePendulumForecastConfig",
    "double_pendulum_clean_trajectory",
    "double_pendulum_noise_variance",
    "double_pendulum_forecast_batch",
    "double_pendulum_forecast_case",
    "polynomial_rollout",
    "interval_scores",
    "valid_time",
    "forecast_metrics",
    "run_double_pendulum_forecast",
    "run_double_pendulum_forecast_experiment",
    "double_pendulum_record_path",
]
