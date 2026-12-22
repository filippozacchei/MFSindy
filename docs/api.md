# API Reference

The package is small: one library class that whitens the weak system, one estimator, the Monte
Carlo loops of Parts I and II, and one module per benchmark. The tutorials
(`examples/base/part1.ipynb`, `part2.ipynb`) use only the first two.

## Weighted weak form (`mfsindy.weighted_weak_pde_library`)

- `WeightedWeakPDELibrary(spatiotemporal_weights=..., whitener_mode="full" | "diag", **weak_kwargs)`:
  a pysindy `WeakPDELibrary` that whitens $\Theta$ and $b$ by the weak covariance
  $\dot V D_\sigma \dot V^\top$ of the given variance field (grid shape, or grid shape plus one
  axis per state component to whiten each equation separately).
- `DedupedWeakPDELibrary`: the unweighted library, with duplicate test functions dropped
  (`drop_duplicate_domains`).
- `weak_system(library, x)`: the pair $(\Theta, b)$ a fitted library poses for trajectory `x`.
- `weak_validity_ratio(library, jacobian_norm, sigma=None)`, `pde_weak_validity_ratio(...)`:
  $\kappa$ per test function; `pde_sensitivity_fields` builds the PDE input.
- `weak_design_report(library)`: the number of test functions, their supports and the conditioning
  of the covariance, as built.
- `WeakCovarianceWarning`: issued when the weak covariance is singular.

## Estimator and selection (`mfsindy.experiments.selection`)

- `BICEnsembleSTLSQ(n_models=100, n_thresholds=20, alpha=1e-12, nested_sizes=None)`: bagged STLSQ
  with the threshold chosen per equation by BIC; `nested_sizes` lets BIC choose the library size
  too (Part III). After `fit`: `coef_` (median over bags), `coef_list`, `selection_`, `spread_`.
- `select_support`, `select_rungs`, `support_variants`: the support chosen by the bagged spread.
- `save_selection`, `load_selection`, `selection_path`: the record of how a run chose.

## Experiments (`mfsindy.experiments`)

- `RUNG_BLOCKS`, `PART1_METHODS`: the Part I strategies as recipes of weak blocks.
- `run_multi_trajectory_gls_experiment` (Part I) and `run_intra_trajectory_gls_experiment`
  (Part II): the Monte Carlo loops; `MonteCarloConfig` and `EnsembleConfigMixin` their settings.
- `MultiTrajectoryGLSData`, `IntraTrajectoryGLSData`: the data of one run.
- `build_ode_run_artifacts`, `build_pde_intra_trajectory_artifacts`: the four Part II weightings
  for one run.
- `coefficient_errors`: the coefficient (L1) and support (L0) errors; `paired_comparison`: the
  run-by-run comparison the notebooks print.
- `cli_overrides`: the `--runs` and `--jobs` options of every `main*.py`.

## Noise estimation (`mfsindy.noise_estimation`)

- `estimate_noise_variance(x)`: the pointwise noise variance of a series, from the series alone.

## Benchmarks (`mfsindy.cases.*`)

One module per benchmark: `lorenz`, `hopf`, `pendulum`, `burgers`, `isothermal_flow`,
`vorticity_flow` and `double_pendulum_forecasting`. Each provides the data generator, the true
coefficients, the noise model of Part II (`<case>_noise_variance`), the Part I and Part II config
dataclasses and the functions the `examples/<case>/main*.py` scripts call. The `*_plots` modules hold the notebooks' data previews.

## Plots (`mfsindy.plots`)

The figures shared by the case notebooks: `bubble_hist` (errors per strategy), `plot_selection`
and `plot_threshold_path` (how a run chose its support and threshold), `plot_coefficient_ensembles`
and `plot_coefficient_runs` (bagged and per-run coefficients), `plot_support_choices`,
`plot_run_trajectories`, `plot_state_noise`; `PART1_COLORS`, `PART2_COLORS` and `DISPLAY` (code
name to paper name) keep the colours and names consistent.
