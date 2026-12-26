# Paper ↔ code

This page maps the paper onto the repository: which code implements each ingredient, which file
holds each result, and which command regenerates it. Every result table the paper draws on is
committed, so the figures and tables can be checked without rerunning any experiment.

## The method

| Ingredient | Where |
| --- | --- |
| Weak system $\Theta\xi = b$ of one trajectory | `weak_system` in `src/mfsindy/weighted_weak_pde_library.py` |
| Weak covariance $\dot V D_\sigma \dot V^\top$ and its whitener | `WeightedWeakPDELibrary._build_whitener_from_variance` (same file); `whitener_mode="full"` or `"diag"` |
| Duplicate test functions dropped | `drop_duplicate_domains`, `DedupedWeakPDELibrary` (same file) |
| Estimator: bagged STLSQ, threshold per equation by BIC | `BICEnsembleSTLSQ` in `src/mfsindy/experiments/selection.py` |
| Support chosen by the spread of the bagged coefficients | `select_support` (same file); a support needs at least `MIN_ROWS_PER_TERM = 2` rows per library term |
| Validity ratio $\kappa$ of the covariance model (descriptive only, see [below](#not-in-the-paper)) | `weak_validity_ratio` (ODEs), `pde_weak_validity_ratio` (PDEs) in `weighted_weak_pde_library.py`; per case `<case>_kappa_by_support` |
| Noise variance estimated from data | `estimate_noise_variance` in `src/mfsindy/noise_estimation.py` |

The [Methodology](methodology.md) page describes each of these in words.

## Part I: trajectories of different fidelity

Every case observes one high-fidelity (HF, 1% noise) and ten low-fidelity (LF, 25% noise)
trajectories per run (for the PDEs, windows of one flow), over 100 Monte Carlo runs. The strategies
are recipes of weak blocks, defined once in `RUNG_BLOCKS`
(`src/mfsindy/experiments/multi_trajectory.py`):

| Paper | Code | Blocks and weighting |
| --- | --- | --- |
| HF, LF | `HF`, `LF` | one group, unweighted |
| VHF, VLF | `VHF`, `VLF` | one group, whitened by its full weak covariance |
| MF | `MF` | both groups, unweighted |
| PMF | `PMF` | both groups, unit variance (test-function correlations only) |
| VMF | `VMF` | both groups, each at its noise level, marginal variances only |
| WMF | `MF_w` | both groups, each at its noise level, full weak covariance |

- Pipeline: `examples/<case>/main1.py` (`make_config`, `run_monte_carlo`), calling
  `run_multi_trajectory_gls_experiment`.
- Results: `examples/<case>/results/<case>_part1_errors.csv` (coefficient error `MAE` and support
  error `L0` per run and strategy; the isothermal flow's files are named `navierstokes_*`), and
  beside each the record of what every run selected (`*_selection.pkl`).

## Part II: noise varying along a trajectory

Ten trajectories (or windows) per run, with noise $\sigma_i(t) = a\,s_i + b\,|u_i(t)|$ per
component (`<case>_noise_variance` in each case module; `ns_noise_variance` for the isothermal flow). The four weightings are defined in `examples/<case>/main2.py`
(`METHODS`):

| Paper | Code | Whitened by |
| --- | --- | --- |
| None | `No weighting` | nothing |
| Unit | `Ones GLS` | $\dot V \dot V^\top$ |
| Diag | `Variance diag` | $\mathrm{diag}(\dot V D_\sigma \dot V^\top)$ |
| Full | `Variance GLS` | $\dot V D_\sigma \dot V^\top$ |

- Pipeline: `examples/<case>/main2.py`, calling `run_intra_trajectory_gls_experiment`
  (`src/mfsindy/experiments/intra_trajectory.py`).
- Results: `examples/<case>/results/<case>_part2_errors.csv` (`L1`, `L0`) and `*_selection.pkl`.

## Part III: double-pendulum forecasting

One trajectory, one HF sensor (1%) and ten LF sensors (25%), a polynomial library that does not
contain the true dynamics, and the Part I strategies scored on a 10 s forecast.

- Pipeline: `examples/double_pendulum/main3.py`, calling
  `run_double_pendulum_forecast_experiment` (`src/mfsindy/cases/double_pendulum_forecasting.py`).
- Results: `examples/double_pendulum/results/double_pendulum_part3_metrics.csv` (main
  configuration); `..._lf<level>[_estimated]_metrics.csv` for the noise study and the estimated
  variances. The table of the paper is reproduced in the
  [Part III notebook](notebooks/double_pendulum/part3.ipynb).

## Figures and tables

All figure scripts read only the committed tables and write to `results/figures/`.

| Output | Script |
| --- | --- |
| Multi-fidelity data (`mf_data_ode`, `mf_data_pde`) | `scripts/make_data_figure.py` |
| Part I and Part II results (`part1_results`, `part2_results`) | `scripts/make_results_figures.py` |
| Part III figures (`double_pendulum_*`) | `scripts/make_part3_figures.py` |
| Paired significance tests (`results/paired_tests.csv`) | `scripts/paired_tests.py` |

`results/paired_tests.csv` compares strategies run by run: the median error ratio, the share of
runs won and a Wilcoxon signed-rank test on the coefficient error; the exact-support rates and an
exact McNemar test on the support. Each case notebook prints the same comparison for its case.

## Reproducing the results

Runs are seeded by their index, so any subset of runs reproduces the corresponding rows of the
committed tables, and the number of parallel workers does not change the results.

```bash
scripts/run_all.sh --runs 2                  # a quick check of every ODE case, Parts I and II
scripts/run_all.sh                           # the ODE cases in full (100 runs)
scripts/run_all.sh --all                     # every case; the PDEs need a cluster node
python examples/double_pendulum/main3.py     # Part III (see the notebook for the noise study)
```

One exception to exact reproduction across machines: the Lorenz Part I noise levels are scaled by
the spread of a 100 s reference trajectory (`_lorenz_reference_state_std`), and the Lorenz system
is chaotic, so floating-point differences between platforms change that spread by a few percent.
On another machine the Lorenz Part I coefficient errors then differ from the committed table by a
few percent and the recovered supports agree, while every other case reproduces to rounding error.

Note that a run writes its table in place: a quick check overwrites the committed table of that
case, and `git checkout examples/` restores it. The full study ran on one cluster node per case
(`scripts/cluster/run_all.pbs`, `scripts/cluster/run_part3.pbs`, PBS); the job scripts list the
memory each case needs per worker.

Then regenerate the figures and tables:

```bash
python scripts/make_data_figure.py
python scripts/make_results_figures.py
python scripts/make_part3_figures.py
python scripts/paired_tests.py
```

## Not in the paper

The repository also holds diagnostics that were run while preparing the paper. None of the paper's
tables or figures depends on them, and none of them writes to `examples/<case>/results/`.

| What | Where |
| --- | --- |
| Accuracy at every candidate support against $\kappa$ (`kappa_accuracy_*`) | `scripts/make_kappa_figure.py`, cached tables in `results/kappa/` (`--tables` recomputes them) |
| Sensitivity to the fixed design choices (test-function overlap, polynomial degree, support grid) | `scripts/sensitivity.py`, writes `results/sensitivity/` |
| Errors-in-variables score from the noisy data and the noise model | `scripts/cluster/eiv_check.py` |
| Reliability ratio $\hat\lambda$ of the fitted terms, from the stored selections | `scripts/cluster/lam_check.py` |
| Checks before an isothermal-flow run at a new grid (clean-data residual, peak memory) | `scripts/cluster/check_ns.py` |

## Supplementary checks

These are not needed for the paper's results, and are kept for transparency:

- `scripts/sensitivity.py`: varies the three design choices fixed in advance (test functions per
  point, test-function order, candidate supports) and checks the ordering of the strategies holds.
- `scripts/cluster/lam_check.py`, `scripts/cluster/eiv_check.py`: a posteriori diagnostics of the
  errors-in-variables bias of the weak system, on every case (the plug-in score in `eiv_check.py`
  was superseded by the reliability ratio in `lam_check.py`).
- `scripts/cluster/check_ns.py`: checks of the isothermal-flow setup at a new grid before a full
  run.
