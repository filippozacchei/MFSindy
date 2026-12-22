# MF-SINDy

[![tests](https://github.com/filippozacchei/MFSindy/actions/workflows/tests.yml/badge.svg)](https://github.com/filippozacchei/MFSindy/actions/workflows/tests.yml)
[![docs](https://github.com/filippozacchei/MFSindy/actions/workflows/mkdocs-deploy.yml/badge.svg)](https://filippozacchei.github.io/MFSindy/)

Multi-fidelity sparse identification of nonlinear dynamics. MF-SINDy extends weak-form SINDy with a
model of how measurement noise propagates into the weak system, and whitens the system by that
covariance before sparse regression (generalised least squares in weak space). The same
construction handles trajectories of different fidelity (Part I of the paper), noise that varies
along a trajectory (Part II), and a forecasting problem whose true model is not in the library
(Part III).

This repository holds the code, the committed results, and the scripts that regenerate every
figure and table of the paper. **Documentation: <https://filippozacchei.github.io/MFSindy/>**, with
a [paper ↔ code map](https://filippozacchei.github.io/MFSindy/paper/) for readers and reviewers.

## Installation

```bash
git clone https://github.com/filippozacchei/MFSindy.git
cd MFSindy
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                       # 29 tests, about 15 s
```

The dependencies are pinned, including the fork of pysindy the weak libraries build on
(`pyproject.toml`). Python 3.10 to 3.12.

## Start here

- `examples/base/part1.ipynb`, `examples/base/part2.ipynb`: the whole method on a scalar ODE in a
  few cells, with the package's own building blocks. Each runs in under two minutes.
- `examples/<case>/part1.ipynb`, `part2.ipynb`, `examples/double_pendulum/part3.ipynb`: the results
  of each benchmark. They read the committed tables, so they open in seconds.

| Ingredient | Code |
| --- | --- |
| Whitened weak library, covariance $\dot V D_\sigma \dot V^\top$ | `src/mfsindy/weighted_weak_pde_library.py` (`WeightedWeakPDELibrary`) |
| Estimator: bagged STLSQ, threshold by BIC, support by bagged spread | `src/mfsindy/experiments/selection.py` (`BICEnsembleSTLSQ`, `select_support`) |
| Part I strategies (HF, LF, MF, PMF, VMF, WMF, ...) | `src/mfsindy/experiments/multi_trajectory.py` (`RUNG_BLOCKS`) |
| Part II weightings (None, Unit, Diag, Full) | `examples/<case>/main2.py` (`METHODS`) |
| Benchmarks | `src/mfsindy/cases/` (Lorenz, Hopf, pendulum, Burgers, isothermal flow, vorticity flow, double pendulum) |
| Noise variance estimated from data | `src/mfsindy/noise_estimation.py` |

## Repository layout

```
src/mfsindy/            the package: weighted weak library, estimator, Monte Carlo loops, benchmarks
examples/<case>/        main1.py, main2.py (main3.py): each part as a script; notebooks; results/
examples/base/          the two tutorials
scripts/                run_all.sh (every Monte Carlo), figure and table scripts
scripts/cluster/        PBS job scripts of the full study, and supplementary diagnostics
results/                cross-case outputs: kappa tables, paired tests, figures
tests/                  pytest suite
docs/                   documentation site (MkDocs)
```

## Reproducing the results

The result tables are committed (`examples/<case>/results/*.csv`), so the figures and tables can be
regenerated without rerunning any experiment:

```bash
python scripts/make_data_figure.py        # multi-fidelity data
python scripts/make_results_figures.py    # Part I and Part II results
python scripts/make_part3_figures.py      # Part III
python scripts/make_kappa_figure.py       # accuracy against kappa
python scripts/paired_tests.py            # results/paired_tests.csv
```

To rerun the Monte Carlo (100 runs per case; runs are seeded by index, so a partial rerun reproduces
the first rows of each table):

```bash
scripts/run_all.sh --runs 2               # quick check of the ODE cases (overwrites their tables;
                                          # restore with git checkout examples/)
scripts/run_all.sh                        # ODE cases in full
scripts/run_all.sh --all                  # every case; the PDEs need a cluster node
python examples/double_pendulum/main3.py  # Part III
```

The full study ran on one cluster node per case (`scripts/cluster/run_all.pbs`, `run_part3.pbs`);
the job scripts expect a conda environment named `sindy` (set `CONDA_ROOT` if conda is not under
`~/miniconda3`) and list the memory each case needs.

## Development

`pytest` runs the test suite and `mkdocs serve` previews the documentation; GitHub Actions runs
the tests and builds and deploys the documentation from `main`. Style settings for ruff and black
are in `pyproject.toml`.

## License

MIT, see [LICENSE](LICENSE).
