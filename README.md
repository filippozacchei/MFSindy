# MF-SINDy

Multi-Fidelity Sparse Identification of Nonlinear Dynamics (MF-SINDy) extends the weak-form SINDy framework with heteroscedastic noise models, multi-fidelity training data, and GLS-style whitening. This repository contains the research code, documentation, and the scripts that reproduce the results of the accompanying paper.

The project follows the US-RSE recommendations for research software: a `src/` package installable with `pip`, reproducible experiments in `examples/`, versioned documentation, and automated quality gates via pre-commit + nox.

## Repository Layout

```
.
├── src/mfsindy               # installable Python package (pip/pyproject)
├── examples/<case>           # one folder per test case: main1.py / main2.py (main3.py), notebooks, result tables
├── scripts                   # Monte Carlo driver, figure and table scripts
│   └── cluster               # PBS job scripts used for the full runs
├── results                   # cross-case tables and figures
├── tests                     # pytest suite
├── docs                      # documentation entry point + assets
└── pyproject.toml, noxfile.py, .pre-commit-config.yaml
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"   # installs mfsindy plus dev tooling
```

The package exposes reusable case modules (`mfsindy.cases.*`), plotting helpers, and the custom `WeightedWeakPDELibrary` implementation.

## Documentation & Research Assets

- [Hosted documentation](https://filippozacchei.github.io/MFSindy/) (MkDocs Material) mirrors the Markdown under `docs/`. Use `mkdocs serve` for local previews; `.github/workflows/docs.yml` guards the build, while `.github/workflows/mkdocs-deploy.yml` publishes to GitHub Pages.

## Examples

Each standard case lives under `examples/<case>/` with `part1.ipynb` and `part2.ipynb` entry points. Typical workflow:

```bash
cd examples/lorenz
jupyter lab part1.ipynb   # multi-trajectory weighting scenario
jupyter lab part2.ipynb   # heteroskedastic GLS scenario
```

Use `part1.ipynb` for the multi-trajectory weighting scenario and `part2.ipynb` for the heteroskedastic run (Burgers, Hopf, Lorenz, pendulum, isothermal flow, and the base diffusion tutorial).

The repository can also host standalone workflows when the usual part-1/part-2 split is not the right fit. For example, `examples/double_pendulum/forecasting.ipynb` studies a forecasting benchmark with one HF and several LF observations of the same double-pendulum trajectory, comparing `HF`, `LF`, and `MF` weighted weak-SINDy models under either a polynomial or physics-informed library.

## Reproducing the paper results

The Monte Carlo studies are run per case from `examples/<case>/main<part>.py`; `scripts/run_all.sh` runs them in sequence:

```bash
scripts/run_all.sh                 # ODE cases (Lorenz, Hopf, pendulum), Parts I and II
scripts/run_all.sh --all           # every case, PDEs included (long; see scripts/cluster/run_all.pbs)
scripts/run_all.sh --runs 10       # fewer Monte Carlo runs, for a quick check
```

Part III (double-pendulum forecasting) is `examples/double_pendulum/main3.py` (cluster job: `scripts/cluster/run_part3.pbs`). The error tables each run writes under `examples/<case>/results/` are committed, so the figures and tests can be regenerated without rerunning the Monte Carlo:

```bash
python scripts/make_data_figure.py
python scripts/make_results_figures.py
python scripts/make_part3_figures.py
python scripts/make_kappa_figure.py
python scripts/paired_tests.py     # results/paired_tests.csv
```

The cluster job scripts expect a conda environment named `sindy`; set `CONDA_ROOT` if conda is not installed under `~/miniconda3`.

## Development Workflow

1. **Automation**: `nox` sessions (`lint`, `tests`, `docs`, etc.) encapsulate repeatable checks. Run `nox -s lint` before pushing.
2. **Pre-commit**: Install hooks via `pre-commit install` to lint staged files (ruff, black, end-of-file fixes, YAML formatting).
3. **Coding style**: follow PEP 8/pyproject formatting, keep notebooks in `docs/notebooks` or `examples/*/*.ipynb`, and store figures under `docs/assets/` when they are part of the documentation site.
4. **Data**: large simulation outputs belong in `examples/**/results/` (git-ignored) or external storage. Only commit configuration + lightweight references.

For additional context on the scientific motivation, see the Markdown documentation under `docs/`.

## License

Released under the terms in [LICENSE](LICENSE).
