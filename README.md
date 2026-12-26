# MF-SINDy

[![tests](https://github.com/filippozacchei/MFSindy/actions/workflows/tests.yml/badge.svg)](https://github.com/filippozacchei/MFSindy/actions/workflows/tests.yml)
[![docs](https://github.com/filippozacchei/MFSindy/actions/workflows/mkdocs-deploy.yml/badge.svg)](https://filippozacchei.github.io/MFSindy/)

Code and results for multi-fidelity weak-form SINDy. The noise covariance of the weak system is
propagated from the measurement noise, and the system is whitened by it before sparse regression.
The paper applies this to data of mixed fidelity (Part I), to noise that varies along a trajectory
(Part II), and to forecasting a double pendulum whose dynamics are not in the library (Part III).

Documentation: <https://filippozacchei.github.io/MFSindy/>. The page
[Paper ↔ code](https://filippozacchei.github.io/MFSindy/paper/) lists the script and result file
behind each table and figure of the paper.

## Installation

```bash
git clone https://github.com/filippozacchei/MFSindy.git
cd MFSindy
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Python 3.10–3.12. Dependencies are pinned in `pyproject.toml`, including the pysindy fork that
provides the weak libraries. The repository includes the raw run records (`*.pkl`, about 530 MB),
so the clone is large.

## Code

| | |
| --- | --- |
| Weak library with noise covariance $\dot V D_\sigma \dot V^\top$ and whitening | `src/mfsindy/weighted_weak_pde_library.py` |
| Bagged STLSQ, threshold by BIC, support selection | `src/mfsindy/experiments/selection.py` |
| Part I strategies (HF, LF, MF, PMF, VMF, WMF) | `src/mfsindy/experiments/multi_trajectory.py` |
| Part II weightings | `examples/<case>/main2.py` |
| Noise variance estimated from data | `src/mfsindy/noise_estimation.py` |
| Test cases | `src/mfsindy/cases/` |

`examples/base/` has two short tutorial notebooks on a scalar ODE. Each test case in
`examples/<case>/` has a script per part (`main1.py`, `main2.py`, and `main3.py` for the double
pendulum), a notebook per part that reads the committed results, and a `results/` folder.

## Reproducing the paper

The result tables are committed, so figures and tables can be regenerated without rerunning the
experiments:

```bash
python scripts/make_data_figure.py
python scripts/make_results_figures.py    # Parts I and II
python scripts/make_part3_figures.py      # Part III
python scripts/make_kappa_figure.py       # Appendix B (accuracy against κ)
python scripts/paired_tests.py            # results/paired_tests.csv
```

To rerun the experiments (100 runs per case, seeded by run index):

```bash
scripts/run_all.sh --runs 2               # first 2 runs of the ODE cases
scripts/run_all.sh                        # ODE cases, all runs
scripts/run_all.sh --all                  # all cases; the PDE cases need a cluster node
python examples/double_pendulum/main3.py  # Part III
```

A rerun overwrites the committed tables; `git checkout examples/` restores them. The full study
ran with the PBS scripts in `scripts/cluster/`, which expect a conda environment named `sindy`
(`CONDA_ROOT` defaults to `~/miniconda3`). `scripts/sensitivity.py` and the diagnostics in
`scripts/cluster/` are not used in the paper; the
[Paper ↔ code](https://filippozacchei.github.io/MFSindy/paper/#supplementary-checks) page lists them.

## Citation

If you use this code, please cite the paper; `CITATION.cff` has the reference (GitHub shows it
under "Cite this repository").

## License

MIT, see [LICENSE](LICENSE).
