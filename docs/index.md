# MF-SINDy

MF-SINDy identifies governing equations from data of unequal quality. It extends weak-form SINDy
with a model of how measurement noise propagates into the weak system, and whitens that system by
the resulting covariance before sparse regression: generalised least squares in weak space. The
same construction covers trajectories of different fidelity (Part I of the paper) and noise that
varies along a trajectory (Part II), and is tested on a forecasting problem where the true model
is not in the library (Part III).

This site documents the code behind the paper. For reviewers and readers, the quickest way in is:

- **[Paper ↔ code](paper.md)**: where every strategy, figure and table of the paper comes from, and
  how to regenerate it.
- **[Methodology](methodology.md)**: the weighted weak form and the selection protocol, as the code
  implements them.
- **The two tutorials** (below): the whole construction on a scalar ODE, in a few readable cells.

## Quickstart

```bash
git clone https://github.com/filippozacchei/MFSindy.git
cd MFSindy
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                       # the test suite, about 15 s
```

Then open a notebook, for example `jupyter lab examples/lorenz/part1.ipynb`. The case notebooks
read the result tables committed under `examples/<case>/results/`, so they run in seconds; each has
a `RUN_EXPERIMENT` flag to rerun its Monte Carlo instead. To regenerate the tables themselves, see
[Reproducing the results](paper.md#reproducing-the-results).

## Base Tutorials

Two self-contained notebooks run the method on the scalar ODE $\dot u = \lambda u$ with the
package's own building blocks (`WeightedWeakPDELibrary`, `weak_system`, `BICEnsembleSTLSQ`):

- [Tutorial 1](notebooks/base/part1.ipynb): multi-fidelity weighting, Part I in miniature. One HF
  and ten LF trajectories; the six strategies of the paper side by side.
- [Tutorial 2](notebooks/base/part2.ipynb): heteroscedastic weighting, Part II in miniature. One
  trajectory with noise growing in time; the four weightings side by side.

Each takes under two minutes and is seeded, so it reproduces its numbers exactly.

## Case studies

| Benchmark | Part I | Part II | Part III |
| --- | --- | --- | --- |
| Lorenz | [notebook](notebooks/lorenz/part1.ipynb) | [notebook](notebooks/lorenz/part2.ipynb) | |
| Hopf | [notebook](notebooks/hopf/part1.ipynb) | [notebook](notebooks/hopf/part2.ipynb) | |
| Damped pendulum | [notebook](notebooks/pendulum/part1.ipynb) | [notebook](notebooks/pendulum/part2.ipynb) | |
| Burgers | [notebook](notebooks/burgers/part1.ipynb) | [notebook](notebooks/burgers/part2.ipynb) | |
| Isothermal compressible flow | [notebook](notebooks/isothermal_flow/part1.ipynb) | [notebook](notebooks/isothermal_flow/part2.ipynb) | |
| Vorticity flow | `examples/vorticity/main1.py` | `examples/vorticity/main2.py` | |
| Double pendulum | | | [notebook](notebooks/double_pendulum/part3.ipynb) |

See [Examples](examples.md) for what each notebook shows.

## Automation via GitHub Actions

- `.github/workflows/tests.yml` runs the test suite on every push and pull request.
- `.github/workflows/docs.yml` builds this site in strict mode and checks its structure.
- `.github/workflows/mkdocs-deploy.yml` publishes the site to GitHub Pages on pushes to `main`.

To preview the site locally:

```bash
pip install -e ".[dev]"
mkdocs serve        # http://127.0.0.1:8000/
```
