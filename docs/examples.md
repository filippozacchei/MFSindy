# Examples & Notebooks

Every case lives in `examples/<case>/` with one script per part of the paper and a notebook that
displays its results:

- `main1.py`, `main2.py` (`main3.py` for the double pendulum): the pipeline as a script. Running it
  regenerates the case's result table in `examples/<case>/results/`.
- `part1.ipynb`, `part2.ipynb` (`part3.ipynb`): import the same functions from the script, so the
  notebook and the experiment cannot drift apart. By default they read the committed tables
  (`RUN_EXPERIMENT = False`) and run in seconds.

## What each case notebook shows

1. The governing equations and one run's data (HF and LF, or the noise along the trajectory).
2. The weak design at every candidate support: the number of test functions and $\kappa$.
3. The Monte Carlo errors: the coefficient error and the support error of every strategy, as
   medians with quartiles and as bubble histograms.
4. The paired comparison against the proposed weighting (median error ratio, share of runs won,
   Wilcoxon p-value).
5. How the last run selected its support and thresholds: the spread at every support, the BIC
   path, the bagged coefficients, and the coefficients across all runs.

| Case | Part I | Part II |
| --- | --- | --- |
| Lorenz | `examples/lorenz/part1.ipynb` | `examples/lorenz/part2.ipynb` |
| Hopf | `examples/hopf/part1.ipynb` | `examples/hopf/part2.ipynb` |
| Damped pendulum | `examples/pendulum/part1.ipynb` | `examples/pendulum/part2.ipynb` |
| Burgers | `examples/burgers/part1.ipynb` | `examples/burgers/part2.ipynb` |
| Isothermal compressible flow | `examples/isothermal_flow/part1.ipynb` | `examples/isothermal_flow/part2.ipynb` |
| Vorticity flow | `examples/vorticity/main1.py` (script only) | `examples/vorticity/main2.py` (script only) |

The Part III notebook, `examples/double_pendulum/part3.ipynb`, reproduces the forecasting table of
the paper, the run-by-run comparison, the LF noise-level study with true and estimated variances,
and the Part III figures.

## Tutorials

`examples/base/part1.ipynb` and `examples/base/part2.ipynb` run Parts I and II on a scalar linear
ODE with the package's building blocks, in a few cells each. They are the shortest way to read the
method in code.

## Run in Binder

| Notebook | Link |
| --- | --- |
| Tutorial 1 | [Open in Binder](https://mybinder.org/v2/gh/filippozacchei/MFSindy/main?urlpath=lab/tree/examples/base/part1.ipynb) |
| Tutorial 2 | [Open in Binder](https://mybinder.org/v2/gh/filippozacchei/MFSindy/main?urlpath=lab/tree/examples/base/part2.ipynb) |
| Lorenz, Part I | [Open in Binder](https://mybinder.org/v2/gh/filippozacchei/MFSindy/main?urlpath=lab/tree/examples/lorenz/part1.ipynb) |
| Lorenz, Part II | [Open in Binder](https://mybinder.org/v2/gh/filippozacchei/MFSindy/main?urlpath=lab/tree/examples/lorenz/part2.ipynb) |
| Hopf, Part I | [Open in Binder](https://mybinder.org/v2/gh/filippozacchei/MFSindy/main?urlpath=lab/tree/examples/hopf/part1.ipynb) |
| Hopf, Part II | [Open in Binder](https://mybinder.org/v2/gh/filippozacchei/MFSindy/main?urlpath=lab/tree/examples/hopf/part2.ipynb) |
| Pendulum, Part I | [Open in Binder](https://mybinder.org/v2/gh/filippozacchei/MFSindy/main?urlpath=lab/tree/examples/pendulum/part1.ipynb) |
| Pendulum, Part II | [Open in Binder](https://mybinder.org/v2/gh/filippozacchei/MFSindy/main?urlpath=lab/tree/examples/pendulum/part2.ipynb) |
| Burgers, Part I | [Open in Binder](https://mybinder.org/v2/gh/filippozacchei/MFSindy/main?urlpath=lab/tree/examples/burgers/part1.ipynb) |
| Burgers, Part II | [Open in Binder](https://mybinder.org/v2/gh/filippozacchei/MFSindy/main?urlpath=lab/tree/examples/burgers/part2.ipynb) |
| Isothermal flow, Part I | [Open in Binder](https://mybinder.org/v2/gh/filippozacchei/MFSindy/main?urlpath=lab/tree/examples/isothermal_flow/part1.ipynb) |
| Isothermal flow, Part II | [Open in Binder](https://mybinder.org/v2/gh/filippozacchei/MFSindy/main?urlpath=lab/tree/examples/isothermal_flow/part2.ipynb) |
| Double pendulum, Part III | [Open in Binder](https://mybinder.org/v2/gh/filippozacchei/MFSindy/main?urlpath=lab/tree/examples/double_pendulum/part3.ipynb) |
