"""Paired significance tests between strategies, run by run: ``results/paired_tests.csv``.

Every Monte Carlo run fits all strategies to the same data, so strategies can be
compared run by run rather than through their medians alone. For each case, part
and pair of strategies (A against B):

- L1 error: the median over runs of the ratio A / B (below 1: A is better), the
  share of runs in which A has the lower error, and the two-sided Wilcoxon
  signed-rank p-value of the paired difference;
- exact support (L0 = 0): the exact-support rate of each strategy, the number of
  runs only A or only B recovers, and the two-sided exact McNemar p-value
  (binomial test on those discordant runs; 1 when there are none).

The pairs follow the ablation of the paper: Part I adds the variance weighting
(VMF against MF), then the test-function correlations (WMF against VMF), and
compares the full weighting with the unit-variance one (WMF against PMF) and with
HF alone; Part II steps through None -> Unit -> Diag -> Full, plus Full against
None and Diag against None.

Reads only the error tables the Monte Carlo writes; rerun after any of them
changes (e.g. the isothermal Part I rerun).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "paired_tests.csv"

#: (case directory, error-table prefix, display name)
CASES = (
    ("lorenz", "lorenz", "Lorenz"),
    ("hopf", "hopf", "Hopf"),
    ("pendulum", "pendulum", "Pendulum"),
    ("burgers", "burgers", "Burgers"),
    ("isothermal_flow", "navierstokes", "Isothermal flow"),
    ("vorticity", "vorticity", "Vorticity flow"),
)

#: (A, B) pairs per part, with the names the error tables use.
PAIRS = {
    1: (("VMF", "MF"), ("MF_w", "VMF"), ("MF_w", "PMF"), ("MF_w", "HF")),
    2: (("Ones GLS", "No weighting"), ("Variance diag", "Ones GLS"),
        ("Variance GLS", "Variance diag"), ("Variance diag", "No weighting"),
        ("Variance GLS", "No weighting")),
}
NAMES = {"MF_w": "WMF", "No weighting": "None", "Ones GLS": "Unit",
         "Variance diag": "Diag", "Variance GLS": "Full"}


def load(case: str, prefix: str, part: int) -> pd.DataFrame | None:
    path = ROOT / "examples" / case / "results" / f"{prefix}_part{part}_errors.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    # Part I names its strategies "model" and its coefficient error "MAE".
    df = df.rename(columns={"method": "model"}).replace({"metric": {"MAE": "L1"}})
    return df.pivot_table(index="run", columns=["metric", "model"], values="value")


def compare(table: pd.DataFrame, a: str, b: str) -> dict:
    l1 = table["L1"][[a, b]].dropna()
    ea, eb = l1[a].to_numpy(), l1[b].to_numpy()
    exact = table["L0"][[a, b]].dropna() == 0
    only_a = int((exact[a] & ~exact[b]).sum())
    only_b = int((~exact[a] & exact[b]).sum())
    discordant = only_a + only_b
    return {
        "n_runs": len(l1),
        "L1_median_A": float(np.median(ea)),
        "L1_median_B": float(np.median(eb)),
        "L1_median_ratio": float(np.median(ea / eb)),
        "A_wins": float(np.mean(ea < eb)),
        "p_wilcoxon": float(wilcoxon(ea, eb).pvalue) if np.any(ea != eb) else 1.0,
        "exact_A": float(exact[a].mean()),
        "exact_B": float(exact[b].mean()),
        "exact_only_A": only_a,
        "exact_only_B": only_b,
        "p_mcnemar": float(binomtest(only_a, discordant).pvalue) if discordant else 1.0,
    }


def main() -> None:
    rows = []
    for case, prefix, label in CASES:
        for part, pairs in PAIRS.items():
            table = load(case, prefix, part)
            if table is None:
                print(f"skipped {label} part {part}: no error table")
                continue
            for a, b in pairs:
                rows.append({"case": label, "part": part,
                             "A": NAMES.get(a, a), "B": NAMES.get(b, b), **compare(table, a, b)})
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}")
    with pd.option_context("display.width", 200, "display.max_rows", None):
        print(out[["case", "part", "A", "B", "L1_median_ratio", "A_wins", "p_wilcoxon",
                   "exact_A", "exact_B", "p_mcnemar"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
