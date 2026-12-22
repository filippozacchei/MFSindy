# plot_utils.py
"""
Plotting helpers for the Lorenz notebooks (data and noise previews).
"""

import numpy as np
import matplotlib.pyplot as plt

COLORS_MODELS = {
    "HF":   "tab:blue",
    "LF":   "tab:orange",
    "MF":   "tab:green",
    "VHF": "tab:cyan",
    "VLF": "tab:olive",
    "PMF": "tab:purple",
    "VMF": "tab:brown",
    "MF_w": "tab:red",
    "HF_2": "black",
    "LF_2": "tab:blue",
}


def set_dark_theme(rc=None):
    """Apply a dark theme suitable for Lorenz 3D plots."""
    base = {
        "figure.facecolor": "black",
        "axes.facecolor": "black",
        "axes.edgecolor": "white",
        "axes.labelcolor": "white",
        "xtick.color": "white",
        "ytick.color": "white",
        "font.size": 12,
    }
    if rc is not None:
        base.update(rc)
    plt.rcParams.update(base)


def plot_multifidelity_trajectories(X_hf, X_lf, X_clean):
    fig = plt.figure(figsize=(5, 5), dpi=160)
    ax = fig.add_subplot(111, projection="3d")

    for traj in X_lf[: min(15, len(X_lf))]:
        ax.plot(
            traj[:, 0],
            traj[:, 1],
            traj[:, 2],
            ".",
            alpha=0.5,
            color="tab:red",
            markersize=1.4,
        )
    for traj in X_hf[: min(5, len(X_hf))]:
        ax.plot(
            traj[:, 0],
            traj[:, 1],
            traj[:, 2],
            ".",
            alpha=0.5,
            color="tab:blue",
            markersize=1.8,
        )
    ax.plot(
        X_clean[0][:, 0],
        X_clean[0][:, 1],
        X_clean[0][:, 2],
        color="black",
        linewidth=0.4,
        alpha=0.25,
    )
    ax.grid(False)
    ax.set_axis_off()
    plt.show()

def plot_trajectories_additive_noise(x_true, cfg):
    """Plot a clean Lorenz trajectory with noisy samples drawn from cfg's noise law.

    The noise comes from lorenz_noise_variance, the function the Monte Carlo
    uses, so the picture cannot drift from the experiment it illustrates.
    """
    from mfsindy.cases.lorenz import lorenz_noise_variance

    std = np.sqrt(lorenz_noise_variance(np.asarray(x_true), cfg))   # per component
    noise = std * np.random.randn(*x_true.shape)

    x_noisy = x_true + noise

    fig = plt.figure(figsize=(5, 5), dpi=160)
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        x_noisy[:, 0],
        x_noisy[:, 1],
        x_noisy[:, 2],
        s=0.1,
        color=COLORS_MODELS["LF_2"],
        alpha=0.4
    )
        
    ax.plot(
        x_true[:, 0],
        x_true[:, 1],
        x_true[:, 2],
        "-",
        color=COLORS_MODELS["HF_2"],
    )

    ax.legend()
    ax.set_axis_off()
    plt.show()
    return x_noisy

def plot_residuals(x_true, x_noisy):
    x_clean = x_true[:, 0]
    x_noisy = x_noisy[:, 0]

    eps_x = np.abs(x_noisy - x_clean)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 24,
    })

    steelred = "#b32425"   # same color style as theta residual plot

    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)

    ax.plot(
        eps_x,
        lw=0.9,
        color=steelred,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", width=1.0, length=4)
    ax.grid(False)

    plt.tight_layout()
    plt.show()
    