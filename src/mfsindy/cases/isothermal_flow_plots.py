# plot_utils.py
"""
Plotting helpers for the isothermal-flow notebooks (data and noise previews).
"""

import matplotlib.pyplot as plt
import numpy as np

# Consistent colour scheme for Lorenz MF plots
COLORS_MODELS = {
    "HF":   "tab:blue",
    "LF":   "tab:orange",
    "MF":   "tab:green",
    "VHF": "tab:cyan",
    "VLF": "tab:olive",
    "PMF": "tab:purple",
    "VMF": "tab:brown",
    "MF_w": "tab:red",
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

def plot_multifidelity_trajectories(grid, U_hf, U_lf, U_ref):

    k_mid = 0  # fixed time index

    u_hf  = U_hf[:, :, k_mid, 2]   # (Nx, Ny)
    u_lf  = U_lf[:, :, k_mid, 2]   # (Nx, Ny)
    u_ref = U_ref[:,     :, k_mid, 2]    # (Nx, Ny)

    x = grid[:, :, k_mid, 0]   # (Nx, Ny)
    y = grid[:, :, k_mid, 1]   # (Nx, Ny)

    fig = plt.figure(figsize=(5, 3.5), dpi=150)
    ax = fig.add_subplot(111, projection="3d")

    ax.plot_surface(
        x, y, u_lf,
        color="tab:red",
        alpha=0.25,
        linewidth=0,
        antialiased=True,
        shade=False,
    )

    ax.plot_surface(
        x, y, u_hf,
        color="tab:blue",
        alpha=0.45,
        linewidth=0,
        antialiased=True,
        shade=False,
    )

    ax.plot(
        x[:, 0],
        y[:, 0],
        u_ref[:, 0],
        color="black",
        linewidth=1.0,
    )

    # Remove ticks / axes for table-friendly panel
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])

    ax.set_axis_off()
    ax.grid(False)
    plt.tight_layout(pad=0.05)
    plt.show()


def plot_residuals(grid, x_true, x_noisy, time_indices=None, component=2):
    """Plot isothermal-flow residual magnitude at the selected time instant."""
    G = np.asarray(grid)
    U = np.asarray(x_true)
    U_noisy = np.asarray(x_noisy)
    eps = np.abs(U_noisy[..., component] - U[..., component])
    n_t = eps.shape[2]
    if time_indices is None:
        time_indices = [1]
    k_idx = min(max(int(time_indices[0]), 0), n_t - 1)

    fig = plt.figure(figsize=(5, 3.5), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    X = G[:, :, k_idx, 0]
    Y = G[:, :, k_idx, 1]
    ax.plot_surface(
        X,
        Y,
        eps[:, :, k_idx],
        color="#b32425",
        alpha=0.9,
        linewidth=0,
        antialiased=True,
        shade=False,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_axis_off()
    ax.grid(False)
    plt.tight_layout()
    plt.show()


def plot_observation_windows(flow, L, windows, *, n_hf: int = 0, component: int = 2,
                             save_path=None):
    """The flow a run solves, at t = 0, and the windows that observe it.

    ``flow`` is (N, N, Nt, 3) on the box [0, L]^2; ``windows`` the index of each
    window, as ns_observation_windows returns them. Each window spans the whole
    time interval. The first ``n_hf`` are drawn as HF (red), the rest as LF
    (white); a window that wraps round the period is drawn in pieces.
    """
    import os

    from matplotlib.patches import Rectangle

    U = np.asarray(flow)
    N = U.shape[0]
    dx = L / N
    fig, ax = plt.subplots(figsize=(3.6, 3.2), dpi=150)
    image = ax.imshow(U[:, :, 0, component].T, origin="lower", extent=[0, L, 0, L],
                      cmap="Purples" if component == 2 else "RdBu_r", interpolation="nearest")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03,
                 label=[r"$u_0$", r"$v_0$", r"$\rho_0$"][component])

    def pieces(index):
        index = np.ravel(index)
        return np.split(index, np.flatnonzero(np.diff(index) != 1) + 1)

    for k, (ix, iy) in enumerate(windows):
        hf = k < n_hf
        for px in pieces(ix):
            for py in pieces(iy):
                ax.add_patch(Rectangle((px[0] * dx, py[0] * dx), px.size * dx, py.size * dx, fill=False,
                                       edgecolor="#c0392b" if hf else "white",
                                       linewidth=2.0 if hf else 1.0, zorder=3 if hf else 2))
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    plt.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.show()
