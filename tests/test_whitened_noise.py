"""The whitener turns the propagated measurement noise into white noise.

With noise of variance sigma^2(t) added to the data, the right-hand side of the
weak system changes by V eps, whose covariance the library models as
V D_sigma V^T. Whitening by that covariance must leave unit variance and no
correlation between test functions; the diagonal whitener must leave unit
variance and the correlations of overlapping supports.
"""

import numpy as np
import pysindy as ps
import pytest

from mfsindy.weighted_weak_pde_library import WeightedWeakPDELibrary

DRAWS = 4000


def _data():
    t = np.linspace(0.0, 2.0, 401)
    x = np.column_stack([np.sin(2 * t) + 0.1 * t, np.cos(3 * t)])
    variance = (0.01 + 0.05 * np.abs(x[:, 0])) ** 2  # varies along the trajectory
    return t, x, variance


def _library(t, x, variance, mode):
    np.random.seed(0)  # the test-function centres are drawn with the legacy generator
    lib = WeightedWeakPDELibrary(
        function_library=ps.PolynomialLibrary(degree=2, include_bias=False),
        derivative_order=1, spatiotemporal_grid=t[:, None], is_uniform=True,
        include_bias=False, K=40, H_xt=0.2, p=2,
        spatiotemporal_weights=variance, whitener_mode=mode,
    )
    lib.fit([x])
    return lib


def _empirical_covariance(lib, x, variance):
    """Covariance over noise draws of the whitened right-hand side, per component."""
    rng = np.random.default_rng(1)
    clean = np.asarray(lib.convert_u_dot_integral(x))
    sd = np.sqrt(variance)[:, None]
    deltas = np.stack([
        np.asarray(lib.convert_u_dot_integral(x + sd * rng.standard_normal(x.shape))) - clean
        for _ in range(DRAWS)
    ])  # (draws, K, d)
    return [deltas[:, :, r].T @ deltas[:, :, r] / DRAWS for r in range(x.shape[1])]


@pytest.fixture(scope="module")
def covariances():
    t, x, variance = _data()
    return {
        mode: _empirical_covariance(_library(t, x, variance, mode), x, variance)
        for mode in ("full", "diag")
    }


def _correlation(C):
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def test_full_whitening_gives_identity_covariance(covariances):
    for C in covariances["full"]:
        K = C.shape[0]
        # With 4000 draws an entry of the sample covariance has a standard error of about 0.02.
        np.testing.assert_allclose(np.diag(C), 1.0, atol=0.1)
        assert np.abs(C - np.diag(np.diag(C))).max() < 0.1
        assert np.linalg.norm(C - np.eye(K)) / np.sqrt(K) < 0.15


def test_diagonal_whitening_keeps_the_correlations(covariances):
    for C in covariances["diag"]:
        K = C.shape[0]
        np.testing.assert_allclose(np.diag(C), 1.0, atol=0.1)
        # Overlapping supports stay strongly correlated: only the full whitener removes them.
        assert np.abs(_correlation(C) - np.eye(K)).max() > 0.5
