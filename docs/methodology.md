# Methodology

This page summarises the method as the code implements it. The paper gives the derivations; the
[Paper ↔ code](paper.md) page points to the functions named here.

![MF-SINDy methodology schematic](assets/images/method.png)

## The weak system and its noise

Weak SINDy multiplies the governing equation $\dot u = \Phi(u)\xi$ by $K$ compactly supported test
functions $\phi_k$ and integrates by parts, which moves the time derivative onto the test function:

$$
\underbrace{-\int \dot\phi_k\, u}_{b_k} = \underbrace{\int \phi_k\, \Phi(u)}_{\Theta_k}\, \xi ,
\qquad k = 1, \dots, K .
$$

On a grid, $b = -\dot V u$ and $\Theta = V \Phi(u)$, where row $k$ of $V$ ($\dot V$) holds the
quadrature weights of $\phi_k$ ($\dot\phi_k$). Additive noise $\varepsilon$ with pointwise
variances $D_\sigma = \mathrm{diag}(\sigma_i^2)$ enters the residual $b - \Theta\xi$ through two
terms: $\dot V \varepsilon$, from the data in $b$, and $V \nabla\Phi\, \varepsilon$, from the data
in the library. To first order the covariance model keeps the first,

$$
\Sigma = \mathrm{Cov}[b] \approx \dot V D_\sigma \dot V^\top ,
$$

which is dense because neighbouring test functions overlap, and has unequal diagonal entries when
the noise varies.

## Whitening: GLS in weak space

`WeightedWeakPDELibrary` builds $\Sigma$ from a variance field on the sample grid and replaces
$(\Theta, b)$ by $(W\Theta, Wb)$ with $W = L^{-1}$, $LL^\top = \Sigma$ (`whitener_mode="full"`), or
by the inverse square root of its diagonal (`whitener_mode="diag"`). Sparse regression on the
whitened system is generalised least squares. Several trajectories are whitened block by block,
each with its own variance field, and stacked. When the noise differs by state component, each
equation is whitened by its own factor.

The two parts of the paper are two uses of the same library:

- **Part I**, trajectory-wise constant noise: $\Sigma_k = \sigma_k^2 \dot V\dot V^\top$ for
  trajectory $k$. The weighting adapts to fidelity through $\sigma_k$ and to the overlap of the
  test functions through $\dot V \dot V^\top$. The strategies PMF (correlations only) and VMF
  (noise levels only) separate the two contributions.
- **Part II**, noise varying along the trajectory: $\Sigma = \dot V D_\sigma \dot V^\top$ with
  $D_\sigma$ varying in time (and space). The weightings Unit, Diag and Full separate the same two
  contributions.

## Validity of the covariance model

The neglected term $V\nabla\Phi\,\varepsilon$ is small against the retained one when the support
is short next to the dynamics. The code measures it per test function as

$$
\kappa_k = \frac{\lVert \sigma \,\phi_k\, |\nabla F| \rVert_2^2}{\lVert \sigma\, \dot\phi_k \rVert_2^2},
$$

evaluated at the true vector field $F$ (`weak_validity_ratio`; for PDEs
`pde_weak_validity_ratio`, where the derivative is spatial and the ratio is made dimensionless).
$\kappa$ describes the candidate supports and chooses nothing: the support is chosen from the data
alone, as below.

## The estimator and its selection protocol

Every strategy and weighting goes through the same procedure on its own (whitened, where weighted)
weak system, with no validation data and no true coefficients (`mfsindy.experiments.selection`):

1. **Bagging.** 100 bags of the weak equations, drawn with replacement; each bag is fitted by
   sequentially thresholded ridge regression (STLSQ, ridge $10^{-12}$). The reported model is the
   median over bags.
2. **Threshold by BIC.** Each bag is fitted at 20 thresholds, log-spaced from $10^{-3}$ to $1$ times
   the largest least-squares coefficient of the equation. The median model at each threshold is
   scored on the full system by $\mathrm{BIC} = N \log(\mathrm{RSS}/N) + k \log N$, and each
   equation keeps the threshold that minimises it.
3. **Support by spread.** The whole fit is repeated at every candidate support (for the ODEs,
   $T/100$ to $T/5$; the number of test functions follows the support so that every point is
   covered twice on average). Each strategy keeps the support at which its bagged least-squares
   coefficients, before thresholding, agree most: the median interquartile range of the bags,
   relative to the largest coefficient of the equation. A support is admissible only if its weak
   system has at least two rows per library term.

In Part III the library is polynomial and BIC also chooses its degree (1 to 5) per equation,
together with the threshold.

## Noise variances estimated from data

When the noise variance is not known, `estimate_noise_variance` estimates it from each observed
series alone: the residual from a cubic Savitzky-Golay smoother (11 samples) is mostly noise, and
its moving mean square (21 samples), divided by the fraction of white noise the smoother leaves in
the residual, estimates the pointwise variance. The three numbers are fixed, not tuned to any case.
Part III compares WMF with true and with estimated variances.
