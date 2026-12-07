"""Normal data with unknown mean and variance under a conjugate normal-inverse-gamma prior.

Model:  sigma2 ~ InvGamma(a0, b0),  mu | sigma2 ~ Normal(mu0, sigma2 / kappa0),  y_i | mu, sigma2 ~ Normal(mu, sigma2).

Closed forms (derived in notebooks/01_conjugate_normal.ipynb):
    kappa_n = kappa0 + n
    mu_n    = (kappa0 * mu0 + n * ybar) / kappa_n            = w * mu0 + (1 - w) * ybar,  w = kappa0 / kappa_n
    a_n     = a0 + n / 2
    b_n     = b0 + S / 2 + kappa0 * n * (ybar - mu0)^2 / (2 * kappa_n),   S = sum (y_i - ybar)^2
    mu | y          ~ Student-t(2 a_n, mu_n, sqrt(b_n / (a_n kappa_n)))
    sigma2 | y      ~ InvGamma(a_n, b_n)
    y_new | y       ~ Student-t(2 a_n, mu_n, sqrt(b_n (kappa_n + 1) / (a_n kappa_n)))
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate, special, stats

_LOG_2PI = float(np.log(2 * np.pi))
_LGAMMA = special.gammaln


@dataclass(frozen=True)
class NIG:
    mu: float
    kappa: float
    a: float
    b: float


def update(prior: NIG, y: np.ndarray) -> NIG:
    y = np.asarray(y, dtype=float)
    n = y.size
    if n == 0:
        return prior
    ybar = y.mean()
    s = np.sum((y - ybar) ** 2)
    kappa_n = prior.kappa + n
    mu_n = (prior.kappa * prior.mu + n * ybar) / kappa_n
    a_n = prior.a + n / 2
    b_n = prior.b + s / 2 + prior.kappa * n * (ybar - prior.mu) ** 2 / (2 * kappa_n)
    return NIG(mu_n, kappa_n, a_n, b_n)


def shrinkage_weight(prior: NIG, n: int) -> float:
    """Weight on the prior mean in the posterior mean of mu."""
    return prior.kappa / (prior.kappa + n)


def marginal_mu(post: NIG):
    return stats.t(df=2 * post.a, loc=post.mu, scale=np.sqrt(post.b / (post.a * post.kappa)))


def marginal_sigma2(post: NIG):
    return stats.invgamma(post.a, scale=post.b)


def predictive(post: NIG):
    return stats.t(df=2 * post.a, loc=post.mu, scale=np.sqrt(post.b * (post.kappa + 1) / (post.a * post.kappa)))


def log_joint(mu, sigma2, y: np.ndarray, prior: NIG):
    """Log prior plus log likelihood, unnormalised, at (mu, sigma2). Broadcasts over mu and sigma2."""
    y = np.asarray(y, dtype=float)
    n = y.size
    log_s2 = np.log(sigma2)
    log_ig = prior.a * np.log(prior.b) - _LGAMMA(prior.a) - (prior.a + 1) * log_s2 - prior.b / sigma2
    log_norm = -0.5 * (_LOG_2PI + log_s2 - np.log(prior.kappa)) - prior.kappa * (mu - prior.mu) ** 2 / (2 * sigma2)
    sq = n * (mu - y.mean()) ** 2 + np.sum((y - y.mean()) ** 2)
    return log_ig + log_norm - 0.5 * n * (_LOG_2PI + log_s2) - sq / (2 * sigma2)


# Brute-force checks: no closed form used below, only the unnormalised joint density.

def _quad(f, lo, hi):
    value, _ = integrate.quad(f, lo, hi, epsabs=0.0, epsrel=1e-13, limit=500)
    return value


class _Window:
    """Integration limits around the posterior: mu_n +/- 60 t-scales, log sigma2 mode +/- 15."""

    def __init__(self, y: np.ndarray, prior: NIG):
        post = update(prior, y)
        scale = np.sqrt(post.b / (post.a * post.kappa))
        self.mu = (post.mu - 60 * scale, post.mu + 60 * scale)
        t_mode = np.log(post.b / (post.a + 1.5))
        self.t = (t_mode - 15.0, t_mode + 15.0)
        self.shift = float(log_joint(post.mu, np.exp(t_mode), y, prior) + t_mode)


def numeric_evidence(y: np.ndarray, prior: NIG, w: _Window) -> float:
    """exp(-shift) * p(y) by adaptive quadrature over mu and log sigma2."""
    def inner(mu):
        return _quad(lambda t: np.exp(log_joint(mu, np.exp(t), y, prior) + t - w.shift), *w.t)
    return _quad(inner, *w.mu)


def numeric_marginal_mu(mu_values: np.ndarray, y: np.ndarray, prior: NIG) -> np.ndarray:
    """p(mu | y) at mu_values by adaptive quadrature of the joint over log sigma2, normalised numerically."""
    w = _Window(y, prior)
    z = numeric_evidence(y, prior, w)
    out = [_quad(lambda t: np.exp(log_joint(m, np.exp(t), y, prior) + t - w.shift), *w.t) for m in mu_values]
    return np.array(out) / z


def numeric_predictive(y_new: np.ndarray, y: np.ndarray, prior: NIG) -> np.ndarray:
    """p(y_new | y) = p(y, y_new) / p(y), both evidences by quadrature with the same integration window."""
    w = _Window(y, prior)
    z = numeric_evidence(y, prior, w)
    return np.array([numeric_evidence(np.append(y, v), prior, w) / z for v in y_new])


def grid_marginal_mu(mu_grid: np.ndarray, log_s2_grid: np.ndarray, y: np.ndarray, prior: NIG) -> np.ndarray:
    """p(mu | y) on a regular grid: evaluate the joint on (mu, log sigma2), sum out sigma2, normalise over mu."""
    m, t = np.meshgrid(mu_grid, log_s2_grid, indexing="ij")
    dens = np.exp(log_joint(m, np.exp(t), y, prior) + t - _Window(y, prior).shift)
    marg = integrate.simpson(dens, x=log_s2_grid, axis=1)
    return marg / integrate.simpson(marg, x=mu_grid)


def grid_moments(log_density, mu_grid: np.ndarray, log_s2_grid: np.ndarray) -> dict:
    """Posterior mean and sd of mu and sigma2 from an unnormalised log density in (mu, log sigma2), by Simpson's
    rule on a regular grid. log_density takes a pair (mu, log sigma2) of arrays and must include the Jacobian."""
    m, t = np.meshgrid(mu_grid, log_s2_grid, indexing="ij")
    log_d = log_density((m, t))
    dens = np.exp(log_d - log_d.max())

    def integral(f):
        return integrate.simpson(integrate.simpson(f * dens, x=log_s2_grid, axis=1), x=mu_grid)

    z = integral(1.0)
    s2 = np.exp(t)
    mu_mean, mu_sq = integral(m) / z, integral(m**2) / z
    s2_mean, s2_sq = integral(s2) / z, integral(s2**2) / z
    return {"mu_mean": float(mu_mean), "mu_sd": float(np.sqrt(mu_sq - mu_mean**2)),
            "sigma2_mean": float(s2_mean), "sigma2_sd": float(np.sqrt(s2_sq - s2_mean**2))}
