"""Gibbs and random-walk Metropolis samplers in NumPy for the normal model with unknown mean and variance.

Every sampler returns an array of shape (n_draws, 2) with columns (mu, sigma2).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .conjugate import NIG, update


def _inv_gamma(rng: np.random.Generator, shape: float, scale: float) -> float:
    return scale / rng.gamma(shape)


def gibbs_conjugate(y, prior: NIG, n_draws: int, rng: np.random.Generator, init=(0.0, 1.0)) -> np.ndarray:
    """Gibbs sampler for the conjugate model. Full conditionals:
    mu | sigma2, y ~ Normal(mu_n, sigma2 / kappa_n)
    sigma2 | mu, y ~ InvGamma(a_n + 1/2, b_n + kappa_n (mu - mu_n)^2 / 2)
    """
    post = update(prior, y)
    out = np.empty((n_draws, 2))
    mu, s2 = init
    for i in range(n_draws):
        mu = rng.normal(post.mu, np.sqrt(s2 / post.kappa))
        s2 = _inv_gamma(rng, post.a + 0.5, post.b + post.kappa * (mu - post.mu) ** 2 / 2)
        out[i] = mu, s2
    return out


def gibbs_semiconjugate(y, mu0: float, tau0: float, a0: float, b0: float, n_draws: int,
                        rng: np.random.Generator, init=(0.0, 1.0)) -> np.ndarray:
    """Gibbs sampler with independent priors mu ~ Normal(mu0, tau0^2), sigma2 ~ InvGamma(a0, b0). Full conditionals:
    mu | sigma2, y ~ Normal(m, v),  v = 1 / (1/tau0^2 + n/sigma2),  m = v (mu0/tau0^2 + n ybar/sigma2)
    sigma2 | mu, y ~ InvGamma(a0 + n/2, b0 + sum (y_i - mu)^2 / 2)
    """
    y = np.asarray(y, dtype=float)
    n, ybar = y.size, y.mean()
    ss = np.sum((y - ybar) ** 2)
    out = np.empty((n_draws, 2))
    mu, s2 = init
    for i in range(n_draws):
        v = 1.0 / (1.0 / tau0**2 + n / s2)
        mu = rng.normal(v * (mu0 / tau0**2 + n * ybar / s2), np.sqrt(v))
        s2 = _inv_gamma(rng, a0 + n / 2, b0 + (ss + n * (ybar - mu) ** 2) / 2)
        out[i] = mu, s2
    return out


def semiconjugate_log_post(y, mu0: float, tau0: float, a0: float, b0: float) -> Callable[[np.ndarray], float]:
    """Unnormalised log posterior in (mu, log sigma2), Jacobian included."""
    y = np.asarray(y, dtype=float)
    n, ybar = y.size, y.mean()
    ss = np.sum((y - ybar) ** 2)

    def log_post(theta: np.ndarray) -> float:
        mu, t = theta
        s2 = np.exp(t)
        log_prior = -0.5 * ((mu - mu0) / tau0) ** 2 - (a0 + 1) * t - b0 / s2
        log_lik = -0.5 * n * t - (ss + n * (ybar - mu) ** 2) / (2 * s2)
        return log_prior + log_lik + t

    return log_post


def random_walk_metropolis(log_post: Callable[[np.ndarray], float], init, step, n_draws: int,
                           rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Gaussian random-walk Metropolis. step is a vector of proposal standard deviations.
    Returns the draws (n_draws, dim) and the acceptance rate."""
    theta = np.asarray(init, dtype=float)
    step = np.asarray(step, dtype=float)
    current = log_post(theta)
    out = np.empty((n_draws, theta.size))
    accepted = 0
    noise = rng.normal(size=(n_draws, theta.size)) * step
    log_u = np.log(rng.uniform(size=n_draws))
    for i in range(n_draws):
        proposal = theta + noise[i]
        cand = log_post(proposal)
        if log_u[i] < cand - current:
            theta, current = proposal, cand
            accepted += 1
        out[i] = theta
    return out, accepted / n_draws


def run_chains(sampler: Callable[[np.random.Generator], np.ndarray], n_chains: int, seed: int) -> np.ndarray:
    """Run independent chains with seeds spawned from one parent seed. Returns (chains, draws, dim)."""
    children = np.random.SeedSequence(seed).spawn(n_chains)
    return np.stack([sampler(np.random.default_rng(s)) for s in children])
