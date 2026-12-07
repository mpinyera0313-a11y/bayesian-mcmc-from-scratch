import numpy as np
import pytest
from scipy import stats

from bayes_mcmc import conjugate as c
from bayes_mcmc import diagnostics as d
from bayes_mcmc import samplers as s

Y = np.array([1.2, 0.4, 2.1, 1.7, 0.9, 1.5, 2.6, 1.1])
PRIOR = c.NIG(mu=1.0, kappa=1.0, a=2.0, b=1.0)


def test_no_data_returns_prior():
    assert c.update(PRIOR, np.array([])) == PRIOR


def test_sequential_update_equals_batch():
    one = c.update(c.update(PRIOR, Y[:3]), Y[3:])
    both = c.update(PRIOR, Y)
    assert one.mu == pytest.approx(both.mu) and one.b == pytest.approx(both.b)
    assert one.kappa == both.kappa and one.a == both.a


def test_posterior_mean_is_shrinkage():
    post = c.update(PRIOR, Y)
    w = c.shrinkage_weight(PRIOR, Y.size)
    assert post.mu == pytest.approx(w * PRIOR.mu + (1 - w) * Y.mean())


def test_closed_forms_match_quadrature():
    post = c.update(PRIOR, Y)
    mu = np.linspace(post.mu - 1, post.mu + 1, 5)
    assert np.max(np.abs(c.numeric_marginal_mu(mu, Y, PRIOR) - c.marginal_mu(post).pdf(mu))) < 1e-10
    y_new = np.array([0.0, 1.5, 3.0])
    assert np.max(np.abs(c.numeric_predictive(y_new, Y, PRIOR) - c.predictive(post).pdf(y_new))) < 1e-10


def test_gibbs_recovers_closed_form():
    post = c.update(PRIOR, Y)
    draws = s.gibbs_conjugate(Y, PRIOR, 40_000, np.random.default_rng(0), init=(Y.mean(), Y.var()))
    mu = draws[1000:, 0]
    exact = c.marginal_mu(post)
    assert abs(mu.mean() - exact.mean()) < 5 * d.mcse_mean(mu)
    assert stats.kstest(mu[::10], exact.cdf).pvalue > 0.001


def test_rwm_matches_gibbs_on_semiconjugate_model():
    args = (Y, 1.0, 1.0, 2.0, 1.0)
    gibbs = s.gibbs_semiconjugate(*args, 40_000, np.random.default_rng(1), init=(1.0, 1.0))
    log_post = s.semiconjugate_log_post(*args)
    rwm, rate = s.random_walk_metropolis(log_post, (1.0, 0.0), (0.4, 0.6), 80_000, np.random.default_rng(2))
    assert 0.2 < rate < 0.6
    g_mu, r_mu = gibbs[1000:, 0], rwm[2000:, 0]
    assert abs(g_mu.mean() - r_mu.mean()) < 5 * np.hypot(d.mcse_mean(g_mu), d.mcse_mean(r_mu))


def test_grid_moments_match_closed_form():
    post = c.update(PRIOR, Y)
    mu_grid = np.linspace(post.mu - 6, post.mu + 6, 801)
    t_grid = np.linspace(-8, 6, 801)
    got = c.grid_moments(lambda th: c.log_joint(th[0], np.exp(th[1]), Y, PRIOR) + th[1], mu_grid, t_grid)
    assert got["mu_mean"] == pytest.approx(c.marginal_mu(post).mean(), rel=1e-8)
    assert got["mu_sd"] == pytest.approx(c.marginal_mu(post).std(), rel=1e-6)
    assert got["sigma2_mean"] == pytest.approx(c.marginal_sigma2(post).mean(), rel=1e-6)
    assert got["sigma2_sd"] == pytest.approx(c.marginal_sigma2(post).std(), rel=1e-4)
