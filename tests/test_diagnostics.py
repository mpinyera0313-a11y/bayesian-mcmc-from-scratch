import arviz as az
import numpy as np
import pytest

from bayes_mcmc import diagnostics as d


def ar1_chains(phi: float, chains: int, draws: int, seed: int, offsets=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.empty((chains, draws))
    x[:, 0] = rng.normal(size=chains) / np.sqrt(1 - phi**2)
    eps = rng.normal(size=(chains, draws))
    for t in range(1, draws):
        x[:, t] = phi * x[:, t - 1] + eps[:, t]
    if offsets is not None:
        x += np.asarray(offsets)[:, None]
    return x


@pytest.mark.parametrize("phi", [0.0, 0.5, 0.9, 0.99])
@pytest.mark.parametrize("chains", [1, 4])
def test_ess_matches_arviz(phi, chains):
    x = ar1_chains(phi, chains, 4000, seed=1)
    assert d.ess(x) == pytest.approx(float(az.ess(x, method="mean")), rel=1e-10)
    assert d.ess_bulk(x) == pytest.approx(float(az.ess(x, method="bulk")), rel=1e-10)


def test_ess_close_to_theory_for_ar1():
    phi, chains, draws = 0.8, 4, 50_000
    x = ar1_chains(phi, chains, draws, seed=2)
    theory = chains * draws * (1 - phi) / (1 + phi)
    assert d.ess(x) == pytest.approx(theory, rel=0.05)


@pytest.mark.parametrize("offsets", [None, [0.0, 0.0, 0.5, 1.0]])
def test_rhat_matches_arviz(offsets):
    x = ar1_chains(0.7, 4, 2000, seed=3, offsets=offsets)
    assert d.split_rhat(x) == pytest.approx(float(az.rhat(x, method="split")), rel=1e-12)
    assert d.rank_rhat(x) == pytest.approx(float(az.rhat(x, method="rank")), rel=1e-12)


def test_rhat_flags_stuck_chains():
    x = ar1_chains(0.7, 4, 2000, seed=4, offsets=[0.0, 0.0, 0.0, 3.0])
    assert d.split_rhat(x) > 1.1
    assert d.split_rhat(ar1_chains(0.7, 4, 2000, seed=4)) < 1.01


@pytest.mark.parametrize("prob", [0.5, 0.9, 0.95])
def test_hpd_matches_arviz(prob):
    rng = np.random.default_rng(5)
    x = rng.gamma(2.0, size=20_001)
    lo, hi = d.hpd(x, prob)
    ref = az.hdi(x, hdi_prob=prob)
    assert (lo, hi) == pytest.approx((ref[0], ref[1]), abs=0)


def test_hpd_is_shorter_than_equal_tailed_for_skewed_draws():
    x = np.random.default_rng(6).exponential(size=50_000)
    lo, hi = d.hpd(x, 0.9)
    q = np.quantile(x, [0.05, 0.95])
    assert hi - lo < q[1] - q[0]


def test_autocovariance_lag0_is_variance():
    x = np.random.default_rng(7).normal(size=(3, 1000))
    acov = d.autocovariance(x)
    assert np.allclose(acov[:, 0], x.var(axis=1))
