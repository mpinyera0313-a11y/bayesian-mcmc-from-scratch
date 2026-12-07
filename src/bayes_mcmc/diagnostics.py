"""MCMC diagnostics written from scratch: autocorrelation, effective sample size, split R-hat, HPD intervals.

Draws are arrays of shape (chains, draws). References: Geyer (1992), "Practical Markov chain Monte Carlo",
Statistical Science 7(4); Vehtari, Gelman, Simpson, Carpenter and Buerkner (2021), "Rank-normalization, folding,
and localization: an improved R-hat", Bayesian Analysis 16(2).
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _as_chains(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[None, :] if x.ndim == 1 else x


def split_chains(x) -> np.ndarray:
    """Cut every chain in two halves (dropping the middle draw when odd) and treat the halves as chains."""
    x = _as_chains(x)
    half = x.shape[1] // 2
    return np.concatenate([x[:, :half], x[:, x.shape[1] - half:]], axis=0)


def autocovariance(x) -> np.ndarray:
    """Biased autocovariance at every lag, per chain, by FFT."""
    x = _as_chains(x)
    n = x.shape[1]
    centred = x - x.mean(axis=1, keepdims=True)
    size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(centred, n=size, axis=1)
    return np.fft.irfft(spectrum * np.conj(spectrum), n=size, axis=1)[:, :n] / n


def ess(x, split: bool = True) -> float:
    """Effective sample size of the mean, multi-chain, with Geyer's initial monotone sequence estimator."""
    x = split_chains(x) if split else _as_chains(x)
    m, n = x.shape
    if np.ptp(x) < np.finfo(float).resolution:
        return float(x.size)
    acov = autocovariance(x)
    within = acov[:, 0].mean() * n / (n - 1)
    var_plus = within * (n - 1) / n + (x.mean(axis=1).var(ddof=1) if m > 1 else 0.0)
    rho = 1.0 - (within - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0

    # Initial positive sequence: keep pairs (rho[2k], rho[2k+1]) while their sum stays non-negative.
    kept = np.zeros(n)
    kept[:2] = rho[:2]
    t = 1
    even, odd = rho[0], rho[1]
    while t < n - 3 and even + odd > 0.0:
        even, odd = rho[t + 1], rho[t + 2]
        if even + odd >= 0.0:
            kept[t + 1], kept[t + 2] = even, odd
        t += 2
    last = t - 2
    if even > 0.0:
        kept[last + 1] = even

    # Initial monotone sequence: pair sums may not increase.
    for t in range(1, last - 1, 2):
        if kept[t + 1] + kept[t + 2] > kept[t - 1] + kept[t]:
            kept[t + 1] = kept[t + 2] = (kept[t - 1] + kept[t]) / 2.0

    total = m * n
    tau = -1.0 + 2.0 * kept[: last + 1].sum() + kept[last + 1: last + 2].sum()
    tau = max(tau, 1.0 / np.log10(total))
    return float(total / tau)


def rank_normalise(x) -> np.ndarray:
    """Replace draws by normal scores of their pooled ranks (Blom offset 3/8)."""
    x = np.asarray(x, dtype=float)
    ranks = stats.rankdata(x, method="average").reshape(x.shape)
    return stats.norm.ppf((ranks - 3 / 8) / (x.size + 1 / 4))


def ess_bulk(x) -> float:
    return ess(rank_normalise(split_chains(x)), split=False)


def _rhat(x: np.ndarray) -> float:
    m, n = x.shape
    within = x.var(axis=1, ddof=1).mean()
    between = n * x.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * within + between / n) / within))


def split_rhat(x) -> float:
    """Classic split R-hat (Gelman et al., BDA3 section 11.4)."""
    return _rhat(split_chains(x))


def rank_rhat(x) -> float:
    """Rank-normalised split R-hat: the larger of the bulk and folded (tail) versions."""
    s = split_chains(x)
    bulk = _rhat(rank_normalise(s))
    tail = _rhat(rank_normalise(np.abs(s - np.median(s))))
    return max(bulk, tail)


def hpd(draws, prob: float = 0.95) -> tuple[float, float]:
    """Shortest interval containing a fraction prob of the draws (Chen and Shao, 1999)."""
    x = np.sort(np.asarray(draws, dtype=float).ravel())
    n = x.size
    span = int(np.floor(prob * n))
    widths = x[span:] - x[: n - span]
    i = int(np.argmin(widths))
    return float(x[i]), float(x[i + span])


def mcse_mean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / np.sqrt(ess(x)))


def summary(x, prob: float = 0.95) -> dict:
    x = _as_chains(x)
    lo, hi = hpd(x, prob)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "hpd_low": lo, "hpd_high": hi,
            "mcse_mean": mcse_mean(x), "ess": ess(x), "ess_bulk": ess_bulk(x),
            "rhat": split_rhat(x) if x.shape[0] > 1 else float("nan")}
