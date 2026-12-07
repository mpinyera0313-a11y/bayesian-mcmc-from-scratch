"""Compile and run the Stan programs in stan/ with cmdstanpy, and convert fits to ArviZ."""
from __future__ import annotations

import logging

import arviz as az
import cmdstanpy

from .paths import STAN_DIR

# Keep notebook output readable: progress and warm-up messages are dropped. Divergences, tree depth and R-hat are
# reported explicitly by the notebooks instead.
_logger = cmdstanpy.utils.get_logger()
_logger.setLevel(logging.ERROR)
for _handler in _logger.handlers:
    _handler.setLevel(logging.ERROR)


def model(name: str) -> cmdstanpy.CmdStanModel:
    return cmdstanpy.CmdStanModel(stan_file=STAN_DIR / f"{name}.stan")


def sample(name: str, data: dict, seed: int, chains: int = 4, draws: int = 1000, warmup: int = 1000,
           **kwargs) -> cmdstanpy.CmdStanMCMC:
    return model(name).sample(data=data, chains=chains, iter_sampling=draws, iter_warmup=warmup, seed=seed,
                              show_progress=False, **kwargs)


def to_arviz(fit: cmdstanpy.CmdStanMCMC, log_lik: bool = False) -> az.InferenceData:
    return az.from_cmdstanpy(fit, log_likelihood="log_lik" if log_lik else None)


def divergences(fit: cmdstanpy.CmdStanMCMC) -> int:
    return int(fit.method_variables()["divergent__"].sum())
