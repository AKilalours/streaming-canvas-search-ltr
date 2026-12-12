"""Action distributions pi(item | slot) for the policies being evaluated.

Both policies in the Open Bandit Dataset are context-free, so each one is a
fixed (n_items, len_list) matrix whose columns sum to 1.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_PRIOR_PATH = Path(__file__).with_name("zozotown_bts_prior.json")


def uniform_random_action_dist(n_items: int, len_list: int = 3) -> np.ndarray:
    """The Random arm: every item equally likely in every slot (pscore 1/n_items)."""
    return np.full((n_items, len_list), 1.0 / n_items)


def load_zozotown_bts_prior(campaign: str = "all") -> tuple[np.ndarray, np.ndarray]:
    payload = json.loads(_PRIOR_PATH.read_text())
    prior = payload["campaigns"][campaign]
    return np.asarray(prior["alpha"], dtype=np.float64), np.asarray(prior["beta"], dtype=np.float64)


def bernoulli_ts_action_dist(
    alpha: np.ndarray,
    beta: np.ndarray,
    len_list: int = 3,
    n_sim: int = 100_000,
    seed: int = 12345,
    chunk: int = 20_000,
) -> np.ndarray:
    """Monte Carlo distribution of a Bernoulli Thompson Sampling ranking.

    Each simulation draws one CTR sample per item from Beta(alpha, beta) and
    shows the top ``len_list`` items in descending order. The returned matrix
    is the fraction of simulations in which item ``a`` landed in slot ``k``.
    Same procedure as ``obp.policy.BernoulliTS.compute_batch_action_dist``,
    vectorized.
    """
    alpha = np.asarray(alpha, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    if alpha.shape != beta.shape or alpha.ndim != 1:
        raise ValueError("alpha and beta must be 1-D arrays of equal length")
    if np.any(alpha <= 0) or np.any(beta <= 0):
        raise ValueError("Beta parameters must be positive")
    n_items = alpha.shape[0]
    if not 1 <= len_list <= n_items:
        raise ValueError("len_list must be between 1 and n_items")

    rng = np.random.default_rng(seed)
    counts = np.zeros((n_items, len_list))
    done = 0
    while done < n_sim:
        m = min(chunk, n_sim - done)
        draws = rng.beta(alpha, beta, size=(m, n_items))
        top = np.argsort(-draws, axis=1)[:, :len_list]
        for k in range(len_list):
            counts[:, k] += np.bincount(top[:, k], minlength=n_items)
        done += m
    return counts / n_sim
