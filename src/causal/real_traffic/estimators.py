"""Vectorized off-policy estimators for slot-wise (position-wise) rankings.

Notation for logged round i: slot k_i, shown item a_i, click r_i, logging
propensity p_i = pi_b(a_i | k_i), target probability e_i = pi_e(a_i | k_i),
importance weight w_i = e_i / p_i.

    IPS    mean(w * r)
    SNIPS  sum(w * r) / sum(w)
    DM     mean( sum_a pi_e(a | k_i) * q(x_i, a, k_i) )
    DR     DM + mean( w * (r - q(x_i, a_i, k_i)) )

Confidence intervals are normal approximations: per-round contributions for
IPS / DM / DR (they are sample means), the delta method for SNIPS. With
millions of rounds a bootstrap gives the same answer at far higher cost.

``causal.uplift.OffPolicyEvaluator`` computes the same SNIPS value one event at
a time for the serving path; this module is the batch version for logs with
millions of rows. A test checks that both agree.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

Z_95 = 1.959963984540054


@dataclass
class Estimate:
    estimator: str
    value: float
    ci_lower: float
    ci_upper: float
    standard_error: float
    n_rounds: int
    effective_sample_size: float | None = None
    max_weight: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def importance_weights(
    action_dist: np.ndarray, item_id: np.ndarray, position: np.ndarray, pscore: np.ndarray
) -> np.ndarray:
    target = action_dist[item_id, position]
    return target / pscore


def effective_sample_size(weights: np.ndarray) -> float:
    return float(weights.sum() ** 2 / max(float(np.dot(weights, weights)), 1e-300))


def _from_contributions(name: str, contrib: np.ndarray, weights: np.ndarray | None) -> Estimate:
    n = contrib.shape[0]
    value = float(contrib.mean())
    se = float(contrib.std(ddof=1) / math.sqrt(n)) if n > 1 else float("inf")
    return Estimate(
        estimator=name,
        value=value,
        ci_lower=value - Z_95 * se,
        ci_upper=value + Z_95 * se,
        standard_error=se,
        n_rounds=n,
        effective_sample_size=None if weights is None else effective_sample_size(weights),
        max_weight=None if weights is None else float(weights.max()),
    )


def ips(click: np.ndarray, weights: np.ndarray) -> Estimate:
    return _from_contributions("ips", weights * click, weights)


def snips(click: np.ndarray, weights: np.ndarray) -> Estimate:
    n = click.shape[0]
    w_mean = float(weights.mean())
    if w_mean <= 0:
        raise ValueError("target policy has no support on the logged actions")
    value = float(np.dot(weights, click) / weights.sum())
    # Delta method for a ratio of means.
    influence = weights * (click - value) / w_mean
    se = float(influence.std(ddof=1) / math.sqrt(n)) if n > 1 else float("inf")
    return Estimate(
        estimator="snips",
        value=value,
        ci_lower=value - Z_95 * se,
        ci_upper=value + Z_95 * se,
        standard_error=se,
        n_rounds=n,
        effective_sample_size=effective_sample_size(weights),
        max_weight=float(weights.max()),
    )


def direct_method(q_all: np.ndarray, action_dist: np.ndarray, position: np.ndarray) -> Estimate:
    """q_all: (n, n_items) predicted click prob of every item in the logged slot.

    The CI covers sampling over contexts only. It ignores reward-model error,
    which is usually the dominant error for DM, so it is not a coverage check.
    """
    target = action_dist[:, position].T  # (n, n_items)
    return _from_contributions("dm", (q_all * target).sum(axis=1), None)


def doubly_robust(
    click: np.ndarray,
    weights: np.ndarray,
    q_all: np.ndarray,
    q_logged: np.ndarray,
    action_dist: np.ndarray,
    position: np.ndarray,
) -> Estimate:
    target = action_dist[:, position].T
    dm_term = (q_all * target).sum(axis=1)
    contrib = dm_term + weights * (click - q_logged)
    return _from_contributions("dr", contrib, weights)


def on_policy_ctr(click: np.ndarray) -> Estimate:
    """Observed online CTR of the policy that produced the log (ground truth)."""
    return _from_contributions("on_policy", click.astype(np.float64), None)


def relative_error(estimate: Estimate, truth: Estimate) -> float:
    return abs(estimate.value - truth.value) / max(abs(truth.value), 1e-12)


def covers(estimate: Estimate, truth: Estimate) -> bool:
    return estimate.ci_lower <= truth.value <= estimate.ci_upper
