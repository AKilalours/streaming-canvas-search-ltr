from __future__ import annotations

import math

import numpy as np
import pytest
from real_traffic_fixtures import write_obd_fixture

from causal.ab_stats import student_t_sf, two_proportion_ztest, welch_t_test
from causal.real_traffic import estimators as est
from causal.real_traffic.data import load_bandit_log
from causal.real_traffic.policies import (
    bernoulli_ts_action_dist,
    load_zozotown_bts_prior,
    uniform_random_action_dist,
)
from causal.uplift import LoggedEvent, OffPolicyEvaluator

# ── Student t (regression test for the old normal-curve approximation) ───────


@pytest.mark.parametrize(
    ("t", "df", "two_sided_p"),
    [  # reference values from scipy.stats.t.sf
        (2.571, 5, 0.0499746346838514),
        (1.0, 3, 0.3910022189557705),
        (2.0, 10.5, 0.0720338001569683),
        (3.5, 1, 0.17717106556580953),
        (1.85, 398, 0.06505457657505684),
    ],
)
def test_student_t_tail_matches_reference(t, df, two_sided_p):
    assert 2 * student_t_sf(t, df) == pytest.approx(two_sided_p, rel=1e-9)


def test_welch_small_sample_matches_scipy():
    # Reference: scipy.stats.ttest_ind(treatment, control, equal_var=False).pvalue
    control = [0.0, 1.0, 2.0, 1.0, 0.5, 1.5]
    treatment = [x + 1.0 for x in control]
    _, p = welch_t_test(control, treatment)
    assert p == pytest.approx(0.03428770646936416, rel=1e-9)


# ── Two-proportion z-test ────────────────────────────────────────────────────


def test_two_proportion_matches_hand_computation():
    r = two_proportion_ztest(100, 10_000, 130, 10_000)
    pooled = 230 / 20_000
    z = 0.003 / math.sqrt(pooled * (1 - pooled) * 2 / 10_000)
    assert r.z_statistic == pytest.approx(z)
    assert r.p_value == pytest.approx(math.erfc(z / math.sqrt(2)))
    assert r.ci_lower < r.absolute_lift < r.ci_upper
    assert r.relative_lift_pct == pytest.approx(30.0)


def test_two_proportion_flags_underpowered_tiny_samples():
    r = two_proportion_ztest(38, 10_000, 42, 10_000)
    assert not r.significant
    assert "Underpowered" in r.recommendation


def test_two_proportion_rejects_invalid_counts():
    with pytest.raises(ValueError):
        two_proportion_ztest(11, 10, 1, 10)


# ── Data loading ─────────────────────────────────────────────────────────────


def test_loader_reads_fixture_and_converts_position_to_zero_based(tmp_path):
    write_obd_fixture(tmp_path, n_items=5, n_rows=300)
    log = load_bandit_log(tmp_path, "random")
    assert log.n_rounds == 300
    assert log.n_items == 5
    assert log.len_list == 3
    assert log.position.min() == 0
    assert log.affinity.shape == (300, 5)
    assert np.allclose(log.pscore, 0.2)


def test_loader_max_rows_and_bad_arguments(tmp_path):
    write_obd_fixture(tmp_path, n_rows=100)
    assert load_bandit_log(tmp_path, "bts", max_rows=10).n_rounds == 10
    with pytest.raises(ValueError):
        load_bandit_log(tmp_path, "greedy")
    with pytest.raises(FileNotFoundError):
        load_bandit_log(tmp_path / "missing", "random")


# ── Policies ─────────────────────────────────────────────────────────────────


def test_bts_distribution_is_a_valid_slotwise_distribution():
    alpha, beta = load_zozotown_bts_prior("all")
    assert alpha.shape == beta.shape == (80,)
    dist = bernoulli_ts_action_dist(alpha, beta, len_list=3, n_sim=5_000)
    assert dist.shape == (80, 3)
    assert np.allclose(dist.sum(axis=0), 1.0)
    # an item cannot occupy two slots in one ranking
    assert np.all(dist.sum(axis=1) <= 1.0 + 1e-12)


def test_bts_with_one_dominant_item_ranks_it_first():
    alpha = np.array([900.0, 1.0, 1.0, 1.0])
    beta = np.array([100.0, 99.0, 99.0, 99.0])
    dist = bernoulli_ts_action_dist(alpha, beta, len_list=2, n_sim=2_000)
    assert dist[0, 0] == pytest.approx(1.0)
    assert dist[0, 1] == pytest.approx(0.0)


def test_identical_priors_give_uniform_slots():
    dist = bernoulli_ts_action_dist(np.ones(4), np.ones(4), len_list=2, n_sim=40_000)
    assert np.allclose(dist, 0.25, atol=0.01)
    assert np.allclose(uniform_random_action_dist(4, 2), 0.25)


# ── Estimators ───────────────────────────────────────────────────────────────


def _simulated_uniform_log(n=200_000, n_items=5, seed=1):
    rng = np.random.default_rng(seed)
    ctr = np.array([0.01, 0.02, 0.05, 0.1, 0.2])[:n_items]
    item = rng.integers(0, n_items, size=n)
    position = np.zeros(n, dtype=int)
    click = (rng.random(n) < ctr[item]).astype(float)
    pscore = np.full(n, 1.0 / n_items)
    return ctr, item, position, click, pscore


def test_ips_snips_dr_recover_the_true_target_value():
    ctr, item, position, click, pscore = _simulated_uniform_log()
    target = np.array([[0.05], [0.05], [0.1], [0.3], [0.5]])
    truth = float(target[:, 0] @ ctr)
    w = est.importance_weights(target, item, position, pscore)
    q_all = np.tile(ctr, (len(item), 1))
    for e in (
        est.ips(click, w),
        est.snips(click, w),
        est.doubly_robust(click, w, q_all, ctr[item], target, position),
    ):
        assert e.ci_lower <= truth <= e.ci_upper, e.estimator


def test_dr_with_a_correct_model_has_lower_variance_than_ips():
    ctr, item, position, click, pscore = _simulated_uniform_log()
    target = np.array([[0.05], [0.05], [0.1], [0.3], [0.5]])
    w = est.importance_weights(target, item, position, pscore)
    q_all = np.tile(ctr, (len(item), 1))
    dr = est.doubly_robust(click, w, q_all, ctr[item], target, position)
    assert dr.standard_error < est.ips(click, w).standard_error


def test_dr_corrects_a_biased_reward_model():
    ctr, item, position, click, pscore = _simulated_uniform_log()
    target = np.array([[0.05], [0.05], [0.1], [0.3], [0.5]])
    truth = float(target[:, 0] @ ctr)
    biased = ctr * 0.5
    w = est.importance_weights(target, item, position, pscore)
    q_all = np.tile(biased, (len(item), 1))
    dm = est.direct_method(q_all, target, position)
    dr = est.doubly_robust(click, w, q_all, biased[item], target, position)
    assert abs(dm.value - truth) > 0.03
    assert dr.ci_lower <= truth <= dr.ci_upper


def test_batch_snips_matches_the_serving_path_evaluator():
    rng = np.random.default_rng(3)
    n_items, n = 4, 400
    target = np.array([0.1, 0.2, 0.3, 0.4])
    item = rng.integers(0, n_items, size=n)
    click = (rng.random(n) < 0.3).astype(float)
    pscore = np.full(n, 0.25)
    w = est.importance_weights(target[:, None], item, np.zeros(n, dtype=int), pscore)
    batch = est.snips(click, w).value

    scores = {str(a): math.log(p) for a, p in enumerate(target)}  # softmax(log p) = p
    events = [LoggedEvent(str(a), True, bool(c), 0.25) for a, c in zip(item, click, strict=True)]
    serving = OffPolicyEvaluator(clip_weight=100.0, min_effective_sample_size=1).evaluate(
        scores, events
    )
    assert serving.estimated_reward == pytest.approx(batch, abs=1e-4)


def test_coverage_and_relative_error_helpers():
    truth = est.on_policy_ctr(np.array([0.0, 1.0, 0.0, 1.0]))
    assert truth.value == 0.5
    e = est.Estimate("x", 0.55, 0.4, 0.7, 0.05, 10)
    assert est.covers(e, truth)
    assert est.relative_error(e, truth) == pytest.approx(0.1)


def test_snips_rejects_a_target_with_no_support():
    with pytest.raises(ValueError):
        est.snips(np.ones(3), np.zeros(3))
