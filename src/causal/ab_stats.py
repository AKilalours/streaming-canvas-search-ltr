# src/causal/ab_stats.py
"""
A/B Statistical Testing with proper inference.
Computes t-tests, p-values, confidence intervals, and MDE.
This is what real experimentation platforms do before declaring a winner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class ABTestResult:
    metric: str
    control_mean: float
    treatment_mean: float
    absolute_lift: float
    relative_lift_pct: float
    t_statistic: float
    p_value: float
    ci_lower: float
    ci_upper: float
    significant: bool
    mde: float  # minimum detectable effect at 80% power
    n_control: int
    n_treatment: int
    recommendation: str


def welch_t_test(
    control: list[float],
    treatment: list[float],
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Welch's t-test (unequal variances). Returns (t_stat, p_value)."""
    n1, n2 = len(control), len(treatment)
    if n1 < 2 or n2 < 2:
        return 0.0, 1.0

    m1 = sum(control) / n1
    m2 = sum(treatment) / n2
    v1 = sum((x - m1) ** 2 for x in control) / (n1 - 1)
    v2 = sum((x - m2) ** 2 for x in treatment) / (n2 - 1)

    se = math.sqrt(v1 / n1 + v2 / n2)
    if se == 0:
        return 0.0, 1.0

    t = (m2 - m1) / se

    # Welch-Satterthwaite degrees of freedom
    df_num = (v1 / n1 + v2 / n2) ** 2
    df_den = (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
    df = df_num / df_den if df_den > 0 else 1.0

    p = 2 * student_t_sf(abs(t), df)
    return t, p


def _normal_cdf(z: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def student_t_sf(t: float, df: float) -> float:
    """Upper tail P(T > t) of Student's t with ``df`` degrees of freedom, t >= 0.

    Exact via the regularized incomplete beta function:
    P(T > t) = 0.5 * I_x(df/2, 1/2) with x = df / (df + t^2).

    Replaces an earlier approximation that pushed I_x through a normal curve.
    It was anti-conservative for small df: for df=5, t=2.571 it returned a
    two-sided p of 0.015 instead of 0.050, which would call a null result
    significant. For df > 30 the old code used the normal CDF, which differs
    from the exact t only in the third decimal (0.0643 vs 0.0651 at t=1.85,
    df=398).
    """
    if not math.isfinite(t):
        return 0.0
    if df <= 0:
        raise ValueError("df must be positive")
    t = abs(t)
    x = df / (df + t * t)
    return 0.5 * regularized_incomplete_beta(df / 2.0, 0.5, x)


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """I_x(a, b) via Lentz's continued fraction (Numerical Recipes, betacf)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    # Use the symmetry relation where the continued fraction converges fastest.
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _beta_continued_fraction(a, b, x) / a
    return 1.0 - math.exp(log_front) * _beta_continued_fraction(b, a, 1.0 - x) / b


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    tiny, eps = 1e-300, 1e-15
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def minimum_detectable_effect(
    n: int,
    baseline_mean: float,
    baseline_std: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """
    Compute MDE: smallest lift detectable with given sample size and power.
    Uses normal approximation.
    """
    z_alpha = 1.96  # two-tailed alpha=0.05
    z_beta = 0.842  # power=0.80
    if n <= 0 or baseline_std <= 0:
        return float("inf")
    return (z_alpha + z_beta) * baseline_std * math.sqrt(2 / n)


def confidence_interval(
    values: list[float],
    alpha: float = 0.05,
) -> tuple[float, float]:
    """95% confidence interval for the mean."""
    n = len(values)
    if n < 2:
        return (0.0, 0.0)
    mean = sum(values) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))
    se = std / math.sqrt(n)
    z = 1.96  # 95% CI
    return (mean - z * se, mean + z * se)


def run_ab_test(
    control_rewards: list[float],
    treatment_rewards: list[float],
    metric_name: str = "avg_reward",
    alpha: float = 0.05,
) -> ABTestResult:
    """
    Full A/B test analysis with statistical inference.
    """
    n_c = len(control_rewards)
    n_t = len(treatment_rewards)

    if not control_rewards or not treatment_rewards:
        return ABTestResult(
            metric=metric_name,
            control_mean=0,
            treatment_mean=0,
            absolute_lift=0,
            relative_lift_pct=0,
            t_statistic=0,
            p_value=1.0,
            ci_lower=0,
            ci_upper=0,
            significant=False,
            mde=0,
            n_control=n_c,
            n_treatment=n_t,
            recommendation="Insufficient data",
        )

    ctrl_mean = sum(control_rewards) / n_c
    trt_mean = sum(treatment_rewards) / n_t
    abs_lift = trt_mean - ctrl_mean
    rel_lift = (abs_lift / abs(ctrl_mean) * 100) if ctrl_mean != 0 else 0.0

    t_stat, p_value = welch_t_test(control_rewards, treatment_rewards, alpha)
    ci_lo, ci_hi = confidence_interval(treatment_rewards)

    ctrl_std = math.sqrt(sum((x - ctrl_mean) ** 2 for x in control_rewards) / max(n_c - 1, 1))
    mde = minimum_detectable_effect(n_c, ctrl_mean, ctrl_std)

    significant = p_value < alpha

    if significant and abs_lift > 0:
        rec = (
            f"Ship treatment — statistically significant lift of {rel_lift:.1f}% (p={p_value:.4f})"
        )
    elif significant and abs_lift < 0:
        rec = f"Do NOT ship — statistically significant regression of {rel_lift:.1f}% (p={p_value:.4f})"
    elif not significant and abs(abs_lift) < mde:
        rec = f"Underpowered — lift ({abs_lift:.4f}) below MDE ({mde:.4f}). Need more data."
    else:
        rec = f"Not significant (p={p_value:.4f}). Collect more data or accept null hypothesis."

    return ABTestResult(
        metric=metric_name,
        control_mean=round(ctrl_mean, 6),
        treatment_mean=round(trt_mean, 6),
        absolute_lift=round(abs_lift, 6),
        relative_lift_pct=round(rel_lift, 2),
        t_statistic=round(t_stat, 4),
        p_value=round(p_value, 6),
        ci_lower=round(ci_lo, 6),
        ci_upper=round(ci_hi, 6),
        significant=significant,
        mde=round(mde, 6),
        n_control=n_c,
        n_treatment=n_t,
        recommendation=rec,
    )


# ── Two-proportion test (binary metrics such as CTR) ─────────────────────────


@dataclass
class ProportionTestResult:
    metric: str
    control_rate: float
    treatment_rate: float
    absolute_lift: float
    relative_lift_pct: float
    z_statistic: float
    p_value: float
    ci_lower: float  # 95% CI of the absolute lift (unpooled SE)
    ci_upper: float
    significant: bool
    mde_absolute: float  # smallest absolute lift detectable at 80% power, alpha 0.05
    n_control: int
    n_treatment: int
    clicks_control: int
    clicks_treatment: int
    recommendation: str


def two_proportion_ztest(
    successes_control: int,
    n_control: int,
    successes_treatment: int,
    n_treatment: int,
    metric_name: str = "ctr",
    alpha: float = 0.05,
) -> ProportionTestResult:
    """Two-sided z-test for a difference in rates (pooled SE for the test,
    unpooled SE for the confidence interval), plus the MDE at the observed
    sample sizes. Standard readout for a CTR or conversion A/B test.
    """
    if min(n_control, n_treatment) <= 0:
        raise ValueError("both arms need at least one observation")
    if not (0 <= successes_control <= n_control and 0 <= successes_treatment <= n_treatment):
        raise ValueError("successes must be between 0 and n")
    p_c = successes_control / n_control
    p_t = successes_treatment / n_treatment
    diff = p_t - p_c
    pooled = (successes_control + successes_treatment) / (n_control + n_treatment)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_control + 1 / n_treatment))
    z = diff / se_pooled if se_pooled > 0 else 0.0
    # erfc keeps precision in the far tail; 2 * (1 - cdf) rounds to exactly 0
    # once |z| > ~8.3, which printed p=0 for the 13.7M-impression A/B test.
    p_value = math.erfc(abs(z) / math.sqrt(2))
    se_unpooled = math.sqrt(p_c * (1 - p_c) / n_control + p_t * (1 - p_t) / n_treatment)
    z_crit = 1.959963984540054
    mde = (z_crit + 0.8416212335729143) * math.sqrt(
        p_c * (1 - p_c) * (1 / n_control + 1 / n_treatment)
    )
    significant = p_value < alpha
    rel = diff / p_c * 100 if p_c > 0 else 0.0
    if significant:
        rec = (
            f"Significant {'lift' if diff > 0 else 'regression'} of {rel:.1f}% "
            f"(p={p_value:.2g})."
        )
    elif abs(diff) < mde:
        rec = f"Underpowered: observed lift {diff:.5f} is below the MDE {mde:.5f}."
    else:
        rec = f"Not significant (p={p_value:.3f})."
    return ProportionTestResult(
        metric=metric_name,
        control_rate=p_c,
        treatment_rate=p_t,
        absolute_lift=diff,
        relative_lift_pct=rel,
        z_statistic=z,
        p_value=p_value,
        ci_lower=diff - z_crit * se_unpooled,
        ci_upper=diff + z_crit * se_unpooled,
        significant=significant,
        mde_absolute=mde,
        n_control=n_control,
        n_treatment=n_treatment,
        clicks_control=successes_control,
        clicks_treatment=successes_treatment,
        recommendation=rec,
    )
