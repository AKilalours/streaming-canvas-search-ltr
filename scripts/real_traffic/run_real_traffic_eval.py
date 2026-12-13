"""Real-traffic A/B readout and offline-vs-online OPE validation.

Uses the Open Bandit Dataset: two logs from one online A/B test on ZOZOTOWN,
a uniform Random arm and a Bernoulli Thompson Sampling (BTS) arm.

What it reports
---------------
1. Online A/B: two-proportion z-test of BTS CTR vs Random CTR.
2. Offline vs online: estimate BTS CTR using only the Random logs
   (IPS, SNIPS, and with TensorFlow: DM and DR), then compare each estimate
   with the BTS arm's observed online CTR. The reverse direction (estimate
   Random from BTS logs) runs too.
3. Reward model quality per cross-fitting fold (AUC, log loss vs a constant).
4. Optionally exports the Keras click model as a TensorFlow SavedModel.

Usage
-----
    # free 10k-row sample shipped with `pip install obp` (pipeline check only)
    uv run python scripts/real_traffic/run_real_traffic_eval.py \\
        --data-root "$(python -c 'import obp,os;print(os.path.dirname(obp.__file__))')/dataset/obd"

    # full dataset downloaded from ZOZO Research (headline numbers)
    uv run python scripts/real_traffic/run_real_traffic_eval.py \\
        --data-root ~/data/open_bandit_dataset --export-model models/obd_click/1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from causal.ab_stats import two_proportion_ztest  # noqa: E402
from causal.real_traffic import estimators as est  # noqa: E402
from causal.real_traffic.data import load_bandit_log  # noqa: E402
from causal.real_traffic.policies import (  # noqa: E402
    bernoulli_ts_action_dist,
    load_zozotown_bts_prior,
    uniform_random_action_dist,
)

_T0 = time.time()


def log(msg: str) -> None:
    """Timestamped progress line on stderr, so a long run shows which stage it is in."""
    print(f"[{time.time() - _T0:7.1f}s] {msg}", file=sys.stderr, flush=True)


def _direction(name, log, target_dist, truth, dr=None):
    """IPS/SNIPS on every row of ``log``; DM/DR on ``dr = (sample_log, q_all, q_logged)``."""
    weights = est.importance_weights(target_dist, log.item_id, log.position, log.pscore)
    results = [est.ips(log.click, weights), est.snips(log.click, weights)]
    if dr is not None:
        sub, q_all, q_logged = dr
        w_sub = est.importance_weights(target_dist, sub.item_id, sub.position, sub.pscore)
        results.append(est.direct_method(q_all, target_dist, sub.position))
        results.append(
            est.doubly_robust(sub.click, w_sub, q_all, q_logged, target_dist, sub.position)
        )
    rows = []
    for r in results:
        d = r.to_dict()
        d["relative_error_vs_online"] = est.relative_error(r, truth)
        d["ci_covers_online_ctr"] = est.covers(r, truth)
        rows.append(d)
    return {"name": name, "online_ground_truth": truth.to_dict(), "estimates": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--campaign", default="all", choices=["all", "men", "women"])
    ap.add_argument("--max-rows", type=int, default=None, help="rows per arm (default: all)")
    ap.add_argument("--no-tf", action="store_true", help="skip the TensorFlow DM/DR estimators")
    ap.add_argument(
        "--dr-rows",
        type=int,
        default=300_000,
        help="random rows per arm for the TensorFlow model and DM/DR (A/B, IPS, SNIPS use all)",
    )
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n-sim", type=int, default=100_000, help="Monte Carlo draws for BTS")
    ap.add_argument("--export-model", default=None, help="SavedModel dir, e.g. models/obd_click/1")
    ap.add_argument("--out", default="reports/real_traffic/latest.json")
    args = ap.parse_args()

    t0 = time.time()
    # Light columns only: enough for the A/B test, IPS and SNIPS on every row.
    log("loading Random arm (light columns)")
    random_log = load_bandit_log(
        args.data_root, "random", args.campaign, args.max_rows, with_features=False
    )
    log(f"  {random_log.n_rounds:,} rows; loading BTS arm (light columns)")
    bts_log = load_bandit_log(
        args.data_root, "bts", args.campaign, args.max_rows, with_features=False
    )
    log(f"  {bts_log.n_rounds:,} rows; running the online A/B test")
    n_items, len_list = random_log.n_items, random_log.len_list

    # 1. Online A/B on the two real arms.
    ab = two_proportion_ztest(
        int(random_log.click.sum()),
        random_log.n_rounds,
        int(bts_log.click.sum()),
        bts_log.n_rounds,
        metric_name="ctr",
    )

    # 2. Target policies.
    log(f"simulating the BTS policy ({args.n_sim:,} draws)")
    alpha, beta = load_zozotown_bts_prior(args.campaign)
    pi_bts = bernoulli_ts_action_dist(alpha, beta, len_list=len_list, n_sim=args.n_sim)
    pi_random = uniform_random_action_dist(n_items, len_list)

    # Sanity check: BTS distribution from the published prior vs the
    # propensities the platform actually logged in the BTS arm.
    logged_mean = np.zeros((n_items, len_list))
    counts = np.zeros((n_items, len_list))
    np.add.at(logged_mean, (bts_log.item_id, bts_log.position), bts_log.pscore)
    np.add.at(counts, (bts_log.item_id, bts_log.position), 1)
    seen = counts > 0
    corr = float(np.corrcoef(pi_bts[seen], logged_mean[seen] / counts[seen])[0, 1])
    # The live BTS arm kept updating its posterior during the week, so its
    # time-averaged policy differs from the published prior. The empirical
    # slot-wise frequency of each item in the BTS log is an unbiased estimate
    # of that time-averaged policy, so it is the target whose value equals the
    # BTS arm's observed CTR. We report both targets.
    pi_bts_empirical = counts / np.maximum(counts.sum(axis=0, keepdims=True), 1)

    dr_random = dr_bts = None
    fold_metrics = {}
    model = None
    dr_rows = {}
    if not args.no_tf:
        from causal.real_traffic.reward_model import cross_fit, export_saved_model

        def dr_inputs(policy, n_full):
            log(f"TensorFlow: loading a {min(n_full, args.dr_rows):,}-row sample of the {policy} arm")
            sample = None if args.max_rows or n_full <= args.dr_rows else args.dr_rows
            sub = load_bandit_log(
                args.data_root,
                policy,
                args.campaign,
                args.max_rows,
                with_features=True,
                sample_rows=sample,
                seed=11,
            )
            q_all, q_logged, folds, fitted = cross_fit(sub, epochs=args.epochs, progress=log)
            return (sub, q_all, q_logged), folds, fitted

        dr_random, m_r, model = dr_inputs("random", random_log.n_rounds)
        dr_bts, m_b, _ = dr_inputs("bts", bts_log.n_rounds)
        fold_metrics = {
            "random_logs": [m.to_dict() for m in m_r],
            "bts_logs": [m.to_dict() for m in m_b],
        }
        dr_rows = {"random": dr_random[0].n_rounds, "bts": dr_bts[0].n_rounds}
        if args.export_model:
            log(f"exporting SavedModel to {args.export_model}")
            export_saved_model(model, args.export_model)
    else:
        log("skipping TensorFlow DM/DR (--no-tf)")

    report = {
        "dataset": "Open Bandit Dataset (ZOZOTOWN), real online A/B test logs",
        "data_root": str(args.data_root),
        "campaign": args.campaign,
        "rows_per_arm": {"random": random_log.n_rounds, "bts": bts_log.n_rounds},
        "dm_dr_rows_per_arm": dr_rows,
        "is_sample": random_log.n_rounds <= 10_000,
        "online_ab_test": asdict(ab),
        "offline_vs_online": [
            _direction(
                "estimate BTS (time-averaged live policy) from Random logs",
                random_log,
                pi_bts_empirical,
                est.on_policy_ctr(bts_log.click),
                dr_random,
            ),
            _direction(
                "estimate BTS (published production prior) from Random logs",
                random_log,
                pi_bts,
                est.on_policy_ctr(bts_log.click),
                dr_random,
            ),
            _direction(
                "estimate Random from BTS logs",
                bts_log,
                pi_random,
                est.on_policy_ctr(random_log.click),
                dr_bts,
            ),
        ],
        "reward_model_folds": fold_metrics,
        "bts_prior_vs_logged_pscore_correlation": corr,
        "notes": [
            "DM confidence intervals reflect only sampling over contexts, not reward-model "
            "error, so DM coverage is not a meaningful check.",
            "Results on the 10k-row sample are a pipeline check, not evidence: each arm has "
            "about 40 clicks.",
            "A/B, IPS and SNIPS use every row; DM and DR use a uniform random subsample "
            "(dm_dr_rows_per_arm) because they predict every item for every row.",
        ],
        "saved_model": args.export_model if (model is not None and args.export_model) else None,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    log("computing IPS / SNIPS / DM / DR and writing the report")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))
    _print_summary(report)
    print(f"\nwrote {out}")


def _print_summary(r: dict) -> None:
    ab = r["online_ab_test"]
    print(f"Online A/B (rows/arm: {r['rows_per_arm']})")
    print(
        f"  Random CTR {ab['control_rate']:.5f}  BTS CTR {ab['treatment_rate']:.5f}  "
        f"lift {ab['relative_lift_pct']:+.1f}%  p={ab['p_value']:.3g}  -> {ab['recommendation']}"
    )
    for d in r["offline_vs_online"]:
        truth = d["online_ground_truth"]["value"]
        print(f"\n{d['name']}  (online truth {truth:.5f})")
        for e in d["estimates"]:
            print(
                f"  {e['estimator']:>5}: {e['value']:.5f} "
                f"[{e['ci_lower']:.5f}, {e['ci_upper']:.5f}]  "
                f"rel.err {e['relative_error_vs_online'] * 100:5.1f}%  "
                f"covers truth: {e['ci_covers_online_ctr']}"
            )


if __name__ == "__main__":
    main()
