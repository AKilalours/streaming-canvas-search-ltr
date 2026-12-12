"""Tiny Open-Bandit-shaped logs for tests. Generated, not real data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def write_obd_fixture(
    root: Path,
    n_items: int = 6,
    len_list: int = 3,
    n_rows: int = 4000,
    seed: int = 0,
    true_ctr: np.ndarray | None = None,
) -> np.ndarray:
    """Write random/ and bts/ logs for campaign 'all'. Returns the true item CTRs."""
    rng = np.random.default_rng(seed)
    if true_ctr is None:
        true_ctr = np.linspace(0.02, 0.2, n_items)
    for policy in ("random", "bts"):
        folder = root / policy / "all"
        folder.mkdir(parents=True, exist_ok=True)
        position = rng.integers(0, len_list, size=n_rows)
        if policy == "random":
            item = rng.integers(0, n_items, size=n_rows)
            pscore = np.full(n_rows, 1.0 / n_items)
        else:
            probs = true_ctr / true_ctr.sum()
            item = rng.choice(n_items, size=n_rows, p=probs)
            pscore = probs[item]
        click = (rng.random(n_rows) < true_ctr[item]).astype(int)
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2019-11-24", periods=n_rows, freq="s").astype(str),
                "item_id": item,
                "position": position + 1,
                "click": click,
                "propensity_score": pscore,
            }
        )
        for j in range(4):
            df[f"user_feature_{j}"] = rng.choice(["a", "b", "c"], size=n_rows)
        for a in range(n_items):
            df[f"user-item_affinity_{a}"] = rng.normal(size=n_rows).round(3)
        df.to_csv(folder / "all.csv")
        pd.DataFrame(
            {
                "item_id": np.arange(n_items),
                "item_feature_0": rng.normal(size=n_items),
                "item_feature_1": "x",
                "item_feature_2": "y",
                "item_feature_3": "z",
            }
        ).to_csv(folder / "item_context.csv")
    return true_ctr
