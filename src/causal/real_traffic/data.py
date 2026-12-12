"""Load Open Bandit Dataset logs into plain numpy arrays.

Expected layout (same for the free sample shipped with the ``obp`` package and
for the full download from ZOZO Research)::

    <root>/<behavior_policy>/<campaign>/<campaign>.csv
    <root>/<behavior_policy>/<campaign>/item_context.csv

with ``behavior_policy`` in {"random", "bts"} and ``campaign`` in
{"all", "men", "women"}.

We read the CSVs directly instead of using ``obp.dataset.OpenBanditDataset``:
obp 0.4.1 calls ``DataFrame.drop(col, 1)``, which current pandas rejects.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

POLICIES = ("random", "bts")
CAMPAIGNS = ("all", "men", "women")
USER_FEATURES = ("user_feature_0", "user_feature_1", "user_feature_2", "user_feature_3")


@dataclass
class BanditLog:
    """One behavior policy's logged bandit feedback.

    Attributes
    ----------
    item_id:     (n,) int, item shown
    position:    (n,) int, 0-based slot index (the CSV stores 1..len_list)
    click:       (n,) float in {0, 1}
    pscore:      (n,) float, probability the logging policy showed this item
                 in this slot (exact, logged by the platform)
    user_cat:    (n, 4) str, hashed categorical user features
    affinity:    (n, n_items) float, user-item affinity for every item
    item_feature_0: (n_items,) float, numeric item feature
    timestamp:   (n,) str
    """

    policy: str
    campaign: str
    item_id: np.ndarray
    position: np.ndarray
    click: np.ndarray
    pscore: np.ndarray
    user_cat: np.ndarray
    affinity: np.ndarray
    item_feature_0: np.ndarray
    timestamp: np.ndarray

    @property
    def n_rounds(self) -> int:
        return int(self.click.shape[0])

    @property
    def n_items(self) -> int:
        return int(self.affinity.shape[1])

    @property
    def len_list(self) -> int:
        return int(self.position.max()) + 1

    def subset(self, idx: np.ndarray) -> BanditLog:
        return BanditLog(
            policy=self.policy,
            campaign=self.campaign,
            item_id=self.item_id[idx],
            position=self.position[idx],
            click=self.click[idx],
            pscore=self.pscore[idx],
            user_cat=self.user_cat[idx],
            affinity=self.affinity[idx],
            item_feature_0=self.item_feature_0,
            timestamp=self.timestamp[idx],
        )


def count_rows(root: str | Path, behavior_policy: str, campaign: str = "all") -> int:
    """Data rows in a log CSV, counted without parsing it."""
    path = Path(root) / behavior_policy / campaign / f"{campaign}.csv"
    with open(path, "rb") as fh:
        return sum(1 for _ in fh) - 1


def load_bandit_log(
    root: str | Path,
    behavior_policy: str,
    campaign: str = "all",
    max_rows: int | None = None,
    with_features: bool = True,
    sample_rows: int | None = None,
    seed: int = 0,
) -> BanditLog:
    """Load one arm.

    with_features=False reads only item, slot, click, propensity and timestamp.
    That is all the A/B test and IPS/SNIPS need, and it keeps the full BTS arm
    (about 12M rows) small in memory. user_cat and affinity are then empty.

    sample_rows draws a uniform random subset of rows while reading (rows are
    time-ordered, so taking the first N would bias toward the first days).
    """
    if behavior_policy not in POLICIES:
        raise ValueError(f"behavior_policy must be one of {POLICIES}")
    if campaign not in CAMPAIGNS:
        raise ValueError(f"campaign must be one of {CAMPAIGNS}")
    folder = Path(root) / behavior_policy / campaign
    log_path = folder / f"{campaign}.csv"
    item_path = folder / "item_context.csv"
    if not log_path.exists():
        raise FileNotFoundError(
            f"{log_path} not found. Point --data-root at the Open Bandit Dataset folder "
            "(see docs/evaluation/REAL_TRAFFIC_AB.md)."
        )

    items = pd.read_csv(item_path, index_col=0).sort_values("item_id")
    n_items = len(items)
    header = pd.read_csv(log_path, index_col=0, nrows=0).columns
    affinity_cols = sorted(
        (c for c in header if c.startswith("user-item_affinity_")),
        key=lambda c: int(c.rsplit("_", 1)[1]),
    )
    if len(affinity_cols) != n_items:
        raise ValueError(f"expected {n_items} affinity columns, found {len(affinity_cols)}")

    base_cols = ["timestamp", "item_id", "position", "click", "propensity_score"]
    usecols = base_cols + (list(USER_FEATURES) + affinity_cols if with_features else [])
    skiprows = None
    if sample_rows is not None:
        total = count_rows(root, behavior_policy, campaign)
        if sample_rows < total:
            rng = np.random.default_rng(seed)
            keep = np.zeros(total, dtype=bool)
            keep[rng.choice(total, size=sample_rows, replace=False)] = True
            # A callable avoids building a Python set of ~12M row numbers (about 1 GB).
            def skiprows(i: int, keep: np.ndarray = keep) -> bool:
                return i > 0 and not keep[i - 1]  # line 0 is the header
    df = pd.read_csv(
        log_path,
        usecols=lambda c: c in usecols,
        nrows=max_rows,
        skiprows=skiprows,
    )

    position = df["position"].to_numpy(dtype=np.int64) - 1
    pscore = df["propensity_score"].to_numpy(dtype=np.float64)
    click = df["click"].to_numpy(dtype=np.float64)
    item_id = df["item_id"].to_numpy(dtype=np.int64)
    _validate(item_id, position, click, pscore, n_items)

    n = len(df)
    if with_features:
        user_cat = df[list(USER_FEATURES)].astype(str).to_numpy(dtype=object)
        affinity = df[affinity_cols].to_numpy(dtype=np.float32)
    else:
        user_cat = np.empty((n, 0), dtype=object)
        # zero-memory placeholder that still reports n_items
        affinity = np.broadcast_to(np.zeros((1, n_items), dtype=np.float32), (n, n_items))
    return BanditLog(
        policy=behavior_policy,
        campaign=campaign,
        item_id=item_id,
        position=position,
        click=click,
        pscore=pscore,
        user_cat=user_cat,
        affinity=affinity,
        item_feature_0=items["item_feature_0"].to_numpy(dtype=np.float32),
        timestamp=df["timestamp"].astype(str).to_numpy(),
    )


def _validate(item_id, position, click, pscore, n_items) -> None:
    if np.any((item_id < 0) | (item_id >= n_items)):
        raise ValueError("item_id out of range")
    if np.any(position < 0):
        raise ValueError("position must start at 1 in the CSV")
    if not np.all(np.isin(click, (0.0, 1.0))):
        raise ValueError("click must be binary")
    if np.any(~np.isfinite(pscore)) or np.any((pscore <= 0) | (pscore > 1)):
        raise ValueError("propensity_score must be in (0, 1]")
