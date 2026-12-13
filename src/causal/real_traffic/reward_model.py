"""TensorFlow (Keras) click model q(x, item, slot) for DM and DR estimation.

Why a model at all: IPS/SNIPS only use rounds where the target policy would
have shown the logged item, so their variance grows with the importance
weights. DR adds a reward model as a control variate; if the model is good the
variance drops, if it is biased the IPS correction term removes the bias.

Design choices
--------------
* Preprocessing lives inside the graph (``StringLookup`` on the raw hashed
  user features), so the exported SavedModel takes the same raw strings the log
  stores. No separate feature code at serving time, so no train/serve skew.
* The output bias starts at logit(base CTR). With CTR near 0.4 percent this
  keeps early training stable without class weights, which would break the
  calibration DR relies on.
* ``cross_fit`` trains on one fold and predicts the other, so the IPS
  correction term never sees a model fit on the same rows (cross-fitting).

TensorFlow is an optional dependency: ``uv sync --extra realtraffic``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from causal.real_traffic.data import USER_FEATURES, BanditLog

try:  # optional dependency
    import tensorflow as tf
except ImportError:  # pragma: no cover - exercised only without the extra
    tf = None


def _require_tf():
    if tf is None:
        raise ImportError(
            "TensorFlow is required for the reward model: uv sync --extra realtraffic"
        )
    return tf


@dataclass
class FoldMetrics:
    fold: int
    n_train: int
    n_eval: int
    eval_ctr: float
    mean_prediction: float
    log_loss: float
    baseline_log_loss: float
    auc: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def build_reward_model(
    vocabularies: dict[str, list[str]],
    n_items: int,
    len_list: int,
    base_rate: float,
    hidden_units: int = 32,
):
    tf_ = _require_tf()
    keras = tf_.keras
    inputs = {
        "item_id": keras.Input(shape=(), dtype="int32", name="item_id"),
        "position": keras.Input(shape=(), dtype="int32", name="position"),
        "affinity": keras.Input(shape=(), dtype="float32", name="affinity"),
        "item_feature_0": keras.Input(shape=(), dtype="float32", name="item_feature_0"),
    }
    for name in USER_FEATURES:
        inputs[name] = keras.Input(shape=(), dtype="string", name=name)

    parts = [
        keras.layers.Embedding(n_items, 8, name="item_emb")(inputs["item_id"]),
        keras.layers.Embedding(len_list, 2, name="slot_emb")(inputs["position"]),
        keras.layers.Reshape((1,))(inputs["affinity"]),
        keras.layers.Reshape((1,))(inputs["item_feature_0"]),
    ]
    for name in USER_FEATURES:
        lookup = keras.layers.StringLookup(
            vocabulary=vocabularies[name], num_oov_indices=1, name=f"{name}_lookup"
        )
        parts.append(
            keras.layers.Embedding(len(vocabularies[name]) + 1, 4, name=f"{name}_emb")(
                lookup(inputs[name])
            )
        )
    x = keras.layers.Concatenate()(parts)
    x = keras.layers.Dense(hidden_units, activation="relu")(x)
    p = min(max(base_rate, 1e-6), 1 - 1e-6)
    out = keras.layers.Dense(
        1,
        activation="sigmoid",
        bias_initializer=keras.initializers.Constant(math.log(p / (1 - p))),
        name="click_prob",
    )(x)
    out = keras.layers.Reshape((), name="ctr")(out)
    model = keras.Model(inputs=inputs, outputs=out, name="obd_click_model")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[keras.metrics.AUC(name="auc")],
    )
    return model


def feature_dict(log: BanditLog, rows: np.ndarray, items: np.ndarray, slots: np.ndarray) -> dict:
    """Model inputs for (row, item, slot) triples."""
    feats = {
        "item_id": items.astype(np.int32),
        "position": slots.astype(np.int32),
        "affinity": log.affinity[rows, items].astype(np.float32),
        "item_feature_0": log.item_feature_0[items].astype(np.float32),
    }
    for j, name in enumerate(USER_FEATURES):
        feats[name] = log.user_cat[rows, j].astype(object)
    return feats


def as_dataset(features: dict, labels: np.ndarray | None, batch_size: int, shuffle_seed=None):
    """Build the input pipeline from native TensorFlow tensors.

    String columns are converted to ``tf.string`` once, and shuffling and
    batching happen inside tf.data, so no batch goes back through Python.
    (This is not what fixed the macOS training hang; that was import order,
    see ``_tf_first.py``.)
    """
    tf_ = _require_tf()
    tensors = {
        name: tf_.constant(col.astype(str)) if col.dtype == object else tf_.constant(col)
        for name, col in features.items()
    }
    ds = tf_.data.Dataset.from_tensor_slices(
        tensors if labels is None else (tensors, tf_.constant(labels, dtype=tf_.float32))
    )
    if shuffle_seed is not None:
        n = int(next(iter(tensors.values())).shape[0])
        ds = ds.shuffle(n, seed=shuffle_seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf_.data.AUTOTUNE)


def fit_reward_model(
    log: BanditLog,
    epochs: int = 3,
    batch_size: int = 4096,
    seed: int = 7,
    verbose: int = 0,
):
    tf_ = _require_tf()
    tf_.keras.utils.set_random_seed(seed)
    vocab = {name: sorted(set(log.user_cat[:, j])) for j, name in enumerate(USER_FEATURES)}
    model = build_reward_model(vocab, log.n_items, log.len_list, float(log.click.mean()))
    rows = np.arange(log.n_rounds)
    data = as_dataset(
        feature_dict(log, rows, log.item_id, log.position),
        log.click.astype(np.float32),
        batch_size=batch_size,
        shuffle_seed=seed,
    )
    # shuffle=False: the dataset is already shuffled each epoch in as_dataset.
    model.fit(data, epochs=epochs, shuffle=False, verbose=verbose)
    return model


def predict_logged(model, log: BanditLog, batch_size: int = 65536) -> np.ndarray:
    rows = np.arange(log.n_rounds)
    data = as_dataset(feature_dict(log, rows, log.item_id, log.position), None, batch_size)
    pred = model.predict(data, verbose=0)
    return np.asarray(pred, dtype=np.float64).reshape(-1)


def predict_all_items(
    model,
    log: BanditLog,
    row_chunk: int = 20_000,
    batch_size: int = 65536,
    progress=None,
) -> np.ndarray:
    """(n, n_items): predicted CTR of every item if shown in the logged slot."""
    n, m = log.n_rounds, log.n_items
    out = np.empty((n, m), dtype=np.float64)
    for start in range(0, n, row_chunk):
        if progress is not None:
            progress(f"    scoring rows {start:,}-{min(start + row_chunk, n):,} of {n:,}")
        rows = np.arange(start, min(start + row_chunk, n))
        r = np.repeat(rows, m)
        items = np.tile(np.arange(m), len(rows))
        slots = log.position[r]
        data = as_dataset(feature_dict(log, r, items, slots), None, batch_size)
        pred = model.predict(data, verbose=0)
        out[rows] = np.asarray(pred, dtype=np.float64).reshape(len(rows), m)
    return out


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def cross_fit(
    log: BanditLog,
    n_folds: int = 2,
    epochs: int = 3,
    seed: int = 7,
    progress=None,
) -> tuple[np.ndarray, np.ndarray, list[FoldMetrics], object]:
    """Out-of-fold q predictions. Returns (q_all, q_logged, fold metrics, last model)."""
    rng = np.random.default_rng(seed)
    fold_of = rng.integers(0, n_folds, size=log.n_rounds)
    q_all = np.empty((log.n_rounds, log.n_items))
    q_logged = np.empty(log.n_rounds)
    metrics: list[FoldMetrics] = []
    model = None
    for k in range(n_folds):
        train_idx = np.flatnonzero(fold_of != k)
        eval_idx = np.flatnonzero(fold_of == k)
        train, held = log.subset(train_idx), log.subset(eval_idx)
        if progress is not None:
            progress(f"  fold {k + 1}/{n_folds}: training on {train.n_rounds:,} rows")
        model = fit_reward_model(train, epochs=epochs, seed=seed + k)
        q_all[eval_idx] = predict_all_items(model, held, progress=progress)
        q_logged[eval_idx] = q_all[eval_idx, held.item_id]
        y = held.click
        base = np.full_like(y, train.click.mean())
        metrics.append(
            FoldMetrics(
                fold=k,
                n_train=train.n_rounds,
                n_eval=held.n_rounds,
                eval_ctr=float(y.mean()),
                mean_prediction=float(q_logged[eval_idx].mean()),
                log_loss=_log_loss(y, q_logged[eval_idx]),
                baseline_log_loss=_log_loss(y, base),
                auc=_auc(y, q_logged[eval_idx]),
            )
        )
    return q_all, q_logged, metrics, model


def export_saved_model(model, export_dir: str) -> str:
    """Write a TensorFlow SavedModel with a ``serve`` signature.

    ``export_dir`` should end in a numeric version (e.g. models/obd_click/1),
    which is the layout TensorFlow Serving loads.
    """
    _require_tf()
    model.export(export_dir, verbose=False)
    return export_dir
