"""TensorFlow reward model tests. Skipped unless the `realtraffic` extra is installed."""

from __future__ import annotations

import numpy as np
import pytest
from real_traffic_fixtures import write_obd_fixture

tf = pytest.importorskip("tensorflow")

from causal.real_traffic.data import load_bandit_log  # noqa: E402
from causal.real_traffic.reward_model import (  # noqa: E402
    cross_fit,
    export_saved_model,
    feature_dict,
    fit_reward_model,
    predict_all_items,
)


@pytest.fixture(scope="module")
def log(tmp_path_factory):
    root = tmp_path_factory.mktemp("obd")
    write_obd_fixture(root, n_items=6, n_rows=3000)
    return load_bandit_log(root, "random")


def test_reward_model_learns_item_ctr_ordering(log):
    model = fit_reward_model(log, epochs=8, batch_size=256)
    q = predict_all_items(model, log)
    assert q.shape == (log.n_rounds, log.n_items)
    assert np.all((q > 0) & (q < 1))
    # fixture CTR rises with item id, so the lowest and highest items should rank accordingly
    mean_by_item = q.mean(axis=0)
    assert mean_by_item[-1] > mean_by_item[0]


def test_cross_fit_returns_out_of_fold_predictions(log):
    q_all, q_logged, folds, _ = cross_fit(log, n_folds=2, epochs=1)
    assert q_all.shape == (log.n_rounds, log.n_items)
    assert np.allclose(q_logged, q_all[np.arange(log.n_rounds), log.item_id])
    assert sum(f.n_eval for f in folds) == log.n_rounds
    assert all(f.n_train + f.n_eval == log.n_rounds for f in folds)


def test_saved_model_serves_raw_features_and_matches_keras(log, tmp_path):
    model = fit_reward_model(log, epochs=1)
    export_dir = export_saved_model(model, str(tmp_path / "obd_click" / "1"))
    serve = tf.saved_model.load(export_dir).signatures["serving_default"]

    rows = np.arange(5)
    feats = feature_dict(log, rows, log.item_id[rows], log.position[rows])
    keras_pred = model.predict(feats, verbose=0).reshape(-1)
    tensors = {
        k: tf.constant(v.astype(str)) if v.dtype == object else tf.constant(v)
        for k, v in feats.items()
    }
    served = next(iter(serve(**tensors).values())).numpy().reshape(-1)
    np.testing.assert_allclose(served, keras_pred, rtol=1e-5)

    # unseen category strings map to the OOV bucket instead of failing
    tensors["user_feature_0"] = tf.constant(["never-seen"] * 5)
    assert np.all(np.isfinite(next(iter(serve(**tensors).values())).numpy()))
