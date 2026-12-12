# Real-traffic A/B and offline-vs-online validation

StreamLens's own A/B numbers come from a simulator (200 synthetic users, 14 days). Simulated users can only confirm what the simulator assumes. This module tests the same causal tooling on logs from a **real online A/B test**.

```mermaid
flowchart LR
    A[Live ZOZOTOWN traffic] --> R[Random arm logs]
    A --> B[Thompson Sampling arm logs]
    R --> AB[Online A/B readout<br/>two-proportion z-test]
    B --> AB
    R --> OPE[Offline estimate of TS CTR<br/>IPS · SNIPS · DM · DR]
    TF[Keras click model<br/>cross-fitted] --> OPE
    B --> GT[Observed TS CTR<br/>ground truth]
    OPE --> CMP{Estimate vs truth}
    GT --> CMP
    TF --> SM[TensorFlow SavedModel<br/>TF Serving]
```

## The data

[Open Bandit Dataset](https://research.zozo.com/data.html) (Saito et al., NeurIPS 2021 Datasets track). ZOZOTOWN, a large Japanese fashion e-commerce site, served item recommendations with two policies at the same time for 7 days: a **uniform Random** policy and a **Bernoulli Thompson Sampling (BTS)** policy. Every impression logs the item, slot, click and the exact probability the policy had of showing that item in that slot.

This is real user traffic, **but it is ZOZOTOWN's traffic, not StreamLens's.** Describe it that way.

## What it measures

| Question | Method | Why it matters |
|---|---|---|
| Did BTS beat Random online? | Two-proportion z-test, 95% CI, MDE at the observed n | Standard CTR experiment readout |
| Could we have predicted BTS's online CTR before launching it? | Estimate BTS from the **Random** logs only, compare with BTS's observed CTR | Validates offline metrics against an online result |
| Does it hold in reverse? | Estimate Random from the **BTS** logs (logged propensities) | Harder direction: BTS rarely shows most items, so weights are large |
| Does a model reduce variance? | Keras click model as the DM / DR outcome model, 2-fold cross-fitted | DR keeps IPS's unbiasedness and cuts variance when the model is good |

Two BTS targets are reported. The **published production prior** is the protocol from the dataset paper. The live BTS arm kept updating its posterior, so its **time-averaged policy** (slot-wise item frequencies in the BTS log) is the policy whose value equals the observed BTS CTR. The run reports how well the two agree (`bts_prior_vs_logged_pscore_correlation`).

## Run it

```bash
uv sync --group dev --extra realtraffic   # adds TensorFlow

# 1) Pipeline check on the free sample (10k rows per arm, ships with `pip install obp`)
uv run python scripts/real_traffic/run_real_traffic_eval.py \
  --data-root "$(uv run python -c 'import obp,os;print(os.path.dirname(obp.__file__))')/dataset/obd" \
  --out reports/real_traffic/sample_run.json

# 2) Headline numbers: download the full dataset from research.zozo.com/data.html, then
uv run python scripts/real_traffic/run_real_traffic_eval.py \
  --data-root ~/data/open_bandit_dataset \
  --export-model models/obd_click/1 \
  --out reports/real_traffic/full_run.json

# 3) Serve the click model with TensorFlow Serving (Docker)
bash scripts/real_traffic/serve_tf_model.sh
```

**At full size** the BTS arm has about 12M rows. The A/B test, IPS and SNIPS use every row but load only the item, slot, click and propensity columns. The TensorFlow model and DM/DR predict every item for every row, so they use a uniform random subsample of `--dr-rows` per arm (default 300,000), recorded in the report as `dm_dr_rows_per_arm`. `--no-tf` skips them entirely.

## Results

### Free sample (pipeline check only, not evidence)

Each arm has about 40 clicks, so every interval is wide. [`reports/real_traffic/sample_run.json`](../../reports/real_traffic/sample_run.json)

| | Random | BTS |
|---|---|---|
| Impressions | 10,000 | 10,000 |
| CTR | 0.380% | 0.420% |
| A/B | p = 0.65, underpowered (lift 0.040 pts, MDE 0.244 pts) | |

| Estimate BTS from Random logs (time-averaged target) | Estimate | Online truth | 95% CI covers truth |
|---|---|---|---|
| IPS | 0.504% | 0.420% | yes |
| SNIPS | 0.525% | 0.420% | yes |
| DR (Keras) | 0.519% | 0.420% | yes |

The reward model shows no signal at this size (held-out AUC about 0.50 to 0.57), which is expected with 20 clicks per fold.

### Full dataset

Not run yet. Fill in from `reports/real_traffic/full_run.json` after step 2.

## Limits

* Real traffic, but from ZOZOTOWN's recommender, not from StreamLens users.
* Context-free policies only (the logged policies ignore user features); the reward model uses user features.
* DM confidence intervals cover context sampling only, not model error.
* Normal-approximation intervals; fine at the full data's size, rough on the sample.

## Code

`src/causal/real_traffic/` · data loader, BTS action distribution, vectorized IPS / SNIPS / DM / DR, Keras reward model · `tests/test_real_traffic.py`, `tests/test_real_traffic_tf.py`

BTS prior hyperparameters are copied from the Open Bandit Pipeline (`obp`, Apache 2.0). The dataset is not redistributed here.
