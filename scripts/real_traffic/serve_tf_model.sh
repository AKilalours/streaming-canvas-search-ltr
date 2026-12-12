#!/usr/bin/env bash
# Serve the exported Keras click model with TensorFlow Serving and send one
# prediction request. Needs Docker. Free; runs locally.
#
#   uv run python scripts/real_traffic/run_real_traffic_eval.py \
#       --data-root <obd folder> --export-model models/obd_click/1
#   bash scripts/real_traffic/serve_tf_model.sh
set -euo pipefail

MODEL_BASE="$(cd "$(dirname "$0")/../.." && pwd)/models/obd_click"
IMAGE="${TF_SERVING_IMAGE:-tensorflow/serving:2.18.0}"
PORT="${PORT:-8501}"

if [ ! -d "$MODEL_BASE/1" ]; then
  echo "No SavedModel at $MODEL_BASE/1. Run the eval script with --export-model first." >&2
  exit 1
fi

docker rm -f obd-click-serving >/dev/null 2>&1 || true
docker run -d --name obd-click-serving -p "$PORT:8501" \
  -v "$MODEL_BASE:/models/obd_click:ro" -e MODEL_NAME=obd_click "$IMAGE" >/dev/null
trap 'docker rm -f obd-click-serving >/dev/null' EXIT

for _ in $(seq 1 30); do
  curl -sf "localhost:$PORT/v1/models/obd_click" >/dev/null && break
  sleep 1
done

curl -sf -X POST "localhost:$PORT/v1/models/obd_click:predict" \
  -H 'Content-Type: application/json' \
  -d @"$(dirname "$0")/sample_request.json"
echo
