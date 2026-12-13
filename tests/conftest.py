import sys
from pathlib import Path

# Ensure "src/" is importable when running pytest directly (without PYTHONPATH=src)
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

# On macOS, TensorFlow must load before pandas/pyarrow or training hangs.
# Other test modules import pandas first, so do it here, before collection.
from causal.real_traffic._tf_first import load_tensorflow_first  # noqa: E402

load_tensorflow_first()
