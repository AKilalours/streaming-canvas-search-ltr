"""Load TensorFlow before pandas/pyarrow on macOS.

On macOS (Apple Silicon, TensorFlow 2.20), importing ``pyarrow``, which pandas
loads on import, *before* TensorFlow makes ``model.fit`` hang forever inside
tf.data's ``iterator_get_next`` with no error. Both libraries bundle their own
copies of shared native libraries, and the first one loaded wins. Importing
TensorFlow first avoids it. Reproduced in isolation:

    python -c "import tensorflow, pandas; <fit>"   -> OK
    python -c "import pandas; <fit>"               -> hangs
    python -c "import pyarrow; <fit>"              -> hangs

Linux is unaffected, and nothing happens when TensorFlow is not installed.
"""

from __future__ import annotations

import importlib.util
import sys


def load_tensorflow_first() -> bool:
    """Import TensorFlow now if this is macOS and it is installed and not yet loaded."""
    if sys.platform != "darwin" or "tensorflow" in sys.modules:
        return False
    if importlib.util.find_spec("tensorflow") is None:
        return False
    if "pyarrow" in sys.modules:
        import warnings

        warnings.warn(
            "pyarrow was imported before TensorFlow; on macOS TensorFlow training may "
            "hang. Import causal.real_traffic (or tensorflow) before pandas.",
            RuntimeWarning,
            stacklevel=2,
        )
    import tensorflow  # noqa: F401

    return True
