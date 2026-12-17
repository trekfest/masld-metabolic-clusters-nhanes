"""Reproducibility code for metabolic clusters in MASLD (NHANES August 2021-August 2023)."""

import os

# Single-threaded numerics, set before numpy loads, so results do not depend on the machine.
for _key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"]:
    os.environ[_key] = "1"

__version__ = "1.0.0"
