"""ResearchMate Automated Machine Learning (AutoML) Engine."""

import os
import warnings

# Guard against macOS Accelerate / OpenMP thread contention across Torch, XGBoost, LightGBM & sklearn
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"sklearn\..*")
warnings.filterwarnings("ignore", category=UserWarning, module=r"sklearn\..*")

__version__ = "2.1.0"
