"""Central configuration: paths, dataset split sizes, hyper-parameter defaults."""
from __future__ import annotations

import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------- paths
DATA_DIR = Path(os.environ.get("CALIB_DATA_DIR", ROOT / "data_cache"))
SAVED_DIR = ROOT / "saved_models"
RESULTS_DIR = ROOT / "results"

MODEL_PATH = SAVED_DIR / "model_weights.pth"            # best checkpoint (by validation accuracy)
TRAIN_STATE_PATH = SAVED_DIR / "training_state.pth"     # resumable training state
CALIB_PARAMS_PATH = SAVED_DIR / "calibration_params.json"
METRICS_PATH = RESULTS_DIR / "metrics.json"
HISTORY_PATH = RESULTS_DIR / "training_history.csv"
PREDICTIONS_PATH = RESULTS_DIR / "predictions_cache.npz"  # real logits of val/cal/test splits

# ----------------------------------------------------------------------------- dataset
CLASS_NAMES = ["Airplane", "Automobile", "Bird", "Cat", "Deer",
               "Dog", "Frog", "Horse", "Ship", "Truck"]
NUM_CLASSES = len(CLASS_NAMES)
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
IMAGE_SIZE = 32

SEED = 42
# The 50k CIFAR-10 training images are split (stratified) into
#   train (40k)  -> fits the CNN weights
#   val   (5k)   -> training curves / checkpoint selection ONLY
#   cal   (5k)   -> fits the calibrators ONLY (never seen by the CNN optimiser)
# The official 10k test set is used for the final evaluation only.
N_VAL = 5000
N_CAL = 5000

# ----------------------------------------------------------------------------- training defaults
DEFAULT_EPOCHS = 30
DEFAULT_BATCH_SIZE = 128
DEFAULT_WIDTH = 64            # ResNet-18 base width (64 = standard ResNet-18)
DEFAULT_WEIGHT_DECAY = 5e-4

# ----------------------------------------------------------------------------- calibration defaults
T_MIN, T_MAX = 0.05, 20.0
ADAPTIVE_DEFAULTS = dict(
    reg_strength=20.0,        # lambda: prior precision pulling log T_k towards log T_global
    blend_pseudo_count=100.0, # n0: weight n_k / (n_k + n0) for the amount of data in a class
    min_samples=20,           # classes with fewer predicted samples fall back to the global T
    reliability_tau=0.15,     # bootstrap std of log T_k at which reliability drops to 50 %
    n_bootstrap=30,
)
N_BINS = 15


def get_device() -> torch.device:
    """GPU when available, CPU otherwise."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
