"""Hyperparameters, paths and constants for the HAR project.

Everything that defines the training setup lives here so results can be reproduced without reading the
notebook. The values are the ones used by ``research/har_project.ipynb`` (Section 1.3 and Section 10.3); the
notebook stays the authoritative record of the full experiment.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("HAR_DATA_DIR", ROOT / "data"))
CHECKPOINT_DIR = Path(os.environ.get("HAR_CHECKPOINT_DIR", ROOT / "checkpoints"))
RESULTS_DIR = Path(os.environ.get("HAR_RESULTS_DIR", ROOT / "results"))
DEMO_DIR = ROOT / "demo"

# ---- Data contract (UCI HAR: waist-worn phone, 9 inertial channels, 2.56 s windows at 50 Hz) ----
ACTIVITY_NAMES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
SHORT_NAMES = ["Walk", "Up", "Down", "Sit", "Stand", "Lay"]
CHANNEL_NAMES = [f"{s}_{a}" for s in ("body_acc", "body_gyro", "total_acc") for a in "xyz"]
FS, WIN, N_CLASSES, N_CHANNELS = 50, 128, 6, 9

UCI_URLS = [
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
]

# ---- Split: subject-wise, fixed. 17 train / 4 validation subjects; the 9 official test subjects are
# never touched by this code (the sealed test set is evaluated once, inside the notebook, Section 12). ----
SPLIT_SEED = 42
N_VAL_SUBJECTS = 4

# ---- Parameter-matched budget: CNN and LSTM are both sized to ~100k trainable parameters (+-5%) ----
PARAM_BUDGET = 100_000
PARAM_TOL = 0.05

# ---- Selected architectures (validation Macro-F1, notebook Section 10) ----
MODEL_SPECS = {
    "cnn": dict(family="cnn", budget=PARAM_BUDGET,
                arch=dict(n_layers=3, kernel_size=7, dilation="exp", dropout=0.1)),
    "lstm": dict(family="lstm", budget=PARAM_BUDGET,
                 arch=dict(num_layers=2, pooling="mean", dropout=0.0, bidirectional=False)),
}

# ---- ONE training recipe shared by every deep model (no per-model tuning) ----
TRAIN_CFG = dict(batch_size=256, lr=2e-3, weight_decay=1e-4, max_epochs=150, patience=25,
                 label_smoothing=0.05, grad_clip=1.0, sched_factor=0.5, sched_patience=8)
QUICK_TRAIN_CFG = dict(TRAIN_CFG, max_epochs=3, patience=2)   # smoke test only, numbers are meaningless

DEFAULT_SEED = 0

# ---- Pre-trained checkpoints shipped in checkpoints/ (exported by the notebook, Section 12.4) ----
CHECKPOINTS = {"cnn": "CNN-100k_seed0.pt", "lstm": "LSTM-100k_seed0.pt"}
MANIFEST_FILE = "manifest.json"   # normalization statistics, gravity reference and model widths
