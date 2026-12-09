"""Rotation robustness: how much does accuracy drop when the phone is held at a different angle?

No retraining, no new recordings. Takes the official UCI HAR test partition (2,947 windows, 9 test subjects)
and rotates every window in software, as if the phone had been tilted in the pocket by a given angle. The same
3x3 rotation is applied to body_acc, body_gyro and total_acc of a window (a rigid phone rotation); the rotation
axis is drawn at random per window. For each angle > 0 the test is repeated with 3 random draws (fixed seeds).

Models are loaded exactly as the dashboard does (har_core.get_model):
  CNN-100k                    original UCI-only CNN (no rotation augmentation)
  V22-Mixed-Rotation-CNN-s*   V22, random rotation up to 90 deg on 50% of training windows
  V22-Mixed-Hybrid-CNN-s*     V22 + gravity-aligned features (orientation-invariant magnitudes)

Usage (from the repository root):
    python research/experiments/rotation_robustness/evaluate_rotation.py --uci "/path/UCI HAR Dataset"

Writes aggregate CSVs to experiments/rotation_robustness/results/ and, if matplotlib is installed, a chart.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Find the repository root by walking up until the dashboard app is found, so the script works
# whether this folder sits in experiments/ or research/experiments/ (the repo layout changed in Dec 2026).
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "demo" / "hf_space").exists() or (p / "hf_space").exists())
APP = ROOT / "demo" / "hf_space" if (ROOT / "demo" / "hf_space").exists() else ROOT / "hf_space"
sys.path.insert(0, str(APP))
import har_core as h  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
ANGLES = [0, 15, 30, 45, 60, 75, 90, 135, 180]
REPEATS = 3
GROUPS = {"Original CNN (UCI only)": ["CNN-100k"],
          "V22 Rotation": [f"V22-Mixed-Rotation-CNN-s{s}" for s in range(3)],
          "V22 Hybrid": [f"V22-Mixed-Hybrid-CNN-s{s}" for s in range(3)]}
CHANNELS = [f"{s}_{a}" for s in ("body_acc", "body_gyro", "total_acc") for a in "xyz"]   # app input order


def load_uci_test(root: Path):
    sig = root / "test" / "Inertial Signals"
    x = np.stack([np.loadtxt(sig / f"{c}_test.txt") for c in CHANNELS], 1).astype(np.float32)
    y = np.loadtxt(root / "test" / "y_test.txt").astype(int) - 1
    return x, y


def random_rotations(n, angle_deg, rng):
    """Rodrigues: rotation by angle_deg about a uniformly random axis, one matrix per window."""
    ax = rng.normal(size=(n, 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    K = np.zeros((n, 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -ax[:, 2], ax[:, 1]
    K[:, 1, 0], K[:, 1, 2] = ax[:, 2], -ax[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -ax[:, 1], ax[:, 0]
    t = np.deg2rad(angle_deg)
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def rotate(x, R):
    return np.concatenate([np.einsum("nij,njt->nit", R, x[:, 3 * k:3 * k + 3]) for k in range(3)], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uci", type=Path, required=True, help='extracted "UCI HAR Dataset" folder')
    a = ap.parse_args()
    x, y = load_uci_test(a.uci)
    rows = []
    for ang in ANGLES:
        for rep in range(1 if ang == 0 else REPEATS):
            xr = x if ang == 0 else rotate(x, random_rotations(len(x), ang, np.random.default_rng(1000 * ang + rep)))
            for group, names in GROUPS.items():
                for name in names:
                    pred, _ = h.predict_batched(h.get_model(name), xr)
                    rows.append(dict(angle=ang, repeat=rep, group=group, model=name, accuracy=float(np.mean(pred == y))))
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "rotation_per_run.csv", index=False)
    summ = (raw.groupby(["group", "angle"]).accuracy.agg(["mean", "min", "max"]).mul(100).round(1).reset_index())
    summ.to_csv(OUT / "rotation_summary.csv", index=False)
    print(summ.pivot(index="angle", columns="group", values="mean").to_string())
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axp = plt.subplots(figsize=(7, 4.2))
    for group, d in summ.groupby("group", sort=False):
        axp.plot(d.angle, d["mean"], marker="o", label=group)
        axp.fill_between(d.angle, d["min"], d["max"], alpha=0.15)
    axp.set(xlabel="Phone rotation (degrees, random axis)", ylabel="Accuracy on UCI HAR test (%)",
            xticks=ANGLES, ylim=(0, 100), title="Accuracy when the phone is held at a different angle")
    axp.axhline(100 / 6, ls=":", c="grey", lw=1); axp.text(182, 100 / 6, "chance", va="center", fontsize=8, c="grey")
    axp.grid(alpha=0.3); axp.legend(loc="lower left"); fig.tight_layout()
    fig.savefig(OUT / "rotation_robustness.png", dpi=160)


if __name__ == "__main__":
    main()
