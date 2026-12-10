"""Draw results/rotation_calibration.png from results/per_run.csv."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE / "results" / "per_run.csv")
fams = ["CNN-100k", "LSTM-100k", "V18-Clean-CNN", "V21-Clean-Hybrid-CNN", "V22-Mixed-Rotation-CNN", "V22-Mixed-Hybrid-CNN"]
style = {"calibrated": ("#1b6ca8", "with standing calibration"), "uncalibrated": ("#d9822b", "no calibration (fixed map)")}
fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
for ax, fam in zip(axes.ravel(), fams):
    for cond, (col, label) in style.items():
        x = d[(d.family == fam) & (d.condition == cond)]
        g = x.groupby("angle_deg").macro_f1
        ax.fill_between(g.mean().index, g.min(), g.max(), color=col, alpha=0.15, lw=0)
        ax.plot(g.mean().index, g.mean(), "o-", color=col, label=label, lw=1.8, ms=4)
    ax.set_title(fam, fontsize=10)
    ax.set_xticks([0, 15, 30, 45, 60, 90])
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
for ax in axes[1]:
    ax.set_xlabel("rotation of the whole recording (degrees)")
for ax in axes[:, 0]:
    ax.set_ylabel("macro-F1 (pooled, 10 sessions)")
axes[0, 0].legend(fontsize=8, loc="lower left")
fig.suptitle("Rotating the whole recording: with and without the standing calibration (line = mean, band = min to max)", fontsize=10)
fig.tight_layout()
fig.savefig(HERE / "results" / "rotation_calibration.png", dpi=150)
