"""Draw research/docs/architecture.png, the architecture figure used in the README.

    python research/scripts/draw_architecture.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "architecture.png"
W, H = 16, 10.2
BLUE, GREEN, PURPLE, ORANGE, GREY = "#3B78B8", "#3E9B63", "#7A5BB5", "#E08A1E", "#7A7A7A"

fig, ax = plt.subplots(figsize=(W, H), dpi=150)
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def region(x, y, w, h, title, sub, col, face, title_y=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.25", fc=face, ec=col, lw=1.2))
    ax.add_patch(FancyBboxPatch((x, y), 0.55, h, boxstyle="round,pad=0,rounding_size=0.25", fc=col, ec=col))
    ax.text(x + 0.275, title_y if title_y is not None else y + h / 2, title, rotation=90, ha="center", va="center", color="white", fontsize=12,
            fontweight="bold")
    ax.text(x + 0.75, y + h - 0.28, sub, ha="left", va="center", color=col, fontsize=10, style="italic")


def box(cx, cy, title, lines, ec, w=2.3, h=1.35, fc="white", cyl=False):
    r = 0.55 if cyl else 0.12
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=1.6))
    ax.text(cx, cy + 0.36, title, ha="center", va="center", fontsize=11, fontweight="bold", color="#222")
    for i, t in enumerate(lines):
        ax.text(cx, cy + 0.02 - 0.27 * i, t, ha="center", va="center", fontsize=8.6, color="#555")


def arrow(p, q, style="-|>", ls="-", color="#444"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=15, lw=1.6, color=color, linestyle=ls,
                                 shrinkA=0, shrinkB=0))


def line(xs, ys, color):
    ax.plot(xs, ys, color=color, lw=1.8, solid_capstyle="butt")


# ======================================================== training lane (top)
region(0.25, 7.0, W - 0.5, 2.8, "TRAINING", "python src/main.py train   (validation only, the test subjects are never read)",
       BLUE, "#EAF2FB")
T = [2.3, 5.2, 8.1, 11.0, 13.9]
ty = 7.0 + 1.4 - 0.2
box(T[0], ty, "UCI HAR", ["30 volunteers, 50 Hz", "official train split", "data/"], BLUE, w=2.45, h=1.45)
box(T[1], ty, "Split + normalize", ["17 train / 4 validation", "statistics: train only", "utils.py"], BLUE, w=2.45, h=1.45)
box(T[2], ty, "Training loop", ["AdamW, early stopping", "one recipe for CNN, LSTM", "utils.py, config.py"], BLUE, w=2.45, h=1.45)
box(T[3], ty, "Checkpoints", ["weights + manifest.json", "checkpoints/"], ORANGE, w=2.45, h=1.45, fc="#FFF3E0", cyl=True)
box(T[4], ty, "har_project.ipynb", ["grids, ablations, one test run", "exports the deployed models"], GREY, w=2.45, h=1.45)
for a, b in zip(T[:3], T[1:4]):
    arrow((a + 1.25, ty), (b - 1.25, ty))
arrow((T[4] - 1.25, ty), (T[3] + 1.25, ty), ls="--", color=GREY)

# ======================================================== phone region (bottom left)
region(0.25, 0.4, 3.35, 6.1, "PHONE", "browser page over HTTPS", PURPLE, "#F1ECF8", title_y=5.0)
PX = 2.25
box(PX, 3.2, "Recorder page", ["records motion sensors", "voice-guided plan", "recorder.html"], PURPLE)
box(PX, 1.25, "Result page", ["per-activity results", "shown on the phone", "recorder.html"], PURPLE)

# ======================================================== computer region (bottom right)
region(3.9, 0.4, W - 4.15, 6.1, "COMPUTER", "python demo/hf_space/app.py", GREEN, "#EAF6EE", title_y=5.0)
C = [5.9, 8.75, 11.6, 14.45]
MAIN, TOP, BOT = 3.2, 5.2, 1.25
box(C[0], MAIN, "Server", ["validate the upload", "axis calibration", "recorder.py"], GREEN)
box(C[1], MAIN, "Preprocess", ["resample to 50 Hz, filter", "128-step windows", "har_core.py, utils.py"], GREEN)
box(C[2], MAIN, "Models", ["demo: CNN and LSTM", "dashboard: 14 models", "model.py, assets/"], GREEN)
box(C[3], MAIN, "Predictions", ["6 activities per", "2.56 s window", "and confidence"], GREEN)
box(C[1], TOP, "demo/demo.py", ["same steps, run on the", "sample recording in", "demo/sample_recording/"], GREEN)
box(C[3], TOP, "results/", ["predictions CSV", "timeline plots"], GREEN)
box(C[3], BOT, "Live dashboard", ["per-activity results", "quality warnings", "monitor.py"], GREEN)
for a, b in zip(C[:3], C[1:]):
    arrow((a + 1.15, MAIN), (b - 1.15, MAIN))
arrow((C[1], TOP - 0.675), (C[1], MAIN + 0.675))                 # demo.py -> Preprocess
arrow((C[3], MAIN + 0.675), (C[3], TOP - 0.675))                 # Predictions -> results/
arrow((C[3], MAIN - 0.675), (C[3], BOT + 0.675))                 # Predictions -> Live dashboard

# phone <-> computer
arrow((PX + 1.15, MAIN), (C[0] - 1.15, MAIN))
ax.text(4.18, MAIN + 0.22, "upload", ha="center", va="center", fontsize=9, color="#444",
        bbox=dict(fc="white", ec="none", pad=1.5))
BUS = 2.22                                                       # results go back to the phone
line([C[3], C[3]], [MAIN - 0.675, BUS], "#444")
line([C[3], PX], [BUS, BUS], "#444")
arrow((PX, BUS), (PX, BOT + 0.675))
ax.text(8.3, BUS - 0.2, "results are sent back to the phone", ha="center", fontsize=9, color="#444")

# weights: checkpoints -> Models
xw = T[3] - 0.2
arrow((xw, ty - 0.725), (xw, MAIN + 0.675), color=ORANGE)
ax.text(xw + 0.15, 4.2, "load weights\n(dashboard: its own copy,\nmade by sync_model.py)", ha="left", va="center",
        fontsize=8.5, color=ORANGE, style="italic")

fig.savefig(OUT, bbox_inches="tight", pad_inches=0.15, facecolor="white")
print("wrote", OUT)
