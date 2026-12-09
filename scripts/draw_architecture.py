"""Draw docs/architecture.png, the architecture figure used in the README.

    python scripts/draw_architecture.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "architecture.png"
W, H = 16, 10.2
LANES = {  # name: (y bottom, face, edge, label colour)
    "train": (7.0, "#EAF2FB", "#3B78B8", "#3B78B8"),
    "infer": (3.7, "#EAF6EE", "#3E9B63", "#3E9B63"),
    "app": (0.4, "#F1ECF8", "#7A5BB5", "#7A5BB5"),
}
LANE_H = 2.8
XS = [2.3, 5.2, 8.1, 11.0, 13.9]   # box centres
BW, BH = 2.45, 1.45

fig, ax = plt.subplots(figsize=(W, H), dpi=150)
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def lane(key, title, sub):
    y, face, edge, col = LANES[key]
    ax.add_patch(FancyBboxPatch((0.25, y), W - 0.5, LANE_H, boxstyle="round,pad=0,rounding_size=0.25",
                                fc=face, ec=edge, lw=1.2))
    ax.add_patch(FancyBboxPatch((0.25, y), 0.55, LANE_H, boxstyle="round,pad=0,rounding_size=0.25",
                                fc=col, ec=col))
    ax.text(0.525, y + LANE_H / 2, title, rotation=90, ha="center", va="center", color="white",
            fontsize=12, fontweight="bold")
    ax.text(1.0, y + LANE_H - 0.28, sub, ha="left", va="center", color=col, fontsize=10, style="italic")


def box(key, col, title, lines, fc="white", ec=None, dy=-0.2, cyl=False):
    y0, _, edge, _ = LANES[key]
    cx, cy = XS[col], y0 + LANE_H / 2 + dy
    ec = ec or edge
    if cyl:
        ax.add_patch(FancyBboxPatch((cx - BW / 2, cy - BH / 2), BW, BH, boxstyle="round,pad=0,rounding_size=0.55",
                                    fc=fc, ec=ec, lw=1.6))
    else:
        ax.add_patch(FancyBboxPatch((cx - BW / 2, cy - BH / 2), BW, BH, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=1.6))
    ax.text(cx, cy + 0.38, title, ha="center", va="center", fontsize=11, fontweight="bold", color="#222")
    for i, t in enumerate(lines):
        ax.text(cx, cy + 0.02 - 0.27 * i, t, ha="center", va="center", fontsize=8.6, color="#555")
    return cx, cy


def arrow(p, q, rad=0.0, style="-|>", ls="-", color="#444"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=15, lw=1.6, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def h_arrows(key, cols, dy=-0.2, **kw):
    y = LANES[key][0] + LANE_H / 2 + dy
    for a, b in zip(cols, cols[1:]):
        arrow((XS[a] + BW / 2 + 0.03, y), (XS[b] - BW / 2 - 0.03, y), **kw)


# ---- lane 1: training
lane("train", "TRAINING", "python src/main.py train   (validation only, the test subjects are never read)")
box("train", 0, "UCI HAR", ["30 volunteers, 50 Hz", "official train split", "data/"])
box("train", 1, "Split + normalize", ["17 train / 4 validation", "statistics: train only", "utils.py"])
box("train", 2, "Training loop", ["AdamW, early stopping", "one recipe for CNN, LSTM", "utils.py, config.py"])
box("train", 3, "Checkpoints", ["weights + manifest.json", "checkpoints/"], fc="#FFF3E0", ec="#E08A1E", cyl=True)
box("train", 4, "har_project.ipynb", ["grids, ablations, one test run", "exports the deployed models"],
    fc="#FFFFFF", ec="#888")
h_arrows("train", [0, 1, 2, 3])
y1 = LANES["train"][0] + LANE_H / 2 - 0.2
arrow((XS[4] - BW / 2 - 0.03, y1), (XS[3] + BW / 2 + 0.03, y1), ls="--", color="#888")

# ---- lane 2: inference with the pre-trained models
lane("infer", "INFERENCE", "python demo/demo.py   (no dataset, no GPU, a few seconds on a laptop)")
box("infer", 0, "Phone recording", ["acc.csv + gyro.csv", "demo/sample_recording/"])
box("infer", 1, "Preprocess", ["resample to 50 Hz, filter", "128-step windows", "utils.py"])
box("infer", 2, "CNN  |  LSTM", ["about 100k parameters each", "(9, 128) in, 6 logits out", "model.py"], fc="#FFFFFF")
box("infer", 3, "Results", ["predictions CSV", "timeline plots", "results/"])
h_arrows("infer", [0, 1, 2, 3])
# checkpoints -> models (elbow through the gap between lanes)
gap_y = LANES["train"][0] - 0.25
x_ck, y_ck = XS[3], LANES["train"][0] + LANE_H / 2 - 0.2 - BH / 2
y_mod_top = LANES["infer"][0] + LANE_H / 2 - 0.2 + BH / 2
ax.plot([x_ck, x_ck], [y_ck - 0.03, gap_y], color="#E08A1E", lw=1.8)
ax.plot([x_ck, XS[2]], [gap_y, gap_y], color="#E08A1E", lw=1.8)
arrow((XS[2], gap_y), (XS[2], y_mod_top + 0.03), color="#E08A1E")
ax.text(XS[2] + 0.15, y_mod_top + 0.3, "load weights", ha="left", va="center", fontsize=8.5, color="#E08A1E")

# ---- lane 3: dashboard
lane("app", "DASHBOARD", "python hf_space/app.py")
box("app", 0, "Browser recorder", ["voice-guided plan", "phone sensors over HTTPS", "recorder.html"])
box("app", 1, "Server", ["validate, axis calibration", "UCI-style preprocessing", "recorder.py, har_core.py"])
box("app", 2, "14 deployed models", ["CNN-100k, LSTM-100k, V18,", "V21, V22 phone CNNs", "hf_space/assets/"], fc="#FFFFFF")
box("app", 3, "Live dashboard", ["per-activity results", "quality warnings", "monitor.py"])
h_arrows("app", [0, 1, 2, 3])
ax.text(XS[4], LANES["app"][0] + LANE_H / 2 - 0.2, "keeps its own copy of the\npreprocessing and model code\n(har_core.py)", ha="center",
        va="center", fontsize=9, color="#7A5BB5", style="italic")

# ---- links between the lanes
gap2_y = LANES["infer"][0] - 0.25
y_mid2 = LANES["infer"][0] + LANE_H / 2 - 0.2
y_mid3 = LANES["app"][0] + LANE_H / 2 - 0.2
bottom2, top3 = y_mid2 - BH / 2 - 0.03, y_mid3 + BH / 2 + 0.03
GREY = "#7A7A7A"
# the two lanes run the same code path: group each pair of boxes into one block, join the blocks with one arrow
PAD = 0.16
x0, x1 = XS[1] - BW / 2 - PAD, XS[2] + BW / 2 + PAD
frames = {}
for key, ymid in (("infer", y_mid2), ("app", y_mid3)):
    yb, yt = ymid - BH / 2 - PAD, ymid + BH / 2 + PAD
    ax.add_patch(FancyBboxPatch((x0, yb), x1 - x0, yt - yb, boxstyle="round,pad=0,rounding_size=0.2",
                                fc="none", ec=GREY, lw=1.6, ls=(0, (5, 3))))
    frames[key] = (yb, yt)
x_mid = (x0 + x1) / 2
arrow((x_mid, frames["infer"][0] - 0.03), (x_mid, frames["app"][1] + 0.03), style="<|-|>", ls="--", color=GREY)
ax.text(x_mid - 0.2, gap2_y, "same preprocessing and models", ha="right", va="center", fontsize=9, color=GREY)
# checkpoints -> deployed models, around the right side of the Results box (sync_model.py)
x_side = 12.6
ax.plot([x_ck, x_side], [gap_y, gap_y], color="#E08A1E", lw=1.8)
ax.plot([x_side, x_side], [gap_y, gap2_y], color="#E08A1E", lw=1.8)
ax.plot([x_side, XS[2] + 0.5], [gap2_y, gap2_y], color="#E08A1E", lw=1.8)
arrow((XS[2] + 0.5, gap2_y), (XS[2] + 0.5, top3 + 0.03), color="#E08A1E")
ax.text(x_side + 0.2, y_mid2, "sync_model.py\ncopies the weights\ninto the dashboard", ha="left", va="center", fontsize=9, color="#E08A1E", style="italic")

fig.savefig(OUT, bbox_inches="tight", pad_inches=0.15, facecolor="white")
print("wrote", OUT)
