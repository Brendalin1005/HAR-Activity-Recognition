"""Rotation with vs without calibration: model-level vs end-to-end robustness.

Follow-up to rotation_robustness/ (which rotates UCI test windows and feeds them straight to the model, so it
measures the MODEL only). Here whole phone recordings are rotated, including the initial standing segment, as if
the phone had been mounted at a different angle for the entire session, and then scored two ways:

  no recalibration   the original calibration is kept, so the model sees the rotated data (model-level robustness)
  recalibrated       the dashboard's own calibration (har_core.body_frame_rotation: screen-out heading + fine tilt
                     from the first standing seconds) is re-run on the rotated recording before inference
                     (end-to-end system robustness)

How the rotation is simulated. Recorder exports store acc.csv/gyro.csv already rotated into the UCI body frame,
together with the rotation M they used (meta.json: rotation_uci_from_phone, a = M p). The phone-frame signal is
recovered as p = M^T a; a phone physically turned by Q (in the body frame) would have measured p' = M^T Q^T a.
Then: no recalibration -> M p' = Q^T a;  recalibrated -> M' p', with M' = body_frame_rotation(standing part of p').
The same 3x3 matrix is applied to acceleration and gyroscope (a rigid phone rotation), before resampling and
filtering, so everything downstream is the unchanged dashboard pipeline (har_core.preprocess_recording).

Rotation axes (body frame, phone at the front of the waist, screen out; see body_axes()):
  yaw    about the true vertical (phone turned sideways on the belt)  -> gravity cannot see this
  pitch  about the left-right axis (phone tipped forward / backward)
  roll   about the front-back axis (phone tilted left / right)
  random about a random axis (3 fixed seeds), comparable to rotation_robustness/
Each fixed axis is run with +angle and -angle and averaged.

Scoring follows external_20261208 (strict protocol): only windows fully inside a labelled activity with 1 s
padding at both ends, and starting at or after 10 s (excludes the calibration seconds).

No retraining, no new recordings, no change to the app. Default sessions are the two Dec 3 test sessions held out
from V22 training and checkpoint selection (173318, 173818; see v22_mixed/README.md). Raw recordings stay outside
Git; only aggregate CSVs and the chart are written.

Usage (from the repository root):
    python research/experiments/rotation_calibration/evaluate_rotation_calibrated.py \
        --recordings /path/HAR_real_data_20261203/data
    # any other recorder export, e.g. the Dec 8 waist sessions:
    python research/experiments/rotation_calibration/evaluate_rotation_calibrated.py \
        --recordings /path/own_data --sessions 20261208-155048 20261208-155523 --tag dec08_waist
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "demo" / "hf_space").exists() or (p / "hf_space").exists())
APP = ROOT / "demo" / "hf_space" if (ROOT / "demo" / "hf_space").exists() else ROOT / "hf_space"
sys.path.insert(0, str(APP))
import har_core as h  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
DEC3_TEST = ["173318", "173818"]
ANGLES = [0, 15, 30, 45, 60, 90]
AXES = {"yaw": 0, "pitch": 1, "roll": 2}          # index into body_axes(): vertical, left-right, front-back
RANDOM_REPEATS = 3
GROUPS = {"Original CNN (UCI only)": ["CNN-100k"],
          "V22 Rotation": [f"V22-Mixed-Rotation-CNN-s{s}" for s in range(3)],
          "V22 Hybrid": [f"V22-Mixed-Hybrid-CNN-s{s}" for s in range(3)]}
MODES = ["no recalibration", "recalibrated"]


def rot(axis_vec, deg):
    """Rodrigues rotation matrix about a unit axis."""
    k = np.asarray(axis_vec, float); k /= np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    t = np.deg2rad(deg)
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def body_axes():
    """Orthonormal body axes in the UCI frame: true vertical (the UCI mean standing gravity that calibration aligns
    to), then left-right and front-back (UCI y and z made orthogonal to it). Yaw about the true vertical leaves
    gravity unchanged, so it is exactly the rotation a gravity-based calibration cannot see."""
    v = h.TARGET_GRAVITY / np.linalg.norm(h.TARGET_GRAVITY)
    lr = np.array([0, 1.0, 0]) - v[1] * v; lr /= np.linalg.norm(lr)
    return np.stack([v, lr, np.cross(v, lr)])


def find_sessions(folder: Path, wanted):
    dirs = sorted({p.parent for p in folder.rglob("meta.json") if (p.parent / "acc.csv").exists()
                   and (p.parent / "gyro.csv").exists() and (p.parent / "labels.csv").exists()})
    if wanted != ["all"]:
        dirs = [d for d in dirs if any(w in d.name for w in wanted)]
    if not dirs:
        sys.exit(f"No recorder sessions (acc.csv, gyro.csv, labels.csv, meta.json) matching {wanted} under {folder}")
    return dirs


def load_session(d: Path):
    meta = json.loads((d / "meta.json").read_text())
    if not meta.get("aligned_to_uci") or "rotation_uci_from_phone" not in meta:
        sys.exit(f"{d.name}: meta.json has no rotation_uci_from_phone (not a web-recorder export)")
    rec, _ = h.load_recording(h.collect_files([str(d / f) for f in ("acc.csv", "gyro.csv")]), "generic", "android")
    labels = h.parse_labels(pd.read_csv(d / "labels.csv"))
    M = np.asarray(meta["rotation_uci_from_phone"], float)
    calib_s = float(meta.get("calib_seconds", 10.0))
    still = (rec["t_acc"] - rec["t_acc"].min()) <= calib_s
    return dict(name=d.name, rec=rec, labels=labels, M=M, still=still, screen=meta.get("screen", "out"))


def strict_mask(centers, labels):
    """external_20261208 strict protocol: fully inside an interval with 1 s padding, start >= 10 s."""
    half = h.WIN / h.FS / 2
    a, b = centers - half, centers + half
    y = h.labels_at(labels, centers)
    ok = np.zeros(len(centers), bool)
    for _, l in labels.iterrows():
        ok |= (a >= l.start_s + 1) & (b <= l.end_s - 1)
    return ok & (a >= 10) & (y >= 0), y


def windows_for(s, Q, mode):
    """Rotate the whole recording by Q (body frame), optionally re-calibrate, then run the dashboard preprocessing."""
    A_acc, A_gyr, M = s["rec"]["acc"], s["rec"]["gyro"], s["M"]
    P_acc, P_gyr = A_acc @ Q @ M, A_gyr @ Q @ M                     # what the turned phone would have measured
    if mode == "recalibrated":
        bf = h.body_frame_rotation(P_acc[s["still"]] / h.G0, s["screen"])
        Mn, tilt = bf["M"], bf["fine_tilt_deg"]
    else:
        Mn, tilt = M, float("nan")
    rec = dict(s["rec"], acc=P_acc @ Mn.T, gyro=P_gyr @ Mn.T)
    W, centers = h.preprocess_recording(rec)
    ok, y = strict_mask(centers, s["labels"])
    return W[ok], y[ok], tilt


def conditions():
    yield "none", 0, 0, np.eye(3)
    E = body_axes()
    for ang in ANGLES[1:]:
        for name, ax in AXES.items():
            for sign in (1, -1):
                yield name, ang, sign, rot(E[ax], sign * ang)
        for rep in range(RANDOM_REPEATS):
            rng = np.random.default_rng(1000 * ang + rep)
            yield "random", ang, rep, rot(rng.normal(size=3), ang)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", type=Path, required=True, help="folder containing recorder session folders")
    ap.add_argument("--sessions", nargs="+", default=DEC3_TEST,
                    help="session ids to include (substring of folder name), or 'all' (default: Dec 3 test sessions)")
    ap.add_argument("--tag", default="dec03_test", help="suffix for the output files")
    a = ap.parse_args()
    sessions = [load_session(d) for d in find_sessions(a.recordings, a.sessions)]
    print("sessions:", ", ".join(s["name"] for s in sessions))
    models = {n: h.get_model(n) for names in GROUPS.values() for n in names}
    rows = []
    for axis, ang, rep, Q in conditions():
        for mode in MODES:
            parts = [windows_for(s, Q, mode) for s in sessions]
            X = np.concatenate([p[0] for p in parts]); Y = np.concatenate([p[1] for p in parts])
            tilt = float(np.nanmean([p[2] for p in parts])) if mode == "recalibrated" else float("nan")
            for group, names in GROUPS.items():
                for n in names:
                    pred, _ = h.predict_batched(models[n], X)
                    rows.append(dict(axis=axis, angle=ang, repeat=rep, mode=mode, group=group, model=n, n=len(Y),
                                     accuracy=float(np.mean(pred == Y)), macro_f1=h.macro_f1(Y, pred),
                                     walk_recall=float(np.mean(pred[Y == 0] == 0)) if np.any(Y == 0) else np.nan,
                                     recal_fine_tilt_deg=tilt))
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / f"calibration_per_run_{a.tag}.csv", index=False)
    base = raw[raw.axis == "none"]
    full = pd.concat([base.assign(axis=ax) for ax in [*AXES, "random"]] + [raw[raw.axis != "none"]])
    summ = (full.groupby(["axis", "mode", "group", "angle"])
            .agg(n=("n", "first"), acc_mean=("accuracy", "mean"), acc_min=("accuracy", "min"),
                 macro_f1_mean=("macro_f1", "mean"), walk_recall_mean=("walk_recall", "mean"))
            .reset_index())
    for c in ("acc_mean", "acc_min", "macro_f1_mean", "walk_recall_mean"):
        summ[c] = (100 * summ[c]).round(1)
    summ.to_csv(OUT / f"calibration_summary_{a.tag}.csv", index=False)
    with pd.option_context("display.width", 200):
        print(summ.pivot_table(index=["axis", "angle"], columns=["group", "mode"], values="acc_mean").to_string())
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        return
    axes_order = ["yaw", "pitch", "roll", "random"]
    titles = {"yaw": "Yaw (turned on belt)", "pitch": "Pitch (tipped fwd/back)", "roll": "Roll (tilted left/right)",
              "random": "Random axis"}
    fig, axs = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
    colors = dict(zip(GROUPS, ["#C44E52", "#4C72B0", "#55A868"]))
    for axp, axname in zip(axs, axes_order):
        for group in GROUPS:
            for mode, ls in zip(MODES, ["--", "-"]):
                d = summ[(summ.axis == axname) & (summ.group == group) & (summ["mode"] == mode)]
                axp.plot(d.angle, d.acc_mean, ls, marker="o", ms=3, c=colors[group],
                         label=f"{group}, {mode}" if axname == "yaw" else None)
        axp.set(title=titles[axname], xlabel="Rotation (degrees)", xticks=ANGLES, ylim=(0, 100))
        axp.grid(alpha=0.3)
    axs[0].set_ylabel("Accuracy (%), strict windows")
    fig.legend(loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"Whole-recording rotation, with (solid) vs without (dashed) recalibration: {a.tag}")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(OUT / f"rotation_calibration_{a.tag}.png", dpi=150)


if __name__ == "__main__":
    main()
