"""Rotation robustness with and without the standing calibration.

Rotate a whole recording (including the initial standing segment) by a known 3D rotation, then score it two ways:

  calibrated     the deployed path: body_frame_rotation() reads the rotated standing segment and aligns the data.
  uncalibrated   one fixed axis map for the nominal mounting (the coarse map of the unrotated recording, no fine
                 tilt, nothing re-estimated from the rotated data), so the models see the rotation directly.

The gap between the two separates model-level rotation robustness from end-to-end system robustness.

Usage:
    python evaluate.py /path/to/sessions_dir --out /path/to/aggregate [--models CNN-100k,V22-Mixed-Rotation-CNN-s0]

sessions_dir holds one folder per recording with raw_upload.json (the phone-frame payload the recorder saves). Only
aggregate CSVs are written; raw data stays outside Git. No retraining, no checkpoint changes.
"""
import argparse
import json
import re
import statistics as st
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "demo" / "hf_space"))
import har_core as h          # noqa: E402
import recorder as rc         # noqa: E402

ANGLES = (0, 15, 30, 45, 60)      # degrees
AXES_PER_ANGLE = 4                # random unit axes per angle (same axes for every session)
SEED = 7
CLASSES = h.ACTIVITY_NAMES


def rotation(axis, deg):
    """Rodrigues rotation matrix about a unit axis."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def settings():
    """(angle, axis_id, R) for every rotation tried. Axis 'z' is the in-plane turn (portrait to landscape-ish)."""
    rng = np.random.default_rng(SEED)
    out = [(0, 0, np.eye(3))]
    for ang in ANGLES[1:]:
        for k in range(AXES_PER_ANGLE):
            out.append((ang, k, rotation(rng.normal(size=3), ang)))
    out.append((90, "z", rotation([0, 0, 1], 90)))
    return out


def load(session_dir):
    payload = json.loads((session_dir / "raw_upload.json").read_text())
    rec = rc.parse_payload(payload)
    calib_s, _ = rc.calib_seconds_from_labels(rec["labels"])
    return rec, calib_s


def run(rec, M, models):
    aligned = dict(rec, acc=rec["acc"] @ M.T, gyro=rec["gyro"] @ M.T)
    with tempfile.TemporaryDirectory(prefix="har_rot_") as d:
        rc.write_generic(aligned, Path(d))
        res = h.run_pipeline(sorted(str(p) for p in Path(d).glob("*.csv")), fmt="generic", models=models,
                             axis_mode="none", acc_convention="android")
    return res.table


def strict_rows(table, labels):
    keep = []
    for i, r in table.iterrows():
        if not r["true"]:
            continue
        seg = [l for l in labels if l["start_s"] <= r["t_center_s"] < l["end_s"]]
        if seg and r["t_start_s"] >= seg[0]["start_s"] + 1 and r["t_end_s"] <= seg[0]["end_s"] - 1 and r["t_start_s"] >= 10:
            keep.append(i)
    return table.loc[keep]


def score(rows, model):
    cm = pd.crosstab(rows["true"], rows["pred_" + model]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    tp = np.diag(cm.values)
    sup = cm.sum(axis=1).values
    pred = cm.sum(axis=0).values
    f1 = [2 * tp[i] / (sup[i] + pred[i]) for i in range(6) if sup[i]]
    out = dict(n=int(len(rows)), accuracy=float(tp.sum() / len(rows)), macro_f1=float(np.mean(f1)))
    out.update({"recall_" + c: (float(tp[i] / sup[i]) if sup[i] else None) for i, c in enumerate(CLASSES)})
    return out


def residual_table(recs):
    """Rotation left after calibration, averaged over sessions: total angle and the part about the vertical.

    Gravity fixes the tilt, so what a rotated phone leaves behind is mostly a heading error (the screen-out
    protocol, not the data, decides which horizontal direction is forward)."""
    rows = []
    for ang, ax, R in settings():
        tot, head = [], []
        for _, rec, calib_s in recs:
            still = rec["t"] <= calib_s
            M0 = h.body_frame_rotation(rec["acc"][still] / h.G0, rec["screen"])["M"]
            M = h.body_frame_rotation((rec["acc"] @ R.T)[still] / h.G0, rec["screen"])["M"]
            Res = M @ R @ M0.T
            tot.append(np.degrees(np.arccos(np.clip((np.trace(Res) - 1) / 2, -1, 1))))
            head.append(abs(np.degrees(np.arctan2(Res[2, 1], Res[1, 1]))))      # UCI x is the vertical axis
        rows.append(dict(angle_deg=ang, axis_id=ax, residual_total_deg=round(float(np.mean(tot)), 1),
                         residual_about_vertical_deg=round(float(np.mean(head)), 1)))
    return pd.DataFrame(rows)


def main(sessions_dir, out, models, skip_inference=False):
    out.mkdir(parents=True, exist_ok=True)
    dirs = sorted(p for p in sessions_dir.iterdir() if (p / "raw_upload.json").exists())
    assert dirs, f"no raw_upload.json under {sessions_dir}"
    recs = [(d.name, *load(d)) for d in dirs]
    residual_table(recs).to_csv(out / "settings.csv", index=False)
    if skip_inference:
        return
    rows_by_key = {}      # (cond, angle, axis) -> {model: [strict rows over sessions]}
    t0 = time.time()
    for name, rec, calib_s in recs:
        still = rec["t"] <= calib_s
        A0 = h.body_frame_rotation(rec["acc"][still] / h.G0, rec["screen"])["A"]       # nominal mounting, fixed
        for ang, ax, R in settings():
            rot = dict(rec, acc=rec["acc"] @ R.T, gyro=rec["gyro"] @ R.T)
            bf = h.body_frame_rotation(rot["acc"][still] / h.G0, rec["screen"])
            for cond, M in (("calibrated", bf["M"]), ("uncalibrated", A0)):
                tab = strict_rows(run(rot, M, models), rec["labels"])
                rows_by_key.setdefault((cond, ang, ax), []).append(tab)
        print(f"{name} done, {time.time() - t0:.0f} s", flush=True)
    per_run = []
    for (cond, ang, ax), tabs in rows_by_key.items():
        pooled = pd.concat(tabs, ignore_index=True)
        for m in models:
            per_run.append(dict(condition=cond, angle_deg=ang, axis_id=ax, model=m,
                                family=re.sub(r"-s[0-9]+$", "", m), **score(pooled, m)))
    df = pd.DataFrame(per_run)
    df.to_csv(out / "per_run.csv", index=False)
    g = df.groupby(["condition", "angle_deg", "family", "model"], as_index=False)[["accuracy", "macro_f1"]].mean()
    summ = []
    for (cond, ang, fam), x in g.groupby(["condition", "angle_deg", "family"]):
        summ.append(dict(condition=cond, angle_deg=ang, family=fam, n_models=len(x),
                         accuracy_mean=x.accuracy.mean(), macro_f1_mean=x.macro_f1.mean(),
                         macro_f1_sd_over_seeds=x.macro_f1.std(ddof=1) if len(x) > 1 else None,
                         macro_f1_worst_model=x.macro_f1.min()))
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    print("wrote", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sessions", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skip-inference", action="store_true", help="only write settings.csv (calibration residuals)")
    p.add_argument("--models", default=",".join(rc._NAMES), help="comma-separated deployed model names")
    a = p.parse_args()
    main(a.sessions, a.out, tuple(a.models.split(",")), a.skip_inference)
