"""Temporal smoothing study: does combining consecutive window predictions help on real phone data?

No retraining and no change to the app. Loads checkpoints exactly as the dashboard does (har_core.get_model)
and post-processes their per-window class probabilities with CAUSAL smoothers that could run live:

  none  : per-window argmax (current app behaviour)
  avgK  : mean of the class probabilities of the last K windows, then argmax
  voteK : majority vote of the last K per-window labels (ties -> most recent)

Windows step by 1.28 s, so K=3 looks back ~2.6 s and K=5 ~5.1 s. All windows of a recording (including
unlabelled get-ready gaps) stay in time order; only labelled windows are scored. "flips" counts how often the
displayed activity changes, a direct measure of on-screen flicker.

Evaluation sets (authorized team exports, not in Git):
  Dec 3, all 10 sessions        HAR_real_data_20261203   V1 baseline only (V22 trained on 6 of these sessions)
  Dec 3, V22 test sessions      173318, 173818           all models (excluded from V22 fitting and selection)
  Nov 30 clean sessions         HAR_real_data_v2         145053, 153410, 154138: never used to train V22
  Dec 2 stress (phone moving)   HAR_real_data_v2         132558, 133224, 145121, 145558: stress test only

Usage (from the repository root):
    python research/experiments/temporal_smoothing/evaluate_smoothing.py \
        --dec3 /path/HAR_real_data_20261203/data --v2 /path/HAR_real_data_v2/data

Writes only aggregate CSVs to experiments/temporal_smoothing/results/ (no per-window predictions).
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
METHODS = ["none", "avg3", "avg5", "vote3", "vote5"]
MODELS = ["CNN-100k"] + [f"V22-Mixed-{c}-CNN-s{s}" for c in ("Rotation", "Hybrid") for s in range(3)]


def load(d: Path):
    rec, _ = h.load_recording(h.collect_files([str(d / f) for f in ("acc.csv", "gyro.csv", "labels.csv")]),
                              "generic", "android")                   # same call as demo/hf_space/evaluate_real_data.py
    x, c = h.preprocess_recording(rec)
    return x, h.labels_at(h.parse_labels(pd.read_csv(d / "labels.csv")), c)


def recs(root: Path, ids):
    return [load(next(root.glob(f"*{i}_rec"))) for i in ids]


def smooth(P, method):
    if method == "none":
        return P.argmax(1)
    kind, K = method[:-1], int(method[-1])
    out = np.empty(len(P), int)
    for t in range(len(P)):
        w = P[max(0, t - K + 1):t + 1]
        if kind == "avg":
            out[t] = w.mean(0).argmax()
        else:
            lab = w.argmax(1)
            cnt = np.bincount(lab, minlength=h.N_CLASSES)
            best = np.flatnonzero(cnt == cnt.max())
            out[t] = next(l for l in lab[::-1] if l in best)
    return out


def metrics(y, p):
    k = y >= 0
    y, p = y[k], p[k]
    f1 = []
    for c in np.unique(y):
        tp, fp, fn = np.sum((y == c) & (p == c)), np.sum((y != c) & (p == c)), np.sum((y == c) & (p != c))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    walk = y == h.ACTIVITY_NAMES.index("WALKING")
    return dict(n=int(k.sum()), acc=100 * np.mean(p == y), macro_f1=100 * np.mean(f1),
                walk_recall=100 * np.mean(p[walk] == 0) if walk.any() else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dec3", type=Path, required=True, help="HAR_real_data_20261203/data")
    ap.add_argument("--v2", type=Path, required=True, help="HAR_real_data_v2/data")
    a = ap.parse_args()
    dec3_all = sorted(p.name.split("-")[1].split("_")[0] for p in a.dec3.iterdir() if p.name.endswith("_rec"))
    sets = {
        "Dec 3, all 10 sessions": (recs(a.dec3, dec3_all), lambda m: m == "CNN-100k"),
        "Dec 3, V22 test sessions": (recs(a.dec3, ["173318", "173818"]), lambda m: True),
        "Nov 30 clean sessions": (recs(a.v2, ["145053", "153410", "154138"]), lambda m: True),
        "Dec 2 stress (phone moving)": (recs(a.v2, ["132558", "133224", "145121", "145558"]), lambda m: True),
    }
    rows = []
    for name in MODELS:
        model = h.get_model(name)
        for sname, (sess, use) in sets.items():
            if not use(name):
                continue
            P = [h.predict_batched(model, x)[1] for x, _ in sess]
            y = np.concatenate([yy for _, yy in sess])
            for m in METHODS:
                preds = [smooth(pp, m) for pp in P]
                flips = sum(int(np.sum(p[1:] != p[:-1])) for p in preds)
                rows.append(dict(model=name, set=sname, method=m, **metrics(y, np.concatenate(preds)), flips=flips))
    OUT.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.round(3).to_csv(OUT / "smoothing_per_seed.csv", index=False)
    df["family"] = df.model.str.replace(r"-s\d$", "", regex=True)
    g = df.groupby(["set", "family", "method"], sort=False)[["acc", "macro_f1", "walk_recall", "flips"]].mean().round(1)
    print(g.to_string())
    fam = {"CNN-100k": "V1 CNN-100k", "V22-Mixed-Rotation-CNN": "V22 Rotation", "V22-Mixed-Hybrid-CNN": "V22 Hybrid"}
    summ = df.assign(family=df.family.map(fam)).groupby(["set", "family", "method"], sort=False).agg(
        n_windows=("n", "first"), acc_mean=("acc", "mean"), acc_min=("acc", "min"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_min=("macro_f1", "min"),
        walk_recall_mean=("walk_recall", "mean"), walk_recall_min=("walk_recall", "min"),
        flips_mean=("flips", "mean"), flips_min=("flips", "min")).round(2).reset_index()
    summ.to_csv(OUT / "smoothing_summary.csv", index=False)


if __name__ == "__main__":
    main()
