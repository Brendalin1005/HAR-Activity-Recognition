"""Evaluate HAR models on self-recorded phone sessions (own_data/<rec>/acc.csv, gyro.csv, labels.csv).

The recordings are already rotated into the UCI body frame by the recorder app (see README.md,
"Body-frame alignment"), so this script only resamples to 50 Hz, applies the UCI-style filtering,
cuts 128-step windows (50% overlap), normalizes with the training statistics and runs the models.
Each window gets the label of the activity at its centre; get-ready gaps between activities are unlabelled
and skipped.

Usage (from hf_space/):
    python evaluate_real_data.py ../../own_data                    # every model in assets/manifest.json (seed 0)
    python evaluate_real_data.py ../../own_data --bundle path/to/HAR_final_bundle   # + all seeds of the locked models
    python evaluate_real_data.py ../../own_data --recs 145053 153410 154138 --out results.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import har_core as h


def load_windows(rec_dir: Path):
    files = [str(rec_dir / f) for f in ("acc.csv", "gyro.csv", "labels.csv")]
    rec, info = h.load_recording(h.collect_files(files), "generic", "android")   # acc.csv is in Android sign
    W, centers = h.preprocess_recording(rec)                                    # identity axis map: already UCI frame
    y = h.labels_at(h.parse_labels(pd.read_csv(rec_dir / "labels.csv")), centers)
    keep = y >= 0
    return W[keep], y[keep]


def bundle_models(bundle: Path):
    """Yield (name, seed, model) for every seed of every locked model in a HAR_final_bundle."""
    import add_optimized_models as aom
    for spec in json.loads((bundle / "locked_models.json").read_text()):
        spec["_dir"] = str(bundle / spec["directory"])
        for f in spec["entry"]["files"]:
            e = aom.entry_for(spec, f)
            m = h._builder(e)()
            m.load_state_dict(torch.load(Path(spec["_dir"]) / f["file"], map_location="cpu", weights_only=True), strict=True)
            yield e["name"], f["seed"], m.eval()


def scores(y, p):
    # Macro-F1 over the activities actually performed (stairs were not recorded); predictions of an
    # unrecorded class still count as errors through the recall/precision of the true classes.
    f1 = []
    for k in np.unique(y):
        tp, fp, fn = np.sum((y == k) & (p == k)), np.sum((y != k) & (p == k)), np.sum((y == k) & (p != k))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    out = dict(n=len(y), accuracy=float(np.mean(p == y)), macro_f1=float(np.mean(f1)))
    for k in np.unique(y):
        out[f"recall_{h.ACTIVITY_NAMES[k]}"] = float(np.mean(p[y == k] == k))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("own_data", type=Path)
    ap.add_argument("--recs", nargs="*", help="substrings of recording folder names (default: all)")
    ap.add_argument("--bundle", type=Path, help="HAR_final_bundle: also evaluate every seed of its locked models")
    ap.add_argument("--out", type=Path, help="write per-model rows to this CSV")
    args = ap.parse_args()

    dirs = sorted(d for d in args.own_data.iterdir() if (d / "labels.csv").exists())
    if args.recs:
        dirs = [d for d in dirs if any(r in d.name for r in args.recs)]
    data = {d.name: load_windows(d) for d in dirs}
    print("recordings:", {k: len(v[1]) for k, v in data.items()}, "labelled windows")

    models = [(n, 0, h.get_model(n)) for n in h.MODEL_NAMES]
    if args.bundle:
        models = [m for m in models if not m[0].startswith(("V5-", "V6-", "V2-"))] + list(bundle_models(args.bundle))
    rows = []
    for name, seed, m in models:
        Y, P = [], []
        row = dict(model=name, seed=seed, n_params=h.count_params(m))
        for rec, (W, y) in data.items():
            p = h.predict_batched(m, W)[0]
            row[f"acc_{rec}"] = float(np.mean(p == y))
            Y.append(y); P.append(p)
        row.update(scores(np.concatenate(Y), np.concatenate(P)))
        rows.append(row)
    df = pd.DataFrame(rows)
    show = ["model", "seed", "n", "accuracy", "macro_f1"] + [c for c in df if c.startswith("recall_")]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 3):
        print(df[show].sort_values("accuracy", ascending=False).to_string(index=False))
        if args.bundle:
            print("\nmean over seeds:")
            print(df.groupby("model")[["accuracy", "macro_f1"] + [c for c in df if c.startswith("recall_")]]
                  .mean().sort_values("accuracy", ascending=False).to_string())
    if args.out:
        df.to_csv(args.out, index=False)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
