"""Make synthetic recordings that resemble real phone recordings (for stress tests, never as real data).

Usage: python synthesize_recordings.py ../../own_data --recs 131529 132558 --out ../../own_data_synthetic [--seed 0]

Each output is built from one real recording, segment by segment (labelled blocks and get-ready gaps):
  - split acc into gravity (0.3 Hz low-pass) and body acc;
  - rotate gravity, body acc and gyro by a small random rotation (<= 8 deg, one per segment), so the phone sits
    slightly differently in its holder;
  - scale body acc and gyro by 0.85-1.15 (gentler or harder movement);
  - time-stretch body acc and gyro by 0.92-1.08 (slower or faster steps), then circular-shift them by a random
    offset so the step pattern does not line up with the source;
  - add small sensor noise.
Timestamps, labels and segment lengths stay those of the source recording. meta.json says synthetic=true and names
the source, and folder names start with "SYN-" so they cannot be mistaken for recordings.
"""
import argparse, json, shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation


def lowpass(x, fs, fc=0.3):
    b, a = butter(3, fc / (fs / 2))
    return filtfilt(b, a, x, axis=0, padlen=min(len(x) - 1, 3 * max(len(a), len(b))))


def segments(t, labels):
    """(start_idx, end_idx) for every labelled block and every gap between them, covering the whole recording."""
    cuts = sorted({0.0, float(t[-1]) + 1, *labels.start_s, *labels.end_s})
    idx = np.searchsorted(t, cuts)
    return [(a, b) for a, b in zip(idx[:-1], idx[1:]) if b - a > 1]


def stretch_shift(x, factor, shift):
    n = len(x)
    src = (np.arange(n) * factor) % n                      # read faster/slower, wrap around (periodic-ish motion)
    out = np.stack([np.interp(src, np.arange(n), x[:, k], period=n) for k in range(x.shape[1])], 1)
    return np.roll(out, shift, axis=0)


def synthesize(src: Path, out: Path, rng):
    acc = pd.read_csv(src / "acc.csv"); gyro = pd.read_csv(src / "gyro.csv")
    labels = pd.read_csv(src / "labels.csv")
    t = acc.t.to_numpy(); A = acc[["x", "y", "z"]].to_numpy(); G = gyro[["x", "y", "z"]].to_numpy()
    fs = 1 / np.median(np.diff(t))
    A2, G2 = A.copy(), G.copy()
    for a, b in segments(t, labels):
        seg_a, seg_g = A[a:b], G[a:b]
        grav = lowpass(seg_a, fs) if b - a > 20 else np.repeat(seg_a.mean(0, keepdims=True), b - a, 0)
        body = seg_a - grav
        R = Rotation.from_rotvec(rng.normal(size=3) / np.sqrt(3) * np.deg2rad(rng.uniform(0, 8)))
        scale, factor, shift = rng.uniform(0.85, 1.15), rng.uniform(0.92, 1.08), int(rng.integers(0, b - a))
        body = stretch_shift(body, factor, shift) * scale
        gy = stretch_shift(seg_g, factor, shift) * scale
        A2[a:b] = R.apply(grav + body) + rng.normal(0, 0.03, body.shape)
        G2[a:b] = R.apply(gy) + rng.normal(0, 0.005, gy.shape)
    out.mkdir(parents=True, exist_ok=True)
    for name, X in (("acc.csv", A2), ("gyro.csv", G2)):
        pd.DataFrame({"t": t, "x": X[:, 0], "y": X[:, 1], "z": X[:, 2]}).to_csv(out / name, index=False, float_format="%.6f")
    shutil.copy(src / "labels.csv", out / "labels.csv")
    meta = json.load(open(src / "meta.json"))
    for k in ("name", "user_agent", "model"):
        meta.pop(k, None)
    meta.update(synthetic=True, synthetic_source=src.name,
                synthetic_method="per-segment rotation <=8 deg, body/gyro scale 0.85-1.15, time stretch 0.92-1.08, "
                                 "circular shift, noise (synthesize_recordings.py)")
    json.dump(meta, open(out / "meta.json", "w"), indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data"); p.add_argument("--recs", nargs="+", required=True)
    p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    for r in args.recs:
        src = next(Path(args.data).glob(f"*{r}*"))
        out = Path(args.out) / f"SYN-{src.name.split('_')[0]}_s{args.seed}"
        synthesize(src, out, rng)
        print("wrote", out)


if __name__ == "__main__":
    main()
