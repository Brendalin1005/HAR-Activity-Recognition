"""Edge-deployment study: can the active HAR models run on a phone or small device?

For every model in demo/hf_space/assets/manifest.json (the 14 active dashboard models) this script:
  1. loads the checkpoint exactly as the app does (har_core.get_model, strict loading);
  2. wraps it so the deployed graph takes RAW 9x128 windows (UCI normalization is folded in
     for the V1 baselines; the V18/V21/V22 PhoneCNN wrappers already take raw windows);
  3. exports it to ONNX (FP32) and checks it against PyTorch;
  4. quantizes the ONNX model to INT8 weights (onnxruntime dynamic quantization);
  5. reports parameters, file size, batch-1 single-thread CPU latency, and how often the
     ONNX FP32 / INT8 models agree with the original PyTorch prediction.

It only READS existing checkpoints. It does not retrain, does not change demo/hf_space/, the
manifests, or any historical metric. All outputs go to experiments/edge_deployment/results/.

Input windows
  - Default: synthetic recordings built with har_core.make_synthetic_recording (no personal
    data; signals are simplistic, so agreement is the main metric, not accuracy).
  - Optional: --recording DIR (repeatable) pointing at an authorized team export in the
    "generic" format (acc.csv, gyro.csv, optional labels.csv, optional meta.json with perm/sign).
    Raw recordings must never be committed; only the aggregate CSV is written.

Usage (from the repository root):
    python -m pip install onnx onnxruntime onnxscript
    python research/experiments/edge_deployment/edge_benchmark.py
    python research/experiments/edge_deployment/edge_benchmark.py --recording /path/to/export --runs 500
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# Find the repository root by walking up until the dashboard app is found, so the script works
# whether this folder sits in experiments/ or research/experiments/ (the repo layout changed in Dec 2026).
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "demo" / "hf_space").exists() or (p / "hf_space").exists())
APP = ROOT / "demo" / "hf_space" if (ROOT / "demo" / "hf_space").exists() else ROOT / "hf_space"
sys.path.insert(0, str(APP))

import torch  # noqa: E402
from torch import nn  # noqa: E402

import har_core as h  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
SEGMENTS = (("STANDING", 20), ("WALKING", 30), ("WALKING_UPSTAIRS", 20), ("WALKING_DOWNSTAIRS", 20),
            ("SITTING", 20), ("LAYING", 20))


class RawWindowModel(nn.Module):
    """Deployable graph: raw (N, 9, 128) window -> class probabilities."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.raw = bool(getattr(model, "takes_raw_windows", False))
        self.register_buffer("mean", torch.from_numpy(h.NORM_MEAN.reshape(1, 9, 1).copy()))
        self.register_buffer("std", torch.from_numpy(h.NORM_STD.reshape(1, 9, 1).copy()))

    def forward(self, x):
        if not self.raw:
            x = (x - self.mean) / self.std
        return torch.softmax(self.model(x), dim=1)


def explicit_same_padding(module: nn.Module) -> nn.Module:
    """Replace Conv1d(padding="same") by the identical explicit zero padding.

    The classic ONNX exporter writes padding="same" as auto_pad=SAME_UPPER, which onnxruntime rejects for dilated
    convolutions. PyTorch's "same" pads left = d*(k-1)//2 and right = the rest, so an explicit pad gives
    bit-for-bit the same outputs. Works on a copy; the app's cached models are untouched.
    """
    module = copy.deepcopy(module)
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Conv1d) and child.padding == "same":
                tot = child.dilation[0] * (child.kernel_size[0] - 1)
                left = tot // 2
                child.padding = (0,)
                child._reversed_padding_repeated_twice = [0, 0]
                setattr(parent, name, nn.Sequential(nn.ConstantPad1d((left, tot - left), 0.0), child))
    return module


def synthetic_windows(seeds=(0, 1, 2)):
    Ws, ys = [], []
    for s in seeds:
        d = h.make_synthetic_recording(Path(tempfile.mkdtemp()) / f"syn{s}", segments=SEGMENTS, seed=s)
        W, y = windows_from_dir(d)
        Ws.append(W), ys.append(y)
    return np.concatenate(Ws), np.concatenate(ys)


def windows_from_dir(d: Path):
    d = Path(d)
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    if meta:   # synthetic recording written by har_core.make_synthetic_recording (carries perm/sign)
        rec = h.load_phone_recording(d, "generic")
        W, centers = h.preprocess_recording(rec, tuple(meta.get("perm", (0, 1, 2))), tuple(meta.get("sign", (1, 1, 1))))
    else:      # team export: same loading call as demo/hf_space/evaluate_real_data.py
        files = [str(d / f) for f in ("acc.csv", "gyro.csv", "labels.csv") if (d / f).exists()]
        rec, _ = h.load_recording(h.collect_files(files), "generic", "android")
        W, centers = h.preprocess_recording(rec)
    if (d / "labels.csv").exists():
        import pandas as pd
        y = h.labels_at(h.parse_labels(pd.read_csv(d / "labels.csv")), centers)
    else:
        y = np.full(len(W), -1)
    return W.astype(np.float32), y


def median_ms(fn, x, runs):
    for _ in range(20):
        fn(x)
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(x)
        t.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", action="append", default=[], help="authorized export dir (generic format)")
    ap.add_argument("--runs", type=int, default=300, help="timed batch-1 calls per model")
    ap.add_argument("--models", nargs="*", default=None, help="subset of manifest model names")
    args = ap.parse_args()

    try:
        import onnx  # noqa: F401
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError:
        sys.exit("Install the export tools first: python -m pip install onnx onnxruntime onnxscript")

    torch.set_num_threads(1)
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1

    if args.recording:
        parts = [windows_from_dir(d) for d in args.recording]
        W = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
        source = f"{len(args.recording)} authorized recording(s)"
    else:
        W, y = synthetic_windows()
        source = "synthetic recordings (har_core.make_synthetic_recording, seeds 0-2)"
    labeled = y >= 0
    print(f"{len(W)} windows from {source}")

    onnx_dir = OUT / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in (args.models or h.MODEL_NAMES):
        net = RawWindowModel(explicit_same_padding(h.get_model(name))).eval()
        x1 = torch.from_numpy(W[:1])
        with torch.no_grad():
            p_torch = net(torch.from_numpy(W)).numpy()
        top_torch = p_torch.argmax(1)
        with torch.no_grad():   # sanity: explicit padding must not change the original model's output
            p_orig = RawWindowModel(h.get_model(name)).eval()(torch.from_numpy(W)).numpy()
        assert np.abs(p_orig - p_torch).max() < 1e-5, f"{name}: padding rewrite changed outputs"

        fp32 = onnx_dir / f"{name}.onnx"
        kw = dict(input_names=["window"], output_names=["probs"],
                  dynamic_axes={"window": {0: "n"}, "probs": {0: "n"}}, opset_version=17)
        try:   # newer PyTorch defaults to the dynamo exporter; the classic TorchScript one handles every model here
            torch.onnx.export(net, x1, fp32, dynamo=False, **kw)
        except TypeError:   # older PyTorch without the dynamo argument
            torch.onnx.export(net, x1, fp32, **kw)
        int8 = onnx_dir / f"{name}.int8.onnx"
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)

        res = {"model": name, "params": h.count_params(net.model)}
        with torch.no_grad():
            res["torch_fp32_ms"] = median_ms(lambda a: net(a), x1, args.runs)
        for tag, path in (("onnx_fp32", fp32), ("onnx_int8", int8)):
            sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            run = lambda a, s=sess: s.run(None, {"window": a})[0]  # noqa: E731
            p = np.concatenate([run(W[i:i + 256]) for i in range(0, len(W), 256)])
            res[f"{tag}_kb"] = round(path.stat().st_size / 1024, 1)
            res[f"{tag}_ms"] = median_ms(run, W[:1], args.runs)
            res[f"{tag}_agree_pct"] = round(100 * float((p.argmax(1) == top_torch).mean()), 2)
            res[f"{tag}_max_prob_diff"] = float(np.abs(p - p_torch).max())
            if labeled.any():
                res[f"{tag}_acc_pct"] = round(100 * float((p.argmax(1)[labeled] == y[labeled]).mean()), 2)
        if labeled.any():
            res["torch_acc_pct"] = round(100 * float((top_torch[labeled] == y[labeled]).mean()), 2)
        rows.append(res)
        print(f"{name:28s} {res['params']:>7d} params | ONNX {res['onnx_fp32_kb']:>6.1f} KB -> INT8 "
              f"{res['onnx_int8_kb']:>6.1f} KB | {res['onnx_fp32_ms']:.3f} -> {res['onnx_int8_ms']:.3f} ms | "
              f"INT8 agrees {res['onnx_int8_agree_pct']:.1f}%")

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "edge_summary.csv", index=False)
    env = {"source": source, "n_windows": int(len(W)), "runs": args.runs, "threads": 1, "batch": 1,
           "python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
           "torch": torch.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__}
    (OUT / "environment.json").write_text(json.dumps(env, indent=1))
    print(f"\nWrote {OUT / 'edge_summary.csv'} and environment.json. ONNX files are in {onnx_dir} (not committed).")


if __name__ == "__main__":
    main()
