# Edge deployment study

**Question:** can the active HAR models run directly on a phone or small embedded device, and what does compressing them cost?

The dashboard currently runs every model on a laptop server. A real activity tracker would run on the device itself, where memory, battery and latency matter. This study exports the 14 active dashboard models to [ONNX](https://onnx.ai/) (a portable format that phones, browsers and microcontroller toolchains can run) and compresses them to 8-bit integer weights, then measures what changes.

## What it measures, per model

| Metric | Meaning |
|---|---|
| `params` | Trainable parameters (same count the app asserts on load) |
| `onnx_fp32_kb`, `onnx_int8_kb` | Model file size before and after INT8 weight quantization |
| `torch_fp32_ms`, `onnx_fp32_ms`, `onnx_int8_ms` | Median batch-1, single-thread CPU latency per 2.56 s window |
| `onnx_fp32_agree_pct`, `onnx_int8_agree_pct` | % of windows where the exported model predicts the same activity as the original PyTorch model |
| `*_max_prob_diff` | Largest probability difference versus PyTorch (export sanity check) |
| `*_acc_pct` | Accuracy against labels, only when the input recordings carry labels |

## Scope and rules

- **Read-only with respect to the project.** Checkpoints are loaded exactly as the app loads them (`har_core.get_model`, strict). No retraining; `demo/hf_space/`, the manifests and all historical metrics are unchanged.
- **The deployed graph takes raw 9 × 128 windows.** For the V1 baselines, UCI normalization is folded into the exported graph; the V18/V21/V22 PhoneCNN wrappers already take raw windows.
- **Default input is synthetic** (`har_core.make_synthetic_recording`, three seeds, all six activities), so no personal data is needed. Synthetic signals are simplistic: use the *agreement* columns, not accuracy, to judge quantization.
- **Optional real data:** `--recording DIR` accepts authorized team exports in the `generic` format. Raw recordings are never committed; only the aggregate CSV is written.
- Latency here is model-only on the machine that ran it (see `results/environment.json`). It excludes resampling, filtering and the 2.56 s it takes to collect a window.

## Run

From the repository root:

```bash
python -m pip install onnx onnxruntime onnxscript
python research/experiments/edge_deployment/edge_benchmark.py            # synthetic input
python research/experiments/edge_deployment/edge_benchmark.py --runs 500  # more timing runs
```

Outputs: `results/edge_summary.csv`, `results/environment.json`. Exported `.onnx` files go to `results/onnx/` and are git-ignored (they can be regenerated).

## Results

First run: 300 synthetic windows (all six activities), batch 1, one CPU thread, 300 timed calls, on an Apple-silicon
MacBook Pro (PyTorch 2.9+, ONNX Runtime; exact versions in `results/environment.json`). Full table:
`results/edge_summary.csv`.

| Model | Params | ONNX FP32 | ONNX INT8 | Latency FP32 → INT8 | INT8 agrees with PyTorch |
|---|---:|---:|---:|---:|---:|
| V1 CNN-100k | 99,702 | 403.1 KB | 127.3 KB | 0.528 → 0.218 ms | 100.0% |
| V1 LSTM-100k | 100,220 | 396.4 KB | 110.8 KB | 0.435 → 0.553 ms | 99.7% |
| V18 Clean CNN (3 seeds) | 10,026 | 55.3 KB | 41.4 KB | 0.084 → 0.062 ms | 99.0–100% |
| V21 Hybrid CNN (3 seeds) | 10,323 | 60.9 KB | 47.9 KB | 0.112 → 0.082 ms | 99.0–100% |
| **V22 Rotation CNN (3 seeds)** | 10,026 | 55.3 KB | **41.4 KB** | 0.084 → **0.062 ms** | **100%** (all seeds) |
| V22 Hybrid CNN (3 seeds) | 10,323 | 60.9 KB | 47.9 KB | 0.110 → 0.082 ms | 99.0–100% |

**Takeaways**

- **The deployed V22 model fits in about 41 KB and predicts in well under 0.1 ms** on one laptop CPU core. A new
  window arrives only every 1.28 s, so model compute is a negligible part of the budget; this leaves a very large
  margin for slower phone or microcontroller CPUs (not measured here).
- **INT8 compression is faithful:** 99–100% of windows keep the same predicted activity; the 10k V22 Rotation
  models agree on every window.
- **Compression pays off most for the 100k models** (CNN 403 → 127 KB, about 3.2× smaller and 2.4× faster). The
  10k CNNs shrink about 25%, because fixed graph overhead and the small un-quantized tensors are a larger share of
  a tiny file.
- **INT8 made the LSTM slower** (0.44 → 0.55 ms) despite a 3.6× smaller file: run-time quantization overhead
  outweighs the gain for this recurrent model at batch 1. The CNNs got faster.

**Export notes.** `padding="same"` convolutions are rewritten as the identical explicit zero padding before export
(ONNX Runtime rejects `auto_pad=SAME_*` with dilation); the script asserts the rewritten model reproduces the
original PyTorch outputs. The classic TorchScript exporter is used (`dynamo=False`); its deprecation warning and
ONNX Runtime's "pre-processing before quantization" / "unsupported type to quantize ... Slice" warnings are
expected and harmless (the Slice tensors are integer indices that are not meant to be quantized).

## Limitations

- Dynamic INT8 quantization stores weights in 8 bits and quantizes activations at run time; ONNX Runtime applies it mainly to linear, recurrent and convolution operators, so savings differ between CNN and LSTM models.
- Desktop CPU latency is a proxy; on-phone timing would need the same ONNX file run through ONNX Runtime Mobile or a browser runtime.
- Agreement on synthetic windows shows the export is faithful; it is not a new accuracy result.
