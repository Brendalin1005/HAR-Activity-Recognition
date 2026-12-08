# HAR V2 — validation-only optimization (2026-11-30)

## What changed
This is a standalone follow-up to the original HAR project, not a replacement of the original notebook. It uses the selected V1 CNN/LSTM checkpoints (seeds 0, 1, 2) and fits compact classification-head candidates on the same 17 training subjects. The encoders are frozen during fitting. The official test set is never loaded by V2.

- Six-class head refit: pooled embeddings, optionally augmented with window statistics (mean/log standard deviation, minima/maxima, average temporal difference and early/late mean difference). Train-only standardization is folded into the linear head.
- Sitting/Standing binary correction: fit only on training Sit/Stand examples, interpolate the learned conditional logit with the original one; preserve their joint score mass, leave other activity logits unchanged.
- Same search for CNN and LSTM: 3 statistics modes, 4 regularization values; two blending weights for six-class refits and four for pair corrections. 72 candidates + original V1, 3 seeds per family. Selection uses only mean validation Macro-F1.
- Total model size remains approximately 100k parameters. Only the compact heads are newly fitted; this is not end-to-end retraining.

## Results (mean of seeds 0, 1, 2; validation, not test)

| Model | V1 F1 | Selected V2 F1 | Delta pp | V1 params | V2 params |
|---|---:|---:|---:|---:|---:|
| CNN | 0.929989 | 0.931053 | +0.106 | 99,702 | 99,770 |
| LSTM | 0.915835 | 0.925563 | +0.973 | 100,220 | 100,364 |

CNN winner: pair_head_only_C0.1_blend0.25.
LSTM winner: pair_temporal_C10_blend0.75.

The selected LSTM improves all three seeds. CNN improves two seeds, ties one, but its very small mean improvement should not be considered statistically significant. Validation has only four people and many candidate settings were compared. Both selected models were reloaded and checked against fitted validation logits.

## CPU latency (same local CPU, not the original Colab Xeon)
Batch 1, single thread, 500 calls, median in milliseconds:
- CNN V1: 0.857; CNN V2: 1.025.
- LSTM V1: 1.422; LSTM V2: 1.642.
- The small CNN accuracy gain comes with a latency penalty. Consider keeping CNN V1 for strict low-latency deployment and presenting CNN V2 as an accuracy-oriented variant. V2 CNN is still faster than V2 LSTM in this local benchmark.

## Run
1. Unzip this archive. It contains the six required V1 checkpoints and the original split/normalization records, so the original large ZIP is not needed.
2. Run the notebook `har_v2_optimization.ipynb` from its extracted folder (the folder containing `outputs/`). On Colab, upload the folder to Drive, mount Drive, and set the first cell's PROJECT path to that folder (or change the working directory using %cd). Either CPU or GPU works. The public UCI HAR data downloads on the first run if not already available.
3. Alternatively, in a Python environment with torch, numpy, pandas, scikit-learn and threadpoolctl, run `python har_v2_optimization.py` from the extracted folder. Environment variables HAR_PROJECT_DIR, HAR_DATA_DIR and HAR_V2_OUT can override paths.
4. Results and model weights are written to outputs_v2/. The code was executed using the equivalent Python script; the notebook itself is provided with clear, rerunnable cells.

## Files
- `har_v2_optimization.ipynb`: complete optimization logic (validation only).
- `har_v2_optimization.py`: equivalent executed script.
- `outputs_v2/validation_per_seed.csv`: all 438 runs (including the original checkpoints and candidate head fits; these are not 438 end-to-end neural training runs).
- `outputs_v2/validation_summary.csv`: per-family candidate means and class metrics.
- `outputs_v2/selection.json`: selected variants and improvements.
- `outputs_v2/models/`: selected CNN and LSTM checkpoints for each seed, with manifest.
- `outputs_v2/cpu_latency_local.csv` and `cpu_benchmark_env.json`: local latency and counted conv/RNN/linear MACs (elementwise statistics and pair correction ops excluded from MACs but included in latency).
- `outputs/runs/`: original V1 checkpoints and metadata needed for reproducibility.
- `baseline_v1/results/`: original fixed split and normalization.

## Integration / remaining work
Do not report V2 test scores until optimization decisions are finalized. Integrate the selected head architecture into the original project's model factory/export and the phone app before a final controlled test/latency run; the phone app was not included in the original uploaded ZIP, and the V2 manifest is not directly compatible with it. This does not overwrite the original V1 notebook or outputs. The V1 test results were already observed before V2 development; disclose that history. The V2 result is a validation improvement, not a claim of improved held-out test performance. Compare both candidates and verify the latency trade-off when you run the final GPU experiments.
