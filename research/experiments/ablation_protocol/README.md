# HAR input feature ablation — TA feedback
**Run status:** the full 24-fit retraining study has NOT run yet (local CPU only; connected Colab unavailable). All 8 tiny CPU smoke configurations completed successfully. Smoke values are not reportable. A separate seed-0 diagnostic on all 1,400 validation windows has been measured from the existing trained checkpoints (no retraining), and is not a replacement for the requested ablation.

## Run the real experiment in Colab
1. Open HAR_feature_ablation.ipynb in Google Colab.
2. Choose a T4/L4 GPU runtime and Run all. It attempts to download UCI HAR from the official archive; if download fails, upload the same UCI zip used for our previous work.
3. The final cell downloads HAR_feature_ablation_results.zip, which includes all 24 runs, summary.csv (+ mean, SD, worst seed), paired_deltas.csv, confusion_mean.csv, per-seed predictions, learning curves, plot, and weights.
Same-session reruns skip completed runs after checking the exact protocol fingerprint. No Drive mount required. If interrupted, retain the output directory (or download partial zip), and do not report incomplete means as final.

CLI alternative:
python har_feature_ablation.py --dataset /path/to/uci.zip --out results
Use --smoke with a separate output directory to verify execution. --allow-cpu enables full CPU run (slow).

## Scientific protocol
- Training subjects 1,5,6,7,8,11,14,15,17,19,21,25,26,27,28,29,30 (5952 windows), validation subjects 3,16,22,23 (1400 windows). Test labels/samples never loaded. Raw 9x128 channels in original order.
- Training-only channel z-score. Mask exactly one group (3 normalized channels = 0) in both training and validation, preserving other channels exactly. Same fixed nine-input architecture, parameter count and theoretical MACs; zero masking is an information ablation, not a FLOP/latency reduction.
- Original selected CNN (3 residual blocks, k7, exp dilation 1/2/4, width 67, dropout .1): 99,702 parameters, 12,607,122 MACs. Original 2-layer mean-pooled LSTM (width 89, dropout 0): 100,220 parameters, 12,577,302 MACs. Both 6 outputs. Same original training function copied from notebook (AdamW lr .002, batch 256, 150 max epochs, early stop 25, scheduler patience 8, dropout as originally selected, label smoothing .05, grad clip 1). Seeds 0,1,2 for each group, fresh weights every fit. Full baseline retrained alongside masked models for paired deltas.
- Validation Macro-F1 primary; accuracy, per-class F1, mean confusion matrix, paired percentage-point differences relative to full input. Mean and sample SD across seeds. No tuning using held-out official test.
- Body and total acceleration are derived from the same sensor and partially redundant; the experiment tests marginal availability of a feature group, not causality or independence of physical sensors.
- Existing origin full baseline three-seed val F1: CNN 0.92998866, LSTM 0.91583477.
- Inference-only diagnostic (existing seed-0 weights, full actual validation): CNN full .937515, no gyro .854915, no body acc .701363, no total acc .622009; LSTM full .921924, no gyro .876011, no body acc .480576, no total acc .452965. This tests sensitivity of already-trained models to missing input, NOT expected performance after retraining.

## Contents
- HAR_feature_ablation.ipynb: self-contained Colab notebook, no manual editing.
- har_feature_ablation.py: same experiment in CLI format.
- inference_only_diagnostic.py and CSV: preliminary diagnostic (requires original model directory).
- smoke/: tiny 96 training + 96 validation samples, one epoch, one seed, all 8 mask/model conditions checked. NOT research results.
- smoke.log, inference_only.log: actual execution logs.
