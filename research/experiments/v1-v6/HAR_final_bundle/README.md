# HAR locked final evaluation

Run once on Colab T4/L4. No training, model selection, or checkpoint replacement.

```python
!unzip -o /content/HAR_final_bundle.zip -d /content/
!python -u /content/HAR_final_bundle/har_final_evaluation.py --data /content/HAR_project_V2/data
```

If the previous dataset folder is missing, the evaluator downloads UCI HAR from its official archive. No Drive mount is required. For a no-data check, append `--smoke` (this does not evaluate the test set).

Output: `/content/HAR_final_bundle/HAR_FINAL_results.zip`.

Three fixed models, seeds 0,1,2: V5 CNN (latency-oriented), V6 CNN (accuracy-oriented), V2 LSTM. Weights copied directly from the supplied AUTO and V6 ZIPs. The exact network definitions come from the associated search scripts. Original train/validation/test split and train-only normalization are retained. Each checkpoint's validation Macro-F1 must reproduce within 0.005 before any official test labels are read. A lock file prevents accidental repeated test evaluation into the same output directory. If the run fails after the lock is written, retain all partial outputs and investigate the error rather than clearing the lock or tuning against test scores.

Reports: per-seed and aggregate test metrics, per-activity F1, confusion counts and figures, test predictions, subject-level metrics, descriptive paired subject-cluster bootstrap, CPU/GPU batch-one synchronized FP32 latency, available training curves, environment and checkpoint hashes. Historical V1 baseline results are included separately; SVM/LogReg and V1 models are not rerun or rebenchmarked. The V1 test set was already evaluated earlier. This is a final evaluation of locked optimized models, not a never-before-viewed test set. Mean single-model metrics and ensemble metrics are separate. Bootstrap intervals reflect resampling of nine test subjects, not independent training randomness. No final official test run has been done during packaging.

Validation of this bundle: all nine original checkpoints were loaded strictly and passed synthetic forward checks on CPU. Real-data validation preflight, final test evaluation, and Colab GPU latency have not yet been run. The teammate's original notebook/app is unchanged; integration remains a separate step after the result archive is available.
