# HAR dashboard integration — V18/V21/V22 CNNs
This is the deployable integration bundle, not a training-results archive. Tested against the original HAR_project_v2/hf_space app (same har_core.py as the Dec03 recording export).
## Install
1. Unzip this bundle. Stop the running app before installing.
2. Activate the same Python environment used to run the app (PyTorch and app requirements installed).
3. Run from the unzipped bundle directory:
   python install_dashboard_models.py --app /absolute/path/to/HAR_project_v2/hf_space
   On Windows, quote a path with spaces. Optional --seed 0 installs just seed 0 of each version on a fresh app; default installs all three seeds for all four variants. Re-running does not remove existing models.
4. Restart the existing app normally via START_APP.md. Open the recorder and select All models. Use the full dashboard (not the owner's models-only filtered dashboard).
The installer preserves existing models and settings, backs up har_core.py + manifest.json + overwritten files, and rolls back changes on an installation test failure. It makes two small har_core.py changes: add a manifest family builder and bypass global UCI normalization only for these new raw-input wrappers. The bundled model-specific mean and std are used instead. Hybrid input is built from raw 9-channel windows, never from UCI-normalized input. No random rotation is applied at inference. No changes to calibration, filtering, label semantics, or recorder/dashboard HTML are required. Model names are generated via the manifest.
## Models
- V18-Clean-CNN-s0/s1/s2: Dec03-only rotation training.
- V21-Clean-Hybrid-CNN-s0/s1/s2: Dec03-only hybrid.
- V22-Mixed-Rotation-CNN-s0/s1/s2: balanced mixed-domain rotation.
- V22-Mixed-Hybrid-CNN-s0/s1/s2: balanced mixed-domain hybrid (recommended candidate).
## If the current app differs
The installer checks the source anchors and manifest format before making changes. If it reports that the source differs, do not overwrite the newer app. Integrate manually: copy phone_models_v22.py into the app, copy weights/*.pt into assets/, merge model_entries.json into manifest.models by name, and in _builder(e) add family phone_cnn_v22 returning PhoneCNN(DilatedResCNN,e["width"],e["arch"]["in_ch"],e["arch"]["mode"]). In predict_windows, pass raw float32 windows to models with takes_raw_windows=True; keep the prior normalization path for every other model. The script contains the exact two replacement snippets for reference.
## Verification
On a local copy of the original app, all 12 checkpoints loaded strictly, probability outputs had shape (N,6), and the full run_pipeline predictions on Dec03 sessions 173318 and 173818 matched the training evaluation CSVs exactly: 12 x 328 = 3936 matching labelled-window predictions. No live remote deployment was performed. If you have a newer app, run the install smoke test and a known labelled session before recording.
## Independent phone testing
Keep the new sessions out of training. Use stable standing calibration at the start (first 10 s), phone snug on front waist with screen facing out, and guided labels for all six activities, including stairs. Record a new participant and note device/placement/orientation. Use enough get-ready time to change activities safely. Optionally repeat with changed orientation/placement; do not rotate the phone during initial calibration unless that is the intended test protocol. Export each complete recording folder (acc.csv, gyro.csv, labels.csv, meta.json, predictions.csv and raw payload if available). Keep the complete raw recording, not only dashboard screenshots. 
