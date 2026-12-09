# Verification of v0.1.0

Local CPU verification of the current versioned snapshot:

| Check | Result |
|---|---|
| SHA-256 checkpoint inventory | 39 verified |
| Manifest references | 14 active; 39 archive; 14 pre-V9 |
| Core software tests | 7 passed, 1 skipped |
| Recorder and monitor integration tests | 12 passed |
| Total | 19 passed, 1 skipped |

The core suite includes strict loading and inference for all 14 active models, generic CSV/ZIP, Sensor Logger (iOS/Android), phyphox, axis calibration and error handling. Recorder tests cover invalid data, token authorization, lifecycle, history persistence/deletion and orientation/quality warnings.

The UCI round-trip check requires both `data/uci_har_cache.npz` and `colab_runs/full/outputs/results/splits.json`. These were not available in the local verification environment, so the test is explicitly skipped rather than counted as passed.

## Local commands actually used

```bash
python scripts/verify_assets.py
python hf_space/tests/test_core.py
python hf_space/tests/test_recorder.py
```

CPU environment: Python 3.12, PyTorch 2.5.1+cpu, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, FastAPI 0.141.1, HTTPX 0.28.1. These are observed local verification versions, not the historical GPU training environment or a fully pinned production lockfile.

The repository provides a GitHub Actions pytest workflow; it has not yet executed on GitHub. No GPU retraining, live public-tunnel deployment test or independent personal-data evaluation was performed in this software release.
