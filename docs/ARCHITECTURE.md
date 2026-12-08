# System architecture

The repository contains a research pipeline and a pre-release interactive inference application. Training is separate from inference.

```mermaid
flowchart LR
    A[UCI HAR] --> B[Subject-disjoint split]
    C[Authorized phone recordings] --> D[Session-disjoint split]
    B --> E[Training-only normalization]
    D --> E
    E --> F[Model training and validation]
    F --> G[Checkpoint and manifest]
    G --> H[Inference]
    I[Phone browser recorder] --> J[Upload and validation]
    J --> K[Resample and calibrate]
    K --> L[Filter and window]
    L --> H
    H --> M[Prediction and live dashboard]
    M --> N[Quality warnings and aggregate metrics]
```

| Component | Implementation | Responsibility |
|---|---|---|
| Training and baseline | `har_project.ipynb`, `experiments/` | Compare SVM, CNN and recurrent baselines; explore model variants |
| Frontend | `hf_space/recorder.html`, `dashboard.html` | Browser sensor recording and visualization |
| Server | `hf_space/app.py`, `recorder.py`, `monitor.py` | Gradio UI, FastAPI routes, validation, session state and storage |
| Preprocessing | `hf_space/har_core.py` | Unit/axis conversion, calibration, resampling to 50 Hz, filtering and windowing |
| Model | `hf_space/har_core.py`, `optimized_models.py`, `phone_models_v22.py` | Manifest-driven checkpoint loading, normalization, optional feature transforms, six-class predictions |
| Evaluation | `hf_space/evaluate_real_data.py`, `experiments/external_20261207/evaluate.py` | Reference activity labels, class recall and aggregate metrics |
| Model assets | `hf_space/assets/` | Active and historical manifest/checkpoint sets |

The base input is a nine-channel, 128-step window with a 64-step stride (2.56 s duration, 1.28 s hop). Channel groups are body acceleration, angular velocity, and total acceleration. All classifiers return six activity logits. V22 hybrid adds derived features internally; the raw sensor contract remains nine channels.

The dashboard is a supervised research prototype, not an unattended medical or safety-critical monitoring system. A phone must be positioned consistently and calibration/quality warnings must be reviewed. The share link is temporary; see [START_APP.md](../START_APP.md).
