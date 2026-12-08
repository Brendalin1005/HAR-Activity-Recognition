# HAR V8 — hierarchical motion and activity classification

## Run on Colab (T4 or CPU)
V8 reuses the V7 E0 weights; it does **not** retrain the CNN/LSTM backbone. The expensive V7 training does not need to be repeated. Upload these three ZIPs to the Colab files sidebar:
- HAR_V8_Training.zip (this package)
- HAR_real_data_v1.zip (teammate data/code)
- HAR_V7_results.zip (your completed V7 outputs; rename HAR_V7_results(1).zip if needed)

Run:

```python
import subprocess, shutil
for f in ["HAR_V8_Training.zip", "HAR_real_data_v1.zip", "HAR_V7_results.zip"]:
    subprocess.run(["unzip", "-oq", "/content/" + f, "-d", "/content"], check=True)
subprocess.run(["python", "/content/HAR_V8/run_v8.py", "--smoke"], check=True)
subprocess.run(["python", "/content/HAR_V8/run_v8.py"], check=True)
shutil.make_archive("/content/HAR_V8_results", "zip", "/content", "HAR_V8_results")
from google.colab import files
files.download("/content/HAR_V8_results.zip")
```

Smoke uses synthetic inputs and does not produce deployable models. Full run uses cached UCI HAR at /content/uci_har if present and downloads the official dataset otherwise. Can use --data to point to existing extracted data. If rerunning after an interruption, use a different --out path (or remove only the incomplete new output directory after checking contents). The smoke output has the _SMOKE suffix; do not submit it.

## Method
Previous V7 E6 augmentation improved UCI validation but lowered walking recall on the three clean phone sessions. V8 is an alternative targeted at the observed failure mode: walking mistaken for static activities or stairs. V6 CNN and LSTM-100k E0 models are matched controls from the V7 archive. Each of their three seeds is held fixed across eight variants (48 validation evaluations). A logistic motion gate is fitted on the 17 UCI train subjects only, using four log RMS features (body accel, gyroscope, and their first differences); one version uses clean windows only and one adds scaled dynamic windows. A 3-way gait expert is fitted on dynamic UCI classes and moderate training-only augmentation; it uses 12 normalized rotation-resistant directional energy / vector autocorrelation features. No phone labels, raw phone data, or official UCI test data are used in fitting or selection.
- H0: unmodified V7 E0 control.
- H1/H2: clean gate blended at 0.5/1.0.
- H3/H4: light-motion-trained gate blended at 0.5/1.0.
- H5: light gate 0.5 + gait expert 0.25.
- H6: light gate 1.0 + gait expert 0.25.
- H7: light gate 1.0 + gait expert 0.5.

Dynamic probability is blended with the backbone's summed dynamic-class probability. Conditional probability within the dynamic group optionally blends with the gait expert; static conditional probabilities remain unchanged. No hard class mask; all six activities are always available. Gate-only adds 5 learned scalars, gate plus gait adds 44. Feature calculation has inference overhead; actual batch-one CPU latency is measured. MAC count of the backbone is reported separately, not misrepresented as full wrapper compute.

Select per architecture with same subject-wise UCI validation split, scoring 0.6 clean macro-F1 + 0.4 minimum of the two synthetic-shift dynamic macro recalls. Clean F1 and static macro recall must stay within one percentage point of H0. Retain H0 when no eligible variant improves the score. Report all seeds; do not select a seed based on phone data.

Only the existing 3 clean recordings (145053, 153410, 154138; 320 labeled windows, 91 walking) are evaluated after selection lock; none of the 4 other recordings are loaded. Phone results are exploratory and the same person informed design, not an independent final test. No stairs in the phone set; do not claim stair robustness from it. Obtain new independent participant recordings for confirmation.

## Return HAR_V8_results.zip
- LOCKED_SELECTION.json, validation_summary.csv, validation_per_seed.csv.
- phone_per_seed.csv, phone_summary.csv: mean/std/worst seed of Walking plus static class recall.
- phone_confusion.csv: exact counts including errors to stairs/standing.
- baseline_parity.csv: comparison of recalculated H0 phone metrics to V7 E0.
- cpu_latency.csv, deploy/ (selected checkpoint weights and manifest patch).
- config.json.

After reviewing results, install into a COPY of the app code (do not overwrite production directly):
```bash
python /content/HAR_V8/install_v8.py /content/HAR_V8_results/deploy /content/HAR_real_data_v1/code
```
Installer verifies model compatibility and forward passes on a temporary app clone before updating the given copy. If H0 won, selected entry explicitly retains H0 rather than claiming a hierarchy gain.

## Verification
Archive inputs and the six existing E0 checkpoint paths were verified locally; Python syntax checks passed. PyTorch is absent from local execution environment, so run the synthetic smoke test in Colab before the main run. Results must be assessed before deployment. V8 is an experiment, not a guaranteed real-world improvement.
