# Contributing

1. Read [AGENTS.md](AGENTS.md) for experimental invariants and [Data and evaluation](docs/DATA_AND_EVALUATION.md).
2. Create a descriptive branch, e.g. `experiment/phone-walking-robustness` or `fix/recorder-quality-check`.
3. Make a scoped change. Do not edit historical metrics or rename checkpoint IDs. Include new experiment metadata and results instead.
4. Run asset verification and automated tests from the repository root:
   ```bash
   python scripts/verify_assets.py
   python -m pytest -q hf_space/tests
   ```
5. Open a PR with the reason, changed components, evidence, test result and limitations. For training changes include the record described in [experiment registry](docs/EXPERIMENTS.md).
6. Merge via review; update CHANGELOG and VERSION for a software release. No raw personal recordings, credentials or temporary dashboard links in commits.
