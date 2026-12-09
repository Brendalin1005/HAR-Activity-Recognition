"""Copy the models exported by the notebook (Section 12.4) into the app.

Usage (from the Project folder or anywhere):
    python hf_space/sync_model.py                      # default source: Project/outputs/models
    python hf_space/sync_model.py path/to/outputs/models

What it does:
  1. reads <source>/manifest.json (architectures, widths, normalization stats, gravity reference);
  2. refuses exports from a QUICK smoke-test run;
  3. replaces the *.pt files and manifest.json in hf_space/assets/;
  4. imports the app core in a fresh process and checks that every model loads and produces 6 class
     probabilities, so a broken export is caught before the app is restarted.
Restart the app afterwards (see README.md) to serve the new models.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "research" / "outputs" / "models"
    manifest_path = src / "manifest.json"
    if not manifest_path.exists():
        sys.exit(f"{manifest_path} not found - run the notebook (Section 12.4 exports the models) first")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("quick"):
        sys.exit("refusing to deploy: this export comes from a QUICK smoke-test run (models trained for 3 epochs)")
    files = [e["file"] for e in manifest["models"]]
    missing = [f for f in files if not (src / f).exists()]
    if missing:
        sys.exit(f"weight files listed in the manifest are missing: {missing}")

    ASSETS.mkdir(exist_ok=True)
    for old in ASSETS.glob("*.pt"):          # drop weights of previously deployed models
        old.unlink()
    for f in files:
        shutil.copy2(src / f, ASSETS / f)
    shutil.copy2(manifest_path, ASSETS / "manifest.json")

    check = (
        "import numpy as np, torch, har_core as h\n"
        "for n in h.MODEL_NAMES:\n"
        "    m = h.get_model(n)\n"
        "    p = torch.softmax(m(torch.zeros(2, 9, 128)), 1).detach().numpy()\n"
        "    assert p.shape == (2, 6) and np.allclose(p.sum(1), 1)\n"
        "print('models load OK:', h.MODEL_NAMES)\n"
    )
    subprocess.run([sys.executable, "-c", check], cwd=HERE, check=True)
    print(f"synced from {src} (exported {manifest['created']}, cache_version {manifest['cache_version']}):")
    for e in manifest["models"]:
        print(f"  {e['name']:<12} {e['family']:<5} width={e['width']:<4} params={e['n_params']:,} "
              f"val_f1={e['val_f1']:.4f} test_f1(mean over seeds)={e['test_f1_mean_over_seeds']:.4f}")
    print("restart the app to use the new models")


if __name__ == "__main__":
    main()
