"""Add the teammate's locked optimized models (HAR_final_bundle) to the app, next to the existing ones.

Usage:
    python hf_space/add_optimized_models.py path/to/HAR_final_bundle [--seed 0]

Copies one seed of each model in locked_models.json into hf_space/assets/ as <name>_seed<k>.pt,
adds (or replaces) its entry in assets/manifest.json, then checks that every model loads strictly
and returns 6 class probabilities. The bundle's normalization, channels and classes must match the app.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
# Locked test Macro-F1 (mean over 3 seeds), from the teammate's outputs/final_results/test_summary.csv
REPORTED_TEST_F1 = {"V5 CNN": 0.9292, "V6 CNN": 0.9361, "V2 LSTM": 0.9220}


def entry_for(spec: dict, f: dict) -> dict:
    ent, v = spec["entry"], spec["version"]
    name = spec["name"].replace(" ", "-")                 # "V5 CNN" -> "V5-CNN"
    if v == "V5":
        arch = dict(json.loads(ent["mode"][len("auto:"):]), base_family="cnn")
        import torch
        sd = torch.load(Path(spec["_dir"]) / f["file"], map_location="cpu", weights_only=True)
        family, width = "v5_search", int(sd["stem.0.weight"].shape[0])
    elif v == "V6":
        family, width, arch = "v6_harmodel", ent["width"], dict(ent["config"], base_family="cnn")
    elif v == "V2":
        assert ent["mode"] == "pair_temporal", ent["mode"]
        # V1 LSTM encoder (2 layers, hidden 89, mean pooling) + temporal-statistics Sit/Stand corrector
        family, width = "v2_pair_refit", 89
        arch = dict(mode="temporal", encoder=dict(cell="lstm", num_layers=2, pooling="mean", dropout=0.0))
    else:
        raise ValueError(f"unknown version {v}")
    return dict(name=name, file=f"{name}_seed{f['seed']}.pt", seed=f["seed"], family=family, arch=arch,
                window=128, width=width, n_params=ent["n_params"], macs=ent["macs"], val_f1=f["val_f1"],
                test_f1_mean_over_seeds=REPORTED_TEST_F1.get(spec["name"]), source=f"teammate {v} (locked)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    lock = json.loads((args.bundle / "locked_models.json").read_text())
    for spec in lock:
        assert spec["channels"] == manifest["channels"] and spec["classes"] == manifest["activities"], spec["name"]
        for k in ("mean", "std"):
            np.testing.assert_allclose(spec["normalization"][k], manifest[f"norm_{k}"], atol=1e-6, rtol=0)
        spec["_dir"] = str(args.bundle / spec["directory"])
        f = next(x for x in spec["entry"]["files"] if x["seed"] == args.seed)
        e = entry_for(spec, f)
        shutil.copy2(Path(spec["_dir"]) / f["file"], ASSETS / e["file"])
        manifest["models"] = [m for m in manifest["models"] if m["name"] != e["name"]] + [e]
        print(f"added {e['name']:<8} {e['family']:<14} params={e['n_params']:,} val_f1={e['val_f1']:.4f}")
    (ASSETS / "manifest.json").write_text(json.dumps(manifest, indent=1))
    check = ("import numpy as np, torch, har_core as h\n"
             "for n in h.MODEL_NAMES:\n"
             "    p = torch.softmax(h.get_model(n)(torch.randn(2, 9, 128)), 1).detach().numpy()\n"
             "    assert p.shape == (2, 6) and np.allclose(p.sum(1), 1)\n"
             "print('models load OK:', h.MODEL_NAMES)\n")
    subprocess.run([sys.executable, "-c", check], cwd=HERE, check=True)
    print("restart the app to use the new models")


if __name__ == "__main__":
    main()
