"""Verify published model checkpoints and manifest references (standard library only)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "demo/hf_space" / "assets"
LOCK = ASSETS / "SHA256SUMS"
CHANNELS = [f"{group}_{axis}" for group in ("body_acc", "body_gyro", "total_acc") for axis in "xyz"]
ACTIVITIES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]


def verify() -> None:
    expected = {}
    for line in LOCK.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if name in expected or Path(name).name != name or len(digest) != 64:
            raise ValueError(f"Invalid checksum entry: {name}")
        expected[name] = digest
    actual = {p.name for p in ASSETS.glob("*.pt")}
    if set(expected) != actual:
        raise ValueError(f"Checkpoint inventory mismatch: {set(expected) ^ actual}")
    for name, digest in expected.items():
        if hashlib.sha256((ASSETS / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    for path in sorted(ASSETS.glob("manifest*.json")):
        manifest = json.loads(path.read_text())
        if manifest["fs"] != 50 or manifest["win"] != 128 or manifest["activities"] != ACTIVITIES or manifest["channels"] != CHANNELS:
            raise ValueError(f"Unexpected sensor contract: {path.name}")
        names = set()
        for entry in manifest["models"]:
            if entry["name"] in names or entry["file"] not in expected or entry["n_params"] <= 0:
                raise ValueError(f"Invalid model entry: {path.name}: {entry['name']}")
            names.add(entry["name"])
        print(f"{path.name}: {len(names)} model references verified")
    print(f"Verified SHA-256 for {len(expected)} checkpoints")


if __name__ == "__main__":
    verify()
