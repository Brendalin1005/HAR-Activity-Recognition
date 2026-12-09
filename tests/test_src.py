"""Tests for the course-submission entry points in src/ (run: python -m pytest -q tests)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config as C  # noqa: E402
import model as M  # noqa: E402
import utils as U  # noqa: E402
from main import predict_recording  # noqa: E402


@pytest.mark.parametrize("name", ["cnn", "lstm"])
def test_param_matching_and_contract(name):
    net, width, n = M.build_model(name)
    assert abs(n - C.PARAM_BUDGET) / C.PARAM_BUDGET <= C.PARAM_TOL
    assert net(torch.zeros(2, C.N_CHANNELS, C.WIN)).shape == (2, C.N_CLASSES)


@pytest.mark.parametrize("name", ["cnn", "lstm"])
def test_pretrained_checkpoint_loads(name):
    net, manifest = M.load_pretrained(name)
    assert manifest["fs"] == C.FS and manifest["win"] == C.WIN and manifest["activities"] == C.ACTIVITY_NAMES
    assert not net.training


def test_subject_split_is_disjoint_and_fixed():
    train, val = U.make_subject_split(range(1, 22))
    assert len(train) == 17 and len(val) == 4 and not set(train) & set(val)
    assert (train, val) == U.make_subject_split(range(1, 22))


def test_macro_f1_perfect_and_wrong():
    y = np.array([0, 1, 2, 3, 4, 5])
    assert U.macro_f1(y, y) == 1.0
    assert U.macro_f1(y, (y + 1) % 6) == 0.0


def test_demo_end_to_end_matches_app_pipeline(tmp_path):
    table = predict_recording(C.DEMO_DIR / "sample_recording", out_dir=tmp_path)
    assert len(table) == 45 and {"pred_cnn", "pred_lstm"} <= set(table.columns)
    assert (tmp_path / "demo_predictions.csv").exists() and (tmp_path / "demo_timeline_cnn.png").exists()
    # static postures in the synthetic recording are recognised
    stat = table[table["true"].isin(["STANDING", "LAYING"])]
    assert (stat["pred_cnn"] == stat["true"]).all()


def test_checkpoints_match_app_assets():
    """checkpoints/ is a copy of the models the dashboard serves (demo/hf_space/assets/)."""
    for f in C.CHECKPOINTS.values():
        assert (C.CHECKPOINT_DIR / f).read_bytes() == (ROOT / "demo/hf_space" / "assets" / f).read_bytes()
