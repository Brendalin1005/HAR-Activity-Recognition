"""Model definitions: 1D dilated residual CNN and recurrent classifiers, plus parameter matching.

Contract (invariant 6 in AGENTS.md): ``forward(x)`` takes ``(batch, 9, T)`` and returns 6 logits.
The classes are identical to the ones in ``research/har_project.ipynb`` Section 5.1 and
``demo/hf_space/har_core.py`` so checkpoints are interchangeable.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from config import (CHECKPOINT_DIR, CHECKPOINTS, MANIFEST_FILE, MODEL_SPECS, N_CHANNELS, N_CLASSES,
                    PARAM_TOL)


class DilatedResCNN(nn.Module):
    """Stem conv + residual dilated conv blocks + global average pooling + linear head."""

    def __init__(self, channels: int, n_layers: int, kernel_size: int, dilation: str = "exp",
                 dropout: float = 0.1, in_ch: int = N_CHANNELS, n_classes: int = N_CLASSES):
        super().__init__()
        C, k = channels, kernel_size
        self.stem = nn.Sequential(nn.Conv1d(in_ch, C, k, padding="same"), nn.BatchNorm1d(C), nn.ReLU())
        self.dilations = [2 ** i if dilation == "exp" else 1 for i in range(n_layers)]
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv1d(C, C, k, dilation=d, padding="same"), nn.BatchNorm1d(C), nn.ReLU(), nn.Dropout(dropout))
            for d in self.dilations])
        self.head = nn.Linear(C, n_classes)

    def forward(self, x):
        h = self.stem(x)
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h.mean(dim=-1))


class RNNClassifier(nn.Module):
    """LSTM / GRU / vanilla RNN over the time axis, last-state or mean pooling, linear head."""
    CELLS = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}

    def __init__(self, hidden: int, cell: str = "lstm", num_layers: int = 1, bidirectional: bool = False,
                 pooling: str = "last", dropout: float = 0.0, in_ch: int = N_CHANNELS, n_classes: int = N_CLASSES):
        super().__init__()
        kw = dict(nonlinearity="tanh") if cell == "rnn" else {}
        self.rnn = self.CELLS[cell](in_ch, hidden, num_layers=num_layers, batch_first=True,
                                    bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0, **kw)
        self.cell, self.pooling, self.dirs = cell, pooling, 2 if bidirectional else 1
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * self.dirs, n_classes)

    def forward(self, x):
        out, h = self.rnn(x.transpose(1, 2))
        if self.pooling == "mean":
            z = out.mean(dim=1)
        else:
            h_n = h[0] if self.cell == "lstm" else h
            z = torch.cat(list(h_n[-self.dirs:]), dim=-1)
        return self.head(self.drop(z))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def solve_width(build_fn, budget: int, lo: int = 4, hi: int = 1024, tol: float = PARAM_TOL):
    """Integer width whose parameter count is closest to ``budget`` (parameters grow monotonically with width)."""
    memo = {}

    def n(w):
        if w not in memo:
            memo[w] = count_params(build_fn(w))
        return memo[w]

    if n(hi) <= budget:
        best = hi
    elif n(lo) >= budget:
        best = lo
    else:
        a, b = lo, hi
        while b - a > 1:
            m = (a + b) // 2
            a, b = (a, m) if n(m) >= budget else (m, b)
        best = a if abs(n(a) - budget) <= abs(n(b) - budget) else b
    err = abs(n(best) - budget) / budget
    if err > tol:
        raise ValueError(f"budget {budget}: width {best} has {n(best)} params ({100 * err:.1f}% off, tol {100 * tol:.0f}%)")
    return best, n(best)


def _builder(spec: dict):
    a, fam = spec["arch"], spec["family"]
    if fam == "cnn":
        return lambda w: DilatedResCNN(w, a["n_layers"], a["kernel_size"], a.get("dilation", "exp"), a.get("dropout", 0.1))
    return lambda w: RNNClassifier(w, fam, a.get("num_layers", 1), a.get("bidirectional", False),
                                   a.get("pooling", "last"), a.get("dropout", 0.0))


def build_model(name: str, seed: int | None = None, width: int | None = None):
    """Build ``'cnn'`` or ``'lstm'`` from config.MODEL_SPECS. Returns (model, width, n_params).

    The width is solved so the model has ~PARAM_BUDGET parameters unless ``width`` is given.
    """
    spec = MODEL_SPECS[name]
    fn = _builder(spec)
    if width is None:
        width, _ = solve_width(fn, spec["budget"])
    if seed is not None:
        torch.manual_seed(seed)
    model = fn(width)
    return model, width, count_params(model)


def save_checkpoint(model: nn.Module, path: Path) -> None:
    """Save the weights only (``state_dict``), as recommended by the PyTorch docs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_pretrained(name: str, checkpoint_dir: Path = CHECKPOINT_DIR):
    """Load a pre-trained model from ``checkpoints/``. Returns (model in eval mode, manifest dict)."""
    manifest = json.loads((Path(checkpoint_dir) / MANIFEST_FILE).read_text())
    entry = next(e for e in manifest["models"] if e["file"] == CHECKPOINTS[name])
    model, _, n_params = build_model(name, width=entry["width"])
    assert n_params == entry["n_params"], (name, n_params, entry["n_params"])
    sd = torch.load(Path(checkpoint_dir) / entry["file"], map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    return model.eval(), manifest
