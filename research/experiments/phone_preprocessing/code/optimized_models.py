"""Architectures of the teammate's optimized models (V5 CNN, V6 CNN, V2 LSTM).

Copied from HAR_final_bundle/har_final_evaluation.py (the locked evaluator), with no changes to
layers, so the saved state dicts load with strict=True. All models take normalized (N, 9, 128) windows
with the same channel order, class order and normalization as the original app models.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

N_CHANNELS, N_CLASSES = 9, 6
_MODE_STATS = {"head_only": 0, "posture": 18, "temporal": 54}


def _stats(x, mode):
    if mode == "head_only":
        return x.new_empty((x.shape[0], 0))
    mu = x.mean(dim=-1)
    sd = x.std(dim=-1, unbiased=False)
    out = [mu, torch.log(sd.clamp_min(1e-4))]
    if mode == "temporal":
        out += [x.amin(dim=-1), x.amax(dim=-1), (x[:, :, 1:] - x[:, :, :-1]).abs().mean(-1),
                x[:, :, -32:].mean(-1) - x[:, :, :32].mean(-1)]
    return torch.cat(out, dim=1)


class SearchModel(nn.Module):
    """V5 CNN: dilated residual CNN from the automated search (mean+std pooling)."""

    def __init__(self, family, width, arch):
        super().__init__()
        self.family, self.arch, self.width = family, arch, width
        a, w = arch, width
        if family == "cnn":
            k, drop = a["kernel"], a["dropout"]
            self.stem = nn.Sequential(nn.Conv1d(9, w, k, padding="same"), nn.BatchNorm1d(w), nn.ReLU())
            ds = [2 ** i for i in range(a["layers"])] if a["dilation"] == "exp" else [1] * a["layers"]
            self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(w, w, k, padding="same", dilation=d), nn.BatchNorm1d(w),
                                                       nn.ReLU(), nn.Dropout(drop)) for d in ds])
        else:
            self.rnn = nn.LSTM(9, w, num_layers=a["layers"], batch_first=True,
                               dropout=a["dropout"] if a["layers"] > 1 else 0.)
        self.attn = nn.Linear(w, 1) if a["pooling"] == "attention" else None
        dim = w * (2 if a["pooling"] in ("mean_std", "both") else 1) + (18 if a["pooling"] in ("raw", "both") else 0)
        self.drop = nn.Dropout(a["dropout"] if family == "lstm" else 0.)
        self.head = nn.Linear(dim, 6)

    def forward(self, x):
        if self.family == "cnn":
            h = self.stem(x)
            for blk in self.blocks:
                h = h + blk(h)
        else:
            h = self.rnn(x.transpose(1, 2))[0].transpose(1, 2)
        p = self.arch["pooling"]
        if p == "attention":
            weights = torch.softmax(self.attn(h.transpose(1, 2)).float(), dim=1).transpose(1, 2)
            fs = [(h * weights).sum(-1)]
        else:
            fs = [h.mean(-1)]
        if p in ("mean_std", "both"):
            fs.append(torch.sqrt(h.float().var(dim=-1, unbiased=False) + 1e-5))
        if p in ("raw", "both"):
            fs.append(_stats(x.float(), "posture"))
        return self.head(self.drop(torch.cat(fs, dim=1)))


class _MultiBlock(nn.Module):
    def __init__(self, w, d, drop):
        super().__init__()
        a = w // 2
        b = w - a
        self.short = nn.Conv1d(w, a, 3, padding="same", dilation=d)
        self.long = nn.Conv1d(w, b, 7, padding="same", dilation=d)
        self.post = nn.Sequential(nn.BatchNorm1d(w), nn.ReLU(), nn.Dropout(drop))

    def forward(self, x):
        return self.post(torch.cat((self.short(x), self.long(x)), 1))


class HARModel(nn.Module):
    """V6 CNN: multi-scale residual CNN plus a small posture branch fed with gravity statistics."""

    def __init__(self, family, w, cfg, mu=None, sd=None):
        super().__init__()
        self.family, self.cfg, self.width = family, cfg, w
        self.register_buffer("input_mean", torch.tensor(np.zeros(9) if mu is None else mu, dtype=torch.float32).view(1, 9, 1))
        self.register_buffer("input_std", torch.tensor(np.ones(9) if sd is None else sd, dtype=torch.float32).view(1, 9, 1))
        if family == "cnn":
            k = cfg["kernel"]
            self.stem = nn.Sequential(nn.Conv1d(9, w, k, padding="same"), nn.BatchNorm1d(w), nn.ReLU())
            ds = [2 ** i for i in range(cfg["layers"])]
            self.blocks = nn.ModuleList([_MultiBlock(w, d, cfg["dropout"]) if cfg["multi"] else
                                         nn.Sequential(nn.Conv1d(w, w, k, padding="same", dilation=d), nn.BatchNorm1d(w),
                                                       nn.ReLU(), nn.Dropout(cfg["dropout"])) for d in ds])
        else:
            self.rnn = nn.LSTM(9, w, num_layers=cfg["layers"], batch_first=True,
                               dropout=cfg["dropout"] if cfg["layers"] > 1 else 0.)
        self.pose = nn.Sequential(nn.Linear(15, 24), nn.ReLU()) if cfg["gravity"] else None
        self.drop = nn.Dropout(cfg["dropout"] if family == "lstm" else 0.)
        self.head = nn.Linear(w * (2 if cfg["pool"] == "mean_std" else 1) + (24 if self.pose is not None else 0), 6)

    def forward(self, x):
        if self.family == "cnn":
            h = self.stem(x)
            for b in self.blocks:
                z = b(h)
                h = h + z if self.cfg["residual"] else z
        else:
            h = self.rnn(x.transpose(1, 2))[0].transpose(1, 2)
        fs = [h.mean(-1)]
        if self.cfg["pool"] == "mean_std":
            fs.append(torch.sqrt(h.float().var(-1, unbiased=False) + 1e-5))
        if self.pose is not None:
            raw = x.float() * self.input_std + self.input_mean
            # total acceleration minus body acceleration approximates gravity in UCI HAR
            grav = raw[:, 6:9] - raw[:, 0:3]
            gm = grav.mean(-1)
            direction = gm / (gm.norm(dim=1, keepdim=True) + 1e-6)
            features = torch.cat((gm, direction, grav.std(-1, unbiased=False), raw[:, 0:3].std(-1, unbiased=False),
                                  raw[:, 3:6].std(-1, unbiased=False)), 1)
            fs.append(self.pose(features))
        return self.head(self.drop(torch.cat(fs, 1)))


class PairRefit(nn.Module):
    """V2 LSTM: the V1 LSTM encoder plus a small binary corrector that re-splits the Sit/Stand probability mass.
    Every other logit is unchanged. `encoder` is a V1 RNNClassifier whose head is replaced by Identity."""

    def __init__(self, encoder: nn.Module, width: int, mode: str = "temporal"):
        super().__init__()
        self.encoder = encoder
        self.encoder.head = nn.Identity()
        self.original_head = nn.Linear(width, N_CLASSES)
        self.correction = nn.Linear(width + _MODE_STATS[mode], 1)
        self.mode = mode

    def forward(self, x):
        emb = self.encoder(x)
        z = self.original_head(emb)
        q = self.correction(torch.cat([emb, _stats(x, self.mode)], 1)).squeeze(1)
        mass = torch.logsumexp(z[:, 3:5], dim=1)
        out = z.clone()
        out[:, 3] = mass - torch.nn.functional.softplus(q)
        out[:, 4] = mass - torch.nn.functional.softplus(-q)
        return out
