"""Helper functions: UCI HAR data, subject-wise split, training loop, metrics, phone-recording preprocessing.

Sections that mirror the notebook are marked with the notebook section number so the two stay in sync.
"""
from __future__ import annotations

import copy
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import signal as sps

from config import (ACTIVITY_NAMES, CHANNEL_NAMES, FS, N_CLASSES, N_VAL_SUBJECTS, SHORT_NAMES, SPLIT_SEED, UCI_URLS,
                    WIN)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ====================================================================== UCI HAR data (notebook Section 2)
def _find_root(base: Path):
    base = Path(base)
    if (base / "train" / "Inertial Signals").is_dir():
        return base
    for p in sorted(base.rglob("Inertial Signals")):
        if "__MACOSX" in p.parts:
            continue
        if p.parent.name == "train" and (p.parent.parent / "test" / "Inertial Signals").is_dir():
            return p.parent.parent
    return None


def _extract_nested(zip_path: Path, out_dir: Path) -> None:
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    for _ in range(3):   # the current UCI archive wraps the dataset zip in another zip
        nested = [p for p in out_dir.rglob("*.zip") if "__MACOSX" not in p.parts]
        if not nested:
            break
        for n in nested:
            with zipfile.ZipFile(n) as z:
                z.extractall(n.parent)
            n.unlink()


def _download(url: str, dest: Path, retries: int = 3, timeout: int = 120) -> bool:
    for attempt in range(1, retries + 1):
        try:
            print(f"downloading {url} (attempt {attempt}) ...")
            with urllib.request.urlopen(url, timeout=timeout) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
            zipfile.ZipFile(dest).close()
            return True
        except Exception as e:   # noqa: BLE001
            print(f"  failed: {e}")
            time.sleep(2 * attempt)
    return False


def ensure_uci_har(data_dir: Path) -> Path:
    """Return the 'UCI HAR Dataset' folder, downloading and extracting it into ``data_dir`` if needed."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    root = _find_root(data_dir)
    if root is not None:
        return root
    extract_dir = data_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    for url in UCI_URLS:
        dest = data_dir / "uci_har_download.zip"
        if _download(url, dest):
            _extract_nested(dest, extract_dir)
            root = _find_root(extract_dir)
            if root is not None:
                return root
    raise RuntimeError("Could not obtain UCI HAR. Download it manually and extract it into data/ (see data/README.md).")


def _read_matrix(path: Path) -> np.ndarray:
    return pd.read_csv(path, sep=r"\s+", header=None, engine="c").to_numpy(np.float32)


def load_uci_train(root: Path) -> dict:
    """Load the official TRAIN split only: ``sig`` (N, 9, 128), ``y`` (N,), ``subject`` (N,).

    The official test split is deliberately not loaded here (sealed test set, AGENTS.md invariant 1).
    """
    sig = np.stack([_read_matrix(root / "train" / "Inertial Signals" / f"{c}_train.txt") for c in CHANNEL_NAMES], axis=1)
    y = np.loadtxt(root / "train" / "y_train.txt", dtype=np.int64) - 1
    subject = np.loadtxt(root / "train" / "subject_train.txt", dtype=np.int64)
    return dict(sig=sig.astype(np.float32), y=y, subject=subject)


# ====================================================================== split and normalization (Section 4)
def make_subject_split(train_subjects, n_val: int = N_VAL_SUBJECTS, seed: int = SPLIT_SEED):
    """Subject-wise split (windows overlap by 50%, so a window-level split would leak)."""
    subs = sorted(int(s) for s in train_subjects)
    rng = np.random.default_rng(seed)
    val = sorted(int(s) for s in rng.choice(subs, size=n_val, replace=False))
    return [s for s in subs if s not in val], val


def compute_norm_stats(X: np.ndarray):
    """Per-channel mean/std over the TRAINING subjects only, shape (9, 1)."""
    mean = X.mean(axis=(0, 2), dtype=np.float64)[:, None]
    std = np.maximum(X.std(axis=(0, 2), dtype=np.float64)[:, None], 1e-8)
    return mean.astype(np.float32), std.astype(np.float32)


def normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


# ====================================================================== metrics (Section 6.1)
def confusion(y_true, y_pred, n: int = N_CLASSES) -> np.ndarray:
    cm = np.zeros((n, n), int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def macro_f1(y_true, y_pred, n: int = N_CLASSES) -> float:
    """Unweighted mean of the per-class F1 over the classes that occur in y_true or y_pred."""
    cm = confusion(np.asarray(y_true), np.asarray(y_pred), n)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    present = denom > 0
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=present)
    return float(f1[present].mean()) if present.any() else float("nan")


@torch.no_grad()
def predict_probs(model: nn.Module, X: np.ndarray, batch: int = 512) -> np.ndarray:
    """Softmax probabilities for already-normalized windows ``X`` of shape (N, 9, T)."""
    model.eval()
    dev = next(model.parameters()).device
    out = [torch.softmax(model(torch.from_numpy(X[i:i + batch]).to(dev)).float(), 1).cpu().numpy()
           for i in range(0, len(X), batch)]
    return np.concatenate(out) if out else np.zeros((0, N_CLASSES), np.float32)


# ====================================================================== training (Section 6.2)
def train_model(model: nn.Module, X_tr, y_tr, X_va, y_va, cfg: dict, seed: int = 0, verbose: bool = True) -> dict:
    """Train one model with the shared recipe: AdamW, label smoothing, gradient clipping,
    ReduceLROnPlateau and early stopping on validation Macro-F1, restoring the best weights."""
    dev = get_device()
    model = model.to(dev)
    Xt, yt = torch.from_numpy(X_tr).to(dev), torch.from_numpy(y_tr).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=cfg["sched_factor"], patience=cfg["sched_patience"])
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    gen = torch.Generator().manual_seed(seed)
    best_f1, best_state, best_epoch, bad, history = -1.0, None, 0, 0, []
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        idx = torch.randperm(len(Xt), generator=gen).to(dev)
        tot = 0.0
        for i in range(0, len(Xt), cfg["batch_size"]):
            j = idx[i:i + cfg["batch_size"]]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Xt[j]), yt[j])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            tot += loss.item() * len(j)
        pred = predict_probs(model, X_va).argmax(1)
        f1 = macro_f1(y_va, pred)
        sched.step(f1)
        history.append(dict(epoch=epoch, train_loss=tot / len(Xt), val_f1=f1, val_acc=float(np.mean(pred == y_va)),
                            lr=opt.param_groups[0]["lr"]))
        if verbose and (epoch == 1 or epoch % 5 == 0):
            print(f"  epoch {epoch:3d}  loss {tot / len(Xt):.4f}  val macro-F1 {f1:.4f}", flush=True)
        if f1 > best_f1 + 1e-6:
            best_f1, best_epoch, bad = f1, epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return {"model": model.cpu().eval(), "history": history, "best_epoch": best_epoch, "val_f1": best_f1}


# ====================================================================== phone recordings (Section 14.1)
G0 = 9.80665
_SOS_NOISE = sps.butter(3, 20, btype="low", fs=FS, output="sos")
_SOS_GRAV = sps.butter(3, 0.3, btype="low", fs=FS, output="sos")


def load_recording(rec_dir: Path, acc_unit: str = "m/s2", gyro_unit: str = "deg/s") -> dict:
    """Read ``acc.csv`` and ``gyro.csv`` (columns t,x,y,z). Accelerometer must INCLUDE gravity (total acceleration)."""
    out = {"acc_unit": acc_unit, "gyro_unit": gyro_unit}
    for key, file in (("acc", "acc.csv"), ("gyro", "gyro.csv")):
        df = pd.read_csv(Path(rec_dir) / file)
        out[f"t_{key}"] = df["t"].to_numpy(float)
        out[key] = df[["x", "y", "z"]].to_numpy(float)
    return out


def resample_uniform(t: np.ndarray, x: np.ndarray, fs: float, t0: float, t1: float):
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    t, uniq = np.unique(t, return_index=True)
    x = x[uniq]
    grid = t0 + np.arange(int(np.floor((t1 - t0) * fs))) / fs
    return grid, np.stack([np.interp(grid, t, x[:, i]) for i in range(x.shape[1])], axis=1)


def uci_style_filter(total_acc_g: np.ndarray, gyro_rads: np.ndarray) -> np.ndarray:
    """UCI-style preprocessing: median + 20 Hz low-pass, gravity = 0.3 Hz low-pass. Output order = CHANNEL_NAMES."""
    def denoise(x):
        x = np.stack([sps.medfilt(x[:, i], 3) for i in range(3)], axis=1)
        return sps.sosfiltfilt(_SOS_NOISE, x, axis=0)
    tot, gyr = denoise(total_acc_g), denoise(gyro_rads)
    grav = sps.sosfiltfilt(_SOS_GRAV, tot, axis=0)
    return np.concatenate([tot - grav, gyr, tot], axis=1).astype(np.float32)


def make_windows(stream9: np.ndarray, win: int = WIN, step: int = WIN // 2) -> np.ndarray:
    T = len(stream9)
    if T < win:
        return np.zeros((0, 9, win), np.float32)
    n = (T - win) // step + 1
    return np.stack([stream9[i * step:i * step + win].T for i in range(n)]).astype(np.float32)


def preprocess_recording(rec: dict):
    """Raw phone recording -> (windows (N, 9, 128), window-centre times in seconds). No axis remapping."""
    t0 = max(rec["t_acc"].min(), rec["t_gyro"].min())
    t1 = min(rec["t_acc"].max(), rec["t_gyro"].max())
    grid, acc = resample_uniform(rec["t_acc"], rec["acc"], FS, t0, t1)
    _, gyro = resample_uniform(rec["t_gyro"], rec["gyro"], FS, t0, t1)
    acc = acc / G0 if rec["acc_unit"] == "m/s2" else acc
    gyro = np.deg2rad(gyro) if rec["gyro_unit"] == "deg/s" else gyro
    W = make_windows(uci_style_filter(acc, gyro))
    centers = grid[0] + (np.arange(len(W)) * (WIN // 2) + WIN / 2) / FS
    return W, centers


def labels_at(labels_df: pd.DataFrame, times: np.ndarray) -> np.ndarray:
    """Activity index for each time stamp from a labels table (start_s, end_s, activity); -1 if unlabelled."""
    out = np.full(len(times), -1)
    for _, r in labels_df.iterrows():
        out[(times >= r["start_s"]) & (times < r["end_s"])] = ACTIVITY_NAMES.index(r["activity"])
    return out


# ====================================================================== plots
def plot_timeline(centers: np.ndarray, probs: np.ndarray, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 3))
    pred = probs.argmax(1)
    ax.scatter(centers, pred, c=pred, cmap="tab10", vmin=0, vmax=9, s=40)
    ax.set_yticks(range(N_CLASSES), SHORT_NAMES)
    ax.set_xlabel("time (s)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_training_curve(history: list[dict], title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([h["epoch"] for h in history], [h["val_f1"] for h in history], label="val Macro-F1")
    ax.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], label="train loss")
    ax.set_xlabel("epoch")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
