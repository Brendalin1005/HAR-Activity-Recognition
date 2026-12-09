"""HAR core: models, UCI-style preprocessing and prediction (no Gradio).

The blocks marked "VERBATIM" are copied unchanged from research/har_project.ipynb so that
preprocessing matches training exactly:
  Section 1.3 constants, Section 4 normalize, Section 5.1 DilatedResCNN / RNNClassifier,
  Section 14.1 PHONE_FORMATS ... suggest_axis_mapping, Section 14.2 make_synthetic_recording, labels_at,
  Section 3.5 contiguous_mask.
Everything after "APP LAYER" is new: flexible file loading (ZIP / multiple CSVs,
Sensor Logger / phyphox / generic), time-unit handling, calibration, metrics, plotting.
"""
from __future__ import annotations

import io
import itertools
import json
import re
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import signal as sps

ASSETS = Path(__file__).resolve().parent / "assets"

# ---------------------------------------------------------------- VERBATIM Section 1.3 constants
ACTIVITY_NAMES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
SHORT_NAMES = ["Walk", "Up", "Down", "Sit", "Stand", "Lay"]
CHANNEL_NAMES = [f"{s}_{a}" for s in ("body_acc", "body_gyro", "total_acc") for a in "xyz"]
FS, WIN, N_CLASSES, N_CHANNELS = 50, 128, 6, 9

# ---------------------------------------------------------------- deployed models + statistics
# assets/manifest.json is written by the notebook (Section 12.4) and copied here by sync_model.py.
# It holds the model architectures/widths, the training normalization statistics and the gravity
# reference used for axis calibration, so the app never hard-codes anything about the model.
MANIFEST = json.loads((ASSETS / "manifest.json").read_text())
assert MANIFEST["channels"] == CHANNEL_NAMES and MANIFEST["activities"] == ACTIVITY_NAMES, "manifest/app mismatch"
assert MANIFEST["fs"] == FS and MANIFEST["win"] == WIN, "app expects 50 Hz, 128-step windows"
NORM_MEAN = np.asarray(MANIFEST["norm_mean"], np.float32).reshape(9, 1)
NORM_STD = np.asarray(MANIFEST["norm_std"], np.float32).reshape(9, 1)
TARGET_GRAVITY = np.asarray(MANIFEST["target_gravity_standing"], np.float64)
CLASS_GRAVITY = {ACTIVITY_NAMES.index(k): np.asarray(v, np.float64) for k, v in MANIFEST["class_gravity"].items()}


# ---------------------------------------------------------------- VERBATIM Section 4
def normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


# ---------------------------------------------------------------- VERBATIM Section 5.1
class DilatedResCNN(nn.Module):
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
        return self.head(h.mean(dim=-1))        # global average pooling (deterministic on CUDA)


class RNNClassifier(nn.Module):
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
        out, h = self.rnn(x.transpose(1, 2))     # (B, T, H*dirs)
        if self.pooling == "mean":
            z = out.mean(dim=1)
        else:
            h_n = h[0] if self.cell == "lstm" else h  # (layers*dirs, B, H)
            z = torch.cat(list(h_n[-self.dirs:]), dim=-1)
        return self.head(self.drop(z))


# ---------------------------------------------------------------- VERBATIM Section 14.1
PHONE_FORMATS = {
    "sensorlogger": dict(acc_file="TotalAcceleration.csv", gyro_file="Gyroscope.csv", time_col="seconds_elapsed",
                         cols=("x", "y", "z"), acc_unit="m/s2", gyro_unit="rad/s"),
    "phyphox": dict(acc_file="Accelerometer.csv", gyro_file="Gyroscope.csv", time_col="Time (s)",
                    cols=None, acc_unit="m/s2", gyro_unit="rad/s"),
    "generic": dict(acc_file="acc.csv", gyro_file="gyro.csv", time_col="t", cols=("x", "y", "z"),
                    acc_unit="m/s2", gyro_unit="deg/s"),
}
G0 = 9.80665

def _xyz_columns(df: pd.DataFrame, cols):
    if cols is not None:
        return list(cols)
    found = []
    for a in "xyz":
        c = [c for c in df.columns if c.lower().split("(")[0].strip().endswith(f" {a}") or c.lower().strip() == a]
        if not c:
            raise KeyError(f"no column for axis {a} in {list(df.columns)}")
        found.append(c[0])
    return found

def load_phone_recording(rec_dir: Path, fmt) -> dict:
    f = dict(PHONE_FORMATS[fmt]) if isinstance(fmt, str) else dict(fmt)
    out = {"acc_unit": f["acc_unit"], "gyro_unit": f["gyro_unit"]}
    for key, file in (("acc", f["acc_file"]), ("gyro", f["gyro_file"])):
        path = Path(rec_dir) / file
        if key == "acc" and not path.exists():
            raise FileNotFoundError(f"{path} missing — the accelerometer stream must INCLUDE gravity (total acceleration), "
                                    "linear-acceleration exports cannot reproduce UCI total_acc")
        df = pd.read_csv(path)
        out[f"t_{key}"] = df[f["time_col"]].to_numpy(float)
        out[key] = df[_xyz_columns(df, f["cols"])].to_numpy(float)
    return out

def resample_uniform(t: np.ndarray, x: np.ndarray, fs: float, t0: float, t1: float):
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    t, uniq = np.unique(t, return_index=True)
    x = x[uniq]
    grid = t0 + np.arange(int(np.floor((t1 - t0) * fs))) / fs
    return grid, np.stack([np.interp(grid, t, x[:, i]) for i in range(x.shape[1])], axis=1)

def convert_units(acc, gyro, acc_unit: str, gyro_unit: str):
    if acc_unit not in ("m/s2", "g") or gyro_unit not in ("deg/s", "rad/s"):
        raise ValueError(f"unsupported units {acc_unit}, {gyro_unit}")
    acc = acc / G0 if acc_unit == "m/s2" else acc
    gyro = np.deg2rad(gyro) if gyro_unit == "deg/s" else gyro
    return acc, gyro

def apply_axis_map(xyz: np.ndarray, perm=(0, 1, 2), sign=(1, 1, 1)) -> np.ndarray:
    return np.stack([sign[i] * xyz[:, perm[i]] for i in range(3)], axis=1)

_SOS_NOISE = sps.butter(3, 20, btype="low", fs=FS, output="sos")
_SOS_GRAV = sps.butter(3, 0.3, btype="low", fs=FS, output="sos")

def uci_style_filter(total_acc_g: np.ndarray, gyro_rads: np.ndarray, fs: float = FS) -> np.ndarray:
    assert fs == FS
    def denoise(x):
        x = np.stack([sps.medfilt(x[:, i], 3) for i in range(3)], axis=1)
        return sps.sosfiltfilt(_SOS_NOISE, x, axis=0)
    tot, gyr = denoise(total_acc_g), denoise(gyro_rads)
    grav = sps.sosfiltfilt(_SOS_GRAV, tot, axis=0)
    return np.concatenate([tot - grav, gyr, tot], axis=1).astype(np.float32)   # order = CHANNEL_NAMES

def make_windows(stream9: np.ndarray, win: int = WIN, step: int = WIN // 2) -> np.ndarray:
    T = len(stream9)
    if T < win:
        return np.zeros((0, N_CHANNELS, win), np.float32)
    n = (T - win) // step + 1
    return np.stack([stream9[i * step:i * step + win].T for i in range(n)]).astype(np.float32)

def preprocess_stream(rec: dict, perm=(0, 1, 2), sign=(1, 1, 1)):
    t0 = max(rec["t_acc"].min(), rec["t_gyro"].min())
    t1 = min(rec["t_acc"].max(), rec["t_gyro"].max())
    grid, acc = resample_uniform(rec["t_acc"], rec["acc"], FS, t0, t1)
    _, gyro = resample_uniform(rec["t_gyro"], rec["gyro"], FS, t0, t1)
    acc, gyro = convert_units(acc, gyro, rec["acc_unit"], rec["gyro_unit"])
    acc, gyro = apply_axis_map(acc, perm, sign), apply_axis_map(gyro, perm, sign)
    return grid, uci_style_filter(acc, gyro)

def preprocess_recording(rec: dict, perm=(0, 1, 2), sign=(1, 1, 1)):
    grid, stream = preprocess_stream(rec, perm, sign)
    W = make_windows(stream)
    centers = grid[0] + (np.arange(len(W)) * (WIN // 2) + WIN / 2) / FS
    return W, centers

@torch.no_grad()
def predict_windows(model: nn.Module, windows: np.ndarray):
    model.eval()
    X = torch.from_numpy(windows.astype(np.float32, copy=False) if getattr(model, "takes_raw_windows", False) else normalize(windows, NORM_MEAN, NORM_STD)).to(next(model.parameters()).device)
    probs = torch.softmax(model(X).float(), dim=1).cpu().numpy()
    return probs.argmax(1), probs

def suggest_axis_mapping(static_acc_g: np.ndarray, target_gravity: np.ndarray):
    g = static_acc_g.reshape(-1, 3).mean(0)
    best = None
    for perm in itertools.permutations(range(3)):
        for sign in itertools.product((1, -1), repeat=3):
            v = apply_axis_map(g[None], perm, sign)[0]
            cos = float(v @ target_gravity / (np.linalg.norm(v) * np.linalg.norm(target_gravity) + 1e-12))
            if best is None or cos > best[2]:
                best = (perm, sign, cos)
    return best


# ---------------------------------------------------------------- VERBATIM Section 3.5 / Section 14.2 (test helpers)
def contiguous_mask(sig: np.ndarray, subject: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Boolean array of length N-1: True if window i+1 continues window i (same subject & label, 64-step overlap)."""
    same = (subject[1:] == subject[:-1]) & (y[1:] == y[:-1])
    overlap = np.all(np.abs(sig[:-1, :, WIN // 2:] - sig[1:, :, :WIN // 2]) <= 1e-6, axis=(1, 2))
    return same & overlap

def save_json(obj, path):          # minimal stand-in for the notebook helper
    Path(path).write_text(json.dumps(obj, indent=1))

GYRO_AMP_DEG = 30.0

def make_synthetic_recording(out_dir: Path, segments=(("STANDING", 20), ("WALKING", 20), ("LAYING", 20)),
                             fs_raw: float = 100.0, jitter: float = 0.002, seed: int = 0, perm=(0, 1, 2), sign=(1, 1, 1)) -> Path:
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    total = sum(d for _, d in segments)
    def stamps():
        dt = np.clip(1 / fs_raw + rng.normal(0, jitter, int(total * fs_raw * 1.1)), 0.2 / fs_raw, None)
        t = np.cumsum(dt); return t[t < total]
    def uci_frame(t):
        acc, gyro = np.zeros((len(t), 3)), np.zeros((len(t), 3))
        start = 0.0
        for act, dur in segments:
            m = (t >= start) & (t < start + dur)
            g = CLASS_GRAVITY[ACTIVITY_NAMES.index(act)]; g = g / np.linalg.norm(g)
            acc[m] = g
            if act.startswith("WALKING"):
                acc[m, 0] += 0.3 * np.sin(2 * np.pi * 2.0 * t[m])
                acc[m, 2] += 0.1 * np.sin(2 * np.pi * 4.0 * t[m])
                gyro[m, 1] = np.deg2rad(GYRO_AMP_DEG) * np.sin(2 * np.pi * 1.0 * t[m])
            start += dur
        return acc + rng.normal(0, 0.005, acc.shape), gyro + rng.normal(0, 0.002, gyro.shape)
    def to_phone(xyz):                     # inverse of apply_axis_map
        raw = np.zeros_like(xyz)
        for i in range(3):
            raw[:, perm[i]] = sign[i] * xyz[:, i]
        return raw
    ta, tg = stamps(), stamps()
    acc_g, _ = uci_frame(ta)
    _, gyro_r = uci_frame(tg)
    pd.DataFrame(np.c_[ta, to_phone(acc_g) * G0], columns=["t", "x", "y", "z"]).to_csv(out_dir / "acc.csv", index=False)
    pd.DataFrame(np.c_[tg, to_phone(np.rad2deg(gyro_r))], columns=["t", "x", "y", "z"]).to_csv(out_dir / "gyro.csv", index=False)
    rows, s0 = [], 0.0
    for act, dur in segments:
        rows.append(dict(start_s=s0, end_s=s0 + dur, activity=act)); s0 += dur
    pd.DataFrame(rows).to_csv(out_dir / "labels.csv", index=False)
    save_json({"format": "generic", "perm": list(perm), "sign": list(sign)}, out_dir / "meta.json")
    return out_dir

def labels_at(labels_df: pd.DataFrame, times: np.ndarray) -> np.ndarray:
    out = np.full(len(times), -1)
    for _, r in labels_df.iterrows():
        out[(times >= r["start_s"]) & (times < r["end_s"])] = ACTIVITY_NAMES.index(r["activity"])
    return out


# ================================================================ APP LAYER (new code)
class HarInputError(ValueError):
    """User-facing error with a readable message."""


def _builder(e: dict):
    """Same mapping as the notebook's _build_fn: (family, arch, width) -> model."""
    a = e["arch"]
    if e["family"] == "phone_cnn_v22":
        from phone_models_v22 import PhoneCNN
        return lambda: PhoneCNN(DilatedResCNN, e["width"], a["in_ch"], a["mode"])
    if e["family"] == "cnn":
        return lambda: DilatedResCNN(e["width"], a["n_layers"], a["kernel_size"], a.get("dilation", "exp"), a.get("dropout", 0.1))
    if e["family"] in ("lstm", "gru", "rnn"):
        return lambda: RNNClassifier(e["width"], e["family"], a.get("num_layers", 1), a.get("bidirectional", False),
                                     a.get("pooling", "last"), a.get("dropout", 0.0))
    # Teammate's optimized models (round 2), see optimized_models.py
    import optimized_models as om
    if e["family"] == "v5_search":
        return lambda: om.SearchModel(a["base_family"], e["width"], a)
    if e["family"] == "v6_harmodel":
        return lambda: om.HARModel(a["base_family"], e["width"], a, MANIFEST["norm_mean"], MANIFEST["norm_std"])
    if e["family"] == "v2_pair_refit":
        b = a["encoder"]
        return lambda: om.PairRefit(RNNClassifier(e["width"], b["cell"], b["num_layers"], b.get("bidirectional", False),
                                                  b["pooling"], b.get("dropout", 0.0)), e["width"], a["mode"])
    raise ValueError(f"unknown model family {e['family']!r}: add its class to har_core.py (see AGENTS.md, Gotchas)")

for _e in MANIFEST["models"]:
    if _e.get("window", WIN) != WIN:
        raise ValueError(f"{_e['name']} was trained on {_e['window']}-step windows; the app uses {WIN}")
MODEL_SPECS = {e["name"]: dict(file=e["file"], n_params=e["n_params"], test_f1=e.get("test_f1_mean_over_seeds"),
                               build=_builder(e)) for e in MANIFEST["models"]}
MODEL_NAMES = list(MODEL_SPECS)          # order from the notebook's DEPLOY_MODELS
# The project owner's own models (exported by the notebook); teammate models carry a "source" field
OWN_MODEL_NAMES = [e["name"] for e in MANIFEST["models"] if "source" not in e]
PRIMARY_MODEL = MODEL_NAMES[0]
_MODELS: dict = {}

def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

def get_model(name: str) -> nn.Module:
    if name not in _MODELS:
        spec = MODEL_SPECS[name]
        m = spec["build"]()
        sd = torch.load(ASSETS / spec["file"], map_location="cpu", weights_only=True)
        m.load_state_dict(sd, strict=True)
        assert count_params(m) == spec["n_params"], (name, count_params(m))
        _MODELS[name] = m.eval()
    return _MODELS[name]

def predict_batched(model: nn.Module, windows: np.ndarray, batch: int = 512):
    if len(windows) == 0:
        return np.zeros(0, int), np.zeros((0, N_CLASSES), np.float32)
    ps = [predict_windows(model, windows[i:i + batch])[1] for i in range(0, len(windows), batch)]
    probs = np.concatenate(ps)
    return probs.argmax(1), probs


# ---------------------------------------------------------------- reading uploads
@dataclass
class UploadedFile:
    name: str        # display path, e.g. "export.zip/Accelerometer.csv"
    data: bytes

    @property
    def base(self) -> str:
        return self.name.rsplit("/", 1)[-1]


def collect_files(paths) -> list[UploadedFile]:
    """Read uploaded paths into memory; ZIPs are expanded (in memory). Non-CSV members are ignored."""
    out = []
    for p in paths or []:
        p = Path(p)
        raw = p.read_bytes()
        if zipfile.is_zipfile(io.BytesIO(raw)):
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                for info in z.infolist():
                    n = info.filename
                    if info.is_dir() or "__MACOSX" in n or n.rsplit("/", 1)[-1].startswith("."):
                        continue
                    if n.lower().endswith(".csv"):
                        out.append(UploadedFile(f"{p.name}/{n}", z.read(info)))
        elif p.suffix.lower() == ".csv":
            out.append(UploadedFile(p.name, raw))
        else:
            raise HarInputError(f"Unsupported file '{p.name}': upload a .zip export or .csv files.")
    if not out:
        raise HarInputError("No CSV files found in the upload.")
    return out


def read_csv_flexible(f: UploadedFile) -> pd.DataFrame:
    """Comma / tab / semicolon (with decimal comma, phyphox option) separated CSV."""
    text = f.data.decode("utf-8-sig", errors="replace")
    head = text.split("\n", 1)[0]
    if "\t" in head:
        sep, dec = "\t", "."
    elif head.count(";") > head.count(","):
        sep, dec = ";", ","
    else:
        sep, dec = ",", "."
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, decimal=dec)
    except Exception as e:  # noqa: BLE001
        raise HarInputError(f"Could not parse {f.name} as CSV: {e}") from e
    df.columns = [str(c).strip().strip('"') for c in df.columns]
    return df


def _find(files, basename):
    hits = [f for f in files if f.base.lower() == basename.lower()]
    return hits[0] if hits else None


def _numeric(df: pd.DataFrame, cols, fname) -> np.ndarray:
    try:
        x = df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    except KeyError as e:
        raise HarInputError(f"{fname}: missing column(s) {e}; columns found: {list(df.columns)}") from e
    return x


def _clean(t: np.ndarray, x: np.ndarray, fname: str):
    ok = np.isfinite(t) & np.isfinite(x).all(axis=1)
    if ok.sum() < 10:
        raise HarInputError(f"{fname}: fewer than 10 valid numeric rows.")
    return t[ok], x[ok]


def time_scale(t: np.ndarray) -> tuple[float, str]:
    """Infer the time unit from the median sample interval (expects 1–1000 Hz sampling)."""
    d = np.diff(np.sort(t))
    d = d[d > 0]
    if len(d) == 0:
        raise HarInputError("All timestamps are identical.")
    med = float(np.median(d))
    k = int(np.ceil(np.log10(med) / 3 - 1e-9))
    k = min(max(k, 0), 3)
    return 10.0 ** (3 * k), ["s", "ms", "us", "ns"][k]


def unify_times(ts: list[np.ndarray], info: dict, force_scale: float | None = None) -> list[np.ndarray]:
    """Convert raw time columns to seconds on one common origin. Epoch-like values are shifted to start at 0."""
    out, units = [], []
    for t in ts:
        scale, unit = (force_scale, {1.0: "s", 1e9: "ns"}.get(force_scale, "?")) if force_scale else time_scale(t)
        out.append(t / scale); units.append(unit)
    info["time_units"] = units
    t0 = min(float(np.min(t)) for t in out)
    if t0 > 1e6:                                  # absolute UNIX epoch
        out = [t - t0 for t in out]
        info["notes"].append(f"Timestamps look like absolute epoch time ({units}); shifted so t=0 is the first sample. "
                             "labels.csv times must be seconds since that first sample.")
    for t, u in zip(out, units):
        d = np.diff(np.sort(t)); d = d[d > 0]
        rate = 1.0 / np.median(d)
        if rate < 20:
            raise HarInputError(f"Sampling rate looks like {rate:.1f} Hz after interpreting time unit as '{u}'. "
                                "At least ~50 Hz is needed (or the time unit could not be recognised).")
    return out


def _rate(t):
    d = np.diff(np.sort(t)); d = d[d > 0]
    return float(1 / np.median(d))


# ---------------------------------------------------------------- format detection
def _phyphox_groups(df: pd.DataFrame):
    """Return list of (kind, time_col, [x,y,z cols], unit) found in a phyphox-style frame."""
    groups, time_col = [], None
    pat = re.compile(r"^(linear acceleration|acceleration|gyroscope)\s+([xyz])\s*\((.+)\)$", re.I)
    pending: dict = {}
    for c in df.columns:
        base = re.sub(r"\.\d+$", "", c)        # pandas renames duplicate headers "Time (s).1"
        if base.lower().startswith("time (s)"):
            time_col = c
            continue
        m = pat.match(base.strip())
        if m:
            kind, ax, unit = m.group(1).lower(), m.group(2).lower(), m.group(3).strip()
            key = (kind, time_col)
            pending.setdefault(key, {"unit": unit})[ax] = c
    for (kind, tc), d in pending.items():
        if all(a in d for a in "xyz") and tc is not None:
            groups.append((kind, tc, [d["x"], d["y"], d["z"]], d["unit"]))
    return groups


def detect_format(files: list[UploadedFile]) -> str:
    bases = {f.base.lower() for f in files}
    if "gyroscope.csv" in bases and bases & {"totalacceleration.csv", "accelerometer.csv", "gravity.csv"}:
        g = read_csv_flexible(_find(files, "Gyroscope.csv"))
        cols = {c.lower() for c in g.columns}
        if {"x", "y", "z"} <= cols and (cols & {"seconds_elapsed", "time"}):
            return "sensorlogger"
    for f in files:
        try:
            if _phyphox_groups(read_csv_flexible(f)):
                return "phyphox"
        except HarInputError:
            pass
    if {"acc.csv", "gyro.csv"} <= bases:
        return "generic"
    listing = "\n".join(f"  - {f.name}: {list(read_csv_flexible(f).columns)[:12]}" for f in files[:20])
    raise HarInputError("Could not auto-detect the file format. Expected one of:\n"
                        "  * Sensor Logger: Gyroscope.csv + (TotalAcceleration.csv or Accelerometer.csv+Gravity.csv) "
                        "with columns time/seconds_elapsed,x,y,z\n"
                        "  * phyphox: CSV with 'Time (s)', 'Acceleration x (m/s^2)'..., 'Gyroscope x (rad/s)'...\n"
                        "  * generic: acc.csv + gyro.csv with columns t,x,y,z\n"
                        f"Files and columns found:\n{listing}")


# ---------------------------------------------------------------- loaders -> rec dict for preprocess_stream
def _sl_read(f: UploadedFile):
    df = read_csv_flexible(f)
    cols = {c.lower(): c for c in df.columns}
    if not all(a in cols for a in "xyz"):
        raise HarInputError(f"{f.name}: expected columns x, y, z; columns found: {list(df.columns)}")
    if "seconds_elapsed" in cols:
        tcol, kind = cols["seconds_elapsed"], "seconds_elapsed"
    elif "time" in cols:
        tcol, kind = cols["time"], "time"
    else:
        raise HarInputError(f"{f.name}: no 'seconds_elapsed' or 'time' column; columns found: {list(df.columns)}")
    t = pd.to_numeric(df[tcol], errors="coerce").to_numpy(float)
    x = _numeric(df, [cols["x"], cols["y"], cols["z"]], f.name)
    t, x = _clean(t, x, f.name)
    return t, x, kind


def _sl_platform(files) -> str | None:
    f = _find(files, "Metadata.csv")
    if f is None:
        return None
    try:
        df = read_csv_flexible(f)
    except HarInputError:
        return None
    for c in df.columns:
        if c.lower() in ("platform", "os", "device os", "operating system"):
            v = str(df[c].iloc[0]).lower()
            if "ios" in v or "iphone" in v:
                return "ios"
            if "android" in v:
                return "android"
    blob = df.to_csv().lower()
    return "ios" if "ios" in blob else ("android" if "android" in blob else None)


def load_sensorlogger(files, info, acc_convention="auto") -> dict:
    gyro_f = _find(files, "Gyroscope.csv")
    if gyro_f is None:
        raise HarInputError("Sensor Logger export: Gyroscope.csv is missing (enable the Gyroscope sensor).")
    tot_f, acc_f, grav_f = (_find(files, n) for n in ("TotalAcceleration.csv", "Accelerometer.csv", "Gravity.csv"))
    tg, gyro, kg = _sl_read(gyro_f)
    platform = _sl_platform(files)
    info["platform"] = platform or "unknown"
    if tot_f is not None:
        ta, acc, ka = _sl_read(tot_f)
        info["acc_source"] = f"{tot_f.name} (acceleration incl. gravity)"
        default_conv = "android"
    elif acc_f is not None and grav_f is not None:
        ta, lin, ka = _sl_read(acc_f)
        tgr, grav, kgr = _sl_read(grav_f)
        if kgr != ka:
            raise HarInputError("Accelerometer.csv and Gravity.csv use different time columns; cannot align them.")
        tgr_s, ta_s = (tgr, ta)
        o = np.argsort(tgr_s); tu, iu = np.unique(tgr_s[o], return_index=True)
        gi = np.stack([np.interp(ta_s, tu, grav[o][iu][:, i]) for i in range(3)], axis=1)
        acc = lin + gi
        info["acc_source"] = (f"{acc_f.name} (linear, without gravity) + {grav_f.name} -> total = linear + gravity "
                              "(both m/s²)")
        default_conv = "ios" if platform != "android" else "android"
    elif acc_f is not None:
        raise HarInputError("Sensor Logger export contains Accelerometer.csv but no Gravity.csv and no "
                            "TotalAcceleration.csv. Accelerometer.csv in Sensor Logger is acceleration WITHOUT gravity, "
                            "which cannot reproduce UCI total_acc. Re-record with the 'Gravity' sensor enabled "
                            "(iOS/Android) or 'Total Acceleration' (Android).")
    else:
        raise HarInputError("Sensor Logger export: no accelerometer file (TotalAcceleration.csv / Accelerometer.csv).")
    if ka != kg:
        raise HarInputError("Accelerometer and gyroscope files use different time columns (seconds_elapsed vs time).")
    force = 1.0 if ka == "seconds_elapsed" else None
    ta, tg = unify_times([ta, tg], info, force_scale=force)
    info["time_column"] = ka
    conv = default_conv if acc_convention == "auto" else acc_convention
    if acc_convention == "auto" and platform is None:
        info["warnings"].append(
            f"Platform unknown (no Metadata.csv with a platform field); assuming '{conv}' accelerometer sign convention "
            f"because the acceleration came from {'TotalAcceleration.csv (Android-only file)' if tot_f else 'Accelerometer+Gravity (the only option on iOS)'}. "
            "Override 'Accelerometer sign convention' if this is wrong.")
    info["acc_convention"] = conv
    if conv == "ios":
        acc = -acc
        info["notes"].append("iOS sign convention: acceleration negated to match Android/UCI (gyroscope unchanged).")
    return {"t_acc": ta, "acc": acc, "t_gyro": tg, "gyro": gyro, "acc_unit": "m/s2", "gyro_unit": "rad/s"}


def _phyphox_unit(u: str, kind: str) -> str:
    s = u.lower().replace(" ", "").replace("²", "^2")
    if kind == "gyro":
        if s in ("rad/s",):
            return "rad/s"
        if s in ("deg/s", "°/s"):
            return "deg/s"
    else:
        if s in ("m/s^2", "m/s2", "ms^-2"):
            return "m/s2"
        if s == "g":
            return "g"
    raise HarInputError(f"phyphox: unknown unit '({u})' for {kind}.")


def load_phyphox(files, info, acc_convention="auto") -> dict:
    found = {"acceleration": [], "linear acceleration": [], "gyroscope": []}
    for f in files:
        try:
            df = read_csv_flexible(f)
        except HarInputError:
            continue
        for kind, tc, xyz, unit in _phyphox_groups(df):
            found[kind].append((f, df, tc, xyz, unit))
    if not found["acceleration"]:
        if found["linear acceleration"]:
            raise HarInputError("phyphox: only 'Linear Acceleration' (acceleration WITHOUT g) was found. The model needs "
                                "acceleration WITH gravity: use the phyphox experiment 'Acceleration with g' "
                                "(columns 'Acceleration x (m/s^2)').")
        raise HarInputError("phyphox: no 'Acceleration x/y/z' columns found. Columns found: " +
                            "; ".join(f"{f.name}: {list(read_csv_flexible(f).columns)}" for f in files[:10]))
    if not found["gyroscope"]:
        raise HarInputError("phyphox: no 'Gyroscope x/y/z' columns found (record the gyroscope too).")
    (fa, dfa, tca, xa, ua), (fg, dfg, tcg, xg, ug) = found["acceleration"][0], found["gyroscope"][0]
    ta, acc = _clean(pd.to_numeric(dfa[tca], errors="coerce").to_numpy(float), _numeric(dfa, xa, fa.name), fa.name)
    tg, gyro = _clean(pd.to_numeric(dfg[tcg], errors="coerce").to_numpy(float), _numeric(dfg, xg, fg.name), fg.name)
    ta, tg = unify_times([ta, tg], info, force_scale=1.0)
    info["acc_source"] = f"{fa.name} [{tca}, {', '.join(xa)}]"
    info["gyro_source"] = f"{fg.name} [{tcg}, {', '.join(xg)}]"
    if fa.name != fg.name:
        info["warnings"].append("phyphox: accelerometer and gyroscope come from different files. Both 'Time (s)' axes "
                                "are assumed to start at the same moment (true only if they were recorded in ONE "
                                "experiment). Two separate recordings are NOT synchronised.")
    conv = "android" if acc_convention == "auto" else acc_convention
    info["acc_convention"] = conv
    if conv == "ios":
        acc = -acc
    info["platform"] = "n/a"
    return {"t_acc": ta, "acc": acc, "t_gyro": tg, "gyro": gyro,
            "acc_unit": _phyphox_unit(ua, "acc"), "gyro_unit": _phyphox_unit(ug, "gyro")}


def load_generic(files, info, acc_convention="auto") -> dict:
    fa, fg = _find(files, "acc.csv"), _find(files, "gyro.csv")
    if fa is None or fg is None:
        raise HarInputError(f"generic format needs acc.csv and gyro.csv; files found: {[f.name for f in files]}")
    streams = []
    for f in (fa, fg):
        df = read_csv_flexible(f)
        cols = {c.lower(): c for c in df.columns}
        if not all(k in cols for k in ("t", "x", "y", "z")):
            raise HarInputError(f"{f.name}: generic format needs columns t,x,y,z; columns found: {list(df.columns)}")
        t = pd.to_numeric(df[cols["t"]], errors="coerce").to_numpy(float)
        streams.append(_clean(t, _numeric(df, [cols["x"], cols["y"], cols["z"]], f.name), f.name))
    ta, tg = unify_times([streams[0][0], streams[1][0]], info)
    conv = "android" if acc_convention == "auto" else acc_convention
    info["acc_convention"] = conv
    acc = -streams[0][1] if conv == "ios" else streams[0][1]
    info["acc_source"], info["platform"] = fa.name, "n/a"
    return {"t_acc": ta, "acc": acc, "t_gyro": tg, "gyro": streams[1][1], "acc_unit": "m/s2", "gyro_unit": "deg/s"}


LOADERS = {"sensorlogger": load_sensorlogger, "phyphox": load_phyphox, "generic": load_generic}


def load_recording(files: list[UploadedFile], fmt: str = "auto", acc_convention: str = "auto"):
    info = {"warnings": [], "notes": []}
    fmt = detect_format(files) if fmt == "auto" else fmt
    if fmt not in LOADERS:
        raise HarInputError(f"Unknown format '{fmt}'.")
    info["format"] = fmt
    rec = LOADERS[fmt](files, info, acc_convention)
    info["rate_acc_hz"], info["rate_gyro_hz"] = _rate(rec["t_acc"]), _rate(rec["t_gyro"])
    for k in ("acc", "gyro"):
        t = rec[f"t_{k}"]
        if np.any(np.diff(t) <= 0):
            info["notes"].append(f"{k}: unsorted or duplicate timestamps found -> sorted, duplicates dropped.")
    t0 = max(rec["t_acc"].min(), rec["t_gyro"].min())
    t1 = min(rec["t_acc"].max(), rec["t_gyro"].max())
    if t1 <= t0:
        raise HarInputError("Accelerometer and gyroscope time ranges do not overlap.")
    if t1 - t0 < WIN / FS:
        raise HarInputError(f"Recording too short: {t1 - t0:.2f} s of overlapping acc+gyro data; "
                            f"at least {WIN / FS:.2f} s (one 128-sample window) is needed.")
    info["t_start"], info["t_end"] = float(t0), float(t1)
    # gravity sanity check (|total acc| should be ~1 g on average)
    a_g, _ = convert_units(rec["acc"], rec["gyro"][:1], rec["acc_unit"], rec["gyro_unit"])
    mag = float(np.median(np.linalg.norm(a_g, axis=1)))
    info["median_acc_norm_g"] = mag
    if mag < 0.3:
        raise HarInputError(f"Median |acceleration| is {mag:.3f} g: the accelerometer stream seems to EXCLUDE gravity "
                            "(linear/user acceleration). The model needs total acceleration including gravity.")
    if not 0.8 <= mag <= 1.25:
        info["warnings"].append(f"Median |acceleration| = {mag:.2f} g (expected ≈ 1 g). Check the acceleration unit "
                                f"(assumed {rec['acc_unit']}).")
    return rec, info


# ---------------------------------------------------------------- axis calibration
def mapping_det(perm, sign) -> int:
    M = np.zeros((3, 3))
    for i in range(3):
        M[i, perm[i]] = sign[i]
    return int(round(np.linalg.det(M)))


def suggest_axis_mapping_proper(static_acc_g, target_gravity):
    """Like suggest_axis_mapping, but only proper rotations (det=+1) so the gyroscope keeps its handedness."""
    g = static_acc_g.reshape(-1, 3).mean(0)
    best = None
    for perm in itertools.permutations(range(3)):
        for sign in itertools.product((1, -1), repeat=3):
            if mapping_det(perm, sign) != 1:
                continue
            v = apply_axis_map(g[None], perm, sign)[0]
            cos = float(v @ target_gravity / (np.linalg.norm(v) * np.linalg.norm(target_gravity) + 1e-12))
            if best is None or cos > best[2]:
                best = (perm, sign, cos)
    return best


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation R with R @ a ∥ b (Rodrigues)."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:                                   # opposite vectors: 180° about any perpendicular axis
        ax = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]); ax /= np.linalg.norm(ax)
        return 2 * np.outer(ax, ax) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def body_frame_rotation(static_acc_g: np.ndarray, screen: str = "out") -> dict:
    """Rotation M (UCI = M @ phone) for a phone worn at the FRONT of the waist, from a still standing segment.

    Gravity alone fixes only the vertical axis; the heading (which horizontal direction is forward) comes from the
    protocol instead: the screen faces away from the body (screen="out") or towards it ("in").
      1. coarse axis map A (90° steps): UCI x = the in-screen phone axis closest to "up", UCI z = -phone z for a
         screen facing out (+phone z for facing in), UCI y = z × x (proper rotation). Portrait, landscape and
         upside-down are all handled.
      2. fine tilt R: the smallest rotation taking this person's standing gravity onto the UCI mean standing gravity
         (TARGET_GRAVITY), which removes how this phone happens to sit on this body.
    Checked on a labelled recording (front of waist, screen out): accuracy 0.46 → 0.95 (CNN), 0.63 → 0.89 (LSTM)
    compared with the gravity-only calibration."""
    g = np.asarray(static_acc_g, float).reshape(-1, 3).mean(0)
    u = g / (np.linalg.norm(g) + 1e-12)
    warnings = []
    if abs(u[2]) > 0.7:
        warnings.append(f"During calibration the phone lay almost flat (gravity {np.round(u, 2).tolist()} along the "
                        "screen normal). It must stand on its edge (portrait or landscape) at the front of the waist.")
    up = int(np.argmax(np.abs(u[:2])))
    ex = np.zeros(3); ex[up] = np.sign(u[up]) or 1.0
    ez = np.array([0, 0, -1.0 if screen != "in" else 1.0])
    ey = np.cross(ez, ex)
    A = np.vstack([ex, ey, ez])
    perm = tuple(int(np.argmax(np.abs(r))) for r in A)
    sign = tuple(int(np.sign(r[i])) for r, i in zip(A, perm))
    cos_coarse = float((A @ u) @ TARGET_GRAVITY / np.linalg.norm(TARGET_GRAVITY))
    R = _rotation_between(A @ u, TARGET_GRAVITY)
    angle = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    if angle > 35:
        warnings.append(f"The phone was tilted {angle:.0f}° from the expected position during calibration; the "
                        "alignment corrects it, but large tilts make the result less reliable.")
    return dict(M=R @ A, A=A, perm=perm, sign=sign, cos_coarse=cos_coarse, fine_tilt_deg=angle, screen=screen,
                warnings=warnings)


def calibrate(rec: dict, info: dict, seconds: float = 10.0):
    t0 = info["t_start"]
    t1 = min(t0 + seconds, info["t_end"])
    if t1 - t0 < 1.0:
        raise HarInputError("Calibration window shorter than 1 s.")
    _, raw = resample_uniform(rec["t_acc"], rec["acc"], FS, t0, t1)
    raw_g, _ = convert_units(raw, raw, rec["acc_unit"], "rad/s")
    perm, sign, cos = suggest_axis_mapping_proper(raw_g, TARGET_GRAVITY)
    perm_a, sign_a, cos_a = suggest_axis_mapping(raw_g, TARGET_GRAVITY)       # notebook version (all 48 maps)
    still = float(np.std(np.linalg.norm(raw_g, axis=1)))
    cal = dict(perm=tuple(int(p) for p in perm), sign=tuple(int(s) for s in sign), cos=cos, seconds=t1 - t0,
               still_std_g=still, mean_gravity_raw_g=raw_g.mean(0).round(3).tolist(),
               best_any=dict(perm=perm_a, sign=sign_a, cos=cos_a, det=mapping_det(perm_a, sign_a)))
    if cos < 0.9:
        info["warnings"].append(f"Axis calibration: cosine to UCI standing gravity is only {cos:.3f} (< 0.9). The phone "
                                "orientation does not match an axis-aligned waist mount; predictions are unreliable.")
    if still > 0.05:
        info["warnings"].append(f"Calibration segment is not still (std of |acc| = {still:.3f} g). Stand still for the "
                                "first seconds, or use a manual mapping.")
    if cos_a - cos > 0.05:
        info["warnings"].append(f"A mirrored mapping fits gravity better (cos {cos_a:.3f} vs {cos:.3f}). This usually means "
                                "the accelerometer sign convention is wrong (iOS vs Android); try the other setting.")
    return cal


# ---------------------------------------------------------------- labels and metrics
def parse_labels(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower().strip(): c for c in df.columns}
    if not {"start_s", "end_s", "activity"} <= set(cols):
        raise HarInputError(f"labels.csv needs columns start_s,end_s,activity; columns found: {list(df.columns)}")
    out = pd.DataFrame({"start_s": pd.to_numeric(df[cols["start_s"]], errors="coerce"),
                        "end_s": pd.to_numeric(df[cols["end_s"]], errors="coerce"),
                        "activity": df[cols["activity"]].astype(str).str.strip().str.upper().str.replace(" ", "_")})
    short = {s.upper(): n for s, n in zip(SHORT_NAMES, ACTIVITY_NAMES)}
    out["activity"] = out["activity"].map(lambda a: short.get(a, a))
    bad = sorted(set(out["activity"]) - set(ACTIVITY_NAMES))
    if bad:
        raise HarInputError(f"labels.csv: unknown activity name(s) {bad}; allowed: {ACTIVITY_NAMES}")
    if out[["start_s", "end_s"]].isna().any().any():
        raise HarInputError("labels.csv: start_s/end_s must be numbers (seconds).")
    return out


def find_labels(files, labels_path=None):
    if labels_path:
        return parse_labels(read_csv_flexible(UploadedFile(Path(labels_path).name, Path(labels_path).read_bytes())))
    f = _find(files, "labels.csv")
    return parse_labels(read_csv_flexible(f)) if f else None


def confusion(y_true, y_pred, n=N_CLASSES):
    cm = np.zeros((n, n), int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def macro_f1(y_true, y_pred) -> float:
    labs = np.union1d(y_true, y_pred)
    f1s = []
    for k in labs:
        tp = np.sum((y_true == k) & (y_pred == k)); fp = np.sum((y_true != k) & (y_pred == k))
        fn = np.sum((y_true == k) & (y_pred != k))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else float("nan")


# ---------------------------------------------------------------- full pipeline
@dataclass
class Result:
    table: pd.DataFrame
    summary_md: str
    info: dict
    calibration: dict | None
    metrics: dict = field(default_factory=dict)
    confusions: dict = field(default_factory=dict)
    windows: np.ndarray | None = None


def parse_perm_sign(perm, sign):
    try:
        p = tuple(int(v) for v in re.split(r"[,\s]+", str(perm).strip("() ")) if v != "")
        s = tuple(int(v) for v in re.split(r"[,\s]+", str(sign).strip("() ")) if v != "")
    except ValueError as e:
        raise HarInputError(f"Manual mapping: could not parse perm='{perm}' sign='{sign}'.") from e
    if sorted(p) != [0, 1, 2] or len(s) != 3 or any(v not in (1, -1) for v in s):
        raise HarInputError("Manual mapping: perm must be a permutation of 0,1,2 and sign three values of ±1.")
    return p, s


def run_pipeline(paths, fmt="auto", models=None, axis_mode="auto", calib_seconds=10.0,
                 perm="0,1,2", sign="1,1,1", acc_convention="auto", labels_path=None, progress=None) -> Result:
    # progress(stage, state, detail): optional callback for the live monitor (stages: load, calibrate, window, predict)
    prog = progress or (lambda *a, **k: None)
    models = tuple(models) if models else (PRIMARY_MODEL,)
    prog("load", "active")
    files = collect_files(paths)
    rec, info = load_recording(files, fmt, acc_convention)
    prog("load", "done", f"acc ≈ {info['rate_acc_hz']:.0f} Hz, gyro ≈ {info['rate_gyro_hz']:.0f} Hz → {FS} Hz")
    cal = None
    prog("calibrate", "active")
    if axis_mode == "auto":
        cal = calibrate(rec, info, float(calib_seconds))
        p, s = cal["perm"], cal["sign"]
    elif axis_mode == "manual":
        p, s = parse_perm_sign(perm, sign)
    else:
        p, s = (0, 1, 2), (1, 1, 1)
    info["perm"], info["sign"] = p, s
    prog("calibrate", "done", f"perm {list(p)}, sign {list(s)}" + (f", cos {cal['cos']:.3f}" if cal else ""))
    prog("window", "active")
    W, centers = preprocess_recording(rec, p, s)
    if len(W) == 0:
        raise HarInputError("Recording too short after resampling: no complete 2.56 s window.")
    prog("window", "done", f"{len(W)} windows of 2.56 s (9 × 128)")
    table = pd.DataFrame({"window": np.arange(len(W)), "t_center_s": np.round(centers, 3),
                          "t_start_s": np.round(centers - WIN / FS / 2, 3), "t_end_s": np.round(centers + WIN / FS / 2, 3)})
    labels = find_labels(files, labels_path)
    y = None
    if labels is not None:
        y = labels_at(labels, centers)
        table["true"] = [ACTIVITY_NAMES[i] if i >= 0 else "" for i in y]
    preds = {}
    prog("predict", "active", ", ".join(models))
    timings = []
    for m in models:
        t_inf = time.perf_counter()
        pr, probs = predict_batched(get_model(m), W)
        timings.append(f"{m} {1000 * (time.perf_counter() - t_inf):.0f} ms")
        prog("predict", "active", " · ".join(timings))
        preds[m] = pr
        table[f"pred_{m}"] = [ACTIVITY_NAMES[i] for i in pr]
        table[f"conf_{m}"] = probs.max(1).round(4)
        for k, a in enumerate(ACTIVITY_NAMES):
            table[f"p_{m}_{a}"] = probs[:, k].round(5)
    prog("predict", "done", f"{len(W)} windows · " + " · ".join(timings))
    metrics, cms = {}, {}
    if y is not None:
        lab = y >= 0
        for m, pr in preds.items():
            if lab.sum():
                metrics[m] = dict(n=int(lab.sum()), accuracy=float(np.mean(pr[lab] == y[lab])),
                                  macro_f1=macro_f1(y[lab], pr[lab]))
                cms[m] = pd.DataFrame(confusion(y[lab], pr[lab]), index=[f"true {s}" for s in SHORT_NAMES],
                                      columns=[f"pred {s}" for s in SHORT_NAMES])
        if lab.sum() == 0:
            info["warnings"].append("labels.csv was given but no window centre falls inside a labelled interval "
                                    "(check that label times use the same time base as the recording).")
    res = Result(table, "", info, cal, metrics, cms, W)
    res.summary_md = summary_markdown(res, preds)
    return res


def summary_markdown(res: Result, preds: dict) -> str:
    i, cal = res.info, res.calibration
    dur = i["t_end"] - i["t_start"]
    L = [f"### Summary",
         f"- **Format:** `{i['format']}` · platform: {i.get('platform', '?')} · accelerometer sign convention: "
         f"`{i.get('acc_convention')}`",
         f"- **Acceleration source:** {i.get('acc_source', '?')}",
         f"- **Raw sampling rate:** acc ≈ {i['rate_acc_hz']:.1f} Hz, gyro ≈ {i['rate_gyro_hz']:.1f} Hz "
         f"(resampled to {FS} Hz) · time units: {i.get('time_units')}",
         f"- **Duration (acc ∩ gyro):** {dur:.1f} s ({i['t_start']:.2f}–{i['t_end']:.2f} s) · "
         f"**windows:** {len(res.table)} (2.56 s, step 1.28 s) · median |acc| = {i['median_acc_norm_g']:.3f} g"]
    if cal:
        L.append(f"- **Axis calibration** (first {cal['seconds']:.1f} s): perm = `{cal['perm']}`, sign = `{cal['sign']}`, "
                 f"cosine = **{cal['cos']:.3f}**{' (LOW, < 0.9)' if cal['cos'] < 0.9 else ''} · stillness std |acc| = "
                 f"{cal['still_std_g']:.3f} g · raw mean gravity (g) = {cal['mean_gravity_raw_g']}")
    else:
        L.append(f"- **Axis mapping:** perm = `{i['perm']}`, sign = `{i['sign']}` (not calibrated)")
    for m, pr in preds.items():
        share = pd.Series([ACTIVITY_NAMES[k] for k in pr]).value_counts(normalize=True)
        L.append(f"- **{m} — share of time:** " + ", ".join(f"{a} {100 * v:.0f}%" for a, v in share.items()))
    if len(preds) == 2:
        a, b = preds.values()
        L.append(f"- **Agreement CNN vs LSTM:** {100 * np.mean(a == b):.1f}% of windows")
    for m, d in res.metrics.items():
        L.append(f"- **{m} vs labels** ({d['n']} labelled windows): accuracy **{100 * d['accuracy']:.1f}%**, "
                 f"macro-F1 **{100 * d['macro_f1']:.1f}%**")
    if i["warnings"]:
        L.append("\n**Warnings**")
        L += [f"- {w}" for w in i["warnings"]]
    if i["notes"]:
        L.append("\n**Notes**")
        L += [f"- {n}" for n in i["notes"]]
    return "\n".join(L)


ACTIVITY_COLORS = ["#4C72B0", "#55A868", "#8172B3", "#CCB974", "#DD8452", "#C44E52"]   # order = ACTIVITY_NAMES


def timeline_figure(res: Result):
    """One row per model (ground truth on top), each 2.56 s window coloured by its activity."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    t = res.table["t_center_s"].to_numpy()
    rows = []
    if "true" in res.table:
        rows.append(("ground truth", res.table["true"]))
    rows += [(c[5:], res.table[c]) for c in res.table.columns if c.startswith("pred_")]
    grid = np.array([[ACTIVITY_NAMES.index(a) if isinstance(a, str) and a in ACTIVITY_NAMES else np.nan
                      for a in col] for _, col in rows], float)
    step = WIN / FS / 2
    fig, ax = plt.subplots(figsize=(10, 1.3 + 0.3 * len(rows)), layout="constrained")
    ax.imshow(np.ma.masked_invalid(grid), aspect="auto", interpolation="nearest", cmap=ListedColormap(ACTIVITY_COLORS),
              vmin=-0.5, vmax=N_CLASSES - 0.5, extent=(t[0] - step / 2, t[-1] + step / 2, len(rows) - 0.5, -0.5))
    ax.set_yticks(range(len(rows)), [name for name, _ in rows], fontsize=8)
    if rows and rows[0][0] == "ground truth":
        ax.axhline(0.5, color="k", lw=1.2)
    ax.set_xlabel("time (s), window centre", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    fig.legend(handles=[Patch(color=c, label=a) for c, a in zip(ACTIVITY_COLORS, ACTIVITY_NAMES)], fontsize=7,
               loc="outside lower center", ncol=6, frameon=False)
    ax.set_title("Predicted activity per 2.56 s window (white = unlabelled)", fontsize=9)
    return fig
