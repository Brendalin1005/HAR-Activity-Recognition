"""Phone-browser recorder: token-protected page + upload API (FastAPI routes added to the Gradio server).

The page (recorder.html) records W3C `devicemotion` events and POSTs them as JSON. This module
  1. validates the payload,
  2. converts it to the notebook's "generic" layout (acc.csv / gyro.csv: t,x,y,z in m/s² and deg/s,
     labels.csv, meta.json), see "Conventions" below,
  3. runs the unchanged har_core.run_pipeline on those files (50 Hz resampling, unit conversion, proper-rotation
     axis calibration, UCI-style filtering, windowing, normalisation, prediction),
  4. stores everything in own_data/<YYYYmmdd-HHMMSS>_<name>/ so the notebook's Section 14.4 can read it.

Conventions (sources in README.md, "Phone-browser recorder"):
  * Device frame (W3C DeviceOrientation and Motion spec): x right, y towards the top of the screen, z out of the
    screen. accelerationIncludingGravity of a phone lying flat, screen up, is (0, 0, +9.8) in the spec, the same as
    Android's TYPE_ACCELEROMETER and UCI ("gravity reads +g upward").
  * rotationRate: in the spec, in WebKit (DeviceMotionClientIOS.mm / DeviceMotionData.h) and in Chromium
    (device_motion_event_pump.cc) alpha = rate about x, beta = about y, gamma = about z, in deg/s.
    So gyro (x, y, z) = (alpha, beta, gamma).  (Older docs describing alpha as "about z" mix this up with the
    *orientation* angles of deviceorientation.)
  * iOS Safari: WebKit forwards CoreMotion's (userAcceleration + gravity) · 9.80665 without a sign change, and
    CoreMotion reports a face-up phone as z = -1 g, so iOS is the NEGATIVE of the spec. acc.csv is therefore written
    in the spec/Android convention: acc = -raw on iOS, acc = raw elsewhere. The gyroscope is not changed.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import secrets
import shutil
import stat
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import signal as sps

import har_core as h
from monitor import MONITOR

try:                                   # module level: route signatures are resolved from string annotations
    from fastapi import Request
except ImportError:                    # pragma: no cover
    Request = None

HERE = Path(__file__).resolve().parent
PAGE = HERE / "recorder.html"
DASHBOARD = HERE / "dashboard.html"
DEFAULT_OWN_DATA = HERE.parents[1] / "own_data"   # <repo root>/own_data (git-ignored)
TOKEN_FILE = Path.home() / ".config" / "har-app" / "record_token"
MAX_BODY = 20 * 1024 * 1024
MAX_SAMPLES = 1_000_000
# The page offers "primary", "secondary" and "both"; names come from assets/manifest.json (DEPLOY_MODELS order).
_NAMES = h.MODEL_NAMES
MODEL_CHOICES = {"primary": (_NAMES[0],), "secondary": (_NAMES[min(1, len(_NAMES) - 1)],), "both": tuple(_NAMES[:2])}
MODEL_CHOICES.update({n: (n,) for n in _NAMES})        # explicit model names are accepted too
MODEL_CHOICES["all"] = tuple(_NAMES)                    # every deployed model (default on the phone page)
SAMPLE_KEYS = ("t", "ax", "ay", "az", "alpha", "beta", "gamma")
GYRO_FROM = ("alpha", "beta", "gamma")          # gyro x, y, z  (see module docstring)
GAP_S = 0.3
_LOCK = threading.Lock()


class PayloadError(ValueError):
    """Invalid upload (HTTP 400)."""


# ---------------------------------------------------------------- token
def get_or_create_token(token_file: Path = TOKEN_FILE) -> str:
    tok = os.environ.get("HAR_RECORD_TOKEN", "").strip()
    if tok:
        return tok
    try:
        if token_file.exists():
            tok = token_file.read_text().strip()
            if tok:
                return tok
        token_file.parent.mkdir(parents=True, exist_ok=True)
        tok = secrets.token_urlsafe(24)
        token_file.write_text(tok + "\n")
        os.chmod(token_file, stat.S_IRUSR | stat.S_IWUSR)
        return tok
    except OSError:
        return secrets.token_urlsafe(24)          # not persisted (read-only home): valid for this process only


def token_ok(given: str | None, token: str) -> bool:
    return bool(given) and secrets.compare_digest(given.encode(), token.encode())


# ---------------------------------------------------------------- payload -> streams
def detect_platform(user_agent: str, hint: str | None = None, max_touch_points: int = 0) -> str:
    ua = user_agent or ""
    if re.search(r"iPhone|iPad|iPod", ua) or ("Macintosh" in ua and (max_touch_points or 0) > 1):
        return "ios"                     # every iOS browser (Safari, Chrome = CriOS, Firefox = FxiOS) is WebKit
    if "Android" in ua:
        return "android"
    if hint in ("ios", "android"):
        return hint
    return "other"


def _num_array(v, key, n=None):
    if not isinstance(v, list):
        raise PayloadError(f"'{key}' must be a list of numbers")
    if n is not None and len(v) != n:
        raise PayloadError(f"'{key}' has {len(v)} values, expected {n}")
    try:
        return np.array([np.nan if x is None else float(x) for x in v], float)
    except (TypeError, ValueError) as e:
        raise PayloadError(f"'{key}' contains a non-numeric value") from e


def parse_payload(p) -> dict:
    """Validate the JSON sent by recorder.html and return clean numpy streams (times in s from the first sample)."""
    if not isinstance(p, dict):
        raise PayloadError("payload must be a JSON object")
    s = p.get("samples")
    if not isinstance(s, dict):
        raise PayloadError("payload.samples must be an object of equal-length arrays " + str(SAMPLE_KEYS))
    t = s.get("t")
    if not isinstance(t, list) or len(t) < 10:
        raise PayloadError("fewer than 10 samples received (did the sensor deliver any data?)")
    if len(t) > MAX_SAMPLES:
        raise PayloadError(f"too many samples ({len(t)} > {MAX_SAMPLES})")
    cols = {k: _num_array(s.get(k), k, len(t)) for k in SAMPLE_KEYS}
    interval = _num_array(s["interval"], "interval", len(t)) if isinstance(s.get("interval"), list) else None
    ok = np.all([np.isfinite(cols[k]) for k in SAMPLE_KEYS], axis=0)
    if not np.isfinite(cols["alpha"]).any():
        raise PayloadError("no rotationRate values: this device/browser has no gyroscope data; the model needs it")
    if ok.sum() < 10 or ok.mean() < 0.5:
        raise PayloadError(f"only {int(ok.sum())} of {len(t)} samples have all of acc x,y,z and rotationRate")
    t_ms = cols["t"][ok]
    order = np.argsort(t_ms, kind="stable")
    t0 = float(t_ms[order[0]])
    t_s = (t_ms - t0) / 1000.0
    acc_raw = np.c_[cols["ax"], cols["ay"], cols["az"]][ok]
    gyro = np.stack([cols[k] for k in GYRO_FROM], axis=1)[ok]
    ua = str(p.get("user_agent", ""))[:500]
    platform = detect_platform(ua, p.get("platform"), int(p.get("max_touch_points") or 0))
    acc_sign = -1.0 if platform == "ios" else 1.0
    name = re.sub(r"[^\w\-]+", "_", str(p.get("name") or "rec"), flags=re.U).strip("_")[:40] or "rec"
    model = p.get("model") or "primary"
    if model not in MODEL_CHOICES:
        raise PayloadError(f"model must be one of {list(MODEL_CHOICES)}")
    dur = float(t_s.max())
    segs = p.get("segments") or []
    if not isinstance(segs, list) or len(segs) > 2000:
        raise PayloadError("segments must be a list (≤ 2000 items)")
    labels = []
    for g in segs:
        if not isinstance(g, dict):
            raise PayloadError("each segment must be an object {activity, start_ms, end_ms}")
        act = g.get("activity")
        if act is None:
            continue
        if act not in h.ACTIVITY_NAMES:
            raise PayloadError(f"unknown activity {act!r}; allowed: {h.ACTIVITY_NAMES} or null")
        try:
            a = (float(g["start_ms"]) - t0) / 1000.0
            b = (float(g["end_ms"]) - t0) / 1000.0 if g.get("end_ms") is not None else dur
        except (KeyError, TypeError, ValueError) as e:
            raise PayloadError("segment start_ms/end_ms must be numbers") from e
        a, b = max(a, 0.0), min(b, dur)
        if b - a > 0.05:
            labels.append(dict(start_s=round(a, 3), end_s=round(b, 3), activity=act))
    events = [e for e in (p.get("events") or []) if isinstance(e, dict)][:500]
    return dict(t=t_s, acc_raw=acc_raw, acc=acc_sign * acc_raw, gyro=gyro, labels=labels, name=name, model=model,
                platform=platform, user_agent=ua, acc_sign=int(acc_sign), t0_ms=t0, duration_s=dur,
                interval_median_raw=float(np.nanmedian(interval)) if interval is not None and np.isfinite(interval).any() else None,
                events=[dict(type=str(e.get("type"))[:20], t_s=round((float(e.get("t_ms", t0)) - t0) / 1000, 3))
                        for e in events if isinstance(e.get("t_ms"), (int, float))],
                n_received=len(t), n_valid=int(ok.sum()), started_at=str(p.get("started_at", ""))[:40],
                mode="guided" if p.get("mode") == "guided" else "manual",
                screen="in" if p.get("screen") == "in" else "out")


def calib_seconds_from_labels(labels, default=10.0) -> tuple[float, str | None]:
    """Use the initial STANDING segment (≤ 10 s) for calibration."""
    if labels and labels[0]["activity"] == "STANDING" and labels[0]["start_s"] < 1.0:
        d = labels[0]["end_s"] - 0.5
        if d < 2.0:
            return 2.0, f"The first STANDING segment is only {labels[0]['end_s']:.1f} s; calibration uses 2 s anyway."
        return min(default, d), None
    return default, ("The recording does not start with a STANDING segment; calibration assumes you stood still "
                     f"for the first {default:.0f} s.")


# ---------------------------------------------------------------- diagnostics (checks of the unverified conventions)
def gyro_gravity_consistency(t, acc, gyro_deg, fs=h.FS):
    """Kinematic check of the gyro axis mapping: for a rotating phone, the gravity direction u in the device frame
    obeys du/dt = -omega x u (right-handed omega).  Returns the cosine between the measured du/dt and the prediction
    for the assumed mapping (x,y,z = alpha,beta,gamma) and for the alternative (x,y,z = beta,gamma,alpha).
    The test is insensitive to the overall sign of the accelerometer (it is linear in u)."""
    t0, t1 = float(t.min()), float(t.max())
    if t1 - t0 < 5:
        return None
    _, a = h.resample_uniform(t, acc, fs, t0, t1)
    _, w = h.resample_uniform(t, np.deg2rad(gyro_deg), fs, t0, t1)
    sos = sps.butter(2, 2.0, fs=fs, output="sos")
    a, w = sps.sosfiltfilt(sos, a, axis=0), sps.sosfiltfilt(sos, w, axis=0)
    u = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    du = np.gradient(u, axis=0) * fs
    rms = float(np.sqrt(np.mean(np.sum(w ** 2, axis=1))))
    def cos_for(perm):
        pred = -np.cross(w[:, perm], u)
        den = np.sqrt(np.sum(du ** 2) * np.sum(pred ** 2)) + 1e-12
        return float(np.sum(du * pred) / den)
    return dict(cos_assumed=round(cos_for([0, 1, 2]), 3), cos_alternative=round(cos_for([1, 2, 0]), 3),
                rms_rad_s=round(rms, 3))


DRIFT_WARN_DEG = 12.0          # STANDING / WALKING* should look like the calibration posture
SIT_TILT_WARN_DEG = 50.0       # waistband: 17° and 44° both recognised (96-100 %); loose waist bag: 58° failed
RATTLE_HZ, RATTLE_FRAC = 3.5, 0.6   # walking windows whose vertical body acc peaks above 3.5 Hz; UCI 0 %,
                                    # waistband 38 %, loose waist bag 84-94 %


def rattle_check(windows: np.ndarray, true: list) -> list:
    """Phone knocking around in its holder: for each walking class, the fraction of labelled windows whose
    vertical body acceleration (UCI channel body_acc_x, data already in the UCI frame) peaks above RATTLE_HZ.
    Human step rhythm is ~1.5-2 Hz; a loose phone adds a ~5 Hz knock that the models read as stairs."""
    fr = np.fft.rfftfreq(h.WIN, 1 / h.FS)
    band = (fr >= 0.5) & (fr <= 12)
    out = []
    for act in ("WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS"):
        idx = [i for i, a in enumerate(true) if a == act]
        if len(idx) < 3:
            continue
        v = windows[idx, 0]
        P = np.abs(np.fft.rfft((v - v.mean(1, keepdims=True)) * np.hanning(h.WIN), axis=1)) ** 2
        dom = fr[band][P[:, band].argmax(1)]
        out.append(dict(activity=act, n=len(idx), frac_above=round(float(np.mean(dom > RATTLE_HZ)), 2),
                        median_peak_hz=round(float(np.median(dom)), 2)))
    return out


def _angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12), -1, 1))))


def orientation_drift(t, acc, labels, calib_s, chunk_s=2.0) -> list:
    """How far the phone's gravity direction moved from the calibration, per labelled segment (phone frame).
    angle_deg = total change (median over 2 s chunks); roll_deg = the part within the screen plane, i.e. the phone
    turning in the bag/waistband. Sitting and lying change the angle on purpose; standing and walking should not.
    Correcting drift automatically is NOT done: in the UCI data part of the SITTING/STANDING cue is the same kind of
    tilt, and a roll correction that fixed a loose waist bag destroyed SITTING on a properly worn phone."""
    g0 = acc[t <= calib_s].mean(0)
    out = []
    for seg in labels:
        m = (t >= seg["start_s"]) & (t < seg["end_s"])
        if m.sum() < 20:
            continue
        ts, a = t[m], acc[m]
        k = np.floor((ts - ts[0]) / chunk_s).astype(int)
        g = np.array([a[k == i].mean(0) for i in np.unique(k) if (k == i).sum() >= 10])
        if not len(g):
            continue
        ang = [_angle(x, g0) for x in g]
        roll = [_angle(np.r_[x[:2], 0], np.r_[g0[:2], 0]) for x in g]
        out.append(dict(activity=seg["activity"], start_s=seg["start_s"], end_s=seg["end_s"],
                        angle_deg=round(float(np.median(ang)), 1), roll_deg=round(float(np.median(roll)), 1),
                        max_angle_deg=round(float(np.max(ang)), 1)))
    return out


def recorder_checks(rec: dict, calib_s: float) -> tuple[list, list, dict]:
    warnings, notes, diag = [], [], {}
    t, acc = rec["t"], rec["acc"]
    d = np.diff(np.sort(t))
    fs = float(1 / np.median(d[d > 0])) if (d > 0).any() else float("nan")
    diag["fs_estimate"] = round(fs, 2)
    if fs < 40:
        warnings.append(f"Browser delivered only ≈{fs:.0f} Hz motion events (≥ 50 Hz expected).")
    gaps = d[d > GAP_S]
    diag["gaps"] = dict(n=int(len(gaps)), longest_s=round(float(gaps.max()), 2) if len(gaps) else 0.0)
    if len(gaps):
        warnings.append(f"{len(gaps)} gap(s) without sensor data (longest {gaps.max():.1f} s) — screen locked, app "
                        "switched or browser throttled. The pipeline interpolates across gaps; windows there are unreliable.")
    if rec["platform"] == "other":
        warnings.append("Platform not recognised as iOS or Android (user agent: "
                        f"{rec['user_agent'][:80]!r}); assumed the W3C/Android accelerometer sign.")
    m = t <= calib_s
    g = acc[m].mean(0) if m.any() else acc.mean(0)
    n = float(np.linalg.norm(g)) or 1.0
    diag["calib_mean_acc_ms2"] = [round(float(v), 3) for v in g]
    yr = g[1] / n
    if yr > 0.8:
        notes.append(f"Phone upright during calibration (y = {g[1]:.2f} m/s², |g| = {n:.2f}): consistent with the "
                     f"assumed {'iOS (negated)' if rec['acc_sign'] < 0 else 'spec/Android'} accelerometer sign.")
    elif abs(g[0]) / n > 0.8:
        notes.append(f"Phone in landscape during calibration (x = {g[0]:.2f} m/s²); handled by the body-frame alignment.")
    elif yr < -0.8:
        warnings.append(f"During calibration the accelerometer reads y = {g[1]:.2f} m/s² (≈ -g). Either the phone was "
                        "upside down, or this browser's accelerometer sign is the OPPOSITE of the one assumed for "
                        f"platform '{rec['platform']}'. If the phone was upright, the sign handling is wrong: report it.")
    else:
        warnings.append(f"Phone neither upright nor in landscape during calibration (mean acc "
                        f"{diag['calib_mean_acc_ms2']} m/s²). The protocol is: phone on its edge at the front of the "
                        "waist, screen facing out (or in, if selected).")
    gc = gyro_gravity_consistency(t, acc, rec["gyro"])
    diag["gyro_check"] = gc
    if gc and gc["rms_rad_s"] > 0.15:
        if gc["cos_assumed"] < 0.5 and gc["cos_alternative"] > gc["cos_assumed"] + 0.2:
            warnings.append(f"Gyro/gravity consistency check fails for the assumed axis mapping x,y,z = alpha,beta,gamma "
                            f"(cos {gc['cos_assumed']:.2f}) and favours x,y,z = beta,gamma,alpha (cos "
                            f"{gc['cos_alternative']:.2f}). This browser may label rotationRate differently: report it.")
        else:
            verdict = ("consistent" if gc["cos_assumed"] >= 0.3 else
                       "inconclusive - normal for a body-worn phone, where walking accelerations swamp the gravity "
                       "direction; only a clearly better alternative mapping would indicate a problem")
            notes.append(f"Gyro/gravity consistency (x,y,z = alpha,beta,gamma): cos {gc['cos_assumed']:.2f} "
                         f"(alternative beta,gamma,alpha: {gc['cos_alternative']:.2f}): {verdict}.")
    drift = orientation_drift(t, acc, rec["labels"], calib_s)
    diag["orientation_drift"] = drift
    for dr in drift:
        if dr["start_s"] < calib_s:                     # the calibration segment itself
            continue
        if dr["activity"] == "STANDING" or dr["activity"].startswith("WALKING"):
            if dr["angle_deg"] > DRIFT_WARN_DEG:
                where = ("mostly within the screen plane: the phone turned in the bag / waistband"
                         if dr["roll_deg"] > 0.6 * dr["angle_deg"] else "the phone tipped forward/backward")
                warnings.append(f"Orientation drift: during {dr['activity']} ({dr['start_s']:.0f}–{dr['end_s']:.0f} s) the "
                                f"phone was {dr['angle_deg']:.0f}° away from its calibration orientation ({where}). The "
                                "model then sees a different posture (e.g. walking read as sitting). Fix the phone firmly "
                                "and record again; predictions in this segment are unreliable.")
    for dr in drift:
        if dr["activity"] == "SITTING" and dr["angle_deg"] > SIT_TILT_WARN_DEG:
            warnings.append(f"Sitting tilt: during SITTING ({dr['start_s']:.0f}–{dr['end_s']:.0f} s) the phone tilted "
                            f"{dr['angle_deg']:.0f}° from standing (UCI sitting ~15°; up to ~45° was still recognised in our "
                            "recordings). The holder probably folded over the thighs (waist bag). Wear the phone higher / "
                            "tighter; sitting predictions in this segment may be unreliable.")
    if drift:
        notes.append("Orientation vs calibration per segment: " + "; ".join(
            f"{d['activity']} {d['angle_deg']:.0f}° (in-plane {d['roll_deg']:.0f}°)" for d in drift)
            + f". Sitting/lying tilt on purpose; standing/walking above {DRIFT_WARN_DEG:.0f}° is flagged.")
    for e in rec["events"]:
        if e["type"] == "hidden":
            if e["t_s"] < 0:                          # before the first kept sample (countdown): nothing lost
                notes.append(f"The page was hidden during the countdown (t = {e['t_s']:.1f} s); no data was lost.")
            else:
                warnings.append(f"The page was hidden at t = {e['t_s']:.1f} s (screen locked / app switched).")
    return warnings, notes, diag


# ---------------------------------------------------------------- write + run the existing pipeline
def write_generic(rec: dict, d: Path):
    d.mkdir(parents=True, exist_ok=True)
    for f, xyz in (("acc.csv", rec["acc"]), ("gyro.csv", rec["gyro"])):
        pd.DataFrame(np.c_[rec["t"], xyz], columns=["t", "x", "y", "z"]).to_csv(d / f, index=False, float_format="%.6f")
    if rec["labels"]:
        pd.DataFrame(rec["labels"], columns=["start_s", "end_s", "activity"]).to_csv(d / "labels.csv", index=False)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def _png_b64(res) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = h.timeline_figure(res)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _unique_dir(root: Path, stem: str) -> Path:
    d, i = root / stem, 2
    while d.exists():
        d, i = root / f"{stem}-{i}", i + 1
    return d


def _with_calibration(progress, bf):
    """run_pipeline is called with axis_mode="none" (data already aligned): report the real calibration instead."""
    def cb(stage, state, detail=""):
        if progress is None:
            return
        if stage == "calibrate" and state == "done":
            detail = (f"perm {list(bf['perm'])}, sign {list(bf['sign'])} (screen {bf['screen']}), "
                      f"fine tilt {bf['fine_tilt_deg']:.1f}°")
        progress(stage, state, detail)
    return cb


def process_upload(payload, own_data: Path | None = None, now: datetime | None = None, with_png: bool = True,
                   progress=None) -> dict:
    """Validate, convert, run har_core.run_pipeline, persist. Raises PayloadError / h.HarInputError.
    progress(stage, state, detail) is an optional callback for the live monitor (see monitor.STAGES)."""
    prog = progress or (lambda *a, **k: None)
    own_data = Path(own_data or os.environ.get("HAR_OWN_DATA_DIR") or DEFAULT_OWN_DATA)
    prog("validate", "active")
    rec = parse_payload(payload)
    prog("validate", "done", f"{rec['n_valid']}/{rec['n_received']} samples · {rec['duration_s']:.1f} s · "
                             f"{rec['platform']} · {len(rec['labels'])} labelled segment(s)")
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    calib_s, calib_msg = calib_seconds_from_labels(rec["labels"])
    # Body-frame alignment (har_core.body_frame_rotation): heading from the screen-out protocol + fine tilt from the
    # first STANDING seconds. acc.csv / gyro.csv are written already rotated into the UCI frame (meta perm/sign =
    # identity), so the notebook's Section 14.4 reads them unchanged; raw_upload.json keeps the phone-frame data.
    still = rec["t"] <= calib_s
    if still.sum() < 10:
        raise PayloadError("not enough samples in the calibration segment")
    bf = h.body_frame_rotation(rec["acc"][still] / h.G0, rec["screen"])
    aligned = dict(rec, acc=rec["acc"] @ bf["M"].T, gyro=rec["gyro"] @ bf["M"].T)
    stage = Path(tempfile.mkdtemp(prefix="har_rec_"))
    try:
        write_generic(aligned, stage)
        try:
            with _LOCK:
                res = h.run_pipeline(sorted(str(p) for p in stage.glob("*.csv")), fmt="generic",
                                     models=MODEL_CHOICES[rec["model"]], axis_mode="none",
                                     acc_convention="android",      # acc.csv is already in the spec/Android sign
                                     progress=_with_calibration(progress, bf))
        except h.HarInputError as e:
            own_data.mkdir(parents=True, exist_ok=True)
            fail = own_data / f"_failed_{stamp}_{rec['name']}.json"   # a file, so Section 14.4 (dirs only) skips it
            fail.write_text(json.dumps({"error": str(e), "payload": payload}))
            raise
        prog("checks", "active")
        w, n, diag = recorder_checks(rec, calib_s)
        if "true" in res.table and res.windows is not None:
            diag["rattle"] = rattle_check(res.windows, res.table["true"].tolist())
            for rc in diag["rattle"]:
                if rc["frac_above"] >= RATTLE_FRAC:
                    w.append(f"Phone knocking in its holder: in {100 * rc['frac_above']:.0f}% of the {rc['activity']} "
                             f"windows the vertical vibration peaks above {RATTLE_HZ} Hz (typically {rc['median_peak_hz']} "
                             "Hz; a step rhythm is ~1.5-2 Hz). The phone bounces in a loose bag/holder and the models "
                             "read this as stairs. Fix it firmly (fill the bag, or use the waistband).")
        prog("checks", "done", f"{len(w)} warning(s) · ≈{diag['fs_estimate']:.0f} Hz")
        if calib_msg:
            w.insert(0, calib_msg)
        info = res.info
        info["platform"] = rec["platform"]
        info["acc_convention"] = "ios (negated on the server)" if rec["acc_sign"] < 0 else "spec / android (unchanged)"
        info["acc_source"] = "browser devicemotion accelerationIncludingGravity (gyro x,y,z = rotationRate alpha,beta,gamma)"
        info["warnings"] = w + bf["warnings"] + info["warnings"]
        info["notes"] = n + info["notes"]
        preds = {c[5:]: res.table[c].map(h.ACTIVITY_NAMES.index).to_numpy()
                 for c in res.table.columns if c.startswith("pred_")}
        g_raw = rec["acc"][still].mean(0) / h.G0
        cal = dict(perm=bf["perm"], sign=bf["sign"], cos=bf["cos_coarse"], seconds=float(calib_s),
                   still_std_g=float(np.std(np.linalg.norm(rec["acc"][still] / h.G0, axis=1))),
                   mean_gravity_raw_g=np.round(g_raw, 3).tolist(), fine_tilt_deg=round(bf["fine_tilt_deg"], 1),
                   screen=bf["screen"], method="screen-out heading + fine tilt to UCI standing gravity")
        res.calibration = cal
        info["notes"].append(f"Body-frame alignment: coarse map perm {list(bf['perm'])} sign {list(bf['sign'])} "
                             f"(screen {bf['screen']}), then {bf['fine_tilt_deg']:.1f}° fine tilt so that the first "
                             f"{calib_s:.0f} s of STANDING match the UCI standing gravity. These calibration seconds "
                             "are also scored as STANDING, which makes that class slightly optimistic.")
        res.summary_md = h.summary_markdown(res, preds)
        prog("save", "active")
        own_data.mkdir(parents=True, exist_ok=True)
        out = _unique_dir(own_data, f"{stamp}_{rec['name']}")
        meta = dict(format="generic", perm=[0, 1, 2], sign=[1, 1, 1], platform=rec["platform"],
                    aligned_to_uci=True, rotation_uci_from_phone=np.round(bf["M"], 6).tolist(),
                    coarse_perm=list(bf["perm"]), coarse_sign=list(bf["sign"]), fine_tilt_deg=bf["fine_tilt_deg"],
                    screen=bf["screen"],
                    user_agent=rec["user_agent"], fs_estimate=diag["fs_estimate"], source="web-recorder",
                    acc_sign_applied=rec["acc_sign"],
                    acc_note="acc.csv = accelerationIncludingGravity in m/s², W3C/Android sign (+g upward; "
                             "multiplied by -1 on iOS), ROTATED into the UCI body frame (rotation_uci_from_phone)",
                    gyro_note="gyro.csv = rotationRate (x,y,z = alpha,beta,gamma) in deg/s, same rotation", calib_seconds=calib_s,
                    calibration_cos=cal["cos"], name=rec["name"], model=rec["model"], started_at=rec["started_at"],
                    label_mode=rec["mode"],
                    interval_median_raw=rec["interval_median_raw"], n_samples=rec["n_valid"],
                    duration_s=round(rec["duration_s"], 3))
        h.save_json(_jsonable(meta), stage / "meta.json")
        show = [c for c in res.table.columns if not c.startswith("p_")]
        res.table.to_csv(stage / "predictions.csv", index=False)
        share = {m: {h.ACTIVITY_NAMES[k]: round(float(np.mean(p == k)), 4) for k in np.unique(p)}
                 for m, p in preds.items()}
        result = dict(ok=True, saved_as=out.name, name=rec["name"], platform=rec["platform"],
                      acc_sign_applied=rec["acc_sign"], duration_s=round(info["t_end"] - info["t_start"], 2),
                      n_windows=len(res.table), fs_raw=diag["fs_estimate"], median_acc_norm_g=info["median_acc_norm_g"],
                      calibration=dict(perm=cal["perm"], sign=cal["sign"], cos=round(cal["cos"], 4),
                                       seconds=cal["seconds"], still_std_g=round(cal["still_std_g"], 4),
                                       mean_gravity_raw_g=cal["mean_gravity_raw_g"],
                                       fine_tilt_deg=cal["fine_tilt_deg"], screen=cal["screen"]),
                      models=list(preds), share=share, metrics=res.metrics,
                      model_params={e["name"]: e["n_params"] for e in h.MANIFEST["models"] if e["name"] in preds},
                      confusion={m: dict(labels=h.SHORT_NAMES, matrix=cm.to_numpy().tolist())
                                 for m, cm in res.confusions.items()},
                      warnings=info["warnings"], notes=info["notes"], diagnostics=diag, labels=rec["labels"],
                      summary_md=res.summary_md, columns=show, rows=res.table[show].to_numpy().tolist())
        result = _jsonable(result)
        (stage / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
        (stage / "raw_upload.json").write_text(json.dumps(payload))
        shutil.copytree(stage, out)
        prog("save", "done", f"own_data/{out.name}/")
        if with_png:
            result["timeline_png"] = _png_b64(res)
        return result
    finally:
        shutil.rmtree(stage, ignore_errors=True)


# ---------------------------------------------------------------- HTTP routes
def register_routes(app, token: str, own_data: Path | None = None, max_body: int = MAX_BODY):
    """Add GET /record, POST /record/api/upload, POST /record/api/live (heartbeat), GET /monitor (live dashboard)
    and GET /monitor/api/state to a FastAPI app (here: the running Gradio server's app).
    Gradio's login does not cover these routes, so each one checks the secret token itself."""
    from fastapi.responses import HTMLResponse, JSONResponse
    from starlette.concurrency import run_in_threadpool

    sec = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer", "X-Robots-Tag": "noindex, nofollow",
           "X-Content-Type-Options": "nosniff"}

    def deny():
        return JSONResponse({"ok": False, "error": "invalid or missing token"}, status_code=401, headers=sec)

    async def record_page(request: Request):
        if not token_ok(request.query_params.get("k"), token):
            return HTMLResponse("<h1>401</h1><p>Recorder link is missing or has a wrong key (k=...).</p>",
                                status_code=401, headers=sec)
        opts = "".join(f'<label><input type="radio" name="model" value="{n}"><span>{n}</span></label>' for n in _NAMES)
        page = PAGE.read_text(encoding="utf-8").replace("{{MODEL_OPTIONS}}", opts)
        return HTMLResponse(page, headers=sec)

    async def dashboard_page(request: Request):
        if not token_ok(request.query_params.get("k"), token):
            return HTMLResponse("<h1>401</h1><p>Dashboard link is missing or has a wrong key (k=...).</p>",
                                status_code=401, headers=sec)
        # Show only the models deployed now: older recordings were scored with more models (kept on disk).
        cfg = f"<script>window.HAR_MODELS = {json.dumps(h.MODEL_NAMES)}; window.HAR_MODELS_KEY = 'deployed';</script>"
        page = DASHBOARD.read_text(encoding="utf-8").replace("<title>HAR live monitor</title>",
                                                             "<title>HAR live monitor</title>" + cfg, 1)
        return HTMLResponse(page, headers=sec)

    async def dashboard_mine(request: Request):
        """Same dashboard, showing only the project owner's own models (h.OWN_MODEL_NAMES)."""
        if not token_ok(request.query_params.get("k"), token):
            return HTMLResponse("<h1>401</h1><p>Dashboard link is missing or has a wrong key (k=...).</p>",
                                status_code=401, headers=sec)
        page = DASHBOARD.read_text(encoding="utf-8")
        cfg = f"<script>window.HAR_MODELS = {json.dumps(h.OWN_MODEL_NAMES)}; window.HAR_MODELS_KEY = 'mine';</script>"
        page = page.replace("<title>HAR live monitor</title>", "<title>HAR live monitor · my models</title>" + cfg, 1)
        page = page.replace('<span class="en">server-side pipeline</span>', '<span class="en">my models only</span>', 1)
        return HTMLResponse(page, headers=sec)

    async def state(request: Request):
        if not token_ok(request.query_params.get("k"), token):
            return deny()
        try:
            since = int(request.query_params.get("since", "-1"))
        except ValueError:
            since = -1
        return JSONResponse(MONITOR.snapshot(since), headers=sec)

    async def png(request: Request):
        if not token_ok(request.query_params.get("k"), token):
            return deny()
        sid = request.query_params.get("sid", "")
        which = request.query_params.get("models")
        if which in ("mine", "deployed"):
            names = h.OWN_MODEL_NAMES if which == "mine" else h.MODEL_NAMES
            return JSONResponse({"png": await run_in_threadpool(lambda: _own_png(sid, which, names))}, headers=sec)
        return JSONResponse({"png": MONITOR.png(sid)}, headers=sec)

    _own_cache: dict = {}

    def _own_png(sid: str, which: str = "mine", names=None):
        """Timeline of a subset of models (owner's / currently deployed), redrawn from the saved predictions.csv
        (cached per recording and subset)."""
        names = h.OWN_MODEL_NAMES if names is None else names
        saved = MONITOR.saved_as(sid)
        base = Path(own_data or os.environ.get("HAR_OWN_DATA_DIR") or DEFAULT_OWN_DATA)
        f = base / saved / "predictions.csv" if saved else None
        if f is None or not f.exists():
            return None
        if (saved, which) not in _own_cache:
            t = pd.read_csv(f, keep_default_na=False)
            keep = [c for c in t.columns if not c.startswith("pred_") or c[5:] in names]
            _own_cache[(saved, which)] = _png_b64(SimpleNamespace(table=t[keep]))
        return _own_cache[(saved, which)]

    async def delete(request: Request):
        if not token_ok(request.headers.get("x-record-token") or request.query_params.get("k"), token):
            return deny()
        try:
            sid = str(json.loads((await request.body()).decode("utf-8"))["sid"])
        except Exception:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": "body must be {\"sid\": ...}"}, status_code=400, headers=sec)
        res = MONITOR.delete(sid)
        return JSONResponse(res, status_code=200 if res["ok"] else 409, headers=sec)

    async def live(request: Request):
        """Heartbeat from the phone while it records (small JSON, once a second)."""
        if not token_ok(request.headers.get("x-record-token") or request.query_params.get("k"), token):
            return deny()
        body = await request.body()
        if len(body) > 8192:
            return JSONResponse({"ok": False, "error": "heartbeat too large"}, status_code=413, headers=sec)
        try:
            info = json.loads(body.decode("utf-8"))
            assert isinstance(info, dict) and info.get("sid")
        except Exception:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": "bad heartbeat"}, status_code=400, headers=sec)
        MONITOR.heartbeat(str(info["sid"]), info)
        return JSONResponse({"ok": True}, headers=sec)

    async def upload(request: Request):
        if not token_ok(request.headers.get("x-record-token") or request.query_params.get("k"), token):
            return deny()
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > max_body:
            return JSONResponse({"ok": False, "error": f"upload larger than {max_body // 2**20} MB"},
                                status_code=413, headers=sec)
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > max_body:
                return JSONResponse({"ok": False, "error": f"upload larger than {max_body // 2**20} MB"},
                                    status_code=413, headers=sec)
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            return JSONResponse({"ok": False, "error": f"body is not valid JSON: {e}"}, status_code=400, headers=sec)
        sid = MONITOR.begin_upload(payload.get("sid") if isinstance(payload, dict) else None, len(body))
        if isinstance(payload, dict) and isinstance(payload.get("name"), str):
            MONITOR.heartbeat(sid, {"name": payload["name"], "platform": payload.get("platform")})
        progress = lambda key, st, detail="": MONITOR.stage(sid, key, st, detail)  # noqa: E731
        try:
            t = time.time()
            res = await run_in_threadpool(lambda: process_upload(payload, own_data, progress=progress))
            res["processing_s"] = round(time.time() - t, 2)
            MONITOR.finish(sid, res)
            return JSONResponse(res, headers=sec)
        except PayloadError as e:
            MONITOR.fail(sid, str(e))
            return JSONResponse({"ok": False, "error": str(e)}, status_code=400, headers=sec)
        except h.HarInputError as e:
            MONITOR.fail(sid, str(e))
            return JSONResponse({"ok": False, "error": str(e), "saved_raw": True}, status_code=422, headers=sec)
        except Exception as e:  # noqa: BLE001
            MONITOR.fail(sid, f"server error ({type(e).__name__}): {e}")
            return JSONResponse({"ok": False, "error": f"server error ({type(e).__name__}): {e}"}, status_code=500,
                                headers=sec)

    app.add_api_route("/record", record_page, methods=["GET"], include_in_schema=False)
    app.add_api_route("/record/api/upload", upload, methods=["POST"], include_in_schema=False)
    app.add_api_route("/record/api/live", live, methods=["POST"], include_in_schema=False)
    app.add_api_route("/monitor", dashboard_page, methods=["GET"], include_in_schema=False)
    app.add_api_route("/monitor/mine", dashboard_mine, methods=["GET"], include_in_schema=False)
    app.add_api_route("/monitor/api/state", state, methods=["GET"], include_in_schema=False)
    app.add_api_route("/monitor/api/png", png, methods=["GET"], include_in_schema=False)
    app.add_api_route("/monitor/api/delete", delete, methods=["POST"], include_in_schema=False)
    MONITOR.attach(Path(own_data or os.environ.get("HAR_OWN_DATA_DIR") or DEFAULT_OWN_DATA))
    return app
