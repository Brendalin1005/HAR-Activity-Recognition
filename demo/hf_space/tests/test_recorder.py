"""Tests for the phone-browser recorder (recorder.py). Run with `python tests/test_recorder.py` or `pytest tests/`.

Synthetic devicemotion payloads are physically consistent: the phone (upright, W3C device frame) pitches about its
x axis, the gravity direction follows that rotation and rotationRate.alpha (= rate about x) is its derivative.
"""
import atexit
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import har_core as h  # noqa: E402
import recorder as r  # noqa: E402

_TMP = Path(tempfile.mkdtemp(prefix="har_rec_test_"))
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)
UA = {"ios": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) "
             "Version/18.1 Mobile/15E148 Safari/604.1",
      "android": "Mozilla/5.0 (Linux; Android 15; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) "
                 "Chrome/131.0.0.0 Mobile Safari/537.36"}
SEGS = (("STANDING", 10), ("WALKING", 20), ("SITTING", 10))


def make_payload(variant="android", ua=None, seed=0, segs=SEGS, fs=60.0, name="synthetic test"):
    """devicemotion-like payload. Spec frame: x right, y up (top of screen), z out of the screen.
    variant 'ios' negates accelerationIncludingGravity (WebKit/CoreMotion sign), gyro unchanged."""
    rng = np.random.default_rng(seed)
    total = sum(d for _, d in segs)
    dt = np.clip(1000 / fs + rng.normal(0, 2.0, int(total * fs * 1.2)), 4, None)      # ms, jittered
    t_rel = np.cumsum(dt) - dt[0]
    t_rel = t_rel[t_rel < total * 1000]
    ts = t_rel / 1000
    theta = np.zeros_like(ts)                     # pitch about device x (rad)
    lin = np.zeros((len(ts), 3))                  # linear acceleration (m/s², device frame)
    start = 0.0
    for act, dur in segs:
        m = (ts >= start) & (ts < start + dur)
        tt = ts[m] - start
        if act == "STANDING":
            theta[m] = np.deg2rad(0.5) * np.sin(2 * np.pi * 0.3 * tt)
        elif act.startswith("WALKING"):
            theta[m] = np.deg2rad(8) * np.sin(2 * np.pi * 1.0 * tt)
            lin[m, 1] = 0.25 * h.G0 * np.sin(2 * np.pi * 2.0 * tt)
            lin[m, 0] = 0.1 * h.G0 * np.cos(2 * np.pi * 1.0 * tt)      # lateral sway, 90° out of phase with the pitch rate
        elif act == "SITTING":
            theta[m] = np.deg2rad(25) * np.clip(tt, 0, 1) ** 2 * (3 - 2 * np.clip(tt, 0, 1))   # smooth 1 s tilt
        start += dur
    tilt0 = np.deg2rad(3)
    th = theta + tilt0
    u = np.c_[np.zeros_like(th), np.cos(th), -np.sin(th)]     # 'up' in the device frame after pitching by th about x
    acc = h.G0 * u + lin + rng.normal(0, 0.05, u.shape)
    wx = np.gradient(theta, ts)                               # rad/s about x
    gyro = np.c_[np.rad2deg(wx), np.zeros_like(wx), np.zeros_like(wx)] + rng.normal(0, 0.3, u.shape)
    if variant == "ios":
        acc = -acc
    t_ms = 81234.5 + t_rel
    marks, s0 = [], t_ms[0]
    for act, dur in segs:
        marks.append({"activity": act, "start_ms": s0, "end_ms": s0 + dur * 1000}); s0 += dur * 1000
    marks[-1]["end_ms"] = None
    return {"version": 1, "name": name, "model": "CNN-100k", "user_agent": ua or UA[variant], "platform": variant,
            "max_touch_points": 5, "started_at": "2026-11-26T10:00:00Z",
            "samples": {"t": t_ms.round(3).tolist(), "ax": acc[:, 0].round(4).tolist(), "ay": acc[:, 1].round(4).tolist(),
                        "az": acc[:, 2].round(4).tolist(), "alpha": gyro[:, 0].round(4).tolist(),
                        "beta": gyro[:, 1].round(4).tolist(), "gamma": gyro[:, 2].round(4).tolist(),
                        "interval": [16.667] * len(t_ms)},
            "segments": marks, "events": []}


def _own():
    return Path(tempfile.mkdtemp(dir=_TMP))


def notebook_read(d: Path):
    """What har_project.ipynb Section 14.4 does with an own_data/<rec>/ folder."""
    meta = json.loads((d / "meta.json").read_text())
    rec = h.load_phone_recording(d, meta.get("format", "sensorlogger"))
    W, centers = h.preprocess_recording(rec, tuple(meta.get("perm", (0, 1, 2))), tuple(meta.get("sign", (1, 1, 1))))
    lab = h.labels_at(pd.read_csv(d / "labels.csv"), centers) if (d / "labels.csv").exists() else None
    return meta, W, centers, lab


# ------------------------------------------------------------------ processing
def test_process_android_and_ios():
    outs = {}
    for variant in ("android", "ios"):
        own = _own()
        res = r.process_upload(make_payload(variant), own_data=own)
        d = own / res["saved_as"]
        assert res["ok"] and res["platform"] == variant and res["acc_sign_applied"] == (-1 if variant == "ios" else 1)
        assert res["saved_as"].endswith("_synthetic_test"), res["saved_as"]
        # files in the documented layout
        for f in ("acc.csv", "gyro.csv", "labels.csv", "meta.json", "result.json", "predictions.csv", "raw_upload.json"):
            assert (d / f).exists(), f
        acc, gyr = pd.read_csv(d / "acc.csv"), pd.read_csv(d / "gyro.csv")
        assert list(acc.columns) == ["t", "x", "y", "z"] and list(gyr.columns) == ["t", "x", "y", "z"]
        assert acc.t.iloc[0] == 0 and abs(acc.t.iloc[-1] - 40) < 0.1
        st = acc[acc.t < 9]
        g = st[["x", "y", "z"]].mean().to_numpy()                    # acc.csv is in the UCI body frame:
        cosg = g @ h.TARGET_GRAVITY / (np.linalg.norm(g) * np.linalg.norm(h.TARGET_GRAVITY))
        assert cosg > 0.999 and abs(np.linalg.norm(g) - h.G0) < 0.2, (g, cosg)   # standing gravity = UCI standing
        raw = json.loads((d / "raw_upload.json").read_text())["samples"]       # phone frame kept in the raw upload
        assert (np.mean(raw["ay"][:300]) > 9) == (variant == "android")
        labels = pd.read_csv(d / "labels.csv")
        assert list(labels.activity) == ["STANDING", "WALKING", "SITTING"]
        assert np.allclose(labels.start_s, [0, 10, 30], atol=0.05) and abs(labels.end_s.iloc[-1] - 40) < 0.1
        meta = json.loads((d / "meta.json").read_text())
        for k in ("format", "perm", "sign", "platform", "user_agent", "fs_estimate"):
            assert k in meta, k
        assert meta["format"] == "generic" and abs(meta["fs_estimate"] - 60) < 3
        # pipeline results
        assert res["calibration"]["cos"] >= 0.95, res["calibration"]
        assert res["n_windows"] == len(res["rows"])
        meta, W, centers, lab = notebook_read(d)
        assert len(W) == res["n_windows"], (len(W), res["n_windows"])
        exp_n = (int(np.floor(40 * h.FS)) - h.WIN) // (h.WIN // 2) + 1
        assert abs(res["n_windows"] - exp_n) <= 1, (res["n_windows"], exp_n)
        # labels mapped to windows (same as the notebook's labels_at)
        true = [row[res["columns"].index("true")] for row in res["rows"]]
        assert true == [h.ACTIVITY_NAMES[i] if i >= 0 else "" for i in lab]
        c = pd.Series(true).value_counts()
        assert set(c.index) == {"STANDING", "WALKING", "SITTING"} and c["WALKING"] >= 13, c
        assert "CNN-100k" in res["metrics"] and res["metrics"]["CNN-100k"]["n"] == len(true)
        # notebook-style prediction equals the stored predictions
        pred, _ = h.predict_windows(h.get_model("CNN-100k"), W)
        stored = pd.read_csv(d / "predictions.csv")["pred_CNN-100k"].tolist()
        assert [h.ACTIVITY_NAMES[i] for i in pred] == stored
        # gyro mapping check is consistent with alpha = rate about x
        gc = res["diagnostics"]["gyro_check"]
        assert gc["cos_assumed"] > 0.7 and gc["cos_alternative"] < 0.3, gc
        assert res["timeline_png"][:8] == "iVBORw0K"                          # PNG
        assert not any("OPPOSITE" in w for w in res["warnings"]), res["warnings"]
        outs[variant] = (acc, res)
        print(f"  {variant}: {res['n_windows']} windows, cos {res['calibration']['cos']:.3f}, perm/sign "
              f"{res['calibration']['perm']}/{res['calibration']['sign']}, gyro check {gc}, "
              f"CNN acc on synthetic {res['metrics']['CNN-100k']['accuracy']:.2f} (illustration only)")
    a, b = outs["android"][0], outs["ios"][0]
    assert np.allclose(a[["x", "y", "z"]], b[["x", "y", "z"]], atol=1e-3)      # iOS sign handled -> same data


def test_wrong_platform_sign_is_flagged():
    res = r.process_upload(make_payload("ios", ua=UA["android"]), own_data=_own())   # iOS data, Android UA
    assert any("OPPOSITE" in w for w in res["warnings"]), res["warnings"]


def test_unlabelled_gap_and_no_initial_standing():
    p = make_payload("android")
    p["segments"][1]["activity"] = None                     # 'pause' button during walking
    res = r.process_upload(p, own_data=_own())
    d = _own()
    labels = [x["activity"] for x in res["labels"]]
    assert labels == ["STANDING", "SITTING"], labels
    true = [row[res["columns"].index("true")] for row in res["rows"]]
    assert "" in true and "WALKING" not in true
    p = make_payload("android", segs=(("WALKING", 15), ("STANDING", 10)))
    res = r.process_upload(p, own_data=d)
    assert any("does not start with a STANDING" in w for w in res["warnings"])


def test_payload_validation_and_failed_upload_kept_as_file():
    for bad, needle in (([], "JSON object"), ({"samples": {"t": [1, 2]}}, "fewer than 10"),
                        ({**make_payload(), "model": "GPT"}, "model must be"),
                        ({**make_payload(), "segments": [{"activity": "JUMPING", "start_ms": 0}]}, "unknown activity")):
        try:
            r.parse_payload(bad)
        except r.PayloadError as e:
            assert needle in str(e), (needle, str(e))
        else:
            raise AssertionError(needle)
    p = make_payload()
    p["samples"]["alpha"] = [None] * len(p["samples"]["t"])
    try:
        r.parse_payload(p)
        raise AssertionError("no gyro accepted")
    except r.PayloadError as e:
        assert "gyroscope" in str(e)
    own = _own()
    short = make_payload(segs=(("STANDING", 2.0),))
    try:
        r.process_upload(short, own_data=own)
        raise AssertionError("too short accepted")
    except h.HarInputError as e:
        assert "too short" in str(e)
    kept = list(own.iterdir())
    assert len(kept) == 1 and kept[0].is_file() and kept[0].name.startswith("_failed_"), kept


def test_platform_detection():
    assert r.detect_platform(UA["ios"]) == "ios"
    assert r.detect_platform("Mozilla/5.0 (iPhone; ...) CriOS/131.0 Mobile Safari") == "ios"
    assert r.detect_platform("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Version/18.1 Safari", None, 5) == "ios"
    assert r.detect_platform("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Version/18.1 Safari", None, 0) == "other"
    assert r.detect_platform(UA["android"]) == "android"
    assert r.detect_platform("Mozilla/5.0 (Windows NT 10.0)") == "other"


# ------------------------------------------------------------------ HTTP (FastAPI TestClient)
def _client(max_body=r.MAX_BODY):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    own = _own()
    app = r.register_routes(FastAPI(), "secret-token", own_data=own, max_body=max_body)
    return TestClient(app), own


def test_http_routes():
    c, own = _client()
    assert c.get("/record").status_code == 401
    assert c.get("/record?k=wrong").status_code == 401
    page = c.get("/record?k=secret-token")
    assert page.status_code == 200 and "DeviceMotionEvent.requestPermission" in page.text
    assert page.headers["cache-control"] == "no-store" and page.headers["referrer-policy"] == "no-referrer"
    body = json.dumps(make_payload("ios"))
    assert c.post("/record/api/upload", content=body).status_code == 401
    assert c.post("/record/api/upload", content=body, headers={"X-Record-Token": "nope"}).status_code == 401
    assert c.post("/record/api/upload", content="{not json", headers={"X-Record-Token": "secret-token"}).status_code == 400
    bad = c.post("/record/api/upload", content=json.dumps({"samples": {}}), headers={"X-Record-Token": "secret-token"})
    assert bad.status_code == 400 and not bad.json()["ok"]
    ok = c.post("/record/api/upload", content=body, headers={"X-Record-Token": "secret-token"})
    assert ok.status_code == 200, ok.text[:300]
    j = ok.json()
    assert j["ok"] and j["n_windows"] > 20 and j["calibration"]["cos"] >= 0.95 and (own / j["saved_as"]).is_dir()
    c2, _ = _client(max_body=10_000)
    big = c2.post("/record/api/upload", content=body, headers={"X-Record-Token": "secret-token"})
    assert big.status_code == 413, big.status_code
    # chunked body without Content-Length is limited too
    big2 = c2.post("/record/api/upload", content=iter([body.encode()[i:i + 4096] for i in range(0, 40_000, 4096)]),
                   headers={"X-Record-Token": "secret-token"})
    assert big2.status_code == 413, big2.status_code
    print(f"  HTTP: 401/400/413 enforced; upload -> {j['n_windows']} windows in {j['processing_s']} s")



def test_live_monitor_flow():
    """Heartbeat -> upload -> every pipeline stage done -> result visible on /monitor/api/state."""
    c, _ = _client()
    hdr = {"X-Record-Token": "secret-token"}
    assert c.get("/monitor?k=wrong").status_code == 401
    assert c.get("/monitor/api/state").status_code == 401
    page = c.get("/monitor?k=secret-token")
    assert page.status_code == 200 and "/monitor/api/state" in page.text
    assert c.post("/record/api/live", content="{}", headers=hdr).status_code == 400
    assert c.post("/record/api/live", content=json.dumps({"sid": "x"})).status_code == 401
    beat = {"sid": "mon-test", "name": "monitor test", "platform": "android", "n": 120, "elapsed_ms": 2000,
            "rate": "60", "act": "STANDING", "last": [0, 9.8, 0.1, 0.5, 0, 0]}
    assert c.post("/record/api/live", content=json.dumps(beat), headers=hdr).json()["ok"]
    st = c.get("/monitor/api/state?k=secret-token").json()
    s = next(x for x in st["sessions"] if x["sid"] == "mon-test")
    assert s["status"] == "recording" and s["stages"][0]["state"] == "active" and s["live"]["n"] == 120
    assert c.get(f"/monitor/api/state?k=secret-token&since={st['version']}").json().get("unchanged")
    payload = dict(make_payload("android"), sid="mon-test")
    assert c.post("/record/api/upload", content=json.dumps(payload), headers=hdr).status_code == 200
    s = next(x for x in c.get("/monitor/api/state?k=secret-token").json()["sessions"] if x["sid"] == "mon-test")
    states = {g["key"]: g["state"] for g in s["stages"]}
    assert s["status"] == "done" and set(states.values()) == {"done"}, states
    assert s["result"]["n_windows"] > 20 and s["result"]["dominant"] and s["result"]["has_png"]
    bad = dict(payload, sid="mon-bad", samples={})
    assert c.post("/record/api/upload", content=json.dumps(bad), headers=hdr).status_code == 400
    s = next(x for x in c.get("/monitor/api/state?k=secret-token").json()["sessions"] if x["sid"] == "mon-bad")
    assert s["status"] == "error" and any(g["state"] == "error" for g in s["stages"])
    print("  monitor: stages", " -> ".join(states), "all done; failed upload marked as error")


def test_monitor_history_persists_and_deletes():
    """Sessions survive a restart (attach reloads own_data/), old recordings are rebuilt, delete moves to trash."""
    from monitor import MONITOR
    c, own = _client()
    hdr = {"X-Record-Token": "secret-token"}
    for sid in ("hist-a", "hist-b"):
        assert c.post("/record/api/upload", content=json.dumps(dict(make_payload("android"), sid=sid, name=sid)),
                      headers=hdr).status_code == 200
    saved = {s["sid"]: s["result"]["saved_as"] for s in MONITOR.snapshot()["sessions"]}
    assert (own / saved["hist-a"] / "session.json").exists()
    (own / saved["hist-b"] / "session.json").unlink()            # simulate a recording from before session.json
    assert MONITOR.attach(own) == 2                              # "restart"
    snap = {s["sid"]: s for s in MONITOR.snapshot()["sessions"]}
    assert "hist-a" in snap and snap["hist-a"]["result"]["has_png"] and "timeline_png" not in snap["hist-a"]["result"]
    old = next(s for s in snap.values() if s["sid"].startswith("old-"))
    assert old["status"] == "done" and old["result"]["n_windows"] > 20
    assert c.get("/monitor/api/png?k=secret-token&sid=hist-a").json()["png"]
    assert c.post("/monitor/api/delete", content=json.dumps({"sid": "hist-a"})).status_code == 401
    r = c.post("/monitor/api/delete", content=json.dumps({"sid": "hist-a"}), headers=hdr).json()
    assert r["ok"] and not (own / saved["hist-a"]).exists() and Path(r["moved_to"]).is_dir()
    assert c.post("/monitor/api/delete", content=json.dumps({"sid": "hist-a"}), headers=hdr).status_code == 409
    assert "hist-a" not in {s["sid"] for s in MONITOR.snapshot()["sessions"]}
    assert MONITOR.attach(own) == 1                              # stays deleted after a restart
    print("  history: saved, reloaded (incl. rebuilt old recording), deleted -> own_data_deleted/")


def test_body_frame_rotation_orientations():
    """Portrait, landscape (both ways) and upside-down phones at the front of the waist map to the same body frame;
    screen 'in' flips the heading; a flat phone is flagged."""
    rng = np.random.default_rng(1)
    def R_about(axis, deg):
        a = np.deg2rad(deg); c, s_ = np.cos(a), np.sin(a); x, y, z = axis
        return np.array([[c + x*x*(1-c), x*y*(1-c) - z*s_, x*z*(1-c) + y*s_],
                         [y*x*(1-c) + z*s_, c + y*y*(1-c), y*z*(1-c) - x*s_],
                         [z*x*(1-c) - y*s_, z*y*(1-c) + x*s_, c + z*z*(1-c)]])
    up_portrait = np.array([0, 1.0, 0]) @ R_about((1, 0, 0), 8).T          # upright, leaning back 8°
    fwd_portrait = np.array([0, 0, -1.0])                                    # body-forward = -screen normal (screen out)
    Ms = []
    for roll in (0, 90, -90, 180):                                           # rotate the phone in its screen plane
        Q = R_about((0, 0, 1), roll)
        g = (Q @ up_portrait) + rng.normal(0, 0.005, (200, 3))
        bf = h.body_frame_rotation(g, "out")
        assert not bf["warnings"], bf["warnings"]
        assert np.allclose(bf["M"] @ (Q @ up_portrait) / np.linalg.norm(up_portrait),
                           h.TARGET_GRAVITY / np.linalg.norm(h.TARGET_GRAVITY), atol=0.02)
        Ms.append(bf["M"] @ Q)                                               # body frame in portrait coordinates
        assert abs(np.linalg.det(bf["M"]) - 1) < 1e-9
    for M in Ms[1:]:
        assert np.allclose(M @ fwd_portrait, Ms[0] @ fwd_portrait, atol=0.03)   # same forward direction every time
    flip = np.diag([-1.0, 1.0, -1.0])                                        # same phone turned to face the body
    bin_ = h.body_frame_rotation((flip @ up_portrait)[None], "in")
    # body-forward is +phone z with the screen out and -phone z with the screen in: both map to the same UCI direction
    assert np.allclose(bin_["A"][2], [0, 0, 1])
    assert np.allclose(Ms[0] @ [0, 0, 1.0], bin_["M"] @ (flip @ [0, 0, 1.0]), atol=0.02)
    assert h.body_frame_rotation(np.array([[0, 0.2, 0.98]]))["warnings"]       # lying flat -> warning


def test_orientation_drift_flagged():
    """A phone that turns 30° in its screen plane while walking is flagged; a steady phone is not."""
    ok = r.process_upload(make_payload("android"), own_data=_own(), with_png=False)
    assert not any("Orientation drift" in w for w in ok["warnings"]), ok["warnings"]
    p = make_payload("android")
    t = (np.array(p["samples"]["t"]) - p["samples"]["t"][0]) / 1000
    walk = (t >= 10) & (t < 30)
    c, s_ = np.cos(np.deg2rad(30)), np.sin(np.deg2rad(30))
    ax, ay = np.array(p["samples"]["ax"]), np.array(p["samples"]["ay"])
    p["samples"]["ax"] = np.where(walk, c * ax - s_ * ay, ax).round(4).tolist()
    p["samples"]["ay"] = np.where(walk, s_ * ax + c * ay, ay).round(4).tolist()
    res = r.process_upload(p, own_data=_own(), with_png=False)
    w = [x for x in res["warnings"] if "Orientation drift" in x]
    assert len(w) == 1 and "WALKING" in w[0] and "screen plane" in w[0], res["warnings"]
    d = {x["activity"]: x for x in res["diagnostics"]["orientation_drift"]}
    assert 25 < d["WALKING"]["roll_deg"] < 35, d


def test_sitting_tilt_rattle_and_countdown_hidden():
    """Sitting tilted 60° and a 5 Hz knock while walking are flagged; a page hide during the countdown is only a note."""
    p = make_payload("android")
    t = (np.array(p["samples"]["t"]) - p["samples"]["t"][0]) / 1000
    ax, ay, az = (np.array(p["samples"][k]) for k in ("ax", "ay", "az"))
    sit = t >= 30                                                    # SITTING block: +90° about x (net ~65°)
    c, s_ = np.cos(np.deg2rad(90)), np.sin(np.deg2rad(90))
    ay2, az2 = np.where(sit, c * ay - s_ * az, ay), np.where(sit, s_ * ay + c * az, az)
    walk = (t >= 10) & (t < 30)                                      # WALKING block: strong 5 Hz knock on y
    ay2 = ay2 + np.where(walk, 6.0 * np.sin(2 * np.pi * 5.0 * t), 0)
    p["samples"]["ay"], p["samples"]["az"] = ay2.round(4).tolist(), az2.round(4).tolist()
    p["events"] = [{"type": "hidden", "t_ms": p["samples"]["t"][0] - 3000}]
    res = r.process_upload(p, own_data=_own(), with_png=False)
    w = " | ".join(res["warnings"])
    assert "Sitting tilt" in w and "knocking" in w, res["warnings"]
    assert "page was hidden" not in w and any("during the countdown" in n for n in res["notes"])
    ok = r.process_upload(make_payload("android"), own_data=_own(), with_png=False)
    assert not any(k in " ".join(ok["warnings"]) for k in ("Sitting tilt", "knocking")), ok["warnings"]

def test_token_file(tmp=None):
    f = _own() / "sub" / "record_token"
    old = os.environ.pop("HAR_RECORD_TOKEN", None)
    try:
        t1 = r.get_or_create_token(f)
        assert len(t1) >= 30 and oct(f.stat().st_mode & 0o777) == "0o600"
        assert r.get_or_create_token(f) == t1
        os.environ["HAR_RECORD_TOKEN"] = "from-env"
        assert r.get_or_create_token(f) == "from-env"
    finally:
        os.environ.pop("HAR_RECORD_TOKEN", None)
        if old is not None:
            os.environ["HAR_RECORD_TOKEN"] = old


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for t in tests:
        print(f"[RUN ] {t.__name__}")
        t()
        print(f"[PASS] {t.__name__}")
    print(f"all {len(tests)} tests passed")
