"""Tests for har_core. Run with `python tests/test_core.py` or `pytest tests/`.

The UCI round-trip test needs ../data/uci_har_cache.npz and ../colab_runs/full/outputs/results/splits.json
(outside the Space); it is skipped when they are not present.
"""
import atexit
import json
import shutil
import sys
import tempfile
import zipfile
from unittest import SkipTest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import har_core as h  # noqa: E402

PROJECT = HERE.parent.parent
CACHE = PROJECT / "data" / "uci_har_cache.npz"
SPLITS = PROJECT / "colab_runs" / "full" / "outputs" / "results" / "splits.json"
ROT = dict(perm=(2, 0, 1), sign=(-1, 1, -1))
SEGS = (("STANDING", 20), ("WALKING", 20), ("SITTING", 15), ("LAYING", 20))


_TMP_ROOT = Path(tempfile.mkdtemp(prefix="har_test_"))
atexit.register(shutil.rmtree, _TMP_ROOT, ignore_errors=True)


def _tmp():
    return Path(tempfile.mkdtemp(dir=_TMP_ROOT))


def synthetic_generic(seed=0, **kw):
    d = h.make_synthetic_recording(_tmp() / "generic", segments=SEGS, seed=seed, **kw)   # 100 Hz, jittered
    return d


def to_sensorlogger(gen_dir: Path, variant: str) -> Path:
    """Convert a generic synthetic recording to Sensor Logger layout.
    android: TotalAcceleration.csv (+Metadata platform=android), columns time(ns epoch),seconds_elapsed,z,y,x
    ios:     Accelerometer.csv (linear, iOS sign) + Gravity.csv (iOS sign), only the 'time' ns column, no Metadata.
    """
    out = _tmp() / f"sl_{variant}"
    out.mkdir()
    acc, gyr = pd.read_csv(gen_dir / "acc.csv"), pd.read_csv(gen_dir / "gyro.csv")
    epoch = 1.7e9

    def frame(t, xyz, with_elapsed=True):
        df = pd.DataFrame({"time": ((t + epoch) * 1e9).astype(np.int64)})
        if with_elapsed:
            df["seconds_elapsed"] = t
        df["z"], df["y"], df["x"] = xyz[:, 2], xyz[:, 1], xyz[:, 0]
        return df

    gyro_rad = np.deg2rad(gyr[["x", "y", "z"]].to_numpy())
    tot = acc[["x", "y", "z"]].to_numpy()
    if variant == "android":
        frame(acc.t.to_numpy(), tot).to_csv(out / "TotalAcceleration.csv", index=False)
        frame(gyr.t.to_numpy(), gyro_rad).to_csv(out / "Gyroscope.csv", index=False)
        pd.DataFrame({"version": ["1.0"], "platform": ["android"]}).to_csv(out / "Metadata.csv", index=False)
    else:
        from scipy.signal import butter, sosfiltfilt
        sos = butter(3, 0.3, fs=100, output="sos")
        grav = sosfiltfilt(sos, tot, axis=0)
        lin = tot - grav
        frame(acc.t.to_numpy(), -lin, False).to_csv(out / "Accelerometer.csv", index=False)    # iOS: negated
        frame(acc.t.to_numpy(), -grav, False).to_csv(out / "Gravity.csv", index=False)
        frame(gyr.t.to_numpy(), gyro_rad, False).to_csv(out / "Gyroscope.csv", index=False)
    pd.read_csv(gen_dir / "labels.csv").to_csv(out / "labels.csv", index=False)
    return out


def to_phyphox(gen_dir: Path, semicolon=False) -> Path:
    out = _tmp() / "phyphox"
    out.mkdir()
    acc, gyr = pd.read_csv(gen_dir / "acc.csv"), pd.read_csv(gen_dir / "gyro.csv")
    a = pd.DataFrame({"Time (s)": acc.t, "Acceleration x (m/s^2)": acc.x, "Acceleration y (m/s^2)": acc.y,
                      "Acceleration z (m/s^2)": acc.z,
                      "Absolute acceleration (m/s^2)": np.linalg.norm(acc[["x", "y", "z"]], axis=1)})
    g = pd.DataFrame({"Time (s)": gyr.t, "Gyroscope x (rad/s)": np.deg2rad(gyr.x),
                      "Gyroscope y (rad/s)": np.deg2rad(gyr.y), "Gyroscope z (rad/s)": np.deg2rad(gyr.z),
                      "Absolute (rad/s)": np.deg2rad(np.linalg.norm(gyr[["x", "y", "z"]], axis=1))})
    kw = dict(sep=";", decimal=",") if semicolon else {}
    a.to_csv(out / "Accelerometer.csv", index=False, **kw)
    g.to_csv(out / "Gyroscope.csv", index=False, **kw)
    return out


def zip_dir(d: Path) -> Path:
    z = d.parent / f"{d.name}.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in d.iterdir():
            zf.write(f, f"{d.name}/{f.name}")
    return z


def csvs(d: Path):
    return sorted(str(p) for p in d.glob("*.csv"))


def check_result(res, expect_fmt):
    rec, info = h.load_recording(h.collect_files(res._paths), expect_fmt)
    grid, stream = h.preprocess_stream(rec, res.info["perm"], res.info["sign"])
    n_exp = (len(stream) - h.WIN) // (h.WIN // 2) + 1
    assert res.info["format"] == expect_fmt, res.info["format"]
    assert res.windows.shape == (n_exp, h.N_CHANNELS, h.WIN), (res.windows.shape, n_exp)
    assert len(res.table) == n_exp
    assert np.allclose(np.diff(res.table.t_center_s), 1.28, atol=1e-3)
    for m in [c[5:] for c in res.table.columns if c.startswith("pred_")]:
        P = res.table[[f"p_{m}_{a}" for a in h.ACTIVITY_NAMES]].to_numpy()
        assert P.shape == (n_exp, 6)
        assert np.allclose(P.sum(1), 1, atol=1e-3), P.sum(1)[:5]
    return n_exp


def run(paths, **kw):
    res = h.run_pipeline(paths, **kw)
    res._paths = paths
    return res


# ------------------------------------------------------------------ tests
def test_models_load_strict():
    for n, spec in h.MODEL_SPECS.items():
        m = h.get_model(n)
        assert h.count_params(m) == spec["n_params"]
        _, p = h.predict_windows(m, np.zeros((3, 9, 128), np.float32))
        assert p.shape == (3, 6) and np.allclose(p.sum(1), 1, atol=1e-5)


def test_generic_upright():
    d = synthetic_generic()
    res = run(csvs(d), models=("CNN-100k", "LSTM-100k"))
    n = check_result(res, "generic")
    assert res.calibration["cos"] >= 0.95 and res.calibration["perm"] == (0, 1, 2)
    assert "true" in res.table and set(res.metrics) == {"CNN-100k", "LSTM-100k"}
    print(f"  generic upright: {n} windows, cos {res.calibration['cos']:.3f}, "
          f"CNN acc on synthetic {res.metrics['CNN-100k']['accuracy']:.2f} (synthetic signals, illustration only)")


def test_generic_rotated_zip_and_calibration():
    d = synthetic_generic(seed=1, **ROT)
    res = run([str(zip_dir(d))], fmt="auto")
    check_result(res, "generic")
    cal = res.calibration
    assert cal["cos"] >= 0.95, cal
    assert cal["perm"] == ROT["perm"] and cal["sign"] == ROT["sign"], cal
    up = run(csvs(synthetic_generic(seed=1)), axis_mode="none")
    agree = np.mean(up.table["pred_CNN-100k"].to_numpy() == res.table["pred_CNN-100k"].to_numpy())
    assert agree >= 0.95, agree
    # manual override gives the same windows as auto
    man = run([str(zip_dir(d))], axis_mode="manual", perm="2,0,1", sign="-1,1,-1")
    assert np.allclose(man.windows, res.windows)
    print(f"  rotated zip: recovered perm={cal['perm']} sign={cal['sign']} cos={cal['cos']:.3f}; "
          f"agreement with upright {100 * agree:.0f}%")


def test_sensorlogger_android_and_ios():
    gen = synthetic_generic(seed=2, **ROT)
    ref = run(csvs(gen), models=("CNN-100k",))
    for variant in ("android", "ios"):
        d = to_sensorlogger(gen, variant)
        res = run([str(zip_dir(d))])
        check_result(res, "sensorlogger")
        assert res.calibration["cos"] >= 0.95, res.calibration
        assert res.info["acc_convention"] == variant
        same = np.mean(ref.table["pred_CNN-100k"].to_numpy() == res.table["pred_CNN-100k"].to_numpy()) \
            if len(ref.table) == len(res.table) else 0
        assert same >= 0.9, (variant, same)
        print(f"  sensorlogger {variant}: {len(res.table)} windows, cos {res.calibration['cos']:.3f}, "
              f"time units {res.info['time_units']}, agreement with generic {100 * same:.0f}%")


def test_phyphox_both_separators():
    gen = synthetic_generic(seed=3, **ROT)
    for semi in (False, True):
        d = to_phyphox(gen, semicolon=semi)
        res = run(csvs(d))
        check_result(res, "phyphox")
        assert res.calibration["cos"] >= 0.95
        print(f"  phyphox ({'semicolon/decimal comma' if semi else 'comma'}): {len(res.table)} windows, "
              f"cos {res.calibration['cos']:.3f}")


def test_unsorted_duplicates_and_ms_times():
    d = synthetic_generic(seed=4)
    ref = run(csvs(d))
    for f in ("acc.csv", "gyro.csv"):
        df = pd.read_csv(d / f)
        df = pd.concat([df, df.iloc[::50]]).sample(frac=1, random_state=0)     # shuffled + duplicates
        df["t"] = df["t"] * 1000                                                # milliseconds
        df.to_csv(d / f, index=False)
    res = run(csvs(d))
    assert res.info["time_units"] == ["ms", "ms"], res.info["time_units"]
    assert len(res.table) == len(ref.table)
    assert np.allclose(res.windows, ref.windows, atol=1e-4)


def _expect_error(fn, *needles):
    try:
        fn()
    except h.HarInputError as e:
        msg = str(e)
        for n in needles:
            assert n in msg, (n, msg)
        return msg
    raise AssertionError("expected HarInputError")


def test_errors():
    gen = synthetic_generic(seed=5)
    # Sensor Logger with only linear acceleration
    d = to_sensorlogger(gen, "ios"); (d / "Gravity.csv").unlink()
    _expect_error(lambda: run(csvs(d)), "WITHOUT gravity")
    # generic acc without gravity (|acc| ~ 0)
    d2 = synthetic_generic(seed=5)
    from scipy.signal import butter, sosfiltfilt
    a = pd.read_csv(d2 / "acc.csv")
    a[["x", "y", "z"]] -= sosfiltfilt(butter(3, 0.3, fs=100, output="sos"), a[["x", "y", "z"]].to_numpy(), axis=0)
    a.to_csv(d2 / "acc.csv", index=False)
    _expect_error(lambda: run(csvs(d2)), "EXCLUDE gravity")
    # too short
    d3 = h.make_synthetic_recording(_tmp() / "short", segments=(("STANDING", 2.0),))
    _expect_error(lambda: run(csvs(d3)), "too short")
    # unknown columns -> list them
    d4 = _tmp(); pd.DataFrame({"foo": [1, 2], "bar": [3, 4]}).to_csv(d4 / "weird.csv", index=False)
    msg = _expect_error(lambda: run([str(d4 / "weird.csv")]), "foo", "bar")
    # phyphox linear acceleration only
    p = to_phyphox(gen)
    df = pd.read_csv(p / "Accelerometer.csv")
    df.columns = [c.replace("Acceleration x", "Linear Acceleration x").replace("Acceleration y", "Linear Acceleration y")
                  .replace("Acceleration z", "Linear Acceleration z") for c in df.columns]
    df.to_csv(p / "Accelerometer.csv", index=False)
    _expect_error(lambda: run(csvs(p), fmt="phyphox"), "Linear Acceleration")
    # bad labels
    d5 = synthetic_generic(seed=6)
    pd.DataFrame({"start_s": [0], "end_s": [5], "activity": ["JUMPING"]}).to_csv(d5 / "labels.csv", index=False)
    _expect_error(lambda: run(csvs(d5)), "JUMPING")
    print("  error messages OK, e.g.:", msg.splitlines()[0])


# ------------------------------------------------------------------ UCI round trip (validation subjects)
def stitch_streams(sig, subject, y):          # verbatim from har_project.ipynb Section 14.3
    cm = h.contiguous_mask(sig, subject, y)
    segs, start = [], 0
    for i in range(len(sig)):
        if i == len(sig) - 1 or not cm[i]:
            idx = np.arange(start, i + 1)
            stream = np.concatenate([sig[idx[0]].T] + [sig[j][:, h.WIN // 2:].T for j in idx[1:]], axis=0)
            segs.append(dict(subject=int(subject[start]), stream=stream, labels=y[idx], orig_idx=idx))
            start = i + 1
    return segs


def test_uci_roundtrip(n_segments=20):
    if not (CACHE.exists() and SPLITS.exists()):
        raise SkipTest("UCI cache / splits.json not found")
    d = np.load(CACHE)
    val = json.loads(SPLITS.read_text())["val"]
    m = np.isin(d["train_subject"], val)
    sig, subj, y = d["train_sig"][m], d["train_subject"][m], d["train_y"][m]
    segs = [s for s in stitch_streams(sig, subj, y) if len(s["orig_idx"]) >= 3]
    rng = np.random.default_rng(0)
    segs = [segs[i] for i in sorted(rng.choice(len(segs), size=min(n_segments, len(segs)), replace=False))]
    model = h.get_model("CNN-100k")
    agree, n_tot, f_orig, f_rt, Y = [], 0, [], [], []
    for s in segs:
        st = s["stream"]
        st = np.concatenate([st, st[-1:], st[-1:]])                  # 2 pad samples so the last window survives the grid floor
        t = np.arange(len(st)) / h.FS
        out = _tmp()
        acc = st[:, 6:9] * h.G0                                        # g -> m/s^2
        gyr = np.rad2deg(st[:, 3:6])                                   # rad/s -> deg/s
        pd.DataFrame(np.c_[t, acc], columns=["t", "x", "y", "z"]).to_csv(out / "acc.csv", index=False, float_format="%.9g")
        pd.DataFrame(np.c_[t, gyr], columns=["t", "x", "y", "z"]).to_csv(out / "gyro.csv", index=False, float_format="%.9g")
        res = h.run_pipeline(csvs(out), fmt="generic", axis_mode="none")
        assert len(res.windows) == len(s["orig_idx"]), (len(res.windows), len(s["orig_idx"]))
        pr, _ = h.predict_windows(model, res.windows)
        po, _ = h.predict_windows(model, sig[s["orig_idx"]])
        agree.append(np.sum(pr == po)); n_tot += len(pr); f_rt.append(pr); f_orig.append(po); Y.append(s["labels"])
    rate = sum(agree) / n_tot
    Y, f_rt, f_orig = map(np.concatenate, (Y, f_rt, f_orig))
    print(f"  UCI round trip: {len(segs)} val segments, {n_tot} windows, prediction agreement {100 * rate:.1f}% | "
          f"acc original {100 * np.mean(f_orig == Y):.1f}% vs round-trip {100 * np.mean(f_rt == Y):.1f}%")
    assert rate >= 0.95, rate


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    skipped = 0
    for t in tests:
        print(f"[RUN ] {t.__name__}")
        try:
            t()
        except SkipTest as exc:
            skipped += 1
            print(f"[SKIP] {t.__name__}: {exc}")
        else:
            print(f"[PASS] {t.__name__}")
    print(f"{len(tests) - skipped} tests passed, {skipped} skipped")
