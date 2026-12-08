"""Server-side live monitor: tracks every phone recording through the pipeline so a dashboard can show it.

Lifecycle of one session (keyed by the `sid` the phone page generates):
  record  - phone is recording; the page sends a heartbeat every second (/record/api/live)
  upload  - the JSON upload has reached the server
  validate, load, calibrate, window, predict, checks, save - the stages of recorder.process_upload /
            har_core.run_pipeline, reported through their `progress` callback
  result  - predictions are ready (shares per model, timeline image, warnings)
History is kept on disk (attach()): a finished session is written to own_data/<recording>/session.json, a failed one
to own_data/_failed_session_<sid>.json (a file, so the notebook's Section 14.4 - which reads every folder - skips it).
At start-up all of them are loaded again; recordings made before session.json existed are rebuilt from their
result.json. delete() moves a recording to own_data_deleted/ (recoverable) instead of removing it.
"""
from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np

STAGES = [                      # (key, title, description)
    ("record", "Recording", "on the phone"),
    ("upload", "Upload", "received"),
    ("validate", "Validate", "payload"),
    ("load", "Resample", "load, 50 Hz"),
    ("calibrate", "Calibrate", "body-frame axes"),
    ("window", "Window", "filter, 2.56 s windows"),
    ("predict", "Inference", "CNN / LSTM"),
    ("checks", "Checks", "quality, drift"),
    ("save", "Save", "to own_data/"),
    ("result", "Result", "predictions"),
]
STAGE_KEYS = [k for k, _, _ in STAGES]
MAX_SESSIONS = 2000
RESULT_KEYS = ("saved_as", "duration_s", "n_windows", "models", "share", "metrics", "warnings", "calibration",
               "processing_s", "timeline_png", "fs_raw", "model_params", "confusion")
LIVE_TIMEOUT_S = 6.0          # no heartbeat for this long while recording -> shown as "signal lost"


def _drift(g2, gcal):
    """Live orientation drift: angle between the last 2 s mean gravity and the calibration gravity (phone frame)."""
    try:
        a, b = np.asarray(g2, float), np.asarray(gcal, float)
        if a.shape != (3,) or b.shape != (3,) or not np.isfinite(a).all() or not np.isfinite(b).all():
            return None
        ang = lambda u, v: float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12), -1, 1))))
        return dict(angle_deg=round(ang(a, b), 1), roll_deg=round(ang(np.r_[a[:2], 0], np.r_[b[:2], 0]), 1))
    except (TypeError, ValueError):
        return None


class Monitor:
    def __init__(self):
        self._lock = threading.Lock()
        self._s: dict[str, dict] = {}
        self._version = 0
        self._dir: Path | None = None
        self._trash: Path | None = None

    # ------------------------------------------------------------ persistence
    def attach(self, own_data: Path, trash: Path | None = None):
        """Use own_data/ as the history store and load every session saved there."""
        with self._lock:
            self._dir = Path(own_data)
            self._trash = Path(trash) if trash else self._dir.parent / "own_data_deleted"
            self._s = {}
            if self._dir.exists():
                for f in sorted(self._dir.glob("*/session.json")) + sorted(self._dir.glob("_failed_session_*.json")):
                    try:
                        sess = json.loads(f.read_text())
                        self._s[sess["sid"]] = sess
                    except Exception:  # noqa: BLE001 - a damaged file must not stop the server
                        continue
                for d in sorted(self._dir.iterdir()):
                    if d.is_dir() and not (d / "session.json").exists() and (d / "result.json").exists():
                        sess = self._from_result(d)
                        if sess:
                            self._s[sess["sid"]] = sess
            self._version += 1
            return len(self._s)

    def _from_result(self, d: Path) -> dict | None:
        """Rebuild a history entry for a recording saved before session.json existed."""
        try:
            r = json.loads((d / "result.json").read_text())
            meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        except Exception:  # noqa: BLE001
            return None
        try:
            created = datetime.strptime(d.name[:15], "%Y%m%d-%H%M%S").timestamp()
        except ValueError:
            created = (d / "result.json").stat().st_mtime
        stages = {k: dict(state="done", t0=None, t1=None, detail="") for k in STAGE_KEYS}
        stages["save"]["detail"] = f"own_data/{d.name}/"
        res = {k: r.get(k) for k in RESULT_KEYS}
        res["dominant"] = {m: max(sh, key=sh.get) for m, sh in (r.get("share") or {}).items() if sh}
        return dict(sid="old-" + d.name, name=r.get("name") or meta.get("name") or "rec", platform=r.get("platform", ""),
                    created=created, updated=created, status="done", live={"mode": meta.get("label_mode")},
                    result=res, error=None, stages=stages)

    def _persist(self, s: dict):
        if self._dir is None:
            return
        try:
            saved = (s.get("result") or {}).get("saved_as")
            f = self._dir / saved / "session.json" if saved and (self._dir / saved).is_dir() \
                else self._dir / f"_failed_session_{s['sid']}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(s, ensure_ascii=False))
        except OSError:
            pass

    def delete(self, sid: str) -> dict:
        """Remove a session from the history; its recording folder moves to own_data_deleted/."""
        with self._lock:
            s = self._s.get(sid)
            if s is None:
                return dict(ok=False, error="unknown session")
            if s["status"] in ("recording", "processing") and time.time() - s["updated"] < LIVE_TIMEOUT_S:
                return dict(ok=False, error="session is still running")
            moved = None
            if self._dir is not None:
                saved = (s.get("result") or {}).get("saved_as")
                src = [self._dir / saved] if saved else []
                src.append(self._dir / f"_failed_session_{sid}.json")
                for x in src:
                    if x.exists():
                        self._trash.mkdir(parents=True, exist_ok=True)
                        dst, i = self._trash / x.name, 2
                        while dst.exists():
                            dst, i = self._trash / f"{x.name}-{i}", i + 1
                        shutil.move(str(x), str(dst))
                        moved = moved or str(dst)
            del self._s[sid]
            self._version += 1
            return dict(ok=True, moved_to=moved)

    def saved_as(self, sid: str) -> str | None:
        with self._lock:
            s = self._s.get(sid)
            return (s.get("result") or {}).get("saved_as") if s else None

    def png(self, sid: str) -> str | None:
        with self._lock:
            s = self._s.get(sid)
            return (s.get("result") or {}).get("timeline_png") if s else None

    # ------------------------------------------------------------ internal
    def _new(self, sid: str, name: str = "", platform: str = "") -> dict:
        s = dict(sid=sid, name=name or "rec", platform=platform, created=time.time(), updated=time.time(),
                 status="recording", live={}, result=None, error=None,
                 stages={k: dict(state="pending", t0=None, t1=None, detail="") for k in STAGE_KEYS})
        self._s[sid] = s
        while len(self._s) > MAX_SESSIONS:
            del self._s[min(self._s, key=lambda k: self._s[k]["updated"])]
        return s

    def _get(self, sid: str | None, **kw) -> tuple[str, dict]:
        sid = (str(sid)[:64] if sid else "") or uuid.uuid4().hex[:12]
        return sid, (self._s.get(sid) or self._new(sid, **kw))

    def _touch(self, s):
        s["updated"] = time.time()
        self._version += 1

    # ------------------------------------------------------------ events
    def heartbeat(self, sid: str, info: dict):
        """Phone is recording: info = {name, platform, n, elapsed_ms, rate, act, last:[ax,ay,az,al,be,ga], mode,
        plan:{countdown: ms, blocks:[[activity, start_ms, end_ms|null, transition_ms], ...]}} (times since Start)."""
        with self._lock:
            sid, s = self._get(sid, name=str(info.get("name") or ""), platform=str(info.get("platform") or ""))
            if s["status"] not in ("recording",):
                if info.get("plan") is None and "n" not in info:      # name/platform from the upload only
                    s["name"] = str(info.get("name") or s["name"])[:40]
                return
            st = s["stages"]["record"]
            if st["state"] == "pending":
                st.update(state="active", t0=time.time())
            s["name"] = str(info.get("name") or s["name"])[:40]
            s["platform"] = str(info.get("platform") or s["platform"])[:20]
            s["live"] = {k: info.get(k) for k in ("n", "elapsed_ms", "rate", "act", "last", "mode", "plan")}
            s["live"]["drift"] = _drift(info.get("g2"), info.get("gcal"))
            st["detail"] = f"{info.get('n', 0)} samples · {info.get('rate') or '–'} Hz · {info.get('act') or '–'}"
            self._touch(s)

    def begin_upload(self, sid: str | None, nbytes: int) -> str:
        with self._lock:
            sid, s = self._get(sid)
            now = time.time()
            rec = s["stages"]["record"]
            if rec["state"] != "done":
                rec.update(state="done", t0=rec["t0"] or now, t1=now)
            for k in STAGE_KEYS[1:]:                      # a retried upload starts the processing stages afresh
                s["stages"][k] = dict(state="pending", t0=None, t1=None, detail="")
            s["status"], s["error"], s["result"] = "processing", None, None
            s["stages"]["upload"].update(state="done", t0=now, t1=now, detail=f"{nbytes / 1048576:.2f} MB")
            self._touch(s)
            return sid

    def stage(self, sid: str, key: str, state: str, detail: str = ""):
        """state: active | done | error. Marking a stage active closes any earlier still-active stage."""
        if key not in STAGE_KEYS:
            return
        with self._lock:
            sid, s = self._get(sid)
            now = time.time()
            st = s["stages"][key]
            if state == "active":
                for k in STAGE_KEYS[:STAGE_KEYS.index(key)]:
                    if s["stages"][k]["state"] == "active":
                        s["stages"][k].update(state="done", t1=now)
                st.update(state="active", t0=now)
            else:
                st.update(state=state, t0=st["t0"] or now, t1=now)
            if detail:
                st["detail"] = detail
            self._touch(s)

    def finish(self, sid: str, result: dict):
        with self._lock:
            sid, s = self._get(sid)
            now = time.time()
            for k in STAGE_KEYS[:-1]:
                if s["stages"][k]["state"] == "active":
                    s["stages"][k].update(state="done", t1=now)
            s["stages"]["result"].update(state="done", t0=now, t1=now, detail=", ".join(result.get("models", [])))
            s["status"] = "done"
            s["result"] = {k: result.get(k) for k in RESULT_KEYS}
            s["result"]["dominant"] = {m: max(sh, key=sh.get) for m, sh in (result.get("share") or {}).items() if sh}
            self._touch(s)
            self._persist(s)

    def fail(self, sid: str, error: str):
        with self._lock:
            sid, s = self._get(sid)
            now = time.time()
            for k in STAGE_KEYS:
                if s["stages"][k]["state"] == "active":
                    s["stages"][k].update(state="error", t1=now, detail=error[:200])
                    break
            else:
                s["stages"]["result"].update(state="error", t0=now, t1=now, detail=error[:200])
            s["status"], s["error"] = "error", error[:500]
            self._touch(s)
            self._persist(s)

    # ------------------------------------------------------------ read
    def snapshot(self, since: int = -1) -> dict:
        with self._lock:
            now = time.time()
            if since == self._version:
                return dict(version=self._version, unchanged=True, now=now)
            out = []
            for s in sorted(self._s.values(), key=lambda s: s["created"], reverse=True):
                c = {k: v for k, v in s.items() if k not in ("stages", "result")}
                if s.get("result"):                  # the timeline image is fetched separately (/monitor/api/png)
                    c["result"] = {k: v for k, v in s["result"].items() if k != "timeline_png"}
                    c["result"]["has_png"] = bool(s["result"].get("timeline_png"))
                else:
                    c["result"] = None
                c["stages"] = [dict(key=k, title=ti, desc=de, **s["stages"][k]) for k, ti, de in STAGES]
                c["stale"] = s["status"] == "recording" and now - s["updated"] > LIVE_TIMEOUT_S
                out.append(c)
            return dict(version=self._version, now=now, sessions=out)


MONITOR = Monitor()
