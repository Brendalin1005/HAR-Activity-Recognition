# Start the data-collection app (guide for a coding agent)

Goal: run the HAR app on this computer so a phone can record activities through a browser link, and the person
can watch each recording on a live dashboard. The app lives in `demo/hf_space/`; it runs the models in
`demo/hf_space/assets/` on every recording and saves the recordings in `own_data/`.

Do the steps in order. Each step ends with a check; continue only when it passes.

## 1. Python environment

Python 3.11–3.13. From the project root:

```bash
cd demo/hf_space
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-test.txt
```

Done when `python -c "import torch, gradio, har_core; print(len(har_core.MODEL_NAMES), 'models')"` prints
`14 models` (run inside `demo/hf_space/`).

## 2. Tests

```bash
python ../../research/scripts/verify_assets.py
python -m pytest -q -rs tests
```

Done when pytest reports no failures. The UCI round-trip check inside `tests/test_core.py` runs only when
`data/uci_har_cache.npz` exists (created by the notebook); without it that part is skipped, which is fine.

## 3. Launch with a share link

A phone browser only gives motion-sensor access over HTTPS, so the app must run with a Gradio share link
(`https://<random>.gradio.live`). The share link is public, so it requires a login for the main page. Ask the person
for a username and password (never invent one and never write it into a file in the project), then start:

```bash
cd demo/hf_space
HAR_SHARE=1 HAR_USER=<user> HAR_PASS=<password> PYTHONUNBUFFERED=1 python app.py > app.log 2>&1 &
```

Windows PowerShell: `$env:HAR_SHARE="1"; $env:HAR_USER="<user>"; $env:HAR_PASS="<password>"; python app.py`.

The first launch downloads Gradio's tunnel helper (needs internet; some antivirus tools block it). Done when
`app.log` contains the three lines below (about 10–30 s after start):

```
* Running on public URL: https://<random>.gradio.live
* Phone recorder: https://<random>.gradio.live/record?k=<token>
* Live dashboard: https://<random>.gradio.live/monitor?k=<token>
```

## 4. Hand the links to the person

Give the person the **Phone recorder** link (open on the phone) and the **Live dashboard** link (open on the
computer). `/monitor/mine?k=<token>` is the same dashboard limited to the project owner's models.

Tell them:
- The `k=<token>` in the links is the only access check for the recorder and dashboard: anyone with the link can
  record and can delete sessions. Share it only with people who record. The token is generated on first start
  and stored in `~/.config/har-app/record_token`; delete that file and restart to get a new one.
- The computer must stay awake and the app running. On macOS keep it awake with `caffeinate -dims &`.
  The share link changes on every restart and lasts at most about a week (Gradio, best effort), so send the new link after a restart.
- How to record: section "Quick guide: collecting data" in `demo/hf_space/README.md` (phone tight at the front of
  the waist, voice-guided plan, screen stays on).

Done when the person has opened the recorder on the phone and the dashboard shows the session as live.

## 5. After recording

Each recording is a folder `own_data/<YYYYmmdd-HHMMSS>_<name>/` (`acc.csv`, `gyro.csv` in the UCI body frame,
`labels.csv`, `meta.json` with quality warnings, `result.json`, `predictions.csv`, `raw_upload.json`). `own_data/`
is git-ignored. To score models on recordings:

```bash
cd demo/hf_space
python evaluate_real_data.py ../../own_data --recs <id1> <id2> --out results.csv
```

Treat recordings whose `meta.json` / dashboard show orientation-drift, sitting-tilt or knocking warnings as
stress tests, not as accuracy evidence.

## Stop / restart

Stop: kill the `python app.py` process (`pkill -f "python app.py"` on macOS/Linux). Restart: step 3 again.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `HAR_SHARE=1 requires HAR_USER and HAR_PASS` | set both variables (step 3) |
| No `gradio.live` line, only the local URL | tunnel blocked: check internet / firewall / antivirus, restart |
| Phone page: "DeviceMotionEvent is not supported" or no motion-permission prompt | open the `https://…gradio.live` link (not `127.0.0.1`), in Safari on iOS or Chrome on Android |
| 401 on the recorder | the `k=` token is missing or from another computer's app; use the link printed by this app |
| Results very poor, warnings about drift / tilt / knocking | the phone moved in its holder; fix it tightly at the front of the waist and record again |
