---
title: HAR Phone Activity Recognition
colorFrom: red
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Predict activities from waist-worn smartphone recordings
---

# HAR: activity recognition from smartphone recordings

Upload a phone recording (accelerometer + gyroscope, phone worn at the waist) and get one of six UCI HAR
activities per 2.56 s window: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING.

Models (trained on UCI HAR, subject-wise split). Every deployed model is listed in `assets/manifest.json`; the app
runs whichever models are listed there:

| Group | Models | Source |
|---|---|---|
| Project owner's models (round 1) | CNN-100k, LSTM-100k | notebook Section 12.4, copied with `python sync_model.py` |
| Teammate's phone CNNs (~10k params, trained with phone data) | V18-Clean-CNN, V21-Clean-Hybrid-CNN, V22-Mixed-Rotation-CNN, V22-Mixed-Hybrid-CNN, seeds s0–s2 each | teammate's `install_dashboard_models.py`; architecture in `phone_models_v22.py` (takes raw windows, own normalization) |

The dashboard is trimmed to these 14. `assets/manifest_all39.json` lists every model that is still in `assets/`
(other round-1 sizes, V5/V6/V2, V9/V7); copy it over `manifest.json` and restart to bring them back.

Teammate models carry a `source` field in the manifest; the owner's models do not. The architectures of the
teammate models are in `optimized_models.py`.

Preprocessing (`har_core.py`) is copied verbatim from the
course notebook: linear resampling to 50 Hz, median filter (3), Butterworth 20 Hz low-pass, 0.3 Hz gravity
separation, windows of 128 samples with 50% overlap, z-scoring with the training-subject statistics.

## Privacy

- **Create the Space as private.** Only you (and people you invite) can open it.
- The app reads uploads into memory and keeps no copy of them. Gradio does write uploaded files and the
  prediction CSV to its temporary cache; the app clears that cache after one hour (`delete_cache=(3600, 3600)`),
  and the Space's disk is wiped on every restart. Nothing is logged or sent anywhere else.
- Don't upload recordings that contain location data (e.g. Sensor Logger `Location.csv`). The app ignores
  them, but it is better not to upload them at all.

## Supported inputs

Upload either a **ZIP** of the app's export folder or the **individual CSV files**. `labels.csv` is optional
(`start_s,end_s,activity`, in seconds on the recording's time axis). It can be inside the ZIP or uploaded in
the separate labels field.

| Format | Files used | Time column | Units |
|---|---|---|---|
| Sensor Logger | `Gyroscope.csv` + either `TotalAcceleration.csv`, or `Accelerometer.csv` + `Gravity.csv` (summed) | `seconds_elapsed` (preferred), else `time` (ns epoch) | m/s², rad/s |
| phyphox | any CSV with `Time (s)`, `Acceleration x/y/z (m/s^2)` and `Gyroscope x/y/z (rad/s)` (one or two files; comma, tab or semicolon/decimal-comma CSV) | `Time (s)` | read from the header |
| generic | `acc.csv`, `gyro.csv` with columns `t,x,y,z` | `t` (s/ms/µs/ns inferred from the sample interval; absolute epoch shifted to 0) | m/s², deg/s |

Robustness: rows are sorted, duplicate timestamps dropped, acc and gyro may use different, jittered rates
(e.g. iOS ~100 Hz), and both are resampled to a common 50 Hz grid over their overlap.

The app stops with an error message, and does not guess, when:
- there is no accelerometer stream that includes gravity: Sensor Logger `Accelerometer.csv` without
  `Gravity.csv`, phyphox "Linear Acceleration", or any stream whose median |a| is below 0.3 g;
- the acc+gyro overlap is shorter than 2.56 s;
- columns or files are not recognised (the message lists the columns found);
- the sample rate comes out below 20 Hz (usually a time unit that could not be recognised);
- `labels.csv` contains an unknown activity name.

### Orientation

UCI used a Samsung phone at the waist in a fixed orientation (x roughly along gravity when standing).
**Auto-calibration** (default) averages the acceleration over the first N seconds (default 10 s, during which
you should stand still), then picks the axis permutation and sign that best align it with the stored mean UCI
STANDING gravity (`target_gravity_standing` in `assets/manifest.json`). It shows the chosen perm/sign and the cosine, and warns if the cosine
is below 0.9 or the segment was not still. The search covers only proper rotations (det = +1), so the gyroscope
keeps its handedness. The notebook's unrestricted `suggest_axis_mapping` also runs as a diagnostic: if a
mirrored mapping fits clearly better, the app warns that the accelerometer sign convention is probably wrong.
A manual perm/sign override and "none" are also available.

## What was verified vs. assumed about the app formats

Verified from public documentation (Nov 2026):
- **Sensor Logger** ([awesome-sensor-logger README](https://github.com/tszheichoi/awesome-sensor-logger),
  [UNITS.md](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/UNITS.md),
  [COORDINATES.md](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/COORDINATES.md)):
  - CSV columns include `time` (UNIX epoch in **nanoseconds**), `seconds_elapsed`, and `x`, `y`, `z`; the
    documented JSON example lists the axes in the order z, y, x.
  - `Accelerometer.csv` is acceleration **without** gravity, in m/s² (g = 9.80665).
  - `TotalAcceleration.csv` (Android only) includes gravity; `Gravity.csv` is in m/s²; `Gyroscope.csv` is in
    rad/s.
  - On iOS only `Accelerometer.csv` is logged, and the docs suggest combining it with Gravity.
  - iOS and Android acceleration and gravity differ by a **sign on all three axes** (iOS: gravity points to −z
    when the phone lies flat; Android: +z). The gyroscope convention is the same on both platforms.
- **phyphox** (official experiment definitions in
  [phyphox/phyphox-experiments](https://github.com/phyphox/phyphox-experiments): `accelerometer.phyphox`,
  `linear_accelerometer.phyphox`, `gyroscope.phyphox`): export columns are `Time (s)`,
  `Acceleration x (m/s^2)` … (with g), `Linear Acceleration x (m/s^2)` … (without g), and
  `Gyroscope x (rad/s)` …. The export set is called "Raw Data". Each built-in experiment records one sensor.

Assumed (not verified):
- Sensor Logger: header names are lowercase `x,y,z` in every sensor file (columns are found by name, so the
  order doesn't matter). The OS is read from a `platform`-like column in `Metadata.csv`. Without that column,
  `TotalAcceleration.csv` means Android and `Accelerometer.csv` + `Gravity.csv` means iOS, and the app shows a
  warning that can be overridden with "Accelerometer sign convention".
- The Android convention (gravity reads +g "upward") matches UCI, which was recorded on a Samsung Android phone.
- phyphox reports "Acceleration with g" in the Android convention on both platforms. If that is wrong, the
  mirror warning will flag it.
- phyphox acc and gyro in two separate files come from **one** experiment with a common time origin. Two
  separate recordings are not synchronised (the app warns about this). For a single recording, use a phyphox
  experiment that logs both sensors, e.g. one built in the phyphox editor.
- Uncalibrated files (`AccelerometerUncalibrated.csv` etc.), Sensor Logger's paid "combined CSV" export and
  Excel exports are not supported.

## Phone-browser recorder (no app needed)

`recorder.html` + `recorder.py` add a page served by the same server at **`/record?k=<token>`**. Open it on the
phone (iOS Safari or Android Chrome, over HTTPS: the `*.gradio.live` share link works). Recording is voice-guided:
choose the activity plan and the get-ready time, tap **Start**, put the phone on the waist during the 10 s countdown,
then follow the spoken prompts. The first STANDING block (20 s) is the calibration. Before every later activity there
is an unlabelled get-ready pause (3–30 s, default 5 s, remembered on the phone). At the end the page uploads
automatically: it POSTs the raw `devicemotion` samples to `/record/api/upload`, the server runs the unchanged
`har_core.run_pipeline` with every deployed model (or the one chosen on the page), and the page shows a per-activity
result table (rows = models, columns = performed activities), the quality warnings and the per-window details.

- **How it is mounted.** Gradio 6 creates its FastAPI app inside `launch()`. `app.py` calls
  `demo.launch(..., prevent_thread_lock=True)`, adds the two routes to `demo.app` (the app the local server and the
  share tunnel serve; Gradio has no catch-all route at `/`, so `/record` is not shadowed), then `demo.block_thread()`.
- **Access control.** Gradio's login does not cover custom routes, so both routes check a secret token
  (`HAR_RECORD_TOKEN`; if unset, read from / generated into `~/.config/har-app/record_token`, mode 600). Wrong or
  missing token → 401. Bodies over 20 MB → 413 (Content-Length and streamed size), invalid JSON / payload → 400,
  recording too short etc. → 422. Pages are sent with `Cache-Control: no-store`, `Referrer-Policy: no-referrer`.
  When the Gradio UI has a login, its description links to the recorder (with the token).
- **Storage.** Unlike the upload UI, recordings ARE stored: `../own_data/<YYYYmmdd-HHMMSS>_<name>/` (override with
  `HAR_OWN_DATA_DIR`; `own_data/` is in `.gitignore`):

  | file | content |
  |---|---|
  | `acc.csv` | `t,x,y,z`: t in s from the first sample, `accelerationIncludingGravity` in m/s², **W3C/Android sign** (negated on iOS) |
  | `gyro.csv` | `t,x,y,z`: `rotationRate` alpha, beta, gamma in deg/s (= rate about device x, y, z) |
  | `labels.csv` | `start_s,end_s,activity` (only labelled segments; the get-ready pauses are omitted) |
  | `meta.json` | `{"format": "generic", "perm", "sign"` (auto-calibration result), `"platform", "user_agent", "fs_estimate", ...}` |
  | `result.json`, `predictions.csv` | what the page showed; per-window predictions with probabilities |
  | `raw_upload.json` | the payload exactly as received (lets you reprocess if a convention below turns out wrong) |

  The notebook's Section 14.4 reads these folders with `load_phone_recording(dir, "generic")` + `meta.json` perm/sign.
  A failed analysis is kept as a file `own_data/_failed_<stamp>_<name>.json` (a file, so Section 14.4 skips it).
- **Local backup.** The page keeps the recording in `localStorage` (IndexedDB if too large) until the upload
  succeeds and offers **Retry**; an unsent recording is offered again when the page is reopened.

### Body-frame alignment (recorder uploads)

Gravity alone fixes only the vertical axis, so the gravity-only calibration had to guess the heading; on a labelled
recording it guessed wrong and SITTING looked like STANDING. Recorder uploads therefore use
`har_core.body_frame_rotation`: the heading comes from the protocol (phone at the **front of the waist**, screen
facing **out** — or *in*, selectable — portrait or landscape), and a fine rotation maps this person's standing
gravity (first STANDING block) onto the UCI mean standing gravity. On that recording accuracy went from 0.46 / 0.63
to 0.95 / 0.89 (CNN / LSTM). `acc.csv` / `gyro.csv` are stored already rotated into the UCI frame (`meta.json`:
`aligned_to_uci`, `rotation_uci_from_phone`, perm/sign = identity), so the notebook's Section 14.4 reads them
unchanged; `raw_upload.json` keeps the phone-frame data. Caveat for the report: the calibration seconds are also
scored as STANDING. The Gradio file-upload path still uses the gravity-only calibration.

### Live dashboard (server side)

`monitor.py` + `dashboard.html`: open **`/monitor?k=<token>`** (same token, link printed at start-up) on the
computer. While a phone records, its page sends a small heartbeat once a second; the dashboard shows each
recording moving through the stages *recording → upload → validate → load/resample → axis calibration →
filter/window → model inference → quality checks → save → result*, with the time and details of every
stage, the current activity and countdown during recording, and the per-activity result table and timeline when done.
**`/monitor/mine?k=<token>`** is the same dashboard limited to the project owner's models.
Session history is saved next to each recording (`own_data/<rec>/session.json`) and reloaded at start-up; deleting a
session in the dashboard moves its folder to `own_data_deleted/`.

Quality checks on every recorder upload: orientation drift per segment against the calibration (warning above 12°
for standing/walking), sitting tilt (warning above 50°), phone knocking in a loose holder while walking, gaps without
sensor data and the page being hidden (screen locked or app switched).

### Axis and sign conventions (verified vs assumed)

Verified from the specification and the browser engines' source code (Nov 2026):
- [W3C Device Orientation and Motion](https://w3c.github.io/deviceorientation/): device frame x right, y towards the
  top of the screen, z out of the screen; a phone lying flat, screen up, has `accelerationIncludingGravity`
  = (0, 0, **+9.8**); `rotationRate` in deg/s with **alpha = rate about x, beta = about y, gamma = about z**;
  `interval` in ms; secure context and `DeviceMotionEvent.requestPermission()` (iOS 13+) required.
  (MDN's [rotationRate page](https://developer.mozilla.org/en-US/docs/Web/API/DeviceMotionEvent/rotationRate)
  says the same. Some older write-ups map alpha to z, confusing it with the deviceorientation *angles*.)
- Chromium ([device_motion_event_pump.cc](https://github.com/chromium/chromium/blob/main/third_party/blink/renderer/modules/device_orientation/device_motion_event_pump.cc)):
  `accelerationIncludingGravity` = Android accelerometer x, y, z unchanged (Android: +9.8 on z face up, the spec
  sign); `rotationRate = Create(RadToDeg(gyro.x), RadToDeg(gyro.y), RadToDeg(gyro.z))` with `Create(alpha, beta, gamma)`.
- WebKit ([WebCoreMotionManager.mm](https://github.com/WebKit/WebKit/blob/main/Source/WebCore/platform/ios/WebCoreMotionManager.mm),
  [DeviceMotionClientIOS.mm](https://github.com/WebKit/WebKit/blob/main/Source/WebCore/platform/ios/DeviceMotionClientIOS.mm),
  [DeviceMotionData.h](https://github.com/WebKit/WebKit/blob/main/Source/WebCore/dom/DeviceMotionData.h)):
  including-gravity = `(userAcceleration + gravity) * 9.80665` from CoreMotion **with no sign change**;
  rotation rate = `rad2deg(rotationRate.x, .y, .z)` passed as (alpha, beta, gamma).

Inferred (strong evidence, not tested on a device here):
- **iOS Safari reports the opposite accelerometer sign** to the spec/Android: CoreMotion reports a face-up phone as
  z = −1 g and WebKit does not flip it; a [2014 W3C mailing-list report](https://lists.w3.org/Archives/Public/public-geolocation/2014Jul/0024.html)
  measured z = −9.81 on iOS vs +9.81 on Android. The server therefore negates the acceleration when the user agent
  is iPhone/iPad/iPod (or an iPad in desktop mode: "Macintosh" + touch), and leaves it unchanged otherwise
  (Android, others with a warning). The gyroscope is not changed on either platform.
- Gravity alone cannot detect this sign error (a proper rotation can align −g as well as +g), so the server adds
  two checks: (1) with the phone upright, y must read ≈ +g after sign handling — if it reads ≈ −g the result
  warns that either the phone was upside down or the sign assumption is wrong; (2) a kinematic gyro check: the
  gravity direction u in the device frame must satisfy du/dt = −ω × u. It reports the cosine for the assumed
  mapping (x,y,z = alpha,beta,gamma) and for the alternative (beta,gamma,alpha) and warns if the alternative fits
  clearly better.
- Calibration uses the existing proper-rotation search. Standing gravity only fixes which phone axis maps to
  UCI x (vertical); the other two axes are chosen by the small tilt components of the standing gravity, which
  is fragile for an upright phone. This is the existing app's limitation, not new.

**Check the first real recording:** standing still → |a| ≈ 1 g (median |acc| in the summary), calibration cos ≈ 0.98–1,
"Phone upright … consistent with the assumed … sign" in the notes and no "OPPOSITE" warning; walking → the gyro
check note shows a clearly positive cosine for alpha,beta,gamma (e.g. > 0.5) and higher than the alternative; the
sample rate is ≈ 60 Hz with no gaps.

## Tests

```bash
python tests/test_core.py; python tests/test_recorder.py      # or: pytest tests/
```

The tests use synthetic recordings in all three formats (an upright and a rotated phone, ~100 Hz jittered
timestamps, Sensor Logger Android and iOS variants, phyphox with comma and semicolon separators, shuffled and
duplicated rows, ms timestamps) and the error cases. They also run a UCI round trip: validation-subject windows
are stitched into streams, written as generic CSVs in phone units, run through the app pipeline, and the
CNN predictions are compared against those on the original windows. The round trip needs the project's
`data/uci_har_cache.npz` and is skipped when the file is missing.

`tests/test_recorder.py` builds physically consistent synthetic `devicemotion` payloads (~60 Hz, jittered
timestamps, standing 10 s → walking 20 s → sitting 10 s, iOS and Android sign variants), processes them, checks
window count, calibration cosine, label mapping, the written files and that the notebook-style reader gives the
same windows and predictions; it also tests the HTTP routes (401 / 400 / 413 / 200) with FastAPI's TestClient.

---

## Quick guide: collecting data

1. Start the app with a share link (see `START_APP.md` in the project root) and open the printed
   **Phone recorder** link on the phone, and the **Live dashboard** link on the computer.
2. Fix the phone **tightly at the front of the waist** (belt or a tight waistband), upright, screen facing out
   (or in, and choose "Screen faces: in" on the page). A loose waist bag or a trouser pocket lets the phone turn
   and rattle, and accuracy drops to 30–70%.
3. On the page choose the activities (default: Standing 20 s calibration, Sitting 30 s, Standing 30 s,
   Walking 40 s, Lying 30 s; tick Upstairs / Downstairs if stairs are available) and a get-ready time long enough
   to lie down (e.g. 8–10 s).
4. Tap **Start**, allow motion access, put the phone on during the 10 s countdown, and follow the voice prompts.
   Stand still during the first Standing block. Walk at a normal pace in a straight line.
5. Keep the screen on and the page in front: locking the phone or switching apps stops the sensor data.
6. The page uploads by itself at the end and shows the results; the recording is saved in `own_data/`.

Other recording apps (Sensor Logger, phyphox, or your own `acc.csv` / `gyro.csv`) can be analysed with the
upload form on the app's main page; see "Supported inputs" above.

Limits: the models were trained only on UCI HAR (30 subjects, lab setting, phone fixed at the waist). A different
phone position or orientation, another device, or activities outside the 6 classes lower the accuracy; SITTING and
STANDING are the easiest to confuse. A recording needs at least one 2.56 s window.