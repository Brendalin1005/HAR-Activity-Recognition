"""Gradio UI for UCI-HAR activity recognition from smartphone recordings."""
import itertools
import os
import tempfile
import time

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import har_core as h  # noqa: E402
import recorder  # noqa: E402

FORMATS = [("auto-detect", "auto"), ("Sensor Logger", "sensorlogger"), ("phyphox", "phyphox"),
           ("generic (acc.csv / gyro.csv: t,x,y,z; m/s², deg/s)", "generic")]
MODELS = {n: (n,) for n in h.MODEL_NAMES}            # deployed models, from assets/manifest.json
if len(h.MODEL_NAMES) > 1:
    MODELS["all"] = tuple(h.MODEL_NAMES)
AXIS = [("auto-calibrate from the first N seconds standing still", "auto"),
        ("manual perm / sign", "manual"), ("none (phone axes = UCI axes)", "none")]
CONV = [("auto (from file type / Metadata.csv)", "auto"), ("Android / UCI (gravity reads +g upward)", "android"),
        ("iOS (negate acceleration)", "ios")]
PERMS = [",".join(map(str, p)) for p in itertools.permutations(range(3))]
SIGNS = [",".join(f"{s:+d}".replace("+", "") for s in sg) for sg in itertools.product((1, -1), repeat=3)]


OUT_DIR = tempfile.mkdtemp(prefix="har_out_")

# Phone-browser recorder (recorder.py / recorder.html), served by the same server at /record?k=<token>.
# The token link is only shown when the UI itself is behind the Gradio login.
RECORD_TOKEN = recorder.get_or_create_token()
_AUTH_ON = bool(os.environ.get("HAR_USER") and os.environ.get("HAR_PASS"))
RECORDER_HINT = ("**No app needed:** record directly in the phone browser with the "
                 + (f"[phone recorder](/record?k={RECORD_TOKEN})" if _AUTH_ON else "phone recorder at `/record?k=<token>`")
                 + " — open it on the phone (iOS Safari / Android Chrome), it uploads and analyses automatically. ")


def _cleanup_old_outputs(max_age_s=3600):
    """Prediction CSVs are only kept long enough to be downloaded."""
    now = time.time()
    for n in os.listdir(OUT_DIR):
        p = os.path.join(OUT_DIR, n)
        if now - os.path.getmtime(p) > max_age_s:
            os.remove(p)


def _paths(files):
    out = []
    for f in files or []:
        out.append(f if isinstance(f, str) else getattr(f, "name", f))
    return out


def _error_md(msg):
    gr.Warning(msg.splitlines()[0])
    return "### Error: could not process the upload\n\n```\n" + msg + "\n```"


def _md_table(df):
    head = "| | " + " | ".join(df.columns) + " |\n|" + "---|" * (len(df.columns) + 1) + "\n"
    return head + "\n".join(f"| **{i}** | " + " | ".join(str(v) for v in r) + " |" for i, r in zip(df.index, df.values))


def analyze(files, labels_file, fmt, model_choice, axis_mode, calib_s, perm, sign, conv):
    if not files:
        raise gr.Error("Please upload a ZIP export or the CSV files first.")
    try:
        res = h.run_pipeline(_paths(files), fmt=fmt, models=MODELS[model_choice], axis_mode=axis_mode,
                             calib_seconds=float(calib_s or 10), perm=perm, sign=sign, acc_convention=conv,
                             labels_path=_paths([labels_file])[0] if labels_file else None)
    except h.HarInputError as e:
        return _error_md(str(e)), None, None, None
    except Exception as e:  # noqa: BLE001
        return _error_md(f"Unexpected error ({type(e).__name__}): {e}. The file could not be processed."), None, None, None
    fig = h.timeline_figure(res)
    _cleanup_old_outputs()
    fd, csv_path = tempfile.mkstemp(prefix="har_predictions_", suffix=".csv", dir=OUT_DIR)
    os.close(fd)
    res.table.to_csv(csv_path, index=False)
    show_cols = [c for c in res.table.columns if not c.startswith("p_")]
    cm_md = ""
    for m, cm in res.confusions.items():
        cm_md += f"\n\n**Confusion matrix — {m}** (rows = true, columns = predicted)\n\n" + _md_table(cm)
    plt.close("all")
    return res.summary_md + cm_md, fig, res.table[show_cols], csv_path


with gr.Blocks(title="HAR activity recognition", delete_cache=(3600, 3600)) as demo:
    gr.Markdown("# Human activity recognition from a waist-worn phone\n"
                "Upload a Sensor Logger / phyphox export (ZIP or CSVs) or generic `acc.csv` + `gyro.csv`. "
                "Models: parameter-matched CNN and LSTM (~100k params) trained on UCI HAR. "
                "Wear the phone at the waist and **stand still for the first ~10 s** for axis calibration. "
                "Files are processed in memory and not stored.\n\n"
                + RECORDER_HINT)
    with gr.Row():
        with gr.Column(scale=1):
            files = gr.File(label="Recording: ZIP or CSV files", file_count="multiple", file_types=[".zip", ".csv"])
            labels = gr.File(label="Optional labels.csv (start_s,end_s,activity)", file_types=[".csv"])
            fmt = gr.Dropdown(FORMATS, value="auto", label="Format")
            model = gr.Radio(list(MODELS), value=h.PRIMARY_MODEL, label="Model")
            with gr.Accordion("Orientation / axes", open=False):
                axis = gr.Radio(AXIS, value="auto", label="Axis mapping")
                calib = gr.Number(value=10, label="N seconds standing still at the start (auto-calibration)", minimum=1)
                perm = gr.Dropdown(PERMS, value="0,1,2", label="Manual perm (UCI axis i = sign[i] · phone axis perm[i])")
                sign = gr.Dropdown(SIGNS, value="1,1,1", label="Manual sign")
                conv = gr.Dropdown(CONV, value="auto", label="Accelerometer sign convention")
            run = gr.Button("Predict", variant="primary")
        with gr.Column(scale=2):
            summary = gr.Markdown()
            plot = gr.Plot(label="Timeline")
            table = gr.Dataframe(label="Per-window predictions (probabilities in the CSV)", wrap=True)
            csv = gr.File(label="Download predictions CSV")
    run.click(analyze, [files, labels, fmt, model, axis, calib, perm, sign, conv], [summary, plot, table, csv])

if __name__ == "__main__":
    # Local sharing (no Hugging Face hosting): HAR_SHARE=1 creates a temporary https://*.gradio.live link;
    # HAR_USER / HAR_PASS protect it with a login. On a Space, neither variable is set and launch() is unchanged.
    share = os.environ.get("HAR_SHARE", "0") == "1"
    user, pw = os.environ.get("HAR_USER"), os.environ.get("HAR_PASS")
    if share and not (user and pw):
        raise SystemExit("HAR_SHARE=1 requires HAR_USER and HAR_PASS so the public link is password-protected")
    # Gradio 6 builds its FastAPI app inside launch(); launch without blocking, add the recorder routes to that
    # running app (demo.app, the same server the share tunnel forwards to), then block.
    _, local_url, share_url = demo.launch(share=share, auth=(user, pw) if user and pw else None,
                                          prevent_thread_lock=True)
    recorder.register_routes(demo.app, RECORD_TOKEN)
    for base in filter(None, (local_url, share_url)):
        print(f"* Phone recorder: {base.rstrip('/')}/record?k={RECORD_TOKEN}", flush=True)
        print(f"* Live dashboard: {base.rstrip('/')}/monitor?k={RECORD_TOKEN}", flush=True)
    demo.block_thread()
