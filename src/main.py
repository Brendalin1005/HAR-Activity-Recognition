"""Entry point of the HAR project.

    python src/main.py predict  [--model cnn|lstm|both] [--recording demo/sample_recording]
    python src/main.py train    [--model cnn|lstm] [--seed 0] [--quick]
    python src/main.py info

``predict`` loads a pre-trained checkpoint from checkpoints/ and classifies a phone recording.
``train`` retrains a model on the UCI HAR training subjects (17 train / 4 validation subjects) with the
shared recipe in src/config.py. It reports validation Macro-F1 only; the sealed test set is never read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so `python src/main.py` finds config/model/utils

import config as C  # noqa: E402
import model as M  # noqa: E402
import utils as U  # noqa: E402


def cmd_info(_args) -> None:
    for name in ("cnn", "lstm"):
        net, width, n = M.build_model(name)
        print(f"{name:5s} width {width:3d}  trainable parameters {n:,}  (budget {C.PARAM_BUDGET:,} ±{C.PARAM_TOL:.0%})")
    print("TRAIN_CFG =", C.TRAIN_CFG)


def predict_recording(rec_dir: Path, models=("cnn", "lstm"), out_dir: Path = C.RESULTS_DIR,
                      checkpoint_dir: Path = C.CHECKPOINT_DIR) -> pd.DataFrame:
    """Classify a phone recording with pre-trained models; writes predictions CSV + timeline PNG to ``out_dir``."""
    rec_dir = Path(rec_dir)
    rec = U.load_recording(rec_dir)
    W, centers = U.preprocess_recording(rec)
    if len(W) == 0:
        raise SystemExit("Recording too short: need at least one 2.56 s window (128 samples at 50 Hz).")
    table = pd.DataFrame({"window": np.arange(len(W)), "t_start_s": np.round(centers - C.WIN / C.FS / 2, 3),
                          "t_end_s": np.round(centers + C.WIN / C.FS / 2, 3)})
    labels_path = rec_dir / "labels.csv"
    y = U.labels_at(pd.read_csv(labels_path), centers) if labels_path.exists() else None
    if y is not None:
        table["true"] = [C.ACTIVITY_NAMES[i] if i >= 0 else "" for i in y]
    out_dir = Path(out_dir)
    for name in models:
        net, manifest = M.load_pretrained(name, checkpoint_dir)
        X = U.normalize(W, np.asarray(manifest["norm_mean"], np.float32).reshape(9, 1),
                        np.asarray(manifest["norm_std"], np.float32).reshape(9, 1))
        probs = U.predict_probs(net, X)
        table[f"pred_{name}"] = [C.ACTIVITY_NAMES[i] for i in probs.argmax(1)]
        table[f"conf_{name}"] = probs.max(1).round(4)
        U.plot_timeline(centers, probs, f"{name.upper()} predictions on {rec_dir.name}", out_dir / f"demo_timeline_{name}.png")
        if y is not None and (y >= 0).any():
            lab = y >= 0
            acc, f1 = float(np.mean(probs.argmax(1)[lab] == y[lab])), U.macro_f1(y[lab], probs.argmax(1)[lab])
            print(f"{name.upper():5s} {lab.sum()} labelled windows: accuracy {acc:.3f}, Macro-F1 {f1:.3f}")
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "demo_predictions.csv", index=False)
    print(f"wrote {out_dir / 'demo_predictions.csv'} ({len(table)} windows)")
    return table


def cmd_predict(args) -> None:
    models = ("cnn", "lstm") if args.model == "both" else (args.model,)
    table = predict_recording(Path(args.recording), models, Path(args.out))
    print(table.head(10).to_string(index=False))


def cmd_train(args) -> None:
    cfg = C.QUICK_TRAIN_CFG if args.quick else C.TRAIN_CFG
    root = U.ensure_uci_har(C.DATA_DIR)
    data = U.load_uci_train(root)
    train_subj, val_subj = U.make_subject_split(np.unique(data["subject"]))
    assert not set(train_subj) & set(val_subj)
    tr, va = np.isin(data["subject"], train_subj), np.isin(data["subject"], val_subj)
    mean, std = U.compute_norm_stats(data["sig"][tr])       # training subjects only
    X_tr, X_va = U.normalize(data["sig"][tr], mean, std), U.normalize(data["sig"][va], mean, std)
    y_tr, y_va = data["y"][tr], data["y"][va]
    print(f"subjects: train {len(train_subj)}, val {len(val_subj)} {val_subj}; windows {len(X_tr)} / {len(X_va)}")
    U.set_seed(args.seed)
    net, width, n_params = M.build_model(args.model, seed=args.seed)
    print(f"{args.model}: width {width}, {n_params:,} parameters")
    res = U.train_model(net, X_tr, y_tr, X_va, y_va, cfg, seed=args.seed)
    tag = f"{args.model}_seed{args.seed}" + ("_quick" if args.quick else "")
    ckpt = C.CHECKPOINT_DIR / f"{tag}.pt"
    M.save_checkpoint(res["model"], ckpt)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res["history"]).to_csv(out / f"train_history_{tag}.csv", index=False)
    U.plot_training_curve(res["history"], f"{tag} (validation)", out / f"train_curve_{tag}.png")
    summary = dict(model=args.model, seed=args.seed, width=width, n_params=n_params, best_epoch=res["best_epoch"],
                   val_macro_f1=res["val_f1"], quick=args.quick, train_cfg=cfg, val_subjects=val_subj)
    (out / f"train_summary_{tag}.json").write_text(json.dumps(summary, indent=2))
    print(f"best validation Macro-F1 {res['val_f1']:.4f} at epoch {res['best_epoch']}; checkpoint -> {ckpt}")
    if args.quick:
        print("QUICK run: numbers are meaningless (smoke test).")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("predict", help="classify a phone recording with pre-trained checkpoints")
    sp.add_argument("--model", choices=["cnn", "lstm", "both"], default="both")
    sp.add_argument("--recording", default=str(C.DEMO_DIR / "sample_recording"))
    sp.add_argument("--out", default=str(C.RESULTS_DIR))
    sp.set_defaults(fn=cmd_predict)
    st = sub.add_parser("train", help="train on UCI HAR (train/validation subjects only)")
    st.add_argument("--model", choices=["cnn", "lstm"], default="cnn")
    st.add_argument("--seed", type=int, default=C.DEFAULT_SEED)
    st.add_argument("--quick", action="store_true", help="3-epoch smoke test")
    st.add_argument("--out", default=str(C.RESULTS_DIR))
    st.set_defaults(fn=cmd_train)
    si = sub.add_parser("info", help="print parameter-matched model sizes and the training recipe")
    si.set_defaults(fn=cmd_info)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
