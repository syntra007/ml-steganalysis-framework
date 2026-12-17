"""Full experiment: every model x every method x every payload, plus charts.

Produces (in reports/):
  results.csv, results.md          main results table for the dissertation
  results_accuracy_pivot.csv       accuracy pivot table (dataset x model)
  accuracy_vs_payload.png          detection accuracy against payload size
  f1_comparison.png                F1-score per model and dataset
  evaluations/*.json/.png          per-model metrics, confusion matrices, ROC
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .dataset import get_pairs, stego_set_complete, stego_set_name
from .evaluate import evaluate_model


def model_path(kind: str, tag: str) -> Path:
    ext = ".pt" if kind == "cnn" else ".joblib"
    return config.MODEL_DIR / f"{kind}_{tag}{ext}"


def train_one(kind, sets, tag, epochs=30, batch_pairs=16, lr=1e-3, init_from=None,
              device_choice="auto", amp=False, out=None) -> Path:
    """Train one model on the given stego sets and save it. Returns the path."""
    out = Path(out) if out else model_path(kind, tag)
    train_pairs = get_pairs("train", sets)
    val_pairs = get_pairs("val", sets)
    trained_on = [stego_set_name(m, p) for m, p in sets]
    if kind in ("svm", "rf"):
        from .ml_models import save_ml, train_ml
        save_ml(train_ml(kind, train_pairs, val_pairs, trained_on=trained_on), out)
    elif kind == "cnn":
        from .cnn import train_cnn
        from .utils import get_device
        train_cnn(train_pairs, val_pairs, out, epochs=epochs, batch_pairs=batch_pairs,
                  lr=lr, init_from=init_from, device=get_device(device_choice),
                  amp=amp, trained_on=trained_on)
    else:
        raise ValueError(f"Unknown model kind '{kind}'")
    print(f"Saved model: {out}")
    return out


def _train_seconds(path: Path):
    try:
        if path.suffix == ".pt":
            from .cnn import load_checkpoint
            return load_checkpoint(path).get("train_seconds")
        from .ml_models import load_ml
        return load_ml(path).get("train_seconds")
    except Exception:
        return None


def run_experiment(models=config.MODEL_KINDS, methods=config.METHODS,
                   payloads=config.PAYLOADS, epochs=30, batch_pairs=16,
                   retrain=False, device_choice="auto", amp=False) -> list:
    rows = []
    for method in methods:
        prev_cnn = None
        # high payload first: the CNN for a lower payload starts from the
        # higher-payload model (payload curriculum)
        for payload in sorted(payloads, reverse=True):
            if not stego_set_complete(method, payload):
                raise FileNotFoundError(
                    f"Stego set {stego_set_name(method, payload)} missing or incomplete. "
                    f"Run: python main.py make-stego --method {method} --payload {payload}")
            sets = [(method, payload)]
            tag = stego_set_name(method, payload)
            test_pairs = get_pairs("test", sets)
            for kind in models:
                path = model_path(kind, tag)
                if retrain or not path.exists():
                    print(f"\n##### Training {kind.upper()} on {tag} #####")
                    train_one(kind, sets, tag, epochs=epochs, batch_pairs=batch_pairs,
                              init_from=prev_cnn if kind == "cnn" else None,
                              device_choice=device_choice, amp=amp)
                else:
                    print(f"\n##### Using existing model {path.name} #####")
                m = evaluate_model(path, test_pairs, f"{kind}_{tag}", device_choice)
                secs = _train_seconds(path)
                rows.append({
                    "model": kind.upper(), "method": method, "payload_bpp": payload,
                    "accuracy": m["accuracy"], "precision": m["precision"],
                    "recall": m["recall"], "f1": m["f1"], "auc": m["auc"],
                    "train_seconds": round(secs, 1) if secs is not None else "",
                    "ms_per_image": round(m["seconds_per_image"] * 1000, 3),
                })
                if kind == "cnn":
                    prev_cnn = path
    rows = merge_with_previous(rows)
    write_results(rows)
    return rows


def merge_with_previous(rows: list) -> list:
    """Keep results of earlier runs (e.g. SVM/RF run first, CNN later); a new
    result replaces an old one for the same model, method and payload."""
    path = config.REPORT_DIR / "results.csv"
    frames = [pd.read_csv(path)] if path.exists() else []
    if rows:
        frames.append(pd.DataFrame(rows))
    if not frames:
        return []
    df = pd.concat(frames, ignore_index=True)
    df["payload_bpp"] = df["payload_bpp"].astype(float)
    df = df.drop_duplicates(subset=["model", "method", "payload_bpp"], keep="last")
    df["train_seconds"] = df["train_seconds"].astype(object).where(df["train_seconds"].notna(), "")
    order = {"SVM": 0, "RF": 1, "CNN": 2}
    df["_order"] = df["model"].map(order).fillna(9)
    df = df.sort_values(["method", "payload_bpp", "_order"], ascending=[True, False, True])
    return df.drop(columns="_order").to_dict("records")


def write_results(rows: list) -> None:
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(config.REPORT_DIR / "results.csv", index=False)

    # accuracy pivot: one row per dataset, one column per model
    pivot = df.pivot_table(index=["method", "payload_bpp"], columns="model",
                           values="accuracy").sort_index(ascending=[True, False])
    pivot = pivot[[m for m in ("SVM", "RF", "CNN") if m in pivot.columns]]
    pivot.round(4).to_csv(config.REPORT_DIR / "results_accuracy_pivot.csv")
    print("\nTest accuracy (dataset x model):")
    print(pivot.round(4).to_string())

    lines = ["| Model | Method | Payload (bpp) | Accuracy | Precision | Recall | F1 | AUC | Train (s) | ms/image |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['method'].upper()} | {r['payload_bpp']} | "
                     f"{r['accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | "
                     f"{r['f1']:.4f} | {r['auc']:.4f} | {r['train_seconds']} | {r['ms_per_image']} |")
    (config.REPORT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Chart 1: accuracy vs payload, one panel per method
    methods = sorted({r["method"] for r in rows})
    fig, axes = plt.subplots(1, len(methods), figsize=(5.5 * len(methods), 4), squeeze=False)
    for ax, method in zip(axes[0], methods):
        for model in sorted({r["model"] for r in rows}):
            pts = sorted((r["payload_bpp"], r["accuracy"]) for r in rows
                         if r["method"] == method and r["model"] == model)
            if pts:
                ax.plot([p for p, _ in pts], [a for _, a in pts], marker="o", label=model)
        ax.set_title(f"{method.upper()}: detection accuracy vs payload")
        ax.set_xlabel("Payload (bits per pixel)")
        ax.set_ylabel("Test accuracy")
        ax.set_ylim(0.45, 1.01)
        ax.axhline(0.5, color="grey", linestyle="--", linewidth=1)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(config.REPORT_DIR / "accuracy_vs_payload.png", dpi=150)
    plt.close(fig)

    # Chart 2: grouped F1 bars
    tags = []
    for r in rows:
        t = f"{r['method'].upper()} {r['payload_bpp']}"
        if t not in tags:
            tags.append(t)
    models = sorted({r["model"] for r in rows})
    x = np.arange(len(tags))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(tags)), 4))
    for i, model in enumerate(models):
        vals = []
        for t in tags:
            match = [r["f1"] for r in rows
                     if f"{r['method'].upper()} {r['payload_bpp']}" == t and r["model"] == model]
            vals.append(match[0] if match else 0)
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=model)
    ax.set_xticks(x, tags)
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1.05)
    ax.set_title("F1-score by model and dataset")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.REPORT_DIR / "f1_comparison.png", dpi=150)
    plt.close(fig)
    print(f"\nResults written to {config.REPORT_DIR / 'results.md'} and charts in {config.REPORT_DIR}")
