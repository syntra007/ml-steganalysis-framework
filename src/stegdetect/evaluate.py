"""Evaluation: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, charts."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # save charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from . import config
from .utils import get_logger


def compute_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    prob = np.asarray(prob)
    y_pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n": int(len(y_true)),
    }
    metrics["auc"] = (float(roc_auc_score(y_true, prob))
                      if len(np.unique(y_true)) == 2 else float("nan"))
    return metrics


def plot_confusion(m: dict, title: str, path: Path) -> None:
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Clean", "Stego"])
    ax.set_yticks([0, 1], ["Clean", "Stego"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(y_true, prob, title: str, path: Path) -> None:
    if len(np.unique(y_true)) < 2:
        return
    fpr, tpr, _ = roc_curve(y_true, prob)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, prob):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def score_pairs(model_path: Path, pairs, device_choice: str = "auto"):
    """Return (y_true, prob_stego, seconds_per_image) for a model on image pairs."""
    model_path = Path(model_path)
    if model_path.suffix == ".joblib":
        from .features import build_xy
        from .ml_models import load_ml, predict_proba_ml
        bundle = load_ml(model_path)
        X, y = build_xy(pairs)                 # features are cached on disk
        t0 = time.time()
        prob = predict_proba_ml(bundle, X)
        per_img = (time.time() - t0) / max(len(y), 1)
        return y, prob, per_img
    if model_path.suffix == ".pt":
        from .cnn import load_model, predict_arrays
        from .dataset import load_pair_arrays
        from .utils import get_device
        device = get_device(device_choice)
        model, _ = load_model(model_path, device)
        covers, stegos = load_pair_arrays(pairs, "Loading test images")
        t0 = time.time()
        prob = np.concatenate([predict_arrays(model, covers, device),
                               predict_arrays(model, stegos, device)])
        per_img = (time.time() - t0) / max(len(prob), 1)
        y = np.array([0] * len(covers) + [1] * len(stegos))
        return y, prob, per_img
    raise ValueError(f"Unknown model file type: {model_path.suffix} (expected .joblib or .pt)")


def evaluate_model(model_path, pairs, report_name: str, device_choice: str = "auto",
                   quiet: bool = False) -> dict:
    """Evaluate a model, save metrics JSON + confusion matrix + ROC curve."""
    model_path = Path(model_path)
    y, prob, per_img = score_pairs(model_path, pairs, device_choice)
    m = compute_metrics(y, prob)
    m["seconds_per_image"] = per_img
    m["model"] = model_path.name

    out_dir = config.REPORT_DIR / "evaluations"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{report_name}.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    plot_confusion(m, f"Confusion matrix - {report_name}", out_dir / f"{report_name}_confusion.png")
    plot_roc(y, prob, f"ROC - {report_name}", out_dir / f"{report_name}_roc.png")
    get_logger().info("EVALUATE %s: %s", report_name,
                      {k: m[k] for k in ("accuracy", "precision", "recall", "f1", "auc")})
    if not quiet:
        print_metrics(report_name, m)
        print(f"  Saved: {out_dir / (report_name + '.json')} (+ confusion/ROC charts)")
    return m


def print_metrics(name: str, m: dict) -> None:
    print(f"\n=== {name} ({m['n']} test images) ===")
    print(f"  Accuracy : {m['accuracy']:.4f}")
    print(f"  Precision: {m['precision']:.4f}")
    print(f"  Recall   : {m['recall']:.4f}")
    print(f"  F1-score : {m['f1']:.4f}")
    print(f"  ROC-AUC  : {m['auc']:.4f}")
    print(f"  Confusion matrix  [TN FP / FN TP]: [{m['tn']} {m['fp']} / {m['fn']} {m['tp']}]")
