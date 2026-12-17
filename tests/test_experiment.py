"""Tests for the results table merging in experiment.py (pandas)."""
import pandas as pd

from stegdetect import config, experiment


def _row(model, method, payload, acc, secs=10.0):
    return {"model": model, "method": method, "payload_bpp": payload, "accuracy": acc,
            "precision": acc, "recall": acc, "f1": acc, "auc": acc,
            "train_seconds": secs, "ms_per_image": 1.0}


def test_merge_keeps_old_rows_and_replaces_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORT_DIR", tmp_path)
    experiment.write_results([_row("SVM", "lsb", 0.4, 0.9), _row("RF", "lsb", 0.4, 0.8)])

    # a later run (e.g. the CNN) adds a model and re-runs RF
    rows = experiment.merge_with_previous([_row("CNN", "lsb", 0.4, 0.95),
                                           _row("RF", "lsb", 0.4, 0.85)])
    assert [r["model"] for r in rows] == ["SVM", "RF", "CNN"]
    assert {r["model"]: r["accuracy"] for r in rows}["RF"] == 0.85

    experiment.write_results(rows)
    pivot = pd.read_csv(tmp_path / "results_accuracy_pivot.csv")
    assert list(pivot.columns[-3:]) == ["SVM", "RF", "CNN"]
    assert (tmp_path / "results.md").read_text(encoding="utf-8").count("| LSB |") == 3
