"""End-to-end test of the whole pipeline on a tiny synthetic dataset.

prepare -> make-stego -> train (RF) -> evaluate -> predict -> scan,
all through the real command-line interface, inside a temporary folder.
"""
import json

import numpy as np
import pytest

from conftest import make_synthetic_image
from stegdetect import cli, config
from stegdetect.utils import save_image


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Point every data/model/report folder at a temporary directory."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "COVER_DIR", tmp_path / "data" / "cover")
    monkeypatch.setattr(config, "STEGO_DIR", tmp_path / "data" / "stego")
    monkeypatch.setattr(config, "FEATURE_DIR", tmp_path / "data" / "features")
    monkeypatch.setattr(config, "SPLIT_FILE", tmp_path / "data" / "splits.json")
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "REPORT_DIR", tmp_path / "reports")

    src = tmp_path / "source"
    rng = np.random.default_rng(0)
    for i in range(60):
        save_image(src / f"{i:03d}.png", make_synthetic_image(rng, 64))
    return tmp_path, src


def test_full_pipeline(project, capsys):
    tmp, src = project
    assert cli.main(["prepare", "--source", str(src), "--num", "0", "--size", "64"]) == 0
    splits = json.loads(config.SPLIT_FILE.read_text())
    assert set(splits["train"]).isdisjoint(splits["test"])    # no leakage

    assert cli.main(["make-stego", "--method", "lsb", "--payload", "1.0"]) == 0
    assert len(list((config.STEGO_DIR / "lsb_1").glob("*.png"))) == 60

    assert cli.main(["train", "--model", "rf", "--method", "lsb", "--payload", "1.0"]) == 0
    model = config.MODEL_DIR / "rf_lsb_1.joblib"
    assert model.exists()

    assert cli.main(["evaluate", "--model", str(model), "--method", "lsb",
                     "--payload", "1.0"]) == 0
    reports = list((config.REPORT_DIR / "evaluations").glob("*.json"))
    metrics = json.loads(reports[0].read_text())
    assert metrics["accuracy"] >= 0.75       # strong embedding must be detected

    stego_img = next((config.STEGO_DIR / "lsb_1").glob("*.png"))
    capsys.readouterr()
    assert cli.main(["predict", "--image", str(stego_img), "--model", str(model)]) == 0
    out = capsys.readouterr().out
    assert "Result" in out and "SHA-256" in out

    # scan a folder containing images plus a junk file and a corrupt image
    scan_dir = tmp / "evidence"
    scan_dir.mkdir()
    for p in list(config.COVER_DIR.glob("*.png"))[:3]:
        (scan_dir / p.name).write_bytes(p.read_bytes())
    (scan_dir / "broken.png").write_bytes(b"not an image")
    (scan_dir / "readme.txt").write_text("ignore me")
    report = tmp / "scan.csv"
    assert cli.main(["scan", "--folder", str(scan_dir), "--model", str(model),
                     "--report", str(report)]) == 0
    text = report.read_text()
    assert "ERROR" in text                   # corrupt file reported, not crashed
    assert text.count("\n") == 1 + 4         # header + 3 images + 1 error row


def test_predict_errors_are_handled(tmp_path, capsys):
    assert cli.main(["predict", "--image", str(tmp_path / "missing.png"),
                     "--model", str(tmp_path / "missing.joblib")]) == 1
    assert "Error" in capsys.readouterr().err


def test_embed_extract_cli(tmp_path, capsys, gray_image):
    cover = save_image(tmp_path / "cover.png", gray_image)
    out = tmp_path / "stego.png"
    assert cli.main(["embed", "--image", str(cover), "--output", str(out),
                     "--message", "top secret", "--key", "abc"]) == 0
    capsys.readouterr()
    assert cli.main(["extract", "--image", str(out), "--key", "abc"]) == 0
    assert "top secret" in capsys.readouterr().out
    assert cli.main(["embed", "--image", str(cover), "--output", str(tmp_path / "x.jpg"),
                     "--message", "m", "--key", "k"]) == 1     # JPEG output refused
