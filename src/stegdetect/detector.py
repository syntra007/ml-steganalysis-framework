"""Unified detector used by the 'predict' and 'scan' commands."""
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config
from .utils import get_logger, load_image, sha256_file


def default_model_path() -> Path:
    """Best available general-purpose model (CNN preferred)."""
    for name in ("cnn_mixed.pt", "rf_mixed.joblib", "svm_mixed.joblib"):
        p = config.MODEL_DIR / name
        if p.exists():
            return p
    candidates = sorted(config.MODEL_DIR.glob("*.pt")) + sorted(config.MODEL_DIR.glob("*.joblib"))
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        "No trained model found in the models/ folder. Train one first, e.g.:\n"
        "  python main.py train --model cnn --mixed")


class Detector:
    def __init__(self, model_path=None, device_choice: str = "auto", threshold: float = 0.5):
        self.model_path = Path(model_path) if model_path else default_model_path()
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        self.threshold = threshold
        suffix = self.model_path.suffix
        if suffix == ".joblib":
            from .ml_models import load_ml
            self.bundle = load_ml(self.model_path)
            self.kind = self.bundle["kind"]
        elif suffix == ".pt":
            from .cnn import load_model
            from .utils import get_device
            self.device = get_device(device_choice)
            self.model, self.bundle = load_model(self.model_path, self.device)
            self.kind = "cnn"
        else:
            raise ValueError(f"Unknown model type '{suffix}' (expected .joblib or .pt)")

    def _prob_plane(self, plane: np.ndarray) -> float:
        if self.kind == "cnn":
            from .cnn import prob_stego_image
            return prob_stego_image(self.model, plane, self.device)
        from .features import extract_features
        from .ml_models import predict_proba_ml
        return float(predict_proba_ml(self.bundle, extract_features(plane)[None])[0])

    def predict_array(self, img: np.ndarray) -> dict:
        """Colour images: each channel is analysed as a grayscale plane and the
        highest stego probability is reported (data may be hidden in any channel)."""
        planes = [img] if img.ndim == 2 else [img[:, :, c] for c in range(img.shape[2])]
        probs = [self._prob_plane(np.ascontiguousarray(p)) for p in planes]
        p = float(max(probs))
        is_stego = p >= self.threshold
        return {
            "label": "STEGO" if is_stego else "CLEAN",
            "prob_stego": p,
            "confidence": p if is_stego else 1.0 - p,
            "channel_probs": probs,
        }

    def predict_file(self, path) -> dict:
        path = Path(path)
        img = load_image(path)            # raises ImageLoadError on bad input
        result = self.predict_array(img)
        warnings = []
        if path.suffix.lower() in config.LOSSY_EXTS:
            warnings.append("JPEG input: this tool targets spatial-domain (lossless) "
                            "steganography; results on JPEG files are less reliable.")
        result.update({
            "file": str(path),
            "sha256": sha256_file(path),
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
            "channels": 1 if img.ndim == 2 else int(img.shape[2]),
            "model": self.model_path.name,
            "model_kind": self.kind,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "warnings": warnings,
        })
        get_logger().info("PREDICT file=%s sha256=%s model=%s result=%s prob_stego=%.4f",
                          path, result["sha256"], self.model_path.name,
                          result["label"], result["prob_stego"])
        return result
