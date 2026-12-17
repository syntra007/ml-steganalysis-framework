"""Traditional machine-learning detectors: SVM and Random Forest.

Both use the 701 hand-crafted features from features.py. A small grid of
hyper-parameters is tried and the setting with the best validation accuracy
is kept (the test set is never used for tuning).
"""
import time
from datetime import datetime

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config
from .features import FEATURE_VERSION, NUM_FEATURES, build_xy
from .utils import get_logger


def _make_svm(C: float, probability: bool, seed: int):
    """RBF SVM on standardised features. With probability=True the SVM is wrapped
    in CalibratedClassifierCV (Platt / sigmoid scaling) so it outputs a
    confidence; this replaces the deprecated SVC(probability=True)."""
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=C, gamma="scale", random_state=seed)),
    ])
    if not probability:
        return pipe
    return CalibratedClassifierCV(pipe, method="sigmoid", cv=5, ensemble=False)


def _make_rf(max_features, seed: int):
    return RandomForestClassifier(n_estimators=300, max_features=max_features,
                                  min_samples_leaf=2, n_jobs=-1, random_state=seed)


def train_ml(kind: str, train_pairs, val_pairs, trained_on=None,
             seed: int = config.SEED) -> dict:
    """Train an SVM or RF model and return a bundle ready to be saved."""
    log = get_logger()
    if kind not in ("svm", "rf"):
        raise ValueError("kind must be 'svm' or 'rf'")

    X_train, y_train = build_xy(train_pairs)
    X_val, y_val = build_xy(val_pairs)
    print(f"[{kind.upper()}] training samples: {len(y_train)}, "
          f"validation samples: {len(y_val)}, features: {X_train.shape[1]}")

    start = time.time()
    grid = [1.0, 10.0, 100.0] if kind == "svm" else ["sqrt", 0.05]
    best_param, best_acc = None, -1.0
    for param in grid:
        model = (_make_svm(param, False, seed) if kind == "svm"
                 else _make_rf(param, seed))
        model.fit(X_train, y_train)
        acc = float(np.mean(model.predict(X_val) == y_val))
        name = "C" if kind == "svm" else "max_features"
        print(f"  {name}={param}: validation accuracy {acc:.4f}")
        log.info("%s grid %s=%s val_acc=%.4f", kind, name, param, acc)
        if acc > best_acc:
            best_param, best_acc = param, acc

    # Final model with the best setting (SVM refit with probability output)
    if kind == "svm":
        final = _make_svm(best_param, True, seed)
        final.fit(X_train, y_train)
    else:
        final = _make_rf(best_param, seed)
        final.fit(X_train, y_train)
    val_acc = float(np.mean(final.predict(X_val) == y_val))
    seconds = time.time() - start

    print(f"[{kind.upper()}] best setting: {best_param}, validation accuracy "
          f"{val_acc:.4f}, training time {seconds:.1f}s")
    return {
        "kind": kind,
        "model": final,
        "best_param": best_param,
        "val_accuracy": val_acc,
        "train_seconds": seconds,
        "trained_on": list(trained_on or []),
        "feature_version": FEATURE_VERSION,
        "num_features": NUM_FEATURES,
        "created": datetime.now().isoformat(timespec="seconds"),
    }


def save_ml(bundle: dict, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    get_logger().info("Saved %s model to %s", bundle["kind"], path)


def load_ml(path) -> dict:
    # NOTE: joblib/pickle files can run code when loaded. Only load model
    # files that you created yourself (secure-coding consideration).
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or bundle.get("kind") not in ("svm", "rf"):
        raise ValueError(f"{path} is not a valid SVM/RF model file.")
    if bundle.get("feature_version") != FEATURE_VERSION:
        raise ValueError(f"{path} was trained with a different feature version. "
                         "Please retrain the model.")
    return bundle


def predict_proba_ml(bundle: dict, X: np.ndarray) -> np.ndarray:
    """Probability that each sample is stego."""
    return bundle["model"].predict_proba(X)[:, 1]
