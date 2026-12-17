"""CNN detector (SRMNet), designed to fit a 4 GB GPU such as the GTX 1650.

Design choices taken from the steganalysis literature:
* Fixed high-pass "SRM" filters in the first layer (Qian et al., 2016;
  Fridrich and Kodovsky, 2012). The image content is suppressed and only the
  noise residual, where hidden data lives, is passed on.
* Truncation (TLU) of residuals to [-3, 3] (Ye, Ni and Yi, 2017).
* Absolute-value layer + tanh in the first block (Xu, Wu and Shi, 2016).
* Batch normalisation, average pooling, global average pooling (so any image
  size can be analysed), dropout-free small head to limit over-fitting.
* "Pair constraint" training: each mini-batch contains a cover AND its stego
  version, which is known to help steganalysis CNNs converge.
* Payload curriculum: a model trained on a high payload can be used to start
  training on a lower payload (--init-from).
"""
import math
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .dataset import load_pair_arrays
from .utils import get_logger, set_seed

ARCH = "SRMNet-v1"


def _pad5(k) -> np.ndarray:
    k = np.asarray(k, dtype=np.float32)
    out = np.zeros((5, 5), dtype=np.float32)
    o = (5 - k.shape[0]) // 2
    out[o:o + k.shape[0], o:o + k.shape[1]] = k
    return out


def hpf_kernels() -> np.ndarray:
    """20 fixed high-pass filters (subset of the SRM filter bank)."""
    first = np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]])
    first_diag = np.array([[0, 0, 0], [0, -1, 0], [0, 0, 1]])
    second = np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]]) / 2.0
    second_diag = np.array([[1, 0, 0], [0, -2, 0], [0, 0, 1]]) / 2.0
    third = np.zeros((5, 5))
    third[2, 1:] = [1, -3, 3, -1]
    third /= 3.0
    square3 = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]]) / 4.0
    edge3 = np.array([[-1, 2, -1], [2, -4, 2], [0, 0, 0]]) / 4.0
    kv = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                   [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]]) / 12.0

    ks = []
    ks += [_pad5(np.rot90(first, r)) for r in range(4)]        # 4
    ks += [_pad5(np.rot90(first_diag, r)) for r in range(4)]   # 4
    ks += [_pad5(second), _pad5(second.T)]                     # 2
    ks += [_pad5(second_diag), _pad5(np.fliplr(second_diag))]  # 2
    ks += [_pad5(third), _pad5(third.T)]                       # 2
    ks += [_pad5(square3), _pad5(kv)]                          # 2
    ks += [_pad5(np.rot90(edge3, r)) for r in range(4)]        # 4
    return np.stack(ks).astype(np.float32)                     # (20, 5, 5)


class SRMNet(nn.Module):
    def __init__(self, tlu: float = 3.0):
        super().__init__()
        k = torch.from_numpy(hpf_kernels()).unsqueeze(1)       # (20, 1, 5, 5)
        self.register_buffer("hpf_weight", k)
        self.tlu = tlu
        n = k.shape[0]
        self.conv1 = nn.Conv2d(n, 32, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 128, 3, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(128)
        self.conv5 = nn.Conv2d(128, 256, 1, bias=False)
        self.bn5 = nn.BatchNorm2d(256)
        self.pool = nn.AvgPool2d(5, stride=2, padding=2)
        self.fc = nn.Linear(256, 2)

    def forward(self, x):
        # x: (B, 1, H, W) raw pixel values 0..255 (the HPF removes the mean)
        x = F.conv2d(x, self.hpf_weight, padding=2)
        x = torch.clamp(x, -self.tlu, self.tlu)
        x = self.pool(torch.tanh(self.bn1(torch.abs(self.conv1(x)))))
        x = self.pool(torch.tanh(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = F.relu(self.bn5(self.conv5(x)))
        x = torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)
        return self.fc(x)


# --------------------------------------------------------------------------- #
# Save / load
# --------------------------------------------------------------------------- #
def save_checkpoint(path, model, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(meta)
    data["kind"] = "cnn"
    data["arch"] = ARCH
    data["state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(data, path)


def load_checkpoint(path, device="cpu") -> dict:
    # weights_only=True refuses to execute code hidden in a model file
    # (no unsafe fallback: PyTorch >= 1.13 is required)
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("kind") != "cnn":
        raise ValueError(f"{path} is not a valid CNN model file.")
    if ckpt.get("arch") != ARCH:
        raise ValueError(f"{path} uses architecture {ckpt.get('arch')}, expected {ARCH}.")
    return ckpt


def load_model(path, device) -> tuple:
    ckpt = load_checkpoint(path, device)
    model = SRMNet().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _augment(c: np.ndarray, s: np.ndarray, rng: np.random.Generator):
    """Same random rotation/flip for covers and stegos (safe for steganalysis:
    no interpolation, so the hidden signal is not destroyed)."""
    k = int(rng.integers(4))
    c = np.rot90(c, k, axes=(1, 2))
    s = np.rot90(s, k, axes=(1, 2))
    if rng.random() < 0.5:
        c = c[:, :, ::-1]
        s = s[:, :, ::-1]
    return c, s


def _to_tensor(batch: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)[:, None]).to(device)


@torch.no_grad()
def predict_arrays(model, images: np.ndarray, device, batch_size: int = 32) -> np.ndarray:
    """Stego probability for a stack of equally sized images (N, H, W)."""
    model.eval()
    probs = []
    for i in range(0, len(images), batch_size):
        out = model(_to_tensor(images[i:i + batch_size], device))
        probs.append(F.softmax(out, dim=1)[:, 1].float().cpu().numpy())
    return np.concatenate(probs) if probs else np.zeros(0)


def _evaluate_loss(model, covers, stegos, device, batch_pairs):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for i in range(0, len(covers), batch_pairs):
            c, s = covers[i:i + batch_pairs], stegos[i:i + batch_pairs]
            x = _to_tensor(np.concatenate([c, s]), device)
            y = torch.cat([torch.zeros(len(c)), torch.ones(len(s))]).long().to(device)
            out = model(x)
            total_loss += float(loss_fn(out, y))
            correct += int((out.argmax(1) == y).sum())
            n += len(y)
    return total_loss / n, correct / n


def train_cnn(train_pairs, val_pairs, out_path, epochs: int = 30, batch_pairs: int = 16,
              lr: float = 1e-3, patience: int = 8, init_from=None, device=None,
              amp: bool = False, trained_on=None, seed: int = config.SEED) -> dict:
    log = get_logger()
    set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[CNN] device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    if device.type == "cpu":
        print("[CNN] WARNING: training on CPU is slow. Install the CUDA build of PyTorch.")

    tr_c, tr_s = load_pair_arrays(train_pairs, "Loading train images")
    va_c, va_s = load_pair_arrays(val_pairs, "Loading val images")

    model = SRMNet().to(device)
    if init_from:
        model.load_state_dict(load_checkpoint(init_from, device)["state_dict"])
        print(f"[CNN] initialised from {init_from} (payload curriculum)")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    use_amp = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)

    best_loss, best_acc, bad_epochs = math.inf, 0.0, 0
    history = []
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_c))
        run_loss, run_correct, run_n = 0.0, 0, 0
        t0 = time.time()
        for i in range(0, len(order), batch_pairs):
            idx = order[i:i + batch_pairs]
            c, s = _augment(tr_c[idx], tr_s[idx], rng)
            x = _to_tensor(np.concatenate([c, s]), device)
            y = torch.cat([torch.zeros(len(idx)), torch.ones(len(idx))]).long().to(device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(x)
                loss = loss_fn(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            run_loss += float(loss) * len(y)
            run_correct += int((out.argmax(1) == y).sum())
            run_n += len(y)

        val_loss, val_acc = _evaluate_loss(model, va_c, va_s, device, batch_pairs)
        sched.step(val_loss)
        train_loss, train_acc = run_loss / run_n, run_correct / run_n
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})
        print(f"[CNN] epoch {epoch:3d}/{epochs}  train loss {train_loss:.4f} acc {train_acc:.4f}"
              f" | val loss {val_loss:.4f} acc {val_acc:.4f}  ({time.time() - t0:.0f}s)")
        log.info("cnn epoch=%d train_loss=%.4f train_acc=%.4f val_loss=%.4f val_acc=%.4f",
                 epoch, train_loss, train_acc, val_loss, val_acc)

        if val_loss < best_loss - 1e-4:
            best_loss, best_acc, bad_epochs = val_loss, val_acc, 0
            save_checkpoint(out_path, model, {
                "val_accuracy": float(val_acc), "val_loss": float(val_loss),
                "epoch": epoch, "trained_on": list(trained_on or []),
                "train_seconds": float(time.time() - start), "history": history,
                "created": datetime.now().isoformat(timespec="seconds"),
            })
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[CNN] early stopping (no improvement for {patience} epochs)")
                break

    seconds = time.time() - start
    # store final timing/history in the best checkpoint
    ckpt = load_checkpoint(out_path, "cpu")
    ckpt["train_seconds"] = float(seconds)
    ckpt["history"] = history
    torch.save(ckpt, out_path)
    print(f"[CNN] best validation accuracy {best_acc:.4f}; saved to {out_path} "
          f"(training time {seconds / 60:.1f} min)")
    return {"val_accuracy": best_acc, "train_seconds": seconds, "history": history}


# --------------------------------------------------------------------------- #
# Prediction on a single image of any size
# --------------------------------------------------------------------------- #
@torch.no_grad()
def prob_stego_image(model, img: np.ndarray, device, tile: int = 256,
                     max_pixels: int = 1024 * 1024, max_tiles: int = 64) -> float:
    """Stego probability for one grayscale image. Large images are split into
    256x256 tiles (never resized, because resizing would destroy hidden data)."""
    h, w = img.shape
    if h * w <= max_pixels:
        return float(predict_arrays(model, img[None], device)[0])
    tiles = [img[y:y + tile, x:x + tile]
             for y in range(0, h - tile + 1, tile)
             for x in range(0, w - tile + 1, tile)]
    if not tiles:          # very long, thin image: analyse it whole
        return float(predict_arrays(model, img[None], device)[0])
    if len(tiles) > max_tiles:
        pick = np.linspace(0, len(tiles) - 1, max_tiles).round().astype(int)
        tiles = [tiles[i] for i in pick]
    return float(np.mean(predict_arrays(model, np.stack(tiles), device, batch_size=16)))
