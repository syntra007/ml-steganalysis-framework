"""Command-line interface for the StegDetect steganalysis framework.

Run `python main.py --help` or `python main.py <command> --help`.
"""
import argparse
import csv
import platform
import sys
from datetime import datetime
from pathlib import Path

from . import __version__, config
from .utils import ImageLoadError, get_logger, setup_logging

BANNER = f"StegDetect v{__version__} - ML steganalysis for hidden payloads in images"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _resolve_sets(args):
    from .dataset import available_sets
    if getattr(args, "mixed", False):
        sets = available_sets()
        if not sets:
            raise FileNotFoundError("No stego sets found. Run 'make-stego' first.")
        return sets, "mixed"
    if args.method is None or args.payload is None:
        raise ValueError("Give --method and --payload, or use --mixed.")
    from .dataset import stego_set_name
    return [(args.method, args.payload)], stego_set_name(args.method, args.payload)


def _print_result(r: dict) -> None:
    print(f"File       : {r['file']}")
    print(f"SHA-256    : {r['sha256']}")
    print(f"Size       : {r['width']}x{r['height']}, {r['channels']} channel(s)")
    print(f"Model      : {r['model']} ({r['model_kind'].upper()})")
    meaning = "hidden data likely" if r["label"] == "STEGO" else "no hidden data detected"
    print(f"Result     : {r['label']}  ({meaning})")
    print(f"Confidence : {r['confidence'] * 100:.1f}%   (stego probability {r['prob_stego']:.4f})")
    if r["channels"] > 1:
        probs = ", ".join(f"{c}={p:.3f}" for c, p in zip("BGR", r["channel_probs"]))
        print(f"Channels   : {probs}")
    for w in r["warnings"]:
        print(f"Warning    : {w}")


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_info(args):
    from .dataset import available_sets
    from .utils import list_images
    print(BANNER)
    print(f"Python      : {platform.python_version()} ({sys.executable})")
    for mod in ("numpy", "cv2", "sklearn", "scipy", "pandas", "matplotlib", "torch"):
        try:
            m = __import__(mod)
            print(f"{mod:<12}: {getattr(m, '__version__', 'installed')}")
        except ImportError:
            print(f"{mod:<12}: NOT INSTALLED")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"GPU (CUDA)  : {torch.cuda.get_device_name(0)}")
        else:
            print("GPU (CUDA)  : not available - CNN will run on CPU (slow)")
    except ImportError:
        pass
    covers = len(list_images(config.COVER_DIR)) if config.COVER_DIR.is_dir() else 0
    print(f"\nProject     : {config.PROJECT_ROOT}")
    print(f"Cover images: {covers}")
    print(f"Splits      : {'yes' if config.SPLIT_FILE.exists() else 'no'}")
    sets = available_sets()
    print(f"Stego sets  : {', '.join(f'{m}_{p:g}' for m, p in sets) if sets else 'none'}")
    models = sorted(p.name for p in config.MODEL_DIR.glob("*") if p.suffix in (".pt", ".joblib")) \
        if config.MODEL_DIR.is_dir() else []
    print(f"Models      : {', '.join(models) if models else 'none'}")
    return 0


def cmd_prepare(args):
    from .dataset import clear_generated_data, create_splits, prepare_covers
    from .utils import list_images
    if config.COVER_DIR.is_dir() and list_images(config.COVER_DIR):
        if not args.force:
            print("Cover images already exist in data/cover. Use --force to rebuild "
                  "(this also deletes stego sets and cached features).")
            return 1
        clear_generated_data()
    n = prepare_covers(args.source, num=args.num, size=args.size)
    splits = create_splits()
    print(f"Prepared {n} cover images in {config.COVER_DIR}")
    print(f"Split: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    return 0


def cmd_make_stego(args):
    from .dataset import generate_stego_set, stego_set_complete, stego_set_name
    methods = config.METHODS if args.method == "all" else (args.method,)
    for method in methods:
        for payload in args.payload:
            if not 0 < payload <= 1:
                raise ValueError("Payload must be between 0 and 1 bits per pixel.")
            if stego_set_complete(method, payload) and not args.force:
                print(f"{stego_set_name(method, payload)} already exists - skipped (use --force)")
                continue
            generate_stego_set(method, payload)
    return 0


def cmd_features(args):
    from .dataset import available_sets, stego_set_name
    from .features import cached_folder_features
    cached_folder_features(config.COVER_DIR, "cover")
    for m, p in available_sets():
        name = stego_set_name(m, p)
        cached_folder_features(config.STEGO_DIR / name, name)
    print(f"Features cached in {config.FEATURE_DIR}")
    return 0


def cmd_train(args):
    from .experiment import train_one
    sets, tag = _resolve_sets(args)
    kinds = config.MODEL_KINDS if args.model == "all" else (args.model,)
    if args.output and len(kinds) > 1:
        raise ValueError("--output can only be used when training a single model.")
    print(f"Training on: {', '.join(f'{m}_{p:g}' for m, p in sets)}")
    for kind in kinds:
        train_one(kind, sets, tag, epochs=args.epochs, batch_pairs=args.batch_pairs,
                  lr=args.lr, init_from=args.init_from, device_choice=args.device,
                  amp=args.amp, out=args.output)
    return 0


def cmd_evaluate(args):
    from .dataset import get_pairs
    from .evaluate import evaluate_model
    sets, tag = _resolve_sets(args)
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    pairs = get_pairs(args.split, sets)
    evaluate_model(model_path, pairs, f"{model_path.stem}_on_{tag}_{args.split}", args.device)
    return 0


def cmd_experiment(args):
    from .experiment import run_experiment
    run_experiment(models=args.models, methods=args.methods, payloads=args.payloads,
                   epochs=args.epochs, batch_pairs=args.batch_pairs, retrain=args.retrain,
                   device_choice=args.device, amp=args.amp)
    return 0


def cmd_predict(args):
    from .detector import Detector
    det = Detector(args.model, args.device, args.threshold)
    _print_result(det.predict_file(args.image))
    return 0


def cmd_scan(args):
    from .detector import Detector
    from .utils import list_images
    folder = Path(args.folder)
    files = list_images(folder, recursive=args.recursive)
    if not files:
        print(f"No supported images found in {folder}")
        return 1
    det = Detector(args.model, args.device, args.threshold)
    report = Path(args.report) if args.report else \
        config.REPORT_DIR / f"scan_{datetime.now():%Y%m%d_%H%M%S}.csv"
    report.parent.mkdir(parents=True, exist_ok=True)

    log = get_logger()
    log.info("SCAN start folder=%s files=%d model=%s", folder, len(files), det.model_path.name)
    counts = {"STEGO": 0, "CLEAN": 0, "ERROR": 0}
    fields = ["file", "sha256", "result", "confidence", "prob_stego", "width", "height",
              "model", "timestamp", "note"]
    print(f"Scanning {len(files)} image(s) with {det.model_path.name} ...\n")
    print(f"{'RESULT':<7} {'CONF':>6}  FILE")
    with open(report, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for path in files:
            try:
                r = det.predict_file(path)
                counts[r["label"]] += 1
                writer.writerow({"file": r["file"], "sha256": r["sha256"], "result": r["label"],
                                 "confidence": f"{r['confidence']:.4f}",
                                 "prob_stego": f"{r['prob_stego']:.4f}",
                                 "width": r["width"], "height": r["height"],
                                 "model": r["model"], "timestamp": r["timestamp"],
                                 "note": " ".join(r["warnings"])})
                print(f"{r['label']:<7} {r['confidence'] * 100:5.1f}%  {path.name}")
            except (ImageLoadError, ValueError) as exc:
                counts["ERROR"] += 1
                log.error("SCAN error file=%s: %s", path, exc, extra={"console": False})
                writer.writerow({"file": str(path), "result": "ERROR", "note": str(exc),
                                 "timestamp": datetime.now().isoformat(timespec="seconds")})
                print(f"{'ERROR':<7} {'':>6}  {path.name}  ({exc})")
    print(f"\nSummary: {counts['STEGO']} stego, {counts['CLEAN']} clean, {counts['ERROR']} error(s)")
    print(f"Report saved to {report}")
    log.info("SCAN done %s report=%s", counts, report)
    return 0


def cmd_embed(args):
    from .stego import capacity_bytes, embed_message
    from .utils import load_image, save_image
    out = Path(args.output)
    if out.suffix.lower() not in config.LOSSLESS_OUTPUT_EXTS:
        raise ValueError("Output must be a lossless format (.png or .bmp); "
                         "JPEG compression would destroy the hidden message.")
    if args.message_file:
        message = Path(args.message_file).read_text(encoding="utf-8")
    elif args.message is not None:
        message = args.message
    else:
        raise ValueError("Give --message or --message-file.")
    cover = load_image(args.image)
    stego = embed_message(cover, message, args.key, args.method)
    save_image(out, stego)
    n_bytes = len(message.encode("utf-8"))
    print(f"Hidden {n_bytes} bytes in {out} using {args.method.upper()} "
          f"(capacity {capacity_bytes(cover)} bytes, "
          f"payload {(n_bytes + 8) * 8 / cover.size:.4f} bpp)")
    get_logger().info("EMBED input=%s output=%s method=%s bytes=%d",
                      args.image, out, args.method, n_bytes)
    return 0


def cmd_extract(args):
    from .stego import extract_message
    from .utils import load_image
    message = extract_message(load_image(args.image), args.key)
    print("Hidden message found:")
    print(message)
    get_logger().info("EXTRACT image=%s bytes=%d", args.image, len(message.encode("utf-8")))
    return 0


# --------------------------------------------------------------------------- #
# Argument parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python main.py", description=BANNER,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Typical workflow:\n"
               "  python main.py prepare --source <BOSSbase folder>\n"
               "  python main.py make-stego\n"
               "  python main.py experiment\n"
               "  python main.py train --model cnn --mixed\n"
               "  python main.py predict --image suspect.png\n"
               "  python main.py scan --folder evidence/")
    p.add_argument("-v", "--verbose", action="store_true", help="show detailed log messages")
    p.add_argument("--version", action="version", version=f"StegDetect {__version__}")
    sub = p.add_subparsers(dest="command", metavar="<command>")

    def add_device(sp):
        sp.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="device for the CNN (default: auto = GPU if available)")

    def add_sets(sp):
        sp.add_argument("--method", choices=config.METHODS, help="embedding method of the dataset")
        sp.add_argument("--payload", type=float, help="payload in bits per pixel, e.g. 0.4")
        sp.add_argument("--mixed", action="store_true",
                        help="use all available stego sets together (general model)")

    sp = sub.add_parser("info", help="show environment, dataset and model status")
    sp.set_defaults(func=cmd_info)

    sp = sub.add_parser("prepare", help="create 256x256 grayscale cover images + train/val/test split")
    sp.add_argument("--source", required=True, help="folder with source images (e.g. BOSSbase)")
    sp.add_argument("--num", type=int, default=config.DEFAULT_NUM_IMAGES,
                    help=f"number of images to use (default {config.DEFAULT_NUM_IMAGES}, 0 = all)")
    sp.add_argument("--size", type=int, default=config.IMAGE_SIZE, help="output size in pixels")
    sp.add_argument("--force", action="store_true", help="rebuild even if data already exists")
    sp.set_defaults(func=cmd_prepare)

    sp = sub.add_parser("make-stego", help="create stego datasets from the cover images")
    sp.add_argument("--method", choices=list(config.METHODS) + ["all"], default="all")
    sp.add_argument("--payload", type=float, nargs="+", default=list(config.PAYLOADS),
                    help="one or more payloads in bpp (default: 0.1 0.2 0.4)")
    sp.add_argument("--force", action="store_true", help="regenerate existing sets")
    sp.set_defaults(func=cmd_make_stego)

    sp = sub.add_parser("features", help="pre-compute and cache hand-crafted features")
    sp.set_defaults(func=cmd_features)

    sp = sub.add_parser("train", help="train SVM, Random Forest and/or CNN")
    sp.add_argument("--model", choices=list(config.MODEL_KINDS) + ["all"], required=True)
    add_sets(sp)
    sp.add_argument("--epochs", type=int, default=30, help="CNN epochs (default 30)")
    sp.add_argument("--batch-pairs", type=int, default=16,
                    help="CNN batch size in cover/stego pairs (default 16 = 32 images)")
    sp.add_argument("--lr", type=float, default=1e-3, help="CNN learning rate")
    sp.add_argument("--init-from", help="start CNN from an existing .pt model (curriculum)")
    sp.add_argument("--amp", action="store_true", help="mixed precision on GPU (faster, optional)")
    sp.add_argument("--output", help="output model file (single model only)")
    add_device(sp)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("evaluate", help="evaluate a model on the test split")
    sp.add_argument("--model", required=True, help="model file (.joblib or .pt)")
    add_sets(sp)
    sp.add_argument("--split", choices=["train", "val", "test"], default="test")
    add_device(sp)
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser("experiment", help="train + evaluate all models on all datasets, make charts")
    sp.add_argument("--models", nargs="+", choices=config.MODEL_KINDS, default=list(config.MODEL_KINDS))
    sp.add_argument("--methods", nargs="+", choices=config.METHODS, default=list(config.METHODS))
    sp.add_argument("--payloads", nargs="+", type=float, default=list(config.PAYLOADS))
    sp.add_argument("--epochs", type=int, default=30)
    sp.add_argument("--batch-pairs", type=int, default=16)
    sp.add_argument("--retrain", action="store_true", help="retrain models that already exist")
    sp.add_argument("--amp", action="store_true")
    add_device(sp)
    sp.set_defaults(func=cmd_experiment)

    sp = sub.add_parser("predict", help="check one image for hidden data")
    sp.add_argument("--image", required=True, help="image file to analyse")
    sp.add_argument("--model", help="model file (default: best model in models/)")
    sp.add_argument("--threshold", type=float, default=0.5, help="stego decision threshold")
    add_device(sp)
    sp.set_defaults(func=cmd_predict)

    sp = sub.add_parser("scan", help="check every image in a folder and write a CSV report")
    sp.add_argument("--folder", required=True)
    sp.add_argument("--model", help="model file (default: best model in models/)")
    sp.add_argument("--recursive", action="store_true", help="include sub-folders")
    sp.add_argument("--report", help="CSV report path (default: reports/scan_<time>.csv)")
    sp.add_argument("--threshold", type=float, default=0.5)
    add_device(sp)
    sp.set_defaults(func=cmd_scan)

    sp = sub.add_parser("embed", help="hide a text message in an image (demo / test data)")
    sp.add_argument("--image", required=True, help="cover image")
    sp.add_argument("--output", required=True, help="output stego image (.png or .bmp)")
    sp.add_argument("--message", help="text to hide")
    sp.add_argument("--message-file", help="text file to hide")
    sp.add_argument("--key", required=True, help="password that decides pixel positions")
    sp.add_argument("--method", choices=config.METHODS, default="lsb")
    sp.set_defaults(func=cmd_embed)

    sp = sub.add_parser("extract", help="recover a message hidden with 'embed'")
    sp.add_argument("--image", required=True)
    sp.add_argument("--key", required=True)
    sp.set_defaults(func=cmd_extract)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    log = setup_logging(args.verbose)
    log.info("COMMAND %s", " ".join(sys.argv[1:] if argv is None else argv))
    try:
        return args.func(args)
    except (ImageLoadError, FileNotFoundError, ValueError, RuntimeError) as exc:
        log.error("%s failed: %s", args.command, exc, extra={"console": False})
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled by user.", file=sys.stderr)
        return 130
