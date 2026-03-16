"""
weapon_detection/src/train.py
Train a YOLOv8 model on the weapon detection dataset.

Usage:
    python src/train.py --config configs/train_config.yaml
    python src/train.py --epochs 50 --batch 8 --device cpu
"""

import argparse
import yaml
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def train(args):
    from ultralytics import YOLO

    # Load config
    cfg = {}
    if args.config and Path(args.config).exists():
        cfg = load_config(args.config)
        logger.info(f"Loaded config: {args.config}")

    # Override with CLI args
    model_arch  = args.model  or cfg.get("model", {}).get("architecture", "yolov8n.pt")
    epochs      = args.epochs or cfg.get("training", {}).get("epochs", 100)
    batch       = args.batch  or cfg.get("training", {}).get("batch_size", 16)
    imgsz       = args.imgsz  or cfg.get("training", {}).get("imgsz", 640)
    device      = args.device or cfg.get("training", {}).get("device", "0")
    workers     = cfg.get("training", {}).get("workers", 8)
    patience    = cfg.get("training", {}).get("patience", 25)
    lr0         = cfg.get("optimizer", {}).get("lr0", 0.001)
    amp         = cfg.get("training", {}).get("amp", True)
    project     = cfg.get("output", {}).get("project", "./runs/train")
    name        = cfg.get("output", {}).get("name", "weapon_detector")

    dataset_yaml = args.data or "configs/dataset.yaml"

    logger.info("=" * 60)
    logger.info("  WEAPON DETECTION — TRAINING")
    logger.info("=" * 60)
    logger.info(f"  Model      : {model_arch}")
    logger.info(f"  Dataset    : {dataset_yaml}")
    logger.info(f"  Epochs     : {epochs}")
    logger.info(f"  Batch size : {batch}")
    logger.info(f"  Image size : {imgsz}x{imgsz}")
    logger.info(f"  Device     : {device}")
    logger.info(f"  Output     : {project}/{name}")
    logger.info("=" * 60)

    # Initialize model
    model = YOLO(model_arch)

    # Start training
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        workers=workers,
        patience=patience,
        lr0=lr0,
        amp=amp,
        project=project,
        name=name,
        plots=True,
        verbose=True,
        save=True,
        save_period=10,
        val=True,
        exist_ok=True,
    )

    best_weights = Path(project) / name / "weights" / "best.pt"
    logger.info(f"\nTraining complete! Best weights saved to: {best_weights}")
    logger.info(f"  mAP50   : {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
    logger.info(f"  mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")

    return str(best_weights)


def validate(args):
    from ultralytics import YOLO

    model = YOLO(args.weights)
    logger.info(f"Validating model: {args.weights}")

    metrics = model.val(
        data=args.data or "configs/dataset.yaml",
        imgsz=args.imgsz or 640,
        batch=args.batch or 16,
        conf=0.001,
        iou=0.6,
        device=args.device or "0",
        plots=True,
        verbose=True,
    )

    logger.info("\n── Validation Results ──────────────────")
    logger.info(f"  mAP50      : {metrics.box.map50:.4f}")
    logger.info(f"  mAP50-95   : {metrics.box.map:.4f}")
    logger.info(f"  Precision  : {metrics.box.mp:.4f}")
    logger.info(f"  Recall     : {metrics.box.mr:.4f}")
    logger.info("─────────────────────────────────────────")


def export_model(args):
    from ultralytics import YOLO

    model = YOLO(args.weights)
    fmt = args.export_format or "onnx"
    logger.info(f"Exporting model to {fmt.upper()} format...")

    path = model.export(
        format=fmt,
        imgsz=args.imgsz or 640,
        optimize=True,
        half=(fmt in ["tflite", "coreml"]),
    )
    logger.info(f"Exported to: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Weapon Detection — Train / Validate / Export")
    sub = parser.add_subparsers(dest="command")

    # ── train ──
    t = sub.add_parser("train", help="Train the model")
    t.add_argument("--config",  default="configs/train_config.yaml")
    t.add_argument("--data",    default="configs/dataset.yaml")
    t.add_argument("--model",   default=None)
    t.add_argument("--epochs",  type=int, default=None)
    t.add_argument("--batch",   type=int, default=None)
    t.add_argument("--imgsz",   type=int, default=None)
    t.add_argument("--device",  default=None)

    # ── val ──
    v = sub.add_parser("val", help="Validate a trained model")
    v.add_argument("--weights", required=True)
    v.add_argument("--data",    default="configs/dataset.yaml")
    v.add_argument("--imgsz",   type=int, default=640)
    v.add_argument("--batch",   type=int, default=16)
    v.add_argument("--device",  default="0")

    # ── export ──
    e = sub.add_parser("export", help="Export model to ONNX / TFLite etc.")
    e.add_argument("--weights",        required=True)
    e.add_argument("--export-format",  default="onnx")
    e.add_argument("--imgsz",          type=int, default=640)

    args = parser.parse_args()

    if args.command == "train":
        train(args)
    elif args.command == "val":
        validate(args)
    elif args.command == "export":
        export_model(args)
    else:
        parser.print_help()
