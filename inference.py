"""
weapon_detection/src/inference.py
Run weapon detection on webcam, video file, or image directory.

Usage:
    python src/inference.py --source 0                        # Webcam
    python src/inference.py --source video.mp4                # Video file
    python src/inference.py --source images/                  # Image folder
    python src/inference.py --source image.jpg --save         # Single image
"""

import cv2
import argparse
import json
import time
import logging
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.detector import WeaponDetector

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def run_webcam(detector: WeaponDetector, source: int = 0, save: bool = False):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera source: {source}")

    logger.info(f"Starting webcam feed (source={source}). Press Q to quit.")
    writer = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections, annotated = detector.detect(frame)

        if save and writer is None:
            h, w = annotated.shape[:2]
            writer = cv2.VideoWriter("output_webcam.mp4",
                                     cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))

        if writer:
            writer.write(annotated)

        # Print alerts
        for det in detections:
            if det.threat_level == "high":
                logger.warning(f"HIGH THREAT: {det.class_name} at {det.center} "
                                f"conf={det.confidence:.2%}")

        cv2.imshow("Weapon Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
        logger.info("Saved: output_webcam.mp4")
    cv2.destroyAllWindows()


def run_video(detector: WeaponDetector, video_path: str, save: bool = False):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_src = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    logger.info(f"Processing: {video_path}  ({total_frames} frames @ {fps_src:.1f} fps)")

    writer = None
    if save:
        out_path = Path(video_path).stem + "_detected.mp4"
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h))

    frame_idx = 0
    all_detections = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        detections, annotated = detector.detect(frame)

        for det in detections:
            entry = det.to_dict()
            entry["frame"] = frame_idx
            all_detections.append(entry)

        if writer:
            writer.write(annotated)

        cv2.imshow("Weapon Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        if frame_idx % 30 == 0:
            pct = frame_idx / total_frames * 100
            logger.info(f"  Progress: {pct:.1f}%  |  Inference: {detector.avg_inference_ms:.1f}ms")

    cap.release()
    if writer:
        writer.release()
        logger.info(f"Saved annotated video: {out_path}")

    # Save JSON report
    report_path = Path(video_path).stem + "_report.json"
    with open(report_path, "w") as f:
        json.dump({"source": video_path, "total_frames": frame_idx,
                   "detections": all_detections}, f, indent=2)
    logger.info(f"Saved detection report: {report_path}")
    cv2.destroyAllWindows()


def run_images(detector: WeaponDetector, folder: str, save: bool = False):
    folder_p = Path(folder)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [p for p in sorted(folder_p.iterdir()) if p.suffix.lower() in exts]

    if not images:
        logger.error(f"No images found in: {folder}")
        return

    out_dir = folder_p / "detected"
    if save:
        out_dir.mkdir(exist_ok=True)

    logger.info(f"Processing {len(images)} images from: {folder}")

    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        detections, annotated = detector.detect(frame)
        summary = detector.get_threat_summary(detections)

        logger.info(f"  {img_path.name}: {summary}")

        if save:
            cv2.imwrite(str(out_dir / img_path.name), annotated)

        cv2.imshow("Weapon Detection", annotated)
        key = cv2.waitKey(0)
        if key & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()
    if save:
        logger.info(f"Annotated images saved to: {out_dir}")


def run_single_image(detector: WeaponDetector, img_path: str, save: bool = False):
    import numpy as np
    frame = cv2.imread(img_path)
    if frame is None:
        raise ValueError(f"Cannot read image: {img_path}")

    detections, annotated = detector.detect(frame)
    summary = detector.get_threat_summary(detections)

    logger.info(f"File     : {img_path}")
    logger.info(f"Detections: {summary}")

    if save:
        out = Path(img_path).stem + "_detected.jpg"
        cv2.imwrite(out, annotated)
        logger.info(f"Saved: {out}")

    cv2.imshow("Weapon Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return detections


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Weapon Detection Inference")
    parser.add_argument("--weights", default="runs/train/weapon_detector/weights/best.pt")
    parser.add_argument("--source",  required=True,
                        help="0/1 for webcam, path to video, image, or image folder")
    parser.add_argument("--conf",    type=float, default=0.35)
    parser.add_argument("--iou",     type=float, default=0.45)
    parser.add_argument("--imgsz",   type=int,   default=640)
    parser.add_argument("--device",  default=None)
    parser.add_argument("--save",    action="store_true", help="Save output")
    args = parser.parse_args()

    detector = WeaponDetector(
        model_path=args.weights,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        imgsz=args.imgsz,
        device=args.device,
    )

    src = args.source
    if src.isdigit():
        run_webcam(detector, int(src), args.save)
    elif Path(src).is_dir():
        run_images(detector, src, args.save)
    elif Path(src).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        run_video(detector, src, args.save)
    else:
        run_single_image(detector, src, args.save)
