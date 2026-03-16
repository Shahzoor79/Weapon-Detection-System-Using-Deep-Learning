"""
weapon_detection/src/detector.py
Core YOLOv8-based weapon detection engine.
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import time
import logging

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Detection result dataclass
# ─────────────────────────────────────────────
@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]   # x1, y1, x2, y2
    threat_level: str                  # 'high' | 'medium' | 'low'
    center: Tuple[int, int] = field(init=False)

    # Threat level color map (BGR)
    COLOR_MAP = {
        "high":   (60,  75,  226),   # Red
        "medium": (39, 159, 239),    # Amber
        "low":    (50, 153,  99),    # Green
    }

    def __post_init__(self):
        x1, y1, x2, y2 = self.bbox
        self.center = ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def color(self):
        return self.COLOR_MAP[self.threat_level]

    @property
    def area(self):
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)

    def to_dict(self):
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": list(self.bbox),
            "threat_level": self.threat_level,
            "center": list(self.center),
        }


# ─────────────────────────────────────────────
# Weapon Detector
# ─────────────────────────────────────────────
class WeaponDetector:
    """
    YOLOv8-based weapon detection system.

    Usage:
        detector = WeaponDetector(model_path="runs/train/weapon_detector/weights/best.pt")
        detections, annotated_frame = detector.detect(frame)
    """

    CLASS_NAMES = {
        0: "Handgun",
        1: "Rifle",
        2: "Knife",
        3: "Shotgun",
        4: "Baseball Bat",
        5: "Safe Object",
    }

    THREAT_LEVELS = {
        0: "high",    # Handgun
        1: "high",    # Rifle
        2: "medium",  # Knife
        3: "high",    # Shotgun
        4: "medium",  # Baseball Bat
        5: "low",     # Safe Object
    }

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        device: Optional[str] = None,
        imgsz: int = 640,
    ):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz

        # Auto-select device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"Loading model from: {model_path} on {self.device}")
        self._load_model(model_path)

        self.inference_times: List[float] = []

    def _load_model(self, model_path: str):
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.model.to(self.device)
            logger.info("Model loaded successfully.")
        except ImportError:
            raise ImportError("Run: pip install ultralytics")
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")

    # ── Core detection ────────────────────────
    def detect(self, frame: np.ndarray) -> Tuple[List[Detection], np.ndarray]:
        """
        Run inference on a single BGR frame.

        Returns:
            detections: List of Detection objects
            annotated: Annotated copy of the frame
        """
        start = time.perf_counter()

        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        elapsed = (time.perf_counter() - start) * 1000
        self.inference_times.append(elapsed)

        detections = self._parse_results(results, frame.shape)
        annotated = self.draw_detections(frame.copy(), detections)

        return detections, annotated

    def _parse_results(self, results, shape) -> List[Detection]:
        detections = []
        h, w = shape[:2]

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Clamp to frame bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                detections.append(Detection(
                    class_id=cls_id,
                    class_name=self.CLASS_NAMES.get(cls_id, f"Class-{cls_id}"),
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    threat_level=self.THREAT_LEVELS.get(cls_id, "low"),
                ))

        return detections

    # ── Annotation ───────────────────────────
    def draw_detections(self, frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = det.color
            lw = max(2, int((x2 - x1 + y2 - y1) * 0.003))

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, lw)

            # Corner accents
            cl = min(20, (x2 - x1) // 4)
            for cx, cy in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
                dx = 1 if cx == x1 else -1
                dy = 1 if cy == y1 else -1
                cv2.line(frame, (cx, cy), (cx + dx * cl, cy), color, lw + 1)
                cv2.line(frame, (cx, cy), (cx, cy + dy * cl), color, lw + 1)

            # Label background
            label = f"{det.class_name}  {det.confidence:.0%}"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1 - 1, y1 - th - baseline - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

            # Threat badge
            badge = f"THREAT: {det.threat_level.upper()}"
            cv2.putText(frame, badge, (x1 + 4, y2 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

        # Overlay stats bar
        self._draw_hud(frame, detections)
        return frame

    def _draw_hud(self, frame: np.ndarray, detections: List[Detection]):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 30), (10, 10, 15), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        high = sum(1 for d in detections if d.threat_level == "high")
        ts = time.strftime("%H:%M:%S")
        inf_ms = self.avg_inference_ms

        cv2.putText(frame, f"WEAPON DETECTION SYSTEM  |  Detections: {len(detections)}  "
                    f"|  High: {high}  |  Inference: {inf_ms:.1f}ms  |  {ts}",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 220, 150), 1, cv2.LINE_AA)

    # ── Utilities ────────────────────────────
    @property
    def avg_inference_ms(self) -> float:
        if not self.inference_times:
            return 0.0
        return sum(self.inference_times[-30:]) / len(self.inference_times[-30:])

    def get_threat_summary(self, detections: List[Detection]) -> dict:
        return {
            "total": len(detections),
            "high": sum(1 for d in detections if d.threat_level == "high"),
            "medium": sum(1 for d in detections if d.threat_level == "medium"),
            "low": sum(1 for d in detections if d.threat_level == "low"),
            "classes": [d.class_name for d in detections],
            "max_confidence": max((d.confidence for d in detections), default=0.0),
        }
