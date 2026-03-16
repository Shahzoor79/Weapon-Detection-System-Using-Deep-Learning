"""
weapon_detection/utils/evaluation.py
Evaluation metrics, confusion matrix, and performance benchmarking.
"""

import cv2
import numpy as np
import json
import time
import logging
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class EvalMetrics:
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    map50: float = 0.0
    map50_95: float = 0.0
    per_class: Dict = field(default_factory=dict)

    def __str__(self):
        return (f"Precision={self.precision:.4f}  Recall={self.recall:.4f}  "
                f"F1={self.f1:.4f}  mAP50={self.map50:.4f}  mAP50-95={self.map50_95:.4f}")


def iou(box_a: Tuple, box_b: Tuple) -> float:
    """Compute IoU between two boxes (x1, y1, x2, y2)."""
    xa = max(box_a[0], box_b[0]); ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2]); yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ─────────────────────────────────────────────
# Confusion Matrix Builder
# ─────────────────────────────────────────────
class ConfusionMatrix:
    def __init__(self, num_classes: int, conf_thresh: float = 0.35, iou_thresh: float = 0.45):
        self.nc = num_classes
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.matrix = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int32)

    def process_batch(self, predictions: list, ground_truths: list):
        """
        predictions: list of dicts with keys: bbox (x1,y1,x2,y2), class_id, confidence
        ground_truths: list of dicts with keys: bbox, class_id
        """
        pred_filtered = [p for p in predictions if p["confidence"] >= self.conf_thresh]

        matched_gt = set()
        for pred in pred_filtered:
            best_iou = self.iou_thresh
            best_gt = None
            for gi, gt in enumerate(ground_truths):
                if gi in matched_gt:
                    continue
                ov = iou(pred["bbox"], gt["bbox"])
                if ov > best_iou:
                    best_iou = ov
                    best_gt = gi

            if best_gt is not None:
                self.matrix[pred["class_id"]][ground_truths[best_gt]["class_id"]] += 1
                matched_gt.add(best_gt)
            else:
                self.matrix[pred["class_id"]][self.nc] += 1   # False positive

        for gi, gt in enumerate(ground_truths):
            if gi not in matched_gt:
                self.matrix[self.nc][gt["class_id"]] += 1     # False negative

    def per_class_metrics(self, class_names: List[str]) -> Dict:
        metrics = {}
        for i, name in enumerate(class_names):
            tp = self.matrix[i][i]
            fp = self.matrix[i].sum() - tp
            fn = self.matrix[:, i].sum() - tp
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            metrics[name] = {"tp": int(tp), "fp": int(fp), "fn": int(fn),
                             "precision": round(precision, 4),
                             "recall": round(recall, 4), "f1": round(f1, 4)}
        return metrics

    def plot(self, class_names: List[str], save_path: str = "confusion_matrix.png"):
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            logger.warning("matplotlib / seaborn not installed — cannot plot confusion matrix")
            return

        labels = class_names + ["Background"]
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(self.matrix, annot=True, fmt="d", cmap="Reds",
                    xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Ground Truth")
        ax.set_ylabel("Predicted")
        ax.set_title("Weapon Detection — Confusion Matrix")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"Confusion matrix saved: {save_path}")


# ─────────────────────────────────────────────
# Benchmark (FPS & Latency)
# ─────────────────────────────────────────────
def benchmark_fps(detector, num_frames: int = 200, img_size: Tuple = (640, 640)) -> dict:
    """Measure real-world inference throughput."""
    dummy = np.random.randint(0, 255, (*img_size, 3), dtype=np.uint8)

    # Warmup
    for _ in range(5):
        detector.detect(dummy)

    times = []
    for _ in range(num_frames):
        t0 = time.perf_counter()
        detector.detect(dummy)
        times.append((time.perf_counter() - t0) * 1000)

    arr = np.array(times)
    results = {
        "frames":    num_frames,
        "mean_ms":   round(float(arr.mean()), 2),
        "std_ms":    round(float(arr.std()), 2),
        "min_ms":    round(float(arr.min()), 2),
        "max_ms":    round(float(arr.max()), 2),
        "p95_ms":    round(float(np.percentile(arr, 95)), 2),
        "fps":       round(1000 / arr.mean(), 1),
        "device":    detector.device,
    }

    logger.info("── Benchmark Results ────────────────")
    for k, v in results.items():
        logger.info(f"  {k:<12}: {v}")
    logger.info("─────────────────────────────────────")

    return results


# ─────────────────────────────────────────────
# JSON Report Generator
# ─────────────────────────────────────────────
def generate_report(detections_log: list, output_path: str = "detection_report.json"):
    from collections import Counter

    class_counts = Counter(d["class_name"] for d in detections_log)
    threat_counts = Counter(d["threat_level"] for d in detections_log)
    avg_conf = (sum(d["confidence"] for d in detections_log) / len(detections_log)
                if detections_log else 0.0)

    report = {
        "summary": {
            "total_detections": len(detections_log),
            "high_threat": threat_counts.get("high", 0),
            "medium_threat": threat_counts.get("medium", 0),
            "low_threat": threat_counts.get("low", 0),
            "avg_confidence": round(avg_conf, 4),
            "class_distribution": dict(class_counts),
        },
        "detections": detections_log,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Report saved: {output_path}")
    return report
