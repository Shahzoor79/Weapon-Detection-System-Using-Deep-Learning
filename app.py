"""
weapon_detection/src/app.py
Flask + SocketIO web application for live weapon detection dashboard.

Usage:
    python src/app.py
    Open: http://localhost:5000
"""

import cv2
import base64
import threading
import time
import logging
from pathlib import Path
from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.detector import WeaponDetector

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder="../templates", static_folder="../static")
app.config["SECRET_KEY"] = "weapon-detection-secret"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")

# ── Global state ─────────────────────────────────────────────────────────────
detector: WeaponDetector = None
stream_thread: threading.Thread = None
stream_active = False
camera_source = 0

stats = {
    "total_detections": 0,
    "high_threat": 0,
    "medium_threat": 0,
    "frames_processed": 0,
    "avg_inference_ms": 0.0,
    "detection_log": [],        # last 50 detections
}


def init_detector(model_path: str = None):
    global detector
    model = model_path or "yolov8n.pt"
    logger.info(f"Initialising detector with model: {model}")
    detector = WeaponDetector(model_path=model, conf_threshold=0.35, iou_threshold=0.45)


# ── Streaming thread ─────────────────────────────────────────────────────────
def stream_camera():
    global stream_active, stats

    cap = cv2.VideoCapture(camera_source)
    if not cap.isOpened():
        logger.error("Cannot open camera source.")
        stream_active = False
        socketio.emit("stream_error", {"message": "Cannot open camera"})
        return

    logger.info(f"Streaming from source: {camera_source}")

    while stream_active:
        ret, frame = cap.read()
        if not ret:
            break

        detections, annotated = detector.detect(frame)

        # Update stats
        stats["frames_processed"] += 1
        stats["avg_inference_ms"] = detector.avg_inference_ms

        for det in detections:
            stats["total_detections"] += 1
            if det.threat_level == "high":
                stats["high_threat"] += 1
            elif det.threat_level == "medium":
                stats["medium_threat"] += 1

            log_entry = {
                "class_name": det.class_name,
                "confidence": round(det.confidence, 3),
                "threat_level": det.threat_level,
                "timestamp": time.strftime("%H:%M:%S"),
                "bbox": list(det.bbox),
            }
            stats["detection_log"].insert(0, log_entry)
            stats["detection_log"] = stats["detection_log"][:50]

        # Encode frame as JPEG → base64
        _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        b64 = base64.b64encode(buffer).decode("utf-8")

        payload = {
            "frame": b64,
            "stats": stats.copy(),
            "detections": [d.to_dict() for d in detections],
            "threat_active": any(d.threat_level == "high" for d in detections),
        }
        socketio.emit("detection_frame", payload)
        socketio.sleep(0.03)   # ~30 fps cap

    cap.release()
    stream_active = False
    logger.info("Stream stopped.")
    socketio.emit("stream_stopped", {})


# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    return jsonify({
        "stream_active": stream_active,
        "model_loaded": detector is not None,
        "stats": stats,
    })


@app.route("/api/detect_image", methods=["POST"])
def detect_image():
    """Run detection on an uploaded image."""
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    import numpy as np
    from PIL import Image
    import io

    file = request.files["image"]
    img = Image.open(file.stream).convert("RGB")
    frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    detections, annotated = detector.detect(frame)

    _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    b64 = base64.b64encode(buffer).decode("utf-8")

    return jsonify({
        "annotated_image": b64,
        "detections": [d.to_dict() for d in detections],
        "summary": detector.get_threat_summary(detections),
        "inference_ms": round(detector.avg_inference_ms, 2),
    })


@app.route("/api/reset_stats", methods=["POST"])
def reset_stats():
    global stats
    stats = {**stats,
             "total_detections": 0, "high_threat": 0,
             "medium_threat": 0, "frames_processed": 0,
             "detection_log": []}
    return jsonify({"ok": True})


# ── SocketIO events ──────────────────────────────────────────────────────────
@socketio.on("start_stream")
def handle_start_stream(data):
    global stream_thread, stream_active
    if stream_active:
        emit("stream_status", {"status": "already_running"})
        return

    stream_active = True
    stream_thread = socketio.start_background_task(stream_camera)
    emit("stream_status", {"status": "started"})


@socketio.on("stop_stream")
def handle_stop_stream():
    global stream_active
    stream_active = False
    emit("stream_status", {"status": "stopped"})


@socketio.on("set_thresholds")
def handle_set_thresholds(data):
    if detector:
        detector.conf_threshold = float(data.get("conf", 0.35))
        detector.iou_threshold = float(data.get("iou", 0.45))
        emit("thresholds_updated", {
            "conf": detector.conf_threshold,
            "iou": detector.iou_threshold,
        })


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default="yolov8n.pt")
    parser.add_argument("--source", type=int, default=0)
    parser.add_argument("--port",   type=int, default=5000)
    parser.add_argument("--host",   default="0.0.0.0")
    args = parser.parse_args()

    camera_source = args.source
    init_detector(args.model)

    logger.info(f"Starting server at http://{args.host}:{args.port}")
    socketio.run(app, host=args.host, port=args.port, debug=False)
