# Weapon Detection System — Deep Learning

A real-time weapon detection system built on **YOLOv8** with a live
Flask + SocketIO web dashboard.

---

## Project Structure

```
weapon_detection/
├── src/
│   ├── detector.py        # Core YOLOv8 detection engine
│   ├── train.py           # Training / validation / export CLI
│   ├── inference.py       # Webcam / video / image inference
│   └── app.py             # Flask + SocketIO web server
├── utils/
│   ├── data_utils.py      # Dataset preparation & augmentation
│   └── evaluation.py      # Metrics, confusion matrix, benchmarking
├── configs/
│   ├── dataset.yaml       # Dataset paths + class names
│   └── train_config.yaml  # Training hyperparameters
├── templates/
│   └── index.html         # Web dashboard
├── data/                  # (create: images/ + labels/ subdirs)
├── runs/                  # Training outputs (auto-created)
└── requirements.txt
```

---

## Detected Classes

| ID | Class        | Threat Level |
|----|--------------|-------------|
| 0  | Handgun      | 🔴 High      |
| 1  | Rifle        | 🔴 High      |
| 2  | Knife        | 🟡 Medium    |
| 3  | Shotgun      | 🔴 High      |
| 4  | Baseball Bat | 🟡 Medium    |
| 5  | Safe Object  | 🟢 Low       |

---

## Quick Start

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Prepare dataset

Organise your labelled data (YOLO format) into:

```
data/
  images/train/   ← training images
  images/val/     ← validation images
  labels/train/   ← YOLO .txt labels
  labels/val/
```

Or use the helper to split automatically:

```python
from utils.data_utils import DatasetOrganiser
ds = DatasetOrganiser("raw/images", "raw/labels", "data")
ds.split(train=0.7, val=0.2, test=0.1)
```

To convert from COCO format:

```python
from utils.data_utils import coco_to_yolo
coco_to_yolo("annotations.json", "images/", "data/labels/train/",
             class_map={1:0, 2:1, 3:2, 4:3, 5:4})
```

**Recommended datasets:**
- [Roboflow Weapon Detection](https://roboflow.com/search?q=weapon+detection)
- [Open Images V7 — weapons subset](https://storage.googleapis.com/openimages/web/index.html)
- [Kaggle Weapon Detection](https://www.kaggle.com/datasets?search=weapon+detection)

---

### 3. Train

```bash
# Default (YOLOv8 nano, 100 epochs)
python src/train.py train

# Custom options
python src/train.py train \
  --model yolov8s.pt \
  --epochs 150 \
  --batch 16 \
  --device 0

# Validate trained model
python src/train.py val --weights runs/train/weapon_detector/weights/best.pt

# Export to ONNX
python src/train.py export --weights best.pt --export-format onnx
```

Model size guide:
| Model    | Params | Speed  | Accuracy |
|----------|--------|--------|----------|
| yolov8n  | 3.2M   | Fastest | Good    |
| yolov8s  | 11.2M  | Fast    | Better  |
| yolov8m  | 25.9M  | Medium  | Best    |
| yolov8l  | 43.7M  | Slow    | Highest |

---

### 4. Run Inference

```bash
# Webcam (real-time)
python src/inference.py --source 0

# Video file
python src/inference.py --source path/to/video.mp4 --save

# Image folder
python src/inference.py --source images/ --save

# Single image
python src/inference.py --source photo.jpg --save
```

---

### 5. Web Dashboard

```bash
python src/app.py --model runs/train/weapon_detector/weights/best.pt --source 0
```

Open **http://localhost:5000** in your browser.

Dashboard features:
- Live annotated video feed from webcam
- Real-time threat alerting (red overlay for high-threat detections)
- Per-class confidence bars updated every frame
- Scrollable detection log with timestamps
- Adjustable confidence / IoU threshold sliders
- Image upload for single-image analysis
- Stats: total detections, high-threat count, inference latency

---

## Python API

```python
from src.detector import WeaponDetector
import cv2

detector = WeaponDetector(
    model_path="runs/train/weapon_detector/weights/best.pt",
    conf_threshold=0.35,
    iou_threshold=0.45,
)

frame = cv2.imread("test.jpg")
detections, annotated = detector.detect(frame)

for det in detections:
    print(f"{det.class_name}  conf={det.confidence:.2%}  threat={det.threat_level}")
    print(f"  bbox={det.bbox}  center={det.center}")

cv2.imwrite("result.jpg", annotated)
```

---

## Evaluation

```python
from utils.evaluation import benchmark_fps, ConfusionMatrix

# Speed benchmark
bench = benchmark_fps(detector, num_frames=200)
print(f"FPS: {bench['fps']}  |  Mean: {bench['mean_ms']}ms")

# Confusion matrix
cm = ConfusionMatrix(num_classes=6)
# ... process batches ...
cm.plot(class_names=["Handgun","Rifle","Knife","Shotgun","Bat","Safe"],
        save_path="confusion_matrix.png")
```

---

## GPU Requirements

| Configuration        | Minimum VRAM |
|----------------------|-------------|
| YOLOv8n inference    | 2 GB        |
| YOLOv8n training     | 4 GB        |
| YOLOv8s/m training   | 8 GB        |
| Real-time (30 fps)   | 4 GB        |

CPU inference is supported but limited to ~5-10 FPS.

---

## License

MIT License. For educational and research use.
