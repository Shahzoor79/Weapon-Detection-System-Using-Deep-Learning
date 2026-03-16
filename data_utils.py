"""
weapon_detection/utils/data_utils.py
Dataset preparation, augmentation, and annotation tools.
"""

import cv2
import numpy as np
import random
import shutil
import json
import logging
from pathlib import Path
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Dataset Organiser
# ─────────────────────────────────────────────
class DatasetOrganiser:
    """
    Splits raw annotated images into train/val/test sets
    following the YOLO directory structure:
        data/
          images/train/  images/val/  images/test/
          labels/train/  labels/val/  labels/test/
    """

    def __init__(self, src_images: str, src_labels: str, out_dir: str = "./data"):
        self.src_images = Path(src_images)
        self.src_labels = Path(src_labels)
        self.out_dir = Path(out_dir)

    def split(self, train: float = 0.7, val: float = 0.2, test: float = 0.1,
              seed: int = 42):
        assert abs(train + val + test - 1.0) < 1e-6, "Splits must sum to 1"

        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        images = sorted([p for p in self.src_images.iterdir() if p.suffix.lower() in exts])

        random.seed(seed)
        random.shuffle(images)

        n = len(images)
        n_train = int(n * train)
        n_val   = int(n * val)

        splits = {
            "train": images[:n_train],
            "val":   images[n_train:n_train + n_val],
            "test":  images[n_train + n_val:],
        }

        for split_name, img_list in splits.items():
            (self.out_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
            (self.out_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

            for img_path in img_list:
                label_path = self.src_labels / (img_path.stem + ".txt")

                shutil.copy2(img_path, self.out_dir / "images" / split_name / img_path.name)
                if label_path.exists():
                    shutil.copy2(label_path, self.out_dir / "labels" / split_name / label_path.name)

            logger.info(f"  {split_name}: {len(img_list)} images")

        logger.info(f"Dataset organised at: {self.out_dir}")
        return splits


# ─────────────────────────────────────────────
# Augmentation Pipeline
# ─────────────────────────────────────────────
class AugmentationPipeline:
    """
    Offline augmentation to expand small datasets.
    Applies brightness, contrast, flips, and noise.
    """

    def __init__(self, out_dir: str, multiplier: int = 3):
        self.out_dir = Path(out_dir)
        self.multiplier = multiplier
        (self.out_dir / "images").mkdir(parents=True, exist_ok=True)
        (self.out_dir / "labels").mkdir(parents=True, exist_ok=True)

    def augment_random(self, img: np.ndarray) -> np.ndarray:
        ops = [self._brightness, self._contrast, self._noise,
               self._blur, self._clahe]
        selected = random.sample(ops, k=random.randint(1, 3))
        for op in selected:
            img = op(img)
        return img

    def _brightness(self, img, delta=(-40, 40)):
        delta = random.randint(*delta)
        return np.clip(img.astype(np.int16) + delta, 0, 255).astype(np.uint8)

    def _contrast(self, img, alpha=(0.7, 1.4)):
        a = random.uniform(*alpha)
        return np.clip(img.astype(np.float32) * a, 0, 255).astype(np.uint8)

    def _noise(self, img, sigma=(3, 12)):
        s = random.uniform(*sigma)
        noise = np.random.normal(0, s, img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    def _blur(self, img, k=(3, 7)):
        ks = random.choice(range(k[0], k[1], 2))
        return cv2.GaussianBlur(img, (ks, ks), 0)

    def _clahe(self, img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = cl.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def process_dataset(self, images_dir: str, labels_dir: str):
        images_p = Path(images_dir)
        labels_p = Path(labels_dir)

        imgs = sorted(images_p.glob("*.jpg")) + sorted(images_p.glob("*.png"))
        logger.info(f"Augmenting {len(imgs)} images × {self.multiplier}")

        for img_path in imgs:
            # Copy original
            shutil.copy2(img_path, self.out_dir / "images" / img_path.name)
            lbl = labels_p / (img_path.stem + ".txt")
            if lbl.exists():
                shutil.copy2(lbl, self.out_dir / "labels" / lbl.name)

            frame = cv2.imread(str(img_path))
            if frame is None:
                continue

            for i in range(1, self.multiplier):
                aug = self.augment_random(frame.copy())
                out_name = f"{img_path.stem}_aug{i}{img_path.suffix}"

                # Horizontal flip (50% chance) + update labels
                if random.random() > 0.5:
                    aug = cv2.flip(aug, 1)
                    flipped_lbl = self._flip_labels_horizontal(lbl)
                    with open(self.out_dir / "labels" / f"{img_path.stem}_aug{i}.txt", "w") as f:
                        f.writelines(flipped_lbl)
                elif lbl.exists():
                    shutil.copy2(lbl, self.out_dir / "labels" / f"{img_path.stem}_aug{i}.txt")

                cv2.imwrite(str(self.out_dir / "images" / out_name), aug)

        logger.info(f"Augmented dataset saved to: {self.out_dir}")

    @staticmethod
    def _flip_labels_horizontal(label_path: Path) -> List[str]:
        if not label_path.exists():
            return []
        lines = []
        for line in label_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) == 5:
                cls, x, y, w, h = parts
                x_new = round(1.0 - float(x), 6)
                lines.append(f"{cls} {x_new} {y} {w} {h}\n")
        return lines


# ─────────────────────────────────────────────
# Annotation Converter  (COCO → YOLO)
# ─────────────────────────────────────────────
def coco_to_yolo(coco_json: str, images_dir: str, out_labels_dir: str,
                 class_map: Optional[dict] = None):
    """
    Convert COCO-format annotations to YOLO .txt files.

    class_map: {coco_category_id: yolo_class_id}
    """
    with open(coco_json) as f:
        coco = json.load(f)

    out_dir = Path(out_labels_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build image id → filename + size map
    id2img = {img["id"]: img for img in coco["images"]}

    # Build annotation lists per image
    img_anns = {}
    for ann in coco["annotations"]:
        img_anns.setdefault(ann["image_id"], []).append(ann)

    converted = 0
    for img_id, anns in img_anns.items():
        img_info = id2img[img_id]
        iw, ih = img_info["width"], img_info["height"]
        stem = Path(img_info["file_name"]).stem

        lines = []
        for ann in anns:
            cat_id = ann["category_id"]
            yolo_cls = class_map.get(cat_id, cat_id) if class_map else cat_id
            bx, by, bw, bh = ann["bbox"]                    # COCO: x, y, w, h (top-left)

            cx = (bx + bw / 2) / iw
            cy = (by + bh / 2) / ih
            nw = bw / iw
            nh = bh / ih

            lines.append(f"{yolo_cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

        with open(out_dir / f"{stem}.txt", "w") as f:
            f.writelines(lines)
        converted += 1

    logger.info(f"Converted {converted} annotations → YOLO format in: {out_dir}")


# ─────────────────────────────────────────────
# Dataset Statistics
# ─────────────────────────────────────────────
def dataset_stats(labels_dir: str, class_names: list) -> dict:
    labels_p = Path(labels_dir)
    counts = {i: 0 for i in range(len(class_names))}
    total_images = 0
    empty_images = 0

    for lbl_file in labels_p.glob("*.txt"):
        total_images += 1
        content = lbl_file.read_text().strip()
        if not content:
            empty_images += 1
            continue
        for line in content.splitlines():
            cls = int(line.split()[0])
            counts[cls] = counts.get(cls, 0) + 1

    stats = {
        "total_images": total_images,
        "empty_images": empty_images,
        "total_annotations": sum(counts.values()),
        "per_class": {class_names[k]: v for k, v in counts.items() if k < len(class_names)},
    }
    logger.info(f"Dataset stats: {stats}")
    return stats
