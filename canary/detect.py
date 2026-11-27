"""Road-user detection.

Default detector: RF-DETR (Apache-2.0 for the nano/small/medium/base sizes).
Out of the box it uses COCO weights, mapped to CANARY road-user types. After
fine-tuning on Virginia Beach frames (see ``scripts/finetune_rfdetr.py``), point
``site.detector.weights`` at the checkpoint and the class names come from the
checkpoint itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import ROAD_USER_CLASSES

# COCO name -> CANARY name. "bicycle" is handled by merge_riders (a bicycle
# with a person on it becomes a cyclist; a parked bicycle is dropped).
COCO_TO_CANARY = {
    "person": "pedestrian",
    "bicycle": "bicycle",
    "motorcycle": "motorcycle",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
}
# Label names a labeling tool might use -> CANARY names (for fine-tuned models).
ALIASES = {"person": "pedestrian", "bicycle": "cyclist", "bike": "cyclist", "e-scooter": "scooter",
           "pickup": "car", "suv": "car", "van": "car", "motorbike": "motorcycle"}


@dataclass
class Detections:
    xyxy: np.ndarray      # (N, 4) pixels
    conf: np.ndarray      # (N,)
    cls: list             # N CANARY class names

    @classmethod
    def empty(cls) -> "Detections":
        return cls(np.zeros((0, 4)), np.zeros(0), [])

    def __len__(self) -> int:
        return len(self.cls)


def _area(b: np.ndarray) -> np.ndarray:
    return np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)


def merge_riders(det: Detections, min_overlap: float = 0.25) -> Detections:
    """Turn person+bicycle into one 'cyclist' box and person+motorcycle into one
    'motorcycle' box, so a rider is tracked as one road user. Unridden bicycles
    are dropped (parked bikes are not traffic)."""
    if len(det) == 0:
        return det
    cls = list(det.cls)
    xyxy = det.xyxy.copy()
    conf = det.conf.copy()
    keep = np.ones(len(cls), bool)
    persons = [i for i, c in enumerate(cls) if c == "pedestrian"]
    for j, c in enumerate(cls):
        if c not in ("bicycle", "motorcycle"):
            continue
        best, best_ov = None, min_overlap
        for i in persons:
            if not keep[i]:
                continue
            p, b = xyxy[i], xyxy[j]
            ix = max(0.0, min(p[2], b[2]) - max(p[0], b[0]))
            iy = max(0.0, min(p[3], b[3]) - max(p[1], b[1]))
            ov = ix * iy / max(_area(p), 1e-6)
            cx = 0.5 * (p[0] + p[2])
            if ov >= best_ov and b[0] - 0.1 * (b[2] - b[0]) <= cx <= b[2] + 0.1 * (b[2] - b[0]):
                best, best_ov = i, ov
        if best is not None:
            p = xyxy[best]
            xyxy[j] = [min(p[0], xyxy[j][0]), min(p[1], xyxy[j][1]), max(p[2], xyxy[j][2]), max(p[3], xyxy[j][3])]
            conf[j] = max(conf[j], conf[best])
            keep[best] = False
            cls[j] = "cyclist" if c == "bicycle" else "motorcycle"
        elif c == "bicycle":
            keep[j] = False
    idx = np.flatnonzero(keep)
    return Detections(xyxy[idx], conf[idx], [cls[i] for i in idx])


class RFDETRDetector:
    SIZES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium",
             "base": "RFDETRBase", "large": "RFDETRLarge"}

    def __init__(self, size: str = "nano", weights: str | None = None, threshold: float = 0.4):
        import rfdetr
        if weights:
            # Our own fine-tuned checkpoint (trusted: we trained it).
            self.model = rfdetr.RFDETR.from_checkpoint(weights, trust_checkpoint=True)
        else:
            self.model = getattr(rfdetr, self.SIZES[size])()
        self.threshold = threshold
        custom = getattr(getattr(self.model, "model", None), "class_names", None)
        if custom:
            # Fine-tuned model: class_id indexes its own class list.
            self.names = dict(enumerate(custom))
            self.coco = False
        else:
            # COCO weights: class_id is the sparse COCO id (1 = person, 3 = car, ...).
            from rfdetr.assets.coco_classes import COCO_CLASSES
            self.names = dict(COCO_CLASSES)
            self.coco = True

    def __call__(self, frame_bgr: np.ndarray) -> Detections:
        det = self.model.predict(frame_bgr[:, :, ::-1].copy(), threshold=self.threshold)
        xyxy, conf, cls = [], [], []
        for b, s, k in zip(det.xyxy, det.confidence, det.class_id):
            name = self.names.get(int(k), str(k))
            name = COCO_TO_CANARY.get(name) if self.coco else ALIASES.get(name, name)
            if name is None or (not self.coco and name not in ROAD_USER_CLASSES):
                continue
            xyxy.append(b); conf.append(s); cls.append(name)
        out = Detections(np.asarray(xyxy, float).reshape(-1, 4), np.asarray(conf, float), cls)
        return merge_riders(out) if self.coco else out


class ReplayDetector:
    """Feeds pre-computed detections (for tests and synthetic demos).

    ``table`` is a DataFrame with columns frame, x1, y1, x2, y2, conf, cls."""

    def __init__(self, table):
        self.by_frame = {f: g for f, g in table.groupby("frame")}

    def detect_frame(self, frame_idx: int) -> Detections:
        g = self.by_frame.get(frame_idx)
        if g is None:
            return Detections.empty()
        return Detections(g[["x1", "y1", "x2", "y2"]].to_numpy(float), g["conf"].to_numpy(float), list(g["cls"]))


def build_detector(cfg: dict):
    kind = (cfg or {}).get("type", "rfdetr")
    if kind == "rfdetr":
        return RFDETRDetector(cfg.get("size", "nano"), cfg.get("weights"), cfg.get("threshold", 0.4))
    raise ValueError(f"Unknown detector type {kind!r}")
