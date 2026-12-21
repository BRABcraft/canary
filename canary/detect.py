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
# Label the detailed types (pickup, box_truck, school_bus ...) so the dataset
# keeps the detail for later truck classification; counting uses the CANARY name.
ALIASES = {"person": "pedestrian", "bicycle": "cyclist", "bike": "cyclist", "e-scooter": "scooter",
           "pickup": "car", "pickup_truck": "car", "suv": "car", "van": "car", "work_van": "car",
           "car_with_trailer": "car", "motorbike": "motorcycle",
           "single_unit_truck": "truck", "box_truck": "truck", "work_truck": "truck", "garbage_truck": "truck",
           "combination_truck": "truck", "tractor_trailer": "truck", "semi": "truck", "articulated_truck": "truck",
           "school_bus": "bus", "transit_bus": "bus"}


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


def keep_on_road(det: Detections, polygons: list) -> Detections:
    """Keep detections whose bottom-center (where the road user touches the
    ground) lies inside any road-mask polygon. No polygons = keep everything."""
    if len(det) == 0 or not polygons:
        return det
    from .site import point_in_polygon
    foot = np.column_stack([(det.xyxy[:, 0] + det.xyxy[:, 2]) / 2, det.xyxy[:, 3]])
    inside = np.zeros(len(det), bool)
    for poly in polygons:
        inside |= point_in_polygon(foot, np.asarray(poly, float))
    idx = np.flatnonzero(inside)
    return Detections(det.xyxy[idx], det.conf[idx], [det.cls[i] for i in idx])


class StaticFilter:
    """Learns boxes that stay in the same pixels for minutes and drops them.

    Signal heads, poles, signs and parked cars produce a detection in almost
    every frame at the same spot. Traffic waiting at a red light moves within
    one signal cycle (a few minutes at most), so a box that has been present at
    the same place for `min_age_s` in at least `min_presence` of the frames
    since it first appeared is treated as scenery. An anchor that goes unseen
    for `forget_s` is forgotten, so a stop-bar spot that empties on each green,
    or a parking spot that empties, starts over.
    Nothing is suppressed during the first `min_age_s` of a session.
    """

    def __init__(self, min_age_s: float = 300.0, min_presence: float = 0.8, iou: float = 0.6,
                 forget_s: float = 15.0, enabled: bool = True):
        self.min_age_s, self.min_presence, self.iou, self.forget_s = min_age_s, min_presence, iou, forget_s
        self.enabled = enabled
        self.boxes = np.zeros((0, 4))
        self.first = np.zeros(0)     # time first seen
        self.last = np.zeros(0)      # time last seen
        self.hits = np.zeros(0)      # frames seen
        self.frames = 0              # frames processed (for presence ratio)
        self.frame0 = np.zeros(0)    # frame counter when first seen
        self.n_suppressed = 0

    @classmethod
    def from_config(cls, cfg: dict | None) -> "StaticFilter":
        cfg = dict(cfg or {})
        return cls(**{k: cfg[k] for k in ("min_age_s", "min_presence", "iou", "forget_s", "enabled") if k in cfg})

    def static_boxes(self) -> np.ndarray:
        if len(self.boxes) == 0:
            return self.boxes
        age = self.last - self.first
        presence = self.hits / np.maximum(self.frames - self.frame0, 1)
        return self.boxes[(age >= self.min_age_s) & (presence >= self.min_presence)]

    def __call__(self, det: Detections, t: float) -> Detections:
        if not self.enabled:
            return det
        from .track import _iou
        self.frames += 1
        keep = np.ones(len(det), bool)
        if len(det):
            if len(self.boxes):
                iou = _iou(det.xyxy, self.boxes)
                best = iou.argmax(axis=1)
                hit = iou[np.arange(len(det)), best] >= self.iou
            else:
                best = np.zeros(len(det), int); hit = np.zeros(len(det), bool)
            static = self.static_boxes()
            if len(static):
                keep = _iou(det.xyxy, static).max(axis=1) < self.iou
            # update anchors (each anchor counted once per frame)
            for j in np.unique(best[hit]):
                self.last[j] = t; self.hits[j] += 1
                m = hit & (best == j)
                self.boxes[j] = 0.9 * self.boxes[j] + 0.1 * det.xyxy[m].mean(axis=0)
            new = det.xyxy[~hit]
            if len(new):
                self.boxes = np.vstack([self.boxes, new])
                n = len(new)
                self.first = np.r_[self.first, np.full(n, t)]
                self.last = np.r_[self.last, np.full(n, t)]
                self.hits = np.r_[self.hits, np.ones(n)]
                self.frame0 = np.r_[self.frame0, np.full(n, self.frames - 1)]
        alive = (t - self.last) <= self.forget_s
        self.boxes, self.first, self.last = self.boxes[alive], self.first[alive], self.last[alive]
        self.hits, self.frame0 = self.hits[alive], self.frame0[alive]
        self.n_suppressed += int((~keep).sum())
        idx = np.flatnonzero(keep)
        return Detections(det.xyxy[idx], det.conf[idx], [det.cls[i] for i in idx])


class RFDETRDetector:
    SIZES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium",
             "base": "RFDETRBase", "large": "RFDETRLarge"}

    def __init__(self, size: str = "nano", weights: str | None = None, threshold: float = 0.1,
                 device: str | None = None, optimize: bool = True):
        import rfdetr
        kw = {"device": device} if device else {}     # default: the GPU if PyTorch sees one, else the CPU
        if weights:
            # Our own fine-tuned checkpoint (trusted: we trained it).
            self.model = rfdetr.RFDETR.from_checkpoint(weights, trust_checkpoint=True, **kw)
        else:
            self.model = getattr(rfdetr, self.SIZES[size])(**kw)
        self.threshold = threshold
        # RF-DETR's compiled predictor gives the same boxes a little faster. It is built for one batch
        # size, so short batches are padded. If compiling fails (older PyTorch), the plain model is used.
        self.optimize, self._pred = optimize, {}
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
        return self.detect_many([frame_bgr])[0]

    def detect_many(self, frames_bgr: list, batch: int | None = None) -> list:
        """Detect on several frames in one model call (one GPU batch). Same
        results as calling the detector frame by frame, but faster on a GPU."""
        rgb = [f[:, :, ::-1].copy() for f in frames_bgr]
        out = self._predict(rgb, batch or len(rgb))
        out = out if isinstance(out, (list, tuple)) else [out]
        return [self._convert(d) for d in out[:len(rgb)]]

    def _predict(self, rgb: list, batch: int):
        if self.optimize and len(rgb) <= batch:
            try:
                if batch not in self._pred:
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        self._pred[batch] = self.model.inference(compile=True, batch_size=batch)
                return self._pred[batch].predict(rgb + [rgb[-1]] * (batch - len(rgb)), threshold=self.threshold)
            except Exception as e:                       # e.g. compiling not supported here
                print(f"Note: optimized detector unavailable ({type(e).__name__}); using the plain model.")
                self.optimize = False
        return self.model.predict(rgb, threshold=self.threshold)

    def _convert(self, det) -> Detections:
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
        return RFDETRDetector(cfg.get("size", "nano"), cfg.get("weights"), cfg.get("threshold", 0.1), cfg.get("device"),
                              cfg.get("optimize", True))
    raise ValueError(f"Unknown detector type {kind!r}")
