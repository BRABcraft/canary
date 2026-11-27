"""Multi-object tracking: our implementation of the ByteTrack algorithm
(Zhang et al., 2022, arXiv:2110.06864).

Each road user's box gets a Kalman filter that predicts where it will be in the
next frame (constant velocity). Detections are matched to predictions in two
rounds:

1. Confident detections are matched to all tracks by box overlap (IoU),
   using the Hungarian algorithm.
2. Tracks still unmatched get a second chance with *low-confidence*
   detections. This is ByteTrack's key idea: a road user half-hidden behind a
   bus often still produces a weak detection, and keeping it avoids breaking
   the track.

For low frame rates, boxes are slightly enlarged before computing overlap
(``expand``), so a fast car that moved far between frames still matches.
A pedestrian box is never matched to a vehicle box.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import VEHICLE_CLASSES
from .detect import Detections


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def _expand(b: np.ndarray, f: float) -> np.ndarray:
    c = (b[:, :2] + b[:, 2:]) / 2
    half = (b[:, 2:] - b[:, :2]) / 2 * f
    return np.hstack([c - half, c + half])


class _KalmanBox:
    """State [cx, cy, w, h, vcx, vcy, vw, vh]; noise scales with box height (as in ByteTrack)."""
    F = np.eye(8); F[:4, 4:] = np.eye(4)
    Hm = np.eye(4, 8)

    def __init__(self, box: np.ndarray):
        cx, cy, w, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]
        self.x = np.array([cx, cy, w, h, 0, 0, 0, 0], float)
        s = max(h, 1.0)
        self.P = np.diag([(0.1 * s) ** 2] * 4 + [(0.3 * s) ** 2] * 4)

    def predict(self):
        s = max(self.x[3], 1.0)
        Q = np.diag([(0.05 * s) ** 2] * 4 + [(0.0125 * s * 4) ** 2] * 4)
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + Q

    def update(self, box: np.ndarray):
        z = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]])
        s = max(self.x[3], 1.0)
        R = np.diag([(0.05 * s) ** 2] * 4)
        S = self.Hm @ self.P @ self.Hm.T + R
        K = self.P @ self.Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.Hm @ self.x)
        self.P = (np.eye(8) - K @ self.Hm) @ self.P

    @property
    def box(self) -> np.ndarray:
        cx, cy, w, h = self.x[:4]
        w, h = max(w, 1.0), max(h, 1.0)
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class _Track:
    def __init__(self, tid: int, box, conf, cls):
        self.id, self.kf, self.conf, self.cls = tid, _KalmanBox(box), conf, cls
        self.hits, self.lost, self.confirmed = 1, 0, False


class Tracker:
    def __init__(self, fps: float, lost_seconds: float = 2.0, high: float = 0.5, low: float = 0.1,
                 new_track: float = 0.6, match_iou: float = 0.2, low_match_iou: float = 0.4,
                 expand: float | None = None, min_hits: int = 2):
        self.max_lost = max(1, int(round(lost_seconds * fps)))
        self.high, self.low, self.new_track = high, low, new_track
        self.match_iou, self.low_match_iou, self.min_hits = match_iou, low_match_iou, min_hits
        # enlarge boxes more when frames are far apart
        self.expand = expand if expand is not None else (1.0 if fps >= 20 else 1.25 if fps >= 8 else 1.5)
        self.tracks: list[_Track] = []
        self.next_id = 1

    def _match(self, tracks, boxes, classes, min_iou):
        if not tracks or len(boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        tb = np.array([t.kf.box for t in tracks])
        iou = _iou(_expand(tb, self.expand), _expand(boxes, self.expand))
        tv = np.array([t.cls in VEHICLE_CLASSES for t in tracks])
        dv = np.array([c in VEHICLE_CLASSES for c in classes])
        iou[tv[:, None] != dv[None, :]] = 0.0          # never mix vehicles and people
        r, c = linear_sum_assignment(-iou)
        pairs = [(i, j) for i, j in zip(r, c) if iou[i, j] >= min_iou]
        mt, md = {i for i, _ in pairs}, {j for _, j in pairs}
        return pairs, [i for i in range(len(tracks)) if i not in mt], [j for j in range(len(boxes)) if j not in md]

    def update(self, det: Detections) -> list[dict]:
        for t in self.tracks:
            t.kf.predict()
        conf = det.conf
        hi = np.flatnonzero(conf >= self.high)
        lo = np.flatnonzero((conf >= self.low) & (conf < self.high))
        cls = list(det.cls)

        # round 1: confident detections vs all tracks
        pairs, un_t, un_d = self._match(self.tracks, det.xyxy[hi], [cls[i] for i in hi], self.match_iou)
        matched = []
        for i, j in pairs:
            matched.append((self.tracks[i], hi[j]))
        # round 2: leftover tracks vs low-confidence detections
        rest = [self.tracks[i] for i in un_t]
        pairs2, un_t2, _ = self._match(rest, det.xyxy[lo], [cls[i] for i in lo], self.low_match_iou)
        for i, j in pairs2:
            matched.append((rest[i], lo[j]))

        out = []
        for t, j in matched:
            t.kf.update(det.xyxy[j]); t.conf, t.cls = float(conf[j]), cls[j]
            t.hits += 1; t.lost = 0
            if t.hits >= self.min_hits:
                t.confirmed = True
        for i in un_t2:
            rest[i].lost += 1
        # new tracks from unmatched confident detections
        for j in un_d:
            d = hi[j]
            if conf[d] >= self.new_track:
                self.tracks.append(_Track(self.next_id, det.xyxy[d], float(conf[d]), cls[d])); self.next_id += 1
        self.tracks = [t for t in self.tracks if t.lost <= self.max_lost and (t.confirmed or t.lost == 0)]

        for t, j in matched:
            if t.confirmed:
                b = det.xyxy[j]
                out.append({"track_id": t.id, "cls": cls[j], "conf": float(conf[j]),
                            "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3])})
        return out
