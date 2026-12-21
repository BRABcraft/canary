"""Second detector: pedestrians, cyclists and motorcyclists, fast enough for a laptop.

The main detector finds vehicles in every frame. Doing that again for people
would double the work, and at most intersections people are rare. So this one
searches coarse, then fine:

1. Look (every few seconds). Video files store a complete picture every second
   or two (a keyframe), which can be read without decoding the frames between.
   Each one is cut into bands, far road enlarged and near road shrunk, so a
   person is about the same size everywhere, and the bands are packed into
   384 px pictures for RF-DETR (COCO weights, which know people and bicycles).
   The scale comes from this camera's own vehicle boxes.
2. Confirm. One picture per possible person: four cut-outs within a second of
   the look. Still there, and moving? Most false alarms end here.
3. Follow (5 times a second). Cut-outs around the person, forward and backward
   in time until the person leaves or is lost.
4. Keep tracks that really move. Poles, signs and drivers inside cars are dropped.

Results go to people.csv in the run folder (same columns as tracks.csv, plus the
vehicle track it replaces when a rider had been tracked as a car).

It runs through OpenVINO, on the laptop's Intel graphics chip if there is one,
or through PyTorch on an NVIDIA graphics card (``make_people_net`` picks).
`process` and `batch` run it on each video right after the vehicles.

Limits: someone in view for less than one look interval can be missed, and
someone who never moves is dropped.

    py -m canary people "E:\\videos" sites\\miovision_dec2026.json --runs runs\\final
"""
from __future__ import annotations

import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from .detect import Detections, merge_riders
from .track import Tracker, _iou

SIZE = 384                              # RF-DETR nano input
CELL = 192                              # follow stage: 2 x 2 cut-outs per picture
COCO_IDS = {1: "pedestrian", 2: "bicycle", 4: "motorcycle"}
COCO_VEHICLES = [3, 6, 8]                # car, bus, truck: used to reject headlights that look like a motorcycle
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
PERSON_PER_CAR = 0.7                    # a person's box is about 0.7 as tall as a car's box at the same spot


# ------------------------------------------------------------------ detector
class FastPeopleNet:
    """RF-DETR nano (COCO) through OpenVINO, with several pictures in flight at once."""

    def __init__(self, model_dir: str | Path = "models/people_openvino", device: str | None = None, batch: int = 2):
        import openvino as ov
        d = Path(model_dir)
        xml = next(iter(d.glob("*.xml")), None) or self._export(d)
        core = ov.Core()
        core.set_property({"CACHE_DIR": str(d / "cache")})     # the first start compiles; later starts are quick
        self.device = device or ("GPU" if any(x.startswith("GPU") for x in core.available_devices) else "CPU")
        m = core.read_model(str(xml))
        m.reshape([batch, 3, SIZE, SIZE])
        self.batch = batch
        self.net = core.compile_model(m, self.device, {"PERFORMANCE_HINT": "THROUGHPUT"})
        self.queue = ov.AsyncInferQueue(self.net, 0)
        self.queue.set_callback(self._done)
        self.pictures = 0

    @staticmethod
    def _export(d: Path) -> Path:
        from rfdetr import RFDETRNano
        print("First use: converting the COCO detector to OpenVINO (about a minute)...")
        return Path(RFDETRNano().export(output_dir=str(d), format="openvino", shape=(SIZE, SIZE), verbose=False))

    @staticmethod
    def _done(req, user):
        out, first, n, thr = user
        a, b = (np.array(req.get_output_tensor(i).data) for i in range(2))
        box, logit = (a, b) if a.shape[-1] == 4 else (b, a)
        p = 1 / (1 + np.exp(-logit[:n][:, :, list(COCO_IDS) + COCO_VEHICLES]))
        p, car = p[:, :, :len(COCO_IDS)], p[:, :, len(COCO_IDS):].max(2)
        for k in range(n):
            q, c = np.nonzero(p[k] > thr)
            cx, cy, w, h = (box[k] * SIZE).T
            xy = np.column_stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            cars = np.flatnonzero(car[k] > 0.15)
            score = car[k][q]
            if len(q) and len(cars):                       # or a separate car box on the same spot
                score = np.maximum(score, (car[k][cars][None] * (_iou(xy[q], xy[cars]) > 0.5)).max(1))
            out[first + k] = (xy[q], p[k][q, c], c, score)

    def run(self, pictures, thr: float) -> list:
        """pictures: iterable of uint8 RGB SIZE x SIZE. Returns (boxes, confidences, class index,
        the same box's car/bus/truck confidence) per picture."""
        out: dict = {}
        buf, n = [], 0

        def send():
            x = np.zeros((self.batch, SIZE, SIZE, 3), np.float32)
            x[:len(buf)] = buf
            x -= MEAN; x /= STD
            self.queue.start_async([x.transpose(0, 3, 1, 2)], (out, n - len(buf), len(buf), thr))
            buf.clear()
        for im in pictures:
            buf.append(im); n += 1
            if len(buf) == self.batch:
                send()
        if buf:
            send()
        self.queue.wait_all()
        self.pictures += n
        return [out[i] for i in range(n)]


class TorchPeopleNet:
    """The same COCO RF-DETR nano through PyTorch, for computers with an NVIDIA card.
    Same results format as FastPeopleNet.run."""

    def __init__(self, device: str | None = None, batch: int = 8):
        from rfdetr import RFDETRNano
        self.model = RFDETRNano(**({"device": device} if device else {}))
        self.device = str(device or "PyTorch")
        self.batch, self.pictures = batch, 0
        self.want = {k: i for i, k in enumerate(COCO_IDS)}
        self.cars = set(COCO_VEHICLES)

    def run(self, pictures, thr: float) -> list:
        out, buf = [], []

        def send():
            for d in self.model.predict(list(buf), threshold=min(thr, 0.15)):
                k = np.asarray(d.class_id, int)
                xy, conf = np.asarray(d.xyxy, float).reshape(-1, 4), np.asarray(d.confidence, float)
                p = np.flatnonzero(np.isin(k, list(self.want)) & (conf > thr))
                v = np.flatnonzero(np.isin(k, list(self.cars)))
                car = np.zeros(len(p))
                if len(p) and len(v):
                    car = (conf[v][None] * (_iou(xy[p], xy[v]) > 0.5)).max(1)
                out.append((xy[p], conf[p], np.array([self.want[c] for c in k[p]], int), car))
            buf.clear()
        for im in pictures:
            buf.append(im)
            if len(buf) == self.batch:
                send()
        if buf:
            send()
        self.pictures += len(out)
        return out


def make_people_net(device: str | None = None):
    """NVIDIA card (or device="cuda...") -> PyTorch; otherwise OpenVINO on the Intel graphics chip or CPU."""
    want_torch = bool(device) and str(device).lower().startswith("cuda")
    if not device:
        try:
            import torch
            want_torch = torch.cuda.is_available()
        except ImportError:
            pass
    return TorchPeopleNet(device or "cuda") if want_torch else FastPeopleNet(device=device)


# ------------------------------------------------------------- scene geometry
def vehicle_height_by_row(tracks: pd.DataFrame, height: int) -> np.ndarray:
    """Typical vehicle box height (px) for a box whose bottom is at each image row."""
    rows = np.arange(height)
    h, y = (tracks.y2 - tracks.y1).to_numpy(), tracks.y2.to_numpy()
    ok = (h > 8) & (y < height - 4)
    med = pd.Series(h[ok]).groupby((y[ok] // 20).astype(int)).agg(["median", "size"])
    med = med[med["size"] >= 30]
    if len(med) >= 3:
        a, c = np.polyfit(med.index.to_numpy() * 20 + 10.0, med["median"].to_numpy(), 1)
        if a > 0:
            return np.clip(a * rows + c, 14, height / 3)
    return np.clip(0.2 * rows - 18, 16, height / 3)          # too little traffic to learn from


def road_bands(car_h: np.ndarray, mask: np.ndarray) -> list:
    """Cut the road (mask) into horizontal bands in which people have a similar
    size. Band = (top, bottom, left, right, typical person height), in pixels."""
    ys = np.flatnonzero(mask.any(1))
    foot, y1, last = int(ys[0]), int(ys[-1]) + 1, len(car_h) - 1
    person = lambda y: PERSON_PER_CAR * car_h[min(y, last)]
    bands = []
    while foot < y1:
        end = foot
        while end < y1 and person(end) < 1.6 * person(foot):
            end += 1
        end = max(end, min(y1, foot + 12))
        xs, tall = np.flatnonzero(mask[foot:end].any(0)), person(end)
        bands.append((max(0, int(foot - 1.15 * tall)), end,                    # head room above the feet
                      max(0.0, xs[0] - 0.6 * tall), min(float(mask.shape[1]), xs[-1] + 1 + 0.6 * tall),
                      person((foot + end) // 2)))
        foot = end
    return bands


def _cut(band, s: float):
    """Pieces of one band at scale s: (height, left, top, right, bottom, s)."""
    ya, yb, x0, x1, ph = band
    span, lap = SIZE / s, 1.2 * ph
    n = 1 if x1 - x0 <= span + 1e-6 else int(np.ceil((x1 - x0 - lap) / (span - lap)))
    step = (x1 - x0 - span) / (n - 1) if n > 1 else 0
    return [(int((yb - ya) * s), x0 + k * step, ya, min(x1, x0 + k * step + span), yb, s) for k in range(n)]


def _pack(pieces, pictures: int):
    """First-fit the pieces into SIZE x SIZE pictures; None if they don't fit."""
    used, out = [], []
    for h, a, ya, b, yb, s in sorted(pieces, key=lambda p: -p[0]):
        for k, u in enumerate(used):
            if u + h <= SIZE:
                break
        else:
            if len(used) == pictures:
                return None
            used.append(0); k = len(used) - 1
        out.append((k, 0, used[k], a, ya, b, yb, s)); used[k] += h
    return out


def best_layout(car_h: np.ndarray, mask: np.ndarray, pictures: int = 2):
    """Pack the road into `pictures` pictures with people as large as possible.

    First the largest size that fits for every band alike, then any space left
    over enlarges the bands one by one. Returns (pieces, pictures used, smallest
    typical person height); piece = (picture, px, py, x0, y0, x1, y1, scale)."""
    bands = road_bands(car_h, mask)
    top = [min(2.0, SIZE / (b[1] - b[0])) for b in bands]
    for target in np.arange(40.0, 3.0, -0.5):
        scale = [min(target / b[4], t) for b, t in zip(bands, top)]
        best = _pack([q for b, s in zip(bands, scale) for q in _cut(b, s)], pictures)
        if best:
            break
    else:
        raise ValueError("the road area is too large to pack; use more pictures per look")
    for i in sorted(range(len(bands)), key=lambda i: scale[i] * bands[i][4]):
        while scale[i] * 1.04 <= top[i] and scale[i] * bands[i][4] < 45:
            trial = list(scale); trial[i] *= 1.04
            p = _pack([q for b, s in zip(bands, trial) for q in _cut(b, s)], pictures)
            if p is None:
                break
            scale, best = trial, p
    return best, max(q[0] for q in best) + 1, float(min(s * b[4] for s, b in zip(scale, bands)))


def _place(dst, frame, px, py, x0, y0, x1, y1, s):
    import cv2
    H, W = frame.shape[:2]
    a, b, c, d = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    sx, sy, ex, ey = max(0, a), max(0, b), min(W, c), min(H, d)
    if ex - sx < 2 or ey - sy < 2:
        return
    im = cv2.resize(frame[sy:ey, sx:ex], None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    ox, oy = px + int(round((sx - a) * s)), py + int(round((sy - b) * s))
    h, w = min(im.shape[0], dst.shape[0] - oy), min(im.shape[1], dst.shape[1] - ox)
    dst[oy:oy + h, ox:ox + w] = im[:h, :w]


def _nms(b, c, k, iou=0.5):
    """Drop repeats of the same class (overlap measured against the smaller box)."""
    keep = []
    for i in np.argsort(-c):
        for j in keep:
            if k[i] != k[j]:
                continue
            ix = min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0]); iy = min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1])
            small = min((b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1]), (b[j, 2] - b[j, 0]) * (b[j, 3] - b[j, 1]))
            if ix > 0 and iy > 0 and ix * iy > iou * small:
                break
        else:
            keep.append(i)
    return np.array(keep, int)


# ------------------------------------------------------------------- reading
class _Frames:
    """RGB frames by number, read in runs so a short stretch is decoded once."""

    def __init__(self, video, step: int, keep: int = 160):
        import cv2
        self.cv2, self.cap, self.step, self.keep = cv2, cv2.VideoCapture(str(video)), step, keep
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.pos, self.cache = 0, OrderedDict()

    def get(self, f: int):
        if f in self.cache:
            return self.cache[f]
        if not 0 <= f < self.n:
            return None
        if f < self.pos or f > self.pos + 60:
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, f); self.pos = f
        while self.pos <= f:
            if not self.cap.grab():
                return None
            if self.pos % self.step == 0 or self.pos == f:
                im = self.cap.retrieve()[1][:, :, ::-1]
                self.cache[self.pos] = im
                while len(self.cache) > self.keep:
                    self.cache.popitem(last=False)
            self.pos += 1
        return self.cache.get(f)


def keyframes(video, every_s: float):
    """(frame number, RGB picture) about every `every_s` seconds, decoding keyframes only."""
    import av
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        s.codec_context.skip_frame = "NONKEY"
        fps, t0, nxt = float(s.average_rate), None, 0.0
        for fr in c.decode(s):
            t = float(fr.pts * s.time_base)
            t0 = t if t0 is None else t0
            if t - t0 + 1e-3 >= nxt:
                yield int(round((t - t0) * fps)), fr.to_ndarray(format="rgb24")
                nxt = t - t0 + every_s - 0.5 / fps


# ------------------------------------------------------------------ pipeline
def find_people(video, site, run_dir, net, every_s: float = 4.0, look_thr: float = 0.25,
                max_s: float | None = None, verbose: bool = True, debug: dict | None = None) -> dict:
    """Search one video. Needs the run folder of `process`/`batch` (tracks.csv, meta.json)."""
    import cv2
    run = Path(run_dir)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    tracks = pd.read_csv(run / "tracks.csv")
    W, H = meta["frame_size"]
    step, fps = int(meta["stride"]), float(meta["fps"])
    t_start = time.time()
    car_h = vehicle_height_by_row(tracks, H)
    mask = np.zeros((H, W), np.uint8)
    for p in (site.road_mask or [[[0, 0], [W, 0], [W, H], [0, H]]]):
        cv2.fillPoly(mask, [np.int32(p)], 255)
    grow = max(5, int(H * 0.04)) | 1                        # sidewalk edges count too
    mask = cv2.dilate(mask, np.ones((grow, grow), np.uint8))
    pieces, n_pic, target = best_layout(car_h, mask)

    def plausible(b):
        foot_x = np.clip((b[:, 0] + b[:, 2]) / 2, 0, W - 1).astype(int); foot_y = np.clip(b[:, 3], 0, H - 1).astype(int)
        r = (b[:, 3] - b[:, 1]) / (PERSON_PER_CAR * car_h[foot_y])
        return (mask[foot_y, foot_x] > 0) & (r > 0.35) & (r < 2.6)

    # 1. look
    looks = []

    def packed():
        for f, im in keyframes(video, every_s):
            if max_s is not None and f / meta["native_fps"] > max_s:
                return
            pics = np.zeros((n_pic, SIZE, SIZE, 3), np.uint8)
            for k, px, py, x0, y0, x1, y1, s in pieces:
                _place(pics[k], im, px, py, x0, y0, x1, y1, s)
            looks.append(f)
            yield from pics
    res = net.run(packed(), look_thr)
    t_look = time.time() - t_start
    seeds = []
    for i, f in enumerate(looks):
        B, C, K = [], [], []
        for k, px, py, x0, y0, x1, y1, s in pieces:
            b, c, cl, _ = res[i * n_pic + k]
            cy, cx = (b[:, 1] + b[:, 3]) / 2, (b[:, 0] + b[:, 2]) / 2
            m = (cy >= py) & (cy < py + (y1 - y0) * s) & (cx < px + (x1 - x0) * s)
            if m.any():
                B.append((b[m] - [px, py, px, py]) / s + [x0, y0, x0, y0]); C.append(c[m]); K.append(cl[m])
        if B:
            B, C, K = np.vstack(B), np.concatenate(C), np.concatenate(K)
            m = plausible(B); B, C, K = B[m], C[m], K[m]
            for j in _nms(B, C, np.zeros(len(B)), 0.4):
                seeds.append((f, B[j], float(C[j])))
    # the same spot look after look is a pole or a sign, not someone walking
    cent = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[3] - b[1]] for _, b, _ in seeds]).reshape(-1, 3)
    if len(seeds):
        d = np.hypot(cent[:, None, 0] - cent[None, :, 0], cent[:, None, 1] - cent[None, :, 1])
        same = (d < 0.5 * cent[:, None, 2]).sum(1)
        seeds = [s for s, n in zip(seeds, same) if n < max(5, 0.02 * len(looks))]
    n_seed, all_seeds = len(seeds), seeds

    frames = _Frames(video, step)
    last = meta["duration_s"] * meta["native_fps"]

    def cutouts(jobs):
        for i in range(0, len(jobs), 4):
            pic = np.zeros((SIZE, SIZE, 3), np.uint8)
            for q, (kk, x, y, side) in enumerate(jobs[i:i + 4]):
                im = frames.get(kk * step)
                if im is not None:
                    _place(pic[(q // 2) * CELL:(q // 2 + 1) * CELL, (q % 2) * CELL:(q % 2 + 1) * CELL], im,
                           0, 0, x, y, x + side, y + side, CELL / side)
            yield pic

    def from_cutouts(jobs, res):
        for j, (kk, x, y, side) in enumerate(jobs):
            b, c, cl, car = res[j // 4]
            q, s = j % 4, CELL / side
            ox, oy = (q % 2) * CELL, (q // 2) * CELL
            cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
            m = (cx >= ox) & (cx < ox + CELL) & (cy >= oy) & (cy < oy + CELL)
            bb = (b[m] - [ox, oy, ox, oy]) / s + [x, y, x, y]
            p = plausible(bb)
            yield list(zip(bb[p], c[m][p], cl[m][p], car[m][p]))

    # 2. confirm: one picture per seed (0.8 s and 0.4 s before and after). Still there, and moving?
    off = [int(round(o * fps)) for o in (-0.8, -0.4, 0.4, 0.8)]
    jobs = []
    for f, b, _ in seeds:
        side, k = 8 * max(b[3] - b[1], 12.0), int(round(f / step))
        jobs += [(max(0, k + o), (b[0] + b[2] - side) / 2, (b[1] + b[3] - side) / 2, side) for o in off]
    got = list(from_cutouts(jobs, net.run(cutouts(jobs), 0.2)))
    moving = []
    for i, (f, b, c) in enumerate(seeds):
        h, c0 = max(b[3] - b[1], 12.0), np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        near = []
        for v in got[4 * i:4 * i + 4]:
            d = [(np.hypot((q[0] + q[2]) / 2 - c0[0], (q[1] + q[3]) / 2 - c0[1]), q) for q, *_ in v]
            d = [x for x in d if x[0] < 5 * h]
            if d:
                q = min(d, key=lambda x: x[0])[1]
                near.append([(q[0] + q[2]) / 2, (q[1] + q[3]) / 2])
        if len(near) >= 2:
            near = np.array(near + [c0])
            if np.hypot(*(near.max(0) - near.min(0))) > 0.3 * h:
                moving.append((f, b, c))
    seeds = moving
    t_confirm = time.time() - t_start - t_look

    # 3. follow, in rounds; each round looks 2 s before and after every open seed
    dets, done = {}, set()
    half = int(round(2.0 * fps))
    queue = [(int(round(f / step)), b) for f, b, _ in seeds]
    for _ in range(12):
        jobs = []
        for k, b in queue:
            cx, cy, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[3] - b[1], 12.0)
            key = (k // half, int(cx // (3 * h)), int(cy // (3 * h)))
            if key in done:
                continue
            done.add(key)
            side = 10 * h
            jobs += [(kk, cx - side / 2, cy - side / 2, side) for kk in range(max(0, k - half), k + half + 1) if kk * step < last]
        if not jobs:
            break
        jobs.sort(key=lambda j: j[0])

        res = net.run(cutouts(jobs), 0.12)
        fresh: dict = {}
        for kk, v in zip((j[0] for j in jobs), from_cutouts(jobs, res)):
            if v:
                fresh.setdefault(kk, []).extend(v)
        for kk, v in fresh.items():
            dets.setdefault(kk, []).extend(v)
        # keep following anyone still visible at the edge of their window
        queue = [(kk, b) for kk, v in fresh.items() for b, c, *_ in v
                 if c > 0.3 and (kk + half // 2 not in dets or kk - half // 2 not in dets)]
        queue = queue[::2]

    # 4. track, then keep what moves
    rows, tr, prev = [], Tracker(fps, lost_seconds=1.6, high=0.35, low=0.12, new_track=0.35, match_iou=0.1), None
    for kk in sorted(dets):
        if prev is not None:
            for _ in range(min(kk - prev - 1, 12)):
                tr.update(Detections.empty())
        B, C, K, V = (np.array(v) for v in zip(*dets[kk]))
        i = _nms(B, C, K)
        d = merge_riders(Detections(B[i].astype(float), C[i].astype(float), [list(COCO_IDS.values())[K[j]] for j in i]))
        for r in tr.update(d):
            on = np.hypot((B[:, 0] + B[:, 2] - r["x1"] - r["x2"]) / 2, B[:, 3] - r["y2"]) < 0.3 * (r["y2"] - r["y1"])
            r.update(frame=kk * step, t=round(kk * step / meta["native_fps"], 4), car=float(V[on].max()) if on.any() else 0.0)
            rows.append(r)
        prev = kk
    raw = pd.DataFrame(rows)
    if debug is not None:
        debug.update(raw=raw, seeds=all_seeds, confirmed=seeds, dets=dets)
    people = keep_moving(raw, tracks, fps)
    people.to_csv(run / "people.csv", index=False)
    info = {"looks": len(looks), "look_every_s": every_s, "pictures_per_look": n_pic, "person_px": round(target, 1), "seeds": n_seed, "confirmed": len(seeds),
            "follow_cutouts": len(done) * (2 * half + 1), "tracks": int(people.track_id.nunique()) if len(people) else 0,
            "by_class": people.drop_duplicates("track_id").cls.value_counts().to_dict() if len(people) else {},
            "look_s": round(t_look, 1), "confirm_s": round(t_confirm, 1), "total_s": round(time.time() - t_start, 1), "device": net.device}
    (run / "people.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if verbose:
        print(f"  {info}", flush=True)
    return info


COLS = ["frame", "t", "track_id", "cls", "conf", "x1", "y1", "x2", "y2", "replaces"]
ID_BASE = 1_000_000                     # people get their own ID range, so they never clash with vehicle IDs


def _frame_speed(g: pd.DataFrame) -> np.ndarray:
    """Speed at each frame in body heights per second (walking is about 0.5 to 1)."""
    h, t, n = (g.y2 - g.y1).to_numpy(), g.t.to_numpy(), len(g)
    if n < 3:
        return np.zeros(n)
    x, y = ((g.x1 + g.x2) / 2).to_numpy(), g.y2.to_numpy()
    a, b = np.maximum(np.arange(n) - 2, 0), np.minimum(np.arange(n) + 3, n - 1)      # about one second around it
    return np.hypot(x[b] - x[a], y[b] - y[a]) / np.maximum(t[b] - t[a], 1e-6) / ((h[a] + h[b]) / 2)


def _travel(g: pd.DataFrame) -> float:
    """Furthest the person got, in body heights: medians of short stretches, so
    box jitter does not count and a long wait does not hide a later ride."""
    k = max(1, len(g) // 4) if len(g) < 12 else 4
    q = np.arange(len(g)) // k
    x = pd.Series(((g.x1 + g.x2) / 2).to_numpy()).groupby(q).median().to_numpy()
    y = pd.Series(g.y2.to_numpy()).groupby(q).median().to_numpy()
    return float(np.hypot(x[:, None] - x[None], y[:, None] - y[None]).max() / (g.y2 - g.y1).median())


def _kind(g: pd.DataFrame, speed: float) -> str:
    """Pedestrian, cyclist or motorcycle, from the detector's votes and the speed.
    COCO often calls a walker with a bag or a long coat a bike; speed settles it."""
    w = g.groupby("cls").conf.sum()
    share = (w / w.sum()).to_dict()
    moto, bike = share.get("motorcycle", 0.0), share.get("cyclist", 0.0)
    if moto >= 0.5 and (speed >= 1.5 or (moto > 0.95 and len(g) >= 20 and g.conf.median() > 0.55)):
        return "motorcycle"
    if bike + moto >= 0.35 and speed >= 1.5:
        return "cyclist"
    return "pedestrian"


def merge_doubles(p: pd.DataFrame) -> pd.DataFrame:
    """A rider can be tracked twice, as a person and as a bike. Join tracks that
    stay on top of each other; the surer box wins in each frame."""
    p = p.sort_values(["track_id", "frame"]).reset_index(drop=True)
    info = {i: g.set_index("frame") for i, g in p.groupby("track_id")}
    to = {i: i for i in info}
    order = sorted(info, key=lambda i: -len(info[i]))
    for n, i in enumerate(order):
        if to[i] != i:
            continue
        for j in order[n + 1:]:
            if to[j] != j:
                continue
            a, b = info[i], info[j]
            both = a.index.intersection(b.index)
            if len(both) < max(3, 0.5 * len(b)):
                continue
            a, b = a.loc[both], b.loc[both]
            d = np.hypot((a.x1 + a.x2 - b.x1 - b.x2) / 2, (a.y1 + a.y2 - b.y1 - b.y2) / 2) / (a.y2 - a.y1)
            side = ((a.x1 + a.x2 - b.x1 - b.x2).abs() / 2 / (a.x2 - a.x1)).median()
            if d.median() < 0.8 and side < 0.6:            # two people side by side are further apart than this
                to[j] = i
    p["track_id"] = p.track_id.map(to)
    return p.sort_values("conf", ascending=False).drop_duplicates(["track_id", "frame"]).sort_values(["track_id", "frame"])


def link_gaps(p: pd.DataFrame, wait_s: float = 15.0, walk_s: float = 3.0) -> pd.DataFrame:
    """Join pieces of one person's track: the same spot after a wait of up to
    `wait_s`, or where their speed says they should be within `walk_s`."""
    ends = []
    for i, g in p.groupby("track_id"):
        g = g.sort_values("frame")
        x, y, t = ((g.x1 + g.x2) / 2).to_numpy(), g.y2.to_numpy(), g.t.to_numpy()
        k = min(5, len(g) - 1)
        v = np.array([x[-1] - x[-1 - k], y[-1] - y[-1 - k]]) / (t[-1] - t[-1 - k]) if k else np.zeros(2)
        ends.append((i, t[0], t[-1], np.array([x[0], y[0]]), np.array([x[-1], y[-1]]), v, float((g.y2 - g.y1).median())))
    pairs = []
    for a in ends:
        for b in ends:
            dt = b[1] - a[2]
            if a[0] == b[0] or not 0 < dt <= wait_s or not 0.6 < a[6] / b[6] < 1.6:
                continue
            h = (a[6] + b[6]) / 2
            still, ahead = np.hypot(*(b[3] - a[4])) / h, np.hypot(*(b[3] - a[4] - a[5] * dt)) / h
            if still < 0.8 or (dt <= walk_s and ahead < 1.2):
                pairs.append((dt, a[0], b[0]))
    nxt, prv = {}, {}
    for _, a, b in sorted(pairs):
        if a not in nxt and b not in prv:
            nxt[a] = b; prv[b] = a
    root = {}
    for i in (e[0] for e in ends):
        j = i
        while j in prv:
            j = prv[j]
        root[i] = j
    return p.assign(track_id=p.track_id.map(root)).sort_values(["track_id", "frame"])


def keep_moving(p: pd.DataFrame, vehicles: pd.DataFrame, fps: float, min_hits: int = 6, min_conf: float = 0.35,
                min_move: float = 0.9) -> pd.DataFrame:
    """Drop short, unsure and still tracks, cars that look like motorcycles (night
    headlights), and people who are inside a vehicle.

    `replaces` is the vehicle track that was really this rider (a motorcycle or
    bicycle the main detector called a car); 0 if there is none."""
    if p.empty:
        return pd.DataFrame(columns=COLS)
    p = link_gaps(merge_doubles(p))
    veh = {f: g for f, g in vehicles[vehicles.frame.isin(p.frame)].groupby("frame")}
    out = []
    for tid, g in p.groupby("track_id"):
        if len(g) < min_hits or g.conf.quantile(0.6) < min_conf:
            continue
        travel = _travel(g)
        if travel < min_move:
            continue
        sp = _frame_speed(g)
        m = g[sp > 0.2]                                    # judge them while they move, not while they wait
        if len(m) < 5:
            continue
        speed = float(np.quantile(sp[sp > 0.2], 0.8))
        like_car = float(m.car.median()) / max(float(m.conf.median()), 1e-6) if "car" in m else 0.0
        if like_car > 0.6 or (like_car > 0.25 and not (speed > 2.5 and travel > 8)):
            continue
        cls = _kind(g[sp > max(0.2, 0.6 * speed)], speed)     # a bike shows best while it is being ridden
        if cls == "pedestrian" and speed > 2.6:            # nobody on foot: a shadow or a light sweeping past
            continue
        inside, ratio = {}, {}
        for r in m.itertuples():
            v = veh.get(r.frame)
            if v is None:
                continue
            x, y = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
            for q in v[(v.x1 <= x) & (v.x2 >= x) & (v.y1 <= y) & (v.y2 >= y)].itertuples():
                inside[q.track_id] = inside.get(q.track_id, 0) + 1
                ratio.setdefault(q.track_id, []).append((q.x2 - q.x1) * (q.y2 - q.y1) / max((r.x2 - r.x1) * (r.y2 - r.y1), 1))
        rep = 0
        if inside:
            vid = max(inside, key=inside.get)
            if inside[vid] > 0.5 * len(m):
                if np.median(ratio[vid]) > 2.5:            # a much bigger box moving with them: driver or passenger
                    continue
                rep = int(vid)
        out.append(g.assign(track_id=ID_BASE + int(tid), cls=cls, replaces=rep))
    return pd.concat(out)[COLS].reset_index(drop=True) if out else pd.DataFrame(columns=COLS)


def run_people(inputs: list[str], site_path: str, runs: str, every_s: float = 4.0, device: str | None = None,
               max_videos: int | None = None) -> None:
    """All videos, one after another. Safe to stop and restart: finished videos are skipped."""
    from .batch import list_videos, run_dir
    from .site import SiteConfig
    site = SiteConfig.load(site_path)
    videos = list_videos(inputs)
    ready = [v for v in videos if (run_dir(Path(runs), v) / "meta.json").exists()]
    if len(ready) < len(videos):
        print(f"{len(videos) - len(ready)} videos have no finished run folder in {runs}; skipping them.")
    todo = [v for v in ready if not (run_dir(Path(runs), v) / "people.json").exists()]
    print(f"{len(videos)} videos, {len(ready) - len(todo)} already done, {len(todo)} to do.")
    todo = todo[:max_videos]
    if not todo:
        return
    net = make_people_net(device)
    print(f"Running on {net.device}.")
    t0, hours, failed = time.time(), 0.0, []
    for i, v in enumerate(todo, 1):
        rd = run_dir(Path(runs), v)
        try:
            info = find_people(v, site, rd, net, every_s, verbose=False)
        except Exception as e:                      # one bad file must not end an overnight run
            failed.append(v.name); print(f"[{i}/{len(todo)}] {v.name}: FAILED ({e})", flush=True)
            continue
        hours += json.loads((rd / "meta.json").read_text(encoding="utf-8"))["duration_s"] / 3600
        left = (time.time() - t0) / i * (len(todo) - i) / 3600
        print(f"[{i}/{len(todo)}] {v.name}: {info['by_class'] or 'nobody'} in {info['total_s']:.0f} s, "
              f"about {left:.1f} h left", flush=True)
    el = time.time() - t0
    if hours:
        print(f"Done: {hours:.1f} h of video in {el / 3600:.2f} h ({el / hours:.0f} s per hour of video).")
    if failed:
        print("Failed (run the same command again to retry): " + ", ".join(failed))
