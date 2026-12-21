"""Step 1 of the pipeline: video -> tracks.csv (pixels) + quality.csv.

Video is read frame by frame and never written anywhere. Only box
coordinates, classes and image-quality numbers are saved.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .site import SiteConfig


def frame_quality(gray: np.ndarray, ref_small: np.ndarray | None):
    """Brightness, sharpness (variance of Laplacian) and camera shift in pixels
    versus the first frame. Used to flag periods that should not be trusted."""
    import cv2
    small = cv2.resize(gray, (320, int(320 * gray.shape[0] / gray.shape[1])))
    sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
    shift = float("nan")
    if ref_small is not None:
        (dx, dy), _ = cv2.phaseCorrelate(np.float32(ref_small), np.float32(small))
        shift = float(np.hypot(dx, dy) * gray.shape[1] / 320)
    return float(small.mean()), sharp, shift, small


def process_video(video: str | Path, site: SiteConfig, out_dir: str | Path, detector=None,
                  start_s: float = 0.0, max_s: float | None = None, verbose: bool = True,
                  batch: int | None = None, overlap: bool = True) -> Path:
    import cv2
    from .detect import StaticFilter, build_detector, keep_on_road
    from .track import Tracker

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {video}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if site.image_size and width and list(site.image_size) != [width, height]:
        print(f"WARNING: video is {width}x{height} but calibration used {site.image_size}. "
              "Calibrate on a frame from this camera setting.")
    stride = max(1, int(round(native_fps / site.process_fps)))
    fps = native_fps / stride
    detector = detector or build_detector(site.detector)
    tracker = Tracker(fps)
    floor = (site.detector or {}).get("threshold", 0.1)
    if floor > tracker.low + 1e-9:
        print(f"WARNING: detector threshold {floor} is above the tracker's low-confidence floor {tracker.low}. "
              f"ByteTrack's second round (used to keep half-hidden road users tracked) will only see "
              f"{floor}-{tracker.high} detections. Set \"threshold\": {tracker.low} in the site file.")
    static = StaticFilter.from_config(getattr(site, "static_filter", None))
    road = getattr(site, "road_mask", None) or []
    if not road and verbose:
        print("Note: no road mask in the site file; boxes off the road (parked cars, signal heads) are kept. "
              "Draw one with: python -m canary mask <video> <site>")

    first = int(start_s * native_fps)
    last = n_frames if max_s is None else min(n_frames or 10**12, first + int(max_s * native_fps))
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)

    rows, qrows = [], []
    t0 = time.time()
    quality_every = max(1, int(round(fps)))  # about once per second
    # Frames per detector call: 1 on a CPU; 4-16 on a GPU ("batch" in the site's
    # "detector" settings, or --batch). Tracking still runs frame by frame, in order.
    batch = max(1, int(batch or (site.detector or {}).get("batch", 1)))
    many = hasattr(detector, "detect_many")
    state = {"ref": None, "processed": 0}

    def detect(buf):
        if many:
            try:
                return detector.detect_many([b[2] for b in buf], batch)
            except TypeError:                          # a detector without the batch argument
                return detector.detect_many([b[2] for b in buf])
        return [detector(b[2]) for b in buf]

    def post(buf, dets):
        """Road mask, scenery filter, tracking and image quality, strictly in frame order."""
        for (fi, t, frame), det_raw in zip(buf, dets):
            det = static(keep_on_road(det_raw, road), t)
            for r in tracker.update(det):
                r.update(frame=fi, t=round(t, 4))
                rows.append(r)
            if state["processed"] % quality_every == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                b, s, sh, small = frame_quality(gray, state["ref"])
                state["ref"] = small if state["ref"] is None else state["ref"]
                qrows.append({"t": round(t, 3), "brightness": b, "sharpness": s, "shift_px": sh,
                              "n_det_raw": len(det_raw), "n_det": len(det)})
            state["processed"] += 1
            if verbose and state["processed"] % 200 == 0:
                done = (fi - first) / max(1, (last - first))
                el = time.time() - t0
                eta = el / max(done, 1e-6) - el if last < 10**12 else float("nan")
                print(f"  {t:8.1f}s video  {state['processed'] / el:5.1f} frames/s  ETA {eta / 60:5.1f} min", flush=True)

    def batches():
        """Frames to process, `batch` at a time (every stride-th frame; the others are skipped undecoded)."""
        idx, buf = first, []
        while idx < last:
            if not cap.grab():
                break
            if (idx - first) % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                buf.append((idx, idx / native_fps, frame))
                if len(buf) >= batch:
                    yield buf; buf = []
            idx += 1
        state["end"] = idx
        if buf:
            yield buf

    if overlap:
        # Three stages at once: reading video (thread), the detector (here) and tracking (thread).
        # The detector waits less for the CPU work around it. Results are identical to overlap=False.
        import queue
        import threading
        q_in, q_out, err = queue.Queue(maxsize=3), queue.Queue(maxsize=3), []

        def reader():
            try:
                for b in batches():
                    q_in.put(b)
            except BaseException as e:
                err.append(e)
            q_in.put(None)

        def writer():
            while (item := q_out.get()) is not None:
                if not err:
                    try:
                        post(*item)
                    except BaseException as e:
                        err.append(e)
        th = [threading.Thread(target=reader, daemon=True), threading.Thread(target=writer, daemon=True)]
        for x in th:
            x.start()
        ended = False
        try:
            while not err:
                b = q_in.get()
                if b is None:
                    ended = True
                    break
                q_out.put((b, detect(b)))
        except BaseException as e:                     # detector failed (or Ctrl+C): stop the other two cleanly
            err.append(e)
        finally:
            while not ended:                           # let the reader finish so it is not left blocked
                ended = q_in.get() is None
            q_out.put(None)
            for x in th:
                x.join()
        if err:
            raise err[0]
    else:
        for b in batches():
            post(b, detect(b))
    idx = state.get("end", first)
    processed = state["processed"]
    cap.release()

    cols = ["frame", "t", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"]
    pd.DataFrame(rows, columns=cols).to_csv(out / "tracks.csv", index=False)
    pd.DataFrame(qrows).to_csv(out / "quality.csv", index=False)
    meta = {"video": Path(video).name, "site_id": site.site_id, "native_fps": native_fps, "stride": stride,
            "fps": fps, "start_s": start_s, "duration_s": (idx - first) / native_fps,
            "frame_size": [width, height], "detector": site.detector,
            "processed_frames": processed, "wall_time_s": round(time.time() - t0, 1), "batch": batch,
            "road_mask_polygons": len(road), "static_suppressed": static.n_suppressed,
            "static_boxes": [[round(float(v), 1) for v in b] for b in static.static_boxes()]}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if verbose:
        print(f"Wrote {len(rows)} track rows from {processed} frames to {out}")
    return out
