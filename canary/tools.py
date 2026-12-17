"""Interactive helpers that need a screen (OpenCV windows).

calibrate    click 4+ ground points on a frame, then type their map coordinates
zones        draw named approach/crosswalk polygons on a frame
mask         draw the road-surface mask (detections outside it are ignored)
scale        click the two ends of a lane dash to check the calibration (should read ~10 ft)
frames       save sample frames for labeling (detector fine-tuning)
flag         watch video and press SPACE whenever you see a near-miss (human ground truth)
review       step through CANARY's PET conflicts on the video and mark each real / not real
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .site import SiteConfig

WIN = "CANARY"


def _first_frame(video: str, at_s: float = 1.0):
    import cv2
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, at_s * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise FileNotFoundError(f"Cannot read a frame from {video}")
    return frame


def _fit(frame, max_w=1600, max_h=900):
    s = min(1.0, max_w / frame.shape[1], max_h / frame.shape[0])
    return s


def _click_points(frame, title: str, prompt: str, closed: bool = False) -> list:
    """Collect clicks. Enter/SPACE = done, Backspace/u = undo, Esc = cancel."""
    import cv2
    s = _fit(frame)
    pts: list = []

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append([x / s, y / s])

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    print(prompt)
    while True:
        img = cv2.resize(frame, None, fx=s, fy=s)
        for i, (u, v) in enumerate(pts):
            cv2.circle(img, (int(u * s), int(v * s)), 5, (0, 255, 255), -1)
            cv2.putText(img, str(i + 1), (int(u * s) + 6, int(v * s) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if len(pts) > 1:
            poly = (np.array(pts) * s).astype(np.int32)
            cv2.polylines(img, [poly], closed, (0, 200, 0), 2)
        cv2.putText(img, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(WIN, img)
        k = cv2.waitKey(30) & 0xFF
        if k in (13, 32):
            break
        if k in (8, ord("u")) and pts:
            pts.pop()
        if k == 27:
            pts = []
            break
    cv2.destroyWindow(WIN)
    return pts


def calibrate(video: str, site_path: str) -> None:
    """Pick ground points you can find on a map (crosswalk corners, stop-bar ends,
    lane-line ends). Use at least 4, spread over the whole area, not in a line."""
    site = SiteConfig.load(site_path) if Path(site_path).exists() else SiteConfig(site_id=Path(site_path).stem)
    frame = _first_frame(video)
    pts = _click_points(frame, "Click 4-8 ground points, then ENTER",
                        "Click ground points (road paint corners work best). ENTER when done, u = undo.")
    if len(pts) < 4:
        print("Need at least 4 points; nothing saved."); return
    latlon = input("\nEnter map positions as latitude/longitude from Google Maps? [Y/n] ").strip().lower() != "n"
    print("For each point type " + ("lat, lon  (Google Maps: right-click the spot, click the numbers to copy)"
                                    if latlon else "x, y in meters (x = east, y = north)"))
    world = []
    for i in range(len(pts)):
        while True:
            raw = input(f"  point {i + 1}: ").replace(" ", "")
            try:
                a, b = map(float, raw.split(","))
                world.append([a, b]); break
            except ValueError:
                print("    format: 36.8123,-76.0456" if latlon else "    format: 12.5,-3.0")
    site.image_points, site.world_points, site.world_points_are_latlon = pts, world, bool(latlon)
    site.image_size = [frame.shape[1], frame.shape[0]]
    H = site.homography()
    site.save(site_path)
    print(f"\nSaved {site_path}. Calibration error (RMSE at your points): {H.rmse_m:.2f} m")
    if H.rmse_m > 0.5:
        print("That is high: re-check the coordinates, use points on the flat road surface, and spread them out.")
    print("Next: run `canary scale` and click both ends of one lane dash; it should read about 10 ft.")


def zones(video: str, site_path: str) -> None:
    site = SiteConfig.load(site_path)
    frame = _first_frame(video)
    print("Draw one polygon per approach (name them N, S, E, W) and per crosswalk (XW_N, ...).")
    while True:
        poly = _click_points(frame, "Click polygon corners, ENTER to finish (ESC = stop)",
                             "Click the corners of a zone on the road. ENTER to finish it.", closed=True)
        if len(poly) < 3:
            break
        name = input("  zone name (blank = discard): ").strip()
        if name:
            site.zones[name] = [[round(u, 1), round(v, 1)] for u, v in poly]
        if input("  another zone? [y/N] ").strip().lower() != "y":
            break
    site.save(site_path)
    print(f"Saved {len(site.zones)} zones to {site_path}")


def mask(video: str, site_path: str) -> None:
    """Draw polygons covering every road surface a road user can use: all
    approach lanes, the intersection box, crosswalks and sidewalks you want
    counted. Leave out parking lots, signal heads, poles and sky. Detections
    whose bottom-center falls outside every polygon are ignored."""
    site = SiteConfig.load(site_path)
    frame = _first_frame(video)
    polys = []
    print("Outline the road surface. Several polygons are fine (one per leg, for example).")
    while True:
        poly = _click_points(frame, f"Road mask polygon {len(polys) + 1}: click corners, ENTER (ESC = stop)",
                             "Click around a road area. ENTER to finish it.", closed=True)
        if len(poly) < 3:
            break
        polys.append([[round(u, 1), round(v, 1)] for u, v in poly])
        if input("  another polygon? [y/N] ").strip().lower() != "y":
            break
    if not polys:
        print("No polygon drawn; mask unchanged."); return
    site.road_mask = polys
    site.save(site_path)
    print(f"Saved a road mask with {len(polys)} polygon(s) to {site_path}")


def scale(video: str, site_path: str) -> None:
    site = SiteConfig.load(site_path)
    H = site.homography()
    frame = _first_frame(video)
    while True:
        pts = _click_points(frame, "Click both ends of a lane dash, ENTER", "Click two points on the road. ESC to quit.")
        if len(pts) != 2:
            break
        w = H.to_world(np.array(pts))
        d = float(np.hypot(*(w[1] - w[0])))
        print(f"  distance: {d:.2f} m = {d * 3.28084:.1f} ft   (standard dash = 10 ft, dash + gap = 40 ft)")


def frames(video: str, out_dir: str, every_s: float = 10.0, max_frames: int = 400) -> None:
    """Save frames for labeling. These contain people: keep them on team devices
    only and delete them after the detector is trained."""
    import cv2
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(every_s * fps))
    saved = 0
    for f in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            break
        cv2.imwrite(str(out / f"{Path(video).stem}_{f:07d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        saved += 1
        if saved >= max_frames:
            break
    cap.release()
    print(f"Saved {saved} frames to {out}")


def flag(video: str, out_csv: str, speed: float = 1.0) -> None:
    """Human ground truth: press SPACE each time you see a near-miss; q to quit.
    Keys while playing: SPACE flag, p pause, +/- speed."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    rows, paused, f = [], False, 0
    print("SPACE = near-miss happened just now   p = pause   +/- = speed   q = quit")
    frame = None
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            f += 1
        s = _fit(frame)
        img = cv2.resize(frame, None, fx=s, fy=s)
        cv2.putText(img, f"t={f / fps:7.1f}s  flags={len(rows)}  speed={speed:.1f}x", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(WIN, img)
        k = cv2.waitKey(max(1, int(1000 / fps / speed))) & 0xFF
        if k == ord(" "):
            rows.append({"t": round(f / fps, 2)}); print(f"  flagged at {f / fps:.1f}s")
        elif k == ord("p"):
            paused = not paused
        elif k in (ord("+"), ord("=")):
            speed = min(speed * 1.5, 8)
        elif k == ord("-"):
            speed = max(speed / 1.5, 0.25)
        elif k == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()
    pd.DataFrame(rows, columns=["t"]).to_csv(out_csv, index=False)
    print(f"Saved {len(rows)} flags to {out_csv}")


def review(video: str, run_dir: str, site_path: str, out_csv: str | None = None, max_pet: float = 3.0) -> None:
    """Show each PET conflict (3 s before to 2 s after) with both road users boxed.
    y = real near-miss, n = not a conflict (tracking error etc.), r = replay, q = quit."""
    import cv2
    run = Path(run_dir)
    pet = pd.read_csv(run / "conflicts_pet.csv")
    pet = pet[pet["pet_s"] <= max_pet].sort_values("pet_s")
    tracks = pd.read_csv(run / "tracks.csv")
    out_csv = out_csv or str(run / "review.csv")
    done = pd.read_csv(out_csv) if Path(out_csv).exists() else pd.DataFrame(columns=["first_id", "second_id", "label"])
    seen = set(zip(done["first_id"], done["second_id"]))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    rows = done.to_dict("records")
    for _, c in pet.iterrows():
        if (c["first_id"], c["second_id"]) in seen:
            continue
        ids = {int(c["first_id"]) // 100: (0, 0, 255), int(c["second_id"]) // 100: (255, 128, 0)}
        while True:
            f0, f1 = int((c["t"] - 3) * fps), int((c["t"] + 2) * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(f0, 0))
            for f in range(max(f0, 0), f1):
                ok, img = cap.read()
                if not ok:
                    break
                near = tracks[(tracks["frame"] - f).abs() <= 1]
                for _, b in near[near["track_id"].isin(ids)].iterrows():
                    cv2.rectangle(img, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), ids[b.track_id], 3)
                s = _fit(img)
                img = cv2.resize(img, None, fx=s, fy=s)
                cv2.putText(img, f"PET {c['pet_s']:.2f}s  {c['type']}  y/n/r/q", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow(WIN, img); cv2.waitKey(int(1000 / fps))
            k = cv2.waitKey(0) & 0xFF
            if k in (ord("y"), ord("n")):
                rows.append({"first_id": c["first_id"], "second_id": c["second_id"], "label": chr(k)}); break
            if k == ord("q"):
                pd.DataFrame(rows).to_csv(out_csv, index=False); cap.release(); cv2.destroyAllWindows()
                print(f"Saved {len(rows)} reviews to {out_csv}"); return
    pd.DataFrame(rows).to_csv(out_csv, index=False); cap.release(); cv2.destroyAllWindows()
    print(f"Saved {len(rows)} reviews to {out_csv}")
