"""Synthetic signalized intersection, for testing the pipeline before real footage exists.

It simulates a 4-leg intersection with a two-phase signal, through/left/right
vehicles, permissive left turns that yield to opposing traffic (some drivers
accept short gaps, which creates near-misses), cyclists, and pedestrians on
crosswalks. Road users are then "filmed" by a virtual camera: ground points are
projected to pixels with a homography, turned into boxes, jittered and
occasionally dropped, exactly like detector output.

This is NOT evidence that CANARY works on real video. It only checks that the
code runs end to end and that the math recovers what was simulated.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .site import SiteConfig

LANE = 1.8      # lane center offset from road centerline (m)
BOX = 10.0      # intersection half-size (m)
APPROACH = 70.0  # path start distance (m)
DIRS = {"S": np.array([0.0, 1.0]), "N": np.array([0.0, -1.0]), "W": np.array([1.0, 0.0]), "E": np.array([-1.0, 0.0])}
PHASE = {"S": "NS", "N": "NS", "W": "EW", "E": "EW"}   # approach name = side the road user comes from
OPPOSING = {"S": "N", "N": "S", "W": "E", "E": "W"}


def _right(d):
    return np.array([d[1], -d[0]])


def _line_intersect(p, d, q, e):
    A = np.column_stack([d, -e])
    s, _ = np.linalg.solve(A, q - p)
    return p + s * d


def vehicle_path(app: str, turn: str, offset: float = LANE, step: float = 0.25) -> tuple[np.ndarray, float, float]:
    """Polyline for a movement, plus arc-length where the turn starts and ends."""
    d = DIRS[app]; r = _right(d)
    start = -APPROACH * d + offset * r
    p0 = -BOX * d + offset * r
    if turn == "through":
        end = APPROACH * d + offset * r
        n = int(np.hypot(*(end - start)) / step)
        pts = start + np.linspace(0, 1, n)[:, None] * (end - start)
        return pts, APPROACH - BOX, APPROACH + BOX
    de = r if turn == "right" else -r
    re = _right(de)
    p2 = BOX * de + offset * re
    p1 = _line_intersect(p0, d, p2, de)
    s = np.linspace(0, 1, 60)[:, None]
    curve = (1 - s) ** 2 * p0 + 2 * (1 - s) * s * p1 + s ** 2 * p2
    a = start + np.linspace(0, 1, int((APPROACH - BOX) / step))[:, None] * (p0 - start)
    end = p2 + (APPROACH - BOX) * de
    b = p2 + np.linspace(0, 1, int((APPROACH - BOX) / step))[:, None] * (end - p2)
    pts = np.vstack([a, curve[1:], b[1:]])
    s_curve = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    return pts, APPROACH - BOX, s_curve[len(a) + len(curve) - 2]


def crosswalk_path(leg: str, from_right: bool, step: float = 0.25) -> np.ndarray:
    """Pedestrian path across leg `leg` (the road coming from that side), 2 m outside the box."""
    d = -DIRS[leg]                      # points outward along that leg
    r = _right(d)
    c = (BOX + 2.0) * d
    a, b = c - 9 * r, c + 9 * r
    if from_right:
        a, b = b, a
    n = int(18 / step)
    return a + np.linspace(0, 1, n)[:, None] * (b - a)


def time_profile(pts: np.ndarray, v_cruise: float, v_turn: float | None, s_turn: tuple | None,
                 stop_s: float | None = None, wait: float = 0.0, a_max: float = 2.5, d_max: float = 2.5):
    """Arc length -> time, with speed limits on the curve, accel/decel limits and an optional stop."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    vmax = np.full(len(s), v_cruise)
    if v_turn and s_turn:
        vmax[(s >= s_turn[0]) & (s <= s_turn[1])] = v_turn
    if stop_s is not None:
        vmax[np.argmin(np.abs(s - stop_s))] = 0.0
    v = vmax.copy()
    v[0] = v_cruise
    ds = np.diff(s)
    for i in range(1, len(s)):        # acceleration limit forward
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * a_max * ds[i - 1]))
    for i in range(len(s) - 2, -1, -1):  # deceleration limit backward
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * d_max * ds[i]))
    vm = np.maximum(0.5 * (v[1:] + v[:-1]), 0.2)
    t = np.r_[0, np.cumsum(ds / vm)]
    if stop_s is not None and wait > 0:
        t[s > stop_s] += wait
    return s, t


def simulate(minutes: float = 20, seed: int = 0, veh_per_hour_per_approach: float = 450,
             peds_per_hour_per_crosswalk: float = 60, cyclists_per_hour: float = 20, aggressive_share: float = 0.15,
             dt: float = 0.1) -> pd.DataFrame:
    """World trajectories (track_id, cls, t, x, y) of a simulated session."""
    rng = np.random.default_rng(seed)
    T = minutes * 60
    cycle, green = 60.0, 27.0
    phase_start = {"NS": 0.0, "EW": 30.0}

    def green_times(phase, t_min, t_max, rate_h):
        out, t = [], t_min
        while True:
            t += rng.exponential(3600 / rate_h)
            if t > t_max:
                return out
            c0 = np.floor((t - phase_start[phase]) / cycle) * cycle + phase_start[phase]
            if c0 <= t < c0 + green - 2:      # arrives at the box during green
                out.append(t)

    agents = []
    tid = 1
    # through and right/left vehicles; left turners decided after through traffic is known
    pending_left = []
    for app in DIRS:
        rate = veh_per_hour_per_approach * cycle / green  # demand served during green
        for t_box in green_times(PHASE[app], 5, T - 10, rate):
            turn = str(rng.choice(["through", "left", "right"], p=[0.7, 0.15, 0.15]))
            cls = str(rng.choice(["car", "truck", "bus"], p=[0.9, 0.07, 0.03]))
            v = float(np.clip(rng.normal(13.0, 1.8), 8, 20))
            if turn == "left":
                pending_left.append((app, t_box, cls, v)); continue
            pts, s0, s1 = vehicle_path(app, turn)
            s, tt = time_profile(pts, v, 7.0 if turn == "right" else None, (s0, s1))
            off = t_box - np.interp(s0, s, tt)
            agents.append({"id": tid, "cls": cls, "pts": pts, "s": s, "t": tt + off, "app": app, "turn": turn}); tid += 1

    def pass_times(app_list, point, radius=3.0):
        out = []
        for a in agents:
            if a["app"] in app_list and a["turn"] == "through":
                d = np.hypot(*(a["pts"] - point).T)
                if d.min() < radius:
                    out.append(float(np.interp(a["s"][np.argmin(d)], a["s"], a["t"])))
        return np.array(sorted(out))

    for app, t_box, cls, v in pending_left:
        pts, s0, s1 = vehicle_path(app, "left")
        opp_d = DIRS[OPPOSING[app]]
        lane0 = LANE * _right(opp_d)                      # a point on the opposing through lane
        rel = pts - lane0
        dist_to_lane = np.abs(opp_d[0] * rel[:, 1] - opp_d[1] * rel[:, 0])
        s, tt = time_profile(pts, v, 6.0, (s0, s1))
        on_curve = (s >= s0) & (s <= s1)
        conflict_pt = pts[np.argmin(np.where(on_curve, dist_to_lane, np.inf))]
        # gap the driver accepts
        gap = rng.uniform(0.8, 2.2) if rng.random() < aggressive_share else rng.normal(4.5, 0.8)
        off = t_box - np.interp(s0, s, tt)
        s_c = s[np.argmin(np.hypot(*(pts - conflict_pt).T))]
        t_c = np.interp(s_c, s, tt) + off
        opp = pass_times([OPPOSING[app]], conflict_pt)
        wait, t_try = 0.0, t_c
        for _ in range(50):
            clash = opp[(opp > t_try - gap) & (opp < t_try + gap)]
            if len(clash) == 0:
                break
            t_try = clash.max() + gap
        if t_try > t_c:
            stop_s = s0 + 4.0
            s, tt = time_profile(pts, v, 6.0, (s0, s1), stop_s=stop_s)
            # extend the wait so the vehicle reaches the conflict point at t_try
            base = np.interp(s_c, s, tt) + off
            wait = max(0.0, t_try - base)
            s, tt = time_profile(pts, v, 6.0, (s0, s1), stop_s=stop_s, wait=wait)
        agents.append({"id": tid, "cls": cls, "pts": pts, "s": s, "t": tt + off, "app": app, "turn": "left"}); tid += 1

    # cyclists ride through on the right edge of the through lane
    for app in DIRS:
        for t_box in green_times(PHASE[app], 5, T - 10, cyclists_per_hour * cycle / green / 4):
            pts, s0, s1 = vehicle_path(app, "through", offset=LANE + 1.2)
            s, tt = time_profile(pts, float(rng.uniform(4, 7)), None, None)
            off = t_box - np.interp(s0, s, tt)
            agents.append({"id": tid, "cls": "cyclist", "pts": pts, "s": s, "t": tt + off, "app": app, "turn": "through"}); tid += 1

    # pedestrians cross a leg while the parallel phase is green
    for leg in DIRS:
        parallel = "EW" if PHASE[leg] == "NS" else "NS"
        for t0 in green_times(parallel, 5, T - 20, peds_per_hour_per_crosswalk * cycle / green):
            pts = crosswalk_path(leg, bool(rng.random() < 0.5))
            v = float(np.clip(rng.normal(1.35, 0.2), 0.9, 1.9))
            s, tt = time_profile(pts, v, None, None, a_max=1.0, d_max=1.0)
            agents.append({"id": tid, "cls": "pedestrian", "pts": pts, "s": s, "t": tt + t0, "app": leg, "turn": "crossing"}); tid += 1

    enforce_headway(agents)
    rows = []
    for a in agents:
        tg = np.arange(np.ceil(max(a["t"][0], 0) / dt), np.floor(min(a["t"][-1], T) / dt) + 1) * dt
        if len(tg) < 10:
            continue
        sg = np.interp(tg, a["t"], a["s"])
        xy = np.column_stack([np.interp(sg, a["s"], a["pts"][:, 0]), np.interp(sg, a["s"], a["pts"][:, 1])])
        rows.append(pd.DataFrame({"track_id": a["id"], "cls": a["cls"], "t": np.round(tg, 3),
                                  "x": xy[:, 0], "y": xy[:, 1], "app": a["app"], "turn": a["turn"]}))
    return pd.concat(rows, ignore_index=True)


def pinhole_project(xy: np.ndarray, cam=(-16.0, -16.0, 6.0), look=(0.0, 0.0, 0.0), f: float = 900.0,
                    size=(1920, 1080)) -> np.ndarray:
    """Project ground points (z = 0) through a simple pinhole camera."""
    c, l = np.array(cam), np.array(look)
    fwd = (l - c) / np.linalg.norm(l - c)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    P = np.column_stack([xy, np.zeros(len(xy))]) - c
    xc, yc, zc = P @ right, P @ down, P @ fwd
    return np.column_stack([size[0] / 2 + f * xc / zc, size[1] / 2 + f * yc / zc])


def enforce_headway(agents: list, headway_s: float = 1.6) -> None:
    """Minimal car following: in each approach lane, a vehicle may not pass
    the one ahead on their shared stretch (up to just inside the box). It waits
    behind a left-turner, like a real queue."""
    lanes: dict = {}
    for a in agents:
        if a["cls"] in ("car", "truck", "bus"):
            lanes.setdefault(a["app"], []).append(a)
    for app, vs in lanes.items():
        vs.sort(key=lambda a: a["t"][0])
        for lead, fol in zip(vs, vs[1:]):
            s_shared = APPROACH - BOX + 6.0
            m = fol["s"] <= s_shared
            t_lead = np.interp(fol["s"][m], lead["s"], lead["t"]) + headway_s
            new = np.maximum(fol["t"][m], t_lead)
            delay = np.maximum.accumulate(new - fol["t"][m])
            fol["t"] = fol["t"] + np.r_[delay, np.full((~m).sum(), delay[-1] if len(delay) else 0.0)]


def demo_site(site_id: str = "synthetic") -> SiteConfig:
    """A virtual 1920x1080 camera, 6 m up on a tripod/pole 22 m southwest of the
    intersection center, looking at the center (pinhole model)."""
    world = np.array([[-12.0, -12.0], [12.0, -12.0], [12.0, 12.0], [-12.0, 12.0], [0, 30.0], [30.0, 0]])
    img = pinhole_project(world)
    zones_w = {name: np.array(c, float) + np.array([[-8, -8], [8, -8], [8, 8], [-8, 8]], float)
               for name, c in {"S": [0, -25], "N": [0, 25], "W": [-25, 0], "E": [25, 0]}.items()}
    site = SiteConfig(site_id=site_id, description="Synthetic test intersection (not real data).",
                      image_points=img.tolist(), world_points=world.tolist(), image_size=[1920, 1080],
                      speed_limit_mph=35, process_fps=10.0)
    H = site.homography()
    site.zones = {k: H.to_image(v).round(1).tolist() for k, v in zones_w.items()}
    return site


def film(world: pd.DataFrame, site: SiteConfig, jitter_px: float = 2.0, drop: float = 0.03, seed: int = 0) -> pd.DataFrame:
    """Project world trajectories into detector-style pixel boxes with noise."""
    from .conflicts import DIMS
    rng = np.random.default_rng(seed)
    H = site.homography()
    uv = H.to_image(world[["x", "y"]].to_numpy())
    # local scale: pixels per meter at each ground point
    uv2 = H.to_image(world[["x", "y"]].to_numpy() + [0.0, 1.0])
    ppm = np.hypot(*(uv2 - uv).T)
    L = world["cls"].map(lambda c: DIMS[c][0]).to_numpy()
    W = world["cls"].map(lambda c: DIMS[c][1]).to_numpy()
    height_m = world["cls"].map({"pedestrian": 1.7, "cyclist": 1.7, "car": 1.5, "truck": 3.0, "bus": 3.2}).to_numpy()
    bw = ppm * (0.5 * L + 0.7 * W) + rng.normal(0, jitter_px, len(world))
    bh = ppm * (height_m + 0.3 * L) + rng.normal(0, jitter_px, len(world))
    u = uv[:, 0] + rng.normal(0, jitter_px, len(world)); v = uv[:, 1] + rng.normal(0, jitter_px, len(world))
    df = pd.DataFrame({"frame": np.round(world["t"].to_numpy() * 30).astype(int), "t": world["t"],
                       "track_id": world["track_id"], "cls": world["cls"], "conf": np.round(rng.uniform(0.5, 0.95, len(world)), 3),
                       "x1": u - bw / 2, "y1": v - bh, "x2": u + bw / 2, "y2": v})
    # keep only points in front of the camera (same homogeneous sign as the intersection center)
    xy = world[["x", "y"]].to_numpy()
    wsign = (np.column_stack([xy, np.ones(len(xy))]) @ H.Hinv.T)[:, 2]
    w0 = (np.array([0.0, 0.0, 1.0]) @ H.Hinv.T)[2]
    front = np.sign(wsign) == np.sign(w0)
    inside = front & (df["x2"] > 0) & (df["x1"] < 1920) & (df["y2"] > 0) & (df["y2"] < 1080)
    keep = inside & (rng.random(len(df)) > drop)
    return df[keep].reset_index(drop=True)


def make_demo_run(out_dir: str | Path, minutes: float = 20, seed: int = 0) -> Path:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    site = demo_site()
    world = simulate(minutes, seed)
    world.to_csv(out / "ground_truth_world.csv", index=False)
    tracks = film(world, site, seed=seed)
    tracks.to_csv(out / "tracks.csv", index=False)
    pd.DataFrame(columns=["t", "brightness", "sharpness", "shift_px", "n_det"]).to_csv(out / "quality.csv", index=False)
    meta = {"video": f"SYNTHETIC seed={seed}", "site_id": site.site_id, "native_fps": 30.0, "stride": 3, "fps": 10.0,
            "start_s": 0.0, "duration_s": minutes * 60, "frame_size": [1920, 1080], "detector": {"type": "synthetic"}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    site.save(out / "site.json")
    return out


def world_trajectories(world: pd.DataFrame, dt: float = 0.1) -> pd.DataFrame:
    """Noise-free trajectories straight from the simulation (no camera), in the
    same format as trajectories.csv. Used as ground truth in tests."""
    from .trajectories import TRAJ_COLS, smooth_segment
    out = []
    for tid, g in world.groupby("track_id"):
        r = smooth_segment(g["t"].to_numpy(), g[["x", "y"]].to_numpy(), dt)
        if r is None:
            continue
        k, x, y, vx, vy, ax, ay, xr, yr = r
        sp = np.hypot(vx, vy)
        out.append(pd.DataFrame({"track_id": int(tid) * 100, "cls": g["cls"].iat[0], "k": k, "t": np.round(k * dt, 4),
                                 "x": x, "y": y, "vx": vx, "vy": vy, "speed": sp, "ax": ax, "ay": ay,
                                 "a_long": np.where(sp > 0.3, (ax * vx + ay * vy) / np.maximum(sp, 1e-9), 0.0),
                                 "heading": np.arctan2(vy, vx), "x_raw": xr, "y_raw": yr}))
    return pd.concat(out, ignore_index=True)[TRAJ_COLS]
