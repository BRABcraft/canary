"""Step 2: tracks in pixels -> smoothed trajectories in meters.

Each tracked box contributes its bottom-center pixel (where the road user
touches the road). The homography maps that point to road-plane meters. Tracks
are resampled to a uniform time grid and smoothed with a Savitzky-Golay filter,
which also gives velocity and acceleration.

Gaps: when the tracker kept the same ID across a gap (a road user hidden behind
a bus or truck for up to the tracker's lost window, 2 s by default), the gap is
bridged by interpolation, so one road user stays one trajectory and is counted
once. A gap is cut only if it is longer than `max_gap_s` or the jump across it
would need an implausible speed (`max_gap_speed_mps`), which means the tracker
probably joined two different road users.

Known approximation: for vehicles the bottom-center of the box is the bumper
edge nearest the camera, not the vehicle center. The offset is consistent
along a path, so speeds are unaffected, but positions can be off by up to half
a vehicle length. The conflict code uses body radii that absorb part of this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .site import SiteConfig

TRAJ_COLS = ["track_id", "cls", "k", "t", "x", "y", "vx", "vy", "speed", "ax", "ay", "a_long", "heading", "x_raw", "y_raw"]


def _odd(n: int) -> int:
    return n if n % 2 else n + 1


def _majority_class(g: pd.DataFrame) -> str:
    w = g.groupby("cls")["conf"].sum()
    return str(w.idxmax())


def smooth_segment(t: np.ndarray, xy: np.ndarray, dt: float, win_s: float = 0.9, acc_win_s: float = 1.5):
    """Resample one segment to a uniform grid and smooth.

    Returns k, x, y, vx, vy, ax, ay, x_raw, y_raw. The smoothed values use samples
    on both sides of each instant (fine for measurement). The raw resampled
    positions are kept so the path predictor only sees the past."""
    k0, k1 = int(np.ceil(t[0] / dt - 1e-6)), int(np.floor(t[-1] / dt + 1e-6))
    if k1 - k0 + 1 < 5:
        return None
    k = np.arange(k0, k1 + 1)
    tg = k * dt
    x = np.interp(tg, t, xy[:, 0]); y = np.interp(tg, t, xy[:, 1])
    n = len(k)
    w = min(_odd(max(5, int(round(win_s / dt)))), n if n % 2 else n - 1)
    wa = min(_odd(max(5, int(round(acc_win_s / dt)))), n if n % 2 else n - 1)
    if w < 5:
        return None
    xs = savgol_filter(x, w, 2, mode="interp"); ys = savgol_filter(y, w, 2, mode="interp")
    vx = savgol_filter(x, w, 2, deriv=1, delta=dt, mode="interp"); vy = savgol_filter(y, w, 2, deriv=1, delta=dt, mode="interp")
    ax = savgol_filter(x, wa, 2, deriv=2, delta=dt, mode="interp"); ay = savgol_filter(y, wa, 2, deriv=2, delta=dt, mode="interp")
    return k, xs, ys, vx, vy, ax, ay, x, y


def split_points(t: np.ndarray, xy: np.ndarray, max_gap_s: float, max_gap_speed_mps: float) -> np.ndarray:
    """Indices where a track must be cut: gaps longer than max_gap_s, or gaps
    whose jump would need a speed above max_gap_speed_mps."""
    dt = np.diff(t)
    if len(dt) == 0:
        return np.zeros(0, int)
    jump = np.hypot(*np.diff(xy, axis=0).T)
    gap = dt > 1.5 * np.median(dt)          # at least one missing frame
    too_long = dt > max_gap_s
    too_fast = gap & (jump / np.maximum(dt, 1e-6) > max_gap_speed_mps)
    return np.flatnonzero(too_long | too_fast) + 1


def build_trajectories(tracks: pd.DataFrame, site: SiteConfig, fps: float, max_gap_s: float = 2.5,
                       min_duration_s: float = 1.0, min_move_m: float = 2.0,
                       max_gap_speed_mps: float = 35.0) -> pd.DataFrame:
    if tracks.empty:
        return pd.DataFrame(columns=TRAJ_COLS)
    H = site.homography()
    dt = 1.0 / fps
    tr = tracks.copy()
    ground = np.column_stack([(tr["x1"] + tr["x2"]) / 2, tr["y2"]])
    w = H.to_world(ground)
    tr["X"], tr["Y"] = w[:, 0], w[:, 1]
    # drop detections where the road is too far away to measure reliably
    tr = tr[H.px_per_m(w) >= site.min_px_per_m]

    out = []
    for tid, g in tr.sort_values("t").groupby("track_id"):
        cls = _majority_class(g)
        t = g["t"].to_numpy(float)
        xy = g[["X", "Y"]].to_numpy(float)
        # drop duplicate timestamps (can happen after re-identification)
        keep = np.concatenate([[True], np.diff(t) > 1e-6]); t, xy = t[keep], xy[keep]
        cuts = split_points(t, xy, max_gap_s, max_gap_speed_mps)
        for s, (a, b) in enumerate(zip(np.r_[0, cuts], np.r_[cuts, len(t)])):
            ts, ps = t[a:b], xy[a:b]
            if len(ts) < 5 or ts[-1] - ts[0] < min_duration_s:
                continue
            if np.max(np.hypot(*(ps - ps[0]).T)) < min_move_m:
                continue  # parked or never moved
            r = smooth_segment(ts, ps, dt)
            if r is None:
                continue
            k, x, y, vx, vy, ax, ay, xr, yr = r
            speed = np.hypot(vx, vy)
            with np.errstate(invalid="ignore", divide="ignore"):
                a_long = np.where(speed > 0.3, (ax * vx + ay * vy) / speed, 0.0)
            out.append(pd.DataFrame({
                "track_id": int(tid) * 100 + s, "cls": cls, "k": k, "t": np.round(k * dt, 4),
                "x": x, "y": y, "vx": vx, "vy": vy, "speed": speed, "ax": ax, "ay": ay,
                "a_long": a_long, "heading": np.arctan2(vy, vx), "x_raw": xr, "y_raw": yr,
            }))
    if not out:
        return pd.DataFrame(columns=TRAJ_COLS)
    return pd.concat(out, ignore_index=True)[TRAJ_COLS]
