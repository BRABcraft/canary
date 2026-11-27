"""Step 3a: movements, counts and speeds from trajectories."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import VEHICLE_CLASSES
from .site import point_in_polygon

MPS_TO_MPH = 2.236936


def _wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def path_direction(x: np.ndarray, y: np.ndarray, at_start: bool, span_m: float = 5.0) -> float:
    """Direction (deg) of the first or last `span_m` meters of a path."""
    pts = np.column_stack([x, y])
    if not at_start:
        pts = pts[::-1]
    d = np.hypot(*(pts - pts[0]).T)
    j = int(np.searchsorted(d, min(span_m, d.max())))
    j = min(max(j, 1), len(pts) - 1)
    v = pts[j] - pts[0]
    if not at_start:
        v = -v
    return float(np.degrees(np.arctan2(v[1], v[0])))


def turn_type(delta_deg: float) -> str:
    """x east / y north: positive delta = counterclockwise = left turn."""
    if abs(delta_deg) > 140:
        return "u-turn"
    if delta_deg > 40:
        return "left"
    if delta_deg < -40:
        return "right"
    return "through"


def movements(traj: pd.DataFrame, zones_world: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per road user: class, times, entry/exit zone, turn type."""
    rows = []
    for tid, g in traj.groupby("track_id", sort=False):
        x, y = g["x"].to_numpy(), g["y"].to_numpy()
        pts = np.column_stack([x, y])
        visited = []
        for name, poly in zones_world.items():
            inside = point_in_polygon(pts, poly)
            if inside.any():
                visited.append((int(np.argmax(inside)), name))
        visited.sort()
        entry = visited[0][1] if visited else None
        exit_ = visited[-1][1] if len(visited) > 1 else None
        length = float(np.hypot(np.diff(x), np.diff(y)).sum())
        delta = _wrap_deg(path_direction(x, y, False) - path_direction(x, y, True)) if length > 8 else 0.0
        cls = g["cls"].iat[0]
        rows.append({
            "track_id": tid, "cls": cls, "t_start": g["t"].iat[0], "t_end": g["t"].iat[-1],
            "entry": entry, "exit": exit_, "zones": ">".join(n for _, n in visited),
            "turn": turn_type(delta) if cls in VEHICLE_CLASSES or cls == "cyclist" else "crossing",
            "heading_change_deg": round(delta, 1), "path_m": round(length, 1),
            "sustained_speed_mph": round(sustained_speed(g) * MPS_TO_MPH, 1),
        })
    return pd.DataFrame(rows)


def sustained_speed(g: pd.DataFrame, window_steps: int = 10) -> float:
    """Highest speed held for about one second (rolling median), m/s."""
    s = g["speed"].rolling(window_steps, min_periods=max(3, window_steps // 2), center=True).median()
    return float(np.nanmax(s.to_numpy())) if s.notna().any() else float(g["speed"].max())


def counts_15min(mov: pd.DataFrame, session_start: str | None = None, bin_minutes: int = 15) -> pd.DataFrame:
    if mov.empty:
        return pd.DataFrame()
    m = mov.copy()
    m["bin"] = (m["t_start"] // (bin_minutes * 60)).astype(int)
    if session_start:
        t0 = pd.Timestamp(session_start)
        m["bin_start"] = [t0 + pd.Timedelta(minutes=bin_minutes * b) for b in m["bin"]]
    else:
        m["bin_start"] = [f"+{bin_minutes * b} min" for b in m["bin"]]
    m["movement"] = m["entry"].fillna("?") + "→" + m["exit"].fillna("?") + " (" + m["turn"] + ")"
    return (m.groupby(["bin_start", "cls", "movement"]).size().rename("count").reset_index())


def speed_summary(mov: pd.DataFrame, limit_mph: float | None) -> pd.DataFrame:
    v = mov[mov["cls"].isin(VEHICLE_CLASSES) & (mov["path_m"] > 15)]
    if v.empty:
        return pd.DataFrame()
    rows = []
    for key, g in [("all vehicles", v)] + list(v.groupby("entry")):
        s = g["sustained_speed_mph"]
        r = {"group": f"approach {key}" if key != "all vehicles" else key, "n": len(s),
             "mean_mph": round(s.mean(), 1), "p50_mph": round(s.quantile(0.5), 1), "p85_mph": round(s.quantile(0.85), 1)}
        if limit_mph:
            r["share_over_limit"] = round(float((s > limit_mph).mean()), 3)
            r["share_over_limit_plus10"] = round(float((s > limit_mph + 10).mean()), 3)
        rows.append(r)
    return pd.DataFrame(rows)
