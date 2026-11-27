"""Step 3b: near-miss (conflict) detection from trajectories.

Three surrogate safety measures:

* PET (post-encroachment time): for two paths that cross, the time between the
  first road user leaving the shared spot and the second one arriving.
  Computed on a 1 m grid. Footprints are widened by each road user's half
  width, and PET is corrected for body length so it measures rear-of-first to
  front-of-second rather than center to center.
* TTC (time to collision): at each instant, how long until two road users
  would collide if both kept their current velocity. Bodies are approximated by
  circles.
* Hard braking: sustained deceleration stronger than ~0.3 g.

Thresholds default to FHWA SSAM (TTC <= 1.5 s, PET <= 5 s).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import VEHICLE_CLASSES
from .site import ConflictSettings

# length, width in meters (typical values)
DIMS = {"pedestrian": (0.5, 0.6), "cyclist": (1.8, 0.6), "scooter": (1.2, 0.6), "motorcycle": (2.0, 0.8),
        "car": (4.5, 1.8), "truck": (8.0, 2.5), "bus": (12.0, 2.6), "unknown": (4.5, 1.8)}


def ttc_radius(cls: str) -> float:
    """Circle radius used when no heading is available."""
    L, W = DIMS.get(cls, DIMS["unknown"])
    return 0.5 * (L / 2 + W / 2)


def extent_along(cls_list, heading: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Half-extent of each body (an ellipse L x W) along `direction` (radians).
    heading (n,) and direction broadcastable."""
    phi = np.asarray(direction) - np.asarray(heading)
    shape = (-1,) + (1,) * (phi.ndim - 1)   # first axis indexes the body
    L = (np.array([DIMS.get(c, DIMS["unknown"])[0] for c in cls_list]) / 2).reshape(shape)
    W = (np.array([DIMS.get(c, DIMS["unknown"])[1] for c in cls_list]) / 2).reshape(shape)
    return np.sqrt((L * np.cos(phi)) ** 2 + (W * np.sin(phi)) ** 2)


def pair_type(c1: str, c2: str) -> str:
    v1, v2 = c1 in VEHICLE_CLASSES, c2 in VEHICLE_CLASSES
    if v1 and v2:
        return "vehicle-vehicle"
    other = c2 if v1 else c1
    if v1 or v2:
        return f"vehicle-{other}"
    return "vru-vru"


def pet_severity(pet: float, cfg: ConflictSettings) -> str:
    if pet < cfg.severe_pet_s:
        return "severe"
    if pet < 3.0:
        return "moderate"
    return "mild"


# ----------------------------------------------------------------------- PET
def _occupancy(traj: pd.DataFrame, cell: float, step_m: float = 0.25) -> pd.DataFrame:
    """Rows (track_id, cx, cy, t_in, t_out, speed, heading) for every grid cell
    each road user's footprint covers. The footprint is a line across the road
    user, as wide as its body, swept along its path. Headings come from the path
    shape (not the noisy velocity), so a stopped road user keeps a sensible
    direction."""
    parts = []
    for tid, g in traj.groupby("track_id", sort=False):
        x, y, t = g["x"].to_numpy(), g["y"].to_numpy(), g["t"].to_numpy()
        sp = g["speed"].to_numpy()
        cls = g["cls"].iat[0]
        seg = np.hypot(np.diff(x), np.diff(y))
        s = np.r_[0, np.cumsum(seg)]
        if s[-1] < 1.0:
            continue
        # densify by arc length so no cell is skipped; stops collapse to one point
        sd = np.arange(0, s[-1] + 1e-9, step_m)
        xd, yd, spd = np.interp(sd, s, x), np.interp(sd, s, y), np.interp(sd, s, sp)
        # first time each arc-length point is reached (s is non-decreasing)
        td = np.interp(sd, s, t)
        # path tangent over +-1 m
        w = max(1, int(round(1.0 / step_m)))
        xa, ya = np.r_[np.full(w, xd[0]), xd, np.full(w, xd[-1])], np.r_[np.full(w, yd[0]), yd, np.full(w, yd[-1])]
        hd = np.arctan2(ya[2 * w:] - ya[:-2 * w], xa[2 * w:] - xa[:-2 * w])
        half_w = DIMS.get(cls, DIMS["unknown"])[1] / 2
        lat = np.arange(-half_w, half_w + 1e-9, min(cell / 2, max(half_w, 0.05)))
        nx, ny = -np.sin(hd), np.cos(hd)   # unit normal to the path
        px = xd[:, None] + nx[:, None] * lat[None, :]
        py = yd[:, None] + ny[:, None] * lat[None, :]
        k = len(lat)
        parts.append(pd.DataFrame({"track_id": tid, "cx": np.floor(px / cell).astype(np.int64).ravel(),
                                   "cy": np.floor(py / cell).astype(np.int64).ravel(), "t": np.repeat(td, k),
                                   "speed": np.repeat(spd, k), "hc": np.repeat(np.cos(hd), k), "hs": np.repeat(np.sin(hd), k)}))
    if not parts:
        return pd.DataFrame(columns=["track_id", "cx", "cy", "t_in", "t_out", "speed", "heading"])
    occ = pd.concat(parts, ignore_index=True)
    out = (occ.groupby(["track_id", "cx", "cy"], sort=False)
              .agg(t_in=("t", "min"), t_out=("t", "max"), speed=("speed", "mean"), speed_in=("speed", "first"),
                   speed_out=("speed", "last"), hc=("hc", "mean"), hs=("hs", "mean"))
              .reset_index())
    out["heading"] = np.arctan2(out.pop("hs"), out.pop("hc"))
    return out


def pet_conflicts(traj: pd.DataFrame, cfg: ConflictSettings) -> pd.DataFrame:
    cols = ["first_id", "second_id", "first_cls", "second_cls", "type", "pet_s", "t", "x", "y",
            "angle_deg", "first_speed", "second_speed", "severity", "overlap"]
    if traj.empty:
        return pd.DataFrame(columns=cols)
    cls_of = traj.groupby("track_id")["cls"].first().to_dict()
    occ = _occupancy(traj, cfg.cell_m)
    if occ.empty:
        return pd.DataFrame(columns=cols)
    occ["cls"] = occ["track_id"].map(cls_of)
    half_len = occ["cls"].map(lambda c: DIMS.get(c, DIMS["unknown"])[0] / 2).to_numpy()
    # body-length corrections: rear of the first user leaving, front of the second arriving
    occ["corr_out"] = np.minimum(half_len / np.maximum(occ["speed_out"].to_numpy(), 1.0), 1.5)
    occ["corr_in"] = np.minimum(half_len / np.maximum(occ["speed_in"].to_numpy(), 1.0), 1.5)

    found = []
    for (cx, cy), g in occ.groupby(["cx", "cy"], sort=False):
        if len(g) < 2:
            continue
        g = g.sort_values("t_in")
        tin, tout = g["t_in"].to_numpy(), g["t_out"].to_numpy()
        # candidate second arrivals: start within pet window after first's exit
        hi = np.searchsorted(tin, tout + cfg.pet_s, side="right")
        idx = np.arange(len(g))
        cnt = np.maximum(hi - idx - 1, 0)
        if cnt.sum() == 0:
            continue
        ii = np.repeat(idx, cnt)
        jj = np.concatenate([np.arange(i + 1, h) for i, h in zip(idx, hi) if h > i + 1])
        tid = g["track_id"].to_numpy()
        ok = tid[ii] != tid[jj]
        ii, jj = ii[ok], jj[ok]
        c = g["cls"].to_numpy()
        ok = ~((c[ii] == "pedestrian") & (c[jj] == "pedestrian"))
        ii, jj = ii[ok], jj[ok]
        hd = g["heading"].to_numpy()
        ang = np.degrees(np.abs((hd[jj] - hd[ii] + np.pi) % (2 * np.pi) - np.pi))
        ok = ang >= cfg.min_angle_deg
        ii, jj, ang = ii[ok], jj[ok], ang[ok]
        if len(ii) == 0:
            continue
        raw = tin[jj] - tout[ii]
        overlap = raw <= 0
        pet = np.clip(raw - g["corr_out"].to_numpy()[ii] - g["corr_in"].to_numpy()[jj], 0, None)
        pet[overlap] = 0.0
        ok = pet <= cfg.pet_s
        sp = g["speed"].to_numpy()
        for a, b, p, an, ov in zip(ii[ok], jj[ok], pet[ok], ang[ok], overlap[ok]):
            found.append((tid[a], tid[b], c[a], c[b], p, tin[b], (cx + .5) * cfg.cell_m, (cy + .5) * cfg.cell_m,
                          an, sp[a], sp[b], ov))
    if not found:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(found, columns=["first_id", "second_id", "first_cls", "second_cls", "pet_s", "t", "x", "y",
                                      "angle_deg", "first_speed", "second_speed", "overlap"])
    # one record per pair: the cell with the smallest PET
    df["pair"] = [tuple(sorted(p)) for p in zip(df["first_id"], df["second_id"])]
    df = df.sort_values("pet_s").drop_duplicates("pair").drop(columns="pair")
    df["type"] = [pair_type(a, b) for a, b in zip(df["first_cls"], df["second_cls"])]
    df["severity"] = [pet_severity(p, cfg) for p in df["pet_s"]]
    return df[cols].sort_values("t").reset_index(drop=True)


# ----------------------------------------------------------------------- TTC
def ttc_matrix(p: np.ndarray, v: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Pairwise constant-velocity TTC. p, v: (n, 2); R: (n, n) collision distance.
    Returns (n, n) with inf where no collision is ahead."""
    dp = p[None, :, :] - p[:, None, :]
    dv = v[None, :, :] - v[:, None, :]
    a = (dv ** 2).sum(-1)
    b = 2 * (dp * dv).sum(-1)
    c = (dp ** 2).sum(-1) - R ** 2
    disc = b ** 2 - 4 * a * c
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (-b - np.sqrt(disc)) / (2 * a)
    valid = (a > 1e-9) & (disc >= 0) & (b < 0) & (c > 0) & (t > 0)
    return np.where(valid, t, np.inf)


def ttc_shapes(p: np.ndarray, v: np.ndarray, heading: np.ndarray, cls) -> np.ndarray:
    """Constant-velocity TTC with bodies as ellipses (length x width).

    The collision distance depends on how the two bodies would meet, so it is
    taken at the moment of closest approach: two cars passing in opposite
    lanes meet side by side (needs ~1.8 m), while a car closing on another
    from behind meets nose to tail (needs ~4.5 m)."""
    dp = p[None, :, :] - p[:, None, :]
    dv = v[None, :, :] - v[:, None, :]
    a = (dv ** 2).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        tstar = np.clip(-(dp * dv).sum(-1) / np.where(a > 1e-9, a, np.inf), 0, None)
    closest = dp + dv * tstar[..., None]
    bearing = np.arctan2(closest[..., 1], closest[..., 0])
    ext = extent_along(cls, heading[:, None], bearing)
    R = ext + ext.T
    return ttc_matrix(p, v, R)


def ttc_conflicts(traj: pd.DataFrame, cfg: ConflictSettings, min_rel_speed: float = 1.0) -> pd.DataFrame:
    cols = ["id_a", "id_b", "cls_a", "cls_b", "type", "min_ttc_s", "t", "x", "y", "rel_speed", "duration_s"]
    if traj.empty:
        return pd.DataFrame(columns=cols)
    best: dict = {}
    dt = float(np.median(np.diff(np.sort(traj["t"].unique())))) if traj["t"].nunique() > 1 else 0.1
    for k, g in traj.groupby("k", sort=True):
        if len(g) < 2:
            continue
        p = g[["x", "y"]].to_numpy(); v = g[["vx", "vy"]].to_numpy()
        cls = g["cls"].to_numpy(); ids = g["track_id"].to_numpy()
        hd = g["heading"].to_numpy()
        dp = p[None, :, :] - p[:, None, :]
        ttc = ttc_shapes(p, v, hd, cls)
        dist = np.hypot(dp[..., 0], dp[..., 1])
        rel = np.hypot(*(v[None, :, :] - v[:, None, :]).transpose(2, 0, 1))
        iu = np.triu_indices(len(g), 1)
        m = (ttc[iu] <= cfg.ttc_s) & (dist[iu] <= cfg.max_pair_dist_m) & (rel[iu] >= min_rel_speed)
        for i, j in zip(iu[0][m], iu[1][m]):
            if cls[i] == "pedestrian" and cls[j] == "pedestrian":
                continue
            key = (min(ids[i], ids[j]), max(ids[i], ids[j]))
            rec = best.get(key)
            if rec is None:
                a, b = (i, j) if ids[i] < ids[j] else (j, i)
                best[key] = rec = {"id_a": ids[a], "id_b": ids[b], "cls_a": cls[a], "cls_b": cls[b],
                                   "min_ttc_s": np.inf, "n": 0}
            rec["n"] += 1
            if ttc[i, j] < rec["min_ttc_s"]:
                rec.update(min_ttc_s=float(ttc[i, j]), t=float(g["t"].iat[0]),
                           x=float((p[i, 0] + p[j, 0]) / 2), y=float((p[i, 1] + p[j, 1]) / 2), rel_speed=float(rel[i, j]))
    if not best:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(best.values())
    df["duration_s"] = df.pop("n") * dt
    df["type"] = [pair_type(a, b) for a, b in zip(df["cls_a"], df["cls_b"])]
    return df[cols].sort_values("t").reset_index(drop=True)


# -------------------------------------------------------------- hard braking
def hard_braking(traj: pd.DataFrame, cfg: ConflictSettings, min_speed: float = 4.0, min_steps: int = 3) -> pd.DataFrame:
    rows = []
    for tid, g in traj[traj["cls"].isin(VEHICLE_CLASSES)].groupby("track_id", sort=False):
        a, sp = g["a_long"].to_numpy(), g["speed"].to_numpy()
        hard = a <= -cfg.hard_brake_mps2
        if hard.sum() < min_steps:
            continue
        # runs of consecutive hard-braking samples
        edges = np.flatnonzero(np.diff(np.r_[0, hard.astype(int), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            if e - s >= min_steps and sp[max(s - 1, 0)] >= min_speed:
                j = s + int(np.argmin(a[s:e]))
                rows.append({"track_id": tid, "cls": g["cls"].iat[0], "t": g["t"].iat[s],
                             "x": g["x"].iat[j], "y": g["y"].iat[j], "min_decel_mps2": float(-a[j]),
                             "speed_before_mph": float(sp[max(s - 1, 0)] * 2.236936)})
    return pd.DataFrame(rows, columns=["track_id", "cls", "t", "x", "y", "min_decel_mps2", "speed_before_mph"])
