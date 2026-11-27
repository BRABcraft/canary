"""Turn trajectories into (past window -> future path) training examples.

Inputs use only the *raw* resampled positions up to the current instant, so
the model never sees the future. Targets are the smoothed future positions.
Each example is expressed in an agent-centered frame: origin at the current
position, x axis along the current direction of travel. That makes the
problem the same whether a car drives north or west.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import ROAD_USER_CLASSES

CLS_INDEX = {c: i for i, c in enumerate(ROAD_USER_CLASSES)}


@dataclass
class Windows:
    X: np.ndarray        # (N, past, 4)  rel x, rel y, vx, vy in agent frame (causal)
    C: np.ndarray        # (N,) class index
    Y: np.ndarray        # (N, future, 2) future positions in agent frame
    origin: np.ndarray   # (N, 2) world position at the current instant
    theta: np.ndarray    # (N,) agent-frame rotation (rad)
    track_id: np.ndarray
    k: np.ndarray        # time step index of the current instant
    source: np.ndarray   # run name

    def __len__(self):
        return len(self.C)


def _rot(theta: np.ndarray) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2)  # world -> agent


def causal_heading(past_xy: np.ndarray, min_move: float = 0.3) -> np.ndarray:
    """Direction of travel from the past window only (N, past, 2) -> (N,)."""
    d = past_xy[:, -1] - past_xy[:, 0]
    moved = np.hypot(d[:, 0], d[:, 1]) >= min_move
    return np.where(moved, np.arctan2(d[:, 1], d[:, 0]), 0.0)


def to_agent(xy: np.ndarray, origin: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return np.einsum("nij,ntj->nti", _rot(theta), xy - origin[:, None, :])


def to_world(xy_agent: np.ndarray, origin: np.ndarray, theta: np.ndarray) -> np.ndarray:
    R = _rot(theta)                      # world -> agent; transpose maps back
    return np.einsum("nji,ntj->nti", R, xy_agent) + origin[:, None, :]


def past_features(past_xy: np.ndarray, dt: float):
    """past_xy (N, past, 2) world -> features (N, past, 4), origin, theta."""
    origin = past_xy[:, -1].copy()
    theta = causal_heading(past_xy)
    rel = to_agent(past_xy, origin, theta)
    vel = np.diff(rel, axis=1, prepend=rel[:, :1]) / dt
    vel[:, 0] = vel[:, 1]
    return np.concatenate([rel, vel], -1).astype(np.float32), origin, theta


def make_windows(traj: pd.DataFrame, dt: float, past: int = 10, future: int = 30, stride: int = 2,
                 source: str = "run", with_targets: bool = True) -> Windows:
    Xs, Cs, Ys, O, T, ids, ks = [], [], [], [], [], [], []
    need = future if with_targets else 0
    for tid, g in traj.groupby("track_id", sort=False):
        g = g.sort_values("k")
        raw = g[["x_raw", "y_raw"]].to_numpy(float)
        sm = g[["x", "y"]].to_numpy(float)
        kk = g["k"].to_numpy()
        n = len(g)
        idx = np.arange(past - 1, n - need, stride)
        if len(idx) == 0:
            continue
        # tracks are on a uniform grid with no gaps (see trajectories.py)
        pw = np.stack([raw[i - past + 1:i + 1] for i in idx])
        feats, origin, theta = past_features(pw, dt)
        Xs.append(feats); O.append(origin); T.append(theta)
        if with_targets:
            fw = np.stack([sm[i + 1:i + 1 + future] for i in idx])
            Ys.append(to_agent(fw, origin, theta).astype(np.float32))
        Cs.append(np.full(len(idx), CLS_INDEX.get(g["cls"].iat[0], CLS_INDEX["car"])))
        ids.append(np.full(len(idx), tid)); ks.append(kk[idx])
    if not Xs:
        z = np.zeros((0,))
        return Windows(np.zeros((0, past, 4), np.float32), z.astype(int), np.zeros((0, future, 2), np.float32),
                       np.zeros((0, 2)), z, z, z, np.array([], dtype=object))
    N = sum(len(c) for c in Cs)
    return Windows(np.concatenate(Xs), np.concatenate(Cs), np.concatenate(Ys) if with_targets else np.zeros((N, future, 2), np.float32),
                   np.concatenate(O), np.concatenate(T), np.concatenate(ids), np.concatenate(ks),
                   np.full(N, source, dtype=object))


def concat(ws: list[Windows]) -> Windows:
    ws = [w for w in ws if len(w)]
    return Windows(*[np.concatenate([getattr(w, f) for w in ws]) for f in Windows.__dataclass_fields__])


def subset(w: Windows, mask: np.ndarray) -> Windows:
    return Windows(*[getattr(w, f)[mask] for f in Windows.__dataclass_fields__])
