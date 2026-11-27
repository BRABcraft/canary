"""Early warning of developing conflicts, and how to score it.

At every time step (every 0.2 s by default), each road user's next 3 s is
predicted from its past second only. For each nearby pair, CANARY checks
whether the two predicted paths cross, and how far apart in time they would
pass the crossing point: a *predicted PET*. If the predicted PET is below the
severe threshold (1.5 s), the pair is flagged.

Flags for the same pair close together in time form one warning *episode*.
Scoring against what actually happened (measured PET):

* recall: share of real severe conflicts (PET < 1.5 s) with a warning in the
  `window_s` seconds before they happened,
* lead time: how many seconds before the conflict the first warning came,
* precision: share of warning episodes followed by a real conflict (PET <= 3 s)
  between that pair,
* false warnings per hour.

Run it with the constant-velocity baseline and with the trained PathLSTM to
show what the learned model adds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import ROAD_USER_CLASSES
from ..conflicts import DIMS
from .dataset import make_windows, to_world
from .models import Predictor


def predict_paths(traj: pd.DataFrame, predictor: Predictor, stride: int = 2):
    w = make_windows(traj, predictor.dt, predictor.past, predictor.future, stride=stride, with_targets=False)
    if len(w) == 0:
        return pd.DataFrame(columns=["track_id", "k", "cls_i"]), np.zeros((0, predictor.future + 1, 2))
    fut = to_world(predictor(w.X, w.C), w.origin, w.theta)
    idx = pd.DataFrame({"track_id": w.track_id, "k": w.k, "cls_i": w.C})
    return idx, np.concatenate([w.origin[:, None, :], fut], 1)   # step 0 = now


def predicted_pet(A: np.ndarray, B: np.ndarray, ca: str, cb: str, dt: float) -> float:
    """Smallest time gap with which two predicted paths (T, 2) pass the same spot."""
    La, Wa = DIMS.get(ca, DIMS["unknown"]); Lb, Wb = DIMS.get(cb, DIMS["unknown"])
    D = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)       # (T, T)
    near = D < (Wa + Wb) / 2 + 0.5
    if not near.any():
        return np.inf
    i, j = np.nonzero(near)
    va = np.linalg.norm(np.diff(A, axis=0), axis=1).mean() / dt
    vb = np.linalg.norm(np.diff(B, axis=0), axis=1).mean() / dt
    corr = min(La / 2 / max(va, 1.0), 1.5) + min(Lb / 2 / max(vb, 1.0), 1.5)
    return float(max(np.min(np.abs(i - j)) * dt - corr, 0.0))


def flag_pairs(traj: pd.DataFrame, predictor: Predictor, pet_s: float = 1.5, stride: int = 2,
               max_dist_m: float = 40.0) -> pd.DataFrame:
    """Every (pair, time) where the predicted PET is below `pet_s`."""
    idx, pos = predict_paths(traj, predictor, stride)
    names = np.array(ROAD_USER_CLASSES)
    rows = []
    for k, g in idx.groupby("k", sort=True):
        if len(g) < 2:
            continue
        r = g.index.to_numpy()
        P = pos[r]
        cls = names[g["cls_i"].to_numpy()]
        ids = g["track_id"].to_numpy()
        # cheap pre-filter: close now, and predicted paths' bounding boxes overlap
        lo, hi = P.min(1), P.max(1)
        d0 = np.linalg.norm(P[:, None, 0] - P[None, :, 0], axis=-1)
        ov = (lo[:, None, 0] <= hi[None, :, 0] + 2) & (lo[None, :, 0] <= hi[:, None, 0] + 2) & \
             (lo[:, None, 1] <= hi[None, :, 1] + 2) & (lo[None, :, 1] <= hi[:, None, 1] + 2)
        iu = np.triu_indices(len(g), 1)
        cand = ov[iu] & (d0[iu] <= max_dist_m)
        for a, b in zip(iu[0][cand], iu[1][cand]):
            if cls[a] == "pedestrian" and cls[b] == "pedestrian":
                continue
            # moving apart already and not converging: skip same-lane followers (heading within 30 deg)
            ha, hb = P[a, -1] - P[a, 0], P[b, -1] - P[b, 0]
            na, nb = np.linalg.norm(ha), np.linalg.norm(hb)
            if na > 1 and nb > 1 and np.dot(ha, hb) / (na * nb) > np.cos(np.radians(30)):
                continue
            p = predicted_pet(P[a], P[b], cls[a], cls[b], predictor.dt)
            if p <= pet_s:
                rows.append((min(ids[a], ids[b]), max(ids[a], ids[b]), int(k), k * predictor.dt, p))
    return pd.DataFrame(rows, columns=["id_a", "id_b", "k", "t", "pred_pet_s"])


def episodes(flags: pd.DataFrame, gap_s: float = 1.0) -> pd.DataFrame:
    if flags.empty:
        return pd.DataFrame(columns=["id_a", "id_b", "t_start", "t_end", "min_pred_pet_s"])
    out = []
    for (a, b), g in flags.sort_values("t").groupby(["id_a", "id_b"]):
        t = g["t"].to_numpy(); p = g["pred_pet_s"].to_numpy()
        cut = np.flatnonzero(np.diff(t) > gap_s) + 1
        for s, e in zip(np.r_[0, cut], np.r_[cut, len(t)]):
            out.append((a, b, t[s], t[e - 1], p[s:e].min()))
    return pd.DataFrame(out, columns=["id_a", "id_b", "t_start", "t_end", "min_pred_pet_s"])


def score(flags: pd.DataFrame, pet: pd.DataFrame, hours: float, severe_pet_s: float = 1.5,
          any_pet_s: float = 3.0, window_s: float = 5.0) -> dict:
    ep = episodes(flags)
    pet = pet.copy()
    pet["a"] = np.minimum(pet["first_id"], pet["second_id"]); pet["b"] = np.maximum(pet["first_id"], pet["second_id"])
    by_pair = {k: g for k, g in ep.groupby(["id_a", "id_b"])} if len(ep) else {}
    severe = pet[pet["pet_s"] < severe_pet_s]
    leads = []
    for _, c in severe.iterrows():
        g = by_pair.get((c["a"], c["b"]))
        if g is None:
            continue
        before = g[(g["t_start"] <= c["t"]) & (g["t_start"] >= c["t"] - window_s)]
        if len(before):
            leads.append(c["t"] - before["t_start"].min())
    real = {(a, b): t for a, b, t in zip(pet["a"], pet["b"], pet["t"]) if True}
    loose = pet[pet["pet_s"] <= any_pet_s]
    loose_t = {(a, b): t for a, b, t in zip(loose["a"], loose["b"], loose["t"])}
    tp = sum(1 for _, e in ep.iterrows()
             if (e["id_a"], e["id_b"]) in loose_t and e["t_start"] - 0.5 <= loose_t[(e["id_a"], e["id_b"])] <= e["t_start"] + window_s)
    return {
        "severe_conflicts": int(len(severe)),
        "warned_in_advance": len(leads),
        "recall": round(len(leads) / len(severe), 3) if len(severe) else None,
        "median_lead_s": round(float(np.median(leads)), 2) if leads else None,
        "warning_episodes": int(len(ep)),
        "precision": round(tp / len(ep), 3) if len(ep) else None,
        "false_warnings_per_hour": round((len(ep) - tp) / hours, 1) if hours > 0 else None,
    }
