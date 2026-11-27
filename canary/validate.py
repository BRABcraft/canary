"""Compare CANARY against human ground truth (the numbers for the validation table).

counts     manual tallies:   CSV with columns  bin, mode, count
           (bin = 15-minute block number from the start of the video: 0, 1, 2 ...;
            mode = car / truck / bus / pedestrian / cyclist / motorcycle / vehicle)
speeds     GPS test drives:  CSV with columns  t, true_mph
           (t = video time in seconds when the test car is in the middle of the view)
conflicts  human flags from `canary flag` (column t), optionally two files for
           reviewer agreement
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import VEHICLE_CLASSES


def counts(run_dir: str, tally_csv: str, bin_minutes: int = 15) -> pd.DataFrame:
    mov = pd.read_csv(Path(run_dir) / "movements.csv")
    if mov["entry"].notna().any():
        mov = mov[mov["entry"].notna()]      # only road users that came through a drawn approach zone
    mov["bin"] = (mov["t_start"] // (bin_minutes * 60)).astype(int)
    tally = pd.read_csv(tally_csv)
    rows = []
    for _, r in tally.iterrows():
        m = mov[mov["bin"] == r["bin"]]
        if r["mode"] == "vehicle":
            n = int(m["cls"].isin(VEHICLE_CLASSES).sum())
        else:
            n = int((m["cls"] == r["mode"]).sum())
        rows.append({"bin": r["bin"], "mode": r["mode"], "manual": r["count"], "canary": n,
                     "error_pct": round(100 * (n - r["count"]) / r["count"], 1) if r["count"] else np.nan})
    out = pd.DataFrame(rows)
    tot = out.groupby("mode")[["manual", "canary"]].sum()
    tot["error_pct"] = (100 * (tot["canary"] - tot["manual"]) / tot["manual"]).round(1)
    print(out.to_string(index=False)); print("\nTotals by mode:\n" + tot.to_string())
    return out


def speeds(run_dir: str, gps_csv: str, window_s: float = 2.0) -> pd.DataFrame:
    mov = pd.read_csv(Path(run_dir) / "movements.csv")
    veh = mov[mov["cls"].isin(VEHICLE_CLASSES)]
    gps = pd.read_csv(gps_csv)
    rows = []
    for _, r in gps.iterrows():
        cand = veh[(veh["t_start"] <= r["t"] + window_s) & (veh["t_end"] >= r["t"] - window_s)]
        if cand.empty:
            rows.append({"t": r["t"], "true_mph": r["true_mph"], "canary_mph": np.nan, "error_mph": np.nan}); continue
        best = cand.loc[cand["path_m"].idxmax()]
        rows.append({"t": r["t"], "true_mph": r["true_mph"], "canary_mph": best["sustained_speed_mph"],
                     "error_mph": round(best["sustained_speed_mph"] - r["true_mph"], 1)})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    print(f"\nMean absolute error: {out['error_mph'].abs().mean():.2f} mph over {out['error_mph'].notna().sum()} runs")
    return out


def _match(times_a: np.ndarray, times_b: np.ndarray, tol: float) -> int:
    """Greedy one-to-one matching of event times within +-tol seconds."""
    used, hits = set(), 0
    for t in np.sort(times_a):
        d = np.abs(times_b - t)
        for j in np.argsort(d):
            if d[j] > tol:
                break
            if j not in used:
                used.add(j); hits += 1; break
    return hits


def conflicts(run_dir: str, flags_csv: str, max_pet: float = 1.5, tol_s: float = 3.0, flags2_csv: str | None = None) -> dict:
    pet = pd.read_csv(Path(run_dir) / "conflicts_pet.csv")
    c = pet.loc[pet["pet_s"] < max_pet, "t"].to_numpy()
    h = pd.read_csv(flags_csv)["t"].to_numpy()
    hits = _match(h, c, tol_s)
    res = {"human_flags": len(h), "canary_conflicts": len(c), "matched": hits,
           "recall": round(hits / len(h), 3) if len(h) else None,
           "precision": round(hits / len(c), 3) if len(c) else None}
    if flags2_csv:
        h2 = pd.read_csv(flags2_csv)["t"].to_numpy()
        both = _match(h, h2, tol_s)
        res["reviewer_agreement"] = round(2 * both / (len(h) + len(h2)), 3) if len(h) + len(h2) else None
    print(res)
    return res
