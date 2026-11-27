"""Train and evaluate the path predictor on one or more analyzed runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import VEHICLE_CLASSES, ROAD_USER_CLASSES
from .dataset import Windows, concat, make_windows, subset
from .models import PathLSTM, Predictor, constant_velocity

HORIZONS_S = (1.0, 2.0, 3.0)


def load_runs(run_dirs: list[str], past: int, future: int, stride: int) -> tuple[Windows, float]:
    ws, dt = [], None
    for r in run_dirs:
        r = Path(r)
        meta = json.loads((r / "meta.json").read_text(encoding="utf-8"))
        d = 1.0 / meta["fps"]
        if dt is not None and abs(d - dt) > 1e-6:
            raise ValueError("All runs must use the same process_fps.")
        dt = d
        traj = pd.read_csv(r / "trajectories.csv")
        ws.append(make_windows(traj, dt, past, future, stride, source=r.name))
    return concat(ws), dt


def split(w: Windows, val_run: str | None, seed: int = 0):
    """Hold out a whole run (session) if possible, so the test is on unseen video.
    Otherwise hold out 20% of tracks."""
    sources = sorted(set(w.source))
    if val_run or len(sources) > 1:
        v = val_run or sources[-1]
        m = w.source == v
        return subset(w, ~m), subset(w, m), f"held-out run '{v}'"
    rng = np.random.default_rng(seed)
    tids = np.unique(w.track_id)
    val_ids = set(rng.choice(tids, max(1, len(tids) // 5), replace=False))
    m = np.array([t in val_ids for t in w.track_id])
    return subset(w, ~m), subset(w, m), "20% of tracks held out (record a second session for a stronger test)"


def metrics(pred: np.ndarray, Y: np.ndarray, C: np.ndarray, dt: float) -> dict:
    err = np.hypot(*(pred - Y).transpose(2, 0, 1))  # (N, future)
    out = {}
    veh = np.isin(np.array(ROAD_USER_CLASSES)[C], list(VEHICLE_CLASSES))
    for h in HORIZONS_S:
        n = int(round(h / dt))
        if n > Y.shape[1]:
            continue
        for name, m in [("all", np.ones(len(C), bool)), ("vehicles", veh), ("vru", ~veh)]:
            if m.sum() == 0:
                continue
            out[f"ADE@{h:g}s_{name}"] = round(float(err[m, :n].mean()), 3)
            out[f"FDE@{h:g}s_{name}"] = round(float(err[m, n - 1].mean()), 3)
    return out


def train(run_dirs: list[str], out_path: str, past: int = 10, future: int = 30, stride: int = 2,
          hidden: int = 64, epochs: int = 60, batch: int = 256, lr: float = 1e-3, patience: int = 8,
          val_run: str | None = None, seed: int = 0, verbose: bool = True) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    w, dt = load_runs(run_dirs, past, future, stride)
    if len(w) < 50:
        raise ValueError(f"Only {len(w)} training windows. Record more video (or lower --stride).")
    tr, va, how = split(w, val_run, seed)
    held_out = sorted(set(va.source)) if (val_run or len(set(w.source)) > 1) else []
    if verbose:
        print(f"{len(tr)} training windows, {len(va)} validation windows ({how})")

    cv_tr = constant_velocity(tr.X, future, dt); cv_va = constant_velocity(va.X, future, dt)
    model = PathLSTM(future, hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    Xt, Ct, Yt, CVt = map(torch.from_numpy, (tr.X, tr.C.astype(np.int64), tr.Y, cv_tr))
    Xv, Cv, CVv = map(torch.from_numpy, (va.X, va.C.astype(np.int64), cv_va))
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            pred = model(Xt[b], Ct[b], CVt[b])
            loss = torch.nn.functional.smooth_l1_loss(pred, Yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(b)
        model.eval()
        with torch.no_grad():
            pv = model(Xv, Cv, CVv).numpy()
        ade = float(np.hypot(*(pv - va.Y).transpose(2, 0, 1)).mean())
        if verbose:
            print(f"epoch {ep + 1:3d}  train loss {tot / len(perm):.4f}  val ADE {ade:.3f} m")
        if ade < best - 1e-4:
            best, bad = ade, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.eval()

    lstm = Predictor(model, {"dt": dt, "past": past, "future": future, "hidden": hidden})
    base = Predictor.baseline(dt, past, future)
    report = {"validation": how, "n_train": len(tr), "n_val": len(va),
              "constant_velocity": metrics(base(va.X, va.C), va.Y, va.C, dt),
              "PathLSTM": metrics(lstm(va.X, va.C), va.Y, va.C, dt)}
    cfg = {"dt": dt, "past": past, "future": future, "hidden": hidden, "name": "PathLSTM",
           "runs": [Path(r).name for r in run_dirs], "held_out_runs": held_out}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "report": report}, out_path)
    Path(out_path).with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if verbose:
        print_comparison(report)
    return report


def print_comparison(report: dict) -> None:
    cv, lm = report["constant_velocity"], report["PathLSTM"]
    print(f"\nValidation: {report['validation']}")
    print(f"{'metric':24s} {'const-vel':>10s} {'PathLSTM':>10s} {'change':>8s}")
    for k in cv:
        ch = (lm[k] - cv[k]) / cv[k] * 100 if cv[k] else 0
        print(f"{k:24s} {cv[k]:10.3f} {lm[k]:10.3f} {ch:7.1f}%")
