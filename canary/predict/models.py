"""Path predictors.

* ConstantVelocity: the physics baseline used by classic TTC. It assumes each
  road user keeps its current velocity, so it misses turns, braking and
  pedestrians who stop at the curb.
* PathLSTM: the CANARY model. An LSTM reads the past second of motion plus the
  road-user type, and an MLP head predicts a *correction* to the
  constant-velocity path. Starting from the baseline means the model can only
  add what it learned from the data, and it trains quickly on small datasets.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .. import ROAD_USER_CLASSES


def cv_velocity(X: np.ndarray, fit_steps: int = 5, dt: float = 0.1) -> np.ndarray:
    """Least-squares velocity over the last `fit_steps` raw positions (agent frame)."""
    P = X[:, -fit_steps:, :2]
    t = np.arange(fit_steps) * dt
    t = t - t.mean()
    return (P * t[None, :, None]).sum(1) / (t ** 2).sum()


def constant_velocity(X: np.ndarray, future: int, dt: float, fit_steps: int = 5) -> np.ndarray:
    """X (N, past, 4) agent frame -> (N, future, 2). Current position is the origin."""
    v = cv_velocity(X, fit_steps, dt)
    steps = np.arange(1, future + 1) * dt
    return (v[:, None, :] * steps[None, :, None]).astype(np.float32)


class PathLSTM(nn.Module):
    def __init__(self, future: int = 30, hidden: int = 64, n_cls: int = len(ROAD_USER_CLASSES), emb: int = 8):
        super().__init__()
        self.future = future
        self.emb = nn.Embedding(n_cls, emb)
        self.enc = nn.LSTM(4, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + emb, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                                  nn.Linear(128, future * 2))

    def forward(self, X: torch.Tensor, C: torch.Tensor, cv: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.enc(X)
        z = torch.cat([h[-1], self.emb(C)], -1)
        return cv + self.head(z).view(-1, self.future, 2)


class Predictor:
    """Wraps a trained PathLSTM (or the baseline) behind one numpy interface."""

    def __init__(self, model: PathLSTM | None, cfg: dict):
        self.model, self.cfg = model, cfg
        self.dt, self.future, self.past = cfg["dt"], cfg["future"], cfg["past"]

    @classmethod
    def baseline(cls, dt: float = 0.1, past: int = 10, future: int = 30) -> "Predictor":
        return cls(None, {"dt": dt, "past": past, "future": future, "name": "constant-velocity"})

    @classmethod
    def load(cls, path) -> "Predictor":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        m = PathLSTM(cfg["future"], cfg["hidden"])
        m.load_state_dict(ck["state_dict"]); m.eval()
        return cls(m, cfg)

    @property
    def name(self) -> str:
        return self.cfg.get("name", "PathLSTM")

    @torch.no_grad()
    def __call__(self, X: np.ndarray, C: np.ndarray, batch: int = 8192) -> np.ndarray:
        cv = constant_velocity(X, self.future, self.dt)
        if self.model is None:
            return cv
        out = []
        for i in range(0, len(X), batch):
            out.append(self.model(torch.from_numpy(np.ascontiguousarray(X[i:i + batch], np.float32)),
                                  torch.from_numpy(np.asarray(C[i:i + batch], np.int64)),
                                  torch.from_numpy(cv[i:i + batch])).numpy())
        return np.concatenate(out) if out else cv
