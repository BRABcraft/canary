"""Step 4: site-level risk summary.

1. Exposure-normalized conflict rates: conflicts per 1,000 road users and per hour.
2. Extreme value estimate (peaks over threshold). PET values below a threshold
   u (default 3 s) are treated as the tail of a distribution. A generalized
   Pareto distribution is fit to (u - PET), and the probability that PET would
   reach 0 (a collision) is read from the fitted tail. Multiplying by the rate
   of tail events gives a "crash-equivalent" rate per observed hour.

   Read this as an exploratory estimate with a wide uncertainty range. A few
   hours of video cannot pin down a crash rate. The method is most useful for
   comparing sites and movements measured the same way, and the bootstrap
   interval says how much to trust it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def conflict_rates(mov: pd.DataFrame, pet: pd.DataFrame, ttc: pd.DataFrame, hours: float) -> pd.DataFrame:
    n_users = len(mov)
    rows = []
    for label, df, col in [("PET", pet, "severity"), ("TTC", ttc, None)]:
        if df is None or df.empty:
            continue
        groups = df.groupby(["type", col]).size() if col else df.groupby("type").size()
        for key, n in groups.items():
            key = key if isinstance(key, tuple) else (key, "ttc<=threshold")
            rows.append({"measure": label, "type": key[0], "tier": key[1], "count": int(n),
                         "per_hour": round(n / hours, 2) if hours > 0 else np.nan,
                         "per_1000_users": round(1000 * n / n_users, 2) if n_users else np.nan})
    return pd.DataFrame(rows)


def evt_pet(pet_values: np.ndarray, hours: float, u: float = 3.0, n_boot: int = 500,
            min_exceed: int = 30, seed: int = 0) -> dict:
    """Peaks-over-threshold estimate of collisions per hour from PET extremes."""
    from scipy.stats import genpareto
    pet_values = np.asarray(pet_values, float)
    y = u - pet_values[pet_values < u]          # tail sample, in (0, u]
    y = y[y > 0]
    out = {"threshold_s": u, "n_exceed": int(len(y)), "hours": hours}
    if len(y) < min_exceed or hours <= 0:
        out["note"] = f"Need at least {min_exceed} PET values below {u} s for a stable fit."
        return out

    def estimate(sample):
        c, loc, scale = genpareto.fit(sample, floc=0)
        p0 = float(genpareto.sf(u, c, loc=0, scale=scale))   # P(PET <= 0 | PET < u)
        return c, scale, p0 * len(sample) / hours

    c, scale, rate = estimate(y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        try:
            boots.append(estimate(rng.choice(y, len(y), replace=True))[2])
        except Exception:
            pass
    lo, hi = (np.percentile(boots, [5, 95]) if boots else (np.nan, np.nan))
    out.update(shape=round(float(c), 3), scale=round(float(scale), 3),
               crash_equiv_per_hour=float(rate), ci90_low=float(lo), ci90_high=float(hi),
               note="Exploratory. Bounded tail (shape < 0) with endpoint above 0 s gives an estimate of 0.")
    return out


def turn_margin_score(gaps_s, n_turns: int, full_s: float = 3.0) -> float:
    """One number, 0-100, for how much time left-turning vehicles leave.

    Every left turn earns credit: 100 if no other vehicle crossed its path within
    `full_s` seconds, and proportionally less for a smaller gap (1.5 s of 3 s
    earns 50, 0 s earns 0). The score is the average over all `n_turns` turns.
    `gaps_s` holds the smallest gap of each turn that had one below `full_s`.

    It is not calibrated against crashes. Use it to compare times or sites that
    were measured the same way, not as a grade of how safe an intersection is."""
    if n_turns <= 0:
        return float("nan")
    g = np.clip(np.asarray(gaps_s, float), 0, full_s)
    if len(g) > n_turns:
        raise ValueError("more gaps than turns: give one (smallest) gap per turn")
    return float(100 * (1 - (1 - g / full_s).sum() / n_turns))
