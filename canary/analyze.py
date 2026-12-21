"""Steps 2-4 on one processed run folder: trajectories, measures, conflicts,
risk and a Markdown report. Every number in the report comes from the CSVs
written next to it."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .conflicts import hard_braking, pet_conflicts, ttc_conflicts
from .measures import counts_15min, movements, speed_summary
from .risk import conflict_rates, evt_pet
from .site import SiteConfig
from .trajectories import build_trajectories


def quality_flags(q: pd.DataFrame) -> dict:
    if q is None or q.empty:
        return {}
    return {
        "minutes": round(len(q) / 60, 1),
        "dark_share": round(float((q["brightness"] < 40).mean()), 3),
        "blurry_share": round(float((q["sharpness"] < 30).mean()), 3),
        "camera_moved_share": round(float((q["shift_px"].fillna(0) > 8).mean()), 3),
    }


def load_tracks(run: Path) -> pd.DataFrame:
    """Vehicle tracks, plus people.csv if `canary people` has been run. A rider
    the main detector had tracked as a car is counted once, as a rider."""
    tracks = pd.read_csv(run / "tracks.csv")
    if not (run / "people.csv").exists():
        return tracks
    people = pd.read_csv(run / "people.csv")
    if people.empty:
        return tracks
    tracks = tracks[~tracks["track_id"].isin(people["replaces"])]
    return pd.concat([tracks, people[tracks.columns]], ignore_index=True)


def analyze_run(run_dir: str | Path, site: SiteConfig) -> dict:
    run = Path(run_dir)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    tracks = load_tracks(run)
    quality = pd.read_csv(run / "quality.csv") if (run / "quality.csv").exists() and (run / "quality.csv").stat().st_size > 1 else pd.DataFrame()
    hours = meta["duration_s"] / 3600

    traj = build_trajectories(tracks, site, meta["fps"])
    traj.to_csv(run / "trajectories.csv", index=False)
    zones = site.zones_world() if site.zones else {}
    mov = movements(traj, zones)
    mov.to_csv(run / "movements.csv", index=False)
    counts = counts_15min(mov, site.session_start)
    counts.to_csv(run / "counts_15min.csv", index=False)
    speeds = speed_summary(mov, site.speed_limit_mph)
    speeds.to_csv(run / "speeds.csv", index=False)

    pet = pet_conflicts(traj, site.conflicts)
    if not pet.empty and not mov.empty:
        turn = mov.set_index("track_id")["turn"]
        pet["first_move"] = pet["first_id"].map(turn); pet["second_move"] = pet["second_id"].map(turn)
    pet.to_csv(run / "conflicts_pet.csv", index=False)
    ttc = ttc_conflicts(traj, site.conflicts)
    ttc.to_csv(run / "conflicts_ttc.csv", index=False)
    brakes = hard_braking(traj, site.conflicts)
    brakes.to_csv(run / "hard_braking.csv", index=False)

    rates = conflict_rates(mov, pet, ttc, hours)
    rates.to_csv(run / "conflict_rates.csv", index=False)
    evt = evt_pet(pet["pet_s"].to_numpy() if not pet.empty else np.array([]), hours)
    summary = {"site_id": site.site_id, "video": meta.get("video"), "hours": round(hours, 3),
               "road_users": int(len(mov)), "by_class": mov["cls"].value_counts().to_dict() if not mov.empty else {},
               "pet_conflicts": int(len(pet)), "severe_pet": int((pet["severity"] == "severe").sum()) if not pet.empty else 0,
               "ttc_conflicts": int(len(ttc)), "hard_braking": int(len(brakes)), "evt": evt,
               "quality": quality_flags(quality), "calibration_rmse_m": round(site.homography().rmse_m, 3)}
    (run / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    write_report(run, site, summary, speeds, rates, pet, ttc)
    return summary


def _md_table(df: pd.DataFrame, max_rows: int = 15) -> str:
    if df is None or df.empty:
        return "_none_\n"
    df = df.head(max_rows)
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines) + "\n"


def write_report(run: Path, site: SiteConfig, s: dict, speeds, rates, pet, ttc) -> None:
    q = s.get("quality", {})
    evt = s["evt"]
    evt_line = (f"{evt['crash_equiv_per_hour']:.4f} per observed hour (90% interval {evt['ci90_low']:.4f}–{evt['ci90_high']:.4f}), "
                f"from {evt['n_exceed']} PET values under {evt['threshold_s']} s" if "crash_equiv_per_hour" in evt
                else evt.get("note", "not computed"))
    worst = pet.sort_values("pet_s").head(10)[["t", "type", "first_cls", "second_cls", "pet_s", "angle_deg", "second_speed"]] if not pet.empty else pet
    md = f"""# CANARY site report: {site.site_id}

{site.description}

**Video:** {s['video']} · **Hours analyzed:** {s['hours']:.2f} · **Road users tracked:** {s['road_users']} · **Calibration error:** {s['calibration_rmse_m']} m

Road users by type: {', '.join(f'{k} {v}' for k, v in s['by_class'].items()) or 'none'}

## Data quality
Dark: {q.get('dark_share', 'n/a')} · Blurry: {q.get('blurry_share', 'n/a')} · Camera moved: {q.get('camera_moved_share', 'n/a')} (share of sampled seconds)

## Speeds (sustained, mph)
{_md_table(speeds)}
## Near-misses
PET conflicts: {s['pet_conflicts']} ({s['severe_pet']} severe, PET < {site.conflicts.severe_pet_s} s) · TTC conflicts (TTC ≤ {site.conflicts.ttc_s} s): {s['ttc_conflicts']} · Hard braking: {s['hard_braking']}

{_md_table(rates)}
### Ten closest PET events
{_md_table(worst, 10)}
## Extreme value estimate (exploratory)
{evt_line}

_Generated by CANARY. Every number above comes from the CSV files in this folder. Measurements, not predictions of individual crashes; a person reviews before any decision._
"""
    (run / "report.md").write_text(md, encoding="utf-8")
