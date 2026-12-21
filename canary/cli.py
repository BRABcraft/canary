"""Command line: python -m canary <command> ...   (run with no command for help)"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="canary", description="CANARY Tier 3: portable intersection near-miss analysis")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("new-site", help="create a site file with default settings")
    s.add_argument("site"); s.add_argument("--speed-limit", type=float); s.add_argument("--description", default="")

    for name, hlp in [("calibrate", "click ground points and enter their map positions"),
                      ("zones", "draw approach / crosswalk zones"),
                      ("mask", "draw the road-surface mask (ignore parked cars, signal heads)"),
                      ("scale", "check calibration by measuring a lane dash")]:
        s = sub.add_parser(name, help=hlp); s.add_argument("video"); s.add_argument("site")

    s = sub.add_parser("process", help="video -> tracks (detect + track). Slow on CPU; video is never saved")
    s.add_argument("video"); s.add_argument("site"); s.add_argument("--out", required=True)
    s.add_argument("--start", type=float, default=0.0, help="start at this many seconds")
    s.add_argument("--max-seconds", type=float, help="only process this much video (for a quick test)")
    s.add_argument("--batch", type=int, help="frames per detector call (1 on a CPU, 8 on a GPU)")
    s.add_argument("--no-people", action="store_true", help="vehicles only: skip the search for people walking and biking")
    s.add_argument("--people-every", type=float, default=4.0, help="seconds between people looks (smaller finds more, takes longer)")
    s.add_argument("--no-overlap", action="store_true", help="read, detect and track one after another (slower; for debugging)")

    s = sub.add_parser("batch", help="process many videos; split the list across computers with --shard")
    s.add_argument("inputs", nargs="+", help="video files and/or folders of videos, then the site file last")
    s.add_argument("--out", required=True, help="folder for the run folders (one per video)")
    s.add_argument("--shard", help="this computer's part, e.g. 1/3 (default: all videos)")
    s.add_argument("--batch", type=int, help="frames per detector call (1 on a CPU, 8 on a GPU)")
    s.add_argument("--analyze", action="store_true", help="also analyze each run (needs a calibrated site)")
    s.add_argument("--max-seconds", type=float, help="only process this much of each video (quick test)")
    s.add_argument("--no-people", action="store_true", help="vehicles only: skip the search for people walking and biking")
    s.add_argument("--people-every", type=float, default=4.0, help="seconds between people looks (smaller finds more, takes longer)")
    s.add_argument("--no-overlap", action="store_true", help="read, detect and track one after another (slower; for debugging)")

    s = sub.add_parser("batch-status", help="which videos are processed / pending")
    s.add_argument("inputs", nargs="+"); s.add_argument("--out", required=True)
    s.add_argument("--shards", type=int, default=1, help="number of computers, to show who has which video")

    s = sub.add_parser("people", help="find pedestrians, cyclists and motorcyclists in videos already processed")
    s.add_argument("inputs", nargs="+", help="video files and/or folders of videos, then the site file last")
    s.add_argument("--runs", required=True, help="folder of finished run folders (from `batch`), one per video")
    s.add_argument("--every", type=float, default=4.0, help="seconds between looks; smaller finds more, takes longer")
    s.add_argument("--device", help="GPU or CPU (default: the Intel graphics chip if there is one)")
    s.add_argument("--max-videos", type=int, help="stop after this many (for a speed test)")

    s = sub.add_parser("weather", help="download real hourly weather from an airport station")
    s.add_argument("station", help="station code, e.g. NTU (Oceana, Virginia Beach) or ORF (Norfolk)")
    s.add_argument("start", help="first day, YYYY-MM-DD"); s.add_argument("end", help="day after the last day")
    s.add_argument("--out", default="weather.csv"); s.add_argument("--tz", default="America/New_York")

    sub.add_parser("gpu-check", help="check the GPU and PyTorch build on this computer")

    s = sub.add_parser("analyze", help="tracks -> trajectories, counts, speeds, conflicts, report.md")
    s.add_argument("run"); s.add_argument("--site", help="defaults to the site.json inside the run folder")

    s = sub.add_parser("frames", help="save frames for labeling"); s.add_argument("video"); s.add_argument("out")
    s.add_argument("--every", type=float, default=10.0); s.add_argument("--max", type=int, default=400)

    s = sub.add_parser("flag", help="watch video, press SPACE at each near-miss"); s.add_argument("video"); s.add_argument("out_csv")
    s = sub.add_parser("review", help="mark CANARY's conflicts real / not real"); s.add_argument("video"); s.add_argument("run")
    s.add_argument("--site")

    s = sub.add_parser("train-predictor", help="train the PathLSTM on analyzed runs")
    s.add_argument("runs", nargs="+"); s.add_argument("--out", default="models/path_lstm.pt")
    s.add_argument("--val-run", help="name of the run folder to hold out for testing")
    s.add_argument("--epochs", type=int, default=60); s.add_argument("--stride", type=int, default=2)

    s = sub.add_parser("eval-warning", help="score early conflict warnings (baseline vs trained model)")
    s.add_argument("run"); s.add_argument("--model", default="models/path_lstm.pt")
    s.add_argument("--pet", type=float, default=1.5, help="warn when the predicted PET is below this (s)")

    s = sub.add_parser("validate-counts"); s.add_argument("run"); s.add_argument("tally_csv")
    s = sub.add_parser("validate-speeds"); s.add_argument("run"); s.add_argument("gps_csv")
    s = sub.add_parser("validate-conflicts"); s.add_argument("run"); s.add_argument("flags_csv")
    s.add_argument("--flags2", help="second reviewer's flags, for agreement"); s.add_argument("--max-pet", type=float, default=1.5)

    s = sub.add_parser("demo", help="make a synthetic run (no camera needed) to test the whole pipeline")
    s.add_argument("--out", default="runs/synthetic_demo"); s.add_argument("--minutes", type=float, default=20)
    s.add_argument("--seed", type=int, default=0)

    a = ap.parse_args(argv)
    from .site import SiteConfig

    def site_for(run, explicit=None):
        p = explicit or str(Path(run) / "site.json")
        return SiteConfig.load(p)

    if a.cmd == "new-site":
        site = SiteConfig(site_id=Path(a.site).stem, description=a.description, speed_limit_mph=a.speed_limit)
        site.save(a.site); print(f"Created {a.site}. Next: canary calibrate <video> {a.site}")
    elif a.cmd in ("calibrate", "zones", "mask", "scale"):
        from . import tools
        getattr(tools, a.cmd)(a.video, a.site)
    elif a.cmd == "process":
        from .pipeline import process_video
        site = SiteConfig.load(a.site)
        out = process_video(a.video, site, a.out, start_s=a.start, max_s=a.max_seconds, batch=a.batch,
                            overlap=not a.no_overlap)
        site.save(Path(out) / "site.json")   # keep the exact settings used with the run
        if not a.no_people and a.start == 0:
            from .batch import add_people
            add_people(a.video, site, out, a.people_every, max_s=a.max_seconds)
        print(f"Next: python -m canary analyze {out}")
    elif a.cmd == "batch":
        from .batch import run_batch
        *videos, site_path = a.inputs
        if not videos:
            ap.error("give at least one video or folder, then the site file")
        run_batch(videos, site_path, a.out, a.shard, a.batch, a.analyze, a.max_seconds,
                  people=not a.no_people, people_every=a.people_every, overlap=not a.no_overlap)
    elif a.cmd == "batch-status":
        from .batch import status
        status(a.inputs, a.out, a.shards)
    elif a.cmd == "weather":
        from .weather import fetch, hourly
        w = hourly(fetch(a.station, a.start, a.end, a.tz)); w.to_csv(a.out)
        print(f"{len(w)} hours, {int((w.rain_in >= .01).sum())} with measurable rain. Saved to {a.out}")
    elif a.cmd == "people":
        from .people import run_people
        *videos, site_path = a.inputs
        if not videos:
            ap.error("give at least one video or folder, then the site file")
        run_people(videos, site_path, a.runs, a.every, a.device, a.max_videos)
    elif a.cmd == "gpu-check":
        from .batch import gpu_check
        gpu_check()
    elif a.cmd == "analyze":
        from .analyze import analyze_run
        s = analyze_run(a.run, site_for(a.run, a.site))
        print(json.dumps({k: v for k, v in s.items() if k != "evt"}, indent=1, default=str))
        print(f"Report: {Path(a.run) / 'report.md'}")
    elif a.cmd == "frames":
        from .tools import frames
        frames(a.video, a.out, a.every, a.max)
    elif a.cmd == "flag":
        from .tools import flag
        flag(a.video, a.out_csv)
    elif a.cmd == "review":
        from .tools import review
        review(a.video, a.run, a.site or str(Path(a.run) / "site.json"))
    elif a.cmd == "train-predictor":
        from .predict.train import train
        train(a.runs, a.out, epochs=a.epochs, stride=a.stride, val_run=a.val_run)
    elif a.cmd == "eval-warning":
        import pandas as pd
        from .predict.forecast import flag_pairs, score
        from .predict.models import Predictor
        run = Path(a.run)
        meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
        traj = pd.read_csv(run / "trajectories.csv"); pet = pd.read_csv(run / "conflicts_pet.csv")
        hours = meta["duration_s"] / 3600
        lstm = Predictor.load(a.model)
        base = Predictor.baseline(lstm.dt, lstm.past, lstm.future)
        res = {}
        for p in (base, lstm):
            res[p.name] = score(flag_pairs(traj, p, a.pet), pet, hours)
        print(pd.DataFrame(res).to_string())
        (run / "warning_eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        if run.name in lstm.cfg.get("runs", []) and run.name not in lstm.cfg.get("held_out_runs", []):
            print("\nNote: this run was used for training. Score a held-out run for an honest result.")
    elif a.cmd == "validate-counts":
        from .validate import counts; counts(a.run, a.tally_csv)
    elif a.cmd == "validate-speeds":
        from .validate import speeds; speeds(a.run, a.gps_csv)
    elif a.cmd == "validate-conflicts":
        from .validate import conflicts; conflicts(a.run, a.flags_csv, a.max_pet, flags2_csv=a.flags2)
    elif a.cmd == "demo":
        from .analyze import analyze_run
        from .synth import make_demo_run
        out = make_demo_run(a.out, a.minutes, a.seed)
        s = analyze_run(out, site_for(out))
        print(f"Synthetic run in {out}: {s['road_users']} road users, {s['pet_conflicts']} PET conflicts. See report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
