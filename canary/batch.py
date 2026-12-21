"""Split the processing of many videos across computers (or days).

Each video becomes its own run folder, named after the video, under one output
folder. A computer takes one "shard" of the list (shard 2 of 3 = videos 2, 5,
8 ...), so several computers can work at once with no overlap. A run counts as
done when its meta.json exists (process_video writes it last), so a stopped
batch picks up where it left off, and finished run folders from different
computers can simply be copied into one folder.

After the vehicles, each video is searched for people walking and biking
(people.csv, see people.py) unless --no-people is given. A run whose people
search is missing is picked up again on the next start.

    py -m canary batch "D:\\miovision" sites\\miovision_dec2026.json --out runs\\dec2026 --shard 1/2
    py -m canary batch "D:\\miovision" sites\\miovision_dec2026.json --out runs\\dec2026 --shard 2/2
    py -m canary batch-status "D:\\miovision" --out runs\\dec2026
"""
from __future__ import annotations

import json
import time
from pathlib import Path

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def list_videos(inputs: list[str]) -> list[Path]:
    """Video files from files and/or folders, sorted by name (the same order on every computer)."""
    out = []
    for i in inputs:
        p = Path(i)
        if p.is_dir():
            out += [f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXT]
        elif p.suffix.lower() in VIDEO_EXT and p.exists():
            out.append(p)
        else:
            raise FileNotFoundError(f"Not a video or folder: {i}")
    return sorted(set(out), key=lambda f: f.name)


def parse_shard(text: str | None) -> tuple[int, int]:
    if not text:
        return 1, 1
    k, n = (int(x) for x in text.split("/"))
    if not 1 <= k <= n:
        raise ValueError("--shard must look like 2/3 (this computer's number / number of computers)")
    return k, n


def shard_of(videos: list[Path], shard: tuple[int, int]) -> list[Path]:
    k, n = shard
    return [v for i, v in enumerate(videos) if i % n == k - 1]


def run_dir(out: Path, video: Path) -> Path:
    return Path(out) / video.stem


def is_done(out: Path, video: Path) -> bool:
    return (run_dir(out, video) / "meta.json").exists()


_NET = {}


def add_people(video, site, rd, every_s: float = 4.0, max_s: float | None = None) -> dict | None:
    """Search one processed video for people walking and biking (people.csv). Never stops a batch:
    if it fails, run `canary people` on the same folders later."""
    from .people import find_people, make_people_net
    try:
        if "net" not in _NET:
            _NET["net"] = make_people_net()
            print(f"  people search runs on {_NET['net'].device}", flush=True)
        info = find_people(video, site, rd, _NET["net"], every_s, max_s=max_s, verbose=False)
        print(f"  people and bikes: {info['by_class'] or 'nobody'} ({info['total_s']:.0f} s)", flush=True)
        return info
    except Exception as e:
        print(f"  people search skipped ({type(e).__name__}: {e}). Retry later with `canary people`.", flush=True)
        return None


def run_batch(inputs: list[str], site_path: str, out: str, shard: str | None = None, batch: int | None = None,
              analyze: bool = False, max_s: float | None = None, people: bool = True, people_every: float = 4.0,
              overlap: bool = True) -> list[Path]:
    from .pipeline import process_video
    from .site import SiteConfig
    site = SiteConfig.load(site_path)
    videos = list_videos(inputs)
    mine = shard_of(videos, parse_shard(shard))
    need_people = lambda v: people and not (run_dir(Path(out), v) / "people.json").exists()
    todo = [v for v in mine if not is_done(Path(out), v) or need_people(v)]
    print(f"{len(videos)} videos in total; this shard has {len(mine)}, {len(mine) - len(todo)} already done, "
          f"{len(todo)} to process." + ("" if people else " (vehicles only)"))
    done = []
    for i, v in enumerate(todo, 1):
        rd = run_dir(Path(out), v)
        print(f"[{i}/{len(todo)}] {v.name} -> {rd}", flush=True)
        t = time.time()
        if not is_done(Path(out), v):
            process_video(v, site, rd, max_s=max_s, batch=batch, overlap=overlap)
            site.save(rd / "site.json")
        if people:
            add_people(v, site, rd, people_every, max_s=max_s)
        if analyze:
            if site.image_points:
                from .analyze import analyze_run
                analyze_run(rd, site)
            else:
                print("  (not analyzed: the site file has no calibration yet; run `canary calibrate` first)")
        print(f"  done in {(time.time() - t) / 60:.1f} min", flush=True)
        done.append(rd)
    return done


def status(inputs: list[str], out: str, shards: int = 1) -> None:
    videos = list_videos(inputs)
    total_s = 0.0
    print(f"{'video':45s} {'shard':>5s} {'status':>8s} {'frames':>8s} {'min':>6s}")
    for i, v in enumerate(videos):
        rd = run_dir(Path(out), v)
        if is_done(Path(out), v):
            m = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
            total_s += m.get("wall_time_s", 0)
            print(f"{v.name:45s} {i % shards + 1:5d} {'done':>8s} {m.get('processed_frames', 0):8d} "
                  f"{m.get('wall_time_s', 0) / 60:6.1f}")
        else:
            print(f"{v.name:45s} {i % shards + 1:5d} {'pending':>8s}")
    n_done = sum(is_done(Path(out), v) for v in videos)
    print(f"\n{n_done}/{len(videos)} done; {total_s / 3600:.1f} h of computer time so far.")


def gpu_check() -> None:
    """What this computer can use, and the settings to pick."""
    import torch
    print(f"PyTorch {torch.__version__}")
    if not torch.cuda.is_available():
        print("No CUDA GPU visible: processing and training will run on the CPU (slow).")
        print("If this computer has an NVIDIA GPU, install a CUDA build of PyTorch (see TRAINING.md).")
        return
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    arch = f"sm_{cap[0]}{cap[1]}"
    print(f"GPU: {name}, compute capability {cap[0]}.{cap[1]}, {mem:.1f} GB")
    built = torch.cuda.get_arch_list()
    if arch not in built and f"compute_{cap[0]}{cap[1]}" not in built:
        print(f"PROBLEM: this PyTorch build has no kernels for {arch} (it has {', '.join(built)}).")
        print("For a GTX 10-series (Pascal) card use PyTorch 2.14 or older from the cu126 index (TRAINING.md).")
        return
    x = torch.randn(512, 512, device="cuda")
    torch.cuda.synchronize(); t = time.time()
    for _ in range(50):
        x @ x
    torch.cuda.synchronize()
    print(f"GPU works ({(time.time() - t) * 1000 / 50:.2f} ms per 512x512 matrix product).")
    if cap < (7, 0):
        print("Pre-Volta GPU: train in full precision (finetune_rfdetr.py does this automatically);"
              " fp16 is very slow on this card.")
    print("Suggested: --batch 8 for `process`/`batch`; finetune batch 8 (nano) or 4 (small) on 11 GB.")
