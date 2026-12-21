"""Pick round 2 frames to label: hard frames + random frames + more held-out frames.

Hard = frames where the detector is unsure (many on-road boxes between 0.15
and 0.5 confidence) or sees rare road users (trucks, buses, bikes, people).
Frames within 10 s of a round 1 frame are skipped, so nothing is labeled twice.
Held-out hours (valid/test) get random frames only, never hard-picked.

    python scripts/select_round2.py            # defaults: 260 hard, 94 random, 46 held-out
"""
import argparse, pathlib, random, re, sys
import cv2
sys.path.insert(0, str(pathlib.Path(globals().get("__file__", "scripts/_.py")).resolve().parents[1]))
from canary.detect import RFDETRDetector, keep_on_road
from canary.site import SiteConfig

HELD = {"00113": 16, "00070": 15, "00152": 15}   # valid / test hours
RARE = {"truck": 2, "bus": 3, "motorcycle": 3, "cyclist": 3, "bicycle": 3,
        "pedestrian": 1, "person": 1, "scooter": 3}
NAME = re.compile(r"^(.*)_(\d{7})$")


def rare_weight(c):
    c = str(c).lower()
    return max([w for k, w in RARE.items() if k in c], default=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--round1", default="frames/round1")
    ap.add_argument("--out", default="frames/round2")
    ap.add_argument("--site", default="sites/miovision_dec2026.json")
    ap.add_argument("--weights", default="auto", help="auto = models/round1.pth if it exists")
    ap.add_argument("--hard", type=int, default=260)
    ap.add_argument("--random", type=int, default=94)
    ap.add_argument("--per-video", type=int, default=6, help="candidate frames checked per hour")
    a = ap.parse_args()
    random.seed(1)

    weights = a.weights
    if weights == "auto":
        weights = "models/round1.pth" if pathlib.Path("models/round1.pth").exists() else None
    print("detector:", weights or "base COCO weights")
    det = RFDETRDetector("nano", weights, 0.15)
    road = SiteConfig.load(a.site).road_mask

    vids = sorted(pathlib.Path(a.videos).glob("*.mp4"))
    if not vids:
        raise SystemExit(f"no .mp4 files in {a.videos}")
    done = {}                                    # video stem -> round 1 frame numbers
    r1 = pathlib.Path(a.round1)
    for p in r1.glob("*.jpg"):
        m = NAME.match(p.stem)
        if m:
            done.setdefault(m.group(1), []).append(int(m.group(2)))
    print(f"round 1 frames found: {sum(map(len, done.values()))}" +
          ("" if done else f"  (WARNING: none in {r1}; duplicates are not excluded)"))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def frames_for(i, v, n, N, fps):
        gap = 10 * fps
        picks = []
        for j in range(n * 3):                   # try extra spots until n clear ones
            f = int(N * ((i * 0.618 + 0.37 + (j + 0.5) / (n * 3)) % 1))
            if all(abs(f - g) > gap for g in done.get(v.stem, []) + picks):
                picks.append(f)
        random.shuffle(picks)
        return sorted(picks[:n])

    def grab(cap, f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        return img if ok else None

    def save(v, f, img):
        cv2.imwrite(str(out / f"{v.stem}_{f:07d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    cands, n_held = [], 0
    for i, v in enumerate(vids):
        num = v.stem.split(".")[-1]
        cap = cv2.VideoCapture(str(v))
        N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        if num in HELD:
            for f in frames_for(i, v, HELD[num], N, fps):
                img = grab(cap, f)
                if img is not None:
                    save(v, f, img); n_held += 1
        else:
            for f in frames_for(i, v, a.per_video, N, fps):
                img = grab(cap, f)
                if img is None:
                    continue
                d = keep_on_road(det(img), road)
                unsure = int(((d.conf >= 0.15) & (d.conf < 0.5)).sum())
                rare = sum(rare_weight(c) for c, p in zip(d.cls, d.conf) if p >= 0.3)
                cands.append((unsure + 2 * rare, v, f))
        cap.release()
        print(f"{i + 1}/{len(vids)} videos checked", end="\r")

    cands.sort(key=lambda c: -c[0])
    chosen, per = [], {}
    for c in cands:                              # hardest first, at most 3 per hour
        if len(chosen) >= a.hard:
            break
        if per.get(c[1], 0) < 3:
            chosen.append(c); per[c[1]] = per.get(c[1], 0) + 1
    n_hard = len(chosen)
    rest = [c for c in cands if c not in chosen]
    random.shuffle(rest)
    chosen += rest[:a.random]

    by_video = {}
    for _, v, f in chosen:
        by_video.setdefault(v, []).append(f)
    for v, fs in by_video.items():               # re-read the chosen frames and save
        cap = cv2.VideoCapture(str(v))
        for f in sorted(fs):
            img = grab(cap, f)
            if img is not None:
                save(v, f, img)
        cap.release()
    print(f"\nsaved {len(chosen)} training frames ({n_hard} hard, {len(chosen) - n_hard} random)"
          f" + {n_held} held-out = {len(chosen) + n_held} in {out}")


if __name__ == "__main__":
    main()
