"""Before/after detector test on our own labeled test frames.

Runs a CANARY detector over every image in a COCO test split and reports
precision and recall per road-user type (a detection counts if it overlaps a
labeled box of the same type with IoU >= 0.5). Run it once with the
off-the-shelf COCO model and once with the fine-tuned weights; the difference
is the value of fine-tuning on Virginia Beach footage.

    python scripts/eval_detector.py data/test                       # off-the-shelf
    python scripts/eval_detector.py data/test --weights best.pth    # fine-tuned
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from canary.detect import ALIASES, RFDETRDetector  # noqa: E402


def iou(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


if __name__ == "__main__":
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("split_dir"); ap.add_argument("--weights"); ap.add_argument("--size", default="nano")
    ap.add_argument("--threshold", type=float, default=0.4)
    a = ap.parse_args()
    coco = json.loads((Path(a.split_dir) / "_annotations.coco.json").read_text())
    cats = {c["id"]: ALIASES.get(c["name"], c["name"]) for c in coco["categories"]}
    det = RFDETRDetector(a.size, a.weights, a.threshold)
    stats = {}
    for img in coco["images"]:
        frame = cv2.imread(str(Path(a.split_dir) / img["file_name"]))
        anns = [x for x in coco["annotations"] if x["image_id"] == img["id"]]
        d = det(frame)
        for c in set(cats.values()) | set(d.cls):
            g = np.array([[x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]]
                          for x in anns if cats[x["category_id"]] == c]).reshape(-1, 4)
            p = d.xyxy[[i for i, k in enumerate(d.cls) if k == c]].reshape(-1, 4)
            s = stats.setdefault(c, {"tp": 0, "fp": 0, "fn": 0})
            if len(g) and len(p):
                m = iou(p, g) >= 0.5
                used, tp = set(), 0
                for i in range(len(p)):
                    for j in np.flatnonzero(m[i]):
                        if j not in used:
                            used.add(j); tp += 1; break
                s["tp"] += tp; s["fp"] += len(p) - tp; s["fn"] += len(g) - tp
            else:
                s["fp"] += len(p); s["fn"] += len(g)
    print(f"{'class':12s} {'labels':>7s} {'precision':>10s} {'recall':>8s}")
    for c, s in sorted(stats.items()):
        n = s["tp"] + s["fn"]
        if n == 0 and s["fp"] == 0:
            continue
        prec = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else float("nan")
        rec = s["tp"] / n if n else float("nan")
        print(f"{c:12s} {n:7d} {prec:10.3f} {rec:8.3f}")
