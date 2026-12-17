"""Pre-label frames with the current detector so people only fix boxes.

Writes a Label Studio task file: each frame with CANARY's boxes as editable
"predictions". Import it into a Label Studio project (see TRAINING.md), then
correct, add and delete boxes. Correcting is several times faster than drawing
every box from scratch.

    py scripts\\prelabel.py frames\\train frames\\train_tasks.json --site sites\\miovision_dec2026.json

The image paths use Label Studio's local-files URL, relative to the folder you
set as LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT (default: the canary folder).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from canary.detect import RFDETRDetector, keep_on_road  # noqa: E402
from canary.site import SiteConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir"); ap.add_argument("out_json")
    ap.add_argument("--site", help="site file: its road mask drops off-road boxes")
    ap.add_argument("--min-conf", type=float, default=0.3, help="lowest confidence shown as a pre-label")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]),
                    help="folder Label Studio serves local files from")
    ap.add_argument("--weights", help="fine-tuned checkpoint (default: COCO weights)")
    a = ap.parse_args()
    import cv2
    det = RFDETRDetector("nano", a.weights, a.min_conf)
    road = SiteConfig.load(a.site).road_mask if a.site else []
    root = Path(a.root).resolve()
    tasks = []
    files = sorted(p for p in Path(a.frames_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        d = keep_on_road(det(img), road)
        res = []
        for k, (b, s, c) in enumerate(zip(d.xyxy, d.conf, d.cls)):
            res.append({"id": f"p{k}", "from_name": "label", "to_name": "image", "type": "rectanglelabels",
                        "original_width": w, "original_height": h, "image_rotation": 0, "score": round(float(s), 3),
                        "value": {"x": 100 * b[0] / w, "y": 100 * b[1] / h, "width": 100 * (b[2] - b[0]) / w,
                                  "height": 100 * (b[3] - b[1]) / h, "rotation": 0, "rectanglelabels": [c]}})
        rel = f.resolve().relative_to(root).as_posix()
        tasks.append({"data": {"image": f"/data/local-files/?d={rel}"},
                      "predictions": [{"model_version": "canary-prelabel", "result": res}]})
        if i % 25 == 0:
            print(f"  {i}/{len(files)}", flush=True)
    Path(a.out_json).write_text(json.dumps(tasks), encoding="utf-8")
    print(f"Wrote {len(tasks)} tasks to {a.out_json}")


if __name__ == "__main__":
    main()
