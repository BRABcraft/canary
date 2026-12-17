"""Label Studio JSON export -> the COCO dataset folders RF-DETR trains on.

    py scripts\\ls_to_coco.py labels_export.json dataset --valid ".00113_" --test ".00070_,.00152_"
    py scripts\\ls_to_coco.py export_ana.json export_ben.json dataset ...   # labels split across people

Every frame goes to train/, valid/ or test/ by its file name: a frame whose
name contains a --valid or --test text goes there, the rest go to train/.
Split by VIDEO (whole hours or days), never by frame: neighbouring frames are
near-copies, and splitting them would make the test score look better than it is.

Each split folder gets the images plus _annotations.coco.json, the layout
scripts/finetune_rfdetr.py expects. Class names are kept exactly as labeled
(pickup, box_truck ...); CANARY maps them to its road-user types when it runs.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]


def image_path(src: str, root: Path) -> Path:
    if src.startswith("/data/local-files/"):
        return root / unquote(parse_qs(urlparse(src).query)["d"][0])
    if src.startswith("/data/upload/"):
        sys.exit("Images were uploaded into Label Studio; use local files (TRAINING.md step 4) so they can be found.")
    return Path(unquote(src))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export_json", nargs="+", help="one or more Label Studio JSON exports (one per labeler)")
    ap.add_argument("out_dir")
    ap.add_argument("--valid", default="", help="comma-separated text in file names that go to valid/")
    ap.add_argument("--test", default="", help="comma-separated text in file names that go to test/")
    ap.add_argument("--root", default=str(ROOT), help="Label Studio local-files root")
    ap.add_argument("--use-predictions", action="store_true",
                    help="use pre-labels when a task has no human annotation (for pipeline tests only)")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    keys = {"valid": [s for s in a.valid.split(",") if s], "test": [s for s in a.test.split(",") if s]}
    tasks, seen = [], set()
    for f in a.export_json:
        for t in json.loads(Path(f).read_text(encoding="utf-8")):
            img = t["data"]["image"]
            if img in seen:
                print(f"note: {img} is in more than one export; keeping the first")
                continue
            seen.add(img); tasks.append(t)
    names = sorted({lab for t in tasks for r in (t.get("annotations") or t.get("predictions") or [])
                    for x in r.get("result", []) for lab in x.get("value", {}).get("rectanglelabels", [])})
    cat = {n: i + 1 for i, n in enumerate(names)}
    data = {s: {"images": [], "annotations": [],
                "categories": [{"id": 0, "name": "road-users", "supercategory": "none"}] +
                              [{"id": i, "name": n, "supercategory": "road-users"} for n, i in cat.items()]}
            for s in ("train", "valid", "test")}
    out = Path(a.out_dir)
    skipped = 0
    for t in tasks:
        ann = [x for x in (t.get("annotations") or []) if not x.get("was_cancelled")]
        if not ann and a.use_predictions:
            ann = t.get("predictions") or []
        if not ann:
            skipped += 1
            continue
        src = image_path(t["data"]["image"], root)
        split = next((s for s in ("test", "valid") if any(k in src.name for k in keys[s])), "train")
        d = data[split]
        (out / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out / split / src.name)
        img_id = len(d["images"]) + 1
        results = [x for x in ann[-1]["result"] if x.get("type") == "rectanglelabels"]
        w = results[0]["original_width"] if results else None
        h = results[0]["original_height"] if results else None
        if w is None:
            import cv2
            h, w = cv2.imread(str(src)).shape[:2]
        d["images"].append({"id": img_id, "file_name": src.name, "width": w, "height": h})
        for x in results:
            v = x["value"]
            bw, bh = v["width"] * w / 100, v["height"] * h / 100
            d["annotations"].append({"id": len(d["annotations"]) + 1, "image_id": img_id,
                                     "category_id": cat[v["rectanglelabels"][0]],
                                     "bbox": [v["x"] * w / 100, v["y"] * h / 100, bw, bh],
                                     "area": bw * bh, "iscrowd": 0})
    for s, d in data.items():
        if d["images"]:
            (out / s / "_annotations.coco.json").write_text(json.dumps(d), encoding="utf-8")
        print(f"{s:6s} {len(d['images']):5d} images {len(d['annotations']):7d} boxes")
    print(f"classes: {', '.join(names)}")
    if skipped:
        print(f"skipped {skipped} frames with no finished labels")
    if not data["valid"]["images"] or not data["test"]["images"]:
        print("WARNING: valid/ or test/ is empty; check --valid / --test")


if __name__ == "__main__":
    main()
