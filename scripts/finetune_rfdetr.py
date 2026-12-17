"""Fine-tune RF-DETR on our labeled frames: on Colab, a friend's GPU, or split
across both.

    # Colab (T4):         !pip install "rfdetr[train,loggers]==1.12.1"
    # GTX 1080 Ti (Pascal): see TRAINING.md for the PyTorch 2.14 + cu126 install

    py scripts\\finetune_rfdetr.py --data dataset\\round1 --out output\\round1 --benchmark   # time 1 epoch first
    py scripts\\finetune_rfdetr.py --data dataset\\round1 --out output\\round1 --epochs 40

Split training: a checkpoint (output\\round1\\last.ckpt) is saved after every
epoch. Stop any time (Ctrl+C, a Colab disconnect, the computer is needed back),
then start the same command with --resume: it continues from the last finished
epoch toward the same --epochs total. To move training to another computer,
copy the whole output folder there and resume (use the same rfdetr version).

Precision: on GPUs older than Volta (GTX 10-series and earlier) mixed precision
falls back to fp16, which these cards run very slowly, so --precision auto
trains in full fp32 there; newer GPUs keep RF-DETR's mixed precision.

The dataset is COCO format with train/ valid/ test/ folders, each with an
_annotations.coco.json (scripts/ls_to_coco.py or a Roboflow COCO export). Class
names: CANARY's types or the detailed names in canary/detect.py ALIASES.

Afterwards copy the best checkpoint (checkpoint_best_total.pth in the output
folder) to models\\ and set it as "weights" in the site file's "detector".
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

if sys.platform == "win32":   # RF-DETR prints Unicode tables; the Windows console default (cp1252) crashes on them
    sys.stdout.reconfigure(encoding="utf-8"); sys.stderr.reconfigure(encoding="utf-8")


def pick_precision(choice: str, device: str | None):
    """RF-DETR amp_dtype for this GPU: None = full fp32."""
    import torch
    if choice == "fp32":
        return None
    if choice in ("fp16", "bf16"):
        return choice
    if (device or "cuda").startswith("cuda") and torch.cuda.is_available():
        idx = int(device.split(":")[1]) if device and ":" in device else 0
        cap = torch.cuda.get_device_capability(idx)
        if cap < (7, 0):
            print(f"{torch.cuda.get_device_name(idx)} (compute {cap[0]}.{cap[1]}) has slow fp16: training in fp32.")
            return None
    return "auto"


def count_images(data: Path, split: str) -> int:
    f = data / split / "_annotations.coco.json"
    return len(json.loads(f.read_text(encoding="utf-8"))["images"]) if f.exists() else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset folder with train/ valid/ test/")
    ap.add_argument("--size", default="nano", choices=["nano", "small", "medium"])
    ap.add_argument("--epochs", type=int, default=40, help="total epochs (also the target when resuming)")
    ap.add_argument("--batch", type=int, default=8, help="images per step; lower it if the GPU runs out of memory")
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation (effective batch = batch x accum)")
    ap.add_argument("--out", default="output")
    ap.add_argument("--resume", nargs="?", const="auto",
                    help="continue a stopped run: a checkpoint path, or no value for <out>/last.ckpt")
    ap.add_argument("--device", help="cuda, cuda:1 or cpu (default: the GPU if there is one)")
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    ap.add_argument("--workers", type=int, default=2, help="data-loading processes")
    ap.add_argument("--benchmark", action="store_true", help="train 1 epoch, report the time per epoch, then stop")
    a = ap.parse_args()

    from rfdetr import RFDETRMedium, RFDETRNano, RFDETRSmall
    sizes = {"nano": RFDETRNano, "small": RFDETRSmall, "medium": RFDETRMedium}
    data, out = Path(a.data), Path(a.out)
    n_train = count_images(data, "train")
    if not n_train or not count_images(data, "valid"):
        sys.exit(f"{data} needs train/ and valid/ folders with _annotations.coco.json")

    resume = None
    if a.resume:
        resume = out / "last.ckpt" if a.resume == "auto" else Path(a.resume)
        if not resume.exists():
            sys.exit(f"No checkpoint to resume from at {resume}")
        print(f"Resuming from {resume}")

    kw = dict(dataset_dir=str(data), batch_size=a.batch, grad_accum_steps=a.accum, num_workers=a.workers,
              amp_dtype=pick_precision(a.precision, a.device), early_stopping=True)
    if a.device:
        kw["device"] = a.device
    model = sizes[a.size](**({"device": a.device} if a.device else {}))

    if a.benchmark:
        bench = out / "_benchmark"
        t = time.time()
        model.train(epochs=1, output_dir=str(bench), **kw)
        sec = time.time() - t
        shutil.rmtree(bench, ignore_errors=True)
        print(f"\n1 epoch over {n_train} training images took {sec / 60:.1f} min (includes start-up and validation).")
        print(f"Estimate for {a.epochs} epochs: about {sec * a.epochs / 3600:.1f} h "
              f"(early stopping often ends sooner; the first epoch is the slowest).")
        return

    model.train(epochs=a.epochs, output_dir=str(out), resume=str(resume) if resume else None, **kw)
    if count_images(data, "test"):
        print(model.evaluate(split="test", dataset_dir=str(data)))


if __name__ == "__main__":
    main()
