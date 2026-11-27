"""Fine-tune RF-DETR on our labeled Virginia Beach frames.

Run this on Google Colab with a GPU (Runtime > Change runtime type > T4 GPU);
on a laptop CPU it would take days.

    !pip install rfdetr
    !python finetune_rfdetr.py --data /content/canary_dataset --epochs 40

The dataset must be in COCO format with train/ valid/ test/ folders, each with
an _annotations.coco.json file. Roboflow exports this as "COCO JSON". Label
Studio and CVAT can export COCO too (put each split in its own folder).
Use these class names: pedestrian, cyclist, scooter, motorcycle, car, truck, bus.

Afterwards download output/checkpoint_best_total.pth (or the best checkpoint
the trainer reports) and set it as "weights" in the site file's "detector".
"""
import argparse

from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium

SIZES = {"nano": RFDETRNano, "small": RFDETRSmall, "medium": RFDETRMedium}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset folder with train/ valid/ test/")
    ap.add_argument("--size", default="nano", choices=SIZES)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    model = SIZES[a.size]()
    model.train(dataset_dir=a.data, epochs=a.epochs, batch_size=a.batch, grad_accum_steps=2,
                output_dir=a.out, early_stopping=True)
    print(model.evaluate(split="test", dataset_dir=a.data))
