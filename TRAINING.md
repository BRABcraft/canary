# Training CANARY's detector on the Miovision footage

Goal: teach the detector what *our* camera sees (far-side queues, night,
pickups vs. real trucks), then measure the improvement on hours it never saw.
Commands are for PowerShell in the `canary` folder with the venv active
(`.\.venv\Scripts\Activate.ps1`).

Time estimates below are rough guesses, not measurements.

## 1. Pick the split before you label anything

Split by **video hour**, never by frame (neighbouring frames are near-copies,
and mixing them makes the test score look better than it is).

| Split | Files (`MIOP000769_2026_12_04-1220.<n>.mp4`) | Conditions |
|---|---|---|
| train | `00004`, `00021`, `00036`, `00090`, `00130` | dusk peak, rain, night, dawn, night |
| valid | `00113` | pre-dawn night |
| test  | `00070` (day), `00152` (night) | never used for training or tuning |

## 2. Extract frames (round 1: one every 60 s, 480 frames)

```powershell
$V = "$HOME\Downloads\miovision sample"
foreach ($n in "00004","00021","00036","00070","00090","00113","00130","00152") {
  py -m canary frames "$V\MIOP000769_2026_12_04-1220.$n.mp4" frames\round1 --every 60 --max 60
}
```

Frames show vehicles and people: keep them on team devices and delete them when
training is done (project privacy rule). `frames/` is git-ignored.

## 3. Pre-label them with the current model

```powershell
py scripts\prelabel.py frames\round1 frames\round1_tasks.json --site sites\miovision_dec2026.json
```

This puts CANARY's own boxes on every frame so people correct boxes instead of
drawing all of them (about 10-20 vehicles per frame at this site).

## 4. Label

**Fastest: the CANARY labeler**, a separate self-contained folder
(`canary-labeler`, kept outside this repo; copy it to each labeler's computer).
Open its `index.html` in Chrome or Edge, load the `round1` frames folder and
`round1_tasks.json`, fix the pre-labels with one-key shortcuts, and export. Its
`README.md` has the keys. Then skip to step 5 with its export file.

**Alternative: Label Studio** (free, runs on your laptop, nothing uploaded):

Install it once in its own environment (it has many dependencies):

```powershell
py -m venv $HOME\ls-env
& $HOME\ls-env\Scripts\pip.exe install label-studio
```

Start it (every time):

```powershell
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = "true"
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = "$HOME\Downloads\canary"
& $HOME\ls-env\Scripts\label-studio.exe start
```

In the browser:

1. Create a project named `canary-round1`.
2. **Settings > Labeling Interface > Code**, paste:

```xml
<View>
  <Image name="image" value="$image" zoom="true"/>
  <RectangleLabels name="label" toName="image">
    <Label value="car"/><Label value="pickup"/><Label value="van"/>
    <Label value="motorcycle"/><Label value="bus"/><Label value="school_bus"/>
    <Label value="box_truck"/><Label value="single_unit_truck"/><Label value="tractor_trailer"/>
    <Label value="car_with_trailer"/><Label value="truck"/>
    <Label value="cyclist"/><Label value="pedestrian"/><Label value="scooter"/>
  </RectangleLabels>
</View>
```

3. **Settings > Cloud Storage > Add Source Storage > Local files**, absolute
   path `C:\Users\Bradl\Downloads\canary\frames\round1`. Save, but do **not**
   click Sync (the tasks file below brings the frames in with their boxes).
4. **Import** > upload `frames\round1_tasks.json`.

### Labeling rules (agree on these first; consistency matters more than speed)

- Box **every road user on the road**, including far-side queued cars down to
  about 8 px tall. Skip vehicles in parking lots and anything off the road.
- Box only the **visible** part of a partly hidden vehicle.
- Use the detailed type: `pickup`, `van`, `school_bus`, `box_truck` ... Use
  `truck` only when you can't tell. Most of the model's "truck" pre-labels at
  this site are really pickups, SUVs or vans: fix them.
- A vehicle towing a trailer is **one** box around both (`car_with_trailer`,
  or `tractor_trailer` for a semi).
- Delete pre-label boxes on signal heads, poles, signs and shadows.
- Two people each re-check 10% of the other's frames and talk through
  disagreements.

Detailed labels are counted as CANARY's types (pickup and van as car,
box_truck as truck ...) through `ALIASES` in `canary/detect.py`, but the
dataset keeps the detail for later truck classification.

## 5. Export and build the dataset

**Export > JSON** (not JSON-MIN), save as `frames\round1_export.json`, then:

```powershell
py scripts\ls_to_coco.py frames\round1_export.json dataset\round1 --valid ".00113_" --test ".00070_,.00152_"
```

Keep the dots and underscores in the split keys: they match the video number in
the file name and not a frame number. The script prints images and boxes per
split; check that train, valid and test are all non-empty.

## 6. Train (Colab, a friend's GTX 1080 Ti, or split across both)

First time **one epoch** to get a real time estimate (`--benchmark`), then train.
A checkpoint (`last.ckpt`) is saved after every epoch, so training can stop at
any time and continue later with `--resume`, on the same or another computer.

**Option A: Google Colab (free T4 GPU).** Zip `dataset\round1`, upload it to a
**private** Google Drive folder, open a notebook (**Runtime > Change runtime
type > T4 GPU**), upload `scripts/finetune_rfdetr.py` to its file panel:

```python
from google.colab import drive; drive.mount('/content/drive')
!unzip -q /content/drive/MyDrive/canary/round1.zip -d /content/canary_dataset
!pip install -q "rfdetr[train,loggers]==1.12.1"
!python finetune_rfdetr.py --data /content/canary_dataset --out /content/drive/MyDrive/canary/out --benchmark
!python finetune_rfdetr.py --data /content/canary_dataset --out /content/drive/MyDrive/canary/out --epochs 40
# Colab disconnected? Run the same line with --resume added:
!python finetune_rfdetr.py --data /content/canary_dataset --out /content/drive/MyDrive/canary/out --epochs 40 --resume
```

Keep `--out` on Google Drive so the checkpoints survive a disconnect.

**Option B: the GTX 1080 Ti** (setup in "Using the GTX 1080 Ti" below):

```powershell
py scripts\finetune_rfdetr.py --data dataset\round1 --out output\round1 --benchmark
py scripts\finetune_rfdetr.py --data dataset\round1 --out output\round1 --epochs 40
py scripts\finetune_rfdetr.py --data dataset\round1 --out output\round1 --epochs 40 --resume   # after a stop
```

On this card the script trains in full fp32 automatically (its fp16 is very
slow). If it runs out of memory, use `--batch 4 --accum 4` (same effective batch).

**Moving a run between computers:** copy the whole `--out` folder (it holds
`last.ckpt`) and run the same command with `--resume`. Use rfdetr 1.12.1 on both.
Two computers cannot usefully train the *same* model at the *same* time over the
internet; split the training in time, not in parallel.

`--data` must point at the folder that holds `train/`, `valid/` and `test/`.
Training stops early when the validation score stops improving. Afterwards copy
`checkpoint_best_total.pth` from the output folder to `models\round1.pth`.

## 7. Measure the improvement (before vs. after)

```powershell
py scripts\eval_detector.py dataset\round1\test                                # off-the-shelf COCO model
py scripts\eval_detector.py dataset\round1\test --weights models\round1.pth    # fine-tuned
```

Report precision and recall per type. To show day and night separately, make two
test folders (run step 5 twice with `--test ".00070_"` and `--test ".00152_"`).

## 8. Use it, then measure counts

1. Put the checkpoint in the site file: `"detector": {"type": "rfdetr", "size": "nano", "weights": "models/round1.pth", "threshold": 0.1}`
   and set `"process_fps": 10` for real runs.
2. Calibrate the camera view (README: `calibrate`, `scale`, `zones`). This needs
   the intersection's location on Google Maps.
3. Hand-count 15-minute blocks from the test hours into `manual\..._tally.csv`
   (columns `bin,mode,count`), then:

```powershell
py -m canary process "$V\MIOP000769_2026_12_04-1220.00070.mp4" sites\miovision_dec2026.json --out runs\dec07_1000
py -m canary analyze runs\dec07_1000
py -m canary validate-counts runs\dec07_1000 manual\dec07_1000_tally.csv
```

That is CANARY's first real count-accuracy number.

## 9. Round 2: label where it fails

Look at the test frames the fine-tuned model gets wrong (usually night and the
far-side queue), extract more frames from those conditions
(`--every 30` on the train hours), pre-label them **with the new weights**
(`py scripts\prelabel.py ... --weights models\round1.pth`), correct, and retrain.
Aim for about 1,500-3,000 labeled frames in total and at least 500 boxes of each
heavy-vehicle type. Keep the same test hours so rounds stay comparable.

## Splitting the work

| Work | How to split it | Tool |
|---|---|---|
| Labeling (the biggest job) | Give each person their own frames folder and Label Studio project; merge the exports | `prelabel.py` per folder; `ls_to_coco.py export_a.json export_b.json dataset\round1 ...` |
| Processing many hours of video | Each computer takes a shard of the video list; finished runs are copied into one folder | `py -m canary batch <videos or folder> <site> --out runs\dec2026 --shard 1/2` (2/2 on the other computer); `batch-status` shows progress |
| Detector training | In time, not in parallel: stop and `--resume`, on the same or another computer | `finetune_rfdetr.py ... --resume` |
| PathLSTM training | No need: minutes on a laptop CPU | `train-predictor` |

`batch` skips videos that already have a finished run, so it is also how you
resume a stopped processing job: run the same command again.

## Using the GTX 1080 Ti

The 1080 Ti (Pascal, compute 6.1, 11 GB) works, with two conditions:

1. **PyTorch 2.14 or older, CUDA 12.6 build.** From PyTorch 2.15 the CUDA builds
   no longer include Pascal kernels (this laptop's CANARY environment has 2.15).
2. **NVIDIA driver from the 580 branch** (the last mainline branch for GTX 10-series cards).

On the friend's computer (Python 3.12):

```powershell
git clone <the canary repo>   # or copy the folder, without .venv
cd canary
py -3.12 -m venv .venv-gpu
.\.venv-gpu\Scripts\Activate.ps1
pip install "torch==2.14.*" torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt "rfdetr[train,loggers]==1.12.1"
py -m canary gpu-check
```

`gpu-check` must say the GPU works; if it reports missing `sm_61` kernels, the
wrong PyTorch build was installed. Then measure real speed on 2 minutes of video:

```powershell
py -m canary process "<video>" sites\miovision_dec2026.json --out runs\gpu_test --max-seconds 120 --batch 8
```

What we did **not** do for this card, on purpose: fp16 / TensorRT / torch.compile.
Pascal's fp16 is very slow and torch.compile's GPU backend needs a newer card;
fp32 plus batching (`--batch 8`) is the right setting here.

## Time estimates

Measured on this laptop's CPU: detection takes 203 ms per frame and everything
else about 5 ms, so a GPU speeds processing up almost in proportion to its
detection speed. GPU and training figures are **estimates** until `--benchmark`
and the 2-minute `process` test above are run.

| Job | Laptop CPU | GTX 1080 Ti (estimate) |
|---|---|---|
| Process 1 hour of video at 10 fps (36,000 frames) | about 2.2 h (measured speed) | about 12-20 min |
| Process the 8 hours we have | about 18 h | about 1.5-3 h |
| Process the whole Dec 4-10 recording (about 150 h, if the city shares it) | about 14 days | about 1.5-2 days |
| Label 480 frames with pre-labels (about 1-2 min per frame) | 8-16 person-hours | same (people, not computers) |
| Label 3,000 frames | 50-100 person-hours | same |
| Train nano, 480 frames, 40 epochs | days | roughly 15-45 min |
| Train nano, 3,000 frames, 40 epochs | not practical | roughly 1-3.5 h |
| Train PathLSTM | minutes | minutes |

Detector training time depends on the number of **labeled frames**, not on hours
of video, so "training on all the hours" means labeling frames from all of them.
