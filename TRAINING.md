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

## 4. Label in Label Studio (free, runs on your laptop, nothing uploaded)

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

## 6. Train on Google Colab (free GPU)

A laptop CPU is far too slow for real training. Zip `dataset\round1`, upload
it to a **private** Google Drive folder, then in a new Colab notebook
(**Runtime > Change runtime type > T4 GPU**):

```python
from google.colab import drive; drive.mount('/content/drive')
!unzip -q /content/drive/MyDrive/canary/round1.zip -d /content/canary_dataset
!pip install -q "rfdetr[train,loggers]==1.12.1"
# upload scripts/finetune_rfdetr.py to the notebook's file panel, then:
!python finetune_rfdetr.py --data /content/canary_dataset --size nano --epochs 40 --out /content/drive/MyDrive/canary/out
```

Training on a Windows laptop also works for a quick check (very slow); run
`$env:PYTHONUTF8 = "1"` first so RF-DETR's result tables print.

Check the path after unzipping: `--data` must point at the folder that holds
`train/`, `valid/` and `test/`. Training stops early when the validation score
stops improving. Afterwards copy the best checkpoint (the trainer names it, for
example `checkpoint_best_total.pth`) to `models\round1.pth`.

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
