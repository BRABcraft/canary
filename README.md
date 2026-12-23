# CANARY Tier 3: portable intersection near-miss AI

Put a camera on a tripod at an intersection, record, and CANARY measures what
happened: who used the intersection, how fast vehicles went, and the near misses
(PET, TTC, hard braking). It can also train an experimental path predictor that
tries to see conflicts coming 1–3 seconds ahead.

**Status (Dec 23, 2026):** CANARY has processed one week (168 hours) of real city
video from one signalized intersection in Virginia Beach, and 32 automated tests
pass. The first results and the accuracy checks are below. The path predictor
(PathLSTM) has been trained only on **synthetic** intersections and was not used
for these results.

```
video ──► 1 detect (RF-DETR) ──► 2 track (ByteTrack) ──► 3 map to road (homography)
      ──► 4 trajectories (meters, smoothed) ──► 5 measure: counts, speeds, PET/TTC conflicts
      ──► 6 risk summary + report.md          ──► 7 PathLSTM: predict next 3 s, early warnings
```

## First real results (December 4-11, 2026)

Early results from **one intersection**. They are near misses, not crash rates.

| Measure | Result |
|---|---|
| Vehicles counted | about 239,000 |
| Left turns followed | 26,739 |
| Close left-turn crossings (gap under 3 s) | 1,925 |
| Left turns with a near miss | 5.9%* |
| Hour with the highest near-miss share | 10 a.m., 10.3% of left turns |
| Left-turn safety score (0 to 100) | 97.4 |
| Close passes with people walking or biking | 23 |
| Wet roads vs. dry, same times of day | 109 vs. about 114 expected: no clear difference |

\* The 5.9% covers only the 26,739 left turns followed from entry to exit. The 1,925
crossings also include turns that were followed only part of the way, so dividing
1,925 by 26,739 gives a different number (7.2%).

**How the score works:** a left turn earns 100 points if no other vehicle crossed
its path within 3 seconds, and proportionally less for a smaller gap (1.5 s earns
50, 0 s earns 0). The score is the average over all left turns
(`turn_margin_score` in `canary/risk.py`). It is not calibrated against crashes.

**How accurate was it?**

- **Finding vehicles:** we labeled 496 pictures: 432 for training, 20 for validation
  and 44 for testing. On the 44 test pictures (335 vehicles), the share of vehicles found went from 78% before training to 79% after, and box
  accuracy went from 89% to 93%.
- **Counting:** four 4-minute counts by hand vs. CANARY: 86 vs. 88, 64 vs. 63,
  25 vs. 26, and 45 vs. 37. In the last one, on the far-left road, CANARY missed 18%.
- **People walking or biking:** found by RF-DETR with its original pretrained weights,
  not the ones we trained (see below). CANARY first flagged 81 close passes. Checking them
  by eye and correcting the gap times left 23, so a person must review these.
- **Vehicle close crossings:** we looked at 103 flagged crossings in the video. We
  have **not** yet timed the gaps by hand.
- **Distance:** a 12-foot lane measured 11.7 feet (about 2.5% off). Speeds have not
  been checked against a car driven at a known speed.

## The two models you train

| Model | What it learns | Labels needed | Where it trains | Proof it works |
|---|---|---|---|---|
| **Road-user detector** (RF-DETR fine-tune) | Spot cars, trucks, buses and other vehicles in *our* camera's view. People are found with pretrained weights for now | ~1,500–3,000 boxed frames | Google Colab GPU (`scripts/finetune_rfdetr.py`) | `scripts/eval_detector.py`: precision/recall before vs after fine-tuning |
| **PathLSTM** (experimental) | Where each road user will be in the next 1–3 s, from its last 1 s | **None.** A track's future positions are its own labels | This laptop, minutes (`train-predictor`) | Error vs the constant-velocity baseline on a held-out session; early-warning recall, lead time and precision (`eval-warning`) |

## Setup (once)

The virtual environment is already in `.venv` (Python 3.12, CPU PyTorch). In PowerShell:

```powershell
cd $HOME\Downloads\canary
.\.venv\Scripts\Activate.ps1
python -m pytest            # should say 32 passed
python -m canary demo       # synthetic run -> runs\synthetic_demo\report.md
```

To rebuild on another computer: `py -3.12 -m venv .venv`, then install CPU torch
(see `requirements.txt`), then `pip install -r requirements.txt`.

## Gathering footage: field protocol

**Camera settings**
- 1080p, **30 fps**. 60 fps is fine; 4K is not needed and is slow to process.
- **Turn off image stabilization**, and use the **"Linear"/no-fisheye lens mode** if the
  camera has one (GoPro: Lens = Linear). Both warp the picture and break the
  pixels-to-meters calibration.
- Lock exposure or leave it on auto, but don't zoom during a session.

**Placement**
- Stand at a corner, behind the curb, on the sidewalk side. Aim diagonally across
  the intersection so you can see both crossing streets, the crosswalks and the turn lanes.
- **Higher is better.** A taller tripod or a monopod extension sees over cars and
  reduces hidden road users. Weigh it down.
- Frame at least two lane-line dashes in view (for the scale check).
- **Don't touch the camera during a session.** If it gets bumped, note the time;
  you'll recalibrate from a frame after the bump.

**Every session (2 hours)**
1. Written permission, supervising adult, dry forecast. Sign on the tripod
   ("Student traffic-safety study, counts only, no video kept").
2. Note the **start clock time**, the site name, the weather and the light.
3. Name the file `SITE_YYYYMMDD_HHMM.mp4` (for example `oceanlakes_20261205_1600.mp4`) and put it in `videos\`.
4. **Ground truth while recording** (this is what makes the AI credible):
   - Two teammates tally counts by mode in 15-minute blocks → `manual\SITE_DATE_tally.csv`
     with columns `bin,mode,count` (bin 0 = first 15 minutes).
   - Optional speed check: an adult drives through at a steady 15, 25 or 35 mph
     (GPS speed app). Write down the **video time** of each pass → `manual\SITE_DATE_gps.csv`
     with columns `t,true_mph`.
5. **Process within 24 hours, then delete the video** (project privacy rule). Only
   the CSVs are kept.

**How much:** aim for 6–8 sites × 2–3 sessions. Include one busy arterial
(~50,000 vehicles/day) and one local street (~2,000), with peak and off-peak hours.

## Pedestrians, cyclists and motorcyclists (Dec 19, 2026)

CANARY uses RF-DETR in two passes: our fine-tuned weights find vehicles, and
RF-DETR nano with its original COCO weights finds people and bikes. Our training
pictures had too few people to learn from (12 labeled pedestrians, no cyclists).
**`process` and `batch` run both passes on each video**, so one command gives both
`tracks.csv` and `people.csv` (add `--no-people` for vehicles only). The people pass runs on an NVIDIA card
through PyTorch if there is one, and otherwise through OpenVINO on an Intel
graphics chip or the CPU. For run folders made before this change:

```powershell
py -m canary people "D:\videos" sites\miovision_dec2026.json --runs runs\final
```

It looks at one packed picture set every 4 seconds, confirms each possible
person, and follows only real ones at 5 frames a second (`canary/people.py`
explains the steps). Each run folder gets `people.csv`, which `analyze` adds to
the vehicle tracks by itself. Stop it any time; the same command continues where
it left off. Keep the laptop plugged in: on battery the graphics chip slows down.

Limits: someone in view for less than 4 seconds can be missed (`--every 2`
finds more and takes about twice as long), and people who never move are dropped.

## Speed (Dec 21, 2026)

- **Overlapped steps.** While the detector works on one batch of frames, a second
  thread reads the next frames from the video and a third tracks the batch before.
  The output is byte-for-byte the same as running them one after another (tested on
  real video and in `tests/test_pipeline.py`). The gain is largest on a GPU, where
  the detector no longer waits for the CPU; on a CPU-only laptop it is small (about
  3%). `--no-overlap` turns it off.
- **Compiled detector.** RF-DETR's compiled predictor gives the same boxes about 7%
  faster on a CPU, probably more on a GPU. If compiling fails (older PyTorch), CANARY
  falls back to the plain model by itself. Set `"optimize": false` in the site
  file's `detector` settings to turn it off.

## Labeling tool and results page

- `labeler/`: the one-file labeling tool (open `labeler/index.html` in Chrome or
  Edge). Parts are now blocks of frames (part 2 of 4 = the second quarter), shown on
  screen as a frame range; everyone must use the same "of" number.
- `results_page/`: the scripts that built `canary_results.html` and the report
  figures for the December 2026 study, with the order to run them in. The page
  itself shows real people and vehicles and is never committed.

## Weather

Download real hourly weather from the nearest airport, then compare it with the results:

```powershell
py -m canary weather NTU 2026-12-04 2026-12-12 --out weather.csv
```

`NTU` is Oceana in Virginia Beach and `ORF` is Norfolk. A dry airport doesn't prove the road was
dry, so check the pavement in the video too. Compare wet hours with dry ones at the same time of day.

## Processing a session

Once per camera position (pick a frame where the road is visible):

```powershell
python -m canary new-site sites\oceanlakes_main.json --speed-limit 45
python -m canary calibrate videos\oceanlakes_20261205_1600.mp4 sites\oceanlakes_main.json
python -m canary scale     videos\oceanlakes_20261205_1600.mp4 sites\oceanlakes_main.json
python -m canary zones     videos\oceanlakes_20261205_1600.mp4 sites\oceanlakes_main.json
py -m canary mask          videos\oceanlakes_20261205_1600.mp4 sites\oceanlakes_main.json
```

- **calibrate:** click 4–8 spots on the road surface that you can also find on
  Google Maps satellite view (crosswalk corners, stop-bar ends, lane-line ends),
  spread over the whole area. Then type each spot's `lat,lon` (right-click it in
  Google Maps). Aim for a calibration error under 0.5 m.
- **scale:** click both ends of one lane dash. It should read about 10 ft (a dash
  plus its gap is about 40 ft). If it's way off, redo the calibration.
- **zones:** draw one polygon per approach named `N`, `S`, `E`, `W` (the side the
  traffic comes from), plus crosswalks if you like (`XW_N`, ...). Turning
  movements come from these.
- **mask:** outline every road surface (all lanes, the intersection box,
  crosswalks). Leave out parking lots, signal heads, poles and sky. Boxes whose
  bottom edge is outside the mask are ignored. Without a mask, parked cars and
  signal heads reach the tracker.

Then, for every video:

```powershell
# quick test on the first 2 minutes
python -m canary process videos\oceanlakes_20261205_1600.mp4 sites\oceanlakes_main.json --out runs\test --max-seconds 120
# full session (CPU: about 0.2 s per processed frame -> a 2-hour video at 10 fps takes ~4 hours; run it overnight,
#  or set "process_fps": 5 in the site file to halve that)
python -m canary process videos\oceanlakes_20261205_1600.mp4 sites\oceanlakes_main.json --out runs\oceanlakes_20261205_1600
python -m canary analyze runs\oceanlakes_20261205_1600
```

Open `runs\...\report.md`. Then validate it against the human data:

```powershell
python -m canary validate-counts runs\oceanlakes_20261205_1600 manual\oceanlakes_20261205_tally.csv
python -m canary validate-speeds runs\oceanlakes_20261205_1600 manual\oceanlakes_20261205_gps.csv
python -m canary flag videos\oceanlakes_20261205_1600.mp4 manual\oceanlakes_20261205_flags_A.csv   # reviewer A: SPACE at each near-miss
python -m canary validate-conflicts runs\oceanlakes_20261205_1600 manual\oceanlakes_20261205_flags_A.csv --flags2 manual\oceanlakes_20261205_flags_B.csv
python -m canary review videos\oceanlakes_20261205_1600.mp4 runs\oceanlakes_20261205_1600   # y/n on each CANARY conflict
```

## Training the models

**Detector fine-tune (after the first 2–3 sessions).** Step-by-step guide,
including labeling with pre-filled boxes: [TRAINING.md](TRAINING.md).
1. `python -m canary frames videos\X.mp4 frames\X --every 10` saves about 400 frames per session.
2. Upload them to Roboflow (free) or Label Studio and box every road user with these
   class names: `pedestrian, cyclist, scooter, motorcycle, car, truck, bus`, or the
   detailed names listed in `ALIASES` in `canary/detect.py` (for example `pickup`,
   `van`, `box_truck`, `tractor_trailer`, `school_bus`); detailed names count as
   their CANARY type but keep the detail in the dataset. Box a vehicle towing a
   trailer as **one** object (`car_with_trailer` or `tractor_trailer`).
   Include night, glare and crowded frames. Split train/valid/test **by session**,
   not by frame. Export as COCO JSON.
3. In Colab (GPU), run `scripts/finetune_rfdetr.py --data <dataset>`. Download the best checkpoint to `models\`.
4. `python scripts\eval_detector.py <dataset>\test` and again with `--weights models\<checkpoint>.pth`.
   The difference is your "before vs after" result.
5. Put the checkpoint path in each site file under `"detector": {"weights": ...}` and reprocess.
6. Delete the frames when you're done (they show people).

**PathLSTM**

```powershell
python -m canary train-predictor runs\site1_s1 runs\site1_s2 runs\site2_s1 --val-run site2_s1
python -m canary eval-warning runs\site2_s1 --model models\path_lstm.pt
```

Always hold out a whole session (`--val-run`) that the model never trained on.
`train-predictor` prints path error at 1, 2 and 3 s for the constant-velocity
baseline vs PathLSTM. `eval-warning` reports warning recall, lead time,
precision and false warnings per hour for both.

## Detection and tracking settings (Dec 16, 2026 fixes)

Three problems showed up when we ran CANARY on 8 hours of city Miovision footage:

1. **The detector threshold hid boxes from ByteTrack.** The site default was 0.4,
   so the tracker's second round (0.1-0.5 boxes that keep half-hidden road users
   tracked) almost never ran; 89% of all boxes were in that band, mostly far-side
   queues. The default is now `"threshold": 0.1`. Only boxes at 0.6+ can start a
   new track, so this does not create false tracks. `process` warns if a site
   file still uses a higher value.
2. **Signal heads, the pole and parked cars were detected as vehicles.** Two
   filters now run before tracking: the road mask above, and a static filter
   (`"static_filter"` in the site file) that drops boxes that stay in the same
   pixels for 5 minutes in 80% of frames. A stop-bar spot that empties for 15 s
   starts over, so queued traffic is not dropped. `meta.json` lists the boxes it
   learned (`static_boxes`) so you can check them.
3. **One hidden car could be counted twice.** Trajectories used to be cut at any
   gap over 0.6 s, and each piece became a separate road user. Now a gap the
   tracker bridged with the same ID (up to 2.5 s, behind a bus or truck) is
   interpolated, and a track is cut only for a longer gap or an impossible jump
   (over 35 m/s).

## What the outputs mean

| File | Contents |
|---|---|
| `tracks.csv` | Raw boxes per frame (pixels) with track IDs |
| `quality.csv` | Brightness, sharpness and camera shift each second (flags bad periods) |
| `trajectories.csv` | Each road user's path in meters every 0.1 s, with speed, acceleration and heading |
| `movements.csv` | One row per road user: type, entry/exit approach, turn, sustained speed |
| `counts_15min.csv`, `speeds.csv` | Counts by mode and movement; 85th-percentile speed and share over the limit |
| `conflicts_pet.csv` | Crossing near-misses: PET, type (vehicle-pedestrian ...), severity (severe < 1.5 s) |
| `conflicts_ttc.csv` | Time-to-collision events ≤ 1.5 s (mostly rear-end type) |
| `hard_braking.csv` | Decelerations stronger than ~0.3 g |
| `conflict_rates.csv` | Conflicts per hour and per 1,000 road users (compare sites fairly) |
| `summary.json`, `report.md` | Everything above in one page; every number traces to a CSV |

## Honest limitations

- All real results come from one camera at one intersection. Other sites may differ.
- Synthetic results show the code is consistent, **not** that it is accurate on real video.
  On synthetic data the pipeline recovered about 96% of true close calls (PET < 3 s),
  at about 77% precision. The simulated intersection is far more conflict-heavy than a real one.
- Vehicle positions use the bottom-center of the box (nearest bumper), not the vehicle center.
- PET, TTC and the risk estimate assume a flat road and a good calibration.
- The extreme-value "crash-equivalent" estimate from a few hours of video has a very
  wide range. Use it to compare sites, not as a crash forecast.
- No red-light-running detection yet (needs the signal state).
- On this laptop's CPU, processing takes roughly twice the video length at 10 fps.

## Code map

```
canary/site.py          site file, homography (pixels <-> meters), zones
canary/detect.py        RF-DETR detector, rider merging (person + bike = cyclist), road mask, static filter
canary/track.py         our ByteTrack implementation (Kalman + two-stage matching)
canary/pipeline.py      video -> tracks.csv (never writes video)
canary/trajectories.py  tracks -> smoothed trajectories in meters
canary/measures.py      movements, 15-minute counts, speeds
canary/conflicts.py     PET, TTC (ellipse bodies), hard braking
canary/risk.py          conflict rates, extreme-value estimate
canary/analyze.py       runs steps 2-6, writes report.md
canary/batch.py         many videos split across computers (--shard), people search after each video, gpu-check
canary/people.py        people pass: RF-DETR nano, pretrained weights (OpenVINO or PyTorch)
canary/weather.py       hourly airport weather lined up with clock hours
canary/predict/         PathLSTM: dataset windows, model, training, early-warning scoring
canary/synth.py         synthetic intersection for testing
canary/tools.py         calibrate / zones / mask / scale / frames / flag / review (OpenCV windows)
canary/validate.py      compare with tallies, GPS runs and human flags
scripts/                fine-tuning (resumable, GPU-aware), pre-labeling, Label Studio -> COCO, detector test
labeler/                one-file labeling tool (HTML + JS, works offline)
results_page/           research scripts behind the results page and report figures (Dec 2026)
tests/                  pytest suite
```

## Credits

Built by a team of three high school students in Virginia Beach for the
2027 Presidential SI Challenge. Much of the code was written with Claude Code, an SI
coding tool from Anthropic. CANARY uses
[RF-DETR](https://github.com/roboflow/rf-detr) (Apache 2.0) to find road users, follows
the [ByteTrack](https://arxiv.org/abs/2110.06864) method to track them, and gets hourly
weather from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/).

## License

CANARY is open source under the [MIT License](LICENSE).
