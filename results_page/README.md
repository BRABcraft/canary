# Results page and research scripts (December 2026 study)

These are the scripts that turned the week of city video (Dec 4 to 11, 2026, one
intersection) into `canary_results.html` and the report figures. They are kept
here as they were used, so the results can be checked and repeated. They are
research scripts, not a polished tool: several numbers are tuned to this one
camera (its view, its roads and its lens), and some steps were checked by eye
between runs.

Nothing in this folder contains footage or results. The page they build shows
real vehicles and people, so it is never committed (see `.gitignore`) and is
shared only within the team.

## Before you start

- Run them from the folder that holds both `canary` (this repo) and
  `canary_results` (the run folders from `canary batch`, in
  `canary_results/runs/final`).
- Make a scratch folder for the working files. Most scripts take it as their first
  argument (`S` below). Copy `P.npy` (camera height, angle and lens) and `rv.npy`
  (the camera's small turn each hour) from this folder into it.
- The 8 sample hours used for pictures and replays are read from
  `miovision sample/`; the full week of video from the external drive
  (`D:/MIOP000769_2026_12_04-1220`). Change those paths if yours differ.
- Use the CANARY environment: `canary\.venv\Scripts\python.exe`.

## Order

| Step | Script | What it does |
|---|---|---|
| 1 | `cam.py` | Camera model: lens bend and pixel-to-ground conversion (used by the others) |
| 2 | `reg.py S k n` | Lines every hour up to a common view (the camera turned about 4 degrees in the week) |
| 3 | `an.py`, `cl.py`, `nm.py`, `n2.py` | Shared helpers: trajectories, count lines, double-box removal, the near-miss rules |
| 4 | `run.py S k n` | For every hour: counts, near misses and speeds into `S/all/` (run several copies with different `k`, same `n`) |
| 5 | `ev.py S` | Detector accuracy before and after training, on the 44 test pictures |
| 6 | `build.py S`, `tk.py S` | Page data (`D.json`, `R.json`): charts, vehicle paths, close-crossing replays |
| 7 | `score.py S` | Left-turn safety score and the share of left turns with a near miss |
| 8 | `weather.py S` | Weather vs. near misses (needs `canary weather NTU ...` first) |
| 9 | `rainfilter.py`, `raindrop.py`, `recover.py` | The wet-road check: near misses the smooth-path filter rejected, checked in video and added back |
| 10 | `people_near.py`, `people_view.py`, `people_build.py` | Close passes between vehicles and people walking or biking, with contact sheets to check by eye |
| 11 | `mk.py S` | Writes `canary_results.html` from `page.html` and the data above |
| - | `clips.py N` | Video clips (1 to 4) with boxes, paths and a gap timer |
| - | `pipeline_figure.py [out.png]` | The pipeline figure for the report |

Steps 9 and 10 list the events that were confirmed or rejected after looking at
the video; those lists belong to this study only.
