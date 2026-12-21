# CANARY labeler

A one-file labeling tool (`index.html`) made for fixing CANARY's pre-labels fast.
This folder is self-contained: copy it anywhere (a USB drive, a teammate's
laptop) and open `index.html` in Chrome or Edge. No install, no internet, and
nothing leaves the computer. It replaces Label Studio for this project, and its
export works with CANARY's `scripts\ls_to_coco.py` exactly like a Label Studio export.

## Start

1. Get the frames folder (`round1`) and the pre-label file (`round1_tasks.json`,
   made by CANARY's `scripts\prelabel.py`). They can be anywhere on your computer.
2. Double-click `index.html` in this folder (or drag it into Chrome or Edge).
3. Click **Frames folder** and pick the `round1` folder, then **Tasks or export
   JSON** and pick `round1_tasks.json`.
4. Type your name. If several people share the work, everyone loads the **same**
   files and picks a different **Part** (1 of 4, 2 of 4, ...). Each part is one
   block of frames (part 2 of 4 = the second quarter), shown under the boxes as
   "frames 101 to 200". **Everyone must type the same "of" number**: one person
   on "1 of 2" and others on "3 of 4" would label some frames twice and skip others.

## Labeling a frame

Most boxes are already there (dashed = model's guess, with its confidence).

1. Fix the wrong ones: click a box, press its class key (for example `2` = pickup).
   A box you touch turns solid (confirmed).
2. Delete junk: click it, press `X` or `Delete`.
3. Draw what is missing: drag on empty road (`Shift`+drag to draw on top of another box).
4. Press **Enter** (or Space): the frame is saved and the next unfinished one opens.

Dashed boxes still on screen when you press Enter are saved as correct, so look
at each before you press it. Model guesses below the **Hide below** confidence
(0.40 at the start) are hidden and **not** saved. Raise it if you spend more time
deleting junk; lower it if you keep redrawing cars the model did find. Copies of
the same vehicle (one "car" box and one "truck" box on it) are merged when the
file loads, keeping the more confident one.

| Key | Action |
|---|---|
| `1` `2` `3` ... `0` `Q` `W` `E` `R` | set the class of the selected box (and of new boxes) |
| `Enter` / `Space` | frame is correct: save, go to the next unfinished frame |
| `X` / `Delete` | delete the selected box |
| `Tab` / `Shift`+`Tab` | select the next / previous box, left to right |
| `Ctrl`+`Z` | undo |
| `→` `←` | next / previous frame (no save) |
| `N` | next unfinished frame |
| mouse wheel, right-drag | zoom, pan; `F` fits the image again |
| hold `H` | hide all boxes to see the road |
| `U` | mark this frame unfinished again |

Classes: car, pickup, van, motorcycle, bus, school_bus, box_truck,
single_unit_truck, tractor_trailer, car_with_trailer, truck (only when unsure),
cyclist, pedestrian, scooter. The labeling rules are in `TRAINING.md`, step 4.

## Saving

- Every change is saved automatically in the browser. Closing the tab and opening
  the page again (with the same files loaded) continues where you stopped.
- **Export finished frames** downloads `round1_export_<your name>.json`. Export
  at the end, and now and then as a backup (browser data can be cleared).
- To continue on another computer, load the frames folder and your last export
  instead of the tasks file.

## After labeling

Send the export file(s) to whoever trains. They build the dataset with:

```powershell
py scripts\ls_to_coco.py round1_export_ana.json round1_export_ben.json dataset\round1 --valid ".00113_" --test ".00070_,.00152_"
```

Run it in the canary folder. Each frame keeps the image path from the tasks file
(`frames/round1/...`), so the images must be in the canary folder's
`frames\round1` on the computer that runs this command.
