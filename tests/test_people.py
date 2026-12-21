import numpy as np
import pandas as pd

from canary.analyze import load_tracks
from canary.people import PERSON_PER_CAR, SIZE, _place, best_layout, keep_moving, vehicle_height_by_row


def boxes(tid, cls, x, y, w, h, n=20, dx=0.0, conf=0.7):
    f = np.arange(n) * 3
    x = x + dx * np.arange(n)
    return pd.DataFrame({"frame": f, "t": f / 15, "track_id": tid, "cls": cls, "conf": conf,
                         "x1": x, "y1": float(y), "x2": x + w, "y2": float(y + h)})


def scene():
    mask = np.zeros((540, 960), np.uint8); mask[150:540, 0:780] = 255
    return np.clip(0.2 * np.arange(540) - 18, 14, 180), mask


def test_layout_covers_the_road_and_points_map_back():
    car_h, mask = scene()
    pieces, n, target = best_layout(car_h, mask, 2)
    assert n <= 2 and target >= 15
    for k, px, py, x0, y0, x1, y1, s in pieces:
        assert 0 <= k < n and px + (x1 - x0) * s <= SIZE + 1 and py + int((y1 - y0) * s) <= SIZE
    rng = np.random.default_rng(0)
    for x, foot in zip(rng.uniform(10, 770, 200), rng.integers(155, 538, 200)):
        h = PERSON_PER_CAR * car_h[foot]
        seen = [(x0 <= x - 0.2 * h) and (x + 0.2 * h <= x1) and y0 <= foot - h and foot <= y1
                for _, _, _, x0, y0, x1, y1, _ in pieces]
        assert any(seen), (x, foot)                       # a whole person fits in at least one piece
    frame = np.zeros((540, 960, 3), np.uint8); frame[300:312, 400:412] = 255
    pics = np.zeros((n, SIZE, SIZE, 3), np.uint8)
    hits = 0
    for k, px, py, x0, y0, x1, y1, s in pieces:
        one = np.zeros((SIZE, SIZE, 3), np.uint8); _place(one, frame, px, py, x0, y0, x1, y1, s)
        yy, xx = np.nonzero(one[..., 0] > 128)
        if len(yy):
            hits += 1
            assert abs((xx.mean() + .5 - px) / s + x0 - 406) < 3 and abs((yy.mean() + .5 - py) / s + y0 - 306) < 3
    assert hits


def test_vehicle_height_learns_the_camera():
    rows = [boxes(i, "car", 100, y - h, 2 * h, h, 60) for i, (y, h) in enumerate([(200, 22), (300, 42), (400, 62), (500, 82)])]
    car_h = vehicle_height_by_row(pd.concat(rows), 540)
    assert abs(car_h[300] - 42) < 4 and abs(car_h[450] - 72) < 5


def test_keep_moving_drops_poles_and_drivers_and_keeps_walkers():
    p = pd.concat([boxes(1, "pedestrian", 100, 300, 12, 30, dx=3),               # walks
                   boxes(2, "pedestrian", 500, 300, 12, 30),                     # a pole
                   boxes(3, "pedestrian", 300, 200, 10, 14, dx=8),               # a driver inside a car
                   boxes(4, "motorcycle", 600, 350, 30, 34, dx=-9),              # a rider tracked as a car
                   boxes(5, "pedestrian", 100, 400, 12, 30, n=3, dx=9)])         # too short
    v = pd.concat([boxes(70, "car", 280, 190, 70, 40, dx=8), boxes(71, "car", 598, 348, 34, 38, dx=-9)])
    k = keep_moving(p, v, 5.0).drop_duplicates("track_id")
    assert sorted(k.cls) == ["motorcycle", "pedestrian"]
    assert k.set_index("cls").replaces.to_dict() == {"motorcycle": 71, "pedestrian": 0}


def test_analyze_counts_a_rider_once(tmp_path):
    v = pd.concat([boxes(70, "car", 280, 190, 70, 40, dx=8), boxes(71, "car", 598, 348, 34, 38, dx=-9)])
    v.to_csv(tmp_path / "tracks.csv", index=False)
    assert set(load_tracks(tmp_path).track_id) == {70, 71}
    boxes(1000004, "motorcycle", 600, 350, 30, 34, dx=-9).assign(replaces=71).to_csv(tmp_path / "people.csv", index=False)
    t = load_tracks(tmp_path)
    assert set(t.track_id) == {70, 1000004} and list(t.columns) == list(v.columns)


def test_waiting_cyclist_is_one_track_and_headlights_are_dropped():
    wait = boxes(1, "motorcycle", 300, 200, 9, 20, n=60).assign(car=0.04)
    ride = boxes(2, "cyclist", 301, 200, 9, 20, n=20, dx=9).assign(car=0.04)
    ride["frame"] += 62 * 3; ride["t"] = ride.frame / 15
    lights = boxes(3, "motorcycle", 600, 300, 40, 34, dx=6, conf=0.45).assign(car=0.4)
    k = keep_moving(pd.concat([wait, ride, lights]), boxes(70, "car", 10, 10, 50, 30), 5.0)
    assert k.track_id.nunique() == 1 and len(k) == 80 and set(k.cls) == {"cyclist"}


def test_people_side_by_side_stay_two():
    k = keep_moving(pd.concat([boxes(1, "pedestrian", 100, 300, 12, 30, dx=3), boxes(2, "pedestrian", 118, 300, 12, 30, dx=3)]),
                    boxes(70, "car", 10, 10, 50, 30), 5.0)
    assert k.track_id.nunique() == 2
