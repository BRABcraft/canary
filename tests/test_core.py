import numpy as np
import pandas as pd
import pytest

from canary.conflicts import pet_conflicts, ttc_shapes
from canary.detect import Detections, merge_riders
from canary.predict.dataset import make_windows, to_agent, to_world
from canary.predict.models import PathLSTM, Predictor
from canary.site import ConflictSettings, Homography, SiteConfig, latlon_to_local, point_in_polygon
from canary.trajectories import build_trajectories


def straight(tid, cls, p0, v, t0, t1, dt=0.1):
    t = np.round(np.arange(t0, t1 + 1e-9, dt), 4)
    p = np.asarray(p0) + np.outer(t - t0, v)
    sp = np.hypot(*v)
    return pd.DataFrame({"track_id": tid, "cls": cls, "k": np.round(t / dt).astype(int), "t": t, "x": p[:, 0], "y": p[:, 1],
                         "vx": v[0], "vy": v[1], "speed": sp, "ax": 0.0, "ay": 0.0, "a_long": 0.0,
                         "heading": np.arctan2(v[1], v[0]), "x_raw": p[:, 0], "y_raw": p[:, 1]})


def test_homography_roundtrip_and_latlon():
    world = np.array([[0, 0], [20, 0], [20, 15], [0, 15], [10, 30.0]])
    img = np.array([[100, 900], [1700, 880], [1300, 420], [500, 430], [900, 250.0]])
    H = Homography.fit(img, world)
    back = H.to_world(H.to_image(world))
    assert np.allclose(back, world, atol=1e-6)
    ll = np.array([[36.8, -76.0], [36.8009, -76.0]])            # ~100 m north
    xy = latlon_to_local(ll, ll[0])
    assert abs(xy[1, 1] - 100.2) < 0.5 and abs(xy[1, 0]) < 1e-6


def test_point_in_polygon():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10.0]])
    assert point_in_polygon(np.array([[5, 5], [15, 5], [-1, -1]]), sq).tolist() == [True, False, False]


def test_merge_riders():
    d = Detections(np.array([[100, 50, 140, 160], [95, 110, 150, 170], [400, 100, 450, 150]], float),
                   np.array([0.9, 0.8, 0.7]), ["pedestrian", "bicycle", "bicycle"])
    m = merge_riders(d)
    assert m.cls == ["cyclist"]                     # rider merged, parked bike dropped
    assert m.xyxy[0].tolist() == [95, 50, 150, 170]


def test_pet_crossing_matches_hand_calculation():
    # Car A passes the crossing at t=5 going east; car B at t=7 going north, both 10 m/s.
    # Rear of A clears B's path at 5.315 s; front of B reaches A's path at 6.685 s -> PET 1.37 s.
    a = straight(1, "car", (-50, 0), (10, 0), 0, 10)
    b = straight(2, "car", (0, -70), (0, 10), 0, 12)
    pet = pet_conflicts(pd.concat([a, b]), ConflictSettings())
    assert len(pet) == 1
    assert pet["pet_s"].iat[0] == pytest.approx(1.37, abs=0.15)
    assert pet["type"].iat[0] == "vehicle-vehicle" and pet["severity"].iat[0] == "severe"


def test_pet_ignores_same_direction_following():
    a = straight(1, "car", (-50, 0), (10, 0), 0, 10)
    b = straight(2, "car", (-60, 0), (10, 0), 0, 10)
    assert pet_conflicts(pd.concat([a, b]), ConflictSettings()).empty


def test_ttc_head_on_and_passing():
    cls = ["car", "car"]
    p = np.array([[0, 0], [40, 0.0]]); v = np.array([[10, 0], [-10, 0.0]]); hd = np.array([0, np.pi])
    assert ttc_shapes(p, v, hd, cls)[0, 1] == pytest.approx((40 - 4.5) / 20, abs=0.01)
    p2 = np.array([[0, 0], [40, 3.6]])                     # opposite lanes: they pass, no collision
    assert np.isinf(ttc_shapes(p2, v, hd, cls)[0, 1])


def test_agent_frame_roundtrip():
    rng = np.random.default_rng(0)
    xy = rng.normal(size=(5, 7, 2)); o = rng.normal(size=(5, 2)); th = rng.uniform(-3, 3, 5)
    assert np.allclose(to_world(to_agent(xy, o, th), o, th), xy)


def test_constant_velocity_is_exact_on_straight_lines():
    traj = straight(1, "car", (0, 0), (6, 8), 0, 8)
    w = make_windows(traj, 0.1, past=10, future=30, stride=5)
    pred = Predictor.baseline(0.1)(w.X, w.C)
    assert np.abs(pred - w.Y).max() < 1e-4
    # in the agent frame the road user always drives along +x
    assert np.allclose(w.Y[:, -1, 1], 0, atol=1e-6) and np.allclose(w.Y[:, -1, 0], 30, atol=1e-3)


def test_lstm_shapes():
    m = PathLSTM(future=30)
    import torch
    out = m(torch.zeros(4, 10, 4), torch.zeros(4, dtype=torch.long), torch.zeros(4, 30, 2))
    assert out.shape == (4, 30, 2)


def test_trajectories_recover_speed_from_noisy_boxes():
    from canary.synth import demo_site, film, simulate
    site = demo_site()
    world = simulate(minutes=3, seed=1)
    tracks = film(world, site, seed=1)
    traj = build_trajectories(tracks, site, fps=10.0)
    assert traj["track_id"].nunique() > 20
    # compare median speed per track with the simulation
    gt = world.copy()
    gt["speed"] = gt.groupby("track_id")[["x", "y"]].diff().pipe(lambda d: np.hypot(d.x, d.y) / 0.1)
    gt_med = gt.groupby("track_id")["speed"].median()
    est_med = traj.groupby(traj["track_id"] // 100)["speed"].median()
    common = gt_med.index.intersection(est_med.index)
    err = (est_med[common] - gt_med[common]).abs()
    assert err.median() < 0.5          # m/s


def test_tracker_links_synthetic_boxes():
    from canary.synth import demo_site, film, simulate
    from canary.track import Tracker
    site = demo_site()
    world = simulate(minutes=1, seed=2)
    boxes = film(world, site, seed=2, drop=0.0)
    tr = Tracker(fps=10.0)
    ids = []
    for f, g in boxes.groupby("frame"):
        rows = tr.update(Detections(g[["x1", "y1", "x2", "y2"]].to_numpy(), g["conf"].to_numpy(), list(g["cls"])))
        ids += [r["track_id"] for r in rows]
    n_true = boxes["track_id"].nunique()
    assert n_true * 0.8 <= len(set(ids)) <= n_true * 1.6


def test_end_to_end_synthetic(tmp_path):
    from canary.analyze import analyze_run
    from canary.predict.train import train
    from canary.synth import make_demo_run
    r1 = make_demo_run(tmp_path / "s1", minutes=4, seed=3)
    r2 = make_demo_run(tmp_path / "s2", minutes=4, seed=4)
    for r in (r1, r2):
        s = analyze_run(r, SiteConfig.load(r / "site.json"))
        assert s["road_users"] > 50
        for f in ["trajectories.csv", "movements.csv", "conflicts_pet.csv", "conflicts_ttc.csv", "report.md"]:
            assert (r / f).exists()
    rep = train([str(r1), str(r2)], str(tmp_path / "m.pt"), epochs=3, verbose=False)
    assert "ADE@1s_all" in rep["PathLSTM"]
