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


# ---------------------------------------------------------------- fixes, Dec 2026
def test_detector_floor_reaches_bytetrack_second_round():
    from canary.track import Tracker
    tr = Tracker(fps=10.0)
    assert SiteConfig().detector["threshold"] <= tr.low     # low-confidence boxes reach round 2
    assert tr.new_track >= 0.6                              # but only confident boxes start tracks


def test_road_mask_keeps_only_boxes_standing_on_the_road():
    from canary.detect import keep_on_road
    road = [[[0, 300], [800, 300], [800, 540], [0, 540]]]
    d = Detections(np.array([[100, 350, 200, 420],      # car on the road
                             [700, 100, 730, 200],      # signal head above the road
                             [300, 150, 380, 220]], float),  # parked car in a lot
                   np.array([0.9, 0.3, 0.8]), ["car", "car", "car"])
    k = keep_on_road(d, road)
    assert len(k) == 1 and k.xyxy[0, 0] == 100
    assert len(keep_on_road(d, [])) == 3                 # no mask = keep everything


def test_static_filter_learns_scenery_but_not_queued_traffic():
    from canary.detect import StaticFilter
    sf = StaticFilter(min_age_s=300, min_presence=0.8, forget_s=15)
    head = [700.0, 100, 730, 200]                        # signal head, seen every frame
    stop = [100.0, 350, 200, 420]                        # stop-bar spot: 60 s occupied, 30 s empty
    kept_head, kept_stop = [], []
    for i in range(10 * 600):                            # 10 minutes at 10 fps
        t = i / 10
        boxes = [head] + ([stop] if (t % 90) < 60 else [])
        d = sf(Detections(np.array(boxes), np.full(len(boxes), 0.5), ["car"] * len(boxes)), t)
        kept = [tuple(b) for b in d.xyxy.tolist()]
        kept_head.append(tuple(head) in kept)
        if (t % 90) < 60:
            kept_stop.append(tuple(stop) in kept)
    assert all(kept_head[:2990])                          # nothing suppressed before min_age_s
    assert not any(kept_head[3100:])                      # then the signal head is dropped
    assert all(kept_stop)                                 # queued cars are never dropped


def _pixel_track(site, tid, xy, t):
    H = site.homography()
    uv = H.to_image(np.asarray(xy, float))
    return pd.DataFrame({"frame": np.round(np.asarray(t) * 10).astype(int), "t": t, "track_id": tid, "cls": "car",
                         "conf": 0.9, "x1": uv[:, 0] - 30, "y1": uv[:, 1] - 40, "x2": uv[:, 0] + 30, "y2": uv[:, 1]})


def test_trajectory_bridges_an_occlusion_gap_instead_of_double_counting():
    from canary.synth import demo_site
    site = demo_site()
    t = np.round(np.arange(0, 8, 0.1), 2)
    xy = np.column_stack([-40 + 10 * t, np.zeros_like(t)])     # 10 m/s eastbound
    hidden = (t > 3.0) & (t < 4.5)                              # behind a truck for 1.5 s
    tracks = _pixel_track(site, 7, xy[~hidden], t[~hidden])
    traj = build_trajectories(tracks, site, fps=10.0)
    assert traj["track_id"].nunique() == 1                      # one car, one trajectory
    assert traj["speed"].median() == pytest.approx(10, abs=0.5)


def test_trajectory_still_splits_an_impossible_jump():
    from canary.synth import demo_site
    site = demo_site()
    t1 = np.round(np.arange(0, 3, 0.1), 2); t2 = np.round(np.arange(4, 7, 0.1), 2)
    a = np.column_stack([-40 + 10 * t1, np.zeros_like(t1)])
    b = np.column_stack([np.zeros_like(t2), -40 + 10 * (t2 - 4)])   # a different car, 40+ m away 1 s later
    tracks = pd.concat([_pixel_track(site, 9, a, t1), _pixel_track(site, 9, b, t2)])
    traj = build_trajectories(tracks, site, fps=10.0)
    assert traj["track_id"].nunique() == 2


def test_detailed_label_aliases_map_to_canary_types():
    from canary import ROAD_USER_CLASSES
    from canary.detect import ALIASES
    assert set(ALIASES.values()) <= set(ROAD_USER_CLASSES)
    assert ALIASES["pickup"] == "car" and ALIASES["tractor_trailer"] == "truck" and ALIASES["school_bus"] == "bus"


# ---------------------------------------------------------------- GPU batching and sharding
class _BlobDetector:
    """Finds the white square in a synthetic frame (stands in for RF-DETR)."""
    def __call__(self, frame):
        ys, xs = np.nonzero(frame[:, :, 0] > 128)
        if len(xs) == 0:
            return Detections.empty()
        return Detections(np.array([[xs.min(), ys.min(), xs.max(), ys.max()]], float), np.array([0.9]), ["car"])

    def detect_many(self, frames):
        return [self(f) for f in frames]


def test_batched_detection_gives_the_same_tracks(tmp_path):
    import cv2
    from canary.pipeline import process_video
    vid = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for i in range(60):
        img = np.zeros((240, 320, 3), np.uint8)
        x = 10 + 4 * i
        img[100:140, x:x + 40] = 255
        w.write(img)
    w.release()
    site = SiteConfig(site_id="t", process_fps=10.0)
    a = pd.read_csv(process_video(vid, site, tmp_path / "b1", detector=_BlobDetector(), verbose=False, batch=1) / "tracks.csv")
    b = pd.read_csv(process_video(vid, site, tmp_path / "b4", detector=_BlobDetector(), verbose=False, batch=4) / "tracks.csv")
    assert len(a) > 40
    pd.testing.assert_frame_equal(a, b)


def test_shards_cover_every_video_once(tmp_path):
    from canary.batch import is_done, list_videos, parse_shard, shard_of
    for n in range(7):
        (tmp_path / f"cam.{n:05d}.mp4").write_bytes(b"")
    vids = list_videos([str(tmp_path)])
    parts = [shard_of(vids, parse_shard(f"{k}/3")) for k in (1, 2, 3)]
    assert sorted(v for p in parts for v in p) == vids and sum(map(len, parts)) == 7
    out = tmp_path / "runs"; (out / vids[0].stem).mkdir(parents=True)
    assert not is_done(out, vids[0])
    (out / vids[0].stem / "meta.json").write_text("{}")
    assert is_done(out, vids[0])
    with pytest.raises(ValueError):
        parse_shard("4/3")


def test_turn_margin_score():
    from canary.risk import turn_margin_score
    assert turn_margin_score([], 10) == 100
    assert turn_margin_score([0.0], 1) == 0
    assert abs(turn_margin_score([1.5], 2) - 75) < 1e-9       # one clear turn, one at half the margin
    assert turn_margin_score([1.0], 10) < turn_margin_score([2.0], 10)
    with pytest.raises(ValueError):
        turn_margin_score([1.0, 1.0], 1)
