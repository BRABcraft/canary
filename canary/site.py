"""Site configuration: calibration points, zones and analysis settings.

A site is one camera setup at one intersection. Everything lives in one JSON
file so the team can edit it by hand or with the interactive tools in
``canary.tools``.

World coordinates are meters with x pointing east and y pointing north. If you
enter latitude/longitude (for example from Google Maps), they are converted to
local meters around the first point.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

EARTH_R = 6378137.0


@dataclass
class ConflictSettings:
    ttc_s: float = 1.5          # FHWA SSAM default TTC threshold
    pet_s: float = 5.0          # FHWA SSAM default PET threshold
    severe_pet_s: float = 1.5   # our "severe" tier
    cell_m: float = 1.0         # grid cell size for PET
    min_angle_deg: float = 30.0  # paths must cross at >= this angle for PET
    max_pair_dist_m: float = 30.0  # TTC only for pairs closer than this
    hard_brake_mps2: float = 3.0   # ~0.3 g


@dataclass
class SiteConfig:
    site_id: str = "site"
    description: str = ""
    # Calibration: image points (pixels) and matching world points.
    image_points: list = field(default_factory=list)   # [[u, v], ...]
    world_points: list = field(default_factory=list)   # [[x_m, y_m], ...] or [[lat, lon], ...]
    world_points_are_latlon: bool = False
    image_size: list | None = None  # [width, height] of the frames used for calibration
    # Optional lens model (only if you calibrated with a checkerboard).
    camera_matrix: list | None = None
    dist_coeffs: list | None = None
    # Zones drawn in image pixels: {"N": [[u, v], ...], ...}
    zones: dict = field(default_factory=dict)
    # Analysis settings
    process_fps: float = 10.0
    # Ignore road areas the camera resolves poorly (far away): fewer than this
    # many pixels per meter of road. 8 px/m means a car is ~36 px long.
    min_px_per_m: float = 8.0
    speed_limit_mph: float | None = None
    session_start: str | None = None   # "2026-12-02 16:00" (local clock), optional
    # threshold = the LOWEST confidence passed to the tracker. Keep it at the
    # tracker's `low` (0.1): ByteTrack's second matching round uses 0.1-0.5
    # detections to keep road users tracked while half-hidden. Only detections
    # at 0.6+ can start a new track, so the low floor does not add false tracks.
    detector: dict = field(default_factory=lambda: {"type": "rfdetr", "size": "nano", "weights": None, "threshold": 0.1})
    # Road mask: polygons (image pixels) covering the road surface. A detection
    # whose bottom-center is outside every polygon is dropped (parked cars in
    # lots, signal heads, poles). Empty = no mask. Draw with `canary mask`.
    road_mask: list = field(default_factory=list)
    # Drop detections that sit in the same pixels for minutes (signal heads,
    # signs, parked cars). Stopped traffic at a red light moves within a cycle.
    # An anchor unseen for forget_s starts over, so a stop-bar spot that empties
    # each green never builds up age.
    static_filter: dict = field(default_factory=lambda: {"enabled": True, "min_age_s": 300.0, "min_presence": 0.8,
                                                         "iou": 0.6, "forget_s": 15.0})
    conflicts: ConflictSettings = field(default_factory=ConflictSettings)

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: str | Path) -> "SiteConfig":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        c = d.pop("conflicts", {}) or {}
        site = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        site.conflicts = ConflictSettings(**c)
        return site

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    # ---------------------------------------------------------- geometry
    def world_xy(self) -> np.ndarray:
        """World calibration points in local meters (x east, y north)."""
        pts = np.asarray(self.world_points, dtype=float)
        if not self.world_points_are_latlon:
            return pts
        return latlon_to_local(pts, pts[0])

    def homography(self) -> "Homography":
        if len(self.image_points) < 4 or len(self.image_points) != len(self.world_points):
            raise ValueError("Need at least 4 matching image_points and world_points. Run `canary calibrate`.")
        return Homography.fit(np.asarray(self.image_points, float), self.world_xy(),
                              camera_matrix=self.camera_matrix, dist_coeffs=self.dist_coeffs)

    def zones_world(self) -> dict[str, np.ndarray]:
        H = self.homography()
        return {name: H.to_world(np.asarray(poly, float)) for name, poly in self.zones.items()}


def latlon_to_local(latlon: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Equirectangular projection to meters; accurate to centimeters over ~200 m."""
    lat0 = math.radians(origin[0])
    dlat = np.radians(latlon[:, 0] - origin[0])
    dlon = np.radians(latlon[:, 1] - origin[1])
    return np.column_stack([EARTH_R * math.cos(lat0) * dlon, EARTH_R * dlat])


class Homography:
    """Maps ground-contact pixels to road-plane meters."""

    def __init__(self, H: np.ndarray, camera_matrix=None, dist_coeffs=None, rmse_m: float = float("nan")):
        self.H = np.asarray(H, float)
        self.Hinv = np.linalg.inv(self.H)
        self.K = None if camera_matrix is None else np.asarray(camera_matrix, float)
        self.D = None if dist_coeffs is None else np.asarray(dist_coeffs, float)
        self.rmse_m = rmse_m

    @classmethod
    def fit(cls, img_pts: np.ndarray, world_pts: np.ndarray, camera_matrix=None, dist_coeffs=None) -> "Homography":
        import cv2
        tmp = cls(np.eye(3), camera_matrix, dist_coeffs)
        src = tmp._undistort(img_pts)
        H, _ = cv2.findHomography(src.astype(np.float32), world_pts.astype(np.float32), 0)
        if H is None:
            raise ValueError("Homography failed: check that points are not all on one line.")
        h = cls(H, camera_matrix, dist_coeffs)
        err = h.to_world(img_pts) - world_pts
        h.rmse_m = float(np.sqrt((err ** 2).sum(axis=1).mean()))
        return h

    def _undistort(self, pts: np.ndarray) -> np.ndarray:
        if self.K is None or self.D is None:
            return np.asarray(pts, float)
        import cv2
        p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(p, self.K, self.D, P=self.K).reshape(-1, 2)

    def to_world(self, pts: np.ndarray) -> np.ndarray:
        p = self._undistort(np.asarray(pts, float).reshape(-1, 2))
        ph = np.column_stack([p, np.ones(len(p))]) @ self.H.T
        return ph[:, :2] / ph[:, 2:3]

    def px_per_m(self, world_pts: np.ndarray) -> np.ndarray:
        """Image resolution of the road at each world point (pixels per meter)."""
        p = np.asarray(world_pts, float).reshape(-1, 2)
        a = self.to_image(p)
        return np.minimum(np.hypot(*(self.to_image(p + [1.0, 0.0]) - a).T),
                          np.hypot(*(self.to_image(p + [0.0, 1.0]) - a).T))

    def to_image(self, pts: np.ndarray) -> np.ndarray:
        """World meters -> (undistorted) pixels. Used for drawing and synthetic tests."""
        p = np.asarray(pts, float).reshape(-1, 2)
        ph = np.column_stack([p, np.ones(len(p))]) @ self.Hinv.T
        return ph[:, :2] / ph[:, 2:3]


def point_in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized ray casting. pts (N,2), poly (M,2) -> bool (N,)."""
    pts = np.asarray(pts, float)
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    px, py = poly[:, 0][None, :], poly[:, 1][None, :]
    qx, qy = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    cond = (py > y) != (qy > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = (qx - px) * (y - py) / (qy - py) + px
    crossings = cond & (x < xint)
    return (crossings.sum(axis=1) % 2) == 1
