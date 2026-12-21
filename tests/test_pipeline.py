"""The overlapped pipeline (read / detect / track at once) must give exactly the
same output as running the steps one after another, and must stop cleanly on errors."""
import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")

from canary.detect import Detections
from canary.pipeline import process_video
from canary.site import SiteConfig


def _video(path, n=60, fps=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
    for i in range(n):
        im = np.full((240, 320, 3), 40, np.uint8)
        x = 10 + 4 * i
        cv2.rectangle(im, (x, 100), (x + 40, 130), (255, 255, 255), -1)
        w.write(im)
    w.release()
    return path


class BrightBox:
    """Finds the white box (a stand-in for RF-DETR)."""

    def __init__(self, fail_at=None):
        self.calls, self.fail_at = 0, fail_at

    def __call__(self, frame):
        self.calls += 1
        if self.fail_at is not None and self.calls >= self.fail_at:
            raise RuntimeError("detector broke")
        ys, xs = np.nonzero(frame[:, :, 0] > 200)
        if len(xs) == 0:
            return Detections.empty()
        return Detections(np.array([[xs.min(), ys.min(), xs.max(), ys.max()]], float), np.array([0.9]), ["car"])


def _site():
    s = SiteConfig(site_id="t")
    s.process_fps = 5.0
    s.static_filter = {"enabled": False}
    return s


def test_overlap_gives_identical_output(tmp_path):
    v = _video(tmp_path / "v.avi")
    a = process_video(v, _site(), tmp_path / "a", detector=BrightBox(), overlap=False, verbose=False)
    b = process_video(v, _site(), tmp_path / "b", detector=BrightBox(), overlap=True, verbose=False)
    ta, tb = pd.read_csv(a / "tracks.csv"), pd.read_csv(b / "tracks.csv")
    assert len(ta) > 10
    pd.testing.assert_frame_equal(ta, tb)
    pd.testing.assert_frame_equal(pd.read_csv(a / "quality.csv"), pd.read_csv(b / "quality.csv"))


def test_detector_error_stops_without_hanging(tmp_path):
    v = _video(tmp_path / "v.avi", n=200)
    with pytest.raises(RuntimeError, match="detector broke"):
        process_video(v, _site(), tmp_path / "c", detector=BrightBox(fail_at=3), overlap=True, verbose=False)


def test_padded_batches_return_one_result_per_frame():
    """The compiled detector runs fixed-size batches; short batches are padded and the extras dropped."""
    from canary.detect import RFDETRDetector

    class FakePredictor:
        def __init__(self, n):
            self.n = n

        def predict(self, images, threshold):
            assert len(images) == self.n
            return [type("D", (), {"xyxy": np.zeros((0, 4)), "confidence": np.zeros(0), "class_id": np.zeros(0)})()
                    for _ in images]

    d = RFDETRDetector.__new__(RFDETRDetector)
    d.optimize, d.threshold, d.coco, d.names = True, 0.1, False, {}
    d.model = type("M", (), {"inference": lambda self, compile, batch_size: FakePredictor(batch_size)})()
    d._pred = {}
    frames = [np.zeros((8, 8, 3), np.uint8)] * 3
    assert len(d.detect_many(frames, batch=8)) == 3
    assert len(d.detect_many(frames[:1], batch=8)) == 1
