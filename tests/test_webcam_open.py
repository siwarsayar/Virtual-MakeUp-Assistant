"""Ouverture webcam robuste : une caméra qui s'ouvre mais renvoie du noir doit être écartée."""
import numpy as np
import pytest

from src import video_processor as vp


class FakeCap:
    def __init__(self, behaviour):
        self.behaviour, self.n, self.released = behaviour, 0, False
    def isOpened(self): return True
    def set(self, *a): return True
    def get(self, *a): return 30.0
    def read(self):
        self.n += 1
        if self.behaviour == "black":
            return True, np.zeros((480, 640, 3), np.uint8)
        if self.behaviour == "warmup" and self.n < 5:
            return True, np.zeros((480, 640, 3), np.uint8)
        return True, np.full((480, 640, 3), 90, np.uint8)
    def release(self): self.released = True


def test_black_then_good_frames_accepted(monkeypatch):
    monkeypatch.setattr(vp.cv2, "VideoCapture", lambda *a: FakeCap("warmup"))
    monkeypatch.setattr(vp.time, "sleep", lambda s: None)
    src = vp.WebcamSource(0)
    ok, frame, _ = src.read()
    assert ok and frame.mean() > 50


def test_always_black_camera_raises_clear_error(monkeypatch):
    monkeypatch.setattr(vp.cv2, "VideoCapture", lambda *a: FakeCap("black"))
    monkeypatch.setattr(vp.WebcamSource, "WARMUP_S", 0.05)
    with pytest.raises(vp.CameraError, match="image noire"):
        vp.WebcamSource(0)


def test_falls_back_to_next_backend(monkeypatch):
    calls = []
    def factory(idx, backend):
        calls.append((idx, backend))
        return FakeCap("black" if len(calls) == 1 else "good")
    monkeypatch.setattr(vp.cv2, "VideoCapture", factory)
    monkeypatch.setattr(vp.WebcamSource, "WARMUP_S", 0.05)
    vp.WebcamSource(0)
    assert len(calls) >= 2
