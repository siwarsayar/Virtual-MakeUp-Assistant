"""Tracking (lissage One-Euro, perte de visage) et pipeline vidéo, avec un backend de landmarks simulé.

Le backend simulé renvoie les landmarks de vérité terrain du visage synthétique (+ bruit gaussien) :
on valide donc la logique de tracking/lissage/positionnement, pas la précision de MediaPipe.
"""
import cv2
import numpy as np
import pytest

from src import face_regions as R
from src.face_landmarks import LandmarkTracker, OneEuroFilter
from src.looks import COMPLETE_LOOKS, look_to_config
from src.makeup_engine import MakeupConfig, MakeupEngine
from src.video_processor import (VideoFileSource, VideoProcessor, compose_before_after, process_video_file)
from tests.synthetic_face import make_face

W, H = 640, 480


def trajectory(i, n):
    """Mouvement de tête simulé : translation, roulis et zoom."""
    t = i / n
    center = (W / 2 + 90 * np.sin(2 * np.pi * t), H / 2 + 25 * np.cos(2 * np.pi * t))
    roll = 25 * np.sin(2 * np.pi * t * 1.5)
    scale = 240 + 40 * np.sin(2 * np.pi * t * 0.7)
    return dict(center=center, roll_deg=roll, scale=scale)


class FakeBackend:
    name = "fake"

    def __init__(self, n_frames, noise_px=0.0, drop=(), seed=0):
        self.n, self.i, self.noise, self.drop = n_frames, 0, noise_px, set(drop)
        self.rng = np.random.default_rng(seed)

    def detect(self, rgb, ts_ms):
        i = self.i
        self.i += 1
        if i in self.drop:
            return None
        _, pts = make_face(W, H, draw=False, **trajectory(i, self.n))
        pts = pts + self.rng.normal(0, self.noise, pts.shape).astype(np.float32)
        return pts / np.array([W, H], np.float32)

    def close(self):
        pass


def test_one_euro_reduces_jitter_but_follows_motion():
    rng = np.random.default_rng(1)
    t = np.arange(0, 4, 1 / 30)
    # phase 1 : visage immobile, bruit de 1.5 px -> le tremblement doit être fortement réduit
    f = OneEuroFilter(1.5, 0.02)
    noisy = np.array([500.0, 300.0]) + rng.normal(0, 1.5, (len(t), 2))
    out = np.array([f(p, tt) for p, tt in zip(noisy, t)])
    assert out[10:].std(axis=0).mean() < noisy[10:].std(axis=0).mean() * 0.6
    # phase 2 : mouvement rapide (~200 px/s) -> le retard de suivi reste faible (pas d'effet « traînée »)
    f = OneEuroFilter(1.5, 0.02)
    truth = np.stack([500 + 200 * np.sin(t), np.full_like(t, 300)], axis=1)
    out = np.array([f(p, tt) for p, tt in zip(truth, t)])  # sans bruit : mesure du retard pur
    assert np.mean(np.linalg.norm(out[10:] - truth[10:], axis=1)) < 8


def test_tracker_smoothing_and_grace_period():
    n = 40
    tr = LandmarkTracker(backend=FakeBackend(n, noise_px=1.0, drop=range(10, 14)), grace_frames=3)
    frame = np.zeros((H, W, 3), np.uint8)
    states = []
    for i in range(n):
        r = tr.process(frame, i / 30)
        states.append("det" if r.detected else "held" if r.held else "lost")
    assert states[:10] == ["det"] * 10
    assert states[10:13] == ["held"] * 3      # visage conservé pendant la période de grâce
    assert states[13] == "lost"               # puis effets coupés
    assert states[14] == "det"                # et retour dès la redétection


def test_makeup_stays_attached_to_lips_during_head_motion():
    """Le barycentre des pixels modifiés par le rouge à lèvres suit le barycentre des lèvres (< 3 px)."""
    n = 30
    cfg = MakeupConfig()
    s = cfg.settings["lipstick"]
    s.enabled, s.color, s.intensity = True, "#C41E3A", 1.0
    eng = MakeupEngine(animate=False)
    errs = []
    for i in range(n):
        tj = trajectory(i, n)
        img, pts = make_face(W, H, **tj)
        out = eng.apply(img, pts, cfg)
        d = np.abs(out.astype(int) - img.astype(int)).sum(axis=2)
        ys, xs = np.mgrid[:H, :W]
        c_fx = np.array([(xs * d).sum(), (ys * d).sum()]) / d.sum()
        c_lips = pts[R.LIPS_OUTER].mean(axis=0)
        errs.append(np.linalg.norm(c_fx - c_lips))
    print("erreur de positionnement max (px) :", max(errs))
    assert max(errs) < 3


def test_video_file_roundtrip_report(tmp_path):
    n = 60
    vid = tmp_path / "synthetic.avi"
    wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H))
    for i in range(n):
        img, _ = make_face(W, H, **trajectory(i, n))
        wr.write(img)
    wr.release()
    src = VideoFileSource(vid)
    assert src.n_frames == n and src.size == (W, H)
    src.release()

    tr = LandmarkTracker(backend=FakeBackend(n, noise_px=1.0, drop=(20, 21)), grace_frames=2)
    cfg = look_to_config(COMPLETE_LOOKS["Soft Glam"])
    rep = process_video_file(vid, cfg, tr, out_path=tmp_path / "out.mp4", progress_cb=lambda p: None)
    print(rep)
    assert rep["frames"] == n
    assert rep["detection_rate"] == pytest.approx((n - 2) / n, abs=0.01)
    assert rep["held_frames"] == 2
    assert rep["jitter_smoothed"] < 0.75 * rep["jitter_raw"]  # le lissage réduit nettement le tremblement
    assert (tmp_path / "out.mp4").exists() or any(tmp_path.glob("out*.mp4"))
    assert rep["processing_fps"] > 5


def test_processor_stats_and_mirror():
    tr = LandmarkTracker(backend=FakeBackend(5))
    proc = VideoProcessor(tr, MakeupEngine(animate=False))
    img, _ = make_face(W, H, **trajectory(0, 5))
    res = proc.process_frame(img, 0.0, look_to_config(COMPLETE_LOOKS["Natural Look"]), mirror=True)
    assert np.array_equal(res.raw, cv2.flip(img, 1))
    st = proc.stats()
    assert st["frames"] == 1 and st["detection_rate"] == 1.0


def test_before_after_modes():
    a = np.zeros((100, 200, 3), np.uint8)
    b = np.full((100, 200, 3), 255, np.uint8)
    assert compose_before_after(a, b, "off") is b
    side = compose_before_after(a, b, "side")
    assert side.shape == (100, 400, 3)
    split = compose_before_after(a, b, "split", 0.5)
    assert split[50, 20].max() < 60 and split[50, 180].min() > 200   # gauche = avant, droite = après
