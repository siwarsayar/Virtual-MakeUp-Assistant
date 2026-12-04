"""Sources vidéo (webcam / fichier), pipeline de traitement par frame, Before/After et export vidéo."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .face_detection import FaceInfo
from .face_landmarks import LandmarkTracker
from .makeup_engine import MakeupConfig, MakeupEngine
from .utils import EMA, EXPORTS_DIR, FPSCounter, Stopwatch


class CameraError(RuntimeError):
    pass


# =========================================================================== sources
class FrameSource:
    kind = "base"
    fps: float = 30.0

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        raise NotImplementedError

    def rewind(self) -> None:
        pass

    def release(self) -> None:
        pass


class WebcamSource(FrameSource):
    """Ouverture robuste : essaie plusieurs backends / réglages et ne retient que celui qui livre
    de VRAIES images (une caméra peut s'ouvrir, allumer son voyant et renvoyer des images noires)."""

    kind = "webcam"
    WARMUP_S = 2.5          # durée max d'attente d'une image non noire
    BLACK_MEAN = 3.0        # luminance moyenne (0-255) en dessous de laquelle l'image est jugée noire

    @staticmethod
    def _candidate_configs(index: int):
        win = sys.platform.startswith("win")
        # (backend, résolution demandée) — de la config la plus ambitieuse à la plus compatible
        cfgs = []
        if win:
            cfgs += [(cv2.CAP_DSHOW, (1280, 720)), (cv2.CAP_DSHOW, None), (cv2.CAP_MSMF, None), (cv2.CAP_MSMF, (1280, 720))]
        cfgs += [(cv2.CAP_ANY, (1280, 720)), (cv2.CAP_ANY, None)]
        return cfgs

    @classmethod
    def _try_open(cls, index: int, backend: int, size):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            return None
        if size:  # la résolution est fixée AVANT la première lecture (sinon écran noir sur certains pilotes)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < cls.WARMUP_S:
            ok, frame = cap.read()
            if ok and frame is not None and frame.size and float(frame.mean()) > cls.BLACK_MEAN:
                return cap
            time.sleep(0.03)
        cap.release()
        return None

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        cap, tried = None, []
        for idx in dict.fromkeys([index, 0, 1, 2]):  # l'index demandé d'abord, puis repli
            for backend, size in self._candidate_configs(idx):
                cap = self._try_open(idx, backend, size)
                tried.append(f"index {idx}/backend {backend}/{size or 'défaut'}")
                if cap is not None:
                    break
            if cap is not None:
                break
        if cap is None:
            raise CameraError(
                "Aucune image exploitable reçue de la webcam (caméra absente, occupée, ou image noire). "
                "Fermez les autres applications qui utilisent la caméra (Teams, Zoom, navigateur), vérifiez "
                "le cache physique / la touche Fn de la caméra, et autorisez l'accès caméra à Python/le terminal "
                "(Windows : Paramètres > Confidentialité > Caméra > « Autoriser les applications de bureau »). "
                f"Essais : {len(tried)} combinaisons d'index et de backends."
            )
        self.cap = cap
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._t0 = time.perf_counter()

    def read(self):
        ok, frame = self.cap.read()
        return ok, (frame if ok else None), time.perf_counter() - self._t0

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class VideoFileSource(FrameSource):
    kind = "video"

    def __init__(self, path: str | Path):
        self.path = str(path)
        if not Path(self.path).is_file():
            raise CameraError(f"Vidéo introuvable : {self.path}")
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise CameraError(f"Impossible d'ouvrir la vidéo (codec non supporté ?) : {self.path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self._i = 0

    def read(self):
        ok, frame = self.cap.read()
        t = self._i / self.fps
        if ok:
            self._i += 1
        return ok, (frame if ok else None), t

    def rewind(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._i = 0

    @property
    def position(self) -> float:
        return self._i / self.n_frames if self.n_frames else 0.0

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


# =========================================================================== pipeline
@dataclass
class FrameResult:
    raw: np.ndarray                  # image d'origine (après miroir éventuel)
    output: np.ndarray               # image maquillée
    info: FaceInfo | None
    face_detected: bool              # détection fraîche
    face_held: bool                  # visage conservé quelques frames après une perte
    timings_ms: dict = field(default_factory=dict)
    landmarks: np.ndarray | None = None      # points lissés (px)
    raw_landmarks: np.ndarray | None = None  # points bruts (px), None si frame sans détection fraîche


class VideoProcessor:
    """tracker (landmarks) + engine (maquillage) + statistiques de performance."""

    def __init__(self, tracker: LandmarkTracker, engine: MakeupEngine | None = None):
        self.tracker = tracker
        self.engine = engine or MakeupEngine()
        self.fps = FPSCounter()
        self.t_total, self.t_track, self.t_makeup = EMA(0.1), EMA(0.1), EMA(0.1)
        self.frames = 0
        self.frames_detected = 0
        self.frames_held = 0

    def reset_tracking(self) -> None:
        self.tracker.reset()
        self.engine.reset_fades()

    def reset_stats(self) -> None:
        self.frames = self.frames_detected = self.frames_held = 0

    @property
    def detection_rate(self) -> float:
        return self.frames_detected / self.frames if self.frames else 0.0

    def process_frame(self, frame: np.ndarray, t_sec: float | None, config: MakeupConfig,
                      mirror: bool = False, with_pose: bool = False) -> FrameResult:
        with Stopwatch() as total:
            if mirror:
                frame = cv2.flip(frame, 1)
            with Stopwatch() as sw_t:
                res = self.tracker.process(frame, t_sec)
            with Stopwatch() as sw_m:
                out = self.engine.apply(frame, res.points, config, with_pose=with_pose)
        self.frames += 1
        self.frames_detected += int(res.detected)
        self.frames_held += int(res.held)
        self.t_total.update(total.ms)
        self.t_track.update(sw_t.ms)
        self.t_makeup.update(sw_m.ms)
        self.fps.tick()
        return FrameResult(frame, out, self.engine.last_info if res.points is not None else None,
                           res.detected, res.held,
                           {"total": total.ms, "tracking": sw_t.ms, "makeup": sw_m.ms},
                           landmarks=res.points, raw_landmarks=res.raw)

    def stats(self) -> dict:
        return {
            "fps": round(self.fps.fps, 1),
            "total_ms": round(self.t_total.get(), 1),
            "tracking_ms": round(self.t_track.get(), 1),
            "makeup_ms": round(self.t_makeup.get(), 1),
            "detection_rate": round(self.detection_rate, 3),
            "frames": self.frames,
            "held_frames": self.frames_held,
            "backend": self.tracker.backend_name,
        }


# =========================================================================== Before / After
def compose_before_after(before: np.ndarray, after: np.ndarray, mode: str = "off", split: float = 0.5) -> np.ndarray:
    """mode : 'off' (après seul) | 'split' (rideau vertical) | 'side' (côte à côte)."""
    if mode == "off" or before.shape != after.shape:
        return after
    h, w = after.shape[:2]
    if mode == "side":
        out = np.hstack([before, after])
        for txt, x in (("AVANT", 14), ("APRES", w + 14)):
            cv2.putText(out, txt, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return out
    x = int(np.clip(split, 0.02, 0.98) * w)
    out = after.copy()
    out[:, :x] = before[:, :x]
    cv2.line(out, (x, 0), (x, h), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(out, (x, h // 2), 14, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(out, "AVANT", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, "APRES", (w - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# =========================================================================== analyse / export vidéo
def _h264_reencode(src: Path) -> Path:
    """Si ffmpeg est présent, ré-encode en H.264 (lisible dans tous les navigateurs)."""
    ff = shutil.which("ffmpeg")
    if not ff:
        return src
    dst = src.with_name(src.stem + "_h264.mp4")
    r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "23", "-pix_fmt", "yuv420p", str(dst)], capture_output=True)
    return dst if r.returncode == 0 and dst.exists() else src


def process_video_file(in_path: str | Path, config: MakeupConfig, tracker: LandmarkTracker,
                      out_path: str | Path | None = None, max_frames: int | None = None,
                      progress_cb=None, mirror: bool = False) -> dict:
    """Traite toute une vidéo (sans toucher au code ni ré-entraîner) et renvoie un rapport de performance.

    Rapport : FPS de traitement, latences, taux de détection, frames « maintenues », et mesure de
    stabilité (jitter = accélération moyenne des landmarks, normalisée par la largeur du visage,
    donc insensible au mouvement régulier de la tête) pour les points bruts vs lissés.
    """
    from . import face_regions as R

    src = VideoFileSource(in_path)
    proc = VideoProcessor(tracker, MakeupEngine(animate=False))
    tracker.reset()
    writer = None
    out_path = Path(out_path) if out_path else EXPORTS_DIR / f"{Path(in_path).stem}_makeup.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_hist: list = []   # 2 dernières frames de points bruts / lissés (pour la différence seconde)
    sm_hist: list = []
    raw_jit, sm_jit, lat = [], [], []
    t_start = time.perf_counter()
    n = 0
    while True:
        ok, frame, t = src.read()
        if not ok or (max_frames and n >= max_frames):
            break
        res = proc.process_frame(frame, t, config, mirror=mirror)
        lat.append(res.timings_ms["total"])
        if writer is None:
            h, w = res.output.shape[:2]
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), src.fps, (w, h))
        writer.write(res.output)

        if res.face_detected and res.raw_landmarks is not None:
            # Jitter = différence seconde |p(t) - 2p(t-1) + p(t-2)| / largeur du visage : un mouvement
            # régulier de la tête donne ~0, seul le tremblement (haute fréquence) est mesuré.
            fw = R.face_width(res.landmarks)
            raw_hist.append(res.raw_landmarks)
            sm_hist.append(res.landmarks)
            if len(raw_hist) >= 3:
                a, b, c = raw_hist[-3:]
                raw_jit.append(float(np.mean(np.linalg.norm(c - 2 * b + a, axis=1)) / fw))
                a, b, c = sm_hist[-3:]
                sm_jit.append(float(np.mean(np.linalg.norm(c - 2 * b + a, axis=1)) / fw))
            raw_hist, sm_hist = raw_hist[-3:], sm_hist[-3:]
        else:
            raw_hist, sm_hist = [], []
        n += 1
        if progress_cb and src.n_frames:
            progress_cb(min(1.0, n / src.n_frames))

    elapsed = time.perf_counter() - t_start
    if writer is not None:
        writer.release()
    src.release()
    final = _h264_reencode(out_path) if n else out_path
    lat_a = np.array(lat) if lat else np.zeros(1)
    return {
        "input": str(in_path),
        "output": str(final),
        "frames": n,
        "resolution": f"{src.size[0]}x{src.size[1]}",
        "source_fps": round(src.fps, 2),
        "processing_fps": round(n / elapsed, 2) if elapsed > 0 else 0.0,
        "realtime_factor": round((n / elapsed) / src.fps, 2) if elapsed > 0 else 0.0,
        "latency_ms_mean": round(float(lat_a.mean()), 2),
        "latency_ms_p95": round(float(np.percentile(lat_a, 95)), 2),
        "detection_rate": round(proc.detection_rate, 4),
        "held_frames": proc.frames_held,
        "lost_frames": n - proc.frames_detected - proc.frames_held,
        "jitter_raw": round(float(np.mean(raw_jit)), 5) if raw_jit else None,
        "jitter_smoothed": round(float(np.mean(sm_jit)), 5) if sm_jit else None,
        "backend": tracker.backend_name,
        "active_effects": config.active(),
        "effect_ms": proc.engine.timing_report(),
    }


def save_report(report: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
