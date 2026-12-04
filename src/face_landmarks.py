"""Détection + tracking des landmarks faciaux (MediaPipe Face Mesh) avec stabilisation temporelle.

Deux backends MediaPipe sont gérés automatiquement :
  * « legacy » : mp.solutions.face_mesh  (mediapipe <= ~0.10.21)
  * « tasks »  : mp.tasks.vision.FaceLandmarker (versions récentes, nécessite le modèle
                 face_landmarker.task, téléchargé automatiquement dans assets/models/)

Pipeline : image réduite -> landmarks normalisés -> filtre One-Euro (anti-tremblement, faible
latence) -> maintien du dernier visage quelques frames si la détection échoue (anti-clignotement).
"""
from __future__ import annotations

import math
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .utils import MODELS_DIR, resize_max_side

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_FILENAME = "face_landmarker.task"


class TrackerError(RuntimeError):
    pass


# =========================================================================== filtre One-Euro
class OneEuroFilter:
    """Filtre One-Euro vectorisé (Casiez et al. 2012).

    Coupure basse quand le visage est quasi immobile (supprime le tremblement), coupure haute
    quand il bouge vite (pas de retard visible). Travaille sur un tableau numpy de n'importe quelle forme.
    """

    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.02, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None

    @staticmethod
    def _alpha(dt: float, cutoff):
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self._x is None or self._t is None:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self._t, 1e-3)
        dx = (x - self._x) / dt
        a_d = self._alpha(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(dt, cutoff)
        x_hat = a * x + (1 - a) * self._x
        self._x, self._dx, self._t = x_hat, dx_hat, t
        return x_hat


# =========================================================================== backends MediaPipe
def ensure_model(path: str | os.PathLike | None = None) -> Path:
    """Retourne le chemin du modèle face_landmarker.task, en le téléchargeant si nécessaire."""
    candidates = []
    if path:
        candidates.append(Path(path))
    env = os.environ.get("MP_FACE_LANDMARKER_MODEL")
    if env:
        candidates.append(Path(env))
    default = MODELS_DIR / MODEL_FILENAME
    candidates.append(default)
    for c in candidates:
        if c.is_file() and c.stat().st_size > 1_000_000:
            return c
    default.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp = default.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(default)
        return default
    except Exception as exc:  # réseau coupé, proxy, etc.
        raise TrackerError(
            "Modèle MediaPipe introuvable et téléchargement impossible "
            f"({exc}).\nTéléchargez manuellement :\n  {MODEL_URL}\net placez le fichier ici :\n  {default}"
        ) from exc


class _LegacyBackend:
    name = "legacy (mp.solutions.face_mesh)"

    def __init__(self, min_det: float, min_track: float):
        import mediapipe as mp

        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_det,
            min_tracking_confidence=min_track,
        )

    def detect(self, rgb: np.ndarray, ts_ms: int):
        rgb.flags.writeable = False
        res = self._mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        lm = res.multi_face_landmarks[0].landmark
        return np.array([(p.x, p.y) for p in lm], dtype=np.float32)

    def close(self):
        self._mesh.close()


class _TasksBackend:
    name = "tasks (FaceLandmarker)"

    def __init__(self, min_det: float, min_track: float, model_path=None):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        model = ensure_model(model_path)
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_det,
            min_face_presence_confidence=min_det,
            min_tracking_confidence=min_track,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)

    def detect(self, rgb: np.ndarray, ts_ms: int):
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._lm.detect_for_video(img, ts_ms)
        if not res.face_landmarks:
            return None
        return np.array([(p.x, p.y) for p in res.face_landmarks[0]], dtype=np.float32)

    def close(self):
        self._lm.close()


def create_backend(kind: str = "auto", min_det: float = 0.5, min_track: float = 0.5, model_path=None):
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise TrackerError("MediaPipe n'est pas installé : pip install mediapipe") from exc
    has_legacy = hasattr(mp, "solutions") and hasattr(getattr(mp, "solutions"), "face_mesh")
    if kind == "legacy" or (kind == "auto" and has_legacy):
        if not has_legacy:
            raise TrackerError("Cette version de MediaPipe n'expose plus mp.solutions.face_mesh (utiliser backend='tasks').")
        return _LegacyBackend(min_det, min_track)
    return _TasksBackend(min_det, min_track, model_path)


# =========================================================================== tracker
@dataclass
class LandmarkResult:
    points: np.ndarray | None   # (N,2) px, lissés ; None si aucun visage
    raw: np.ndarray | None      # (N,2) px, bruts (pour mesurer le gain de stabilité)
    detected: bool              # True si détection fraîche sur cette frame
    held: bool                  # True si on réutilise le dernier visage (détection perdue < grace)
    latency_ms: float


class LandmarkTracker:
    def __init__(
        self,
        backend=None,
        backend_kind: str = "auto",
        max_side: int = 480,
        smoothing: bool = True,
        min_cutoff: float = 1.5,
        beta: float = 0.02,
        grace_frames: int = 6,
        min_det: float = 0.5,
        min_track: float = 0.5,
        model_path=None,
    ):
        self.backend = backend or create_backend(backend_kind, min_det, min_track, model_path)
        self.max_side = max_side
        self.smoothing = smoothing
        self.grace_frames = grace_frames
        self._filter = OneEuroFilter(min_cutoff, beta)
        self._last_pts: np.ndarray | None = None
        self._last_norm: np.ndarray | None = None
        self._lost = 0
        self._ts_base = 0
        self._last_ts = -1

    @property
    def backend_name(self) -> str:
        return getattr(self.backend, "name", type(self.backend).__name__)

    def set_smoothing(self, enabled: bool, min_cutoff: float | None = None, beta: float | None = None) -> None:
        self.smoothing = enabled
        if min_cutoff is not None:
            self._filter.min_cutoff = min_cutoff
        if beta is not None:
            self._filter.beta = beta

    def reset(self) -> None:
        """À appeler lors d'un saut temporel (boucle vidéo, changement de source)."""
        self._filter.reset()
        self._last_pts = self._last_norm = None
        self._lost = 0
        self._ts_base = self._last_ts + 1000  # garde des timestamps strictement croissants pour MediaPipe

    def process(self, frame_bgr: np.ndarray, t_sec: float | None = None) -> LandmarkResult:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        if t_sec is None:
            t_sec = time.perf_counter()
        ts_ms = self._ts_base + int(t_sec * 1000)
        if ts_ms <= self._last_ts:
            ts_ms = self._last_ts + 1
        self._last_ts = ts_ms

        small, _ = resize_max_side(frame_bgr, self.max_side)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        try:
            norm = self.backend.detect(rgb, ts_ms)
        except Exception:  # une erreur ponctuelle MediaPipe ne doit pas tuer le flux
            norm = None

        scale = np.array([w, h], dtype=np.float32)
        if norm is not None:
            # saut brutal (nouveau visage / reprise après perte) : on évite de traîner l'ancien lissage
            if self._last_norm is not None:
                shift = np.linalg.norm(norm.mean(axis=0) - self._last_norm.mean(axis=0))
                span = np.linalg.norm(norm.max(axis=0) - norm.min(axis=0)) + 1e-6
                if shift / span > 0.35:
                    self._filter.reset()
            self._lost = 0
            self._last_norm = norm
            sm = self._filter(norm * 1000.0, t_sec) / 1000.0 if self.smoothing else norm
            pts = (sm * scale).astype(np.float32)
            self._last_pts = pts
            return LandmarkResult(pts, (norm * scale).astype(np.float32), True, False, (time.perf_counter() - t0) * 1000)

        self._lost += 1
        if self._last_pts is not None and self._lost <= self.grace_frames:
            return LandmarkResult(self._last_pts, None, False, True, (time.perf_counter() - t0) * 1000)
        self._filter.reset()
        self._last_pts = self._last_norm = None
        return LandmarkResult(None, None, False, False, (time.perf_counter() - t0) * 1000)

    def close(self) -> None:
        try:
            self.backend.close()
        except Exception:
            pass
