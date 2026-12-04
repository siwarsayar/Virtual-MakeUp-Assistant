"""Utilitaires partagés : chemins, couleurs, chronométrage, redimensionnement."""
from __future__ import annotations

import re
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
MODELS_DIR = ASSETS_DIR / "models"
SAVED_LOOKS_DIR = PROJECT_ROOT / "saved_looks"
CAPTURES_DIR = PROJECT_ROOT / "captures"
EXPORTS_DIR = PROJECT_ROOT / "exports"


def ensure_dirs() -> None:
    for d in (MODELS_DIR, SAVED_LOOKS_DIR, CAPTURES_DIR, EXPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- couleurs
@lru_cache(maxsize=512)
def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """'#RRGGBB' -> (B, G, R) pour OpenCV."""
    h = hex_color.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        raise ValueError(f"Couleur invalide : {hex_color!r}")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def bgr_to_hex(bgr) -> str:
    b, g, r = (int(round(float(v))) for v in bgr)
    return f"#{r:02X}{g:02X}{b:02X}"


def shade(bgr, factor: float) -> tuple[int, int, int]:
    """Assombrit (<1) ou éclaircit (>1) une couleur BGR."""
    return tuple(int(np.clip(c * factor, 0, 255)) for c in bgr)  # type: ignore[return-value]


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


# --------------------------------------------------------------------------- images
def resize_max_side(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Réduit l'image pour que son plus grand côté <= max_side. Renvoie (image, échelle)."""
    h, w = img.shape[:2]
    m = max(h, w)
    if max_side <= 0 or m <= max_side:
        return img, 1.0
    s = max_side / m
    out = cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    return out, s


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def timestamp_str() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def slugify(text: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", text.strip().lower(), flags=re.UNICODE).strip("_")
    return s or "look"


# --------------------------------------------------------------------------- mesures
class EMA:
    """Moyenne mobile exponentielle (pour lisser FPS / latences affichés)."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.value: float | None = None

    def update(self, x: float) -> float:
        self.value = x if self.value is None else (1 - self.alpha) * self.value + self.alpha * x
        return self.value

    def get(self, default: float = 0.0) -> float:
        return default if self.value is None else self.value


class FPSCounter:
    def __init__(self, alpha: float = 0.1):
        self._last: float | None = None
        self._ema = EMA(alpha)

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last is not None:
            dt = now - self._last
            if dt > 0:
                self._ema.update(1.0 / dt)
        self._last = now
        return self._ema.get()

    @property
    def fps(self) -> float:
        return self._ema.get()


class Stopwatch:
    """with Stopwatch() as sw: ...; sw.ms"""

    def __enter__(self):
        self._t = time.perf_counter()
        self.ms = 0.0
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self._t) * 1000.0
        return False
