"""Moteur de maquillage : configuration, orchestration des effets, transitions animées."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import makeup_effects as fx
from .face_detection import FaceInfo, analyze_face
from .utils import EMA, hex_to_bgr

# Ordre d'application = ordre de superposition réel du maquillage.
EFFECTS = ("foundation", "blush", "lipstick", "eyeshadow", "eyeliner", "eyebrows", "mascara")

_DEFAULT_COLOR = {
    "foundation": "auto", "blush": "#E8A0A8", "lipstick": "#C98B87", "eyeshadow": "#E8CFA6",
    "eyeliner": "#121212", "eyebrows": "#3A2A20", "mascara": "#0E0E10",
}
_DEFAULT_EXTRA = {
    "lipstick": {"gloss": False},
    "eyeliner": {"wing": True, "lower": False},
}


@dataclass
class EffectSetting:
    enabled: bool = False
    color: str = "#000000"          # '#RRGGBB' (ou 'auto' pour la foundation)
    intensity: float = 0.6          # 0..1
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"enabled": self.enabled, "color": self.color, "intensity": self.intensity, "extra": dict(self.extra)}


class MakeupConfig:
    def __init__(self):
        self.settings: dict[str, EffectSetting] = {
            e: EffectSetting(False, _DEFAULT_COLOR[e], 0.6, dict(_DEFAULT_EXTRA.get(e, {}))) for e in EFFECTS
        }

    # ---- API
    def active(self) -> list[str]:
        return [e for e in EFFECTS if self.settings[e].enabled]

    def active_count(self) -> int:
        return len(self.active())

    def clear(self) -> None:
        for s in self.settings.values():
            s.enabled = False

    def copy(self) -> "MakeupConfig":
        return MakeupConfig.from_dict(self.to_dict())

    def to_dict(self) -> dict:
        return {e: s.to_dict() for e, s in self.settings.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "MakeupConfig":
        cfg = cls()
        for e, v in d.items():
            if e not in cfg.settings:
                continue
            s = cfg.settings[e]
            s.enabled = bool(v.get("enabled", False))
            s.color = v.get("color", s.color)
            s.intensity = float(np.clip(v.get("intensity", s.intensity), 0.0, 1.0))
            s.extra.update(v.get("extra", {}))
        return cfg


class MakeupEngine:
    """Applique la configuration sur une image à partir des landmarks.

    - ne copie l'image et ne calcule rien s'il n'y a aucun effet actif (ou pas de visage) ;
    - chaque effet a une opacité « fade » animée (apparition/disparition progressive, ~0.5 s) ;
    - une erreur dans un effet est consignée mais n'interrompt jamais le flux vidéo.
    """

    FADE_IN_S = 0.45
    FADE_OUT_S = 0.30

    def __init__(self, animate: bool = True):
        self.animate = animate
        self._fade = {e: 0.0 for e in EFFECTS}
        self._last_t: float | None = None
        self.timings_ms = {e: EMA(0.15) for e in EFFECTS}
        self.errors: dict[str, str] = {}
        self.last_info: FaceInfo | None = None

    def reset_fades(self) -> None:
        self._fade = {e: 0.0 for e in EFFECTS}

    def _advance_fades(self, config: MakeupConfig, dt: float) -> None:
        for e in EFFECTS:
            target = 1.0 if config.settings[e].enabled else 0.0
            cur = self._fade[e]
            if not self.animate:
                self._fade[e] = target
            elif target > cur:
                self._fade[e] = min(target, cur + dt / self.FADE_IN_S)
            elif target < cur:
                self._fade[e] = max(target, cur - dt / self.FADE_OUT_S)

    def apply(self, frame: np.ndarray, pts: np.ndarray | None, config: MakeupConfig,
              now: float | None = None, with_pose: bool = False) -> np.ndarray:
        now = time.perf_counter() if now is None else now
        dt = 1 / 30 if self._last_t is None else float(np.clip(now - self._last_t, 0.0, 0.25))
        self._last_t = now
        self._advance_fades(config, dt)

        if pts is None or not any(v > 0.004 for v in self._fade.values()):
            self.last_info = None if pts is None else self.last_info
            return frame

        info = analyze_face(pts, frame.shape, with_pose=with_pose)
        self.last_info = info
        out = frame.copy()
        for e in EFFECTS:
            level = self._fade[e]
            if level <= 0.004:
                continue
            s = config.settings[e]
            t0 = time.perf_counter()
            try:
                self._run(e, out, pts, info, s, level)
                self.errors.pop(e, None)
            except Exception as exc:  # noqa: BLE001 - robustesse du flux vidéo
                self.errors[e] = f"{type(exc).__name__}: {exc}"
            self.timings_ms[e].update((time.perf_counter() - t0) * 1000)
        return out

    @staticmethod
    def _run(effect: str, img, pts, info: FaceInfo, s: EffectSetting, level: float) -> None:
        intensity = float(np.clip(s.intensity, 0, 1)) * level
        color = None if s.color == "auto" else hex_to_bgr(s.color)
        if effect == "foundation":
            fx.apply_foundation(img, pts, info, color, intensity)
        elif effect == "blush":
            fx.apply_blush(img, pts, info, color, intensity)
        elif effect == "lipstick":
            fx.apply_lipstick(img, pts, info, color, intensity, gloss=bool(s.extra.get("gloss", False)))
        elif effect == "eyeshadow":
            fx.apply_eyeshadow(img, pts, info, color, intensity)
        elif effect == "eyeliner":
            fx.apply_eyeliner(img, pts, info, color, intensity,
                              wing=bool(s.extra.get("wing", True)), lower=bool(s.extra.get("lower", False)))
        elif effect == "eyebrows":
            fx.apply_eyebrows(img, pts, info, color, intensity)
        elif effect == "mascara":
            fx.apply_mascara(img, pts, info, color, intensity)

    def timing_report(self) -> dict[str, float]:
        return {e: round(self.timings_ms[e].get(), 2) for e in EFFECTS}
