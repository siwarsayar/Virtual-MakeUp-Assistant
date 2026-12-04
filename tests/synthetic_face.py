"""Visage synthétique : image + landmarks cohérents, positionnés aux indices MediaPipe utilisés.

Sert à tester les masques, le blending et le positionnement sans caméra ni modèle MediaPipe.
(Ce n'est PAS une validation de la détection MediaPipe elle-même.)
"""
from __future__ import annotations

import cv2
import numpy as np

from src import face_regions as R


def _canonical() -> np.ndarray:
    """Landmarks (468,2) en repère canonique : largeur du visage ~1, origine au centre, y vers le bas."""
    p = np.zeros((468, 2), np.float32)

    # ovale
    n = len(R.FACE_OVAL)
    for i, idx in enumerate(R.FACE_OVAL):
        th = -np.pi / 2 + 2 * np.pi * i / n
        p[idx] = (0.5 * np.cos(th), 0.68 * np.sin(th))

    # yeux
    for side, sign, cx in (("right", -1, -0.21), ("left", +1, 0.21)):
        cy, hw, hh = -0.12, 0.095, 0.042
        up, lo = R.EYE_UPPER[side], R.EYE_LOWER[side]
        for k, (iu, il) in enumerate(zip(up, lo)):
            u = k / (len(up) - 1)
            x = cx + sign * hw * np.cos(np.pi * u)
            p[iu] = (x, cy - hh * np.sin(np.pi * u))
            if 0 < k < len(up) - 1:
                p[il] = (x, cy + 0.9 * hh * np.sin(np.pi * u))
        # sourcils (extérieur -> intérieur)
        bu, bl = R.BROW_UPPER[side], R.BROW_LOWER[side]
        for k, (iu, il) in enumerate(zip(bu, bl)):
            u = k / (len(bu) - 1)
            x = cx + sign * (0.14 - 0.26 * u)
            y_low = cy - 0.115 - 0.03 * np.sin(np.pi * u)
            p[il] = (x, y_low)
            p[iu] = (x, y_low - 0.036)

    # lèvres
    cx, cy = 0.0, 0.30
    for lst_u, lst_l, a, b_up, b_lo in (
        (R.LIPS_OUTER_UPPER, R.LIPS_OUTER_LOWER, 0.15, 0.05, 0.075),
        (R.LIPS_INNER_UPPER, R.LIPS_INNER_LOWER, 0.12, 0.012, 0.022),
    ):
        for k, idx in enumerate(lst_u):
            u = k / (len(lst_u) - 1)
            p[idx] = (cx - a * np.cos(np.pi * u), cy - b_up * np.sin(np.pi * u))
        for k, idx in enumerate(lst_l):
            u = k / (len(lst_l) - 1)
            p[idx] = (cx + a * np.cos(np.pi * u), cy + b_lo * np.sin(np.pi * u))

    # repères divers
    p[R.NOSE_TIP] = (0.0, 0.10)
    p[10] = (0.0, -0.68)
    p[151] = (0.0, -0.45)
    p[14], p[13], p[17] = p[14], p[13], p[17]
    for side, sign in (("right", -1), ("left", 1)):
        a1, a2, a3 = R.CHEEK_ANCHORS[side]
        p[a1] = (sign * 0.30, 0.10)
        p[a2] = (sign * 0.27, 0.16)
        p[a3] = (sign * 0.38, 0.09)
    return p


def make_face(w: int = 640, h: int = 480, scale: float = 400.0, center=None, roll_deg: float = 0.0,
              seed: int = 0, draw: bool = True):
    """Retourne (image BGR, landmarks (468,2) float32 en pixels)."""
    can = _canonical()
    c = np.array(center if center is not None else (w / 2, h / 2), np.float32)
    th = np.radians(roll_deg)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
    pts = (can * scale) @ rot.T + c
    if not draw:
        return None, pts.astype(np.float32)

    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (120, 110, 100), np.uint8)
    img += rng.integers(0, 12, img.shape, dtype=np.uint8)

    def poly(idx, color):
        q = np.round(pts[idx]).astype(np.int32)
        cv2.fillPoly(img, [q], color, cv2.LINE_AA)

    poly(R.FACE_OVAL, (150, 175, 215))          # peau (BGR)
    skin_noise = rng.normal(0, 5, (h, w, 1)).astype(np.float32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(pts[R.FACE_OVAL]).astype(np.int32)], 255)
    img = np.where(mask[..., None] > 0, np.clip(img.astype(np.float32) + skin_noise, 0, 255), img).astype(np.uint8)

    for s in R.SIDES:
        poly(R.EYE_LOOP[s], (235, 235, 235))
        ctr = pts[R.EYE_LOOP[s]].mean(axis=0)
        cv2.circle(img, tuple(int(v) for v in ctr), int(0.028 * scale), (70, 60, 50), -1, cv2.LINE_AA)
        poly(R.BROW_LOOP[s], (60, 70, 85))
    poly(R.LIPS_OUTER, (125, 120, 200))
    poly(R.LIPS_INNER, (40, 30, 90))
    return img, pts.astype(np.float32)
