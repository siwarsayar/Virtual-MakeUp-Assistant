"""Régions du visage définies par les indices des 468/478 landmarks MediaPipe Face Mesh.

Convention : « right » = œil/joue droit du SUJET = côté GAUCHE de l'image (image non miroir).
Toutes les listes « UPPER/LOWER » des yeux et sourcils sont ordonnées de l'extérieur (tempe)
vers l'intérieur (nez) pour permettre des calculs symétriques.
"""
from __future__ import annotations

import cv2
import numpy as np

NUM_LANDMARKS = 468  # indices utilisés < 468 (les 10 points d'iris ne sont pas nécessaires)

# --------------------------------------------------------------------------- lèvres
LIPS_OUTER_UPPER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
LIPS_OUTER_LOWER = [291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61]
LIPS_INNER_UPPER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LIPS_INNER_LOWER = [308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78]
LIPS_OUTER = LIPS_OUTER_UPPER + LIPS_OUTER_LOWER[1:-1]  # contour fermé
LIPS_INNER = LIPS_INNER_UPPER + LIPS_INNER_LOWER[1:-1]  # ouverture de la bouche

# --------------------------------------------------------------------------- yeux
EYE_UPPER = {
    "right": [33, 246, 161, 160, 159, 158, 157, 173, 133],
    "left": [263, 466, 388, 387, 386, 385, 384, 398, 362],
}
EYE_LOWER = {
    "right": [33, 7, 163, 144, 145, 153, 154, 155, 133],
    "left": [263, 249, 390, 373, 374, 380, 381, 382, 362],
}
# contour fermé de l'ouverture de l'œil
EYE_LOOP = {s: EYE_UPPER[s] + EYE_LOWER[s][::-1][1:-1] for s in ("right", "left")}

# --------------------------------------------------------------------------- sourcils
BROW_UPPER = {
    "right": [70, 63, 105, 66, 107],
    "left": [300, 293, 334, 296, 336],
}
BROW_LOWER = {
    "right": [46, 53, 52, 65, 55],
    "left": [276, 283, 282, 295, 285],
}
BROW_LOOP = {s: BROW_UPPER[s] + BROW_LOWER[s][::-1] for s in ("right", "left")}

# --------------------------------------------------------------------------- visage / joues
FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
CHEEK_ANCHORS = {"right": [50, 205, 123], "left": [280, 425, 352]}
SKIN_SAMPLE_POINTS = [205, 425, 151]  # joues + front : mesure de la teinte de peau

NOSE_TIP = 1
CHIN = 152
FACE_EDGE = {"right": 234, "left": 454}  # bords latéraux du visage
EYE_OUTER_CORNER = {"right": 33, "left": 263}
MOUTH_CORNERS = (61, 291)

SIDES = ("right", "left")


# --------------------------------------------------------------------------- helpers géométriques
def pick(pts: np.ndarray, idx) -> np.ndarray:
    """Points (n,2) float32 des indices demandés."""
    return pts[idx]


def face_width(pts: np.ndarray) -> float:
    return float(np.linalg.norm(pts[FACE_EDGE["left"]] - pts[FACE_EDGE["right"]]))


def bbox_of(point_sets, margin: float, shape) -> tuple[int, int, int, int] | None:
    """Boîte englobante (x0,y0,x1,y1) d'un ensemble de points, élargie de `margin` px et bornée à l'image."""
    allp = np.vstack(point_sets)
    h, w = shape[:2]
    x0 = int(np.floor(allp[:, 0].min() - margin))
    y0 = int(np.floor(allp[:, 1].min() - margin))
    x1 = int(np.ceil(allp[:, 0].max() + margin))
    y1 = int(np.ceil(allp[:, 1].max() + margin))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return x0, y0, x1, y1


_SHIFT = 4  # précision sub-pixel (1/16 px) pour des bords anti-aliasés propres


def fill_poly(mask: np.ndarray, poly: np.ndarray, origin, value: int = 255) -> None:
    """Remplit un polygone flottant (coordonnées image) dans un masque ROI d'origine `origin`."""
    q = np.round((poly - np.asarray(origin, np.float32)) * (1 << _SHIFT)).astype(np.int32)
    cv2.fillPoly(mask, [q], value, lineType=cv2.LINE_AA, shift=_SHIFT)


def draw_line(mask: np.ndarray, p, q, origin, thickness: int = 1, value: int = 255) -> None:
    o = np.asarray(origin, np.float32)
    a = np.round((np.asarray(p, np.float32) - o) * (1 << _SHIFT)).astype(np.int32)
    b = np.round((np.asarray(q, np.float32) - o) * (1 << _SHIFT)).astype(np.int32)
    cv2.line(mask, tuple(int(v) for v in a), tuple(int(v) for v in b), value, max(1, int(thickness)), cv2.LINE_AA, _SHIFT)


def blur_mask(mask: np.ndarray, sigma: float) -> np.ndarray:
    """Flou gaussien d'un masque uint8 -> float32 dans [0,1]."""
    m = mask
    if sigma > 0.3:
        m = cv2.GaussianBlur(mask, (0, 0), sigma)
    return m.astype(np.float32) * (1.0 / 255.0)


def interp_polyline(poly: np.ndarray, n: int) -> np.ndarray:
    """Rééchantillonne une polyligne en n points équidistants (par abscisse curviligne)."""
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return np.repeat(poly[:1], n, axis=0)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])], axis=1).astype(np.float32)
