"""Analyse géométrique du visage à partir des landmarks.

Donne aux effets de maquillage le contexte dont ils ont besoin pour rester stables malgré les
rotations / expressions : taille du visage, roulis, visibilité de chaque joue, ouverture de la
bouche et des yeux, et une estimation de la pose de la tête (solvePnP).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import face_regions as R


@dataclass
class FaceInfo:
    width: float                      # largeur du visage en px (bord à bord)
    height: float                     # distance front-menton en px
    center: tuple[float, float]
    bbox: tuple[int, int, int, int]
    roll_deg: float                   # inclinaison de la ligne des yeux
    cheek_visibility: dict = field(default_factory=lambda: {"right": 1.0, "left": 1.0})
    mouth_open: float = 0.0           # hauteur interne / largeur de bouche
    eye_open: dict = field(default_factory=lambda: {"right": 0.3, "left": 0.3})
    pose: tuple[float, float, float] | None = None  # (pitch, yaw, roll) en degrés, indicatif


# Modèle 3D générique (mm), repère caméra : x droite, y bas, z loin de la caméra.
_MODEL_3D = np.array(
    [
        [0.0, 0.0, 0.0],        # pointe du nez (1)
        [0.0, 330.0, 65.0],     # menton (152)
        [-225.0, -170.0, 135.0],  # coin externe œil, côté gauche image (33)
        [225.0, -170.0, 135.0],   # coin externe œil, côté droit image (263)
        [-150.0, 150.0, 125.0],   # coin bouche, côté gauche image (61)
        [150.0, 150.0, 125.0],    # coin bouche, côté droit image (291)
    ],
    dtype=np.float64,
)
_POSE_IDX = [1, 152, 33, 263, 61, 291]


def estimate_head_pose(pts: np.ndarray, frame_shape) -> tuple[float, float, float] | None:
    """(pitch, yaw, roll) en degrés via solvePnP. Indicatif : modèle 3D générique, caméra supposée."""
    h, w = frame_shape[:2]
    img_pts = pts[_POSE_IDX].astype(np.float64)
    f = float(w)
    cam = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], dtype=np.float64)
    try:
        ok, rvec, _ = cv2.solvePnP(_MODEL_3D, img_pts, cam, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        rot, _ = cv2.Rodrigues(rvec)
        angles = cv2.RQDecomp3x3(rot)[0]
        return float(angles[0]), float(angles[1]), float(angles[2])
    except cv2.error:
        return None


def _cheek_visibility(pts: np.ndarray) -> dict:
    """Visibilité (0..1) de chaque joue d'après la position du nez entre les deux bords du visage.

    Face à la caméra, le nez est au milieu : ratio = 0.5 pour chaque côté. Quand la tête tourne,
    la joue côté « fuyant » se comprime (ratio -> 0) : on atténue le blush pour éviter qu'il
    déborde hors du visage.
    """
    nose_x = pts[R.NOSE_TIP, 0]
    xr = pts[R.FACE_EDGE["right"], 0]
    xl = pts[R.FACE_EDGE["left"], 0]
    d_r = abs(nose_x - xr)
    d_l = abs(xl - nose_x)
    total = d_r + d_l + 1e-6
    out = {}
    for side, d in (("right", d_r), ("left", d_l)):
        ratio = d / total
        out[side] = float(np.clip((ratio - 0.15) / 0.20, 0.0, 1.0))
    return out


def analyze_face(pts: np.ndarray, frame_shape, with_pose: bool = False) -> FaceInfo:
    fw = R.face_width(pts)
    oval = pts[R.FACE_OVAL]
    x0, y0 = oval.min(axis=0)
    x1, y1 = oval.max(axis=0)
    center = tuple(float(v) for v in oval.mean(axis=0))

    v = pts[R.EYE_OUTER_CORNER["left"]] - pts[R.EYE_OUTER_CORNER["right"]]
    roll = float(np.degrees(np.arctan2(v[1], v[0])))

    mouth_w = np.linalg.norm(pts[R.MOUTH_CORNERS[1]] - pts[R.MOUTH_CORNERS[0]]) + 1e-6
    mouth_h = np.linalg.norm(pts[14] - pts[13])
    eye_open = {}
    for s in R.SIDES:
        up, lo = pts[R.EYE_UPPER[s]], pts[R.EYE_LOWER[s]]
        width = np.linalg.norm(up[0] - up[-1]) + 1e-6
        height = np.mean(np.linalg.norm(up[2:7] - lo[2:7], axis=1))
        eye_open[s] = float(height / width)

    return FaceInfo(
        width=fw,
        height=float(np.linalg.norm(pts[R.CHIN] - pts[10])),
        center=center,
        bbox=(int(x0), int(y0), int(x1), int(y1)),
        roll_deg=roll,
        cheek_visibility=_cheek_visibility(pts),
        mouth_open=float(mouth_h / mouth_w),
        eye_open=eye_open,
        pose=estimate_head_pose(pts, frame_shape) if with_pose else None,
    )
