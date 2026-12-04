"""Effets de maquillage : un algorithme par catégorie.

Principe commun (rapide et naturel) :
  1. on construit un masque polygonal à partir des landmarks, UNIQUEMENT dans une petite ROI
     autour de la zone (pas de traitement plein cadre) ;
  2. le masque est adouci (flou gaussien proportionnel à la taille du visage) ;
  3. la couleur est appliquée dans l'espace LAB : on remplace la chrominance (a,b) mais on garde
     une grande partie de la luminance d'origine -> les textures, reflets et ombres de la peau /
     des lèvres restent visibles (aucun effet « aplat peinture »).

Toutes les fonctions modifient `img` (BGR uint8) en place.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import face_regions as R
from .face_detection import FaceInfo
from .utils import shade


# =========================================================================== briques communes
def colorize(img, box, alpha, color_bgr, l_mix: float = 0.3) -> None:
    """Teinte la ROI `box` avec `color_bgr`, pondérée par `alpha` (float32 [0,1], même taille que la ROI).

    l_mix : part de luminance cible mélangée à la luminance d'origine (0 = texture intacte,
    1 = couleur uniforme). Les pixels où alpha == 0 restent strictement inchangés.
    """
    if alpha.max() < 0.01:
        return
    x0, y0, x1, y1 = box
    roi = img[y0:y1, x0:x1]
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    target = cv2.cvtColor(np.uint8([[color_bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    new = np.empty_like(lab)
    new[..., 0] = lab[..., 0] + l_mix * (target[0] - lab[..., 0])
    new[..., 1] = target[1]
    new[..., 2] = target[2]
    new_bgr = cv2.cvtColor(np.clip(new, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    a = alpha[..., None]
    roi[...] = np.clip(roi.astype(np.float32) * (1.0 - a) + new_bgr * a, 0, 255).astype(np.uint8)


def paint_solid(img, box, alpha, color_bgr) -> None:
    """Applique une couleur opaque (eye-liner, cils) avec le masque alpha."""
    if alpha.max() < 0.01:
        return
    x0, y0, x1, y1 = box
    roi = img[y0:y1, x0:x1]
    a = alpha[..., None]
    col = np.array(color_bgr, np.float32)
    roi[...] = np.clip(roi.astype(np.float32) * (1.0 - a) + col * a, 0, 255).astype(np.uint8)


def _poly_alpha(box, polys, sigma: float) -> np.ndarray:
    x0, y0, x1, y1 = box
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for p in polys:
        R.fill_poly(m, p, (x0, y0))
    return R.blur_mask(m, sigma)


def _eye_normals(upper: np.ndarray, toward: np.ndarray) -> np.ndarray:
    """Normales unitaires de la paupière supérieure, orientées vers `toward` (côté sourcil)."""
    t = np.gradient(upper, axis=0)
    n = np.stack([-t[:, 1], t[:, 0]], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-6
    flip = (n @ toward) < 0
    n[flip] *= -1
    return n


def _eye_up_vector(pts, side) -> np.ndarray:
    center = pts[R.EYE_LOOP[side]].mean(axis=0)
    brow = pts[R.BROW_LOWER[side]].mean(axis=0)
    v = brow - center
    return v / (np.linalg.norm(v) + 1e-6)


# =========================================================================== LIPSTICK
def apply_lipstick(img, pts, info: FaceInfo, color_bgr, intensity: float, gloss: bool = False) -> None:
    outer = pts[R.LIPS_OUTER]
    inner = pts[R.LIPS_INNER]
    sigma = max(0.8, 0.0065 * info.width)
    box = R.bbox_of([outer], 4 * sigma + 3, img.shape)
    if box is None:
        return
    a_outer = _poly_alpha(box, [outer], sigma)
    a_inner = _poly_alpha(box, [inner], sigma * 0.7)
    alpha = np.clip(a_outer * (1.0 - a_inner), 0, 1) * (0.92 * intensity)  # l'intérieur de la bouche reste intact
    colorize(img, box, alpha, color_bgr, l_mix=0.38)

    if gloss and intensity > 0.05:
        # reflet : petite ellipse claire sur la lèvre inférieure
        lower_c = 0.5 * (pts[17] + pts[14])
        mouth_w = np.linalg.norm(pts[291] - pts[61])
        m = np.zeros(alpha.shape, np.uint8)
        c = (int(round(lower_c[0] - box[0])), int(round(lower_c[1] - box[1] + 0.012 * mouth_w)))
        axes = (max(2, int(0.22 * mouth_w)), max(1, int(0.035 * mouth_w)))
        cv2.ellipse(m, c, axes, info.roll_deg, 0, 360, 255, -1, cv2.LINE_AA)
        hl = R.blur_mask(m, sigma * 1.4) * a_outer * (1.0 - a_inner) * (0.35 * intensity)
        paint_solid(img, box, hl, (255, 255, 255))


# =========================================================================== BLUSH
def apply_blush(img, pts, info: FaceInfo, color_bgr, intensity: float) -> None:
    fw = info.width
    oval = pts[R.FACE_OVAL]
    for side in R.SIDES:
        vis = info.cheek_visibility[side]
        if vis < 0.03:
            continue
        c = pts[R.CHEEK_ANCHORS[side]].mean(axis=0)
        ax, ay = 0.15 * fw, 0.10 * fw
        sigma = 0.07 * fw
        margin = max(ax, ay) + 3 * sigma
        box = R.bbox_of([c[None, :]], margin, img.shape)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        # Le dégradé est très doux : on le calcule à 1/ds de résolution puis on l'agrandit
        # (le flou gaussien large est le poste le plus coûteux à pleine résolution).
        ds = 4.0 if max(bw, bh) > 120 else 1.0
        sw, sh = max(2, int(round(bw / ds))), max(2, int(round(bh / ds)))
        sh_bits = 4
        k = 1 << sh_bits
        m = np.zeros((sh, sw), np.uint8)
        # grand axe orienté de la pommette vers la tempe (légèrement vers le haut)
        tilt = 17.0 if side == "right" else -17.0
        cv2.ellipse(m, (int(round((c[0] - x0) / ds * k)), int(round((c[1] - y0) / ds * k))),
                    (int(round(ax / ds * k)), int(round(ay / ds * k))), tilt + info.roll_deg,
                    0, 360, 255, -1, cv2.LINE_AA, sh_bits)
        a = R.blur_mask(m, sigma / ds)
        a /= max(float(a.max()), 1e-3)  # pic normalisé à 1 : l'intensité contrôle l'opacité max
        # on empêche tout débordement hors du visage
        face_m = np.zeros(m.shape, np.uint8)
        R.fill_poly(face_m, oval / ds, (x0 / ds, y0 / ds))
        face_m = cv2.erode(face_m, np.ones((3, 3), np.uint8), iterations=max(1, int(0.03 * fw / 2 / ds)))
        a *= R.blur_mask(face_m, max(0.3, 0.012 * fw / ds))
        if ds != 1.0:
            a = cv2.resize(a, (bw, bh), interpolation=cv2.INTER_LINEAR)
        colorize(img, box, a * (0.62 * intensity * vis), color_bgr, l_mix=0.22)


# =========================================================================== EYESHADOW
def _lid_geometry(pts, side):
    upper = pts[R.EYE_UPPER[side]]
    brow = pts[R.BROW_LOWER[side]]
    n = len(upper)
    u = np.linspace(0, 1, n)
    bu = np.linspace(0, 1, len(brow))
    brow_i = np.stack([np.interp(u, bu, brow[:, 0]), np.interp(u, bu, brow[:, 1])], axis=1)
    prof = 0.30 + 0.70 * np.sin(np.pi * u) ** 0.8  # plus haut au centre de la paupière
    q = upper + (brow_i - upper) * (0.62 * prof)[:, None]
    return upper, q


def apply_eyeshadow(img, pts, info: FaceInfo, color_bgr, intensity: float) -> None:
    sigma = max(1.0, 0.016 * info.width)
    for side in R.SIDES:
        upper, q = _lid_geometry(pts, side)
        mid = upper + (q - upper) * 0.55
        lid_poly = np.vstack([upper, q[::-1]])
        crease_poly = np.vstack([mid, q[::-1]])
        eye_poly = pts[R.EYE_LOOP[side]]
        box = R.bbox_of([lid_poly, eye_poly], 4 * sigma + 3, img.shape)
        if box is None:
            continue
        a_lid = _poly_alpha(box, [lid_poly], sigma)
        a_eye = _poly_alpha(box, [eye_poly], sigma * 0.5)
        keep = 1.0 - a_eye  # on ne colore jamais l'œil lui-même
        colorize(img, box, a_lid * keep * (0.85 * intensity), color_bgr, l_mix=0.30)
        a_crease = _poly_alpha(box, [crease_poly], sigma * 1.1)
        colorize(img, box, a_crease * keep * (0.55 * intensity), shade(color_bgr, 0.62), l_mix=0.30)


# =========================================================================== EYELINER
def apply_eyeliner(img, pts, info: FaceInfo, color_bgr, intensity: float, wing: bool = True, lower: bool = False) -> None:
    fw = info.width
    base = max(1.3, 0.0095 * fw)
    sigma = max(0.5, 0.0025 * fw)
    for side in R.SIDES:
        upper = pts[R.EYE_UPPER[side]]  # extérieur -> intérieur
        up = _eye_up_vector(pts, side)
        normals = _eye_normals(upper, up)
        u = np.linspace(0, 1, len(upper))
        w = base * (1.45 - 0.85 * u)  # plus épais côté extérieur
        top = upper + normals * w[:, None]
        bottom = upper - normals * (0.15 * w)[:, None]
        polys = [np.vstack([top, bottom[::-1]])]

        if wing:
            outer, inner = upper[0], upper[-1]
            d = outer - inner
            d /= np.linalg.norm(d) + 1e-6
            ang = np.radians(-17.0)  # relève la pointe vers la tempe
            # rotation du vecteur d vers « le haut » (côté sourcil)
            rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32)
            d_up = rot @ d
            if d_up @ up < d @ up:  # la rotation doit relever la pointe
                d_up = rot.T @ d
            eye_w = np.linalg.norm(outer - inner)
            tip = outer + d_up * (0.30 * eye_w)
            polys.append(np.array([top[0], tip, bottom[0] - normals[0] * 0.3 * w[0]], np.float32))

        if lower:
            lo = pts[R.EYE_LOWER[side]]
            n_lo = -_eye_normals(lo, up)  # vers le bas
            k = int(0.7 * len(lo))
            seg = lo[: k + 1]
            t = 0.55 * base
            polys.append(np.vstack([seg + n_lo[: k + 1] * t * 0.2, (seg - n_lo[: k + 1] * t)[::-1]]))

        box = R.bbox_of(polys, 4 * sigma + 3, img.shape)
        if box is None:
            continue
        alpha = _poly_alpha(box, polys, sigma) * min(1.0, 0.98 * intensity + 0.02)
        paint_solid(img, box, alpha, color_bgr)


# =========================================================================== EYEBROWS
def apply_eyebrows(img, pts, info: FaceInfo, color_bgr, intensity: float) -> None:
    sigma = max(0.7, 0.0055 * info.width)
    for side in R.SIDES:
        poly = pts[R.BROW_LOOP[side]]
        box = R.bbox_of([poly], 4 * sigma + 3, img.shape)
        if box is None:
            continue
        a = _poly_alpha(box, [poly], sigma) * (0.80 * intensity)
        colorize(img, box, a, color_bgr, l_mix=0.42)


# =========================================================================== MASCARA
def apply_mascara(img, pts, info: FaceInfo, color_bgr, intensity: float) -> None:
    """Cils synthétiques dessinés depuis la ligne des cils (pas de segmentation réelle des cils :
    voir les limites dans le README)."""
    fw = info.width
    thick = 1 if fw < 520 else 2
    for side in R.SIDES:
        upper = pts[R.EYE_UPPER[side]]
        up = _eye_up_vector(pts, side)
        normals = _eye_normals(upper, up)
        eye_w = float(np.linalg.norm(upper[0] - upper[-1]))
        if eye_w < 6:
            continue
        # les cils disparaissent quand l'œil se ferme (clignement)
        openness = float(np.clip((info.eye_open[side] - 0.06) / 0.14, 0.0, 1.0))
        if openness < 0.05:
            continue
        n_lash = 22
        dense = R.interp_polyline(upper, n_lash)
        dn = np.stack([np.interp(np.linspace(0, 1, n_lash), np.linspace(0, 1, len(normals)), normals[:, k]) for k in (0, 1)], axis=1)
        dn /= np.linalg.norm(dn, axis=1, keepdims=True) + 1e-6
        outward = upper[0] - upper[-1]
        outward /= np.linalg.norm(outward) + 1e-6
        u = np.linspace(0, 1, n_lash)
        length = eye_w * 0.17 * (0.65 + 0.55 * (1 - u)) * openness  # plus longs côté externe
        # extrémités des cils
        flare = (0.55 * (1 - u) ** 1.5)[:, None] * outward[None, :]
        direction = dn + flare
        direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-6
        tips = dense + direction * length[:, None]
        mids = dense + direction * (0.5 * length)[:, None] + outward[None, :] * (0.05 * length)[:, None]

        box = R.bbox_of([dense, tips, mids], 6, img.shape)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for p, mid, tip in zip(dense, mids, tips):
            R.draw_line(m, p, mid, (x0, y0), thick)
            R.draw_line(m, mid, tip, (x0, y0), thick)
        alpha = R.blur_mask(m, 0.5) * np.clip(0.95 * intensity, 0, 1)
        paint_solid(img, box, alpha, color_bgr)


# =========================================================================== FOUNDATION
def _skin_color(img, pts) -> tuple[int, int, int]:
    """Teinte médiane de la peau mesurée sur les joues et le front."""
    h, w = img.shape[:2]
    samples = []
    for i in R.SKIN_SAMPLE_POINTS:
        x, y = int(round(pts[i, 0])), int(round(pts[i, 1]))
        patch = img[max(0, y - 3): min(h, y + 4), max(0, x - 3): min(w, x + 4)]
        if patch.size:
            samples.append(patch.reshape(-1, 3))
    if not samples:
        return (180, 190, 220)
    med = np.median(np.vstack(samples), axis=0)
    return tuple(int(v) for v in med)  # type: ignore[return-value]


def apply_foundation(img, pts, info: FaceInfo, color_bgr, intensity: float) -> None:
    """Lissage léger de la peau (filtre bilatéral, préserve les contours) + uniformisation du teint.

    color_bgr = None -> teinte automatique (couleur de peau mesurée) : le teint n'est que lissé.
    Les yeux, sourcils et lèvres sont exclus pour ne pas modifier les traits du visage.
    """
    oval = pts[R.FACE_OVAL]
    box = R.bbox_of([oval], 2, img.shape)
    if box is None:
        return
    x0, y0, x1, y1 = box
    sigma = max(1.5, 0.02 * info.width)

    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    R.fill_poly(m, oval, (x0, y0))
    m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=max(1, int(0.02 * info.width / 2)))
    excl = np.zeros_like(m)
    for s in R.SIDES:
        R.fill_poly(excl, pts[R.EYE_LOOP[s]], (x0, y0))
        R.fill_poly(excl, pts[R.BROW_LOOP[s]], (x0, y0))
    R.fill_poly(excl, pts[R.LIPS_OUTER], (x0, y0))
    excl = cv2.dilate(excl, np.ones((3, 3), np.uint8), iterations=max(1, int(0.012 * info.width / 2)))
    alpha = R.blur_mask(m, sigma) * (1.0 - R.blur_mask(excl, sigma * 0.8))

    roi = img[y0:y1, x0:x1]
    # lissage à demi-résolution : 3-4x plus rapide, résultat visuellement identique pour un lissage doux
    s = 0.5 if roi.shape[1] > 220 else 1.0
    small = cv2.resize(roi, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1.0 else roi
    smooth = cv2.bilateralFilter(small, 7, 38, 7)
    if s != 1.0:
        smooth = cv2.resize(smooth, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR)
    a = (alpha * (0.85 * intensity))[..., None]
    roi[...] = np.clip(roi.astype(np.float32) * (1 - a) + smooth.astype(np.float32) * a, 0, 255).astype(np.uint8)

    tint = color_bgr if color_bgr is not None else _skin_color(img, pts)
    strength = 0.14 if color_bgr is None else 0.32
    colorize(img, box, alpha * (strength * intensity), tint, l_mix=0.12)
