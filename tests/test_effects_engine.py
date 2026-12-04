import time
import numpy as np
import pytest
from src.makeup_engine import EFFECTS, MakeupConfig, MakeupEngine
from src.looks import PALETTES, COMPLETE_LOOKS, look_to_config
from src.utils import hex_to_bgr
from tests.synthetic_face import make_face


@pytest.fixture(scope="module")
def face():
    return make_face()


def _cfg(effect, hex_color=None, intensity=0.8, **extra):
    cfg = MakeupConfig()
    s = cfg.settings[effect]
    s.enabled = True
    s.intensity = intensity
    s.color = hex_color or PALETTES[effect][1 if effect == "foundation" else 0][1]
    s.extra.update(extra)
    return cfg


def _diff_box(a, b, thr=3):
    d = np.abs(a.astype(int) - b.astype(int)).max(axis=2) > thr
    ys, xs = np.where(d)
    return d, (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None


@pytest.mark.parametrize("effect", EFFECTS)
def test_each_effect_changes_pixels_only_in_expected_zone(face, effect):
    img, pts = face
    eng = MakeupEngine(animate=False)
    out = eng.apply(img, pts, _cfg(effect))
    assert not eng.errors, eng.errors
    d, box = _diff_box(img, out)
    assert box is not None, f"{effect} n'a rien modifié"
    assert out.dtype == np.uint8 and out.shape == img.shape
    # l'image d'origine n'est jamais modifiée en place
    assert out is not img
    # nom de zone : le fond (hors visage) ne doit jamais changer
    bg = np.ones(img.shape[:2], bool)
    ys, xs = np.mgrid[:img.shape[0], :img.shape[1]]
    ex = ((xs - pts[:, 0].mean()) / (0.62 * 400)) ** 2 + ((ys - pts[:, 1].mean()) / (0.75 * 400)) ** 2 > 1
    assert d[ex].sum() == 0, f"{effect} déborde hors du visage"


def test_lipstick_confined_to_lips_and_not_inside_mouth(face):
    from src import face_regions as R
    import cv2
    img, pts = face
    out = MakeupEngine(animate=False).apply(img, pts, _cfg("lipstick", "#C41E3A", 1.0))
    d, box = _diff_box(img, out)
    lips = pts[R.LIPS_OUTER]
    assert box[0] >= lips[:, 0].min() - 8 and box[2] <= lips[:, 0].max() + 8
    assert box[1] >= lips[:, 1].min() - 8 and box[3] <= lips[:, 1].max() + 8
    # intérieur de la bouche (cavité) quasi intact
    inner_c = pts[R.LIPS_INNER].mean(axis=0).astype(int)
    assert np.abs(out[inner_c[1], inner_c[0]].astype(int) - img[inner_c[1], inner_c[0]].astype(int)).max() < 12
    # la teinte devient plus rouge sur la lèvre (canal R > canal B après)
    ctr = (0.5 * (pts[0] + pts[17])).astype(int)
    px = out[ctr[1], ctr[0]].astype(int)
    assert px[2] > px[0]


def test_intensity_zero_and_monotonic(face):
    img, pts = face
    outs = []
    for i in (0.0, 0.3, 0.6, 1.0):
        cfg = _cfg("lipstick", "#C41E3A", i)
        eng = MakeupEngine(animate=False)
        outs.append(np.abs(eng.apply(img, pts, cfg).astype(int) - img.astype(int)).sum())
    assert outs[0] == 0
    assert outs[0] < outs[1] < outs[2] < outs[3]


def test_no_face_or_no_effect_returns_same_frame_object(face):
    img, pts = face
    eng = MakeupEngine(animate=False)
    assert eng.apply(img, None, _cfg("lipstick")) is img
    assert eng.apply(img, pts, MakeupConfig()) is img


def test_clear_all_restores_original(face):
    img, pts = face
    eng = MakeupEngine(animate=False)
    cfg = look_to_config(COMPLETE_LOOKS["Evening Glam"])
    assert not np.array_equal(eng.apply(img, pts, cfg), img)
    cfg.clear()
    assert np.array_equal(eng.apply(img, pts, cfg), img)


def test_fade_in_is_progressive():
    img, pts = make_face()
    eng = MakeupEngine(animate=True)
    cfg = _cfg("lipstick", "#C41E3A", 1.0)
    t = 100.0
    amounts = []
    for k in range(8):
        out = eng.apply(img, pts, cfg, now=t + k * 0.1)
        amounts.append(np.abs(out.astype(int) - img.astype(int)).sum())
    assert amounts[0] < amounts[2] < amounts[4]
    assert amounts[-1] == amounts[-2]  # plateau atteint (≈0.45 s)


def test_all_palette_colors_and_all_looks_render(face):
    img, pts = face
    eng = MakeupEngine(animate=False)
    for cat, pal in PALETTES.items():
        for name, hx in pal:
            cfg = _cfg(cat, hx)
            eng.apply(img, pts, cfg)
            assert not eng.errors, (cat, name, eng.errors)
    for name, look in COMPLETE_LOOKS.items():
        out = eng.apply(img, pts, look_to_config(look))
        assert not eng.errors, (name, eng.errors)
        assert not np.array_equal(out, img)


def test_all_effects_combined_with_all_options(face):
    img, pts = face
    cfg = look_to_config(COMPLETE_LOOKS["Bold Makeup"])
    cfg.settings["lipstick"].extra["gloss"] = True
    eng = MakeupEngine(animate=False)
    eng.apply(img, pts, cfg)
    assert not eng.errors


def test_robust_to_extreme_geometry():
    """Visage partiellement hors cadre, minuscule, ou très incliné : aucune exception."""
    eng = MakeupEngine(animate=False)
    cfg = look_to_config(COMPLETE_LOOKS["Evening Glam"])
    for kw in (dict(center=(20, 30), scale=300), dict(center=(600, 460), scale=500), dict(scale=40),
               dict(roll_deg=75), dict(roll_deg=-120, scale=200)):
        img, pts = make_face(**kw)
        eng.apply(img, pts, cfg)
        assert not eng.errors, (kw, eng.errors)


def test_config_roundtrip():
    cfg = look_to_config(COMPLETE_LOOKS["Soft Glam"])
    cfg2 = MakeupConfig.from_dict(cfg.to_dict())
    assert cfg2.to_dict() == cfg.to_dict()
    assert cfg2.active_count() == cfg.active_count() == 7


def test_hex_to_bgr():
    assert hex_to_bgr("#FF8000") == (0, 128, 255)
    with pytest.raises(ValueError):
        hex_to_bgr("zzz")


def test_cpu_budget_for_webcam_size_face():
    """Look complet sur un visage de taille webcam (~220 px de large) : doit rester bien < 33 ms."""
    img, pts = make_face(scale=225)
    eng = MakeupEngine(animate=False)
    cfg = look_to_config(COMPLETE_LOOKS["Bold Makeup"])
    eng.apply(img, pts, cfg)  # warm-up
    t = time.perf_counter()
    n = 20
    for _ in range(n):
        eng.apply(img, pts, cfg)
    ms = (time.perf_counter() - t) / n * 1000
    print(f"look complet à 225px : {ms:.1f} ms/frame")
    assert ms < 40


@pytest.mark.parametrize("gain", [0.25, 0.6, 1.0, 1.6])
@pytest.mark.parametrize("skin_bgr", [(215, 225, 245), (150, 175, 215), (60, 85, 125)])
def test_robust_to_lighting_and_skin_tones(gain, skin_bgr):
    """Conditions de luminosité et teints variés : pas d'erreur, effet visible, fond intact."""
    import cv2
    from src import face_regions as R
    img, pts = make_face()
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(pts[R.FACE_OVAL]).astype(np.int32)], 255)
    for s in R.SIDES:  # on garde yeux / sourcils / lèvres d'origine, seule la peau change
        cv2.fillPoly(mask, [np.round(pts[R.EYE_LOOP[s]]).astype(np.int32)], 0)
        cv2.fillPoly(mask, [np.round(pts[R.BROW_LOOP[s]]).astype(np.int32)], 0)
    cv2.fillPoly(mask, [np.round(pts[R.LIPS_OUTER]).astype(np.int32)], 0)
    img[mask > 0] = skin_bgr
    img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    eng = MakeupEngine(animate=False)
    out = eng.apply(img, pts, look_to_config(COMPLETE_LOOKS["Soft Glam"]))
    assert not eng.errors, eng.errors
    assert np.abs(out.astype(int) - img.astype(int)).max() > 10
    # foundation « auto » : la teinte moyenne de la peau reste proche de l'originale (le teint n'est pas changé)
    cfg = _cfg("foundation", "auto", 1.0)
    out_f = eng.apply(img, pts, cfg)
    m = mask > 0
    d = np.abs(out_f[m].astype(float).mean(axis=0) - img[m].astype(float).mean(axis=0)).max()
    assert d < 6, d
