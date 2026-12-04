"""Composants Streamlit partagés par toutes les pages (état de session, palettes, boucle vidéo)."""
from __future__ import annotations

import inspect
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from .face_landmarks import LandmarkTracker
from .looks import (CATEGORY_ICONS, CATEGORY_LABELS, COMPLETE_LOOKS, PALETTES, LookStore, look_to_config, random_look)
from .makeup_engine import EFFECTS, MakeupConfig, MakeupEngine
from .utils import ASSETS_DIR, CAPTURES_DIR, EXPORTS_DIR, bgr_to_rgb, ensure_dirs, resize_max_side, timestamp_str
from .video_processor import (CameraError, VideoFileSource, VideoProcessor, WebcamSource, compose_before_after)

AUTO_SWATCH = "linear-gradient(135deg,#F6DFD0 0%,#D8A982 50%,#8F5C3B 100%)"
STABILITY = {"Réactive": (2.5, 0.05), "Équilibrée": (1.5, 0.02), "Très stable": (0.8, 0.008)}
BA_MODES = {"Après seul": "off", "Avant | Après (rideau)": "split", "Côte à côte": "side"}


# =========================================================================== compat versions Streamlit
def _has_param(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


_BTN_STRETCH = {"width": "stretch"} if _has_param(st.button, "width") else {"use_container_width": True}
_IMG_STRETCH = {"width": "stretch"} if _has_param(st.image, "width") and _has_param(st.button, "width") else {"use_container_width": True}


_POP_STRETCH = {"width": "stretch"} if _has_param(st.popover, "width") else {"use_container_width": True}


# =========================================================================== page / état
def setup_page(title: str, icon: str = "💄", keep_camera: bool = False) -> None:
    st.set_page_config(page_title=f"{title} · Virtual Makeup Assistant", page_icon=icon, layout="wide",
                       initial_sidebar_state="expanded")
    ensure_dirs()
    css = (ASSETS_DIR / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    init_state()
    if st.session_state.camera_on and not keep_camera:
        stop_source()  # on quitte le Studio : la caméra est libérée
    if st.session_state.flash:
        st.toast(st.session_state.flash)
        st.session_state.flash = None


def init_state() -> None:
    ss = st.session_state
    defaults = dict(
        config=MakeupConfig(), store=LookStore(), processor=None, tracker_error=None,
        camera_on=False, source=None, source_error=None, source_kind="Webcam", cam_index=0,
        video_path="", loop_video=True, realtime_video=True, mirror=True,
        ba_label="Après seul", split_pos=0.5, category="lipstick",
        stability="Équilibrée", detect_size=480, show_pose=False,
        last_raw=None, last_out=None, last_capture=None, flash=None, go_studio=False,
    )
    for k, v in defaults.items():
        if k not in ss:
            ss[k] = v


def get_processor() -> VideoProcessor | None:
    ss = st.session_state
    if ss.processor is None and ss.tracker_error is None:
        try:
            with st.spinner("Chargement de MediaPipe Face Mesh…"):
                tracker = LandmarkTracker(max_side=ss.detect_size)
                ss.processor = VideoProcessor(tracker, MakeupEngine())
        except Exception as exc:  # noqa: BLE001
            ss.tracker_error = str(exc)
    if ss.processor is not None:
        mc, beta = STABILITY[ss.stability]
        ss.processor.tracker.set_smoothing(True, mc, beta)
        ss.processor.tracker.max_side = int(ss.detect_size)
    return ss.processor


# =========================================================================== callbacks (config)
def _sync_widget_state() -> None:
    """Aligne les widgets (sliders, toggles) sur la config après un look / random / clear."""
    ss = st.session_state
    for e in EFFECTS:
        ss[f"int_{e}"] = int(round(ss.config.settings[e].intensity * 100))
        for k, v in ss.config.settings[e].extra.items():
            ss[f"x_{e}_{k}"] = bool(v)


def cb_select_color(effect: str, hex_color: str) -> None:
    s = st.session_state.config.settings[effect]
    s.color, s.enabled = hex_color, True
    st.session_state.flash = f"{CATEGORY_ICONS[effect]} {CATEGORY_LABELS[effect]} appliqué"


def cb_toggle_effect(effect: str) -> None:
    s = st.session_state.config.settings[effect]
    s.enabled = not s.enabled


def cb_intensity(effect: str) -> None:
    s = st.session_state.config.settings[effect]
    s.intensity = st.session_state[f"int_{effect}"] / 100.0
    s.enabled = True


def cb_extra(effect: str, key: str) -> None:
    st.session_state.config.settings[effect].extra[key] = bool(st.session_state[f"x_{effect}_{key}"])


def cb_clear_all() -> None:
    st.session_state.config.clear()
    st.session_state.flash = "🧼 Maquillage retiré"


def cb_random() -> None:
    st.session_state.config = random_look()
    _sync_widget_state()
    st.session_state.flash = "🎲 Look aléatoire appliqué"


def cb_random_go() -> None:
    cb_random()
    st.session_state.go_studio = True


def cb_apply_look(name: str, go: bool = False) -> None:
    st.session_state.config = look_to_config(COMPLETE_LOOKS[name])
    _sync_widget_state()
    st.session_state.flash = f"✨ {name} appliqué"
    st.session_state.go_studio = go


def cb_apply_saved(look_id: str, name: str, go: bool = True) -> None:
    st.session_state.config = st.session_state.store.load(look_id)
    _sync_widget_state()
    st.session_state.flash = f"💖 « {name} » appliqué"
    st.session_state.go_studio = go


def cb_save_look() -> None:
    ss = st.session_state
    name = (ss.get("save_name") or "").strip() or f"Look {time.strftime('%d/%m %H:%M')}"
    thumb = None
    if ss.last_out is not None:
        small, _ = resize_max_side(ss.last_out, 360)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        thumb = buf.tobytes() if ok else None
    ss.store.save(name, ss.config, thumb)
    ss.flash = f"💾 « {name} » enregistré dans My Looks"
    ss.save_name = ""


# =========================================================================== callbacks (source / capture)
def stop_source() -> None:
    ss = st.session_state
    if ss.source is not None:
        ss.source.release()
    ss.source, ss.camera_on = None, False


def _resolve_video_path() -> str:
    ss = st.session_state
    up = ss.get("video_upload")
    if up is not None:
        dest = EXPORTS_DIR / "uploads"
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / Path(up.name).name
        path.write_bytes(up.getbuffer())
        return str(path)
    return ss.video_path.strip().strip('"')


def cb_toggle_camera() -> None:
    ss = st.session_state
    if ss.camera_on:
        stop_source()
        return
    ss.source_error = None
    try:
        src = WebcamSource(int(ss.cam_index)) if ss.source_kind == "Webcam" else VideoFileSource(_resolve_video_path())
    except CameraError as exc:
        ss.source_error = str(exc)
        return
    if ss.processor is not None:
        ss.processor.reset_tracking()
        ss.processor.reset_stats()
    ss.source, ss.camera_on = src, True
    ss.mirror = ss.source_kind == "Webcam" if "mirror_user_set" not in ss else ss.mirror


def cb_source_changed() -> None:
    stop_source()


def cb_capture() -> None:
    ss = st.session_state
    if ss.last_out is None:
        ss.flash = "📷 Démarrez d'abord la caméra pour capturer une photo"
        return
    path = CAPTURES_DIR / f"capture_{timestamp_str()}.png"
    cv2.imwrite(str(path), ss.last_out)
    ss.last_capture = str(path)
    ss.flash = "📸 Photo enregistrée dans captures/"


def cb_mirror() -> None:
    st.session_state.mirror_user_set = True


# =========================================================================== rendu : palettes & collection
def swatches(effect: str, columns: int = 5) -> None:
    ss = st.session_state
    s = ss.config.settings[effect]
    css = []
    cols = st.columns(columns)
    for i, (name, hx) in enumerate(PALETTES[effect]):
        key = f"sw_{effect}_{i}"
        selected = s.enabled and s.color == hx
        bg = AUTO_SWATCH if hx == "auto" else hx
        rule = f"background:{bg} !important;"
        if selected:
            rule += "box-shadow:0 0 0 3px #fff,0 0 0 6px #9E3558 !important;animation:sparkle .9s ease-out;"
        css.append(f".st-key-{key} button{{{rule}}}")
        with cols[i % columns]:
            st.button("✓" if selected else " ", key=key, help=name, on_click=cb_select_color, args=(effect, hx),
                      **_BTN_STRETCH)
    st.markdown("<style>" + "".join(css) + "</style>", unsafe_allow_html=True)


def color_name(effect: str) -> str:
    s = st.session_state.config.settings[effect]
    for n, h in PALETTES[effect]:
        if h == s.color:
            return n
    return s.color


def makeup_collection() -> None:
    """Panneau « Makeup Collection » : catégories, palettes, intensité, options."""
    ss = st.session_state
    st.markdown('<div class="panel-title">Makeup Collection</div><div class="panel-sub">Touchez une teinte : '
                'elle est appliquée immédiatement sur votre visage.</div>', unsafe_allow_html=True)
    cat = st.pills("Catégorie", list(EFFECTS), selection_mode="single", key="category",
                   format_func=lambda e: f"{CATEGORY_ICONS[e]} {CATEGORY_LABELS[e]}", label_visibility="collapsed")
    effect = cat or "lipstick"
    s = ss.config.settings[effect]

    top = st.columns([3, 2])
    top[0].markdown(f"**{CATEGORY_LABELS[effect]}** · {color_name(effect) if s.enabled else 'non appliqué'}")
    top[1].button("Retirer" if s.enabled else "Activer", key=f"tog_{effect}", on_click=cb_toggle_effect, args=(effect,),
                  **_BTN_STRETCH)
    swatches(effect)

    ss[f"int_{effect}"] = int(round(s.intensity * 100))  # source de vérité = config
    st.slider("Intensité", 0, 100, key=f"int_{effect}", on_change=cb_intensity, args=(effect,), format="%d%%")

    if effect == "lipstick":
        ss[f"x_lipstick_gloss"] = bool(s.extra.get("gloss", False))
        st.toggle("Finition brillante", key="x_lipstick_gloss", on_change=cb_extra, args=("lipstick", "gloss"))
    elif effect == "eyeliner":
        ss["x_eyeliner_wing"] = bool(s.extra.get("wing", True))
        ss["x_eyeliner_lower"] = bool(s.extra.get("lower", False))
        st.toggle("Trait relevé (wing)", key="x_eyeliner_wing", on_change=cb_extra, args=("eyeliner", "wing"))
        st.toggle("Ligne basse", key="x_eyeliner_lower", on_change=cb_extra, args=("eyeliner", "lower"))
    elif effect == "foundation":
        st.caption("Lissage léger du teint ; « Teint naturel » conserve votre couleur de peau.")
    elif effect == "mascara":
        st.caption("Cils dessinés d'après la ligne des paupières (voir limites dans le README).")


def progress_block() -> None:
    cfg = st.session_state.config
    n = cfg.active_count()
    pct = int(100 * n / len(EFFECTS))
    badges = "".join(
        f'<span class="badge {"on" if e in cfg.active() else ""}">{CATEGORY_ICONS[e]} {CATEGORY_LABELS[e]}</span>' for e in EFFECTS)
    st.markdown(f'<div class="progress-label">Progression du maquillage · <b>{n} / {len(EFFECTS)}</b> produits</div>'
                f'<div class="progress"><div class="bar" style="width:{pct}%"></div></div>'
                f'<div class="badges" style="margin-top:8px">{badges}</div>', unsafe_allow_html=True)


def game_buttons() -> None:
    c1, c2 = st.columns(2)
    c1.button("🎲 Random Look", on_click=cb_random, key="btn_random", **_BTN_STRETCH)
    c2.button("🧼 Clear All", on_click=cb_clear_all, key="btn_clear", **_BTN_STRETCH)
    with st.popover("💾 Save My Look", **_POP_STRETCH):
        st.text_input("Nom du look", key="save_name", placeholder="Ex : Soirée d'été")
        st.button("Enregistrer", type="primary", on_click=cb_save_look, key="btn_save", **_BTN_STRETCH)
        if st.session_state.config.active_count() == 0:
            st.caption("Aucun produit appliqué pour l'instant.")


def chips_html(config_dict: dict) -> str:
    chips = []
    for e in EFFECTS:
        v = config_dict.get(e)
        if v and v.get("enabled", True) and v.get("color"):
            col = v["color"]
            bg = AUTO_SWATCH if col == "auto" else col
            chips.append(f'<span class="chip" style="background:{bg}" title="{CATEGORY_LABELS[e]}"></span>')
    return '<div class="chips">' + "".join(chips) + "</div>"


def look_chips(look: dict) -> str:
    return chips_html({e: {"enabled": True, **spec} for e, spec in look["effects"].items()})


# =========================================================================== affichage vidéo
def show_frame(placeholder, frame_bgr: np.ndarray, max_w: int = 960) -> None:
    img, _ = resize_max_side(frame_bgr, max_w)
    placeholder.image(bgr_to_rgb(img), channels="RGB", output_format="JPEG", **_IMG_STRETCH)


def status_html(res) -> str:
    if res is None:
        return '<span class="pill idle"><i class="dot"></i>Caméra arrêtée</span>'
    if res.face_detected:
        return '<span class="pill ok"><i class="dot"></i>Face Detected</span>'
    if res.face_held:
        return '<span class="pill ok"><i class="dot"></i>Tracking…</span>'
    return '<span class="pill warn"><i class="dot"></i>Aucun visage détecté</span>'


def stats_html(proc: VideoProcessor, res) -> str:
    st_ = proc.stats()
    pose = ""
    if res is not None and res.info is not None and res.info.pose is not None:
        p, y, r = res.info.pose
        pose = f'<div class="stat">pose <b>{y:+.0f}° yaw · {p:+.0f}° pitch · {r:+.0f}° roll</b></div>'
    return ('<div class="stat-row">'
            f'<div class="stat">FPS <b>{st_["fps"]}</b></div>'
            f'<div class="stat">latence <b>{st_["total_ms"]} ms</b></div>'
            f'<div class="stat">tracking <b>{st_["tracking_ms"]} ms</b></div>'
            f'<div class="stat">maquillage <b>{st_["makeup_ms"]} ms</b></div>'
            f'<div class="stat">détection <b>{st_["detection_rate"] * 100:.0f}%</b></div>'
            f'{pose}</div>')


def stream_loop(video_ph, status_ph, stats_ph) -> None:
    """Boucle de traitement temps réel. Un changement de widget relance le script : la boucle repart
    aussitôt avec la nouvelle configuration (la source reste ouverte dans session_state)."""
    ss = st.session_state
    proc, src = ss.processor, ss.source
    period = 1.0 / max(1.0, src.fps) if src.kind == "video" and ss.realtime_video else 0.0
    t_next = time.perf_counter()
    n = 0
    while ss.camera_on and ss.source is not None:
        ok, frame, ts = src.read()
        if not ok:
            if src.kind == "video" and ss.loop_video:
                src.rewind()
                proc.reset_tracking()
                continue
            stop_source()
            ss.flash = "🎬 Fin de la vidéo" if src.kind == "video" else "⚠️ Flux caméra interrompu"
            st.rerun()
            return
        res = proc.process_frame(frame, ts, ss.config, mirror=ss.mirror, with_pose=ss.show_pose)
        ss.last_raw, ss.last_out = res.raw, res.output
        show_frame(video_ph, compose_before_after(res.raw, res.output, BA_MODES[ss.ba_label], ss.split_pos))
        if n % 5 == 0:
            status_ph.markdown(status_html(res), unsafe_allow_html=True)
            stats_ph.markdown(stats_html(proc, res), unsafe_allow_html=True)
        n += 1
        if period:
            t_next += period
            delay = t_next - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                t_next = time.perf_counter()
