"""Virtual Makeup Studio : webcam / vidéo locale, maquillage en temps réel, Before/After, capture."""
import json
from pathlib import Path

import streamlit as st

from src import ui_components as ui
from src.utils import EXPORTS_DIR
from src.video_processor import process_video_file, save_report

ui.setup_page("Makeup Studio", "💄", keep_camera=True)
ss = st.session_state

st.markdown('<div class="hero" style="padding:1.2rem 1.8rem"><div class="eyebrow">Virtual Makeup Studio</div>'
            '<h1 style="font-size:2.1rem">Votre miroir magique</h1></div>', unsafe_allow_html=True)
st.write("")

proc = ui.get_processor()

# --------------------------------------------------------------------------- barre latérale : source & réglages
with st.sidebar:
    st.markdown("### Source vidéo")
    st.radio("Source", ["Webcam", "Vidéo locale"], key="source_kind", on_change=ui.cb_source_changed, horizontal=True,
             label_visibility="collapsed")
    if ss.source_kind == "Webcam":
        st.number_input("Index de la caméra", 0, 9, key="cam_index", on_change=ui.cb_source_changed)
    else:
        st.file_uploader("Charger une vidéo (mp4, mov, avi…)", type=["mp4", "mov", "avi", "mkv", "webm"],
                         key="video_upload", on_change=ui.cb_source_changed)
        st.text_input("…ou chemin local d'une vidéo", key="video_path", placeholder=r"C:\videos\test.mp4",
                      on_change=ui.cb_source_changed)
        st.checkbox("Lire en boucle", key="loop_video")
        st.checkbox("Vitesse réelle (sinon : le plus vite possible)", key="realtime_video")
    st.checkbox("Effet miroir", key="mirror", on_change=ui.cb_mirror)

    st.markdown("### Tracking")
    st.select_slider("Stabilité des points", options=list(ui.STABILITY), key="stability",
                     help="Réactive : suit les mouvements rapides au plus près. Très stable : supprime le tremblement.")
    st.select_slider("Résolution d'analyse (px)", options=[320, 480, 640], key="detect_size",
                     help="Plus petit = plus rapide ; plus grand = landmarks plus précis.")
    st.checkbox("Afficher l'estimation de pose de la tête", key="show_pose")
    if proc is not None:
        st.caption(f"Backend MediaPipe : {proc.tracker.backend_name}")

# --------------------------------------------------------------------------- erreurs bloquantes
if ss.tracker_error:
    st.error("Le moteur de tracking n'a pas pu démarrer.")
    st.code(ss.tracker_error)
    if st.button("Réessayer"):
        ss.tracker_error = None
        st.rerun()
    st.stop()
if ss.source_error:
    st.warning(ss.source_error)

# --------------------------------------------------------------------------- mise en page
col_video, col_panel = st.columns([5, 3], gap="large")

with col_video:
    status_ph = st.empty()
    video_ph = st.empty()
    stats_ph = st.empty()

    b1, b2, b3 = st.columns(3)
    b1.button("⏹ Stop Camera" if ss.camera_on else "▶ Start Camera", type="primary", on_click=ui.cb_toggle_camera,
              key="btn_cam", **ui._BTN_STRETCH)
    b2.button("📸 Capture Photo", on_click=ui.cb_capture, key="btn_capture", **ui._BTN_STRETCH)
    b3.button("↺ Reset Makeup", on_click=ui.cb_clear_all, key="btn_reset", **ui._BTN_STRETCH)

    st.radio("Before / After", list(ui.BA_MODES), key="ba_label", horizontal=True)
    if ui.BA_MODES[ss.ba_label] == "split":
        st.slider("Position du rideau", 0.05, 0.95, key="split_pos")

    if ss.last_capture and Path(ss.last_capture).exists():
        with st.expander("Dernière capture", expanded=False):
            st.image(ss.last_capture, **ui._IMG_STRETCH)
            st.download_button("Télécharger la photo", Path(ss.last_capture).read_bytes(),
                               file_name=Path(ss.last_capture).name, mime="image/png", key="dl_capture")

with col_panel:
    ui.makeup_collection()
    st.write("")
    ui.game_buttons()
    st.write("")
    ui.progress_block()
    st.page_link("pages/2_Complete_Looks.py", label="✨ Parcourir les Complete Looks")
    st.page_link("pages/3_My_Looks.py", label="💖 Mes looks & favoris")

# --------------------------------------------------------------------------- analyse vidéo (exigence du Sujet 6)
if ss.source_kind == "Vidéo locale":
    with col_video:
        with st.expander("📊 Analyse de performance sur la vidéo (export + rapport)"):
            st.caption("Traite la vidéo entière avec le look courant, sans modifier le code ni ré-entraîner, puis "
                       "produit une vidéo maquillée et un rapport (FPS, latence, taux de détection, stabilité).")
            if st.button("Traiter et exporter", key="btn_export", type="primary"):
                ui.stop_source()
                try:
                    path = ui._resolve_video_path()
                    bar = st.progress(0.0, text="Traitement en cours…")
                    rep = process_video_file(path, ss.config.copy(), proc.tracker, progress_cb=lambda p: bar.progress(p))
                    proc.tracker.reset()
                    bar.empty()
                    rep_path = EXPORTS_DIR / f"{Path(path).stem}_report.json"
                    save_report(rep, rep_path)
                    st.session_state["last_report"] = rep
                    st.session_state["last_report_path"] = str(rep_path)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Échec du traitement : {exc}")
            rep = st.session_state.get("last_report")
            if rep:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("FPS de traitement", rep["processing_fps"])
                m2.metric("Détection", f"{rep['detection_rate'] * 100:.1f}%")
                m3.metric("Latence moy.", f"{rep['latency_ms_mean']} ms")
                m4.metric("Latence p95", f"{rep['latency_ms_p95']} ms")
                st.json(rep, expanded=False)
                out = Path(rep["output"])
                if out.exists():
                    st.video(out.read_bytes())
                    st.download_button("Télécharger la vidéo maquillée", out.read_bytes(), file_name=out.name,
                                       mime="video/mp4", key="dl_video")
                st.download_button("Télécharger le rapport (JSON)", json.dumps(rep, ensure_ascii=False, indent=2),
                                   file_name="rapport_performance.json", mime="application/json", key="dl_report")

# --------------------------------------------------------------------------- affichage / boucle temps réel
if ss.camera_on and ss.source is not None:
    ui.stream_loop(video_ph, status_ph, stats_ph)
else:
    status_ph.markdown(ui.status_html(None), unsafe_allow_html=True)
    if ss.last_out is not None:
        ui.show_frame(video_ph, ss.last_out)
    else:
        video_ph.markdown('<div class="video-placeholder"><div class="big">💄</div>'
                          '<h3>Prête pour votre transformation ?</h3>'
                          '<p>Appuyez sur <b>Start Camera</b> pour allumer le miroir.<br>'
                          'Choisissez ensuite vos teintes dans la Makeup Collection.</p></div>', unsafe_allow_html=True)
    if proc is not None and proc.frames:
        stats_ph.markdown(ui.stats_html(proc, None), unsafe_allow_html=True)
