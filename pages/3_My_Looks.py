"""My Looks : looks sauvegardés, favoris, galerie des photos capturées."""
from pathlib import Path

import streamlit as st

from src import ui_components as ui
from src.utils import CAPTURES_DIR

ui.setup_page("My Looks", "💖")
ss = st.session_state
store = ss.store


def _toggle_fav(look_id: str, value: bool) -> None:
    store.set_favorite(look_id, value)


def _delete(look_id: str, name: str) -> None:
    store.delete(look_id)
    ss.flash = f"🗑️ « {name} » supprimé"


st.markdown('<div class="hero"><div class="eyebrow">My Looks</div><h1>Votre collection</h1>'
            '<p>Retrouvez vos looks enregistrés, vos favoris et les photos capturées dans le Studio.</p></div>',
            unsafe_allow_html=True)
st.write("")

only_fav = st.toggle("Afficher uniquement mes favoris ⭐", key="only_fav")
looks = store.list(favorites_only=only_fav)

if not looks:
    st.markdown('<div class="card"><h4>Aucun look pour l\'instant</h4><p>Composez un maquillage dans le Studio puis '
                'utilisez <b>Save My Look</b>.</p></div>', unsafe_allow_html=True)
    st.page_link("pages/1_Makeup_Studio.py", label="Aller au Makeup Studio →")
else:
    cols = st.columns(3, gap="large")
    for i, look in enumerate(looks):
        with cols[i % 3]:
            fav = bool(look.get("favorite"))
            st.markdown(f'<div class="card"><h4>{"⭐ " if fav else ""}{look["name"]}</h4>'
                        f'<p>{look["created"]}</p>{ui.chips_html(look["config"])}</div>', unsafe_allow_html=True)
            if look.get("thumbnail") and Path(look["thumbnail"]).exists():
                st.image(look["thumbnail"], **ui._IMG_STRETCH)
            b1, b2, b3 = st.columns([3, 1, 1])
            b1.button("Appliquer", key=f"ap_{look['id']}", type="primary", on_click=ui.cb_apply_saved,
                      args=(look["id"], look["name"]), **ui._BTN_STRETCH)
            b2.button("☆" if not fav else "★", key=f"fav_{look['id']}", on_click=_toggle_fav,
                      args=(look["id"], not fav), help="Favori", **ui._BTN_STRETCH)
            b3.button("🗑", key=f"del_{look['id']}", on_click=_delete, args=(look["id"], look["name"]),
                      help="Supprimer", **ui._BTN_STRETCH)
            st.write("")

st.markdown("---")
st.markdown("### Photos capturées")
photos = sorted(CAPTURES_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
if not photos:
    st.caption("Aucune photo : utilisez « Capture Photo » dans le Studio.")
else:
    gcols = st.columns(4)
    for i, p in enumerate(photos[:24]):
        with gcols[i % 4]:
            st.image(str(p), **ui._IMG_STRETCH)
            st.download_button("Télécharger", p.read_bytes(), file_name=p.name, mime="image/png", key=f"dlp_{p.stem}",
                               **ui._BTN_STRETCH)

if ss.go_studio:
    ss.go_studio = False
    st.switch_page("pages/1_Makeup_Studio.py")
