"""Complete Looks : six maquillages prédéfinis (combinaisons réelles de filtres et de couleurs)."""
import streamlit as st

from src import ui_components as ui
from src.looks import COMPLETE_LOOKS, CATEGORY_LABELS

ui.setup_page("Complete Looks", "✨")

st.markdown('<div class="hero"><div class="eyebrow">Complete Looks</div><h1>Un look, un clic</h1>'
            '<p>Chaque look applique une vraie combinaison de produits : teint, joues, lèvres, paupières, '
            'eye-liner, sourcils et mascara. Ajustez-le ensuite dans le Studio.</p></div>', unsafe_allow_html=True)
st.write("")

cols = st.columns(3, gap="large")
for i, (name, look) in enumerate(COMPLETE_LOOKS.items()):
    with cols[i % 3]:
        products = " · ".join(CATEGORY_LABELS[e] for e in look["effects"])
        st.markdown(f'<div class="card"><div class="icon">{look["icon"]}</div><h4>{name}</h4>'
                    f'<p>{look["description"]}</p>{ui.look_chips(look)}'
                    f'<p style="font-size:.74rem;margin-top:.5rem">{products}</p></div>', unsafe_allow_html=True)
        st.button("Essayer ce look", key=f"look_{i}", type="primary", on_click=ui.cb_apply_look, args=(name, True),
                  **ui._BTN_STRETCH)
        st.write("")

st.markdown("---")
c1, c2 = st.columns(2)
c1.button("🎲 Surprenez-moi (Random Look)", key="rand_page", on_click=ui.cb_random_go, **ui._BTN_STRETCH)
c2.page_link("pages/1_Makeup_Studio.py", label="Ouvrir le Makeup Studio →")

if st.session_state.go_studio:
    st.session_state.go_studio = False
    st.switch_page("pages/1_Makeup_Studio.py")
