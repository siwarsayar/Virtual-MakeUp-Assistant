"""Test « smoke » de l'interface avec un FAUX module streamlit.

Exécute réellement app.py, les 3 pages et la boucle temps réel (source simulée) pour détecter
NameError / AttributeError / erreurs de flux. Ce n'est PAS un test du rendu navigateur : le rendu
réel de Streamlit doit être vérifié en lançant `streamlit run app.py`.
"""
import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


class SessionState(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        self[k] = v


class RerunSignal(Exception):
    pass


class StopSignal(Exception):
    pass


def build_fake_streamlit():
    st = MagicMock(name="streamlit")
    st.session_state = SessionState()
    ss = st.session_state

    def columns(spec, **kw):
        n = spec if isinstance(spec, int) else len(spec)
        return [MagicMock() for _ in range(n)]

    st.columns.side_effect = columns
    st.pills.side_effect = lambda *a, key=None, **k: ss.get(key, "lipstick")
    for name in ("toggle", "checkbox"):
        getattr(st, name).side_effect = lambda *a, key=None, **k: bool(ss.get(key, False))
    st.radio.side_effect = lambda *a, key=None, **k: ss.get(key)
    st.select_slider.side_effect = lambda *a, key=None, **k: ss.get(key)
    st.button.return_value = False
    st.rerun.side_effect = RerunSignal
    st.stop.side_effect = StopSignal
    st.empty.side_effect = lambda: MagicMock()
    return st


@pytest.fixture()
def fake_st(tmp_path, monkeypatch):
    st = build_fake_streamlit()
    monkeypatch.setitem(sys.modules, "streamlit", st)
    for m in [m for m in sys.modules if m.startswith("src.ui_components")]:
        del sys.modules[m]
    import src.looks as looks
    monkeypatch.setattr(looks, "SAVED_LOOKS_DIR", tmp_path)
    return st


class FakeSource:
    kind = "video"
    fps = 30.0

    def __init__(self, n):
        from tests.synthetic_face import make_face
        self.frames = [make_face(640, 480, scale=240)[0] for _ in range(3)]
        self.n, self.i, self.released = n, 0, False

    def read(self):
        if self.i >= self.n:
            return False, None, 0.0
        self.i += 1
        return True, self.frames[self.i % 3].copy(), self.i / 30

    def rewind(self):
        self.i = 0

    def release(self):
        self.released = True


def _inject_processor(st):
    from src.face_landmarks import LandmarkTracker
    from src.makeup_engine import MakeupEngine
    from src.video_processor import VideoProcessor
    from tests.test_tracking_and_video import FakeBackend
    st.session_state.processor = VideoProcessor(LandmarkTracker(backend=FakeBackend(10_000)), MakeupEngine(animate=False))


def run_page(rel):
    try:
        runpy.run_path(str(ROOT / rel), run_name="__main__")
    except (RerunSignal, StopSignal):
        pass


def test_home_page(fake_st):
    run_page("app.py")
    assert fake_st.set_page_config.called


def test_studio_idle_then_stream_loop_then_capture(fake_st, tmp_path, monkeypatch):
    import src.ui_components as ui
    monkeypatch.setattr(ui, "CAPTURES_DIR", tmp_path)
    ui.init_state()
    _inject_processor(fake_st)
    ss = fake_st.session_state

    run_page("pages/1_Makeup_Studio.py")          # caméra arrêtée : placeholder
    assert ss.camera_on is False

    # un clic sur une pastille de couleur puis un look complet
    ui.cb_select_color("lipstick", "#C41E3A")
    assert ss.config.settings["lipstick"].enabled and ss.config.settings["lipstick"].color == "#C41E3A"
    ui.cb_apply_look("Bold Makeup")
    assert ss.config.active_count() == 7 and ss["int_lipstick"] == 95

    # boucle temps réel : 12 frames simulées puis fin de vidéo -> arrêt propre
    src = FakeSource(12)
    ss.source, ss.camera_on, ss.loop_video = src, True, False
    run_page("pages/1_Makeup_Studio.py")
    assert ss.camera_on is False and src.released
    assert ss.last_out is not None and ss.last_out.shape == (480, 640, 3)
    assert not np.array_equal(ss.last_out, ss.last_raw)       # le maquillage est bien appliqué
    assert ss.processor.stats()["frames"] == 12

    ui.cb_capture()
    assert ss.last_capture and Path(ss.last_capture).exists()


def test_before_after_modes_in_loop(fake_st):
    import src.ui_components as ui
    ui.init_state()
    _inject_processor(fake_st)
    ss = fake_st.session_state
    ui.cb_apply_look("Soft Glam")
    for label in ui.BA_MODES:
        ss.ba_label = label
        ss.source, ss.camera_on, ss.loop_video = FakeSource(3), True, False
        run_page("pages/1_Makeup_Studio.py")
        assert ss.camera_on is False


def test_looks_pages_save_apply_favorite(fake_st, tmp_path):
    import src.ui_components as ui
    ui.init_state()
    ss = fake_st.session_state
    ss.store = __import__("src.looks", fromlist=["LookStore"]).LookStore(tmp_path)
    run_page("pages/2_Complete_Looks.py")
    ui.cb_apply_look("Natural Look", go=True)
    assert ss.go_studio is True
    ss.save_name = "Mon test"
    ui.cb_save_look()
    items = ss.store.list()
    assert len(items) == 1 and items[0]["name"] == "Mon test"
    ss.store.set_favorite(items[0]["id"], True)
    ui.cb_clear_all()
    assert ss.config.active_count() == 0
    ui.cb_apply_saved(items[0]["id"], "Mon test")
    assert ss.config.active_count() == 6                       # Natural Look = 6 produits
    run_page("pages/3_My_Looks.py")


def test_source_error_is_reported_not_raised(fake_st):
    import src.ui_components as ui
    ui.init_state()
    ss = fake_st.session_state
    ss.source_kind, ss.video_path = "Vidéo locale", "/chemin/inexistant.mp4"
    ui.cb_toggle_camera()
    assert ss.camera_on is False and "introuvable" in ss.source_error
