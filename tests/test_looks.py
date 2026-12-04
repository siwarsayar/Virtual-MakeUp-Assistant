import json
import random
from src.looks import COMPLETE_LOOKS, PALETTES, LookStore, look_to_config, random_look
from src.makeup_engine import EFFECTS, MakeupConfig
from src.utils import hex_to_bgr


def test_palettes_valid():
    assert set(PALETTES) == set(EFFECTS)
    for cat, pal in PALETTES.items():
        assert len(pal) >= 4
        for name, hx in pal:
            assert hx == "auto" or hex_to_bgr(hx)


def test_six_complete_looks_with_real_settings():
    assert list(COMPLETE_LOOKS) == ["Natural Look", "Soft Glam", "Evening Glam", "Romantic Look", "Nude Makeup", "Bold Makeup"]
    for name, look in COMPLETE_LOOKS.items():
        cfg = look_to_config(look)
        assert cfg.active_count() >= 5, name
        for e in cfg.active():
            assert 0 < cfg.settings[e].intensity <= 1


def test_random_look_is_valid_and_varied():
    cfgs = [random_look(random.Random(i)) for i in range(30)]
    assert all("lipstick" in c.active() and "eyeshadow" in c.active() for c in cfgs)
    assert len({json.dumps(c.to_dict(), sort_keys=True) for c in cfgs}) > 10
    for c in cfgs:
        for e in c.active():
            assert 0 <= c.settings[e].intensity <= 1


def test_store_save_list_load_favorite_delete(tmp_path):
    store = LookStore(tmp_path)
    cfg = look_to_config(COMPLETE_LOOKS["Evening Glam"])
    lid = store.save("Soirée d'été", cfg, thumbnail_jpg=b"\xff\xd8fake")
    items = store.list()
    assert len(items) == 1 and items[0]["name"] == "Soirée d'été" and items[0]["thumbnail"]
    assert store.load(lid).to_dict() == cfg.to_dict()
    store.set_favorite(lid, True)
    assert len(store.list(favorites_only=True)) == 1
    store.set_favorite(lid, False)
    assert store.list(favorites_only=True) == []
    store.delete(lid)
    assert store.list() == []


def test_store_ignores_corrupted_files(tmp_path):
    store = LookStore(tmp_path)
    (tmp_path / "bad.json").write_text("{not json")
    store.save("ok", MakeupConfig())
    assert len(store.list()) == 1
