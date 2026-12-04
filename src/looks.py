"""Palettes de couleurs, looks prédéfinis, look aléatoire et sauvegarde des looks (JSON)."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

from .makeup_engine import EFFECTS, MakeupConfig
from .utils import SAVED_LOOKS_DIR, ensure_dirs, slugify

CATEGORY_LABELS = {
    "foundation": "Foundation",
    "blush": "Blush",
    "lipstick": "Lipstick",
    "eyeshadow": "Eyeshadow",
    "eyeliner": "Eyeliner",
    "eyebrows": "Eyebrows",
    "mascara": "Mascara",
}
CATEGORY_ICONS = {
    "foundation": "✨", "blush": "🌸", "lipstick": "💄", "eyeshadow": "🎨",
    "eyeliner": "🖋️", "eyebrows": "〰️", "mascara": "👁️",
}

# (nom, hex). « auto » = teinte de peau mesurée sur le visage (lissage sans changer le teint).
PALETTES: dict[str, list[tuple[str, str]]] = {
    "foundation": [
        ("Teint naturel (auto)", "auto"), ("Porcelaine", "#F6DFD0"), ("Ivoire", "#EFCFB6"), ("Beige clair", "#E5BE9F"),
        ("Sable", "#D8A982"), ("Miel", "#C58F66"), ("Caramel", "#AB7650"), ("Noisette", "#8F5C3B"), ("Cacao", "#6B4128"),
    ],
    "blush": [
        ("Rose poudré", "#E8A0A8"), ("Pêche", "#F4A988"), ("Corail", "#F08A7A"), ("Rose vif", "#E0607E"),
        ("Mauve", "#C27C9A"), ("Terracotta", "#C8765E"), ("Rose thé", "#D98B94"), ("Bois de rose", "#B86B77"),
    ],
    "lipstick": [
        ("Nude rosé", "#C98B87"), ("Rose poudré", "#D98C9C"), ("Corail", "#E5705F"), ("Rouge classique", "#C41E3A"),
        ("Bordeaux", "#7B1E3A"), ("Framboise", "#B5174F"), ("Mauve", "#A5657F"), ("Brun nude", "#A06A5A"),
        ("Fuchsia", "#D1317A"), ("Prune", "#5E2750"),
    ],
    "eyeshadow": [
        ("Champagne", "#E8CFA6"), ("Bronze", "#B07A4A"), ("Rose gold", "#D7978A"), ("Taupe", "#8E7B72"),
        ("Prune", "#6D3B5E"), ("Bleu nuit", "#2F3E66"), ("Olive", "#6B7340"), ("Cuivre", "#B7623A"),
        ("Lilas", "#A58BC4"), ("Noir fumé", "#2B2B2E"),
    ],
    "eyeliner": [
        ("Noir", "#121212"), ("Brun", "#3B2418"), ("Bleu nuit", "#1B2A4E"), ("Prune", "#3E1F3F"),
        ("Vert forêt", "#1F3D2E"), ("Bordeaux", "#4A1424"),
    ],
    "eyebrows": [
        ("Noir", "#1E1A18"), ("Brun foncé", "#3A2A20"), ("Châtain", "#5A3E2B"), ("Brun clair", "#7A5638"),
        ("Blond cendré", "#A58B6C"), ("Auburn", "#6E3B28"), ("Gris", "#6F6F6F"),
    ],
    "mascara": [
        ("Noir", "#0E0E10"), ("Brun", "#2E1B12"), ("Bleu nuit", "#14213D"), ("Violet", "#2E1442"),
    ],
}

DEFAULT_INTENSITY = {"foundation": 0.5, "blush": 0.5, "lipstick": 0.7, "eyeshadow": 0.55,
                     "eyeliner": 0.8, "eyebrows": 0.5, "mascara": 0.8}


def _c(name: str, cat: str) -> str:
    for n, h in PALETTES[cat]:
        if n == name:
            return h
    raise KeyError(f"{name} absent de la palette {cat}")


def _fx(cat, name, intensity, **extra):
    return {"color": _c(name, cat), "intensity": intensity, **extra}


COMPLETE_LOOKS: dict[str, dict] = {
    "Natural Look": {
        "description": "Un teint frais et lumineux, à peine maquillé.",
        "icon": "🌿",
        "effects": {
            "foundation": _fx("foundation", "Teint naturel (auto)", 0.45),
            "blush": _fx("blush", "Pêche", 0.35),
            "lipstick": _fx("lipstick", "Nude rosé", 0.40),
            "eyeshadow": _fx("eyeshadow", "Champagne", 0.30),
            "eyebrows": _fx("eyebrows", "Châtain", 0.40),
            "mascara": _fx("mascara", "Brun", 0.50),
        },
    },
    "Soft Glam": {
        "description": "Rose gold et lèvres brillantes : le glamour en douceur.",
        "icon": "🌷",
        "effects": {
            "foundation": _fx("foundation", "Teint naturel (auto)", 0.55),
            "blush": _fx("blush", "Rose poudré", 0.55),
            "lipstick": _fx("lipstick", "Rose poudré", 0.65, gloss=True),
            "eyeshadow": _fx("eyeshadow", "Rose gold", 0.55),
            "eyeliner": _fx("eyeliner", "Brun", 0.60, wing=False),
            "eyebrows": _fx("eyebrows", "Brun foncé", 0.50),
            "mascara": _fx("mascara", "Noir", 0.70),
        },
    },
    "Evening Glam": {
        "description": "Smoky intense, bordeaux et regard graphique pour la soirée.",
        "icon": "🌙",
        "effects": {
            "foundation": _fx("foundation", "Teint naturel (auto)", 0.60),
            "blush": _fx("blush", "Mauve", 0.45),
            "lipstick": _fx("lipstick", "Bordeaux", 0.85),
            "eyeshadow": _fx("eyeshadow", "Noir fumé", 0.75),
            "eyeliner": _fx("eyeliner", "Noir", 0.90, wing=True),
            "eyebrows": _fx("eyebrows", "Noir", 0.60),
            "mascara": _fx("mascara", "Noir", 0.95),
        },
    },
    "Romantic Look": {
        "description": "Lilas, rose thé et lèvres framboise.",
        "icon": "💗",
        "effects": {
            "foundation": _fx("foundation", "Teint naturel (auto)", 0.45),
            "blush": _fx("blush", "Rose thé", 0.60),
            "lipstick": _fx("lipstick", "Framboise", 0.60, gloss=True),
            "eyeshadow": _fx("eyeshadow", "Lilas", 0.50),
            "eyeliner": _fx("eyeliner", "Prune", 0.50, wing=False),
            "eyebrows": _fx("eyebrows", "Brun clair", 0.45),
            "mascara": _fx("mascara", "Brun", 0.70),
        },
    },
    "Nude Makeup": {
        "description": "Tons terre et taupe, effet « no makeup makeup ».",
        "icon": "🤍",
        "effects": {
            "foundation": _fx("foundation", "Teint naturel (auto)", 0.40),
            "blush": _fx("blush", "Rose thé", 0.25),
            "lipstick": _fx("lipstick", "Brun nude", 0.50),
            "eyeshadow": _fx("eyeshadow", "Taupe", 0.35),
            "eyebrows": _fx("eyebrows", "Brun clair", 0.35),
            "mascara": _fx("mascara", "Brun", 0.40),
        },
    },
    "Bold Makeup": {
        "description": "Rouge franc, cuivre et eye-liner graphique.",
        "icon": "🔥",
        "effects": {
            "foundation": _fx("foundation", "Teint naturel (auto)", 0.55),
            "blush": _fx("blush", "Corail", 0.50),
            "lipstick": _fx("lipstick", "Rouge classique", 0.95),
            "eyeshadow": _fx("eyeshadow", "Cuivre", 0.70),
            "eyeliner": _fx("eyeliner", "Noir", 1.00, wing=True, lower=True),
            "eyebrows": _fx("eyebrows", "Noir", 0.70),
            "mascara": _fx("mascara", "Noir", 1.00),
        },
    },
}


def look_to_config(look: dict) -> MakeupConfig:
    """Construit une MakeupConfig depuis un look (dict {effects:{...}})."""
    cfg = MakeupConfig()
    for name, spec in look["effects"].items():
        s = cfg.settings[name]
        s.enabled = True
        s.color = spec["color"]
        s.intensity = float(spec["intensity"])
        s.extra.update({k: v for k, v in spec.items() if k not in ("color", "intensity")})
    return cfg


def random_look(rng: random.Random | None = None) -> MakeupConfig:
    """Look aléatoire : lèvres + yeux toujours présents, le reste tiré au sort."""
    rng = rng or random.Random()
    cfg = MakeupConfig()
    always = {"lipstick", "eyeshadow"}
    for cat in EFFECTS:
        if cat not in always and rng.random() < 0.35:
            continue
        s = cfg.settings[cat]
        s.enabled = True
        s.color = rng.choice(PALETTES[cat])[1]
        lo, hi = (0.3, 0.9) if cat not in ("foundation",) else (0.3, 0.7)
        s.intensity = round(rng.uniform(lo, hi), 2)
        if cat == "lipstick":
            s.extra["gloss"] = rng.random() < 0.4
        if cat == "eyeliner":
            s.extra["wing"] = rng.random() < 0.6
    return cfg


# =========================================================================== sauvegarde
class LookStore:
    """Un look = un fichier JSON (+ miniature .jpg optionnelle) dans saved_looks/."""

    def __init__(self, folder: Path | str | None = None):
        self.folder = Path(folder) if folder else SAVED_LOOKS_DIR
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, look_id: str) -> Path:
        return self.folder / f"{look_id}.json"

    def save(self, name: str, config: MakeupConfig, thumbnail_jpg: bytes | None = None, favorite: bool = False) -> str:
        name = name.strip() or "Mon look"
        look_id = f"{slugify(name)}_{int(time.time() * 1000)}"
        data = {"id": look_id, "name": name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "favorite": favorite, "config": config.to_dict()}
        self._path(look_id).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        if thumbnail_jpg:
            (self.folder / f"{look_id}.jpg").write_bytes(thumbnail_jpg)
        return look_id

    def list(self, favorites_only: bool = False) -> list[dict]:
        items = []
        for p in sorted(self.folder.glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                d["thumbnail"] = str(p.with_suffix(".jpg")) if p.with_suffix(".jpg").exists() else None
                if not favorites_only or d.get("favorite"):
                    items.append(d)
            except (json.JSONDecodeError, OSError):
                continue  # fichier corrompu : ignoré
        return items

    def load(self, look_id: str) -> MakeupConfig:
        d = json.loads(self._path(look_id).read_text(encoding="utf-8"))
        return MakeupConfig.from_dict(d["config"])

    def set_favorite(self, look_id: str, value: bool) -> None:
        p = self._path(look_id)
        d = json.loads(p.read_text(encoding="utf-8"))
        d["favorite"] = bool(value)
        p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")

    def delete(self, look_id: str) -> None:
        for ext in (".json", ".jpg"):
            f = self.folder / f"{look_id}{ext}"
            if f.exists():
                f.unlink()


ensure_dirs()
