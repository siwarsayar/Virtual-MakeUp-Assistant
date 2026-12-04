"""Évalue l'application sur une vidéo (sans modifier le code, sans ré-entraînement).

    python scripts/evaluate_video.py ma_video.mp4 --look "Soft Glam"
    python scripts/evaluate_video.py ma_video.mp4 --look "Bold Makeup" --max-frames 300

Produit exports/<nom>_makeup.mp4 (vidéo maquillée) et exports/<nom>_report.json (FPS, latences,
taux de détection, stabilité) : matériel direct pour l'analyse de performance / robustesse du rapport.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.face_landmarks import LandmarkTracker  # noqa: E402
from src.looks import COMPLETE_LOOKS, look_to_config  # noqa: E402
from src.utils import EXPORTS_DIR  # noqa: E402
from src.video_processor import process_video_file, save_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--look", default="Soft Glam", choices=list(COMPLETE_LOOKS))
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--detect-size", type=int, default=480, help="plus grand côté de l'image envoyée à MediaPipe")
    ap.add_argument("--no-smoothing", action="store_true", help="désactive le filtre One-Euro (comparaison)")
    ap.add_argument("--mirror", action="store_true")
    a = ap.parse_args()

    tracker = LandmarkTracker(max_side=a.detect_size, smoothing=not a.no_smoothing)
    cfg = look_to_config(COMPLETE_LOOKS[a.look])
    last = [-1]

    def progress(p):
        pct = int(p * 100)
        if pct != last[0] and pct % 10 == 0:
            print(f"  {pct}%")
            last[0] = pct

    rep = process_video_file(a.video, cfg, tracker, max_frames=a.max_frames, progress_cb=progress, mirror=a.mirror)
    out = EXPORTS_DIR / f"{Path(a.video).stem}_report.json"
    save_report(rep, out)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print("Rapport :", out)


if __name__ == "__main__":
    main()
