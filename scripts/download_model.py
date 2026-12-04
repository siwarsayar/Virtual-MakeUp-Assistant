"""Pré-télécharge le modèle MediaPipe FaceLandmarker (utile avant une démo hors ligne).

    python scripts/download_model.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.face_landmarks import ensure_model  # noqa: E402

if __name__ == "__main__":
    print("Modèle disponible :", ensure_model())
