import numpy as np
from src import face_regions as R
from src.face_detection import analyze_face, estimate_head_pose
from tests.synthetic_face import make_face
import cv2


def test_all_indices_valid_and_unique_loops():
    for name in ("LIPS_OUTER", "LIPS_INNER", "FACE_OVAL"):
        idx = getattr(R, name)
        assert all(0 <= i < 468 for i in idx), name
        assert len(set(idx)) == len(idx), f"doublon dans {name}"
    for s in R.SIDES:
        for d in (R.EYE_LOOP, R.BROW_LOOP):
            assert len(set(d[s])) == len(d[s])
        assert len(R.EYE_UPPER[s]) == len(R.EYE_LOWER[s]) == 9


def test_polygons_have_area_on_synthetic_face():
    _, pts = make_face(draw=False)
    def area(idx):
        p = pts[idx].astype(np.float32)
        return abs(cv2.contourArea(p))
    assert area(R.LIPS_OUTER) > area(R.LIPS_INNER) > 0
    for s in R.SIDES:
        assert area(R.EYE_LOOP[s]) > 50
        assert area(R.BROW_LOOP[s]) > 50
    assert area(R.FACE_OVAL) > 1e4


def test_face_info_basic():
    _, pts = make_face(draw=False, roll_deg=10)
    info = analyze_face(pts, (480, 640))
    assert 350 < info.width < 420
    assert abs(info.roll_deg - 10) < 1.5
    assert info.cheek_visibility["right"] > 0.95 and info.cheek_visibility["left"] > 0.95
    assert info.eye_open["right"] > 0.1


def test_cheek_visibility_drops_when_head_turns():
    _, pts = make_face(draw=False)
    turned = pts.copy()
    turned[1, 0] += 140  # nez déplacé vers le côté image-droit : la joue image-droite se compresse
    info = analyze_face(turned, (480, 640))
    assert info.cheek_visibility["left"] < 0.2
    assert info.cheek_visibility["right"] > 0.9


def test_head_pose_recovers_synthetic_yaw():
    from src.face_detection import _MODEL_3D, _POSE_IDX
    h, w = 480, 640
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], np.float64)
    for yaw in (-30, 0, 20, 40):
        r, _ = cv2.Rodrigues(np.array([0, np.radians(yaw), 0], np.float64))
        proj, _ = cv2.projectPoints(_MODEL_3D, cv2.Rodrigues(r)[0], np.array([0, 0, 900.0]), cam, None)
        pts = np.zeros((468, 2), np.float32)
        pts[_POSE_IDX] = proj.reshape(-1, 2)
        pose = estimate_head_pose(pts, (h, w))
        assert pose is not None
        assert abs(abs(pose[1]) - abs(yaw)) < 3, (yaw, pose)
