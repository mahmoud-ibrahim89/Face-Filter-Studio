"""Creative AR face effects for Face Filter Studio (Person 7).

Input contract:
    frame: BGR image (NumPy array) supplied by the main application.
    face_data: dictionary returned by face_detection.detect_face(frame, landmarker).

The team's face_detection.py returns pixel-coordinate (x, y) tuples in
face_data['landmarks']. This module does not open a camera or create windows.
"""

import cv2
import numpy as np


# MediaPipe Face Mesh landmark indices used by the team's face detector.
FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454,
    323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132,
    93, 234, 127, 162, 21, 54, 103, 67, 109,
]
LEFT_EYE = [362, 385, 387, 263, 373, 380, 362]
RIGHT_EYE = [33, 160, 158, 133, 153, 144, 33]
LEFT_EYEBROW = [276, 283, 282, 295, 285]
RIGHT_EYEBROW = [46, 53, 52, 65, 55]
NOSE_BRIDGE = [168, 6, 197, 195, 5, 4]
NOSE_BOTTOM = [98, 97, 2, 326, 327]
OUTER_MOUTH = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]

_REQUIRED_LANDMARK_COUNT = max(
    FACE_OVAL + LEFT_EYE + RIGHT_EYE + LEFT_EYEBROW + RIGHT_EYEBROW
    + NOSE_BRIDGE + NOSE_BOTTOM + OUTER_MOUTH
    + [50, 101, 205, 280, 330, 425, 6, 2, 98, 118, 117, 123,
       347, 346, 352, 70, 105, 9, 334, 300, 187, 411, 108, 69, 299, 337]
) + 1


def _valid_face(frame, face_data):
    """Check that a frame and the team's detected-face data are usable."""
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return False
    if not isinstance(face_data, dict) or not face_data.get("detected", False):
        return False
    landmarks = face_data.get("landmarks")
    try:
        return landmarks is not None and len(landmarks) >= _REQUIRED_LANDMARK_COUNT
    except TypeError:
        return False


def _landmark_array(face_data, indexes):
    """Return selected pixel landmarks as an OpenCV-ready int32 array."""
    points = np.asarray([face_data["landmarks"][i] for i in indexes], dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 2 or not np.isfinite(points[:, :2]).all():
        return None
    return np.rint(points[:, :2]).astype(np.int32).reshape((-1, 1, 2))


def _draw_glowing_lines(frame, paths, color=(255, 80, 235), thickness=2,
                        glow_strength=0.8):
    """Draw crisp landmark paths with a soft neon glow."""
    glow_layer = np.zeros_like(frame)
    line_layer = np.zeros_like(frame)

    for points, closed in paths:
        if points is None or len(points) < 2:
            continue
        cv2.polylines(glow_layer, [points], closed, color,
                      thickness * 4, cv2.LINE_AA)
        cv2.polylines(line_layer, [points], closed, color,
                      thickness, cv2.LINE_AA)

    blurred_glow = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=7, sigmaY=7)
    result = cv2.addWeighted(frame, 1.0, blurred_glow, glow_strength, 0)
    return cv2.addWeighted(result, 1.0, line_layer, 0.95, 0)


def _neon_paths(face_data, include_brows=True, include_mouth=True):
    paths = [
        (_landmark_array(face_data, FACE_OVAL), True),
        (_landmark_array(face_data, LEFT_EYE), True),
        (_landmark_array(face_data, RIGHT_EYE), True),
        (_landmark_array(face_data, NOSE_BRIDGE), False),
        (_landmark_array(face_data, NOSE_BOTTOM), False),
    ]
    if include_brows:
        paths.extend([
            (_landmark_array(face_data, LEFT_EYEBROW), False),
            (_landmark_array(face_data, RIGHT_EYEBROW), False),
        ])
    if include_mouth:
        paths.append((_landmark_array(face_data, OUTER_MOUTH), False))
    return paths


def apply_neon_face_lines(frame, face_data):
    """Apply glowing outlines around the face and key facial features."""
    if not _valid_face(frame, face_data):
        return frame
    return _draw_glowing_lines(
        frame.copy(), _neon_paths(face_data),
        color=(255, 80, 235), thickness=2, glow_strength=0.85,
    )


def apply_freckles(frame, face_data, density=1.0):
    """Add stable freckles to both cheeks and the nose, tracked by landmarks."""
    if not _valid_face(frame, face_data):
        return frame

    try:
        density = max(0.0, float(density))
    except (TypeError, ValueError):
        density = 1.0
    if density == 0:
        return frame.copy()

    landmarks = face_data["landmarks"]
    result = frame.copy()
    rng = np.random.default_rng(27)  # Same pattern relative to the face each frame.
    regions = [
        (landmarks[50], landmarks[101], landmarks[205]),
        (landmarks[280], landmarks[330], landmarks[425]),
        (landmarks[6], landmarks[2], landmarks[98]),
    ]
    base_counts = [17, 17, 9]

    for region_index, (a, b, c) in enumerate(regions):
        a = np.asarray(a[:2], dtype=np.float32)
        b = np.asarray(b[:2], dtype=np.float32)
        c = np.asarray(c[:2], dtype=np.float32)
        center = (a + b + c) / 3.0
        axis_x = a - c
        axis_y = b - c
        width = max(2.0, float(np.linalg.norm(axis_x)) * 0.55)
        height = max(2.0, float(np.linalg.norm(axis_y)) * 0.45)
        axis_x /= max(float(np.linalg.norm(axis_x)), 1e-6)
        axis_y /= max(float(np.linalg.norm(axis_y)), 1e-6)
        count = min(150, int(base_counts[region_index] * density))

        for _ in range(count):
            dx = rng.normal(0.0, width * 0.55)
            dy = rng.normal(0.0, height * 0.55)
            x, y = np.rint(center + axis_x * dx + axis_y * dy).astype(int)
            if 0 <= x < result.shape[1] and 0 <= y < result.shape[0]:
                radius = int(rng.integers(1, 3))
                cv2.circle(result, (int(x), int(y)), radius,
                           (75, 125, 190), -1, cv2.LINE_AA)
                cv2.circle(result, (int(x), int(y)), max(1, radius - 1),
                           (105, 155, 215), -1, cv2.LINE_AA)
    return result


def apply_face_paint(frame, face_data):
    """Apply translucent paint shapes to the cheeks and forehead."""
    if not _valid_face(frame, face_data):
        return frame

    p = face_data["landmarks"]
    left_cheek = np.asarray([p[i][:2] for i in [50, 101, 118, 117, 123]], dtype=np.int32)
    right_cheek = np.asarray([p[i][:2] for i in [280, 330, 347, 346, 352]], dtype=np.int32)
    forehead = np.asarray([p[i][:2] for i in [70, 105, 9, 334, 300]], dtype=np.int32)

    overlay = frame.copy()
    cv2.fillPoly(overlay, [left_cheek], (40, 90, 255), lineType=cv2.LINE_AA)
    cv2.fillPoly(overlay, [right_cheek], (255, 90, 40), lineType=cv2.LINE_AA)
    cv2.fillPoly(overlay, [forehead], (220, 40, 200), lineType=cv2.LINE_AA)
    result = cv2.addWeighted(overlay, 0.38, frame, 0.62, 0)

    cv2.polylines(result, [left_cheek], True, (80, 210, 255), 2, cv2.LINE_AA)
    cv2.polylines(result, [right_cheek], True, (255, 210, 80), 2, cv2.LINE_AA)
    cv2.polylines(result, [forehead], True, (255, 120, 240), 2, cv2.LINE_AA)
    return result


def apply_cyberpunk_effect(frame, face_data):
    """Apply a neon face outline plus futuristic circuit-like face accents."""
    if not _valid_face(frame, face_data):
        return frame

    result = _draw_glowing_lines(
        frame.copy(), _neon_paths(face_data, include_brows=False, include_mouth=False),
        color=(255, 190, 35), thickness=2, glow_strength=0.8,
    )
    p = face_data["landmarks"]
    accent_layer = np.zeros_like(result)
    accent_color = (255, 255, 0)  # Cyan in OpenCV's BGR color order.

    for indexes in ([50, 101, 205, 187], [280, 330, 425, 411],
                    [108, 69, 10, 299, 337]):
        path = np.asarray([p[i][:2] for i in indexes], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(accent_layer, [path], False, accent_color, 2, cv2.LINE_AA)
        for x, y in path[::2, 0]:
            cv2.circle(accent_layer, (int(x), int(y)), 3,
                       (255, 255, 255), -1, cv2.LINE_AA)

    accent_glow = cv2.GaussianBlur(accent_layer, (0, 0), 4)
    result = cv2.addWeighted(result, 1.0, accent_glow, 0.55, 0)
    return cv2.addWeighted(result, 1.0, accent_layer, 0.85, 0)


def apply_creative_filter(frame, face_data, effect_name):
    """Apply an effect by name; return the original frame for unknown names."""
    effects = {
        "neon face lines": apply_neon_face_lines,
        "freckles": apply_freckles,
        "face paint": apply_face_paint,
        "cyberpunk effect": apply_cyberpunk_effect,
        "cyberpunk": apply_cyberpunk_effect,
    }
    effect = effects.get(str(effect_name).strip().lower())
    return frame if effect is None else effect(frame, face_data)


# Convenient aliases for integration code that uses shorter function names.
apply_neon_lines = apply_neon_face_lines
apply_cyberpunk = apply_cyberpunk_effect
