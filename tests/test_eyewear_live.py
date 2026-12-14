# Make project modules importable when this test is launched directly.
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from camera import open_camera, read_frame, release_camera
from face_detection import create_face_landmarker, detect_face

from eyewear_filters import (
    apply_sunglasses,
    apply_classic_glasses,
    apply_modern_glasses
)

filters = {
    "1": (apply_sunglasses, "Sunglasses"),
    "2": (apply_classic_glasses, "Classic Glasses"),
    "3": (apply_modern_glasses, "Modern Glasses")
}

active_filter = None
filter_name = "No Filter"

landmarker = create_face_landmarker()
cap = open_camera()

if cap is None:
    landmarker.close()
    raise SystemExit("Camera could not be opened.")

try:
    while True:
        frame = read_frame(cap)

        if frame is None:
            break

        face_data = detect_face(frame, landmarker)

        if active_filter is not None and face_data["detected"]:
            output = active_filter(frame.copy(), face_data)
        else:
            output = frame.copy()

        cv2.putText(
            output,
            f"Filter: {filter_name}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Face Filter Studio - Eyewear Test", output)

        key = cv2.waitKey(1) & 0xFF
        key_char = chr(key) if key != 255 else ""

        if key_char == "q":
            break
        elif key_char == "0":
            active_filter = None
            filter_name = "No Filter"
        elif key_char in filters:
            active_filter, filter_name = filters[key_char]

finally:
    release_camera(cap)
    landmarker.close()
    cv2.destroyAllWindows()
