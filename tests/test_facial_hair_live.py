# Make project modules importable when this test is launched directly.
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from camera import open_camera, read_frame, release_camera
from face_detection import create_face_landmarker, detect_face

from facial_hair_filters import (
    apply_mustache,
    apply_beard,
    apply_stubble
)

# Keep the test shortcuts aligned with controls.py and main.py.
filters = {
    ord("4"): (apply_beard, "Beard"),
    ord("5"): (apply_mustache, "Mustache"),
    ord("6"): (apply_stubble, "Stubble")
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

        cv2.imshow("Face Filter Studio - Facial Hair Test", output)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("0"):
            active_filter = None
            filter_name = "No Filter"
        elif key in filters:
            active_filter, filter_name = filters[key]

finally:
    release_camera(cap)
    landmarker.close()
    cv2.destroyAllWindows()
