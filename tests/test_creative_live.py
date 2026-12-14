# Make project modules importable when this test is launched directly.
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from camera import open_camera, read_frame, release_camera
from face_detection import create_face_landmarker, detect_face

from creative_filters import (
    apply_neon_face_lines,
    apply_freckles,
    apply_face_paint,
    apply_cyberpunk_effect
)

filters = {
    ord("7"): (apply_neon_face_lines, "Neon Face Lines"),
    ord("8"): (apply_freckles, "Freckles"),
    ord("9"): (apply_face_paint, "Face Paint"),
    ord("c"): (apply_cyberpunk_effect, "Cyberpunk"),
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

        cv2.imshow("Face Filter Studio - Creative Effects", output)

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
