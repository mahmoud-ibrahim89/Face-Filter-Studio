# Make project modules importable when this test is launched directly.
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from camera import open_camera, read_frame, release_camera
from face_detection import create_face_landmarker, detect_face
from filter_overlay import overlay_filter


ASSET_PATH = PROJECT_ROOT / "assets" / "eyewear" / "sunglasses.png"

glasses = cv2.imread(
    str(ASSET_PATH),
    cv2.IMREAD_UNCHANGED
)

if glasses is None:
    raise FileNotFoundError(
        f"Could not load sunglasses: {ASSET_PATH}"
    )

if glasses.ndim != 3 or glasses.shape[2] != 4:
    raise ValueError("Sunglasses image must have transparent PNG background.")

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

        if face_data["detected"]:
            output = overlay_filter(
                frame,
                face_data,
                glasses,
                anchor="eyes",
                scale_factor=2.1
            )
        else:
            output = frame.copy()

            cv2.putText(
                output,
                "No Face Detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        cv2.imshow("Face Filter Studio - Overlay Test", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    release_camera(cap)
    landmarker.close()
    cv2.destroyAllWindows()
