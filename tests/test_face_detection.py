# Make project modules importable when this test is launched directly.
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from camera import open_camera, read_frame, release_camera
from face_detection import (
    create_face_landmarker,
    detect_face,
    draw_face_landmarks
)

landmarker = create_face_landmarker()
cap = open_camera()

if cap is None:
    print("Camera could not be opened")
    landmarker.close()
    raise SystemExit(1)

print("Face Detection is running. Press Q to quit.")

try:
    while True:
        frame = read_frame(cap)

        if frame is None:
            print("No frame received")
            break

        face_data = detect_face(frame, landmarker)

        if face_data["detected"]:
            print("Face detected")
            print("Right Eye:", face_data["right_eye"])
            print("Left Eye:", face_data["left_eye"])
            print("Nose:", face_data["nose"])
            print("Mouth:", face_data["mouth"])
            print("Chin:", face_data["chin"])
        else:
            print("No face detected")

        output = draw_face_landmarks(frame, face_data)

        cv2.imshow("Face Detection & Facial Landmarks", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    release_camera(cap)
    landmarker.close()
    cv2.destroyAllWindows()
