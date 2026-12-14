# Make project modules importable when this test is launched directly.
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from camera import open_camera, read_frame, release_camera
from controls import get_key_command


cap = open_camera()

if cap is None:
    raise SystemExit("Camera could not be opened.")

print("Keyboard Controls Test Started")

try:
    while True:
        frame = read_frame(cap)

        if frame is None:
            break

        cv2.imshow("Keyboard Controls Test", frame)

        command = get_key_command()

        if command is not None:
            print("Detected Command:", command)

            if command == "exit":
                break

finally:
    release_camera(cap)
    cv2.destroyAllWindows()
    print("Keyboard Test Finished")
