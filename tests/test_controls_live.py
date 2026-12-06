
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
