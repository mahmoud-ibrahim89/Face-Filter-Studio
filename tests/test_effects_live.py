
import cv2

from camera import open_camera, read_frame, release_camera
from effects import EffectManager


fx = EffectManager()

cap = open_camera()

if cap is None:
    raise SystemExit("Camera could not be opened.")

try:
    while True:
        frame = read_frame(cap)

        if frame is None:
            break

        output = fx.apply(frame.copy())

        cv2.putText(
            output,
            fx.status_text(),
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.imshow("Face Filter Studio - Image Effects", output)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("0"):
            fx.clear()

        elif key == ord("b"):
            fx.toggle("bw")

        elif key == ord("p"):
            fx.toggle("sepia")

        elif key == ord("m"):
            fx.toggle("smooth")

        elif key in (ord("+"), ord("=")):
            fx.brighter()

        elif key == ord("-"):
            fx.darker()

        elif key == ord("]"):
            fx.more_contrast()

        elif key == ord("["):
            fx.less_contrast()

finally:
    release_camera(cap)
    cv2.destroyAllWindows()
