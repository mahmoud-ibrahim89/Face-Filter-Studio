"""
camera.py - Camera & Video Processing (Face Filter Studio)

The camera is opened ONCE, from main.py. No other module should open its own camera.
Frames are returned in BGR format (the OpenCV default).
"""
import cv2


def open_camera(index=0, width=640, height=480):
    """Open the camera and return a VideoCapture object, or None on failure."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print(f"[camera] ERROR: could not open camera {index}")
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def read_frame(cap):
    """Return a new frame (BGR numpy array), or None if the camera is closed or no frame arrived."""
    if cap is None or not cap.isOpened():
        return None
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame


def get_frame_size(cap):
    """Return the actual (width, height) of the video. Useful for VideoWriter in capture.py."""
    if cap is None:
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return w, h


def release_camera(cap):
    """Release the camera. Safe to call even if cap is None."""
    if cap is not None:
        cap.release()


# ---------------- Simple test: python camera.py ----------------
if __name__ == "__main__":
    cap = open_camera()
    if cap is None:
        raise SystemExit(1)

    print("[camera] Camera is running. Press Q to quit.")
    while True:
        frame = read_frame(cap)
        if frame is None:
            print("[camera] No frame received. Exiting.")
            break
        cv2.imshow("Camera Test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    release_camera(cap)
    cv2.destroyAllWindows()
