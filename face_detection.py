
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("face_landmarker.task")

FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454,
    323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132,
    93, 234, 127, 162, 21, 54, 103, 67, 109
]

RIGHT_EYE = [33, 133, 159, 145]
LEFT_EYE = [362, 263, 386, 374]


def create_face_landmarker():
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5
    )

    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def get_pixel_coordinates(landmark, width, height):
    x = int(landmark.x * width)
    y = int(landmark.y * height)

    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))

    return (x, y)


def get_center(points, indexes):
    coordinates = [points[i] for i in indexes]

    x = int(np.mean([p[0] for p in coordinates]))
    y = int(np.mean([p[1] for p in coordinates]))

    return (x, y)


def detect_face(frame, landmarker):
    empty_result = {
        "detected": False,
        "face_box": None,
        "right_eye": None,
        "left_eye": None,
        "nose": None,
        "mouth": None,
        "chin": None,
        "face_boundary": [],
        "landmarks": []
    }

    if frame is None or not isinstance(frame, np.ndarray):
        return empty_result

    height, width = frame.shape[:2]

    if width == 0 or height == 0:
        return empty_result

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        return empty_result

    face = result.face_landmarks[0]

    points = [
        get_pixel_coordinates(point, width, height)
        for point in face
    ]

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]

    x_min = min(xs)
    y_min = min(ys)
    x_max = max(xs)
    y_max = max(ys)

    return {
        "detected": True,
        "face_box": (
            x_min,
            y_min,
            x_max - x_min,
            y_max - y_min
        ),
        "right_eye": get_center(points, RIGHT_EYE),
        "left_eye": get_center(points, LEFT_EYE),
        "nose": points[1],
        "mouth": get_center(points, [13, 14]),
        "chin": points[152],
        "face_boundary": [points[i] for i in FACE_OVAL],
        "landmarks": points
    }


def draw_face_landmarks(frame, face_data):
    if not face_data["detected"]:
        cv2.putText(
            frame,
            "No Face Detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )
        return frame

    x, y, w, h = face_data["face_box"]

    cv2.rectangle(
        frame,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    boundary = face_data["face_boundary"]

    for i in range(len(boundary)):
        cv2.line(
            frame,
            boundary[i],
            boundary[(i + 1) % len(boundary)],
            (255, 255, 0),
            1
        )

    for point in face_data["landmarks"]:
        cv2.circle(frame, point, 1, (0, 255, 0), -1)

    labels = [
        ("Right Eye", face_data["right_eye"]),
        ("Left Eye", face_data["left_eye"]),
        ("Nose", face_data["nose"]),
        ("Mouth", face_data["mouth"]),
        ("Chin", face_data["chin"])
    ]

    for label, point in labels:
        cv2.circle(frame, point, 5, (0, 0, 255), -1)
        cv2.putText(
            frame,
            label,
            (point[0] + 5, point[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1
        )

    return frame
