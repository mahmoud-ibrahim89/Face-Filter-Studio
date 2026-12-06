
from pathlib import Path
import cv2

from filter_overlay import overlay_filter


ASSETS_DIR = (
    Path(__file__).resolve().parent
    / "assets"
    / "facial_hair"
)


def load_filter(filename):
    path = ASSETS_DIR / filename

    image = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED
    )

    if image is None:
        raise FileNotFoundError(
            f"Filter image not found: {path}"
        )

    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(
            f"{filename} must be a transparent PNG"
        )

    return image


mustache_img = load_filter("mustache.png")
beard_img = load_filter("beard.png")
stubble_img = load_filter("stubble.png")


def apply_mustache(frame, face_data):
    if not face_data or not face_data.get("detected"):
        return frame

    return overlay_filter(
        frame,
        face_data,
        mustache_img,
        anchor="nose",
        scale_factor=1.8,
        offset_y=0.25
    )


def apply_beard(frame, face_data):
    if not face_data or not face_data.get("detected"):
        return frame

    return overlay_filter(
        frame,
        face_data,
        beard_img,
        anchor="mouth",
        scale_factor=2.2,
        offset_y=0.20
    )


def apply_stubble(frame, face_data):
    if not face_data or not face_data.get("detected"):
        return frame

    return overlay_filter(
        frame,
        face_data,
        stubble_img,
        anchor="mouth",
        scale_factor=2.2,
        offset_y=0.05
    )
