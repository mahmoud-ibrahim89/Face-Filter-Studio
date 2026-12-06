
from pathlib import Path
import cv2

from filter_overlay import overlay_filter


ASSETS_DIR = (
    Path(__file__).resolve().parent
    / "assets"
    / "eyewear"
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
            f"{filename} must be a transparent RGBA PNG"
        )

    return image


sunglasses = load_filter("sunglasses.png")
classic_glasses = load_filter("classic_glasses.png")
modern_glasses = load_filter("modern_glasses.png")


def apply_eyewear(frame, face_data, glasses_image):
    if glasses_image is None:
        return frame

    return overlay_filter(
        frame,
        face_data,
        glasses_image,
        anchor="eyes",
        scale_factor=2.1
    )


def apply_sunglasses(frame, face_data):
    return apply_eyewear(
        frame, face_data, sunglasses
    )


def apply_classic_glasses(frame, face_data):
    return apply_eyewear(
        frame, face_data, classic_glasses
    )


def apply_modern_glasses(frame, face_data):
    return apply_eyewear(
        frame, face_data, modern_glasses
    )
