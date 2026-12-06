import math
import cv2
import numpy as np


def _rotate_image(img, angle_deg):
    """Rotate an image around its center while keeping all corners inside."""
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]

    border_val = (0, 0, 0, 0) if img.shape[2] == 4 else (0, 0, 0)
    return cv2.warpAffine(
        img,
        matrix,
        (max(1, new_w), max(1, new_h)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def _alpha_blend(dst_bgr, overlay_img, center_x, center_y):
    """Blend overlay_img (BGRA or BGR) onto dst_bgr centered at (center_x, center_y)."""
    if overlay_img is None or overlay_img.size == 0:
        return dst_bgr

    out = dst_bgr.copy()
    fh, fw = overlay_img.shape[:2]
    ih, iw = out.shape[:2]

    x1 = int(round(center_x - fw / 2.0))
    y1 = int(round(center_y - fh / 2.0))
    x2 = x1 + fw
    y2 = y1 + fh

    # Clip to frame boundaries
    src_x1 = max(0, -x1)
    src_y1 = max(0, -y1)
    src_x2 = fw - max(0, x2 - iw)
    src_y2 = fh - max(0, y2 - ih)

    dst_x1 = max(0, x1)
    dst_y1 = max(0, y1)
    dst_x2 = min(iw, x2)
    dst_y2 = min(ih, y2)

    if dst_x1 >= dst_x2 or dst_y1 >= dst_y2:
        return out

    sub_overlay = overlay_img[src_y1:src_y2, src_x1:src_x2]
    sub_dst = out[dst_y1:dst_y2, dst_x1:dst_x2].astype(np.float32)

    if sub_overlay.shape[2] == 4:
        rgb = sub_overlay[:, :, :3].astype(np.float32)
        alpha = (sub_overlay[:, :, 3:4].astype(np.float32)) / 255.0
        blended = rgb * alpha + sub_dst * (1.0 - alpha)
    else:
        blended = sub_overlay[:, :, :3].astype(np.float32)

    out[dst_y1:dst_y2, dst_x1:dst_x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def _get_anchor_point(face_data, anchor="eyes"):
    """Compute anchor (x, y) in pixels from face_data."""
    right_eye = face_data.get("right_eye")
    left_eye = face_data.get("left_eye")
    nose = face_data.get("nose")
    mouth = face_data.get("mouth")
    chin = face_data.get("chin")
    face_box = face_data.get("face_box")

    if anchor == "eyes" and right_eye and left_eye:
        return (
            (right_eye[0] + left_eye[0]) / 2.0,
            (right_eye[1] + left_eye[1]) / 2.0,
        )
    if anchor == "nose" and nose:
        return float(nose[0]), float(nose[1])
    if anchor == "mouth" and mouth:
        return float(mouth[0]), float(mouth[1])
    if anchor == "chin" and chin:
        return float(chin[0]), float(chin[1])
    if anchor == "forehead" and right_eye and left_eye:
        eye_cx = (right_eye[0] + left_eye[0]) / 2.0
        eye_cy = (right_eye[1] + left_eye[1]) / 2.0
        eye_dist = math.hypot(left_eye[0] - right_eye[0], left_eye[1] - right_eye[1])
        return eye_cx, eye_cy - 0.8 * eye_dist

    if face_box:
        bx, by, bw, bh = face_box
        return bx + bw / 2.0, by + bh / 2.0

    return None


def overlay_filter(
    frame,
    face_data,
    filter_img,
    anchor="eyes",
    scale_factor=1.8,
    offset_y=0.0,
):
    """
    Overlay a filter image onto `frame` using `face_data` from detect_face().

    Args:
        frame: BGR numpy array.
        face_data: dict returned by detect_face().
        filter_img: BGR or BGRA numpy array (load PNG with cv2.IMREAD_UNCHANGED).
        anchor: "eyes" | "nose" | "mouth" | "chin" | "forehead".
        scale_factor: multiplier relative to base reference width (eye distance or face width).
        offset_y: vertical shift relative to base reference size (e.g. 0.25 moves down).

    Returns:
        Output BGR frame with filter applied (or original frame if no face/filter).
    """
    if frame is None or filter_img is None or not face_data or not face_data.get("detected"):
        return frame

    anchor_pt = _get_anchor_point(face_data, anchor=anchor)
    if anchor_pt is None:
        return frame

    right_eye = face_data.get("right_eye")
    left_eye = face_data.get("left_eye")
    face_box = face_data.get("face_box")

    # Angle & base distance from eyes if available
    if right_eye and left_eye:
        dx = left_eye[0] - right_eye[0]
        dy = left_eye[1] - right_eye[1]
        # Negative angle because OpenCV y-axis goes downward
        angle_deg = -math.degrees(math.atan2(dy, dx))
        base_width = max(10.0, math.hypot(dx, dy))
    elif face_box:
        angle_deg = 0.0
        base_width = max(10.0, float(face_box[2]))
    else:
        return frame

    target_w = max(10, int(round(base_width * scale_factor)))
    fh, fw = filter_img.shape[:2]
    if fw == 0 or fh == 0:
        return frame

    aspect_ratio = fh / float(fw)
    target_h = max(10, int(round(target_w * aspect_ratio)))

    resized = cv2.resize(filter_img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    rotated = _rotate_image(resized, angle_deg)

    cx = anchor_pt[0]
    cy = anchor_pt[1] + (offset_y * base_width)

    return _alpha_blend(frame, rotated, cx, cy)


if __name__ == "__main__":
    # Quick standalone test with dummy face_data (no camera or mediapipe required)
    test_frame = np.full((480, 640, 3), 220, dtype=np.uint8)
    dummy_face_data = {
        "detected": True,
        "face_box": (220, 120, 200, 240),
        "right_eye": (275, 210),
        "left_eye": (365, 200),  # Slight tilt to test rotation
        "nose": (320, 255),
        "mouth": (320, 305),
        "chin": (320, 355),
    }

    # Create a simple transparent test sticker (BGRA)
    dummy_filter = np.zeros((80, 160, 4), dtype=np.uint8)
    dummy_filter[:, :, :3] = (50, 50, 220)  # Red-ish BGR
    dummy_filter[:, :, 3] = 200  # Semi-transparent alpha

    result = overlay_filter(
        test_frame,
        dummy_face_data,
        dummy_filter,
        anchor="eyes",
        scale_factor=2.0,
        offset_y=0.0,
    )

    cv2.imshow("Dummy Filter Test", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()