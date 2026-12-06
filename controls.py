import cv2

KEY_MAP = {
    ord('1'): "sunglasses",
    ord('2'): "classic_glasses",
    ord('3'): "modern_glasses",
    ord('4'): "beard",
    ord('5'): "mustache",
    ord('6'): "stubble",
    ord('7'): "neon_face_lines",
    ord('8'): "freckles",
    ord('9'): "face_paint",
    ord('c'): "cyberpunk",
    ord('b'): "black_white",
    ord('p'): "sepia",
    ord('m'): "skin_smoothing",
    ord('0'): "reset",
    ord('s'): "capture_photo",
    ord('r'): "toggle_recording",
    ord('q'): "exit"
}


def get_key_command():
    key = cv2.waitKey(1) & 0xFF

    if 65 <= key <= 90:
        key += 32

    return KEY_MAP.get(key)