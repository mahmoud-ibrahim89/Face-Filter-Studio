"""
effects.py - Image Processing & Visual Effects (Person 8)
Face Filter Studio | Computer Perception

Every effect function takes a BGR frame (numpy array from OpenCV)
and returns a NEW frame of the same size/type. The input is never modified.

Libraries: Python, OpenCV (cv2), NumPy
    pip install opencv-python numpy

Quick usage from main.py:
    from effects import EffectManager
    fx = EffectManager()
    ...
    fx.toggle("sepia")          # on key press
    frame = fx.apply(frame)     # every loop iteration
"""

import cv2
import numpy as np


# ----------------------------------------------------------------------
# 1) Black & White
# ----------------------------------------------------------------------
def black_and_white(frame):
    """Convert to grayscale but keep 3 channels so it still works with
    the overlay / video writer code of the other members."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# ----------------------------------------------------------------------
# 2) Sepia
# ----------------------------------------------------------------------
def sepia(frame, intensity=1.0):
    """Classic sepia tone. intensity: 0.0 (original) -> 1.0 (full sepia)."""
    kernel = np.array([[0.131, 0.534, 0.272],   # B
                       [0.168, 0.686, 0.349],   # G
                       [0.189, 0.769, 0.393]],  # R
                      dtype=np.float32)
    toned = cv2.transform(frame, kernel)        # saturates to uint8
    intensity = float(np.clip(intensity, 0.0, 1.0))
    if intensity >= 1.0:
        return toned
    return cv2.addWeighted(toned, intensity, frame, 1.0 - intensity, 0)


# ----------------------------------------------------------------------
# 3) Brightness & Contrast
# ----------------------------------------------------------------------
def adjust_brightness_contrast(frame, brightness=0, contrast=1.0):
    """
    brightness: -100 .. +100  (added to every pixel)
    contrast  : 0.5 .. 3.0    (1.0 = unchanged)
    Formula: out = contrast * pixel + brightness
    """
    brightness = float(np.clip(brightness, -100, 100))
    contrast = float(np.clip(contrast, 0.5, 3.0))
    return cv2.convertScaleAbs(frame, alpha=contrast, beta=brightness)


def adjust_brightness(frame, brightness=30):
    return adjust_brightness_contrast(frame, brightness=brightness, contrast=1.0)


def adjust_contrast(frame, contrast=1.3):
    return adjust_brightness_contrast(frame, brightness=0, contrast=contrast)


# ----------------------------------------------------------------------
# 4) Skin Smoothing (light, keeps details)
# ----------------------------------------------------------------------
def _skin_mask(frame):
    """Soft mask of skin-like pixels (YCrCb range) so smoothing is applied
    to skin only and eyes / hair / background keep their sharpness."""
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.GaussianBlur(mask, (15, 15), 0)          # soft edges
    return (mask.astype(np.float32) / 255.0)[..., None]


def smooth_skin(frame, strength=0.6):
    """
    Light skin smoothing with detail preservation.
    strength: 0.0 (off) -> 1.0 (strongest)

    Steps:
      1. Bilateral filter  -> removes small blemishes but keeps edges.
      2. Blend back a bit of the original detail (high-frequency layer).
      3. Apply only on skin-colored areas using a soft mask.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength == 0.0:
        return frame.copy()

    # Work on a smaller copy for speed (important for live video), then upscale
    h, w = frame.shape[:2]
    scale = 0.5 if max(h, w) > 480 else 1.0
    small = cv2.resize(frame, None, fx=scale, fy=scale) if scale != 1.0 else frame

    smooth = cv2.bilateralFilter(small, d=7, sigmaColor=40 + 40 * strength, sigmaSpace=7)
    if scale != 1.0:
        smooth = cv2.resize(smooth, (w, h), interpolation=cv2.INTER_LINEAR)

    # Put back some fine detail so the face doesn't look plastic
    detail = frame.astype(np.float32) - cv2.GaussianBlur(frame, (0, 0), 3).astype(np.float32)
    smooth = np.clip(smooth.astype(np.float32) + 0.25 * detail, 0, 255)

    mask = _skin_mask(frame) * strength
    out = frame.astype(np.float32) * (1 - mask) + smooth * mask
    return np.clip(out, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------
# 5) EffectManager - turn ONE effect on / remove it from the keyboard
# ----------------------------------------------------------------------
class EffectManager:
    """
    Keeps track of the active effect so main.py only needs:
        fx.toggle("bw") / fx.set("sepia") / fx.clear() / fx.apply(frame)

    Names accepted: "bw", "sepia", "smooth", "brightness", "contrast"
    Brightness / contrast are kept as adjustable values and can be changed
    with brighter() / darker() / more_contrast() / less_contrast().
    They are applied on top of whichever effect is active.
    """

    EFFECT_NAMES = ("bw", "sepia", "smooth", "brightness", "contrast")

    def __init__(self):
        self.active = None          # one of EFFECT_NAMES or None
        self.brightness = 0         # -100 .. 100
        self.contrast = 1.0         # 0.5 .. 3.0

    # ---- selection ---------------------------------------------------
    def set(self, name):
        if name not in self.EFFECT_NAMES:
            raise ValueError(f"Unknown effect '{name}'. Use one of {self.EFFECT_NAMES}")
        self.active = name

    def toggle(self, name):
        """Press once = on, press again = off."""
        if self.active == name:
            self.active = None
        else:
            self.set(name)

    def clear(self):
        """Remove the effect and go back to the original image."""
        self.active = None
        self.brightness = 0
        self.contrast = 1.0

    # ---- brightness / contrast steps --------------------------------
    def brighter(self, step=10):
        self.brightness = int(np.clip(self.brightness + step, -100, 100))

    def darker(self, step=10):
        self.brightness = int(np.clip(self.brightness - step, -100, 100))

    def more_contrast(self, step=0.1):
        self.contrast = round(float(np.clip(self.contrast + step, 0.5, 3.0)), 2)

    def less_contrast(self, step=0.1):
        self.contrast = round(float(np.clip(self.contrast - step, 0.5, 3.0)), 2)

    # ---- main entry point -------------------------------------------
    def apply(self, frame):
        """Return the processed frame (or the same frame if nothing is on)."""
        out = frame
        if self.active == "bw":
            out = black_and_white(out)
        elif self.active == "sepia":
            out = sepia(out)
        elif self.active == "smooth":
            out = smooth_skin(out)
        if self.active == "brightness" and self.brightness == 0:
            out = adjust_brightness(out)        # default boost when just toggled on
        if self.active == "contrast" and self.contrast == 1.0:
            out = adjust_contrast(out)
        if self.brightness != 0 or self.contrast != 1.0:
            out = adjust_brightness_contrast(out, self.brightness, self.contrast)
        return out

    def status_text(self):
        """Handy text for main.py to draw on screen with cv2.putText."""
        return f"Effect: {self.active or 'none'} | B:{self.brightness} C:{self.contrast}"
