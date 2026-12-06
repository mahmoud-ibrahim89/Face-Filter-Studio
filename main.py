
import cv2

# Camera
from camera import open_camera, read_frame, release_camera

# Face Detection
from face_detection import create_face_landmarker, detect_face

# Eyewear Filters
from eyewear_filters import (
    apply_sunglasses,
    apply_classic_glasses,
    apply_modern_glasses
)

# Facial Hair Filters
from facial_hair_filters import (
    apply_beard,
    apply_mustache,
    apply_stubble
)

# Creative AR Effects
from creative_filters import (
    apply_neon_face_lines,
    apply_freckles,
    apply_face_paint,
    apply_cyberpunk_effect
)

# Image Processing
from effects import EffectManager

# Keyboard Controls
from controls import get_key_command

# Photo Capture & Video Recording
from capture import (
    save_photo,
    toggle_recording,
    record_frame,
    is_recording,
    draw_recording_indicator,
    release_capture
)


FACE_FILTERS = {
    "sunglasses": (apply_sunglasses, "Sunglasses"),
    "classic_glasses": (apply_classic_glasses, "Classic Glasses"),
    "modern_glasses": (apply_modern_glasses, "Modern Glasses"),

    "beard": (apply_beard, "Beard"),
    "mustache": (apply_mustache, "Mustache"),
    "stubble": (apply_stubble, "Stubble"),

    "neon_face_lines": (apply_neon_face_lines, "Neon Face Lines"),
    "freckles": (apply_freckles, "Freckles"),
    "face_paint": (apply_face_paint, "Face Paint"),
    "cyberpunk": (apply_cyberpunk_effect, "Cyberpunk")
}


def main():

    landmarker = None
    cap = None

    active_filter = None
    active_filter_name = "None"

    effects = EffectManager()

    try:
        landmarker = create_face_landmarker()

        cap = open_camera()

        if cap is None:
            print("ERROR: Camera could not be opened.")
            return

        print("Face Filter Studio Started!")
        print("Press Q to exit.")
        print("Press 0 to reset all filters.")

        while True:

            frame = read_frame(cap)

            if frame is None:
                print("ERROR: No frame received.")
                break

            face_data = detect_face(frame, landmarker)

            # Apply image processing effects
            processed_frame = effects.apply(frame.copy())

            # Apply selected face filter
            if active_filter is not None and face_data["detected"]:
                processed_frame = active_filter(
                    processed_frame,
                    face_data
                )

            # Send final processed frames to video recorder
            if is_recording():
                record_frame(processed_frame)

            # Create display copy
            display_frame = processed_frame.copy()

            cv2.putText(
                display_frame,
                f"Face Filter: {active_filter_name}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.putText(
                display_frame,
                effects.status_text(),
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            # Recording indicator appears on display only
            display_frame = draw_recording_indicator(display_frame)

            cv2.imshow("Face Filter Studio", display_frame)

            # Read keyboard only once per frame
            command = get_key_command()

            if command is None:
                continue

            print("Command:", command)

            # Face filters
            if command in FACE_FILTERS:
                active_filter, active_filter_name = FACE_FILTERS[command]

            # Image processing
            elif command == "black_white":
                effects.toggle("bw")

            elif command == "sepia":
                effects.toggle("sepia")

            elif command == "skin_smoothing":
                effects.toggle("smooth")

            # Reset
            elif command == "reset":
                active_filter = None
                active_filter_name = "None"
                effects.clear()

            # Capture photo
            elif command == "capture_photo":
                photo_path = save_photo(processed_frame)

                if photo_path is None:
                    print("Photo capture failed.")
                else:
                    print("Photo captured successfully.")

            # Start / Stop recording
            elif command == "toggle_recording":

                if is_recording():
                    video_path = toggle_recording()

                    if video_path is not None:
                        print("Video saved successfully.")
                    else:
                        print("Video saving failed.")

                else:
                    video_path = toggle_recording(processed_frame)

                    if video_path is not None:
                        print("Recording started.")
                    else:
                        print("Could not start recording.")

            # Exit
            elif command == "exit":
                break

    finally:
        # Stop and save an active recording before closing
        release_capture()

        release_camera(cap)

        if landmarker is not None:
            landmarker.close()

        cv2.destroyAllWindows()

        print("Face Filter Studio Closed.")


if __name__ == "__main__":
    main()
