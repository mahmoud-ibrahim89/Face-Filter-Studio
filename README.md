# Face Filter Studio

**Team 14 | Computer Perception | Minia National University (MNU)**

## Academic Information

- University: Minia National University (MNU)
- Faculty: Faculty of Computers and Information
- Program: Artificial Intelligence (AI)
- Academic year: Fourth Year
- Course: Computer Perception
- Instructor: Dr. Mahmoud Darar
- Teaching Assistant / Supervisor: Alaa Nagi
- Team Leader: Mahmoud Ibrahim Eldesouky Ali

## Project Overview

Face Filter Studio is a real-time computer-vision application built with Python, OpenCV, and MediaPipe. It uses a webcam to detect a face, estimate facial landmarks, and apply overlays and image effects to live frames. The application is controlled through keyboard shortcuts in an OpenCV preview window and does not require a separate GUI framework.

## Main Features

### Face Detection and Landmarks
- Detects a face in the current camera frame.
- Estimates facial landmarks and derives anchor points for the eyes, nose, mouth, and chin.

### Virtual Eyewear
- Sunglasses (`1`)
- Classic glasses (`2`)
- Modern glasses (`3`)

### Facial Hair Overlays
- Beard (`4`)
- Mustache (`5`)
- Stubble (`6`)

### Creative AR Effects
- Neon face lines (`7`)
- Freckles (`8`)
- Face paint (`9`)
- Cyberpunk effect (`C`)

### Image Processing
- Black and white (`B`)
- Sepia (`P`)
- Skin smoothing (`M`)
- Brightness and contrast helper functions are available in `effects.py`.

### Photo Capture and Video Recording
- Capture the currently processed frame as a PNG image (`S`).
- Start and stop video recording (`R`).
- Captured images and videos are saved under `captures/photos/` and `captures/videos/`. These folders are created automatically when needed.

### General Controls
- Reset the active face filter and image effects (`0`).
- Exit the application (`Q`).

## Technologies and Requirements

- Python 3.12
- MediaPipe 0.10.35
- OpenCV Contrib 5.1.0.95
- NumPy 2.5.5

Exact dependency versions are listed in `requirements.txt`. The MediaPipe Face Landmarker model, `face_landmarker.task`, is included in the project root.

## Installation (Windows PowerShell)

Open a terminal in the project root and run each command separately:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation in the current terminal session, run the following command once, then activate the environment again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## Run the Application

From the project root, with `.venv` active:

```powershell
python main.py
```

The default camera index is `0`. Close other applications that may be using the webcam before launching the project. Click the OpenCV preview window before using keyboard shortcuts.

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `1` | Sunglasses |
| `2` | Classic glasses |
| `3` | Modern glasses |
| `4` | Beard |
| `5` | Mustache |
| `6` | Stubble |
| `7` | Neon face lines |
| `8` | Freckles |
| `9` | Face paint |
| `C` | Cyberpunk effect |
| `B` | Black and white |
| `P` | Sepia |
| `M` | Skin smoothing |
| `S` | Capture photo |
| `R` | Start / stop video recording |
| `0` | Reset active effects |
| `Q` | Exit |

## Project Structure

```text
Face_Filter_Studio/
├── main.py
├── camera.py
├── face_detection.py
├── filter_overlay.py
├── eyewear_filters.py
├── facial_hair_filters.py
├── creative_filters.py
├── effects.py
├── controls.py
├── capture.py
├── face_landmarker.task
├── assets/
│   ├── eyewear/
│   └── facial_hair/
├── captures/                 # created automatically at runtime
│   ├── photos/
│   └── videos/
├── tests/
├── Test_Data/
├── requirements.txt
├── team.txt
├── Report.pdf
└── README.md
```

## Tests and Test Data

This is a live webcam application, not a model-training project. It does not train a custom classifier or require a labeled training dataset. Test inputs consist of live webcam frames, face-present and face-absent scenarios, and keyboard commands. Test procedures, expected results (answer key), and recorded manual verification status are provided in `Test_Data/`. Interactive webcam smoke-test scripts are available in `tests/`.

Run a test script from the project root, for example:

```powershell
python tests\test_facial_hair_live.py
```

Press `Q` in the preview window to close a live test. Run only one camera test at a time.

## Team Members and Responsibilities

See `team.txt` for the full team roster, academic names, part numbers, and task assignments.

## Current Status

The team integrated and manually tested the camera pipeline, face landmarks, face overlays, eyewear, facial-hair overlays, creative effects, image-processing effects, keyboard controls, photo capture, and video recording on the development machine. Camera availability and video-codec support may vary across computers.

---

**Project:** Face Filter Studio
**Team:** 14
**Course:** Computer Perception
**Category:** Computer Vision / Real-Time Face Filtering
