# Face Filter Studio

## Project Overview

Face Filter Studio is a real-time Computer Vision application developed using Python, OpenCV, and MediaPipe.

The application uses a webcam to detect faces, identify facial landmarks, and apply different filters and visual effects in real time.

Users can control the application using keyboard shortcuts without requiring a graphical user interface.

## Main Features

### 1. Face Detection
- Real-time face detection.
- Facial landmark detection.
- Identification of eyes, nose, mouth, and chin.

### 2. Virtual Eyewear Filters
- Sunglasses.
- Classic Glasses.
- Modern Glasses.

### 3. Facial Hair Filters
- Beard.
- Mustache.
- Stubble.

### 4. Creative AR Face Effects
- Neon Face Lines.
- Freckles.
- Face Paint.
- Cyberpunk Effect.

### 5. Image Processing Effects
- Black & White.
- Sepia.
- Skin Smoothing.
- Brightness and contrast adjustment functions.

### 6. Photo Capture & Video Recording
- Capture photos with applied filters.
- Save captured images as PNG files.
- Record videos with applied filters.
- Start and stop video recording.
- Save recorded videos to the computer.

### 7. Keyboard Controls
Users can control filters, effects, photo capture, and video recording through keyboard shortcuts.

## Technologies Used

- Python 3.12
- OpenCV
- MediaPipe
- NumPy

## Project Structure

```text
Face_Filter_Studio/
│
├── main.py
├── camera.py
├── face_detection.py
├── filter_overlay.py
│
├── eyewear_filters.py
├── facial_hair_filters.py
├── creative_filters.py
├── effects.py
├── controls.py
├── capture.py
│
├── face_landmarker.task
│
├── assets/
│   ├── eyewear/
│   └── facial_hair/
│
├── captures/
│   ├── photos/
│   └── videos/
│
├── tests/
├── requirements.txt
└── README.md
```

## Installation

### 1. Install Python

Install Python 3.12.

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Required Libraries

```bash
python -m pip install -r requirements.txt
```

## How to Run

Run the main application:

```bash
python main.py
```

The webcam will open automatically.

## Keyboard Controls

| Key | Function |
|---|---|
| 1 | Sunglasses |
| 2 | Classic Glasses |
| 3 | Modern Glasses |
| 4 | Beard |
| 5 | Mustache |
| 6 | Stubble |
| 7 | Neon Face Lines |
| 8 | Freckles |
| 9 | Face Paint |
| C | Cyberpunk |
| B | Black & White |
| P | Sepia |
| M | Skin Smoothing |
| 0 | Reset Filters |
| S | Capture Photo |
| R | Start / Stop Video Recording |
| Q | Exit Application |

## Output Files

Captured photos and recorded videos are saved automatically inside:

```text
captures/
├── photos/
└── videos/
```

## Face Landmarker Model

The project requires the `face_landmarker.task` model file.

Keep this file in the main project directory, next to `face_detection.py`.

## Team Responsibilities

- Mahmoud: Team Leader & Main Integration.
- Ahmed: Camera & Video Processing.
- Manar: Face Detection & Facial Landmarks.
- Madonna: Filter Positioning & Overlay System.
- Engy: Virtual Eyewear Filters.
- Asmaa: Facial Hair Filters.
- Mayfal: Creative AR Face Effects.
- Abdelrahman: Image Processing & Visual Effects.
- Sandy: Keyboard Controls & Filter Selection.
- Moaz: Photo Capture & Video Recording.

## Project Status

All ten team tasks have been integrated into the main application.

The main camera, face detection, facial filters, creative effects, image processing, keyboard controls, photo capture, and video recording have been tested.

---

**Project:** Face Filter Studio  
**Category:** Computer Perception / Computer Vision