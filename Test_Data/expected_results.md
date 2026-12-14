# Test Data and Expected Results

## Test-data description

Face Filter Studio is a real-time webcam application. It does not train a custom classifier or require a labeled training dataset. Therefore, the project's test data consists of reproducible live-webcam scenarios and keyboard inputs rather than a static folder of labeled face images. The face landmark model used at runtime is the included `face_landmarker.task` asset.

The accompanying `test_cases.csv` contains each test stimulus, the expected correct result (answer key), and the verification status recorded during the team's integration work.

## How to run

1. Install dependencies using `python -m pip install -r requirements.txt`.
2. Connect a working webcam.
3. Run `python main.py` from the project root.
4. Click the OpenCV preview window so it receives keyboard input.
5. Execute the test procedure in the CSV and compare the observed behavior with the expected result.

## Correct keyboard answer key

| Key | Expected command / result |
|---|---|
| 1 | `sunglasses` |
| 2 | `classic_glasses` |
| 3 | `modern_glasses` |
| 4 | `beard` |
| 5 | `mustache` |
| 6 | `stubble` |
| 7 | `neon_face_lines` |
| 8 | `freckles` |
| 9 | `face_paint` |
| C | `cyberpunk` |
| B | `black_white` |
| P | `sepia` |
| M | `skin_smoothing` |
| 0 | `reset` |
| S | `capture_photo` |
| R | `toggle_recording` |
| Q | `exit` |

## Interpretation of status

`Passed` indicates that the behavior was observed and confirmed during the team's integration/testing sessions as recorded in the project conversation and console outputs. `Not separately recorded` means no specific standalone test result was recorded for that scenario; its expected result is provided as the correct result to verify.
