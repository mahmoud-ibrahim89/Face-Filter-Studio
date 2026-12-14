# Test Scripts

These are interactive webcam smoke tests, not automated unit tests. Run them from the project root with the project's virtual environment active. Each script opens the webcam; close the preview with `Q`. Only run one camera test at a time.

Examples:

```powershell
python tests\test_face_detection.py
python tests\test_overlay_live.py
python tests\test_eyewear_live.py
python tests\test_facial_hair_live.py
python tests\test_creative_live.py
python tests\test_effects_live.py
python tests\test_controls_live.py
```

The overlay test resolves image assets from the project root. The facial-hair test uses the same key mapping as the main application: `4=Beard`, `5=Mustache`, and `6=Stubble`.

For the integrated application, run `python main.py` from the project root.
