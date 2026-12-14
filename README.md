# ASL Fingerspelling Coach

A webcam coach for static ASL fingerspelling letters. MediaPipe Hands finds the hand, each finger's curl is compared with photos of a correct sign, and the coach says which finger to straighten or curl. J and Z are motion letters and are not included.

Reference photos live in `data_midterm/<LETTER>/`.

## Setup

This folder does not include `.venv`. From the project folder, with Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead of `source .venv/bin/activate`.

## Run the coach

```bash
source .venv/bin/activate
python asl_coach_app.py
```

Open http://127.0.0.1:7860, pick a letter, and press the round record button on the camera. The same rule can check an uploaded still photo.

The first launch builds `cache/landmarks_midterm.npz` and `references.json` from the photos if those files are not already there.
