"""Compare the Python coach and the browser hand model on still photos."""
import glob
import json
import os
import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from asl_coach_experiment import hand_features
from asl_coach_live import judge, landmarks_from_result, load_config, load_references, prepare_frame

DATA = os.path.join(ROOT, "data_midterm")
TASK = os.path.join(ROOT, "web", "vendor", "mediapipe", "hand_landmarker.task")
OUT = "/tmp/asl_parity_landmarks.json"


def first_photos(letter, limit):
    folder = os.path.join(DATA, letter)
    files = sorted(glob.glob(os.path.join(folder, "*.jpg")))
    return files[:limit]


def task_points(result, width, height):
    if not result.hand_landmarks:
        return None, 0.0
    hand = result.hand_landmarks[0]
    pts = np.array([[p.x * width, p.y * height, p.z * width] for p in hand], dtype=np.float64)
    score = 0.0
    if result.handedness and result.handedness[0]:
        score = float(result.handedness[0][0].score)
    return pts, score


def main():
    letters = sorted(name for name in os.listdir(DATA) if len(name) == 1 and os.path.isdir(os.path.join(DATA, name)))
    legacy = mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.5,
    )
    tasks = HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=TASK),
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    ))
    refs, _counts = load_references()
    policy = load_config()
    rows = []
    for letter in letters:
        for path in first_photos(letter, 8):
            bgr = cv2.imread(path)
            if bgr is None:
                continue
            rgb = prepare_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if rgb is None:
                continue
            detected = legacy.process(rgb)
            pts, score = landmarks_from_result(detected, rgb.shape[1], rgb.shape[0])
            if pts is None:
                continue
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            task = tasks.detect(image)
            task_pts, task_score = task_points(task, rgb.shape[1], rgb.shape[0])
            feat = hand_features(pts)
            repeated = np.repeat(feat.reshape(1, -1), 15, axis=0)
            state, hint = judge(
                repeated,
                refs[letter],
                z_thresh=float(policy["z_thresh"]),
                persist_k=int(policy["persist_k"]),
                sigma=float(policy["sigma"]),
                min_frames=1,
            )
            rows.append({
                "letter": letter,
                "file": os.path.basename(path),
                "width": int(rgb.shape[1]),
                "height": int(rgb.shape[0]),
                "python_score": score,
                "python_state": state,
                "python_finger": None if hint is None else hint[0],
                "python_direction": None if hint is None else hint[1],
                "python_landmarks": pts.tolist(),
                "python_curl": feat.tolist(),
                "task_score": task_score,
                "task_landmarks": None if task_pts is None else task_pts.tolist(),
            })
            break
    legacy.close()
    tasks.close()
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(rows, handle)
    print(f"Wrote {len(rows)} photos to {OUT}")


if __name__ == "__main__":
    main()
