"""Shared code: webcam, hand landmark detection, ML features."""
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).parent
DATA = ROOT / "gestures.csv"
MODEL = ROOT / "gesture_model.joblib"
TASK = ROOT / "hand_landmarker.task"
TASK_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task")

GESTURES = ["move", "left_click", "right_click", "drag",
            "scroll_up", "scroll_down", "idle"]


class HandTracker:
    def __init__(self):
        if not TASK.exists():
            print("Downloading hand model (first run only)...")
            urllib.request.urlretrieve(TASK_URL, TASK)
        self.detector = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=TASK.read_bytes()),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.6,
                min_tracking_confidence=0.6))
        self.last_ms = 0

    def find(self, frame):
        """Return a (21, 3) array of landmarks, or None. Also draws them."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.last_ms = max(self.last_ms + 1, int(time.monotonic() * 1000))
        result = self.detector.detect_for_video(image, self.last_ms)
        if not result.hand_landmarks:
            return None
        points = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]])
        h, w = frame.shape[:2]
        for x, y, _ in points:
            cv2.circle(frame, (int(x * w), int(y * h)), 4, (0, 255, 0), -1)
        return points


def features(points, shape):
    """Make landmarks independent of hand position and distance to camera."""
    h, w = shape[:2]
    p = (points - points[0]) * [w, h, w]          # wrist is the origin
    size = np.linalg.norm(p[9, :2]) or 1.0        # wrist to middle knuckle
    return (p / size).flatten()


def open_camera():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise SystemExit("Could not open the webcam.")
    return cam


def read(cam):
    ok, frame = cam.read()
    if not ok:
        raise SystemExit("Webcam stopped sending frames.")
    return cv2.flip(frame, 1)                     # mirror view


def label(frame, text, row=0):
    cv2.putText(frame, text, (10, 30 + 30 * row),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
