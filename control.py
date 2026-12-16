"""Step 3: control the computer. p pauses, q quits."""
import platform
import time
from collections import deque

import cv2
import joblib
import numpy as np
import pyautogui

from hand import MODEL, HandTracker, features, label, open_camera, read

CONFIDENCE = 0.85   # ignore predictions below this
STABLE = 5          # frames that must agree
SMOOTH = 0.35       # 0-1, lower = smoother but slower cursor
MARGIN = 0.2        # outer part of the camera view mapped to screen edges
SCROLL = 120 if platform.system() == "Windows" else 3

pyautogui.PAUSE = 0
screen = np.array(pyautogui.size())

if not MODEL.exists():
    raise SystemExit("No model yet. Run train.py first.")
model = joblib.load(MODEL)
tracker, cam = HandTracker(), open_camera()

history = deque(maxlen=STABLE)
current, dragging, paused = "idle", False, False
cursor = np.array(pyautogui.position(), dtype=float)
last_scroll = 0.0


def release():
    global dragging
    if dragging:
        pyautogui.mouseUp()
        dragging = False


try:
    while True:
        frame = read(cam)
        points = tracker.find(frame)
        guess, score = "idle", 0.0
        if points is not None:
            probs = model.predict_proba([features(points, frame.shape)])[0]
            score = probs.max()
            if score >= CONFIDENCE:
                guess = model.classes_[probs.argmax()]

        history.append(guess)
        previous = current
        if len(history) == STABLE and len(set(history)) == 1:
            current = guess
        if points is None or paused:
            current = "idle"
            history.clear()

        if current != "drag":
            release()

        if not paused and points is not None:
            if current in ("move", "drag"):
                # Index knuckle moves less than the fingertip during gestures
                pos = np.clip((points[5, :2] - MARGIN) / (1 - 2 * MARGIN), 0, 1)
                target = np.clip(pos * screen, 3, screen - 4)
                cursor += SMOOTH * (target - cursor)
                if current == "drag" and not dragging:
                    pyautogui.mouseDown()
                    dragging = True
                pyautogui.moveTo(*cursor)
            elif current == "left_click" and previous != current:
                pyautogui.click()
            elif current == "right_click" and previous != current:
                pyautogui.rightClick()
            elif current.startswith("scroll") and time.time() - last_scroll > 0.1:
                pyautogui.scroll(SCROLL if current == "scroll_up" else -SCROLL)
                last_scroll = time.time()

        h, w = frame.shape[:2]
        cv2.rectangle(frame, (int(w * MARGIN), int(h * MARGIN)),
                      (int(w * (1 - MARGIN)), int(h * (1 - MARGIN))),
                      (255, 0, 0), 2)
        label(frame, "PAUSED" if paused else f"{current}  {score:.0%}")
        cv2.imshow("Gesture control", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            paused = not paused
except pyautogui.FailSafeException:
    print("Fail-safe triggered (mouse in a screen corner). Stopped.")
finally:
    pyautogui.FAILSAFE = False
    release()
    cam.release()
    cv2.destroyAllWindows()
