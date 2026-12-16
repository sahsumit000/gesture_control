"""Step 1: record training samples. Keys 1-7 record, q quits."""
import csv
from collections import Counter

import cv2
from hand import DATA, GESTURES, HandTracker, features, label, open_camera, read

SAMPLES = 200

counts = Counter()
if DATA.exists():
    with DATA.open() as f:
        counts.update(row[0] for row in csv.reader(f))

tracker, cam = HandTracker(), open_camera()
recording, left = None, 0

with DATA.open("a", newline="") as f:
    writer = csv.writer(f)
    while True:
        frame = read(cam)
        points = tracker.find(frame)
        if recording and points is not None:
            writer.writerow([recording, *features(points, frame.shape)])
            counts[recording] += 1
            left -= 1
            if left == 0:
                recording = None
        for i, name in enumerate(GESTURES):
            label(frame, f"{i + 1}: {name} ({counts[name]})", i)
        if recording:
            label(frame, f"RECORDING {recording}: {left} left", len(GESTURES))
        cv2.imshow("Collect gestures", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if ord("1") <= key < ord("1") + len(GESTURES):
            recording, left = GESTURES[key - ord("1")], SAMPLES

cam.release()
cv2.destroyAllWindows()
