# Hand Gesture-Based Computer Control

Webcam -> MediaPipe (21 hand landmarks) -> neural network -> mouse actions

## Setup (Python 3.10-3.12 recommended)
    pip install -r requirements.txt

## Run
    python collect.py   # record gestures
    python train.py     # train the model
    python control.py   # control the computer

## Suggested gestures
| Key | Gesture     | Hand shape              |
|-----|-------------|-------------------------|
| 1   | move        | index finger up         |
| 2   | left_click  | thumb-index pinch       |
| 3   | right_click | index + middle up       |
| 4   | drag        | fist                    |
| 5   | scroll_up   | thumbs up               |
| 6   | scroll_down | thumbs down             |
| 7   | idle        | open palm, relaxed hand |

While recording, vary the distance and angle slightly. Include in-between
hand shapes under `idle` to reduce accidental clicks.
Delete gestures.csv to start over.

## Stop
Press q in the video window, or push your physical mouse into a screen corner.
The p and q keys only work while the video window is focused.

## Troubleshooting
- macOS: allow Camera and Accessibility access for your terminal.
- Linux: mouse control needs an X11 session, not Wayland.
- Wrong camera: change VideoCapture(0) to 1 in hand.py.
