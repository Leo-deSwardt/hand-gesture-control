# Hand Gesture Control

Computer vision experiments that turn a normal webcam into a hand controller. Built with **MediaPipe** hand tracking and **OpenCV**, these scripts read 21 points on each hand in real time and use them to recognise gestures, control the computer, draw in the air and drive a 3D scene.

I built these to learn practical computer vision for robotics, where tracking a human hand is the first step to safe human-robot interaction.

## The scripts

| Script | What it does |
| --- | --- |
| `gesture_control.py` | Control volume, screen brightness and the mouse cursor with finger touches. A safety gate means both hands must be open for 3 seconds before any command works. |
| `gesture_recognition.py` | Reads each finger as up or down and names the gesture: open hand, fist, thumbs up, pointing, peace sign and Spider-Man. |
| `air_drawing.py` | Point with one finger to draw on a canvas. Each hand draws in its own colour and a thumbs up clears it. |
| `hand_3d_visualizer.py` | Each hand moves and rotates a cube in a live 3D OpenGL scene. Make a fist to drop a block. |
| `finger_collisions.py` | Detects when a thumb touches any other fingertip on either hand. This is the building block for gesture control. |

## How it works

```mermaid
flowchart LR
    Cam["Webcam frame"] --> MP["MediaPipe Hands<br/>21 landmarks per hand"]
    MP --> F["Finger states<br/>tip above joint = up"]
    MP --> D["Fingertip distances<br/>thumb touches finger"]
    MP --> R["Wrist position and<br/>pitch, yaw, roll"]
    F --> G["Gesture names<br/>air drawing"]
    D --> C["Volume, brightness,<br/>cursor"]
    R --> V["3D cubes in OpenGL"]
```

Some of the details I worked out along the way:

- **Finger up or down.** A finger counts as up when its tip is higher in the image than the joint two points below it. The thumb uses the x axis instead because it bends sideways.
- **Touch detection.** The distance between the thumb tip and each fingertip is checked every frame. Below a small threshold it counts as a touch.
- **No accidental commands.** Gesture control stays locked until both hands are held fully open for 3 seconds. It locks again after 10 seconds or when a hand leaves the view.
- **Smooth movement.** The drawing and 3D scripts use an exponential smoothing filter so jitter in the tracking does not show up as shaky lines or cubes.
- **Mirrored cameras.** MediaPipe labels hands as if the image is mirrored, so the scripts swap left and right where needed.
- **Responsive 3D view.** In the 3D visualiser the webcam runs on its own thread and shares data with the OpenGL view through a lock.

## Setup

Requirements: Python 3.12 or lower (for MediaPipe 0.10.14) and a webcam. `gesture_control.py` is Windows only.

```
git clone https://github.com/Leo-deSwardt/hand-gesture-control.git
cd hand-gesture-control
pip install -r requirements.txt
```

Run any script. Add a number to pick a different camera:

```
python gesture_recognition.py
python air_drawing.py 1
```

## Controls

- `gesture_control.py`: hold both hands open for 3 seconds, then left thumb to index or middle for volume up or down, right thumb to index or middle for brightness, and right index finger alone to move the cursor. Esc quits.
- `air_drawing.py`: point to draw, thumbs up or **c** clears, **q** quits.
- `gesture_recognition.py` and `hand_3d_visualizer.py`: **q** quits.
- `finger_collisions.py`: Esc quits.

## Built with

Python, MediaPipe, OpenCV, NumPy, PyQtGraph (OpenGL), PyAutoGUI and pycaw.

## Author

**Leo de Swardt** · Robotics and AI graduate · [GitHub](https://github.com/Leo-deSwardt) · [LinkedIn](https://www.linkedin.com/in/leo-de-swardt-14a83b422)
