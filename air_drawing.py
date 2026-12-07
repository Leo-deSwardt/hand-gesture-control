"""Draw in the air with your index finger.

Point with one finger to draw on a canvas window (left hand blue, right
hand red). Give a thumbs up to clear the canvas. The finger movement is
smoothed and scaled so small hand motions cover the whole canvas.
Press c to clear or q to quit.
"""
import cv2
import mediapipe as mp
import time
import os
import warnings
import logging
import math
import numpy as np

import sys

# Camera to use. Pass another index on the command line, e.g.  python air_drawing.py 1
CAMERA_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 0

# Suppress TensorFlow / Mediapipe / Python warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
logging.getLogger("mediapipe").setLevel(logging.ERROR)

# === Global Settings ===
SMOOTHNESS = 0.1  # Higher = smoother, slower response
LEFT_COLOR = (255, 0, 0)   # Blue (BGR format)
RIGHT_COLOR = (0, 0, 255)  # Red (BGR format)
MOTION_SCALER = 2.5  # Multiplies finger movement distance

class HandTracker:
    def __init__(self, max_hands=2, detection_conf=0.7, tracking_conf=0.7):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf
        )
        self.prev_time = 0
        self.curr_time = 0
        self.FINGER_TIPS = [4, 8, 12, 16, 20]

    def get_finger_states(self, hand_landmarks, hand_label):
        lm = hand_landmarks.landmark
        fingers = []

        # Thumb
        if hand_label == "Right":
            fingers.append(1 if lm[4].x < lm[3].x else 0)
        else:
            fingers.append(1 if lm[4].x > lm[3].x else 0)

        # Other fingers
        for tip in [8, 12, 16, 20]:
            fingers.append(1 if lm[tip].y < lm[tip - 2].y else 0)
        return fingers

    def recognize_gesture(self, fingers):
        gestures = {
            (1, 1, 1, 1, 1): "Open Hand",
            (0, 0, 0, 0, 0): "Fist",
            (1, 0, 0, 0, 0): "Thumbs Up",
            (0, 1, 0, 0, 0): "Pointing",
            (0, 1, 1, 0, 0): "Peace Sign",
            (1, 1, 0, 0, 1): "Spider Man",
            (1, 0, 0, 1, 1): "Spider Man",
        }
        return gestures.get(tuple(fingers), "-")

    def process_frame(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        return results

    def draw_fps(self, frame):
        self.curr_time = time.time()
        fps = 1 / (self.curr_time - self.prev_time) if self.curr_time != self.prev_time else 0
        self.prev_time = self.curr_time
        cv2.putText(frame, f'FPS: {int(fps)}', (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

def smooth_point(prev_point, new_point):
    if prev_point is None:
        return new_point
    x = int(prev_point[0] + (new_point[0] - prev_point[0]) * SMOOTHNESS)
    y = int(prev_point[1] + (new_point[1] - prev_point[1]) * SMOOTHNESS)
    return (x, y)

def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    tracker = HandTracker()

    # Create blank black canvas
    canvas_width, canvas_height = 800, 600
    canvas = np.full((canvas_height, canvas_width, 3), (0, 0, 0), dtype=np.uint8)
    canvas_center = (canvas_width // 2, canvas_height // 2)

    # Track drawing state and previous points independently for each hand
    drawing = {"Left": False, "Right": False}
    prev_points = {"Left": canvas_center, "Right": canvas_center}

    while True:
        success, frame = cap.read()
        if not success:
            break

        # Mirror the webcam for natural movement (optional)
        # frame = cv2.flip(frame, 1)

        results = tracker.process_frame(frame)
        tracker.draw_fps(frame)

        y0 = 80
        dy = 25
        left_info = right_info = None

        if results.multi_hand_landmarks and results.multi_handedness:
            for i, (hand_landmarks, handedness) in enumerate(
                zip(results.multi_hand_landmarks, results.multi_handedness)
            ):
                # Swap hand labels due to mirrored camera if needed
                label = handedness.classification[0].label
                label = "Left" if label == "Right" else "Right"

                tracker.mp_drawing.draw_landmarks(
                    frame, hand_landmarks, tracker.mp_hands.HAND_CONNECTIONS
                )

                # Finger states & gesture recognition
                fingers = tracker.get_finger_states(hand_landmarks, label)
                gesture = tracker.recognize_gesture(fingers)

                # Display gesture and fingers on webcam
                text = f"{label} Hand: {gesture} | Fingers: {tuple(fingers)}"
                cv2.putText(
                    frame,
                    text,
                    (10, y0 + i * dy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )

                # Store info for console output
                if label == "Left":
                    left_info = f"Left: {gesture} {tuple(fingers)}"
                elif label == "Right":
                    right_info = f"Right: {gesture} {tuple(fingers)}"

                # Get index finger tip
                index_tip = hand_landmarks.landmark[8]

                # === Center-based motion scaling ===
                cam_x = index_tip.x
                cam_y = index_tip.y
                center_x = canvas_width // 2
                center_y = canvas_height // 2
                x = int(center_x + (cam_x - 0.5) * canvas_width * MOTION_SCALER)
                y = int(center_y + (cam_y - 0.5) * canvas_height * MOTION_SCALER)

                # Keep coordinates within canvas bounds
                x = max(0, min(canvas_width - 1, x))
                y = max(0, min(canvas_height - 1, y))

                # Smooth the finger position
                smoothed_point = smooth_point(prev_points[label], (x, y))

                # Drawing logic
                if gesture == "Thumbs Up":
                    # Clear canvas
                    canvas[:] = (0,0,0)
                    prev_points = {"Left": canvas_center, "Right": canvas_center}
                    drawing = {"Left": False, "Right": False}
                    continue
                elif gesture == "Pointing":
                    if not drawing[label]:
                        drawing[label] = True
                        prev_points[label] = canvas_center
                    else:
                        if prev_points[label] is not None:
                            color = LEFT_COLOR if label == "Left" else RIGHT_COLOR
                            cv2.line(canvas, prev_points[label], smoothed_point, color, 3)
                        prev_points[label] = smoothed_point
                else:
                    drawing[label] = False
                    prev_points[label] = canvas_center

        # Print both hands on the same console line
        if left_info or right_info:
            print(f"\r{left_info or 'Left: -'} | {right_info or 'Right: -'}", end="")

        # Show webcam and drawing canvas
        cv2.imshow("Hand Tracker", frame)
        cv2.imshow("Drawing Canvas", canvas)

        key = cv2.waitKey(5) & 0xFF
        if key == ord("c"):  # Clear canvas
            canvas[:] = (0, 0, 0)
            prev_points = {"Left": canvas_center, "Right": canvas_center}
        elif key == ord("q"):  # Quit
            break

    print()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
