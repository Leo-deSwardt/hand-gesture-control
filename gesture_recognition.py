"""Recognises hand gestures from a webcam with MediaPipe.

Each finger is read as up (1) or down (0) and the pattern is matched to a
gesture: open hand, fist, thumbs up, pointing, peace sign and Spider-Man.
Press q to quit.
"""
import cv2
import mediapipe as mp
import time
import sys
import os
import warnings
import logging
import math


# Camera to use. Pass another index on the command line, e.g.  python gesture_recognition.py 1
CAMERA_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 0

# Suppress TensorFlow / Mediapipe / Python warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
logging.getLogger("mediapipe").setLevel(logging.ERROR)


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

    def estimate_rotation(self, hand_landmarks):
        """
        Estimate hand rotation: pitch, yaw, roll (degrees)
        Pitch: up/down tilt
        Yaw: left/right rotation
        Roll: rotation along wrist axis
        """
        lm = hand_landmarks.landmark

        # Vector from wrist to middle finger MCP
        wrist = lm[0]
        mcp = lm[9]

        dx = mcp.x - wrist.x
        dy = mcp.y - wrist.y
        dz = mcp.z - wrist.z

        # Pitch: rotation up/down (y-axis)
        pitch = math.degrees(math.atan2(dy, dz))
        # Yaw: rotation left/right (x-axis)
        yaw = math.degrees(math.atan2(dx, dz))
        # Roll: rotation along the wrist (x-y plane)
        roll = math.degrees(math.atan2(dy, dx))

        return pitch, yaw, roll

    def process_frame(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        current_gestures = {"Left": "-", "Right": "-"}
        rotations = {"Left": (0, 0, 0), "Right": (0, 0, 0)}

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = handedness.classification[0].label  # 'Left' or 'Right'
                self.mp_drawing.draw_landmarks(
                    frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                fingers = self.get_finger_states(hand_landmarks, label)
                gesture = self.recognize_gesture(fingers)
                current_gestures[label] = gesture

                pitch, yaw, roll = self.estimate_rotation(hand_landmarks)
                rotations[label] = (pitch, yaw, roll)

        return frame, current_gestures, rotations

    def draw_fps(self, frame):
        self.curr_time = time.time()
        fps = 1 / (self.curr_time - self.prev_time) if self.curr_time != self.prev_time else 0
        self.prev_time = self.curr_time
        cv2.putText(frame, f'FPS: {int(fps)}', (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    tracker = HandTracker()

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = tracker.hands.process(frame_rgb)
        tracker.draw_fps(frame)

        y0 = 80
        dy = 25

        hand_data = {}  # store finger arrays for console display

        if results.multi_hand_landmarks and results.multi_handedness:
            for i, (hand_landmarks, handedness) in enumerate(zip(results.multi_hand_landmarks, results.multi_handedness)):
                label = handedness.classification[0].label  # 'Left' or 'Right'
                tracker.mp_drawing.draw_landmarks(
                    frame, hand_landmarks, tracker.mp_hands.HAND_CONNECTIONS)

                fingers = tracker.get_finger_states(hand_landmarks, label)
                gesture = tracker.recognize_gesture(fingers)
                hand_data[label] = fingers

                # Display finger array on the video
                text = f"{label} Hand: {gesture} | Fingers: {tuple(fingers)}"
                cv2.putText(frame, text, (10, y0 + i * dy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Display results in the console
        if hand_data:
            left = hand_data.get("Left", None)
            right = hand_data.get("Right", None)

            left_txt = f"Left Hand: {tuple(left)}" if left else "Left Hand: -"
            right_txt = f"Right Hand: {tuple(right)}" if right else "Right Hand: -"

            print(f"{left_txt} | {right_txt}")

        cv2.imshow("Hand Tracker", frame)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()



if __name__ == "__main__":
    main()
