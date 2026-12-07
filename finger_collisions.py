"""Detects when a thumb touches another fingertip, on the same hand or the
other hand, and prints and draws each new touch. This is the building
block behind gesture_control.py. Press Esc to quit.
"""
import cv2
import mediapipe as mp
import numpy as np

import sys

# Camera to use. Pass another index on the command line, e.g.  python finger_collisions.py 1
CAMERA_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 0

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

FINGERTIPS = {
    "THUMB":  4,
    "INDEX":  8,
    "MIDDLE": 12,
    "RING":   16,
    "PINKY":  20,
}

COLLISION_THRESHOLD = 30  # pixels


def fingertip_positions(landmarks, w, h):
    return {
        name: (int(landmarks[idx].x * w), int(landmarks[idx].y * h))
        for name, idx in FINGERTIPS.items()
    }


def detect_collisions(hands_data):
    collisions = set()
    for label1, tips1 in hands_data:
        thumb = tips1["THUMB"]
        for label2, tips2 in hands_data:
            for fname, pos in tips2.items():
                if fname == "THUMB":
                    continue
                if np.hypot(thumb[0] - pos[0], thumb[1] - pos[1]) < COLLISION_THRESHOLD:
                    collisions.add(f"{label1} THUMB - {label2} {fname}")
    return collisions


cap = cv2.VideoCapture(CAMERA_INDEX)
prev_collisions = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    hands_data = []
    if result.multi_hand_landmarks:
        for idx, lm in enumerate(result.multi_hand_landmarks):
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            raw_label = result.multi_handedness[idx].classification[0].label
            label = "Left" if raw_label == "Right" else "Right"  # mirror correction
            tips = fingertip_positions(lm.landmark, w, h)
            hands_data.append((label, tips))
            for name, (x, y) in tips.items():
                cv2.circle(frame, (x, y), 7, (0, 255, 0), -1)

    collisions = detect_collisions(hands_data)

    for c in collisions - prev_collisions:
        print(c)
    prev_collisions = collisions

    for i, c in enumerate(collisions):
        cv2.putText(frame, c, (10, 30 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

    cv2.imshow("Finger Collision Detector", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
