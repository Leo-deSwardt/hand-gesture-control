"""Controls the computer with hand gestures.

Hold both hands open for 3 seconds to turn on command mode (so normal
hand movement never triggers anything by accident). While it is on:
  Left thumb + left index    volume up
  Left thumb + left middle   volume down
  Right thumb + right index  brightness up
  Right thumb + right middle brightness down
  Right index finger only    moves the mouse cursor
Command mode turns off after 10 seconds or when a hand leaves the view.
Press Esc to quit. Windows only (volume control uses pycaw).
"""
import cv2
import mediapipe as mp
import numpy as np
import time
import screen_brightness_control as sbc
import pyautogui

import sys

# Camera to use. Pass another index on the command line, e.g.  python gesture_control.py 1
CAMERA_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 0

screen_w, screen_h = pyautogui.size()


# ---------------- Global durations ----------------
OPEN_HAND_DURATION = 3      # Seconds both hands must be open to activate command mode
COMMAND_MODE_DURATION = 10  # Seconds command mode remains active
COLLISION_THRESHOLD = 0.05  # Threshold distance for collisions
VOLUME_STEP = 0.1           # Volume change per gesture
# ---------------------------------------------------

# ---------------- Volume setup --------------------
from ctypes import POINTER, cast
from comtypes import CLSCTX_ALL, CoCreateInstance, GUID
from pycaw.pycaw import IAudioEndpointVolume, IMMDeviceEnumerator

# Define constants manually
eRender = 0
eMultimedia = 1

# CLSID for MMDeviceEnumerator
CLSID_MMDeviceEnumerator = GUID('{BCDE0395-E52F-467C-8E3D-C4579291692E}')

# Create the device enumerator COM object
enumerator = CoCreateInstance(
    CLSID_MMDeviceEnumerator,
    IMMDeviceEnumerator,
    clsctx=CLSCTX_ALL
)

# Get default audio endpoint
device = enumerator.GetDefaultAudioEndpoint(eRender, eMultimedia)

# Activate the endpoint volume interface
volume_interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = cast(volume_interface, POINTER(IAudioEndpointVolume))

# Volume helper functions
def get_volume():
    return volume.GetMasterVolumeLevelScalar()

def set_volume(val):
    val = max(0.0, min(val, 1.0))
    volume.SetMasterVolumeLevelScalar(val, None)

def increase_volume(step=0.01):
    set_volume(get_volume() + step)
    print(f"Volume: {int(get_volume()*100)}%")

def decrease_volume(step=0.01):
    set_volume(get_volume() - step)
    print(f"Volume: {int(get_volume()*100)}%")

# ---------------------------------------------------
#--------------screen brightness setup ----------------
def increase_brightness(step=5):
    current_brightness = sbc.get_brightness()[0]
    new_brightness = min(100, current_brightness + step)
    sbc.set_brightness(new_brightness)
    print(f"Brightness: {new_brightness}%")
def decrease_brightness(step=5):
    current_brightness = sbc.get_brightness()[0]
    new_brightness = max(0, current_brightness - step)
    sbc.set_brightness(new_brightness)
    print(f"Brightness: {new_brightness}%")

#-------------------------------------------------------
#------------------curser control setup -------------------
def is_pointer_gesture(hand_landmarks):
    """Return True if index finger up, others folded."""
    # Tip and PIP IDs
    index_tip = 8
    index_pip = 6

    # Check index finger is up
    index_up = hand_landmarks.landmark[index_tip].y < hand_landmarks.landmark[index_pip].y

    # Check middle, ring, pinky DOWN
    def is_down(tip, pip):
        return hand_landmarks.landmark[tip].y > hand_landmarks.landmark[pip].y

    middle_down = is_down(12, 10)
    ring_down   = is_down(16, 14)
    pinky_down  = is_down(20, 18)

    return index_up and middle_down and ring_down and pinky_down


# ---------------- MediaPipe Hands setup ----------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.9,
    min_tracking_confidence=0.9
)

FINGERTIP_IDS = {
    "THUMB": 4,
    "INDEX": 8,
    "MIDDLE": 12,
    "RING": 16,
    "PINKY": 20
}
# -------------------------------------------------------

# ---------------- Command functions -------------------
def command_thumb_finger(thumb_hand, finger_hand, finger_name):
    """
    Volume control gestures:
    - Thumb + Index -> Increase volume
    - Thumb + Middle -> Decrease volume
    """
    #volume control
    if thumb_hand=="Left" and finger_hand=="Left" and finger_name=="INDEX":
        increase_volume(VOLUME_STEP)
    elif thumb_hand=="Left" and finger_hand=="Left" and finger_name=="MIDDLE":
        decrease_volume(VOLUME_STEP)
    
    #brightness control
    elif thumb_hand=="Right" and finger_hand=="Right" and finger_name=="INDEX":
        increase_brightness(5)
    elif thumb_hand=="Right" and finger_hand=="Right" and finger_name=="MIDDLE":
        decrease_brightness(5)


    print(f"{thumb_hand} THUMB + {finger_hand} {finger_name}")
# -------------------------------------------------------

# ---------------- Hand utility functions ----------------
def is_hand_open(hand_landmarks):
    open_fingers = 0
    for finger_name, tip_id in FINGERTIP_IDS.items():
        if finger_name == "THUMB":
            continue
        pip_id = tip_id - 2  # PIP joint
        if hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[pip_id].y:
            open_fingers += 1
    return open_fingers == 4

def detect_collisions(hand_landmarks_list, handedness_list):
    collisions = []
    triggered_commands = []
    for i, hand1 in enumerate(hand_landmarks_list):
        hand1_label = "Left" if handedness_list[i].classification[0].label == "Right" else "Right"
        thumb_pos = hand1.landmark[FINGERTIP_IDS["THUMB"]]
        for j, hand2 in enumerate(hand_landmarks_list):
            hand2_label = "Left" if handedness_list[j].classification[0].label == "Right" else "Right"
            for finger_name, finger_id in FINGERTIP_IDS.items():
                if finger_name == "THUMB":
                    continue
                finger_pos = hand2.landmark[finger_id]
                distance = np.sqrt((thumb_pos.x - finger_pos.x)**2 + (thumb_pos.y - finger_pos.y)**2)
                if distance < COLLISION_THRESHOLD:
                    collisions.append(f"{hand1_label} THUMB - {hand2_label} {finger_name}")
                    triggered_commands.append((command_thumb_finger, hand1_label, hand2_label, finger_name))
    return collisions, triggered_commands
# ---------------------------------------------------------

# ---------------- Main loop ----------------------------
cap = cv2.VideoCapture(CAMERA_INDEX)
command_mode = False
command_mode_start_time = 0
both_hands_open_start = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    hand_landmarks_list = []
    handedness_list = []

    if results.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            hand_landmarks_list.append(hand_landmarks)
            handedness_list.append(results.multi_handedness[idx])
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # ---------------- Command mode logic ----------------
    if len(hand_landmarks_list) == 2:
        if is_hand_open(hand_landmarks_list[0]) and is_hand_open(hand_landmarks_list[1]):
            collisions, _ = detect_collisions(hand_landmarks_list, handedness_list)
            if len(collisions) == 0:
                if both_hands_open_start is None:
                    both_hands_open_start = time.time()
                elif time.time() - both_hands_open_start >= OPEN_HAND_DURATION and not command_mode:
                    command_mode = True
                    command_mode_start_time = time.time()
                    print(">>> COMMAND MODE ACTIVATED <<<")
            else:
                both_hands_open_start = None
        else:
            both_hands_open_start = None
    else:
        both_hands_open_start = None

    # Collision detection only if command_mode is True
    if command_mode:
        collisions, commands_to_trigger = detect_collisions(hand_landmarks_list, handedness_list)
        for cmd, thumb_hand, finger_hand, finger_name in commands_to_trigger:
            cmd(thumb_hand, finger_hand, finger_name)

        if (time.time() - command_mode_start_time >= COMMAND_MODE_DURATION) or len(hand_landmarks_list) < 2:
            command_mode = False
            print(">>> COMMAND MODE DEACTIVATED <<<")

    # ---------------- CURSOR CONTROL (RIGHT HAND POINTER) ----------------
    if command_mode and len(hand_landmarks_list) >= 1:
        for i, hand_landmarks in enumerate(hand_landmarks_list):
            hand_label = "Left" if handedness_list[i].classification[0].label == "Right" else "Right"

            if hand_label == "Right" and is_pointer_gesture(hand_landmarks):
                # Get fingertip coords
                ix = hand_landmarks.landmark[8].x
                iy = hand_landmarks.landmark[8].y

                # Map to screen
                cursor_x = min(max(int(ix * screen_w), 1), screen_w - 2)
                cursor_y = min(max(int(iy * screen_h), 1), screen_h - 2)

                pyautogui.moveTo(cursor_x, cursor_y)

                cv2.putText(frame, "CURSOR MODE", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Hand Collision Detector", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break
    
cap.release()
cv2.destroyAllWindows()
