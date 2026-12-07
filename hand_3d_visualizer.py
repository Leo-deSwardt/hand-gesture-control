"""Tracks both hands and mirrors them as 3D cubes.

The wrist position and hand rotation (pitch, yaw, roll) drive a blue cube
(left hand) and a red cube (right hand) in an OpenGL scene. Movement is
smoothed with an exponential filter. Make a fist to drop a white cube at
the hand's position. The webcam runs on its own thread so the 3D view
stays smooth. Press q in the camera window to stop tracking.
"""
import cv2
import mediapipe as mp
import numpy as np
from pyqtgraph.Qt import QtCore, QtWidgets
import pyqtgraph.opengl as gl
import threading
import math
import sys


# Camera to use. Pass another index on the command line, e.g.  python hand_3d_visualizer.py 1
CAMERA_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 0

# ---------------- Global multipliers ----------------
motion_scale = 2
rotation_scale = 0.25
depth_scale = 10.0  # controls how strong Z motion appears

# Global movement multipliers
MOVE_X_LEFT = motion_scale
MOVE_Y_LEFT = motion_scale
MOVE_Z_LEFT = motion_scale

MOVE_X_RIGHT = motion_scale
MOVE_Y_RIGHT = motion_scale
MOVE_Z_RIGHT = motion_scale

# Global rotation multipliers
ROT_PITCH_LEFT = rotation_scale
ROT_YAW_LEFT = rotation_scale
ROT_ROLL_LEFT = rotation_scale

ROT_PITCH_RIGHT = rotation_scale
ROT_YAW_RIGHT = rotation_scale
ROT_ROLL_RIGHT = rotation_scale


# ---------------- Hand Tracker ----------------
class HandTracker(threading.Thread):
    def __init__(self):
        super().__init__()
        self.daemon = True
        self.hand_data = {"Left": None, "Right": None}
        self.lock = threading.Lock()
        self.running = True
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.6)

    def estimate_rotation(self, lm):
        wrist = lm[0]
        mcp = lm[9]
        dx = mcp.x - wrist.x
        dy = mcp.y - wrist.y
        dz = mcp.z - wrist.z
        pitch = math.degrees(math.atan2(dy, dz)) if dz != 0 else 0
        yaw = math.degrees(math.atan2(dx, dz)) if dz != 0 else 0
        roll = math.degrees(math.atan2(dy, dx)) if dx != 0 else 0
        return pitch, yaw, roll

    def is_fist(self, lm):
        fingers = []
        fingers.append(1 if lm[4].x < lm[3].x else 0)
        for tip in [8, 12, 16, 20]:
            fingers.append(1 if lm[tip].y < lm[tip - 2].y else 0)
        return sum(fingers) == 0

    def run(self):
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            print("Camera not found.")
            return

        while self.running:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(frame_rgb)

            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    label = handedness.classification[0].label
                    wrist = hand_landmarks.landmark[0]
                    pitch, yaw, roll = self.estimate_rotation(hand_landmarks.landmark)
                    fist = self.is_fist(hand_landmarks.landmark)

                    # Scale coordinates
                    if label == "Left":
                        wrist_xyz = np.array([
                            (wrist.x - 0.5) * MOVE_X_LEFT * 10,
                            (0.5 - wrist.y) * MOVE_Y_LEFT * 10,
                            -wrist.z * MOVE_Z_LEFT * depth_scale
                        ])
                    else:
                        wrist_xyz = np.array([
                            (wrist.x - 0.5) * MOVE_X_RIGHT * 10,
                            (0.5 - wrist.y) * MOVE_Y_RIGHT * 10,
                            -wrist.z * MOVE_Z_RIGHT * depth_scale
                        ])

                    with self.lock:
                        self.hand_data[label] = (wrist_xyz, pitch, yaw, roll, fist)

            cv2.imshow("Camera", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                self.running = False
                break

        cap.release()
        cv2.destroyAllWindows()


# ---------------- Visualizer ----------------
class Visualizer(QtWidgets.QWidget):
    def __init__(self, tracker):
        super().__init__()
        self.tracker = tracker
        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor((20, 20, 20))
        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(self.view)
        self.setLayout(layout)
        self.view.setCameraPosition(distance=30, elevation=10, azimuth=30)

        self.axis = gl.GLAxisItem()
        self.axis.setSize(10, 10, 10)
        self.view.addItem(self.axis)

            # inside Visualizer.__init__():
        self.hands = {
            "Left": self.create_cube(color=(0, 0, 1, 0.8)),
            "Right": self.create_cube(color=(1, 0, 0, 0.8)),
        }

        # store face colors in the cube dict
        self.hands["Left"]["colors"] = np.array([[0, 0, 1, 0.8]] * len(self.hands["Left"]["faces"]))
        self.hands["Right"]["colors"] = np.array([[1, 0, 0, 0.8]] * len(self.hands["Right"]["faces"]))


        self.spawned_cubes = []
        self.smooth = {"Left": {"pos": np.zeros(3), "rot": np.zeros(3)},
                       "Right": {"pos": np.zeros(3), "rot": np.zeros(3)}}
        self.alpha = 0.2
        self.prev_fist = {"Left": False, "Right": False}

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_mesh)
        self.timer.start(30)

    def create_cube(self, color):
        verts = np.array([
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1],  [1, -1, 1],  [1, 1, 1],  [-1, 1, 1]
        ])
        faces = np.array([
            [0, 1, 2], [0, 2, 3],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7]
        ])
        colors = np.array([color] * len(faces))
        mesh = gl.GLMeshItem(vertexes=verts, faces=faces, faceColors=colors, smooth=False)
        self.view.addItem(mesh)

        edges_idx = [(0,1),(1,2),(2,3),(3,0),
                     (4,5),(5,6),(6,7),(7,4),
                     (0,4),(1,5),(2,6),(3,7)]
        lines = []
        for i,j in edges_idx:
            lines.append(verts[i])
            lines.append(verts[j])
        edges = gl.GLLinePlotItem(pos=np.array(lines), color=(0,0,0,1), width=2, mode="lines")
        self.view.addItem(edges)
        return {"mesh": mesh, "edges": edges, "verts": verts, "faces": faces}

    def spawn_cube(self, position, size=0.5):
        verts = np.array([
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1],  [1, -1, 1],  [1, 1, 1],  [-1, 1, 1]
        ]) * size
        faces = np.array([
            [0, 1, 2], [0, 2, 3],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7]
        ])
        colors = np.array([[1, 1, 1, 1.0]] * len(faces))
        mesh = gl.GLMeshItem(vertexes=verts, faces=faces, faceColors=colors, smooth=False)
        mesh.translate(*position)
        self.view.addItem(mesh)

        edges_idx = [(0,1),(1,2),(2,3),(3,0),
                     (4,5),(5,6),(6,7),(7,4),
                     (0,4),(1,5),(2,6),(3,7)]
        lines = []
        for i,j in edges_idx:
            lines.append(verts[i] + position)
            lines.append(verts[j] + position)
        edges = gl.GLLinePlotItem(pos=np.array(lines), color=(0,0,0,1), width=2, mode="lines")
        self.view.addItem(edges)
        self.spawned_cubes.append((mesh, edges))

    def update_mesh(self):
        
        with self.tracker.lock:
            for label in ["Left", "Right"]:
                data = self.tracker.hand_data.get(label)
                if not data:
                    continue
                pos, pitch, yaw, roll, fist = data
                smooth = self.smooth[label]
                smooth["pos"] += self.alpha * (pos - smooth["pos"])
                rot_target = np.array([pitch, yaw, roll])
                smooth["rot"] += self.alpha * (rot_target - smooth["rot"])

                rx, ry, rz = np.radians(smooth["rot"])
                Rx = np.array([[1,0,0],[0,math.cos(rx),-math.sin(rx)],[0,math.sin(rx),math.cos(rx)]])
                Ry = np.array([[math.cos(ry),0,math.sin(ry)],[0,1,0],[-math.sin(ry),0,math.cos(ry)]])
                Rz = np.array([[math.cos(rz),-math.sin(rz),0],[math.sin(rz),math.cos(rz),0],[0,0,1]])
                R = Rz @ Ry @ Rx

                verts = self.hands[label]["verts"] @ R.T + smooth["pos"]
                self.hands[label]["mesh"].setMeshData(
                    vertexes=verts,
                    faces=self.hands[label]["faces"],
                    faceColors=self.hands[label]["colors"],
                    smooth=False)

                edges_idx = [(0,1),(1,2),(2,3),(3,0),
                             (4,5),(5,6),(6,7),(7,4),
                             (0,4),(1,5),(2,6),(3,7)]
                lines = []
                for i,j in edges_idx:
                    lines.append(verts[i])
                    lines.append(verts[j])
                self.hands[label]["edges"].setData(pos=np.array(lines))

                if fist and not self.prev_fist[label]:
                    self.spawn_cube(smooth["pos"], size=0.5)
                self.prev_fist[label] = fist


# ---------------- Main ----------------
if __name__ == "__main__":
    tracker = HandTracker()
    tracker.start()
    app = QtWidgets.QApplication([])
    vis = Visualizer(tracker)
    vis.show()
    sys.exit(app.exec())
