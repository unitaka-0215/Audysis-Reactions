import math
import cv2
import numpy as np
from audysis_reactions.video import calc_head_angles, calc_eye_distance

QUALITY_WIDTH = 320

QUALITY_COLUMNS = [
    "q_brightness", "q_sharpness", "q_shake",
    "q_face_width", "q_face_height", "q_face_area",
    "q_yaw", "q_landmark_jump", "q_landmark_jump_max",
]


#顔の大きさを測る
def face_size(landmarks: list[dict] | None, width: int, height: int) -> dict:

    if landmarks is None:
        return {"q_face_width": None, "q_face_height": None, "q_face_area": None}

    xs = [point["pixel_x"] for point in landmarks]
    ys = [point["pixel_y"] for point in landmarks]
    face_width = max(xs) - min(xs)
    face_height = max(ys) - min(ys)
    short_side = min(width, height)
    return {
        "q_face_width": face_width / short_side,
        "q_face_height": face_height / short_side,
        "q_face_area": face_width * face_height / (width * height),
    }


#各フレームの動画品質を確認する
class FrameQuality:
    def __init__(self):
        self.prev_gray: np.ndarray | None = None
        self.prev_landmarks: list[dict] | None = None

    def measure(self, frame, landmarks: list[dict] | None, matrix) -> dict:
        height, width = frame.shape[:2]
        scale = QUALITY_WIDTH / width
        resized = cv2.resize(frame, None, fx = scale, fy = scale, interpolation = cv2.INTER_AREA)
        small = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)

        row = {
            "q_brightness": float(small.mean()) / 255,
            "q_sharpness": float(cv2.Laplacian(small, cv2.CV_32F).var()),
            "q_shake": self.shake(small),
        }
        row |= face_size(landmarks, width, height)
        row["q_yaw"] = calc_head_angles(matrix)["yaw"] if matrix is not None else None
        row |= self.landmark_jump(landmarks)
        return row

    def shake(self, small: np.ndarray) -> float | None:
        prev, self.prev_gray = self.prev_gray, small
        if prev is None or prev.shape != small.shape:
            return None

        window = cv2.createHanningWindow((small.shape[1], small.shape[0]), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(prev, small, window)
        return math.hypot(dx, dy) / min(small.shape)

    #前コマからの移動量を計算する
    def landmark_jump(self, landmarks: list[dict] | None) -> dict:
        prev, self.prev_landmarks = self.prev_landmarks, landmarks
        if prev is None or landmarks is None:
            return {"q_landmark_jump": None, "q_landmark_jump_max": None}

        current = np.array([[point["pixel_x"], point["pixel_y"]] for point in landmarks])
        before = np.array([[point["pixel_x"], point["pixel_y"]] for point in prev])
        moves = np.linalg.norm(current - before, axis = 1) / calc_eye_distance(landmarks)
        return {"q_landmark_jump": float(np.median(moves)), "q_landmark_jump_max": float(moves.max())}
