import math
import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from audysis_reactions.video import norm_speed_columns

POSE_MODEL_PATH = "models/mediaPipeModels/pose_landmarker_full.task"
HAND_MODEL_PATH = "models/mediaPipeModels/hand_landmarker.task"

#上半身・手の検出に用いる閾値
MIN_POSE_DETECTION_CONFIDENCE = 0.5
MIN_POSE_PRESENCE_CONFIDENCE = 0.5
MIN_HAND_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_BODY_TRACKING_CONFIDENCE = 0.5

#上半身の特徴点
POSE_POINTS = {
    11: "shoulder_left", 12: "shoulder_right",
    13: "elbow_left", 14: "elbow_right",
    15: "wrist_left", 16: "wrist_right",
}

#手の特徴点
HAND_POINTS = {
    0: "wrist",
    2: "thumb_mcp", 4: "thumb_tip",
    5: "index_mcp", 6: "index_pip", 8: "index_tip",
    9: "middle_mcp", 12: "middle_tip",
    13: "ring_mcp", 16: "ring_tip",
    17: "pinky_mcp", 20: "pinky_tip",
}

HAND_SIDES = ["left", "right"]

BODY_POINT_NAMES = list(POSE_POINTS.values()) + [
    "hand_" + side + "_" + name for side in HAND_SIDES for name in HAND_POINTS.values()
]
BODY_SPEED_COLUMNS = norm_speed_columns(BODY_POINT_NAMES)


def create_pose_landmarker():
    options = vision.PoseLandmarkerOptions(
        base_options = BaseOptions(model_asset_path = POSE_MODEL_PATH),
        running_mode = vision.RunningMode.VIDEO,
        num_poses = 1,
        min_pose_detection_confidence = MIN_POSE_DETECTION_CONFIDENCE,
        min_pose_presence_confidence = MIN_POSE_PRESENCE_CONFIDENCE,
        min_tracking_confidence = MIN_BODY_TRACKING_CONFIDENCE,
    )
    return vision.PoseLandmarker.create_from_options(options)

def create_hand_landmarker():
    options = vision.HandLandmarkerOptions(
        base_options = BaseOptions(model_asset_path = HAND_MODEL_PATH),
        running_mode = vision.RunningMode.VIDEO,
        num_hands = 2,
        min_hand_detection_confidence = MIN_HAND_DETECTION_CONFIDENCE,
        min_hand_presence_confidence = MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence = MIN_BODY_TRACKING_CONFIDENCE,
    )
    return vision.HandLandmarker.create_from_options(options)

def to_pixel(landmark, width: int, height: int) -> dict:
    return {"pixel_x": landmark.x * width, "pixel_y": landmark.y * height, "pixel_z": landmark.z * width}


#上半身の検出
def detect_pose(mediapipe_image, pose_landmarker, timestamp, width: int, height: int) -> list[dict] | None:
    pose_result = pose_landmarker.detect_for_video(mediapipe_image, timestamp)
    if not pose_result.pose_landmarks:
        return None
    return [to_pixel(landmark, width, height) | {"visibility": landmark.visibility}
            for landmark in pose_result.pose_landmarks[0]]


#手の検出
def detect_hands(mediapipe_image, hand_landmarker, timestamp, width: int, height: int) -> tuple[list[list[dict]], list[str]]:
    hand_result = hand_landmarker.detect_for_video(mediapipe_image, timestamp)
    hands = [[to_pixel(landmark, width, height) for landmark in hand] for hand in hand_result.hand_landmarks]
    labels = [handedness[0].category_name for handedness in hand_result.handedness]
    return hands, labels

def detect_body(frame, pose_landmarker, hand_landmarker, timestamp) -> tuple[list[dict] | None, dict]:

    rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mediapipe_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = rgb_image)
    height, width = frame.shape[:2]

    pose = detect_pose(mediapipe_image, pose_landmarker, timestamp, width, height)
    hands, labels = detect_hands(mediapipe_image, hand_landmarker, timestamp, width, height)
    return pose, assign_hands(hands, labels, pose)

def wrist_distance(hand: list[dict], pose: list[dict], side: str) -> float:
    wrist = pose[15 if side == "left" else 16]
    return math.hypot(hand[0]["pixel_x"] - wrist["pixel_x"], hand[0]["pixel_y"] - wrist["pixel_y"])

#手を左右に振り分ける
def assign_hands(hands: list[list[dict]], labels: list[str], pose: list[dict] | None) -> dict:

    if not hands:
        return {}
    if pose is None:
        return {("right" if label == "Left" else "left"): hand for hand, label in zip(hands, labels)}

    if len(hands) == 1:
        side = min(HAND_SIDES, key = lambda side: wrist_distance(hands[0], pose, side))
        return {side: hands[0]}

    first, second = hands[:2]
    straight = wrist_distance(first, pose, "left") + wrist_distance(second, pose, "right")
    crossed = wrist_distance(first, pose, "right") + wrist_distance(second, pose, "left")
    if straight <= crossed:
        return {"left": first, "right": second}
    return {"left": second, "right": first}

#各特徴点の座標列を作る
def point_columns(name: str, point: dict | None, short_side: int, center: dict | None, scale: float | None) -> dict:

    columns = {name + suffix: None for suffix in ["_x", "_y", "_z", "_x_norm", "_y_norm", "_z_norm"]}
    if point is None:
        return columns

    columns[name + "_x"] = point["pixel_x"] / short_side
    columns[name + "_y"] = point["pixel_y"] / short_side
    columns[name + "_z"] = point["pixel_z"] / short_side

    if center is None or not scale:
        return columns
    columns[name + "_x_norm"] = (point["pixel_x"] - center["x"]) / scale
    columns[name + "_y_norm"] = (point["pixel_y"] - center["y"]) / scale
    columns[name + "_z_norm"] = point["pixel_z"] / scale
    return columns

#上半身・手の特徴量を計算する
def body_features(pose: list[dict] | None, hands: dict, short_side: int) -> dict:

    center = None
    scale = None
    if pose is not None:
        left = pose[11]
        right = pose[12]
        center = {"x": (left["pixel_x"] + right["pixel_x"]) / 2, "y": (left["pixel_y"] + right["pixel_y"]) / 2}
        scale = math.hypot(left["pixel_x"] - right["pixel_x"], left["pixel_y"] - right["pixel_y"])

    row = {}
    for index, name in POSE_POINTS.items():
        point = pose[index] if pose is not None else None
        row |= point_columns(name, point, short_side, center, scale)
        row[name + "_visibility"] = point["visibility"] if point is not None else None

    for side in HAND_SIDES:
        hand = hands.get(side)
        for index, name in HAND_POINTS.items():
            point = hand[index] if hand is not None else None
            row |= point_columns("hand_" + side + "_" + name, point, short_side, center, scale)

    return row

BODY_COLUMNS = list(body_features(None, {}, 1)) + list(BODY_SPEED_COLUMNS.values())
