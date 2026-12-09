import bisect
from collections.abc import Callable
import cv2
import numpy as np
import pandas as pd
from audysis_reactions.body import HAND_POINTS, HAND_SIDES
from audysis_reactions.face_parsing import crop_matrix, PARSE_LABELS, PARSE_SIZE
from audysis_reactions.video import BLENDSHAPES

#隠れ判定の設定
FACE_CROP_SCALE = 1.6
HAND_DILATE_RATIO = 0.15
BROW_THICKNESS_RATIO = 0.12
BASELINE_INTERVAL_SEC = 1.0
HAND_OVERLAP_MIN = 0.2
HAND_FREE_MAX = 0.05
VISIBLE_DROP_RATIO = 0.5
DEFAULT_VISIBLE_BASELINE = 0.6

FACE_BOX_POINTS = ["forehead", "chin", "face_right_edge", "face_left_edge"]


def label_ids(*names: str) -> set[int]:
    return {PARSE_LABELS.index(name) for name in names}

#各部位の定義
PARTS = {
    "eye_right": (["eye_right_outer", "eye_right_upper", "eye_right_inner", "eye_right_lower"], label_ids("l_eye", "r_eye", "eye_g")),
    "eye_left": (["eye_left_outer", "eye_left_upper", "eye_left_inner", "eye_left_lower"], label_ids("l_eye", "r_eye", "eye_g")),
    "brow_right": (["brow_right_outer", "brow_right_mid", "brow_right_inner"], label_ids("l_brow", "r_brow")),
    "brow_left": (["brow_left_outer", "brow_left_mid", "brow_left_inner"], label_ids("l_brow", "r_brow")),
    "nose": (["nose_bridge", "nose_wing_left", "nose", "nose_wing_right"], label_ids("nose")),
    "mouth": (["mouth_right", "lip_upper_outer", "mouth_left", "lip_lower_outer"], label_ids("mouth", "u_lip", "l_lip")),
    "cheek_right": (["eye_right_lower", "face_right_edge", "mouth_right", "nose_wing_right"], label_ids("skin")),
    "cheek_left": (["eye_left_lower", "face_left_edge", "mouth_left", "nose_wing_left"], label_ids("skin")),
    "chin": (["mouth_right", "mouth_left", "chin"], label_ids("skin")),
}
LINE_PARTS = {"brow_right", "brow_left"}

#部位に属する特徴点の名前
PART_PREFIXES = {
    "eye_right": ["eye_right", "iris_right"], "eye_left": ["eye_left", "iris_left"],
    "brow_right": ["brow_right"], "brow_left": ["brow_left"],
    "nose": ["nose"], "mouth": ["mouth", "lip"],
    "cheek_right": ["cheek_right"], "cheek_left": ["cheek_left"], "chin": ["chin"],
}

#部位から計算する値
PART_DERIVED = {
    "eye_right": ["eye_right_open", "gaze_right_h", "gaze_right_v"],
    "eye_left": ["eye_left_open", "gaze_left_h", "gaze_left_v"],
}

#表情係数の部位
def blendshape_parts(name: str) -> list[str]:
    side = "_left" if name.endswith("Left") else "_right" if name.endswith("Right") else None
    if name.startswith("eye"):
        return ["eye" + side]
    if name.startswith(("brow", "cheek")):
        part = "brow" if name.startswith("brow") else "cheek"
        return [part + side] if side else [part + "_right", part + "_left"]
    if name.startswith("nose"):
        return ["nose"]
    if name == "jawOpen" or name == "mouthShrugLower":
        return ["mouth", "chin"]
    if name.startswith("jaw"):
        return ["chin"]
    return ["mouth"]

POINT_SUFFIXES =["_x", "_y", "_z", "_x_norm", "_y_norm", "_z_norm", "_x_speed", "_y_speed", "_z_speed"]

OCCLUSION_COLUMNS = ["face_parsed"] + [
    part + "_" + kind for part in PARTS for kind in ["hand_overlap", "visible", "occluded"]
]


BASELINE_HEAD_ANGLE_MAX = 15.0

#顔の向きの判定
def is_frontal(yaw: float | None, pitch: float | None) -> bool:
    return yaw is not None and pitch is not None and abs(yaw) <= BASELINE_HEAD_ANGLE_MAX and abs(pitch) <= BASELINE_HEAD_ANGLE_MAX
class RunningMedian:
    def __init__(self):
        self.values: list[float] = []
        self.provisional: float | None = None
        
    def update(self, value: float, suitable: bool):
        if suitable:
            bisect.insort(self.values, value)
        elif not self.values:
            self.provisional = value

    def median(self) -> float | None:
        if not self.values:
            return self.provisional
        middle = len(self.values) // 2
        if len(self.values) % 2:
            return self.values[middle]
        return (self.values[middle - 1] + self.values[middle]) / 2


def point_part(name: str) -> str | None:
    for part, prefixes in PART_PREFIXES.items():
        if any(name == prefix or name.startswith(prefix + "_") for prefix in prefixes):
            return part
    return None

#空欄にする列をまとめる
def occluded_columns(point_names, columns) -> dict[str, list[str]]:
    columns = set(columns)
    result = {part: [col for col in PART_DERIVED.get(part, []) if col in columns] for part in PARTS}
    for name in point_names:
        part = point_part(name)
        if part is not None:
            result[part] += [name + suffix for suffix in POINT_SUFFIXES if name + suffix in columns]
    for name in BLENDSHAPES:
        if "bs_" + name in columns:
            for part in blendshape_parts(name):
                result[part].append("bs_" + name)
    return result

#隠れた部位の列を空欄にする
def mask_occluded(row: dict, columns: dict[str, list[str]], occlusion: dict) -> dict:
    row = dict(row)
    for part, cols in columns.items():
        if occlusion.get(part + "_occluded"):
            for col in cols:
                row[col] = None
    return row

def mask_occluded_frame(df: pd.DataFrame, columns: dict[str, list[str]], occlusion: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for part, cols in columns.items():
        flags = occlusion[part + "_occluded"].fillna(False).astype(bool).to_numpy()
        if flags.any() and cols:
            df[cols] = df[cols].astype(object).mask(pd.Series(flags, index = df.index), None)
    return df

#特徴点の画素座標
def landmark_points(landmarks: list[dict] | None, points: dict[int, str]) -> dict[str, np.ndarray]:
    if landmarks is None:
        return {}
    return {name: np.array([landmarks[index]["pixel_x"], landmarks[index]["pixel_y"]]) for index, name in points.items()}

def hand_arrays(hands: dict) -> list[np.ndarray]:
    return [np.array([[hand[index]["pixel_x"], hand[index]["pixel_y"]] for index in HAND_POINTS]) for hand in hands.values()]

#CSVから画素座標を取得する
def row_points(record: dict, point_names, short_side: int) -> dict[str, np.ndarray]:
    points = {}
    for name in point_names:
        x, y = record.get(name + "_x"), record.get(name + "_y")
        if x is not None and y is not None and not (pd.isna(x) or pd.isna(y)):
            points[name] = np.array([x, y], dtype = float) * short_side
    return points

def row_hands(record: dict, short_side: int) -> list[np.ndarray]:
    hands = []
    for side in HAND_SIDES:
        points = row_points(record, ["hand_" + side + "_" + name for name in HAND_POINTS.values()], short_side)
        if len(points) == len(HAND_POINTS):
            hands.append(np.array(list(points.values())))
    return hands

#顔の中心値と大きさ
def face_box(points: dict[str, np.ndarray]) -> tuple[np.ndarray, float] | None:
    if not all(name in points for name in FACE_BOX_POINTS):
        return None
    corners = np.array([points[name] for name in FACE_BOX_POINTS])
    low, high = corners.min(axis = 0), corners.max(axis = 0)
    return (low + high) / 2, float((high - low).max())

def blank_occlusion() -> dict:
    return dict.fromkeys(OCCLUSION_COLUMNS) | {"face_parsed": False}


#手で隠れた顔の部位を判定する
class OcclusionTracker:
    def __init__(self, parse: Callable[[np.ndarray, np.ndarray], np.ndarray]):
        self.parse = parse
        self.baselines = {part: RunningMedian() for part in PARTS}
        self.last_baseline_sec: float | None = None

    def measure(self, frame: np.ndarray, points: dict[str, np.ndarray], hands: list[np.ndarray], t_sec: float,
                frontal: bool = True) -> dict:
        box = face_box(points)
        if box is None or not all(name in points for names, _ in PARTS.values() for name in names):
            return blank_occlusion()

        center, size = box
        matrix = crop_matrix(center, size * FACE_CROP_SCALE, PARSE_SIZE)
        crop_points = {name: matrix[:, :2] @ point + matrix[:, 2] for name, point in points.items()}
        eye_width = float(np.linalg.norm(crop_points["eye_right_outer"] - crop_points["eye_left_outer"]))
        hand_mask = self.hand_mask(hands, matrix, eye_width)

        due = self.last_baseline_sec is None or t_sec - self.last_baseline_sec >= BASELINE_INTERVAL_SEC
        near = hand_mask is not None
        if not near and not due:
            return {"face_parsed": False} | {
                part + "_" + kind: value for part in PARTS
                for kind, value in [("hand_overlap", 0.0), ("visible", None), ("occluded", False)]
            }

        labels = self.parse(frame, matrix)
        if due:
            self.last_baseline_sec = t_sec
        row = {"face_parsed": True}
        for part, (names, classes) in PARTS.items():
            row |= self.measure_part(part, [crop_points[name] for name in names], classes, labels, hand_mask, eye_width, frontal)
        return row

    def hand_mask(self, hands: list[np.ndarray], matrix: np.ndarray, eye_width: float) -> np.ndarray | None:
        radius = max(1, int(eye_width * HAND_DILATE_RATIO))
        mask = np.zeros((PARSE_SIZE, PARSE_SIZE), dtype = np.uint8)
        for hand in hands:
            crop_hand = hand @ matrix[:, :2].T + matrix[:, 2]
            if (crop_hand.max(axis = 0) < -radius).any() or (crop_hand.min(axis = 0) > PARSE_SIZE + radius).any():
                continue
            cv2.fillConvexPoly(mask, cv2.convexHull(np.round(crop_hand).astype(np.int32)), 1)
        if not mask.any():
            return None
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
        return cv2.dilate(mask, kernel)

    def measure_part(self, part: str, polygon: list[np.ndarray], classes: set[int], labels: np.ndarray,
                     hand_mask: np.ndarray | None, eye_width: float, frontal: bool) -> dict:
        mask = np.zeros((PARSE_SIZE, PARSE_SIZE), dtype = np.uint8)
        polygon = np.round(np.array(polygon)).astype(np.int32)
        if part in LINE_PARTS:
            cv2.polylines(mask, [polygon], False, 1, max(1, int(eye_width * BROW_THICKNESS_RATIO)))
        else:
            cv2.fillPoly(mask, [polygon], 1)
        area = mask.astype(bool)
        if not area.any():
            return {part + "_hand_overlap": None, part + "_visible": None, part + "_occluded": None}

        overlap = float(hand_mask[area].mean()) if hand_mask is not None else 0.0
        visible = float(np.isin(labels[area], list(classes)).mean())
        baseline = self.baselines[part]
        if overlap <= HAND_FREE_MAX:
            baseline.update(visible, frontal)
        reference = baseline.median()
        if reference is None:
            reference = DEFAULT_VISIBLE_BASELINE
        occluded = overlap >= HAND_OVERLAP_MIN and visible < reference * VISIBLE_DROP_RATIO
        return {part + "_hand_overlap": overlap, part + "_visible": visible, part + "_occluded": occluded}
