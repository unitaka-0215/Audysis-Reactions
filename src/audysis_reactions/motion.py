from pathlib import Path
import numpy as np
import pandas as pd
from audysis_reactions.listener_gaze import gaze_output_path, visible_output_path
from audysis_reactions.output import write_output
from audysis_reactions.session import find_session_video, session_dir
from audysis_reactions.video import BLENDSHAPE_COLUMNS

FPS = 30

BREATH_SMOOTH_SEC = 1.0
BREATH_TREND_SEC = 10.0

MAX_HEAD_ANGLE_SPEED = 30.0
MAX_SHOULDER_SPEED = 0.5
MOTION_MARGIN_SEC = 0.5
MIN_SHOULDER_VISIBILITY = 0.5

HEAD_ANGLE_COLUMNS = ["pitch", "yaw", "roll"]
HEAD_POSITION_COLUMNS = ["origin_x", "origin_y", "depth"]
GAZE_VALUE_COLUMNS = ["gaze_yaw", "gaze_pitch"]
BREATH_COLUMNS = ["breath_signal", "breath_phase"]
MOTION_COLUMNS = BLENDSHAPE_COLUMNS + HEAD_ANGLE_COLUMNS + HEAD_POSITION_COLUMNS + GAZE_VALUE_COLUMNS + BREATH_COLUMNS

SHOULDER_COLUMNS = [
    "shoulder_" + side + "_" + kind for side in ["left", "right"] for kind in ["x", "y", "visibility"]
]
HEAD_SPEED_COLUMNS = [col + "_speed" for col in HEAD_ANGLE_COLUMNS]


def target_paths(target: dict) -> tuple[str, Path]:
    video_name = find_session_video(target["session_id"], "listener")["original_name"]
    return video_name, session_dir(target["session_name"]) / "listener"

def motion_output_path(video_name: str, output_dir: Path) -> Path:
    return output_dir / (Path(video_name).stem + "-motion.csv")

def output_path(target: dict) -> Path:
    video_name, listener_dir = target_paths(target)
    return motion_output_path(video_name, listener_dir / "motion")

def load_models() -> None:
    return None

def unload_models(model: None):
    pass

#呼吸による身体移動の取得
def rolling_mean(values: pd.Series, seconds: float) -> pd.Series:
    window = max(int(seconds * FPS), 1)
    return values.rolling(window, center = True, min_periods = window // 2 + 1).mean()

def shoulder_width(df: pd.DataFrame) -> pd.Series:
    return np.hypot(df["shoulder_left_x"] - df["shoulder_right_x"], df["shoulder_left_y"] - df["shoulder_right_y"])

#閾値を超える動きを確認する
def body_moving(df: pd.DataFrame) -> pd.Series:
    head = (df[HEAD_SPEED_COLUMNS].abs() > MAX_HEAD_ANGLE_SPEED).any(axis = 1)

    center_x = (df["shoulder_left_x"] + df["shoulder_right_x"]) / 2
    center_y = (df["shoulder_left_y"] + df["shoulder_right_y"]) / 2
    seconds = df["timestamp_ms"] / 1000
    shoulder_speed = np.hypot(center_x.diff(), center_y.diff()) / shoulder_width(df) / seconds.diff()

    moving = (head | (shoulder_speed > MAX_SHOULDER_SPEED)).astype(int)
    window = int(MOTION_MARGIN_SEC * FPS) * 2 + 1
    return moving.rolling(window, center = True, min_periods = 1).max().astype(bool)

#肩の動きから呼吸を取得する
def breath_signal(df: pd.DataFrame, moving: pd.Series) -> pd.Series:
    visible = (df["shoulder_left_visibility"] >= MIN_SHOULDER_VISIBILITY) & \
              (df["shoulder_right_visibility"] >= MIN_SHOULDER_VISIBILITY)
    height = -(df["shoulder_left_y"] + df["shoulder_right_y"]) / 2 / shoulder_width(df)
    height = height.where(visible & ~moving)

    smooth = rolling_mean(height, BREATH_SMOOTH_SEC)
    return (smooth - rolling_mean(smooth, BREATH_TREND_SEC)).where(visible & ~moving)

def breath_phase(signal: pd.Series) -> pd.Series:
    slope = signal.diff()
    return (slope > 0).astype("Int64").where(slope.notna())

#聞き手の動作値の表を作る
def run_motion_table(model: None, target: dict, progress):
    video_name, listener_dir = target_paths(target)
    gaze_dir = listener_dir / "gaze"
    features = pd.read_csv(visible_output_path(video_name, gaze_dir))
    gaze = pd.read_csv(gaze_output_path(video_name, gaze_dir), usecols = ["frame"] + GAZE_VALUE_COLUMNS)
    if len(features) != len(gaze):
        raise ValueError("解析CSVと視線CSVのコマ数が合いません")

    df = features.merge(gaze, on = "frame", how = "left")
    value_columns = BLENDSHAPE_COLUMNS + HEAD_ANGLE_COLUMNS + HEAD_POSITION_COLUMNS + GAZE_VALUE_COLUMNS
    for col in value_columns + SHOULDER_COLUMNS + HEAD_SPEED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors = "coerce")

    table = df[["frame", "timestamp_ms", "success"] + value_columns].copy()
    moving = body_moving(df)
    table["breath_signal"] = breath_signal(df, moving)
    table["breath_phase"] = breath_phase(table["breath_signal"])

    with write_output(output_path(target)) as temp_path:
        table.to_csv(temp_path, index = False)
    progress(len(table), len(table))
