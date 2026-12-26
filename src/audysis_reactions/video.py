import sys
import logging
import math
import queue
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
import pandas as pd
from mediapipe.tasks.python import vision, BaseOptions
from mediapipe.tasks.python.vision.face_landmarker import Blendshapes
from audysis_reactions.output import fps_output_path, output_path_for, save_csv, write_output, trim_args, audio_args, Trim, NO_TRIM
MODEL_PATH = "models/mediaPipeModels/face_landmarker.task"


SPEED_FRAMES = 2
HEAD_AXES = ["side", "up", "front", "pos"]

READ_AHEAD = 8

#successがFalseのコマでも値を残す列
KEEP_COLUMNS = ["frame", "timestamp_ms", "success", "source_frame", "source_timestamp_ms"]

#顔の検出などに用いる閾値
MIN_FACE_DETECTION_CONFIDENCE = 0.75
MIN_FACE_PRESENCE_CONFIDENCE = 0.75
MIN_TRACKING_CONFIDENCE = 0.75

POINTS = {
    #頭(全体)の特徴点
    1: "nose", 10: "forehead", 152: "chin", 168: "nose_bridge",
    #小鼻
    129: "nose_wing_right", 358: "nose_wing_left",
    #口
    61: "mouth_right", 291: "mouth_left",
    13: "lip_upper_inner", 14: "lip_lower_inner",
    0: "lip_upper_outer", 17: "lip_lower_outer",
    #まぶた
    159: "eye_right_upper", 145: "eye_right_lower",
    386: "eye_left_upper", 374: "eye_left_lower",
    #目じり・目頭
    33: "eye_right_outer", 133: "eye_right_inner",
    263: "eye_left_outer", 362: "eye_left_inner",
    #眉
    70: "brow_right_outer", 105: "brow_right_mid", 107: "brow_right_inner",
    300: "brow_left_outer", 334: "brow_left_mid", 336: "brow_left_inner",
    #頬・顔の輪郭
    50: "cheek_right", 280: "cheek_left",
    234: "face_right_edge", 454: "face_left_edge",
}

#目の空き加減に用いる特徴点
RIGHT_EYE_OPEN_POINTS = (33, 160, 158, 133, 153, 144)
LEFT_EYE_OPEN_POINTS = (362, 385, 387, 263, 373, 380)

def camel_case(name: str) -> str:
  first, *rest = name.lower().split("_")
  return first + "".join(word.capitalize() for word in rest)

BLENDSHAPES = [camel_case(shape.name) for shape in Blendshapes if shape != Blendshapes.NEUTRAL]
BLENDSHAPE_COLUMNS = ["bs_" + name for name in BLENDSHAPES]

@contextmanager
def open_video(path: str | Path, message: str = "動画を開けませんでした。パスを確認してください。") -> Iterator[cv2.VideoCapture]:
  cap = cv2.VideoCapture(str(path))
  if not cap.isOpened():
    raise ValueError(message)
  try:
    yield cap
  finally:
    cap.release()


#各コマの読み込み
def iter_frames(cap) -> Iterator[np.ndarray]:
  while True:
    ret, frame = cap.read()
    if not ret:
      return
    yield frame


#動画情報の取得
def get_video_info(path: str) -> dict:

  with open_video(path) as cap:
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_now_time = int(round(frame_count / fps, 4))

  return {
    "fps": fps,
    "frame_count": frame_count,
    "video_width": video_width,
    "video_height": video_height,
    "video_now_time": video_now_time
  }

VIDEO_ENCODE_ARGS = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19", "-b:v", "0", "-pix_fmt", "yuv420p"]
CONVERSION_STALL_SEC = 120
CONVERSION_POLL_SEC = 5


def run_conversion(command: list[str], output: Path, check_active: Callable[[], None] | None = None):
  if check_active:
    check_active()
  with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE) as process:
    last_size = 0
    last_progress = time.monotonic()
    try:
      while True:
        try:
          _, error = process.communicate(timeout=CONVERSION_POLL_SEC)
          break
        except subprocess.TimeoutExpired:
          if check_active:
            check_active()
          size = output.stat().st_size if output.exists() else 0
          now = time.monotonic()
          if size > last_size:
            last_progress = now
            last_size = size
          elif now - last_progress >= CONVERSION_STALL_SEC:
            raise TimeoutError(f"聞き手30fps変換で{CONVERSION_STALL_SEC}秒間出力が増えていません"
                               f"（{size}バイト、FFmpeg PID {process.pid}）")
    except BaseException:
      if process.poll() is None:
        process.kill()
      process.communicate()
      raise
    if process.returncode:
      detail = error.decode("utf-8", errors="replace").strip()[-1000:]
      raise RuntimeError(f"聞き手30fps変換に失敗しました（FFmpeg {process.returncode}）{detail}")
    if not output.is_file() or not output.stat().st_size:
      raise RuntimeError("聞き手30fps変換の出力が空です")

#動画を30fpsに変換・保存する
def convert_30fps(path: str | Path, output_dir: Path, check_active: Callable[[], None] | None = None,
                  trim: Trim = NO_TRIM) -> Path:

  input_path = Path(path)
  output_path = fps_output_path(input_path, output_dir)
  fps_filter = "fps=30" if trim == NO_TRIM else "fps=30:start_time=0"

  for attempt in range(2):
    try:
      with write_output(output_path) as temp_path:
        run_conversion([
          "ffmpeg", "-nostdin", "-y", "-v", "error",
          *trim_args(trim), "-i", str(input_path), "-vf", fps_filter,
          *VIDEO_ENCODE_ARGS, *audio_args(trim), str(temp_path)
        ], temp_path, check_active)
        if check_active:
          check_active()
      break
    except TimeoutError as error:
      if attempt:
        raise
      logging.getLogger(__name__).warning("%s。変換を1回だけ再試行します", error)

  return output_path

def create_landmarker(blendshapes: bool = False):
  options = vision.FaceLandmarkerOptions(
    base_options = BaseOptions(model_asset_path=MODEL_PATH),
    running_mode = vision.RunningMode.VIDEO,
    num_faces = 1,
    min_face_detection_confidence = MIN_FACE_DETECTION_CONFIDENCE,
    min_face_presence_confidence = MIN_FACE_PRESENCE_CONFIDENCE,
    min_tracking_confidence = MIN_TRACKING_CONFIDENCE,
    output_face_blendshapes = blendshapes,
    output_facial_transformation_matrixes = True
   )
  return vision.FaceLandmarker.create_from_options(options)

#表情係数の取得
def blendshape_features(result) -> dict:
  if not result.face_blendshapes:
    return dict.fromkeys(BLENDSHAPE_COLUMNS)
  scores = {category.category_name: category.score for category in result.face_blendshapes[0]}
  return {"bs_" + name: scores.get(name) for name in BLENDSHAPES}

def face_from_result(result, frame) -> tuple[list[dict] | None, list | None]:
  height, width = frame.shape[:2]
  return face_from_dimensions(result, width, height)


def face_from_dimensions(result, width: int, height: int) -> tuple[list[dict] | None, list | None]:

  if not result.face_landmarks:
    return None, None

  matrix = result.facial_transformation_matrixes[0]

  short_side = min(width, height)

  #num_faces = 1なので最初の顔だけを使う
  result_face_landmarks = []
  for landmark in result.face_landmarks[0]:
    pixel_x = landmark.x * width
    pixel_y = landmark.y * height
    pixel_z = landmark.z * width

    point = {
      "x": pixel_x / short_side,
      "y": pixel_y / short_side,
      "z": pixel_z / short_side,
      "pixel_x": pixel_x,
      "pixel_y": pixel_y,
      "pixel_z": pixel_z
     }
    result_face_landmarks.append(point)

  return result_face_landmarks, matrix

def calc_eye_origin(landmarks: list[dict]) -> dict:

  right_eye = landmarks[33]#右目尻
  left_eye = landmarks[263]#左目尻

  return {
    "x": (right_eye["pixel_x"] + left_eye["pixel_x"]) / 2,
    "y": (right_eye["pixel_y"] + left_eye["pixel_y"]) / 2,
    "z": (right_eye["pixel_z"] + left_eye["pixel_z"]) / 2
  }
  
#原点から距離を計算する
def calc_eye_distance(landmarks: list[dict]) -> float:

  right_eye = landmarks[33]#右目尻
  left_eye = landmarks[263]#左目尻

  diff_x = right_eye["pixel_x"] - left_eye["pixel_x"]
  diff_y = right_eye["pixel_y"] - left_eye["pixel_y"]
  diff_z = right_eye["pixel_z"] - left_eye["pixel_z"]

  return math.sqrt(diff_x ** 2 + diff_y ** 2 + diff_z ** 2)

#ヒストグラムで最頻値を求める
def calc_mode(values: list[float]) -> float:

  array = np.array(values)
  bin_width = np.median(array) * 0.01

  min_value = array.min()
  bin_count = int((array.max() - min_value) / bin_width) + 1
  bin_edges = min_value + bin_width * np.arange(bin_count + 1)

  counts, _ = np.histogram(array, bins = bin_edges)
  top_bin = np.argmax(counts)

  return (bin_edges[top_bin] + bin_edges[top_bin + 1]) / 2

#変換行列から頭の角度を計算する
def calc_head_angles(matrix) -> dict:

  sin_yaw = max(-1.0, min(1.0, -matrix[2][0]))

  pitch = math.degrees(math.atan2(matrix[2][1], matrix[2][2]))
  yaw = math.degrees(math.asin(sin_yaw))
  roll = math.degrees(math.atan2(matrix[1][0], matrix[0][0]))

  return {"pitch": pitch, "yaw": yaw, "roll": roll}

#速度を計算する
def calc_speed(values: pd.Series, timestamps: pd.Series) -> pd.Series:

  values = values.astype(float)
  value_diff = values - values.shift(SPEED_FRAMES)
  time_diff = (timestamps - timestamps.shift(SPEED_FRAMES)) / 1000

  return value_diff / time_diff

#正規化座標と速度列を作る
def norm_speed_columns(names) -> dict[str, str]:

  result = {}
  for name in names:
    for axis in ["x", "y", "z"]:
      result[name + "_" + axis + "_norm"] = name + "_" + axis + "_speed"
  return result

#速度を求める列と速度の列名
def speed_columns(points: dict = POINTS) -> dict[str, str]:

  result = norm_speed_columns(points.values())
  for col in ["pitch", "yaw", "roll", "origin_x", "origin_y", "depth"]:
    result[col] = col + "_speed"
  return result

#特徴点の位置・速度を計算する
def add_speeds(df: pd.DataFrame, columns: dict[str, str] | None = None) -> pd.DataFrame:

  speeds = {}
  for col, speed_name in (columns or speed_columns()).items():
    speeds[speed_name] = calc_speed(df[col], df["timestamp_ms"])

  return pd.concat([df, pd.DataFrame(speeds)], axis = 1)

#各フレームに分け、CSV出力をする
def read_frames(cap) -> Iterator[tuple]:
  frames = queue.Queue(READ_AHEAD)
  stop = threading.Event()

  def read():
    while not stop.is_set():
      ret, frame = cap.read()
      frames.put((frame, cap.get(cv2.CAP_PROP_POS_MSEC)) if ret else None)
      if not ret:
        return

  thread = threading.Thread(target = read, daemon = True)
  thread.start()
  try:
    while (item := frames.get()) is not None:
      yield item
  finally:
    stop.set()
    while thread.is_alive():
      try:
        frames.get(timeout = 0.1)
      except queue.Empty:
        pass


def detect_ahead(sources, detectors: list[Callable]) -> Iterator[tuple]:
  """検出器ごとの入力順を維持し、次の1フレームだけを先に処理する。"""
  with ExitStack() as stack:
    pools = [stack.enter_context(ThreadPoolExecutor(1)) for _ in detectors]
    pending = None
    rgb = None
    for info, frame, timestamp in sources:
      height, width = frame.shape[:2]
      # mp.Image が画素をコピーするため、次の変換で同じRGBバッファを使える。
      rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, dst=rgb)
      image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
      jobs = [pool.submit(detect, image, timestamp, width, height) for pool, detect in zip(pools, detectors)]
      if pending is not None:
        yield pending
      pending = (*info, *jobs)
    if pending is not None:
      yield pending

#聞き手の動作検出
def listener_detections(frames, fps: float, face, pose, hands):
  from audysis_reactions.body import detect_pose, detect_hands

  def sources():
    for index, (frame, _) in enumerate(frames, 1):
      timestamp = int((index - 1) * 1000 / fps)
      height, width = frame.shape[:2]
      yield (index, timestamp, width, height), frame, timestamp

  return detect_ahead(sources(), [
    lambda image, ts, width, height: face.detect_for_video(image, ts),
    lambda image, ts, width, height: detect_pose(image, pose, ts, width, height),
    lambda image, ts, width, height: detect_hands(image, hands, ts, width, height),
  ])


def extract_timeseries(path:str) -> pd.DataFrame:
  from audysis_reactions.body import create_pose_landmarker, create_hand_landmarker
  from audysis_reactions.body import assign_hands, body_features, BODY_SPEED_COLUMNS

  rows = []
  face_height_depth_values = []

  #基準値を最頻値から求める
  def scale_by_all_frames(value: float) -> float:
    face_height_depth_values.append(value)
    return calc_mode(face_height_depth_values)

  with open_video(path) as cap:
    fps = cap.get(cv2.CAP_PROP_FPS)
    with create_landmarker(blendshapes = True) as landmarker, create_pose_landmarker() as pose_landmarker, \
        create_hand_landmarker() as hand_landmarker, closing(read_frames(cap)) as frames, \
        closing(listener_detections(frames, fps, landmarker, pose_landmarker, hand_landmarker)) as detections:
      for frame_index, timestamp, video_width, video_height, face_job, pose_job, hand_job in detections:
        result = face_job.result()
        landmarks, matrix = face_from_dimensions(result, video_width, video_height)
        row = {"frame": frame_index, "timestamp_ms": timestamp, "success": landmarks is not None}

        row |= frame_features(landmarks, matrix, video_width, video_height, scale_by_all_frames)
        row |= calc_eye_features(landmarks)
        row |= blendshape_features(result)

        pose = pose_job.result()
        hands, labels = hand_job.result()
        row |= body_features(pose, assign_hands(hands, labels, pose), min(video_width, video_height))

        rows.append(row)

  df = pd.DataFrame(rows)
  return add_speeds(df, speed_columns() | BODY_SPEED_COLUMNS)


#各コマの特徴量を計算する。
def frame_features(landmarks, matrix, video_width: int, video_height: int, face_scale: Callable[[float], float],
                   points: dict = POINTS) -> dict:

  short_side = min(video_width, video_height)
  row = {"video_width": video_width, "video_height": video_height}

  for index, name in points.items():
    if landmarks is None:
      row[name + "_x"] = None
      row[name + "_y"] = None
      row[name + "_z"] = None
    else:
      row[name + "_x"] = landmarks[index]["x"]
      row[name + "_y"] = landmarks[index]["y"]
      row[name + "_z"] = landmarks[index]["z"]

  for col_index, axis in enumerate(HEAD_AXES):
    for row_index, xyz in enumerate(["x", "y", "z"]):
      col_name = "head_" + axis + "_" + xyz
      if matrix is None:
        row[col_name] = None
      else:
        row[col_name] = matrix[row_index][col_index]

  if matrix is None:
    row["pitch"] = None
    row["yaw"] = None
    row["roll"] = None
  else:
    angles = calc_head_angles(matrix)
    row["pitch"] = angles["pitch"]
    row["yaw"] = angles["yaw"]
    row["roll"] = angles["roll"]

  if landmarks is None or matrix is None:
    row["depth"] = None
    for name in points.values():
      row[name + "_x_norm"] = None
      row[name + "_y_norm"] = None
      row[name + "_z_norm"] = None
    row["origin_x"] = None
    row["origin_y"] = None
    return row

  #各値の正規化を行う
  depth = abs(matrix[2][3]) * short_side / video_height
  row["depth"] = depth

  origin = calc_eye_origin(landmarks)
  eye_distance = calc_eye_distance(landmarks)

  face_height = landmarks[152]["pixel_y"] - landmarks[10]["pixel_y"]#あご-額で
  y_scale = face_scale(face_height * depth) / depth

  for index, name in points.items():
    row[name + "_x_norm"] = (landmarks[index]["pixel_x"] - origin["x"]) / eye_distance
    row[name + "_y_norm"] = (landmarks[index]["pixel_y"] - origin["y"]) / y_scale
    row[name + "_z_norm"] = (landmarks[index]["pixel_z"] - origin["z"]) / eye_distance

  row["origin_x"] = origin["x"] / short_side
  row["origin_y"] = origin["y"] / short_side
  return row


def pixel_xy(landmarks: list[dict], index: int) -> np.ndarray:
  return np.array([landmarks[index]["pixel_x"], landmarks[index]["pixel_y"]])

#目の空き加減を計算する
def calc_eye_open(landmarks: list[dict], indexes: tuple) -> float:

  p1, p2, p3, p4, p5, p6 = [pixel_xy(landmarks, index) for index in indexes]
  return (np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2 * np.linalg.norm(p1 - p4))

#視線を計算する
def calc_gaze(landmarks: list[dict], iris: int, outer: int, inner: int) -> tuple[float, float]:

  outer_point = pixel_xy(landmarks, outer)
  iris_vector = pixel_xy(landmarks, iris) - outer_point
  eye_vector = pixel_xy(landmarks, inner) - outer_point
  eye_length = np.dot(eye_vector, eye_vector)

  sign = 1 if eye_vector[0] >= 0 else -1
  normal = sign * np.array([-eye_vector[1], eye_vector[0]])

  horizontal = float(np.dot(iris_vector, eye_vector) / eye_length)
  vertical = float(np.dot(iris_vector, normal) / eye_length)
  return horizontal, vertical

#まばたき・視線の特徴量
def calc_eye_features(landmarks) -> dict:

  columns = ["eye_right_open", "eye_left_open", "gaze_right_h", "gaze_right_v", "gaze_left_h", "gaze_left_v"]
  if landmarks is None:
    return dict.fromkeys(columns)

  right_h, right_v = calc_gaze(landmarks, 468, 33, 133)
  left_h, left_v = calc_gaze(landmarks, 473, 263, 362)
  return {
    "eye_right_open": calc_eye_open(landmarks, RIGHT_EYE_OPEN_POINTS),
    "eye_left_open": calc_eye_open(landmarks, LEFT_EYE_OPEN_POINTS),
    "gaze_right_h": right_h, "gaze_right_v": right_v,
    "gaze_left_h": left_h, "gaze_left_v": left_v,
  }


#successがFalseのコマを空欄にする
def blank_failed_frames(df: pd.DataFrame, keep_columns: list[str] = []) -> pd.DataFrame:

  df = df.copy()
  failed = df["success"] == False

  blank_columns = [col for col in df.columns if col not in KEEP_COLUMNS + keep_columns + ["blank_reason"]]
  df[blank_columns] = df[blank_columns].astype(object).mask(failed, None)

  df = df.copy()
  if "blank_reason" not in df.columns:
    df.insert(df.columns.get_loc("success") + 1, "blank_reason", np.where(failed, "success_0", ""))

  return df


#顔の検出コマ
def detected(df: pd.DataFrame) -> pd.Series:
  return df["success"].astype(str) == "True"


#動画ファイルの保存
normalize_output_path = output_path_for("-normalize.csv")

def save_normalize_csv(df: pd.DataFrame, video_name: str, output_dir: Path, keep_columns: list[str] = []) -> Path:

  output_path = normalize_output_path(video_name, output_dir)
  save_csv(blank_failed_frames(df, keep_columns), output_path)
  return output_path


#保存済みのCSVを読み込む
def load_normalize_csv(path: str | Path) -> pd.DataFrame:
  return pd.read_csv(path)



#関数の呼び出し
if __name__ == "__main__":
  #動画の各情報取得
  path = sys.argv[1]
  video_info = get_video_info(path)
  print(video_info)

  #動画の各フレームのランドマークを取得
  df = extract_timeseries(path)
  print(df.head())
  print(str(len(df)) + "行")
  df.to_csv("data/csv/landmark_timeseries.csv", index=False)
