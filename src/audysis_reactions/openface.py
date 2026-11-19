import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from audysis_reactions.quality import LANDMARK_PAIRS

#OpenFaceのインストール先
OPENFACE_DIR = os.environ.get("OPENFACE_DIR")

#OpenFaceの実行ファイル
OPENFACE_EXE = "FeatureExtraction.exe" if os.name == "nt" else "FeatureExtraction"
OPENFACE_BIN = str(Path(OPENFACE_DIR) / OPENFACE_EXE) if OPENFACE_DIR else OPENFACE_EXE

#各出力の保存先
OPENFACE_CSV_DIR = Path.home() / "Audysis-Output" / "OpenFace-Output"
FILTERED_CSV_DIR = Path.home() / "Audysis-Output" / "noSuccess-Output"

#successが0のコマで残す値
OPENFACE_KEEP_COLUMNS = ["frame", "face_id", "timestamp", "success", "confidence", "blank_reason"]

#コマを空欄にするconfidence値
CONFIDENCE_THRESHOLD = 0.8

NEAR_FAILURE_MAX_FRAMES = 10

#MediaPipeとの特徴点のズレ%
OCCLUSION_ERROR_PERCENT = 20

#部位ごとの比較点・特徴点に必要な出力
PARTS = {
  "right_eye": {"compare": [36, 39], "landmarks": range(36, 42), "eye_lmk": range(0, 28), "others": ["gaze_0_x", "gaze_0_y", "gaze_0_z", "gaze_angle_x", "gaze_angle_y"], "aus": ["AU05", "AU06", "AU07", "AU45"]},
  "left_eye": {"compare": [42, 45], "landmarks": range(42, 48), "eye_lmk": range(28, 56), "others": ["gaze_1_x", "gaze_1_y", "gaze_1_z", "gaze_angle_x", "gaze_angle_y"], "aus": ["AU05", "AU06", "AU07", "AU45"]},
  "nose": {"compare": [30], "landmarks": range(27, 36), "eye_lmk": [], "others": [], "aus": ["AU09"]},
  "mouth": {"compare": [48, 54, 51, 57, 62, 66], "landmarks": range(48, 68), "eye_lmk": [], "others": [], "aus": ["AU10", "AU12", "AU14", "AU15", "AU17", "AU20", "AU23", "AU25", "AU26", "AU28"]},
  "chin": {"compare": [8], "landmarks": range(0, 17), "eye_lmk": [], "others": [], "aus": ["AU17", "AU26"]},
}

#空欄にした理由
REASON_FAILED = "success_0"
REASON_LOW_CONFIDENCE = "low_confidence"
REASON_NEAR_FAILURE = "near_failure"
REASON_OCCLUDED = "occluded"

#OpenFaceで動画を解析し、CSVのパスを返す
def run_openface(video_path: str | Path, output_dir: Path = OPENFACE_CSV_DIR) -> Path:
  video_path = Path(video_path)
  output_dir.mkdir(parents = True, exist_ok = True)

  command = [
    OPENFACE_BIN,
    "-f", str(video_path),
    "-out_dir", str(output_dir),
    "-2Dfp", "-3Dfp", "-pdmparams", "-pose", "-aus", "-gaze",
  ]
  subprocess.run(command, check = True)

  return output_dir / (video_path.stem + ".csv")


#OpenFaceCSVを読み込む
def load_openface_csv(path: str | Path) -> pd.DataFrame:
  return pd.read_csv(path, skipinitialspace = True)


#指定の行・列を空欄にする
def blank_cells(df: pd.DataFrame, columns: list[str], rows: np.ndarray):
  if not rows.any():
    return

  for col in columns:
    if pd.api.types.is_integer_dtype(df[col]):
      df[col] = df[col].astype("Int64")
    df.loc[rows, col] = pd.NA


#各部位の出力列
def part_columns(df: pd.DataFrame, part: dict) -> list[str]:
  columns = []
  for index in part["landmarks"]:
    columns += [axis + "_" + str(index) for axis in ["x", "y", "X", "Y", "Z"]]
  for index in part["eye_lmk"]:
    columns += ["eye_lmk_" + axis + "_" + str(index) for axis in ["x", "y", "X", "Y", "Z"]]
  columns += part["others"]
  for au in part["aus"]:
    columns += [au + "_r", au + "_c"]

  return [col for col in columns if col in df.columns]


#confidenceが下がり始めたコマを探す
def find_near_failure(success: np.ndarray, confidence: np.ndarray) -> np.ndarray:
  count = len(success)
  near = np.zeros(count, dtype = bool)

  for i in range(count):
    if success[i]:
      continue

    if i > 0 and success[i - 1]:
      j = i - 1
      while j > 0 and i - j <= NEAR_FAILURE_MAX_FRAMES and success[j] and confidence[j] < confidence[j - 1]:
        near[j] = True
        j -= 1

    if i < count - 1 and success[i + 1]:
      j = i + 1
      while j < count - 1 and j - i <= NEAR_FAILURE_MAX_FRAMES and success[j] and confidence[j] < confidence[j + 1]:
        near[j] = True
        j += 1

  return near


#ズレが大きい部位を探す
def find_occluded_parts(df: pd.DataFrame, mediapipe_df: pd.DataFrame) -> dict[str, np.ndarray]:
  mp_df = df[["frame"]].merge(mediapipe_df, on = "frame", how = "left")
  short_side = np.minimum(mp_df["video_width"].astype(float), mp_df["video_height"].astype(float)).to_numpy()
  eye_distance = np.hypot(df["x_45"] - df["x_36"], df["y_45"] - df["y_36"]).to_numpy() / short_side

  occluded = {}
  for name, part in PARTS.items():
    errors = []
    for index in part["compare"]:
      mp_name = LANDMARK_PAIRS[index]
      diff_x = df["x_" + str(index)].to_numpy(dtype = float) / short_side - mp_df[mp_name + "_x"].astype(float).to_numpy()
      diff_y = df["y_" + str(index)].to_numpy(dtype = float) / short_side - mp_df[mp_name + "_y"].astype(float).to_numpy()
      errors.append(np.hypot(diff_x, diff_y) / eye_distance * 100)

    occluded[name] = np.mean(errors, axis = 0) > OCCLUSION_ERROR_PERCENT

  return occluded


#対象行を空欄にし、理由列を追加
def blank_unreliable_frames(df: pd.DataFrame, mediapipe_df: pd.DataFrame | None = None) -> pd.DataFrame:
  df = df.copy().reset_index(drop = True)
  success = (df["success"] == 1).to_numpy()
  confidence = df["confidence"].to_numpy(dtype = float)

  failed = ~success
  low = success & (confidence <= CONFIDENCE_THRESHOLD)
  near = find_near_failure(success, confidence)

  occluded = find_occluded_parts(df, mediapipe_df) if mediapipe_df is not None else {}

  reasons = [[] for _ in range(len(df))]
  for rows, reason in [(failed, REASON_FAILED), (low, REASON_LOW_CONFIDENCE), (near, REASON_NEAR_FAILURE)]:
    for i in np.flatnonzero(rows):
      reasons[i].append(reason)

  #コマ全体を空欄にする
  whole = failed | low | near
  value_columns = [col for col in df.columns if col not in OPENFACE_KEEP_COLUMNS]
  blank_cells(df, value_columns, whole)

  #対象部位のみ空欄にする
  for name, rows in occluded.items():
    rows = rows & ~whole
    for i in np.flatnonzero(rows):
      reasons[i].append(REASON_OCCLUDED + ":" + name)
    blank_cells(df, part_columns(df, PARTS[name]), rows)

  df.insert(df.columns.get_loc("success") + 1, "blank_reason", ["|".join(items) for items in reasons])

  return df


#CSVを保存する
def save_success_filtered_csv(df: pd.DataFrame, input_path: str | Path, output_dir: Path | None = None) -> Path:
  input_path = Path(input_path)

  if output_dir is None:
    output_dir = input_path.parent
  output_dir.mkdir(parents = True, exist_ok = True)
  output_path = output_dir / (input_path.stem + "-success_filtered.csv")#CSV名
  df.to_csv(output_path, index = False)

  return output_path


#関数の呼び出し
if __name__ == "__main__":
  path = sys.argv[1]
  df = load_openface_csv(path)
  filtered_df = blank_unreliable_frames(df)
  output_path = save_success_filtered_csv(filtered_df, path)
  print(str((filtered_df["blank_reason"] != "").sum()) + " / " + str(len(df)) + "コマを空欄にしました")
  print(output_path)
