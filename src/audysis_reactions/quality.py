import math
import numpy as np
import pandas as pd

#最大データ点数
TIMELINE_MAX_POINTS = 600

#参照する過去コマ
EYE_DISTANCE_WINDOW = 15

#集計のconfidence値
CONFIDENCE_THRESHOLD = 0.8

#正面角度
FRONTAL_MAX_DEG = 10

#向き区分の境目
DIRECTION_BOUNDARY_DEG = 15

#区分値の最小コマ数
DIRECTION_MIN_FRAMES = 30

#AUの名前
AU_LABELS = {
  "AU01": "眉の内側を上げる", "AU02": "眉の外側を上げる", "AU04": "眉を寄せる",
  "AU05": "上まぶたを上げる", "AU06": "頬を上げる", "AU07": "まぶたに力を入れる",
  "AU09": "鼻にしわを寄せる", "AU10": "上唇を上げる", "AU12": "口角を上げる",
  "AU14": "えくぼを作る", "AU15": "口角を下げる", "AU17": "あごを上げる",
  "AU20": "唇を横に引く", "AU23": "唇に力を入れる", "AU25": "唇を離す",
  "AU26": "あごを下げる", "AU45": "まばたき",
}

#OpenとMedでの頭の角度
HEAD_ANGLE_PAIRS = [
  ("pitch", "pose_Rx", "ピッチ"),#上下の動き
  ("yaw", "pose_Ry", "ヨー"),#左右の向き
  ("roll", "pose_Rz", "ロール"),#首の傾き
]

#同 頭の位置
HEAD_POSITION_PAIRS = [
  ("origin_x", "pose_Tx", "左右の位置"),
  ("origin_y", "pose_Ty", "上下の位置"),
  ("depth", "pose_Tz", "奥行き"),
]

#同 対応する特徴点
LANDMARK_PAIRS = {
  30: "nose", 8: "chin",
  36: "eye_right_outer", 39: "eye_right_inner",
  42: "eye_left_inner", 45: "eye_left_outer",
  48: "mouth_right", 54: "mouth_left",
  51: "lip_upper_outer", 57: "lip_lower_outer",
  62: "lip_upper_inner", 66: "lip_lower_inner",
}

#比較できない要素
NOT_COMPARABLE = [
  {"item": "confidence"},
  {"item": "AU の強度"},
  {"item": "視線"},
  {"item": "まばたき・目の開き・口の開き"},
]

#値と行をJSONで返す形式にする
def clean(value):

  if value is None:
    return None
  if isinstance(value, (bool, np.bool_)):
    return bool(value)
  if isinstance(value, (int, np.integer)):
    return int(value)
  if isinstance(value, (float, np.floating)):
    value = float(value)
    if math.isnan(value) or math.isinf(value):
      return None
    return round(value, 4)
  return value

def to_records(df: pd.DataFrame) -> list[dict]:

  return [{key: clean(value) for key, value in row.items()} for row in df.to_dict("records")]

#グラフ用に行を間引く
def downsample(df: pd.DataFrame) -> pd.DataFrame:

  step = max(1, math.ceil(len(df) / TIMELINE_MAX_POINTS))
  return df.iloc[::step]


#統計をグループ化する
def downsample_grouped(df: pd.DataFrame, how: str) -> pd.DataFrame:

  step = max(1, math.ceil(len(df) / TIMELINE_MAX_POINTS))
  if step == 1:
    return df

  grouped = df.groupby(np.arange(len(df)) // step)
  result = grouped.max() if how == "max" else grouped.mean()
  result[["frame", "time"]] = grouped[["frame", "time"]].first()

  return result

#値の統計をとる
def describe(values) -> dict:

  values = pd.Series(values, dtype = float).dropna()
  if values.empty:
    return {"min": None, "max": None, "mean": None, "std": None, "p5": None, "p95": None}

  return {
    "min": clean(values.min()),
    "max": clean(values.max()),
    "mean": clean(values.mean()),
    "std": clean(values.std()),
    "p5": clean(values.quantile(0.05)),
    "p95": clean(values.quantile(0.95)),
  }

#successがFalseの区間をまとめる
def find_failed_intervals(frames: pd.Series, times: pd.Series, success: pd.Series) -> list[dict]:

  df = pd.DataFrame({"frame": frames.to_numpy(), "time": times.to_numpy(), "success": success.to_numpy().astype(bool)})
  frame_sec = df["time"].diff().median()
  if pd.isna(frame_sec):
    frame_sec = 0

  failed = ~df["success"]
  group_id = (failed != failed.shift()).cumsum()

  intervals = []
  for _, group in df[failed].groupby(group_id[failed]):
    start = group.iloc[0]
    end = group.iloc[-1]
    intervals.append({
      "start_frame": int(start["frame"]),
      "end_frame": int(end["frame"]),
      "start_sec": clean(start["time"]),
      "end_sec": clean(end["time"]),
      "frame_count": len(group),
      "duration_sec": clean(end["time"] - start["time"] + frame_sec),
    })

  return intervals

#Openのデータを加工する
def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:

  df = df.copy()

  for col in ["pose_Rx", "pose_Ry", "pose_Rz", "gaze_angle_x", "gaze_angle_y"]:
    df[col + "_deg"] = np.degrees(df[col])

  #顔の幅
  df["face_width"] = df["x_16"] - df["x_0"]
  df["face_height"] = df["y_8"] - df["y_27"]

  #口の開き
  df["mouth_open"] = (df["y_66"] - df["y_62"]) / (df["x_54"] - df["x_48"])

  #目の開き
  df["eye_open_right"] = ((df["y_41"] - df["y_37"]) + (df["y_40"] - df["y_38"])) / (2 * (df["x_39"] - df["x_36"]))
  df["eye_open_left"] = ((df["y_47"] - df["y_43"]) + (df["y_46"] - df["y_44"])) / (2 * (df["x_45"] - df["x_42"]))

  return df

#各値の範囲をまとめる
def collect_value_ranges(ok: pd.DataFrame) -> list[dict]:

  value_ranges = []
  def add_range(group: str, label: str, unit: str, values):
    value_ranges.append({"group": group, "label": label, "unit": unit, **describe(values)})

  #頭の角度・位置
  add_range("頭の角度・位置", "ピッチ pose_Rx", "度", ok["pose_Rx_deg"])
  add_range("頭の角度・位置", "ヨー pose_Ry", "度", ok["pose_Ry_deg"])
  add_range("頭の角度・位置", "ロール pose_Rz", "度", ok["pose_Rz_deg"])
  add_range("頭の角度・位置", "左右の位置 pose_Tx", "mm", ok["pose_Tx"])
  add_range("頭の角度・位置", "上下の位置 pose_Ty", "mm", ok["pose_Ty"])
  add_range("頭の角度・位置", "奥行き pose_Tz", "mm", ok["pose_Tz"])

  #視線
  add_range("視線", "左右 gaze_angle_x", "度", ok["gaze_angle_x_deg"])
  add_range("視線", "上下 gaze_angle_y", "度", ok["gaze_angle_y_deg"])

  #AUの強度
  for au, label in AU_LABELS.items():
    add_range("AU の強度", au + " " + label, "0～5", ok[au + "_r"])

  #特徴点の座標
  x_cols = ["x_" + str(i) for i in range(68)]
  y_cols = ["y_" + str(i) for i in range(68)]
  add_range("特徴点の座標", "x 座標", "px", ok[x_cols].astype(float).to_numpy().ravel())
  add_range("特徴点の座標", "y 座標", "px", ok[y_cols].astype(float).to_numpy().ravel())
  add_range("特徴点の座標", "顔の幅", "px", ok["face_width"])
  add_range("特徴点の座標", "顔の高さ", "px", ok["face_height"])

  #重要な値
  add_range("アバター用", "口の開き", "比", ok["mouth_open"])#口の上下幅
  add_range("アバター用", "右目の開き", "比", ok["eye_open_right"])#目の上下幅
  add_range("アバター用", "左目の開き", "比", ok["eye_open_left"])

  return value_ranges

#各空欄のコマ数と割合
def summarize_blank_reasons(reasons: pd.Series) -> dict:

  total = len(reasons)
  reasons = reasons.fillna("")
  items = reasons.str.split("|").explode()
  counts = items[items != ""].value_counts()
  blank_count = int((reasons != "").sum())

  return {
    "blank_count": blank_count,
    "blank_rate": clean(blank_count / total) if total > 0 else None,
    "reasons": [
      {"reason": reason, "frame_count": int(count), "rate": clean(count / total)}
      for reason, count in counts.items()
    ],
  }

#OpenFaceの結果をまとめる
def summarize_openface(df: pd.DataFrame, filtered_df: pd.DataFrame, video_name: str) -> dict:

  df = add_derived_columns(df)
  #OpenFaceのsuccessは0/1なのでboolにする
  df["success"] = df["success"].astype(bool)
  ok = df[df["success"]]

  #値の範囲
  value_ranges = collect_value_ranges(ok)

  #空欄後の値の範囲
  filtered_value_ranges = collect_value_ranges(add_derived_columns(filtered_df))

  #空欄理由ごとのコマ割合
  blank_reasons = summarize_blank_reasons(filtered_df["blank_reason"])

  #AUの値変化
  au_changes = []
  for au, label in AU_LABELS.items():
    stats = describe(ok[au + "_r"])
    range_percent = None if stats["p5"] is None else (stats["p95"] - stats["p5"]) / 5 * 100
    au_changes.append({
      "code": au,
      "label": au + " " + label,
      "active_percent": clean(ok[au + "_c"].mean() * 100) if len(ok) > 0 else None,
      "range_percent": clean(range_percent),
    })

  #AUの時系列
  au_series = pd.DataFrame({"frame": df["frame"], "time": df["timestamp"]})
  for au in AU_LABELS:
    au_series[au] = filtered_df[au + "_r"].astype(float).to_numpy()
    au_series[au + "_blank"] = df[au + "_r"].astype(float).where(df["success"])

  #まばたきの回数
  blink = df["AU45_c"].where(df["success"], 0)
  blink_count = int(((blink == 1) & (blink.shift(fill_value = 0) == 0)).sum())
  duration_sec = float(df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]) if len(df) > 1 else 0.0
  blinks_per_minute = blink_count / (duration_sec / 60) if duration_sec > 0 else None

  failed_intervals = find_failed_intervals(df["frame"], df["timestamp"], df["success"])
  timeline = downsample(df)[["frame", "timestamp", "confidence", "success"]]

  return {
    "video_name": video_name,
    "frame_count": len(df),
    "duration_sec": clean(duration_sec),
    "success_count": int(df["success"].sum()),
    "success_rate": clean(df["success"].mean()),
    "failed_intervals": failed_intervals,
    "confidence": describe(df["confidence"]),
    "blink_count": blink_count,
    "blinks_per_minute": clean(blinks_per_minute),
    "value_ranges": value_ranges,
    "filtered_value_ranges": filtered_value_ranges,
    "blank_reasons": blank_reasons,
    "au_changes": au_changes,
    "au_series": to_records(downsample_grouped(au_series, "max")),
    "timeline": to_records(timeline.rename(columns = {"timestamp": "time"})),
  }

#特徴点のズレから、一定ズレを引く
def calc_landmark_offsets(openface_df: pd.DataFrame, mediapipe_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:

  merged = openface_df.merge(mediapipe_df, on = "frame", how = "left", suffixes = ("_of", "_mp"))
  of_success = merged["success_of"] == 1
  mp_success = merged["success_mp"] == True
  both_success = of_success & mp_success
  reliable = both_success & (merged["confidence"].astype(float) > CONFIDENCE_THRESHOLD)

  yaw = merged["yaw"].astype(float)
  pitch = merged["pitch"].astype(float)
  frontal = reliable & (yaw.abs() <= FRONTAL_MAX_DEG) & (pitch.abs() <= FRONTAL_MAX_DEG)

  short_side = np.minimum(merged["video_width"].astype(float), merged["video_height"].astype(float))

  #目尻距離の計算
  eye_distance = np.sqrt(
    (merged["eye_left_outer_x"].astype(float) - merged["eye_right_outer_x"].astype(float)) ** 2
    + (merged["eye_left_outer_y"].astype(float) - merged["eye_right_outer_y"].astype(float)) ** 2
    + (merged["eye_left_outer_z"].astype(float) - merged["eye_right_outer_z"].astype(float)) ** 2
  ).where(mp_success)
  eye_distance = eye_distance.rolling(EYE_DISTANCE_WINDOW, min_periods = 1).median()

  offsets = pd.DataFrame({
    "frame": merged["frame"],
    "time": merged["timestamp"],
    "yaw": yaw,
    "pitch": pitch,
    "both_success": both_success,
    "reliable": reliable,
  })
  bias = {}
  for of_index, mp_name in LANDMARK_PAIRS.items():
    diff_x = merged["x_" + str(of_index)].astype(float) / short_side - merged[mp_name + "_x"].astype(float)
    diff_y = merged["y_" + str(of_index)].astype(float) / short_side - merged[mp_name + "_y"].astype(float)
    diff_x = (diff_x / eye_distance * 100).where(both_success)
    diff_y = (diff_y / eye_distance * 100).where(both_success)

    #正面に近いコマでの一定ズレ
    bias_x = diff_x[frontal].median()
    bias_y = diff_y[frontal].median()
    bias[mp_name] = {"dx": clean(bias_x), "dy": clean(bias_y)}
    offsets[mp_name + "_raw"] = np.hypot(diff_x, diff_y)

    #一定ズレを引く
    diff_x = diff_x - (0 if pd.isna(bias_x) else bias_x)
    diff_y = diff_y - (0 if pd.isna(bias_y) else bias_y)
    offsets[mp_name] = np.hypot(diff_x, diff_y)
    offsets[mp_name + "_dx"] = diff_x
    offsets[mp_name + "_dy"] = diff_y

  bias["frontal_frame_count"] = int(frontal.sum())

  return offsets, bias

#顔の向きの区分ごとにズレを集計する
def summarize_by_direction(offsets: pd.DataFrame, angle_col: str) -> list[dict]:

  angle = offsets[angle_col]
  boundary = DIRECTION_BOUNDARY_DEG
  buckets = [
    ("-" + str(boundary) + "°未満", angle < -boundary),
    ("±" + str(boundary) + "°以内", angle.abs() <= boundary),
    ("+" + str(boundary) + "°より大きい", angle > boundary),
  ]

  result = []
  for label, in_bucket in buckets:
    rows = offsets["reliable"] & in_bucket
    frame_count = int(rows.sum())
    enough = frame_count >= DIRECTION_MIN_FRAMES

    landmarks = []
    for mp_name in LANDMARK_PAIRS.values():
      error = offsets.loc[rows, mp_name]
      landmarks.append({
        "label": mp_name,
        "mean_error_percent": clean(error.mean()) if enough else None,
        "p95_error_percent": clean(error.quantile(0.95)) if enough else None,
      })

    result.append({"label": label, "frame_count": frame_count, "landmarks": landmarks})

  return result

#OpenとMediの結果を比較する(speaker)
def compare_with_mediapipe(openface_df: pd.DataFrame, mediapipe_df: pd.DataFrame, offsets: pd.DataFrame, bias: dict) -> dict:

  of = add_derived_columns(openface_df)
  merged = of.merge(mediapipe_df, on = "frame", suffixes = ("_of", "_mp"))
  of_success = merged["success_of"].astype(bool)
  mp_success = merged["success_mp"].astype(bool)
  both = merged[of_success & mp_success]

  #成功・失敗の統計
  success = {
    "frame_count": len(merged),
    "openface_rate": clean(of_success.mean()),
    "mediapipe_rate": clean(mp_success.mean()),
    "both_success": int((of_success & mp_success).sum()),
    "only_openface": int((of_success & ~mp_success).sum()),
    "only_mediapipe": int((~of_success & mp_success).sum()),
    "both_failed": int((~of_success & ~mp_success).sum()),
  }
  failed_intervals = {
    "openface": find_failed_intervals(merged["frame"], merged["timestamp"], of_success),
    "mediapipe": find_failed_intervals(merged["frame"], merged["timestamp"], mp_success),
  }

  #頭の角度
  head_angles = []
  signs = {}
  for mp_col, of_col, label in HEAD_ANGLE_PAIRS:
    of_deg = both[of_col + "_deg"].astype(float)
    mp_deg = both[mp_col].astype(float)
    correlation = of_deg.corr(mp_deg)
    sign = -1 if correlation < 0 else 1
    signs[mp_col] = sign
    diff = of_deg * sign - mp_deg
    head_angles.append({
      "label": label,
      "unit": "度",
      "correlation": clean(abs(correlation)),
      "sign_flipped": sign == -1,
      "mean_abs_diff": clean(diff.abs().mean()),
      "mean_diff": clean(diff.mean()),
    })

  #頭の位置
  head_positions = []
  for mp_col, of_col, label in HEAD_POSITION_PAIRS:
    correlation = both[of_col].astype(float).corr(both[mp_col].astype(float))
    head_positions.append({
      "label": label,
      "correlation": clean(abs(correlation)),
      "sign_flipped": bool(correlation < 0),
    })

  #特徴点のズレ
  reliable = offsets["reliable"]
  both_success = offsets["both_success"]
  landmarks = []
  landmark_series = offsets[["frame", "time"]].copy()
  for of_index, mp_name in LANDMARK_PAIRS.items():
    error = offsets[mp_name].where(reliable)
    diff_x = offsets[mp_name + "_dx"].where(reliable)
    diff_y = offsets[mp_name + "_dy"].where(reliable)
    landmarks.append({
      "label": mp_name,
      "openface_index": of_index,
      "mean_error_percent": clean(error.mean()),
      "p95_error_percent": clean(error.quantile(0.95)),
      "raw_mean_error_percent": clean(offsets[mp_name + "_raw"].where(reliable).mean()),
      "mean_dx_percent": clean(diff_x.mean()),
      "mean_dy_percent": clean(diff_y.mean()),
      "bias_dx_percent": bias[mp_name]["dx"],
      "bias_dy_percent": bias[mp_name]["dy"],
    })
    landmark_series[mp_name] = error
    landmark_series[mp_name + "_dx"] = diff_x
    landmark_series[mp_name + "_dy"] = diff_y
    landmark_series[mp_name + "_blank"] = offsets[mp_name].where(both_success)
    landmark_series[mp_name + "_dx_blank"] = offsets[mp_name + "_dx"].where(both_success)
    landmark_series[mp_name + "_dy_blank"] = offsets[mp_name + "_dy"].where(both_success)

  #グラフ用の時系列データ
  series = pd.DataFrame({"frame": merged["frame"], "time": merged["timestamp"]})
  for mp_col, of_col, _ in HEAD_ANGLE_PAIRS:
    series["openface_" + mp_col] = (merged[of_col + "_deg"] * signs[mp_col]).where(of_success)
    series["mediapipe_" + mp_col] = merged[mp_col].astype(float).where(mp_success)

  return {
    "success": success,
    "failed_intervals": failed_intervals,
    "head_angles": head_angles,
    "head_positions": head_positions,
    "landmarks": landmarks,
    "frontal_frame_count": bias["frontal_frame_count"],
    "landmark_by_direction": {
      "yaw": summarize_by_direction(offsets, "yaw"),
      "pitch": summarize_by_direction(offsets, "pitch"),
    },
    "landmark_error_series": to_records(downsample_grouped(landmark_series, "mean")),
    "head_angle_series": to_records(downsample(series)),
    "not_comparable": NOT_COMPARABLE,
  }