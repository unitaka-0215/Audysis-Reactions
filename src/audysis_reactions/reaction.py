import sys
import pandas as pd
from audysis_reactions.video import extract_timeseries, POINTS


#欠損値の補完を行う
def preprocess(df:pd.DataFrame) -> pd.DataFrame:
  fps = 1000.0 / df["timestamp_ms"].diff().median()
  window = int(fps * 2)
  #POINTSにx,y,zを付け、それぞれの欠損値を補完する
  for name in POINTS.values():
    for axis in ["x", "y", "z"]:
      col_name = name + "_" + axis
      df[col_name] = df[col_name].interpolate(limit_direction="both")
      df[col_name + "_smooth"] = df[col_name].rolling(5, center=True, min_periods=1).mean()
  #鼻と額の位置を元に顔の高さを計算する
  df["nose_y_position"] = df["nose_y_smooth"].rolling(window, center=True, min_periods=1).median()
  df["face_height"] =df["chin_y_smooth"] - df["forehead_y_smooth"]
  df["nod_deviation"] = (df["nose_y_smooth"] - df["nose_y_position"]) / df["face_height"]

  return df


#閾値から頷きを検出する
def detect_nods(df:pd.DataFrame, threshold:float) -> list[dict]:
  output_facial_transformation_matrixes = True
  nods = []
  in_nod = False
  motion_peak_point = None
  min_sec = 0.08
  max_sec = 3.0

  for i in range(len(df)):

    if df["nod_deviation"].iloc[i] > threshold and in_nod == False:
      in_nod = True
      motion_peak_point = df["nod_deviation"].iloc[i]
      start_time = df["timestamp_ms"].iloc[i] / 1000.0
    elif in_nod == True and df["nod_deviation"].iloc[i] < threshold:
      in_nod = False
      end_time = df["timestamp_ms"].iloc[i] / 1000.0
      if min_sec < end_time - start_time < max_sec:
        nods.append({"start_sec" : start_time, "end_sec" : end_time, "depth" : motion_peak_point})
    #最も動作の大きい値に変更する
    elif in_nod == True:
      if motion_peak_point < df["nod_deviation"].iloc[i]:
        motion_peak_point = df["nod_deviation"].iloc[i]

  if in_nod == True:
    end_time = df["timestamp_ms"].iloc[i] / 1000.0
    if min_sec < end_time - start_time < max_sec:
      nods.append({"start_sec" : start_time, "end_sec" : end_time, "depth" : motion_peak_point})

  return nods



if __name__ == "__main__":
  path = sys.argv[1]
  df = extract_timeseries(path) 
  pre_df = preprocess(df)
  print(pre_df[["face_height", "nod_deviation"]].describe())
  nods = detect_nods(pre_df, 0.05)
  print(len(nods), "回", nods)