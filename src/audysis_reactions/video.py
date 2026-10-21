import sys
import math
import subprocess
from pathlib import Path
import cv2
import mediapipe as mp
import pandas as pd
from mediapipe.tasks.python import vision, BaseOptions
MODEL_PATH = "models/mediaPipeModels/face_landmarker.task"
OUTPUT_15FPS_DIR = Path("data/15fpsRaw")
#変換行列の縦の列(0〜3列目)の名前
HEAD_AXES = ["side", "up", "front", "pos"]
POINTS = {
    #頭(全体)の特徴点
    1: "nose", 10: "forehead", 152: "chin", 168: "nose_bridge",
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

#動画の情報を取得
def get_video_info(path: str) -> dict:
    
  cap = cv2.VideoCapture(path)
  
  if cap.isOpened() == False:
      raise ValueError("動画を開けませんでした。パスを確認してください。")
  
  fps = cap.get(cv2.CAP_PROP_FPS)
  frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
  video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
  video_now_time = int(round(frame_count / fps, 4))

  cap.release()

  return {
    "fps": fps,
    "frame_count": frame_count,
    "video_width": video_width,
    "video_height": video_height,
    "video_now_time": video_now_time
  }

#動画を15fpsに変換し、保存する。
def convert_15fps(path: str) -> Path:

  input_path = Path(path)
  output_path = OUTPUT_15FPS_DIR / (input_path.stem + "15fps.mp4")
  OUTPUT_15FPS_DIR.mkdir(parents = True, exist_ok = True)

  command = [
    "ffmpeg", "-y",
    "-i", str(input_path),
    "-vf", "fps=15",
    "-c:v", "libx264",
    "-c:a", "copy",
    str(output_path)
  ]
  subprocess.run(command, check = True)

  return output_path

def create_landmarker():
  options = vision.FaceLandmarkerOptions(
    base_options = BaseOptions(model_asset_path=MODEL_PATH),
    running_mode = vision.RunningMode.VIDEO,
    num_faces = 1,
    output_facial_transformation_matrixes = True
   )
  return vision.FaceLandmarker.create_from_options(options)

#顔のランドマークと変換行列を検出
def detect_face(frame, landmarker, timestamp) -> tuple[list[dict] | None, list | None]:

  rgb_image = cv2.cvtColor (frame, cv2.COLOR_BGR2RGB)
  mediapipe_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = rgb_image)
  result = landmarker.detect_for_video(mediapipe_image, timestamp)

  if not result.face_landmarks:
    return None, None

  matrix = result.facial_transformation_matrixes[0]

  height, width = frame.shape[:2]
  short_side = min(width, height)

  for face in result.face_landmarks:
    result_face_landmarks = []
    for landmark in face:
      pixel_x = landmark.x * width
      pixel_y = landmark.y * height
      pixel_z = landmark.z * width

      point = {
        "x": pixel_x / short_side,
        "y": pixel_y / short_side,
        "z": pixel_z / short_side
       }
      result_face_landmarks.append(point)

  return result_face_landmarks, matrix

#変換行列から頭の角度を計算する
def calc_head_angles(matrix) -> dict:

  sin_yaw = max(-1.0, min(1.0, -matrix[2][0]))

  pitch = math.degrees(math.atan2(matrix[2][1], matrix[2][2]))
  yaw = math.degrees(math.asin(sin_yaw))
  roll = math.degrees(math.atan2(matrix[1][0], matrix[0][0]))

  return {"pitch": pitch, "yaw": yaw, "roll": roll}

#各フレームに分け、CSV出力をする
def extract_timeseries(path:str) -> pd.DataFrame:

  cap = cv2.VideoCapture(path)
  if cap.isOpened() == False:
    raise ValueError("動画を開けませんでした。パスを確認してください。")
  else:
    fps = cap.get(cv2.CAP_PROP_FPS)

  frame_index = 0
  rows = []

  with create_landmarker() as landmarker:
    while True:
      ret, frame = cap.read()
      if not ret:
        break
        
      timestamp = int(frame_index * 1000 / fps)
      landmarks, matrix = detect_face(frame, landmarker, timestamp)
      row = {"frame": frame_index, "timestamp_ms": timestamp, "face_detected": landmarks is not None}
      
      for index, name in POINTS.items(): 
        if landmarks is None:
          row[name + "_x"] = None
          row[name + "_y"] = None
          row[name + "_z"] = None
        else:
          row[name + "_x"] = landmarks[index]["x"]
          row[name + "_y"] = landmarks[index]["y"]
          row[name + "_z"] = landmarks[index]["z"]

      #変換行列で各列のx,y,zを取得する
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

      if matrix is None:
        row["depth"] = None
      else:
        row["depth"] = abs(matrix[2][3])
        
      frame_index += 1
      rows.append(row)

  cap.release()
  return pd.DataFrame(rows)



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
