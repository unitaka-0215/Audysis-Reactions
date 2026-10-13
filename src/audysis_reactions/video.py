import sys
import cv2
import mediapipe as mp
import pandas as pd
from mediapipe.tasks.python import vision, BaseOptions
MODEL_PATH = "models/mediaPipeModels/face_landmarker.task"
POINTS = {1: "nose", 152: "chin", 10: "forehead", 61: "mouth_left", 291: "mouth_right"}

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
    ret, frame = cap.read()

    if ret:
        cv2.imwrite("data/raw/first_frame.jpg", frame)

    cap.release()

    return {
        "fps": fps,
        "frame_count": frame_count,
        "video_width": video_width,
        "video_height": video_height,
        "video_now_time": video_now_time
    }

def create_landmarker():
   options = vision.FaceLandmarkerOptions(
           base_options = BaseOptions(model_asset_path=MODEL_PATH),
           running_mode = vision.RunningMode.VIDEO,
           num_faces = 1
           )
   return vision.FaceLandmarker.create_from_options(options)

#顔のランドマークを検出
def detect_face(frame, landmarker, timestamp) -> list[dict] | None:

    rgb_image = cv2.cvtColor (frame, cv2.COLOR_BGR2RGB)
    mediapipe_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = rgb_image)
    result = landmarker.detect_for_video(mediapipe_image, timestamp)

    if not result.face_landmarks:
        return None

    for face in result.face_landmarks:
      result_face_landmarks = []
      for landmark in face:
        point = {
            "x": landmark.x,
             "y": landmark.y,
            "z": landmark.z
         }
        result_face_landmarks.append(point)
      return result_face_landmarks          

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
      landmarks = detect_face(frame, landmarker, timestamp)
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
