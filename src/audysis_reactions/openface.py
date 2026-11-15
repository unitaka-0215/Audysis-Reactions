import os
import subprocess
import sys
from pathlib import Path
import pandas as pd

#OpenFaceのインストール先
OPENFACE_DIR = os.environ.get("OPENFACE_DIR")
#OpenFaceの実行ファイル
OPENFACE_EXE = "FeatureExtraction.exe" if os.name == "nt" else "FeatureExtraction"
OPENFACE_BIN = str(Path(OPENFACE_DIR) / OPENFACE_EXE) if OPENFACE_DIR else OPENFACE_EXE
#OpenFace-csvの保存先
OPENFACE_CSV_DIR = Path("data/openface")

#successが0のコマで残す値
OPENFACE_KEEP_COLUMNS = ["frame", "face_id", "timestamp", "success"]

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


#successが0のコマを空欄にする
def blank_failed_frames(df: pd.DataFrame) -> pd.DataFrame:
  df = df.copy()
  failed = df["success"] == 0
  value_columns = [col for col in df.columns if col not in OPENFACE_KEEP_COLUMNS]

  for col in value_columns:
    if pd.api.types.is_integer_dtype(df[col]):
      df[col] = df[col].astype("Int64")
    df.loc[failed, col] = pd.NA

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
  filtered_df = blank_failed_frames(df)
  output_path = save_success_filtered_csv(filtered_df, path)
  print(str((df["success"] == 0).sum()) + " / " + str(len(df)) + "コマを空欄にしました")
  print(output_path)
