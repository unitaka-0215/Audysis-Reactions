
import shutil
from fastapi import FastAPI, UploadFile, BackgroundTasks
from pydantic import BaseModel
from pathlib import Path
from audysis_reactions.video import convert_30fps, extract_timeseries, save_normalize_csv

app = FastAPI()

#取得した動画の保存先フォルダ
SPEAKER_RAW_DIR = Path("data/raw/speaker")
LISTENER_RAW_DIR = Path("data/raw/listener")
SPEAKER_30FPS_DIR = Path("data/30fpsRaw/speaker")
LISTENER_30FPS_DIR = Path("data/30fpsRaw/listener")

#30fpsに変換して保存する関数
def process_videos(listener_path: Path, speaker_path: Path, speaker_name: str):
    listener_30fps_path = convert_30fps(listener_path, LISTENER_30FPS_DIR)
    speaker_30fps_path = convert_30fps(speaker_path, SPEAKER_30FPS_DIR)

    speaker_df = extract_timeseries(str(speaker_30fps_path))
    save_normalize_csv(speaker_df, speaker_name)

# 動画ファイル名を取得してdata/rawに保存する
@app.post("/api/upload")
def read_usermove(listener:UploadFile, speaker:UploadFile, background_tasks: BackgroundTasks):
    LISTENER_RAW_DIR.mkdir(parents = True, exist_ok = True)
    listener_path = LISTENER_RAW_DIR / listener.filename
    with open(listener_path, "wb") as file:
        shutil.copyfileobj(listener.file, file)

    SPEAKER_RAW_DIR.mkdir(parents = True, exist_ok = True)
    speaker_path = SPEAKER_RAW_DIR / speaker.filename
    with open(speaker_path, "wb") as file:
        shutil.copyfileobj(speaker.file, file)

    background_tasks.add_task(process_videos, listener_path, speaker_path, speaker.filename)

    return {"listener": listener.filename,"speaker": speaker.filename}