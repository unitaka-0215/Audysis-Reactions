
import shutil
from fastapi import FastAPI, UploadFile
from pydantic import BaseModel
from pathlib import Path
from audysis_reactions.video import convert_15fps

app = FastAPI()

# 動画ファイル名を取得してdata/rawに保存する
@app.post("/api/upload")
def read_usermove(listener:UploadFile, speaker:UploadFile):
    listener_path = Path("data/raw") / listener.filename
    with open(listener_path, "wb") as file:
        shutil.copyfileobj(listener.file, file)

    speaker_path = Path("data/raw") / speaker.filename
    with open(speaker_path, "wb") as file:
        shutil.copyfileobj(speaker.file, file)

    # raw動画を15fpsに変換して15fpsRawに保存する
    listener_15fps_path = convert_15fps(listener_path)
    speaker_15fps_path = convert_15fps(speaker_path)

    return {"listener": listener.filename,"speaker": speaker.filename}