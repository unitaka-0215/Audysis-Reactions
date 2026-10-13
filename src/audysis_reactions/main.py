import cv2
import shutil
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from pathlib import Path

app = FastAPI()

class Item(BaseModel):
    name: str
    price: float
    is_offer: bool | None = None

# 動画ファイル名を取得してdev/rawに保存する
@app.post("/api/upload")
def read_usermove(listener:UploadFile, speaker:UploadFile):
    listener_path = Path("data/raw") / listener.filename
    with open(listener_path, "wb") as file:
        shutil.copyfileobj(listener.file, file)

    speaker_path = Path("data/raw") / speaker.filename
    with open(speaker_path, "wb") as file:
        shutil.copyfileobj(speaker.file, file)
        
    return {"listener": listener.filename,"speaker": speaker.filename}


@app.get("/items/{item_id}")
def read_item(item_id: int, q: str | None = None):
    return {"item_id": item_id, "q": q}

@app.put("/items/{item_id}")
def update_item(item_id: int, item: Item):
    return {"item_name": item.name, "item_id": item_id}