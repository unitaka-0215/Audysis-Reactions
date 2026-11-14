
import json
import shutil
import traceback
import uuid
from fastapi import FastAPI, UploadFile, BackgroundTasks, HTTPException
from pydantic import BaseModel
from pathlib import Path
from audysis_reactions.video import convert_30fps, extract_timeseries, save_normalize_csv
from audysis_reactions.openface import run_openface, load_openface_csv, OPENFACE_CSV_DIR
from audysis_reactions.quality import summarize_openface, compare_with_mediapipe

app = FastAPI()

#取得した動画の保存先フォルダ
SPEAKER_RAW_DIR = Path("data/raw/speaker")
LISTENER_RAW_DIR = Path("data/raw/listener")
SPEAKER_30FPS_DIR = Path("data/30fpsRaw/speaker")
LISTENER_30FPS_DIR = Path("data/30fpsRaw/listener")

#OpenFace-csvの保存先
SPEAKER_OPENFACE_DIR = OPENFACE_CSV_DIR / "speaker"
LISTENER_OPENFACE_DIR = OPENFACE_CSV_DIR / "listener"

RESULTS_DIR = Path("data/results")

#動画の処理状態
JOBS: dict[str, dict] = {}

#処理状態の更新
def update_job(job_id: str, **fields):
    JOBS[job_id] = {**JOBS.get(job_id, {}), **fields}

#30fpsに変換してOpen・Mediをかける関数
def process_videos(job_id: str, listener_path: Path, speaker_path: Path, speaker_name: str, listener_name: str):
    try:
        update_job(job_id, step = "30fpsに変換中")
        listener_30fps_path = convert_30fps(listener_path, LISTENER_30FPS_DIR)
        speaker_30fps_path = convert_30fps(speaker_path, SPEAKER_30FPS_DIR)

        update_job(job_id, step = "OpenFaceで解析中")
        listener_csv_path = run_openface(listener_30fps_path, LISTENER_OPENFACE_DIR)
        speaker_csv_path = run_openface(speaker_30fps_path, SPEAKER_OPENFACE_DIR)

        update_job(job_id, step = "MediaPipeで解析中")
        speaker_df = extract_timeseries(str(speaker_30fps_path))
        save_normalize_csv(speaker_df, speaker_name)

        #結果も集計する
        update_job(job_id, step = "結果を集計中")
        speaker_openface_df = load_openface_csv(speaker_csv_path)
        listener_openface_df = load_openface_csv(listener_csv_path)
        result = {
            "speaker": summarize_openface(speaker_openface_df, speaker_name),
            "listener": summarize_openface(listener_openface_df, listener_name),
            "comparison": compare_with_mediapipe(speaker_openface_df, speaker_df),
        }

        RESULTS_DIR.mkdir(parents = True, exist_ok = True)
        with open(RESULTS_DIR / (job_id + ".json"), "w", encoding = "utf-8") as file:
            json.dump(result, file, ensure_ascii = False)

        update_job(job_id, status = "done", step = "完了", result = result)
    except Exception as error:
        traceback.print_exc()
        update_job(job_id, status = "error", error = str(error))


# 動画名を取得してdata/rawに保存する
@app.post("/api/upload")
def read_usermove(listener:UploadFile, speaker:UploadFile, background_tasks: BackgroundTasks):
    #ファイル名が無い場合は既定の名前にする
    listener_name = listener.filename or "listener.mp4"
    speaker_name = speaker.filename or "speaker.mp4"

    LISTENER_RAW_DIR.mkdir(parents = True, exist_ok = True)
    listener_path = LISTENER_RAW_DIR / listener_name
    with open(listener_path, "wb") as file:
        shutil.copyfileobj(listener.file, file)

    SPEAKER_RAW_DIR.mkdir(parents = True, exist_ok = True)
    speaker_path = SPEAKER_RAW_DIR / speaker_name
    with open(speaker_path, "wb") as file:
        shutil.copyfileobj(speaker.file, file)

    job_id = uuid.uuid4().hex
    update_job(job_id, status = "processing", step = "待機中")
    background_tasks.add_task(process_videos, job_id, listener_path, speaker_path, speaker_name, listener_name)

    return {"job_id": job_id, "listener": listener_name, "speaker": speaker_name}

# 処理状態と結果を返す
@app.get("/api/results/{job_id}")
def read_results(job_id: str):
    try:
        job_id = uuid.UUID(job_id).hex
    except ValueError:
        raise HTTPException(status_code = 404, detail = "結果が見つかりません")

    if job_id in JOBS:
        return {"job_id": job_id, **JOBS[job_id]}

    #保存されている結果を返す
    result_path = RESULTS_DIR / (job_id + ".json")
    if result_path.exists():
        with open(result_path, encoding = "utf-8") as file:
            return {"job_id": job_id, "status": "done", "step": "完了", "result": json.load(file)}

    raise HTTPException(status_code = 404, detail = "結果が見つかりません")