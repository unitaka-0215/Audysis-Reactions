
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from importlib.metadata import version
from fastapi import FastAPI, UploadFile, BackgroundTasks, HTTPException
from pydantic import BaseModel
from pathlib import Path
from audysis_reactions import video
from audysis_reactions.video import convert_30fps, extract_timeseries, save_normalize_csv
from audysis_reactions.session import init_db, register_session, update_video_status, record_settings, session_dir, now
from audysis_reactions.session import start_stage, finish_stage, find_ready_stages, reset_interrupted_stages
from audysis_reactions.session import find_session_video, get_video
from audysis_reactions.session import UPLOAD_TMP_DIR, OUTPUT_FOLDERS, ROLE_LABELS

app = FastAPI()
init_db()

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

#動画の処理状態
JOBS: dict[str, dict] = {}

#処理状態の更新
def update_job(job_id: str, **fields):
    JOBS[job_id] = {**JOBS.get(job_id, {}), **fields}

def list_videos(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS)

def get_ffmpeg_version() -> str | None:
    try:
        output = subprocess.run(["ffmpeg", "-version"], capture_output = True, text = True, check = True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return output.splitlines()[0] if output else None

#処理を行った時の設定
def get_settings() -> dict:
    return {
        "recorded_at": now(),
        "convert": {
            "ffmpeg": get_ffmpeg_version(),
            "fps": 30,
            "video_codec": "libx264",
            "crf": 18,
            "audio": "copy",
        },
        "mediapipe": {
            "version": version("mediapipe"),
            "model_path": video.MODEL_PATH,
            "num_faces": 1,
            "min_face_detection_confidence": video.MIN_FACE_DETECTION_CONFIDENCE,
            "min_face_presence_confidence": video.MIN_FACE_PRESENCE_CONFIDENCE,
            "min_tracking_confidence": video.MIN_TRACKING_CONFIDENCE,
            "speed_frames": video.SPEED_FRAMES,
        },
    }

#動画の処理状態を揃える
def set_status(entry: dict, status: str, step: str, error: str | None = None):
    entry["status"] = status
    entry["step"] = step
    if error is not None:
        entry["error"] = error
    if "video_id" in entry and status != "skipped":
        update_video_status(entry["video_id"], status, step, error)

#工程を実行し、進捗を記録する
def run_stage(session_id: str, stage_id: str, role: str, task):
    start_stage(session_id, stage_id, role)
    try:
        result = task()
    except Exception as error:
        finish_stage(session_id, stage_id, role, "error", str(error))
        raise
    finish_stage(session_id, stage_id, role, "done")
    return result

#動画の前処理を実行
def process_video(session_id: str, session_name: str, role: str, video_name: str, entry: dict):
    input_path = session_dir(session_name) / role / "input" / video_name
    output_dir = session_dir(session_name) / role / OUTPUT_FOLDERS[role]

    set_status(entry, "processing", "30fpsに変換中")
    fps_path = run_stage(session_id, role + "_video", role, lambda: convert_30fps(input_path, output_dir))

    def analyze():
        mediapipe_df = extract_timeseries(str(fps_path))
        save_normalize_csv(mediapipe_df, video_name, output_dir)

    set_status(entry, "processing", "MediaPipeで解析中")
    if role == "listener":
        run_stage(session_id, "features", role, analyze)
    else:
        analyze()

    set_status(entry, "done", "完了")

#セッションを登録して処理する
def process_session(sources: dict[str, Path], entries: dict[str, dict], temp_dir: Path | None):
    for entry in entries.values():
        set_status(entry, "processing", "登録中")

    try:
        session = register_session(sources, move = temp_dir is not None)
    except Exception as error:
        traceback.print_exc()
        for entry in entries.values():
            set_status(entry, "error", "失敗", str(error))
        return
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors = True)

    videos = session["videos"]
    if any(videos[role]["status"] != "done" for role in entries):
        record_settings(session["id"], get_settings())

    for role, entry in entries.items():
        entry["video_id"] = videos[role]["id"]
        entry["session"] = session["name"]
        entry["warnings"] = videos[role]["warnings"]
        if videos[role]["status"] == "done":
            set_status(entry, "skipped", "処理済み")
        else:
            entry["status"] = "waiting"
            entry["step"] = "待機中"

    for role, entry in entries.items():
        if entry["status"] == "skipped":
            continue
        try:
            process_video(session["id"], session["name"], role, videos[role]["original_name"], entry)
        except Exception as error:
            traceback.print_exc()
            set_status(entry, "error", "失敗", str(error))

#セッションを順に処理する
def process_sessions(job_id: str, sessions: list[tuple[dict[str, Path], Path | None]], groups: list[dict[str, dict]]):
    for (sources, temp_dir), entries in zip(sessions, groups):
        process_session(sources, entries, temp_dir)

    update_job(job_id, status = "done", step = "完了")

#セッションの処理を始める
def start_job(sessions: list[tuple[dict[str, Path], Path | None]], background_tasks: BackgroundTasks) -> dict:
    videos = []
    groups = []

    for sources, _ in sessions:
        entries = {
            role: {"role": role, "name": path.name, "stem": path.stem, "status": "waiting", "step": "待機中"}
            for role, path in sources.items()
        }
        groups.append(entries)
        videos += entries.values()

    job_id = uuid.uuid4().hex
    update_job(job_id, status = "processing", step = "処理中", videos = videos)
    background_tasks.add_task(process_sessions, job_id, sessions, groups)

    return {"job_id": job_id, "videos": videos}

#アップロードされた動画を一時フォルダに保存する
def save_upload(upload: UploadFile, temp_dir: Path, default_name: str) -> Path:
    name = Path(upload.filename or default_name).name
    temp_dir.mkdir(parents = True, exist_ok = True)
    path = temp_dir / name

    with open(path, "wb") as file:
        shutil.copyfileobj(upload.file, file)

    return path


# 動画を保存し、フォルダと同じ処理を行う
@app.post("/api/upload")
def read_usermove(background_tasks: BackgroundTasks, listener: UploadFile | None = None, speaker: UploadFile | None = None):
    if speaker is None and listener is None:
        raise HTTPException(status_code = 400, detail = "動画が選択されていません")

    temp_dir = UPLOAD_TMP_DIR / uuid.uuid4().hex
    sources = {}

    if speaker is not None:
        sources["speaker"] = save_upload(speaker, temp_dir / "speaker", "speaker.mp4")
    if listener is not None:
        sources["listener"] = save_upload(listener, temp_dir / "listener", "listener.mp4")

    return start_job([(sources, temp_dir)], background_tasks)

# 処理状態と結果を返す
@app.get("/api/results/{job_id}")
def read_results(job_id: str):
    try:
        job_id = uuid.UUID(job_id).hex
    except ValueError:
        raise HTTPException(status_code = 404, detail = "結果が見つかりません")

    if job_id in JOBS:
        return {"job_id": job_id, **JOBS[job_id]}

    raise HTTPException(status_code = 404, detail = "結果が見つかりません")


#フォルダのパス
class FolderRequest(BaseModel):
    speaker_dir: str = ""
    listener_dir: str = ""


# フォルダ内の動画の処理を行う
@app.post("/api/process-folders")
def start_process_folders(request: FolderRequest, background_tasks: BackgroundTasks):
    folders: dict[str, dict[str, Path]] = {}

    for role, text in [("speaker", request.speaker_dir), ("listener", request.listener_dir)]:
        text = text.strip().strip('"').strip()
        if not text:
            continue
        folder = Path(text)

        if not folder.is_dir():
            raise HTTPException(status_code = 400, detail = ROLE_LABELS[role] + "のフォルダが見つかりません")

        folders[role] = {}
        for video_path in list_videos(folder):
            if video_path.stem in folders[role]:
                raise HTTPException(status_code = 400, detail = ROLE_LABELS[role] + "のフォルダに同じ名前の動画が複数あります: " + video_path.stem)
            folders[role][video_path.stem] = video_path

    stems = sorted({stem for videos in folders.values() for stem in videos})
    sessions = [
        ({role: videos[stem] for role, videos in folders.items() if stem in videos}, None)
        for stem in stems
    ]

    if not sessions:
        raise HTTPException(status_code = 400, detail = "動画が見つかりません")

    return start_job(sessions, background_tasks)
