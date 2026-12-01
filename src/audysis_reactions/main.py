
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from importlib.metadata import version
from fastapi import FastAPI, UploadFile, BackgroundTasks, HTTPException, Query
from pydantic import BaseModel
from pathlib import Path
from audysis_reactions import video
from audysis_reactions.video import convert_30fps, extract_timeseries, save_normalize_csv
from audysis_reactions.video import fps_output_path, normalize_output_path
from audysis_reactions.session import init_db, register_session, update_video_status, record_settings, session_dir, now
from audysis_reactions.session import start_stage, finish_stage, find_ready_stages, reset_interrupted_stages
from audysis_reactions.session import update_clip_progress
from audysis_reactions.session import is_stage_current
from audysis_reactions.session import find_session_video, get_video, get_session_status, list_waiting_sessions, reset_all
from audysis_reactions.session import pair_videos, check_stage, list_stages
from audysis_reactions.session import UPLOAD_TMP_DIR, OUTPUT_FOLDERS, ROLE_LABELS
from audysis_reactions.gpu_tasks import GPU_TASKS

GPU_WAIT_SEC = 1

app = FastAPI()
init_db()

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

#処理中のセッション
RUNNING_SESSIONS: set[str] = set()
RUNNING_LOCK = threading.Lock()

CPU_STAGES = {"speaker_video", "listener_video", "features"}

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

#動画の入出力先
def video_paths(session_name: str, role: str, video_name: str) -> tuple[Path, Path, dict[str, Path]]:
    input_path = session_dir(session_name) / role / "input" / video_name
    output_dir = session_dir(session_name) / role / OUTPUT_FOLDERS[role]
    outputs = {role + "_video": fps_output_path(input_path, output_dir)}
    if role == "listener":
        outputs["features"] = normalize_output_path(video_name, output_dir)
    return input_path, output_dir, outputs

#動画の処理状態
def is_video_current(session_id: str, session_name: str, role: str, video_name: str) -> bool:
    _, _, outputs = video_paths(session_name, role, video_name)
    return all(is_stage_current(session_id, stage_id, role, path) for stage_id, path in outputs.items())

#実行と進捗の確認
def run_stage(session_id: str, stage_id: str, role: str, task, output_path: Path, force: bool = False) -> bool:
    if not force and is_stage_current(session_id, stage_id, role, output_path):
        return False
    if not start_stage(session_id, stage_id, role):
        raise RuntimeError(stage_id + "の工程を開始できません")
    try:
        task()
    except Exception as error:
        finish_stage(session_id, stage_id, role, "error", str(error))
        raise
    finish_stage(session_id, stage_id, role, "done")
    return True

#動画の前処理を実行
def process_video(session_id: str, session_name: str, role: str, video: dict):
    video_id = video["id"]
    video_name = video["original_name"]
    input_path, output_dir, outputs = video_paths(session_name, role, video_name)
    fps_path = outputs[role + "_video"]

    update_video_status(video_id, "processing", "30fpsに変換中")
    converted = run_stage(session_id, role + "_video", role, lambda: convert_30fps(input_path, output_dir), fps_path)

    def analyze():
        mediapipe_df = extract_timeseries(str(fps_path))
        save_normalize_csv(mediapipe_df, video_name, output_dir)
    update_video_status(video_id, "processing", "MediaPipeで解析中")

    if role == "listener":
        run_stage(session_id, "features", role, analyze, outputs["features"], force = converted)
    else:
        analyze()

    update_video_status(video_id, "done", "完了")

#セッションを登録する
def register(sources: dict[str, Path], temp_dir: Path | None) -> dict:
    try:
        return register_session(sources, move = temp_dir is not None)
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors = True)

#セッションの前処理
def preprocess_session(session: dict):
    videos = session["videos"]
    current = {
        role: is_video_current(session["id"], session["name"], role, video["original_name"])
        for role, video in videos.items()
    }
    if not all(current.values()):
        record_settings(session["id"], get_settings())

    for role, video in videos.items():
        if current[role]:
            continue
        update_video_status(video["id"], "waiting", "待機中")
        try:
            process_video(session["id"], session["name"], role, video)
        except Exception as error:
            traceback.print_exc()
            update_video_status(video["id"], "error", "失敗", str(error))

GPU_LOCK = threading.Lock()

#工程ごとに処理を行う(GPU)
def run_gpu_stages(session_ids: set[str]):
    with GPU_LOCK:
        for stage in list_stages("gpu"):
            task = GPU_TASKS.get(stage["id"])
            if task is None:
                continue
            targets = [
                target for target in find_ready_stages()
                if target["session_id"] in session_ids and target["stage_id"] == stage["id"]
            ]
            if not targets:
                continue

            model = task.load_model()
            try:
                for target in targets:
                    key = (target["session_id"], stage["id"], target["role"])
                    progress = lambda done, total: update_clip_progress(*key, done, total)
                    try:
                        run_stage(*key, lambda: task.run(model, target, progress), task.output_path(target))
                    except Exception:
                        traceback.print_exc()
            finally:
                task.unload(model)



#各セッションの処理を行う
def process_sessions(sessions: list[dict]):
    session_ids = {session["id"] for session in sessions}
    try:
        for session in sessions:
            try:
                preprocess_session(session)
            except Exception:
                traceback.print_exc()
        run_gpu_stages(session_ids)
    finally:
        with RUNNING_LOCK:
            RUNNING_SESSIONS.difference_update(session_ids)

#セッションの登録と処理
def start_sessions(groups: list[tuple[dict[str, Path], Path | None]], background_tasks: BackgroundTasks,
                   unmatched: list[tuple[str, Path]] | None = None) -> dict:
    sessions = []
    errors = []
    for sources, temp_dir in groups:
        try:
            sessions.append(register(sources, temp_dir))
        except Exception as error:
            traceback.print_exc()
            errors.append({"names": [path.name for path in sources.values()], "error": str(error)})

    with RUNNING_LOCK:
        targets = [session for session in sessions if session["id"] not in RUNNING_SESSIONS]
        RUNNING_SESSIONS.update(session["id"] for session in targets)
    if targets:
        background_tasks.add_task(process_sessions, targets)

    return {
        "session_ids": [session["id"] for session in sessions],
        "errors": errors,
        "unmatched": [{"role": role, "name": path.name} for role, path in unmatched or []],
    }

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

    return start_sessions([(sources, temp_dir)], background_tasks)

# セッションごとの処理状態を返す
@app.get("/api/sessions")
def read_sessions(ids: list[str] = Query(default = [])):
    sessions = []
    for session_id in ids:
        session = get_session_status(session_id)
        if session is not None:
            for stage in session["stages"]:
                stage["runnable"] = stage["stage_id"] in CPU_STAGES or GPU_TASKS.get(stage["stage_id"]) is not None
            sessions.append({**session, "running": session_id in RUNNING_SESSIONS})
    return {"sessions": sessions}

# 待機セッションと工程一覧
@app.get("/api/stages/waiting")
def read_waiting_stages():
    return {"sessions": list_waiting_sessions()}

#セッションの出力を削除する
@app.post("/api/reset")
def reset_data():
    with RUNNING_LOCK:
        if RUNNING_SESSIONS:
            raise HTTPException(status_code = 409, detail = "処理中のセッションがあるためリセットできません")
        reset_all()
    return {"reset": True}


#フォルダのパス
class FolderRequest(BaseModel):
    speaker_dir: str = ""
    listener_dir: str = ""


# フォルダ内の動画の処理を行う
@app.post("/api/process-folders")
def start_process_folders(request: FolderRequest, background_tasks: BackgroundTasks):
    folders: dict[str, list[Path]] = {}

    for role, text in [("speaker", request.speaker_dir), ("listener", request.listener_dir)]:
        text = text.strip().strip('"').strip()
        if not text:
            continue
        folder = Path(text)

        if not folder.is_dir():
            raise HTTPException(status_code = 400, detail = ROLE_LABELS[role] + "のフォルダが見つかりません")

        folders[role] = list_videos(folder)

    try:
        pairs, unmatched = pair_videos(folders)
    except ValueError as error:
        raise HTTPException(status_code = 400, detail = str(error))

    if not pairs:
        raise HTTPException(status_code = 400, detail = "組になる話し手と聞き手の動画が見つかりません")

    return start_sessions([(pair, None) for pair in pairs], background_tasks, unmatched)
