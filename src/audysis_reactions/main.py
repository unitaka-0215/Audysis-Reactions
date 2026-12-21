
import shutil
import time
import traceback
import uuid
from fastapi import FastAPI, UploadFile, HTTPException, Query
from fastapi.responses import FileResponse
from audysis_reactions.session import review_transcript, review_videos, update_review_exclusions, update_video_timing
from pydantic import BaseModel
from pathlib import Path
from audysis_reactions.session import init_db, register_session, queue_session, get_session_status, list_session_ids
from audysis_reactions.session import list_waiting_sessions, reset_all, has_active_sessions, pair_videos
from audysis_reactions.session import stop_all_queues, has_processing
from audysis_reactions.session import worker_alive, reset_interrupted_stages, requeue_session, set_excluded
from audysis_reactions.session import list_participants, create_participant, assign_participant
from audysis_reactions.session import UPLOAD_TMP_DIR, ROLE_LABELS, CPU_STAGES
from audysis_reactions.checks import continue_session
from audysis_reactions.dataset import create_dataset
from audysis_reactions.gpu_tasks import GPU_TASKS

app = FastAPI()
init_db()

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
RESET_WAIT_SEC = 30

def list_videos(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS)

#セッションを登録する
def register(sources: dict[str, Path], temp_dir: Path | None) -> dict:
    try:
        return register_session(sources, move = temp_dir is not None)
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors = True)

#セッションの前処理
def start_sessions(groups: list[tuple[dict[str, Path], Path | None]],
                   unmatched: list[tuple[str, Path]] | None = None) -> dict:
    sessions = []
    errors = []
    for sources, temp_dir in groups:
        try:
            session = register(sources, temp_dir)
            queue_session(session["id"])
            sessions.append(session)
        except Exception as error:
            traceback.print_exc()
            errors.append({"names": [path.name for path in sources.values()], "error": str(error)})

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
def read_usermove(listener: UploadFile | None = None, speaker: UploadFile | None = None):
    if speaker is None or listener is None:
        raise HTTPException(status_code = 400, detail = "話し手と聞き手の動画を両方選択してください")

    temp_dir = UPLOAD_TMP_DIR / uuid.uuid4().hex
    sources = {
        "speaker": save_upload(speaker, temp_dir / "speaker", "speaker.mp4"),
        "listener": save_upload(listener, temp_dir / "listener", "listener.mp4"),
    }
    return start_sessions([(sources, temp_dir)])

#処理状態を返す
def session_states(session_ids: list[str]) -> dict:
    alive = worker_alive()
    if not alive:
        reset_interrupted_stages()

    sessions = []
    for session_id in session_ids:
        session = get_session_status(session_id)
        if session is None:
            continue
        for stage in session["stages"]:
            stage["runnable"] = stage["status"] != "skipped" and (
                stage["stage_id"] in CPU_STAGES or GPU_TASKS.get(stage["stage_id"]) is not None)
        sessions.append(session)
    return {"sessions": sessions, "worker_alive": alive}

# セッションごとの処理状態を返す
@app.get("/api/sessions")
def read_sessions(ids: list[str] = Query(default = [])):
    return session_states(ids)

@app.get("/api/sessions/all")
def read_all_sessions():
    return session_states(list_session_ids())

@app.post("/api/datasets")
def export_dataset():
    try:
        return create_dataset()
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=422, detail=f"解析ファイルが見つかりません。{error.filename}") from error
    except Exception as error:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"データセットの作成に失敗しました。{error}") from error

@app.get("/api/review/sessions")
def read_review_sessions():
    sessions = {}
    for session_id, name, role, _ in review_videos():
        session = sessions.setdefault(session_id, {"id": session_id, "name": name, "roles": []})
        session["roles"].append(role)
    return {"sessions": list(sessions.values())}

@app.get("/api/review/sessions/{session_id}/summary")
def read_review_summary(session_id: str):
    session = get_session_status(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="セッションが見つかりません")
    return session

class TimingPoint(BaseModel):
    speaker_ms: int
    listener_ms: int
    remove: bool = False
    playback: bool = False

@app.post("/api/review/sessions/{session_id}/timing")
def edit_video_timing(session_id: str, point: TimingPoint):
    try:
        return update_video_timing(session_id, point.speaker_ms, point.listener_ms, point.remove, point.playback)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

class ReviewInterval(BaseModel):
    start_ms: int
    end_ms: int
    remove: bool = False

@app.post("/api/review/sessions/{session_id}/exclusions")
def edit_review_exclusions(session_id: str, interval: ReviewInterval):
    try:
        return update_review_exclusions(session_id, interval.start_ms, interval.end_ms, interval.remove)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

@app.get("/api/review/sessions/{session_id}/transcript")
def read_review_transcript(session_id: str):
    return {"segments": review_transcript(session_id)}

@app.get("/api/review/sessions/{session_id}/{role}")
def read_review_video(session_id: str, role: str):
    for _, _, video_role, path in review_videos(session_id):
        if video_role == role:
            return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "private, no-cache"})
    raise HTTPException(status_code=404, detail="処理済みの動画が見つかりません")

# 待機セッションと工程一覧
@app.get("/api/stages/waiting")
def read_waiting_stages():
    return {"sessions": list_waiting_sessions()}

#保留セッションの操作
SESSION_ACTIONS = {
    "continue": continue_session,
    "requeue": requeue_session,
    "exclude": lambda session_id: set_excluded(session_id, True),
    "include": lambda session_id: set_excluded(session_id, False),
}

@app.post("/api/sessions/{session_id}/{action}")
def run_session_action(session_id: str, action: str):
    handler = SESSION_ACTIONS.get(action)
    if handler is None:
        raise HTTPException(status_code = 404, detail = "操作が見つかりません")
    try:
        handler(session_id)
    except ValueError as error:
        raise HTTPException(status_code = 409, detail = str(error))
    return {"done": True}

#参加者・割り当ての入力
class ParticipantRequest(BaseModel):
    name: str
    note: str | None = None

class AssignRequest(BaseModel):
    participant_id: str | None = None
    submission_no: int | None = None

@app.get("/api/participants")
def read_participants():
    return {"participants": list_participants()}

@app.post("/api/participants")
def add_participant(request: ParticipantRequest):
    try:
        return create_participant(request.name, request.note)
    except ValueError as error:
        raise HTTPException(status_code = 400, detail = str(error))

@app.put("/api/sessions/{session_id}/videos/{role}/participant")
def update_participant(session_id: str, role: str, request: AssignRequest):
    try:
        assign_participant(session_id, role, request.participant_id, request.submission_no)
    except ValueError as error:
        raise HTTPException(status_code = 404, detail = str(error))
    return {"done": True}

#セッションの出力を削除する
@app.post("/api/reset")
def reset_data():
    stop_all_queues()
    deadline = time.monotonic() + RESET_WAIT_SEC
    while has_processing():
        if not worker_alive():
            reset_interrupted_stages()
            break
        if time.monotonic() > deadline:
            raise HTTPException(status_code = 409, detail = "処理を止めています。少し待ってから、もう一度押してください")
        time.sleep(1)
    reset_all()
    return {"reset": True}


#フォルダのパス
class FolderRequest(BaseModel):
    speaker_dir: str = ""
    listener_dir: str = ""


# フォルダ内の動画の処理を行う
@app.post("/api/process-folders")
def start_process_folders(request: FolderRequest):
    folders: dict[str, list[Path]] = {}

    for role, text in [("speaker", request.speaker_dir), ("listener", request.listener_dir)]:
        text = text.strip().strip('"').strip()
        if not text:
            raise HTTPException(status_code = 400, detail = ROLE_LABELS[role] + "のフォルダを入力してください")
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

    return start_sessions([(pair, None) for pair in pairs], unmatched)
