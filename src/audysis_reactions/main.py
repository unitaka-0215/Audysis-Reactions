
import json
import shutil
import pandas as pd
import traceback
import uuid
from fastapi import FastAPI, UploadFile, BackgroundTasks, HTTPException
from pydantic import BaseModel
from pathlib import Path
from audysis_reactions.video import convert_30fps, extract_timeseries, save_normalize_csv, load_normalize_csv, NORMALIZE_CSV_DIR
from audysis_reactions.openface import run_openface, load_openface_csv, save_success_filtered_csv, OPENFACE_CSV_DIR, FILTERED_CSV_DIR
from audysis_reactions.openface import blank_unreliable_frames
from audysis_reactions.quality import summarize_openface, compare_with_mediapipe, calc_landmark_offsets

app = FastAPI()

#取得した動画の保存先フォルダ
SPEAKER_RAW_DIR = Path("data/raw/speaker")
LISTENER_RAW_DIR = Path("data/raw/listener")
SPEAKER_30FPS_DIR = Path("data/30fpsRaw/speaker")
LISTENER_30FPS_DIR = Path("data/30fpsRaw/listener")

#OpenFace-csvの保存先
LISTENER_OUTPUT_NAME = "listener"
SPEAKER_OPENFACE_DIR = OPENFACE_CSV_DIR / "speaker"
LISTENER_OPENFACE_DIR = OPENFACE_CSV_DIR / LISTENER_OUTPUT_NAME

RESULTS_DIR = Path("data/results")
RESULT_VERSION = 6

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

#speaker・lisnerごとの保存先
ROLE_DIRS = {
    "speaker": {
        "label": "話し手",
        "fps": SPEAKER_30FPS_DIR,
        "openface": SPEAKER_OPENFACE_DIR,
        "filtered": FILTERED_CSV_DIR / "speaker",
        "normalize": NORMALIZE_CSV_DIR / "speaker",
        "results": RESULTS_DIR / "speaker",
    },
    "listener": {
        "label": "聞き手",
        "fps": LISTENER_30FPS_DIR,
        "openface": LISTENER_OPENFACE_DIR,
        "filtered": FILTERED_CSV_DIR / LISTENER_OUTPUT_NAME,
        "normalize": NORMALIZE_CSV_DIR / LISTENER_OUTPUT_NAME,
        "results": RESULTS_DIR / "listener",
    },
}

#動画の処理状態
JOBS: dict[str, dict] = {}

#処理状態の更新
def update_job(job_id: str, **fields):
    JOBS[job_id] = {**JOBS.get(job_id, {}), **fields}

def list_videos(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS)

#動画の出力先
def get_output_paths(role: str, video_path: Path) -> dict[str, Path]:
    dirs = ROLE_DIRS[role]
    fps_stem = video_path.stem + "30fps"
    return {
        "fps": dirs["fps"] / (fps_stem + ".mp4"),
        "openface": dirs["openface"] / (fps_stem + ".csv"),
        "filtered": dirs["filtered"] / (fps_stem + "-success_filtered.csv"),
        "normalize": dirs["normalize"] / (video_path.stem + "-normalize.csv"),
        "result": dirs["results"] / (video_path.stem + ".json"),
    }

#動画の幅と高さを取得する
def get_video_size(mediapipe_df) -> dict:
    sizes = mediapipe_df[["video_width", "video_height"]].dropna()
    
    if sizes.empty:
        return {"video_width": None, "video_height": None}

    return {"video_width": int(sizes.iloc[0]["video_width"]), "video_height": int(sizes.iloc[0]["video_height"])}

#保存済みの結果の形式を調べる
def is_current_result(result_path: Path) -> bool:
    if not result_path.exists():
        return False

    try:
        with open(result_path, encoding = "utf-8") as file:
            return json.load(file).get("version") == RESULT_VERSION
    except (OSError, ValueError):
        return False

#空欄理由を調べる
def has_blank_reason(csv_path: Path) -> bool:
    if not csv_path.exists():
        return False
    return "blank_reason" in pd.read_csv(csv_path, nrows = 0).columns

#足りない出力を行う
def process_folder_video(role: str, video_path: Path, entry: dict) -> str:
    dirs = ROLE_DIRS[role]
    paths = get_output_paths(role, video_path)
    missing = [key for key in ["openface", "normalize"] if not paths[key].exists()]
    if not has_blank_reason(paths["filtered"]):
        missing.append("filtered")
    if not is_current_result(paths["result"]):
        missing.append("result")
    if not missing:
        return "skipped"

    if "openface" in missing or "normalize" in missing:
        entry["step"] = "30fpsに変換中"
        convert_30fps(video_path, dirs["fps"])

    if "openface" in missing:
        entry["step"] = "OpenFaceで解析中"
        run_openface(paths["fps"], dirs["openface"])
        if not paths["openface"].exists():
            raise RuntimeError("OpenFaceのCSVが出力されませんでした")
    openface_df = load_openface_csv(paths["openface"])

    if "normalize" in missing:
        entry["step"] = "MediaPipeで解析中"
        mediapipe_df = extract_timeseries(str(paths["fps"]))
        save_normalize_csv(mediapipe_df, video_path.name, dirs["normalize"])
    else:
        mediapipe_df = load_normalize_csv(paths["normalize"])

    #比較
    entry["step"] = "OpenFaceとMediaPipeを比較中"
    offsets, bias = calc_landmark_offsets(openface_df, mediapipe_df)
    comparison = compare_with_mediapipe(openface_df, mediapipe_df, offsets, bias)

    #後処理CSVの保存
    filtered_df = blank_unreliable_frames(openface_df, offsets)
    if "filtered" in missing:
        entry["step"] = "後処理済みのCSVを保存中"
        save_success_filtered_csv(filtered_df, paths["openface"], dirs["filtered"])

    #集計
    entry["step"] = "結果を集計中"
    result = {
        "version": RESULT_VERSION,
        "role": role,
        "video_name": video_path.name,
        **get_video_size(mediapipe_df),
        "summary": summarize_openface(openface_df, filtered_df, video_path.name),
        "comparison": comparison,
    }
    paths["result"].parent.mkdir(parents = True, exist_ok = True)
    with open(paths["result"], "w", encoding = "utf-8") as file:
        json.dump(result, file, ensure_ascii = False)

    return "done"

#フォルダ内の動画を順に処理する
def process_folders(job_id: str, targets: list[tuple[str, Path]]):
    videos = JOBS[job_id]["videos"]

    for entry, (role, video_path) in zip(videos, targets):
        entry["status"] = "processing"
        try:
            entry["status"] = process_folder_video(role, video_path, entry)
            entry["step"] = "処理済み" if entry["status"] == "skipped" else "完了"
        except Exception as error:
            traceback.print_exc()
            entry["status"] = "error"
            entry["step"] = "失敗"
            entry["error"] = str(error)

    update_job(job_id, status = "done", step = "完了")

#フォルダ内の動画を処理する
def start_job(targets: list[tuple[str, Path]], background_tasks: BackgroundTasks) -> dict:
    videos = []

    for role, video_path in targets:
        videos.append({"role": role, "name": video_path.name, "stem": video_path.stem, "status": "waiting", "step": "待機中"})
    job_id = uuid.uuid4().hex
    update_job(job_id, status = "processing", step = "処理中", videos = videos)
    background_tasks.add_task(process_folders, job_id, targets)

    return {"job_id": job_id, "videos": videos}

#アップロードされた動画を保存する
def save_upload(upload: UploadFile, raw_dir: Path, default_name: str) -> Path:
    name = Path(upload.filename or default_name).name
    raw_dir.mkdir(parents = True, exist_ok = True)
    path = raw_dir / name

    with open(path, "wb") as file:
        shutil.copyfileobj(upload.file, file)

    return path


# 動画を保存し、フォルダと同じ処理を行う
@app.post("/api/upload")
def read_usermove(background_tasks: BackgroundTasks, listener: UploadFile | None = None, speaker: UploadFile | None = None):
    targets = []
    
    if speaker is not None:
        targets.append(("speaker", save_upload(speaker, SPEAKER_RAW_DIR, "speaker.mp4")))
    if listener is not None:
        targets.append(("listener", save_upload(listener, LISTENER_RAW_DIR, "listener.mp4")))

    if not targets:
        raise HTTPException(status_code = 400, detail = "動画が選択されていません")

    return start_job(targets, background_tasks)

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
    targets = []

    for role, text in [("speaker", request.speaker_dir), ("listener", request.listener_dir)]:
        text = text.strip().strip('"').strip()
        if not text:
            continue
        folder = Path(text)

        if not folder.is_dir():
            raise HTTPException(status_code = 400, detail = ROLE_DIRS[role]["label"] + "のフォルダが見つかりません")
        targets += [(role, video_path) for video_path in list_videos(folder)]

    if not targets:
        raise HTTPException(status_code = 400, detail = "動画が見つかりません")

    return start_job(targets, background_tasks)

# 動画の処理結果を返す
@app.get("/api/video-results/{role}/{video_stem}")
def read_video_result(role: str, video_stem: str):

    if role not in ROLE_DIRS or Path(video_stem).name != video_stem:
        raise HTTPException(status_code = 404, detail = "結果が見つかりません")

    result_path = ROLE_DIRS[role]["results"] / (video_stem + ".json")
    if not result_path.exists():
        raise HTTPException(status_code = 404, detail = "結果が見つかりません")

    with open(result_path, encoding = "utf-8") as file:
        return json.load(file)