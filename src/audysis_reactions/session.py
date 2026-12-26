import csv
import hashlib
import json
import re
import shutil
import sqlite3
import statistics
import subprocess
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import CancelledError
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from sqlite_utils import Database
from audysis_reactions import config
from audysis_reactions.output import fps_output_path, transcript_output_path, write_output, Trim, NO_TRIM

#セッションと記録の保存
AUDYSIS_DIR = Path.home() / "Audysis-Output"
DB_PATH = AUDYSIS_DIR / "audysis.db"
UPLOAD_TMP_DIR = AUDYSIS_DIR / "_uploads"
SESSIONS_DIR = AUDYSIS_DIR / "Session"

#表の定義
SCHEMA_PATH = Path(__file__).parent / "schema.sql"

#フォルダ構造
SESSION_FOLDERS = {
    "speaker": ["input", "video", "audio", "transcript"],
    "listener": ["input", "features", "gaze", "motion", "background", "clips", "actions"],
    "common": ["labels", "review", "dataset"],
}

#前処理の出力フォルダ
OUTPUT_FOLDERS = {"speaker": "video", "listener": "features"}

ROLE_LABELS = {"speaker": "話し手", "listener": "聞き手"}

ROLE_WORDS = {
    "speaker": ["speaker", "speeker", "話し手"],
    "listener": ["listener", "listner", "lisner", "聞き手"],
}

JSON_LOCK = threading.Lock()

#動画確認の基準
MIN_FPS = 24
MIN_SHORT_SIDE = 480
FRAME_INTERVAL_TOLERANCE = 0.1

#処理時間の見積もり
ESTIMATE_RATES = {
    "speaker_video": ("speaker", "frame_30fps", 0.03),
    "speaker_audio": ("speaker", "duration", 0.01),
    "transcript": ("speaker", "duration", 0.5),
    "listener_video": ("listener", "frame", 0.005),
    "features": ("listener", "frame_30fps", 0.05),
    "gaze": ("listener", "frame_30fps", 0.025),
}

#テーブルに保存する動画情報列
INFO_COLUMNS = [
    "width",
    "height",
    "fps",
    "duration_sec",
    "frame_count",
    "container",
    "video_codec",
    "pixel_format",
    "audio_codec",
    "audio_sample_rate",
    "audio_channels",
    "size_bytes",
    ]

#DBに追加する列
ADDED_COLUMNS = [
    ("videos", "frame_interval", str, None),
    ("videos", "warnings", str, None),
    ("videos", "estimates", str, None),
    ("sessions", "speaker_video_id", str, None),
    ("sessions", "listener_video_id", str, None),
    ("sessions", "stages_done", int, 0),
    ("sessions", "stages_total", int, 0),
    ("stages", "device", str, "cpu"),
    ("stages", "version", int, 1),
    ("session_stages", "device", str, "cpu"),
    ("session_stages", "version", int, None),
    ("session_stages", "ready_at", str, None),
    ("session_stages", "clips_done", int, None),
    ("session_stages", "clips_total", int, None),
    ("stage_flows", "device", str, None),
    ("sessions", "queue_id", str, None),
    ("sessions", "cpu_done_id", str, None),
    ("sessions", "phase", int, 0),
    ("sessions", "halt_reason", str, None),
    ("sessions", "checks", str, None),
    ("sessions", "excluded", int, 0),
    ("sessions", "review_exclusions", str, None),
    ("sessions", "video_timing", str, None),
    ("persons", "participant_id", str, None),
    ("persons", "submission_no", int, None),
]

CHECK_STEPS = ["cpu", "gpu", "overall"]

CPU_STAGES = {"speaker_video", "speaker_audio", "transcript", "listener_video", "features"}

LATE_CPU_STAGES = {"motion", "clips"}
AI_STAGES = {"actions", "labels"}
LABEL_DEPENDENT = AI_STAGES | {"review", "dataset"}


class LabelingPaused(Exception):
    pass

GPU_LOCK = threading.Lock()

PHASE_LABELS = {0: "CPU処理前", 1: "CPU済み", 2: "GPU済み", 3: "確認待ち"}

WORKER_ID = "main"
HEARTBEAT_TIMEOUT_SEC = 15


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec = "seconds")

def session_dir(session_name: str) -> Path:
    return SESSIONS_DIR / session_name

@contextmanager
def open_db() -> Iterator[Database]:
    AUDYSIS_DIR.mkdir(parents = True, exist_ok = True)
    db = Database(sqlite3.connect(DB_PATH, timeout = 30))
    db.execute("PRAGMA foreign_keys = ON")
    try:
        yield db
    finally:
        db.close()

#DBの排他処理
@contextmanager
def locked_db() -> Iterator[Database]:
    with open_db() as db:
        db.conn.execute("BEGIN IMMEDIATE")
        try:
            yield db
        except BaseException:
            db.conn.rollback()
            raise
        db.conn.commit()

#SQLテーブルを作る
def init_db():
    with open_db() as db:
        db.executescript(SCHEMA_PATH.read_text(encoding = "utf-8"))
        for table, column, kind, default in ADDED_COLUMNS:
            if column not in db[table].columns_dict:
                db[table].add_column(column, kind, not_null_default = default)

        db.execute("""INSERT OR IGNORE INTO session_ai(session_id, enabled, checkpoint_id)
                      SELECT s.id, EXISTS(SELECT 1 FROM session_stages st WHERE st.session_id=s.id
                          AND st.stage_id='labels' AND st.status='done'), s.queue_id FROM sessions s""")

        db.execute("""UPDATE session_ai SET enabled = ? WHERE session_id IN
                      (SELECT id FROM sessions WHERE queue_id IS NOT NULL)""",
                   [int(config.ENABLE_AI_LABELING)])
        db.conn.commit()
        set_flow_devices(db)
        sync_stage_devices(db)
        add_missing_stages(db)
        for session in list(db["sessions"].rows_where("halt_reason is not null and status != 'hold'")):
            db["sessions"].update(session["id"], {"status": "hold"})

#値が一致する行
def find_row(db: Database, table: str, **values) -> dict | None:
    where = " and ".join(column + " = ?" for column in values)
    return next(db[table].rows_where(where, list(values.values())), None)

#工程の定義
def stage_definitions(db: Database) -> dict[str, dict]:
    return {stage["id"]: stage for stage in db["stages"].rows}

#工程の初期値
def stage_row(session_id: str, stage: dict, role: str) -> dict:
    return {
        "session_id": session_id,
        "stage_id": stage["id"],
        "role": role,
        "device": stage["device"],
        "status": "waiting",
        "version": stage["version"],
    }

#処理する装置を記録する
def set_flow_devices(db: Database):
    definitions = stage_definitions(db)
    for flow in list(db["stage_flows"].rows):
        before = definitions[flow["from_stage_id"]]["device"]
        after = definitions[flow["to_stage_id"]]["device"]
        device = before if before == after else before + "→" + after
        db["stage_flows"].update((flow["from_stage_id"], flow["to_stage_id"]), {"device": device})

#処理済みセッションに工程を追加する
def add_missing_stages(db: Database):
    session_ids = set()
    for video in list(db["videos"].rows):
        for stage in list(db["stages"].rows_where("role = ?", [video["role"]])):
            key = (video["session_id"], stage["id"], video["role"])
            if get_session_stage(db, *key) is not None:
                continue
            db["session_stages"].insert(stage_row(video["session_id"], stage, video["role"]))
            session_ids.add(video["session_id"])
    for session_id in session_ids:
        refresh_progress(db, session_id)

#音声処理をセッションに反映する
def sync_stage_devices(db: Database):
    definitions = stage_definitions(db)
    for stage in list(db["session_stages"].rows):
        device = definitions[stage["stage_id"]]["device"]
        if stage["device"] != device:
            db["session_stages"].update((stage["session_id"], stage["stage_id"], stage["role"]), {"device": device})

def session_videos(db: Database, session_id: str) -> list[dict]:
    return list(db["videos"].rows_where("session_id = ?", [session_id], order_by = "role desc"))

#ハッシュ値が同じ動画
def find_video(db: Database, file_hash: str) -> dict | None:
    return find_row(db, "videos", sha256 = file_hash)

#ファイルハッシュ値を計算する
def calc_file_hash(path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)
    return sha256.hexdigest()

def to_number(value, kind):
    try:
        return kind(value)
    except (TypeError, ValueError):
        return None

#fpsに変換
def parse_rate(rate: str | None) -> float | None:
    numerator, _, denominator = (rate or "").partition("/")
    numerator = to_number(numerator, float)
    denominator = to_number(denominator or "1", float)
    if not numerator or not denominator:
        return None
    return numerator / denominator

#ffprobeの結果を取得する
def run_ffprobe(path: Path, options: list[str]) -> dict:
    command = ["ffprobe", "-v", "error", "-print_format", "json", *options, str(path)]
    result = subprocess.run(command, capture_output = True, text = True, encoding = "utf-8")
    if result.returncode != 0:
        raise ValueError(path.name + "を読み込めませんでした: " + result.stderr.strip())
    return json.loads(result.stdout)

#動画の情報を取得する
def probe_video(path: Path) -> dict:
    data = run_ffprobe(path, ["-show_format", "-show_streams"])

    streams = data.get("streams", [])
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), {})
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), {})
    file_format = data.get("format", {})

    return {
        "width": video.get("width"),
        "height": video.get("height"),
        "fps": parse_rate(video.get("avg_frame_rate")),
        "duration_sec": to_number(file_format.get("duration"), float),
        "frame_count": to_number(video.get("nb_frames"), int),
        "container": file_format.get("format_name"),
        "video_codec": video.get("codec_name"),
        "pixel_format": video.get("pix_fmt"),
        "audio_codec": audio.get("codec_name"),
        "audio_sample_rate": to_number(audio.get("sample_rate"), int),
        "audio_channels": audio.get("channels"),
        "size_bytes": to_number(file_format.get("size"), int),
    }

#先頭フレームの処理
def can_decode_frame(path: Path) -> bool:
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-"]
    return subprocess.run(command, capture_output = True).returncode == 0

#フレーム間隔を調べる
def probe_frame_intervals(path: Path) -> dict:
    data = run_ffprobe(path, ["-select_streams", "v:0", "-show_entries", "packet=pts_time"])
    times = sorted(t for t in (to_number(p.get("pts_time"), float) for p in data.get("packets", [])) if t is not None)
    intervals = [(after - before) * 1000 for before, after in zip(times, times[1:])]
    if not intervals:
        return {"interval_count": 0}

    median = statistics.median(intervals)
    irregular = [i for i in intervals if abs(i - median) > median * FRAME_INTERVAL_TOLERANCE]
    return {
        "constant": not irregular,
        "interval_count": len(intervals),
        "irregular_count": len(irregular),
        "median_ms": round(median, 3),
        "min_ms": round(min(intervals), 3),
        "max_ms": round(max(intervals), 3),
        "stdev_ms": round(statistics.pstdev(intervals), 3),
    }

#処理時間を見積もる
def estimate_seconds(info: dict, role: str) -> dict:
    duration = info["duration_sec"] or 0
    amounts = {
        "frame": info["frame_count"] or duration * (info["fps"] or 0),
        "frame_30fps": duration * 30,
        "duration": duration,
    }
    return {
        stage_id: round(amounts[basis] * rate, 1)
        for stage_id, (stage_role, basis, rate) in ESTIMATE_RATES.items()
        if stage_role == role
    }

#動画の状態確認
def validate_video(path: Path, role: str) -> dict:
    info = probe_video(path)
    if info["width"] is None or not can_decode_frame(path):
        raise ValueError(path.name + "の映像を読み込めませんでした")
    if role == "speaker" and info["audio_codec"] is None:
        raise ValueError(path.name + "に音声がありません(話し手の動画には音声が必要です)")

    warnings = []
    fps = info["fps"]
    if fps is None or fps < MIN_FPS:
        warnings.append("フレームレートが" + str(MIN_FPS) + "fps未満です(" + ("不明" if fps is None else f"{fps:.2f}") + "fps)")
    short_side = min(info["width"], info["height"])
    if short_side < MIN_SHORT_SIDE:
        warnings.append("解像度の短辺が" + str(MIN_SHORT_SIDE) + "px未満です(" + str(short_side) + "px)")

    return {**info, "frame_interval": probe_frame_intervals(path), "warnings": warnings,
            "estimates": estimate_seconds(info, role)}

#セッションを作る
def create_session(db: Database, base_name: str) -> tuple[str, str]:
    session_id = uuid.uuid4().hex
    session_name = base_name + "_" + session_id[:8]

    for parent, children in SESSION_FOLDERS.items():
        for child in children:
            (session_dir(session_name) / parent / child).mkdir(parents = True, exist_ok = True)

    time = now()
    db["sessions"].insert({
        "id": session_id,
        "name": session_name,
        "status": "waiting",
        "created_at": time,
        "updated_at": time,
    })
    db["session_ai"].insert({"session_id": session_id, "enabled": int(config.ENABLE_AI_LABELING)})
    return session_id, session_name

#入力動画をセッションに配置
def place_input(source: Path, input_path: Path, move: bool):
    with write_output(input_path) as temp_path:
        if move:
            shutil.move(source, temp_path)
        else:
            shutil.copy2(source, temp_path)

#動画の確認結果のJSON化
def encode_checked(checked: dict) -> dict:
    return {
        "frame_interval": json.dumps(checked["frame_interval"]),
        "warnings": json.dumps(checked["warnings"], ensure_ascii = False),
        "estimates": json.dumps(checked["estimates"]),
    }

#セッションに動画を記録
def add_video(db: Database, session_id: str, session_name: str, role: str, source: Path, file_hash: str, checked: dict, move: bool) -> str:
    place_input(source, session_dir(session_name) / role / "input" / source.name, move)

    video_id = uuid.uuid4().hex
    db["videos"].insert({
        "id": video_id,
        "session_id": session_id,
        "role": role,
        "original_name": source.name,
        "sha256": file_hash,
        **checked,
        **encode_checked(checked),
        "status": "waiting",
        "step": "待機中",
        "updated_at": now(),
    })

    #動画内の人物
    db["persons"].insert({"id": uuid.uuid4().hex, "video_id": video_id})

    return video_id

#工程をセッションに登録する
def add_video_stages(db: Database, session_id: str, role: str, estimates: dict):
    time = now()
    for stage in db["stages"].rows_where("role in (?, 'each')", [role]):
        validated = stage["id"] == "validate"
        db["session_stages"].insert({
            **stage_row(session_id, stage, role),
            "status": "done" if validated else "waiting",
            "estimated_sec": estimates.get(stage["id"]),
            "started_at": time if validated else None,
            "finished_at": time if validated else None,
            "actual_sec": 0 if validated else None,
        }, replace = True)

#セッションの工程を登録する
def add_common_stages(db: Database, session_id: str):
    for stage in db["stages"].rows_where("role = 'common'"):
        db["session_stages"].insert(stage_row(session_id, stage, "common"), ignore = True)

#セッションの工程の進捗
def get_session_stage(db: Database, session_id: str, stage_id: str, role: str) -> dict | None:
    return find_row(db, "session_stages", session_id = session_id, stage_id = stage_id, role = role)

def is_stage_done(db: Database, session_id: str, stage_id: str, role: str) -> bool:
    stage = get_session_stage(db, session_id, stage_id, role)
    return stage is not None and stage["status"] == "done"

def is_ai_enabled(db: Database, session_id: str) -> bool:
    return bool(db["session_ai"].get(session_id)["enabled"])


#工程の開始条件の確認
def can_start_stage(db: Database, session_id: str, stage_id: str, role: str) -> bool:
    if stage_id in LABEL_DEPENDENT and not is_ai_enabled(db, session_id):
        return False
    for flow in db["stage_flows"].rows_where("to_stage_id = ?", [stage_id]):
        required_id = flow["from_stage_id"]
        required_role = flow["from_role"] or db["stages"].get(required_id)["role"]
        if flow["from_role"] and role != "common" and flow["from_role"] != role:
            continue
        if not is_stage_done(db, session_id, required_id, required_role):
            return False
    return True

#待機工程を開始状態にする
def refresh_ready_stages(db: Database, session_id: str):
    for stage in list(db["session_stages"].rows_where("session_id = ? and status = 'waiting'", [session_id])):
        if can_start_stage(db, session_id, stage["stage_id"], stage["role"]):
            key = (session_id, stage["stage_id"], stage["role"])
            db["session_stages"].update(key, {"status": "ready", "ready_at": now()})

#工程とセッションの状態更新
def refresh_progress(db: Database, session_id: str):
    refresh_ready_stages(db, session_id)
    refresh_session(db, session_id)

#工程の状態を確認する
def is_stage_current(session_id: str, stage_id: str, role: str, output_path: Path) -> bool:
    with open_db() as db:
        stage = get_session_stage(db, session_id, stage_id, role)
        if stage is None or stage["status"] != "done":
            return False
        return stage["version"] == db["stages"].get(stage_id)["version"] and output_path.exists()

#各工程を開始する
def start_stage(session_id: str, stage_id: str, role: str) -> bool:
    with locked_db() as db:
        if stage_id in AI_STAGES and not is_ai_enabled(db, session_id):
            return False
        stage = get_session_stage(db, session_id, stage_id, role)
        if stage is None or stage["status"] == "processing":
            return False
        if db["sessions"].get(session_id)["queue_id"] is None:
            raise RuntimeError("処理待ちから外れたため" + db["stages"].get(stage_id)["label"] + "を開始しません")
        if not can_start_stage(db, session_id, stage_id, role):
            raise ValueError(db["stages"].get(stage_id)["label"] + "の開始条件を満たしていません")
        db["session_stages"].update((session_id, stage_id, role), {
            "status": "processing", "version": db["stages"].get(stage_id)["version"],
            "started_at": now(), "finished_at": None, "actual_sec": None, "error": None,
            "clips_done": None, "clips_total": None,
        })
        refresh_session(db, session_id)

    write_session_json(session_id)
    return True

#やり直す工程を待機に戻す
def reset_stages(session_id: str, role: str, stage_ids: list[str]):
    with locked_db() as db:
        for stage_id in stage_ids:
            db["session_stages"].update((session_id, stage_id, role), {"status": "waiting", "ready_at": None})

        if "features" in stage_ids:
            db.execute("""UPDATE session_stages SET status='waiting', ready_at=NULL
                          WHERE session_id=? AND role='listener'
                          AND stage_id IN ('gaze','motion','clips','background','actions')""", [session_id])
        if "transcript" in stage_ids or "features" in stage_ids:
            db.execute("""UPDATE session_stages SET status='waiting', ready_at=NULL
                          WHERE session_id=? AND role='common' AND stage_id IN ('labels','review','dataset')""",
                       [session_id])
        refresh_progress(db, session_id)

    write_session_json(session_id)

#クリップの進捗を記録する
def update_clip_progress(session_id: str, stage_id: str, role: str, done: int, total: int):
    with open_db() as db:
        db["session_stages"].update((session_id, stage_id, role), {"clips_done": done, "clips_total": total})
        if stage_id in AI_STAGES and done < total and not is_ai_enabled(db, session_id):
            raise LabelingPaused()

#工程を終える
def finish_stage(session_id: str, stage_id: str, role: str, status: str, error: str | None = None):
    with open_db() as db:
        key = (session_id, stage_id, role)
        started_at = db["session_stages"].get(key)["started_at"]
        finished_at = now()
        actual_sec = None
        if started_at:
            actual_sec = (datetime.fromisoformat(finished_at) - datetime.fromisoformat(started_at)).total_seconds()
        db["session_stages"].update(key, {
            "status": status, "finished_at": finished_at, "actual_sec": actual_sec, "error": error,
        })
        refresh_progress(db, session_id)

    write_session_json(session_id)

#進捗確認と実行
def run_stage(session_id: str, stage_id: str, role: str, task, output_path: Path, force: bool = False) -> bool:
    if not force and is_stage_current(session_id, stage_id, role, output_path):
        return False
    if not start_stage(session_id, stage_id, role):
        if stage_id in AI_STAGES:
            with open_db() as db:
                if not is_ai_enabled(db, session_id):
                    return False
        raise RuntimeError(stage_id + "の工程を開始できません")
    try:
        task()
    except CancelledError:
        reset_interrupted_stages([(session_id, stage_id, role)])
        raise
    except LabelingPaused:
        reset_interrupted_stages([(session_id, stage_id, role)])
        return False
    except Exception as error:
        finish_stage(session_id, stage_id, role, "error", str(error))
        raise
    finish_stage(session_id, stage_id, role, "done")
    return True

#工程のセッションを探す
def find_stage_targets(stage_id: str, session_ids) -> list[dict]:
    with open_db() as db:
        targets = []
        for stage in db["session_stages"].rows_where("stage_id = ? and status != 'processing'", [stage_id]):
            if stage["session_id"] in session_ids and can_start_stage(db, stage["session_id"], stage_id, stage["role"]):
                stage["session_name"] = db["sessions"].get(stage["session_id"])["name"]
                if stage_id in AI_STAGES:
                    stage["checkpoint_id"] = db["session_ai"].get(stage["session_id"])["checkpoint_id"]
                targets.append(stage)
        return targets

#工程状態の確認
def check_stage(session_id: str, stage_id: str, role: str) -> tuple[str | None, bool]:
    with open_db() as db:
        stage = get_session_stage(db, session_id, stage_id, role)
        if stage is None:
            return None, False
        return stage["status"], can_start_stage(db, session_id, stage_id, role)

#各部品の工程
def list_stages(device: str) -> list[dict]:
    with open_db() as db:
        return list(db["stages"].rows_where("device = ?", [device], order_by = "sort_order"))

#処理中の動画を待機中に戻す
def reset_interrupted_stages(keys: list[tuple[str, str, str]] | None = None):
    session_ids = set()
    with open_db() as db:
        for stage in list(db["session_stages"].rows_where("status = 'processing'")):
            key = (stage["session_id"], stage["stage_id"], stage["role"])
            if keys is not None and key not in keys:
                continue
            db["session_stages"].update(key, {"status": "waiting", "started_at": None, "clips_done": None, "clips_total": None})
            session_ids.add(stage["session_id"])
        if keys is None:
            for video in list(db["videos"].rows_where("status = 'processing'")):
                db["videos"].update(video["id"], {"status": "waiting", "step": "待機中", "updated_at": now()})
                session_ids.add(video["session_id"])
        for session_id in session_ids:
            refresh_progress(db, session_id)

    for session_id in session_ids:
        write_session_json(session_id)


#"処理待ち系処理"
def queue_session(session_id: str):
    with locked_db() as db:
        queue_id = uuid.uuid4().hex
        previous = db["session_ai"].get(session_id)
        # OFFで完了したセッションの再投入時は、以前の途中保存を引き継ぐ。
        checkpoint = previous["checkpoint_id"] if not previous["enabled"] else None
        db["session_ai"].update(session_id, {
            "enabled": int(config.ENABLE_AI_LABELING), "checkpoint_id": checkpoint or queue_id,
        })
        db["sessions"].update(session_id, {
            "queue_id": queue_id, "phase": 0, "halt_reason": None, "checks": None, "updated_at": now(),
        })
        refresh_session(db, session_id)

#セッション結果を記録
def record_check(session_id: str, step: str, items: list[dict], phase: int | None, halt_reason: str | None):
    with open_db() as db:
        checks = json.loads(db["sessions"].get(session_id)["checks"] or "{}")
        checks[step] = {"items": items, "checked_at": now()}
        values = {"checks": json.dumps(checks, ensure_ascii = False), "updated_at": now()}
        if phase is not None:
            values["phase"] = phase
        if halt_reason is not None:
            values["halt_reason"] = halt_reason
        db["sessions"].update(session_id, values)
        refresh_session(db, session_id)

    write_session_json(session_id)
    
def get_session(db: Database, session_id: str) -> dict:
    session = find_row(db, "sessions", id = session_id)
    if session is None:
        raise ValueError("セッションが見つかりません")
    return session


#保留セッションの操作・状態変更
def get_idle_session(db: Database, session_id: str) -> dict:
    session = get_session(db, session_id)
    if session["queue_id"] is not None:
        raise ValueError("処理待ち・処理中のセッションは操作できません")
    return session

def release_hold(session_id: str) -> int:
    with locked_db() as db:
        session = get_idle_session(db, session_id)
        if session["excluded"]:
            raise ValueError("除外したセッションは続行できません")
        if not session["halt_reason"]:
            raise ValueError("保留中のセッションではありません")

        step = CHECK_STEPS[session["phase"]]
        checks = json.loads(session["checks"] or "{}")
        if step in checks:
            checks[step]["continued_at"] = now()
        phase = session["phase"] + 1
        values = {"phase": phase, "halt_reason": None, "checks": json.dumps(checks, ensure_ascii = False), "updated_at": now()}
        if phase == 1:
            queue_id = uuid.uuid4().hex
            db["session_ai"].update(session_id, {"enabled": int(config.ENABLE_AI_LABELING)})
            values |= {"queue_id": queue_id, "cpu_done_id": queue_id}
        db["sessions"].update(session_id, values)
        refresh_session(db, session_id)

    write_session_json(session_id)
    return phase

#再処理する
def requeue_session(session_id: str):
    with open_db() as db:
        session = get_idle_session(db, session_id)
        if session["excluded"]:
            raise ValueError("除外したセッションは再処理できません")
    queue_session(session_id)
    write_session_json(session_id)

#除外と取り消し  ""
def set_excluded(session_id: str, excluded: bool):
    with locked_db() as db:
        get_idle_session(db, session_id)
        db["sessions"].update(session_id, {"excluded": int(excluded), "updated_at": now()})
        refresh_session(db, session_id)

    write_session_json(session_id)

#対象セッション一覧
def list_queued_sessions() -> list[dict]:
    with open_db() as db:
        sessions = []
        for session in db["sessions"].rows_where("queue_id is not null", order_by = "created_at"):
            videos = {
                video["role"]: {"id": video["id"], "original_name": video["original_name"]}
                for video in session_videos(db, session["id"])
            }
            sessions.append({"id": session["id"], "name": session["name"], "queue_id": session["queue_id"],
                             "ai_enabled": is_ai_enabled(db, session["id"]),
                             "cpu_done_id": session["cpu_done_id"], "phase": session["phase"],
                             "halt_reason": session["halt_reason"], "videos": videos})
        return sessions

def is_queued(db: Database, session_id: str, queue_id: str) -> bool:
    return db["sessions"].count_where("id = ? AND queue_id = ?", [session_id, queue_id]) > 0


#処理待ちの状態から外す処理
def leave_queue(db: Database, session_id: str):
    db["sessions"].update(session_id, {"queue_id": None, "cpu_done_id": None, "updated_at": now()})

def check_queue_active(session_id: str, queue_id: str):
    with open_db() as db:
        if not is_queued(db, session_id, queue_id):
            raise CancelledError("処理待ちから外れました")


def finish_cpu_queue(session_id: str, queue_id: str):
    with locked_db() as db:
        if is_queued(db, session_id, queue_id):
            db["sessions"].update(session_id, {"cpu_done_id": queue_id})

def finish_queue(session_id: str, queue_id: str, checked_ai: bool | None = None):
    with locked_db() as db:
        if is_queued(db, session_id, queue_id):
            if checked_ai is not None and checked_ai != is_ai_enabled(db, session_id):
                # 検査と同時に設定が変わった場合、古い結果でキューを閉じない。
                db["sessions"].update(session_id, {"phase": 1, "halt_reason": None})
                refresh_session(db, session_id)
                return
            leave_queue(db, session_id)

def stop_all_queues():
    with locked_db() as db:
        for session in list(db["sessions"].rows_where("queue_id is not null")):
            leave_queue(db, session["id"])

def has_processing() -> bool:
    with open_db() as db:
        return (db["session_stages"].count_where("status = 'processing'") > 0
                or db["videos"].count_where("status = 'processing'") > 0)


#最後の記録が新しいか
def is_fresh(heartbeat_at: str) -> bool:
    elapsed = datetime.now().astimezone() - datetime.fromisoformat(heartbeat_at)
    return elapsed.total_seconds() < HEARTBEAT_TIMEOUT_SEC

#ジョブ管理プロセスを登録する
def claim_worker(pid: int) -> bool:
    with locked_db() as db:
        worker = find_row(db, "workers", id = WORKER_ID)
        if worker is not None and worker["pid"] != pid and is_fresh(worker["heartbeat_at"]):
            return False
        db["workers"].upsert({"id": WORKER_ID, "pid": pid, "heartbeat_at": now()}, pk = "id")
        return True

def beat_worker(pid: int):
    with open_db() as db:
        worker = find_row(db, "workers", id = WORKER_ID)
        if worker is not None and worker["pid"] == pid:
            db["workers"].update(WORKER_ID, {"heartbeat_at": now()})

#ジョブ管理プロセスの登録解除
def release_worker(pid: int):
    with open_db() as db:
        db["workers"].delete_where("id = ? and pid = ?", [WORKER_ID, pid])

def worker_alive() -> bool:
    with open_db() as db:
        worker = find_row(db, "workers", id = WORKER_ID)
        return worker is not None and is_fresh(worker["heartbeat_at"])

#セッション内の、区分の動画
def find_session_video(session_id: str, role: str) -> dict:
    with open_db() as db:
        return next(db["videos"].rows_where("session_id = ? AND role = ?", [session_id, role]))

#聞き手の動画名と出力先
def listener_output(target: dict, folder: str = "") -> tuple[str, Path]:
    video_name = find_session_video(target["session_id"], "listener")["original_name"]
    return video_name, session_dir(target["session_name"]) / "listener" / folder

#動画の処理状態
def get_video(video_id: str) -> dict:
    with open_db() as db:
        return db["videos"].get(video_id)

#ファイル名の作成
def pair_key(name: str, role: str) -> str:
    key = name.split(".")[0]
    for word in ROLE_WORDS[role]:
        key = re.sub(r"[_\-\s]*" + re.escape(word) + r"[_\-\s]*", "_", key, flags = re.IGNORECASE)
    return key.strip("_").lower()

#話し手と聞き手の動画を組にする
def pair_videos(folders: dict[str, list[Path]]) -> tuple[list[dict[str, Path]], list[tuple[str, Path]]]:
    keyed = {}
    for role, paths in folders.items():
        keyed[role] = {}
        for path in paths:
            key = pair_key(path.name, role)
            if key in keyed[role]:
                raise ValueError(ROLE_LABELS[role] + "のフォルダに、組の名前が同じ動画が複数あります: " + keyed[role][key].name + ", " + path.name)
            keyed[role][key] = path

    speakers = keyed.get("speaker", {})
    listeners = keyed.get("listener", {})
    pairs = [{"speaker": speakers[key], "listener": listeners[key]} for key in sorted(speakers.keys() & listeners.keys())]
    unmatched = [
        (role, path)
        for role, videos in keyed.items()
        for key, path in sorted(videos.items())
        if key not in speakers or key not in listeners
    ]
    return pairs, unmatched

#動画の組をセッションとして登録し、ハッシュ値を確認
def register_session(sources: dict[str, Path], move: bool) -> dict:
    if set(sources) != set(ROLE_LABELS):
        raise ValueError("話し手と聞き手の動画が両方そろわないと、セッションを作れません")

    hashes ={role: calc_file_hash(path) for role, path in sources.items()}

    with open_db() as db:
        found = {role: find_video(db, file_hash) for role, file_hash in hashes.items()}

        session_ids = {row["session_id"] for row in found.values() if row is not None}
        if len(session_ids) > 1:
            raise ValueError("話し手と聞き手の動画が、別々のセッションに登録されています")
        session_id = session_ids.pop() if session_ids else None

        #登録前に確認する
        taken_roles = {video["role"] for video in session_videos(db, session_id)} if session_id else set()
        for role, path in sources.items():
            row = found[role]
            if row is not None and row["role"] != role:
                raise ValueError(path.name + "は既に" + ROLE_LABELS[row["role"]] + "の動画として登録されています")
            if row is None and role in taken_roles:
                raise ValueError("組になる動画のセッションに、別の" + ROLE_LABELS[role] + "の動画が登録されています")

        checked = {role: validate_video(path, role) for role, path in sources.items() if found[role] is None}

        if session_id is None:
            base_name = sources.get("speaker", sources.get("listener")).stem
            session_id, session_name = create_session(db, base_name)
        else:
            session_name = db["sessions"].get(session_id)["name"]

        add_common_stages(db, session_id)

        videos = {}
        for role, path in sources.items():
            row = found[role]
            if row is not None:
                input_path = session_dir(session_name) / role / "input" / row["original_name"]
                if not input_path.exists():
                    place_input(path, input_path, move)
                if row["status"] != "done" and get_session_stage(db, session_id, "validate", role) is None:
                    rechecked = validate_video(input_path, role)
                    db["videos"].update(row["id"], encode_checked(rechecked))
                    add_video_stages(db, session_id, role, rechecked["estimates"])
                    row = db["videos"].get(row["id"])
                videos[role] = {"id": row["id"], "original_name": row["original_name"], "status": row["status"],
                                "warnings": json.loads(row["warnings"] or "[]")}
            else:
                video_id = add_video(db, session_id, session_name, role, path, hashes[role], checked[role], move)
                add_video_stages(db, session_id, role, checked[role]["estimates"])
                videos[role] = {"id": video_id, "original_name": path.name, "status": "waiting",
                                "warnings": checked[role]["warnings"]}

        refresh_progress(db, session_id)

    write_session_json(session_id)
    return {"id": session_id, "name": session_name, "videos": videos}

#セッションの状態決定
def refresh_session(db: Database, session_id: str):
    videos = session_videos(db, session_id)
    stages = list(db["session_stages"].rows_where("session_id = ?", [session_id]))
    if not is_ai_enabled(db, session_id):
        stages = [s for s in stages if s["stage_id"] not in LABEL_DEPENDENT or s["status"] == "processing"]
    statuses = {video["status"] for video in videos} | {stage["status"] for stage in stages}
    if "ready" in statuses:
        statuses.add("waiting")
    status = next((name for name in ["error", "processing", "waiting"] if name in statuses), "done")
    session = db["sessions"].get(session_id)
    if session["excluded"]:
        status = "excluded"
    elif session["halt_reason"]:
        status = "hold"
    video_ids = {video["role"]: video["id"] for video in videos}
    db["sessions"].update(session_id, {
        "status": status,
        "speaker_video_id": video_ids.get("speaker"),
        "listener_video_id": video_ids.get("listener"),
        "stages_done": sum(1 for stage in stages if stage["status"] == "done"),
        "stages_total": len(stages),
        "updated_at": now(),
    })

#動画の処理状態を記録する
def update_video_status(video_id: str, status: str, step: str, error: str | None = None):
    with open_db() as db:
        db["videos"].update(video_id, {"status": status, "step": step, "error": error, "updated_at": now()})
        session_id = db["videos"].get(video_id)["session_id"]
        refresh_session(db, session_id)

    write_session_json(session_id)

#処理時の設定を記録する
def record_settings(session_id: str, settings: dict):
    with open_db() as db:
        db["sessions"].update(session_id, {"settings": json.dumps(settings, ensure_ascii = False), "updated_at": now()})

    write_session_json(session_id)

#セッション工程の一覧
def session_stage_list(db: Database, session_id: str) -> list[dict]:
    enabled = is_ai_enabled(db, session_id)
    definitions = stage_definitions(db)
    stages = []
    for stage in db["session_stages"].rows_where("session_id = ?", [session_id]):
        stage.pop("session_id")
        if not enabled and stage["stage_id"] in LABEL_DEPENDENT and stage["status"] != "processing":
            stage.update(status="skipped", actual_sec=None, started_at=None, finished_at=None,
                         error=None, clips_done=None, clips_total=None)
        stage["label"] = definitions[stage["stage_id"]]["label"]
        stage["sort_order"] = definitions[stage["stage_id"]]["sort_order"]
        stages.append(stage)
    stages.sort(key = lambda stage: (definitions[stage["stage_id"]]["sort_order"], stage["role"]))
    return stages

#動画内人物と参加者
def video_person(db: Database, video_id: str) -> dict:
    person = find_row(db, "persons", video_id = video_id)
    participant_id = person["participant_id"] if person else None
    participant = db["participants"].get(participant_id) if participant_id else None
    return {
        "participant_id": participant_id,
        "participant_name": participant["name"] if participant else None,
        "submission_no": person["submission_no"] if person else None,
    }

def list_participants() -> list[dict]:
    with open_db() as db:
        counts = {}
        for person in db["persons"].rows_where("participant_id is not null"):
            counts[person["participant_id"]] = counts.get(person["participant_id"], 0) + 1
        return [
            {"id": participant["id"], "name": participant["name"], "note": participant["note"],
             "video_count": counts.get(participant["id"], 0)}
            for participant in db["participants"].rows_where(order_by = "id")
        ]


#参加者の登録と割り当て
def create_participant(name: str, note: str | None = None) -> dict:
    name = name.strip()
    if not name:
        raise ValueError("参加者の名前を入力してください")
    with locked_db() as db:
        numbers = [int(participant["id"][1:]) for participant in db["participants"].rows if participant["id"][1:].isdigit()]
        participant_id = "P" + str(max(numbers, default = 0) + 1).zfill(4)
        db["participants"].insert({"id": participant_id, "name": name, "note": note, "created_at": now()})
    return {"id": participant_id, "name": name, "note": note, "video_count": 0}

def assign_participant(session_id: str, role: str, participant_id: str | None, submission_no: int | None):
    with locked_db() as db:
        video = find_row(db, "videos", session_id = session_id, role = role)
        if video is None:
            raise ValueError("動画が見つかりません")
        if participant_id is not None and db["participants"].count_where("id = ?", [participant_id]) == 0:
            raise ValueError("参加者が見つかりません")
        person = find_row(db, "persons", video_id = video["id"])
        values = {"participant_id": participant_id, "submission_no": submission_no}
        if person is None:
            db["persons"].insert({"id": uuid.uuid4().hex, "video_id": video["id"], **values})
        else:
            db["persons"].update(person["id"], values)

    write_session_json(session_id)

#動画のずれ補正結果を取得
def sync_trim(sync: dict | None, role: str) -> Trim:
    if not sync or "error" in sync:
        return NO_TRIM
    return sync["start_ms"][role], sync["duration_ms"]

#処理後の動画時間の取得
def video_durations(videos: list[dict], sync: dict | None = None) -> dict[str, int | None]:
    return {
        v["role"]: sync_trim(sync, v["role"])[1] or (round(v["duration_sec"] * 1000) if v["duration_sec"] else None)
        for v in videos
    }

def video_timing(session: dict, videos: list[dict]) -> dict:
    saved = json.loads(session["video_timing"] or "{}")
    durations = video_durations(videos, saved.get("sync"))
    speaker, listener = durations.get("speaker"), durations.get("listener")
    return {
        "duration_ms": durations,
        "duration_delta_ms": listener - speaker if speaker is not None and listener is not None else None,
        "sync": saved.get("sync"),
        "anchors": saved.get("anchors", []),
        "playback_extremes": saved.get("playback_extremes", {}),
    }

#元の動画の長さ
def load_durations(session_id: str) -> dict[str, int | None]:
    with open_db() as db:
        return video_durations(session_videos(db, session_id))

def load_sync(session_id: str) -> dict | None:
    with open_db() as db:
        return json.loads(get_session(db, session_id)["video_timing"] or "{}").get("sync")

#動画のずれ補正結果を保存
def save_sync(session_id: str, sync: dict):
    with locked_db() as db:
        session = get_session(db, session_id)
        timing = video_timing(session, session_videos(db, session_id))
        durations = video_durations(session_videos(db, session_id), sync)
        saved = {"sync": sync, "anchors": timing["anchors"], "playback_extremes": timing["playback_extremes"]}
        values = {"updated_at": now()}

        old, new = [{role: sync_trim(entry, role) for role in ROLE_LABELS} for entry in (timing["sync"], sync)]
        if old != new:
            shift = {role: old[role][0] - new[role][0] for role in ROLE_LABELS}
            anchors = [{role + "_ms": point[role + "_ms"] + shift[role] for role in ROLE_LABELS} for point in saved["anchors"]]
            saved["anchors"] = [
                {**point, "delta_ms": point["listener_ms"] - point["speaker_ms"]} for point in anchors
                if all(0 <= point[role + "_ms"] <= durations[role] for role in ROLE_LABELS)
            ]
            saved["playback_extremes"] = {}
            limit = min(durations.values())
            intervals = [
                {"start_ms": max(entry["start_ms"] + min(shift.values()), 0),
                 "end_ms": min(entry["end_ms"] + max(shift.values()), limit)}
                for entry in json.loads(session["review_exclusions"] or "[]")
            ]
            values["review_exclusions"] = json.dumps([entry for entry in intervals if entry["start_ms"] < entry["end_ms"]])

        db["sessions"].update(session_id, {**values, "video_timing": json.dumps(saved, ensure_ascii = False)})
    write_session_json(session_id)


def update_video_timing(session_id: str, speaker_ms: int, listener_ms: int,
                        remove: bool = False, playback: bool = False) -> dict:
    with locked_db() as db:
        timing = video_timing(get_session(db, session_id), session_videos(db, session_id))
        durations = timing["duration_ms"]
        if set(durations) != {"speaker", "listener"}:
            raise ValueError("話し手と聞き手の両方の動画が必要です")
        if not remove:
            for role, ms in (("speaker", speaker_ms), ("listener", listener_ms)):
                if ms < 0 or (not playback and (durations[role] is None or ms > durations[role])):
                    raise ValueError("各動画の長さの範囲内で時刻を指定してください")
        delta = listener_ms - speaker_ms
        point = {"speaker_ms": speaker_ms, "listener_ms": listener_ms, "delta_ms": delta}
        anchors = timing["anchors"]
        extremes = timing["playback_extremes"]
        if playback:
            if remove or not delta:
                raise ValueError("再生時刻差が不正です")
            key = "positive" if delta > 0 else "negative"
            if key in extremes and abs(delta) <= abs(extremes[key]["delta_ms"]):
                return timing
            extremes[key] = point
        elif remove:
            if point in anchors:
                anchors.remove(point)
        else:
            if point in anchors:
                return timing
            if any((a["speaker_ms"] - speaker_ms) * (a["listener_ms"] - listener_ms) <= 0 for a in anchors):
                raise ValueError("既存の対応点と時刻が重複または逆転しています。修正する点を先に削除してください")
            anchors.append(point)
            anchors.sort(key=lambda p: p["speaker_ms"])
        saved = {"sync": timing["sync"], "anchors": anchors, "playback_extremes": extremes}
        db["sessions"].update(session_id, {"video_timing": json.dumps(saved, ensure_ascii = False), "updated_at": now()})
    write_session_json(session_id)
    return timing


#セッションの処理状態
def get_session_status(session_id: str) -> dict | None:
    with open_db() as db:
        session = find_row(db, "sessions", id = session_id)
        if session is None:
            return None
        videos = [
            {"role": video["role"], "original_name": video["original_name"], "status": video["status"],
             "step": video["step"], "error": video["error"], "warnings": json.loads(video["warnings"] or "[]"),
             "fps": video["fps"], "width": video["width"], "height": video["height"],
             "duration_sec": video["duration_sec"], "updated_at": video["updated_at"],
             **video_person(db, video["id"])}
            for video in session_videos(db, session_id)
        ]
        queue_id = session["queue_id"]
        return {"id": session_id, "name": session["name"], "status": session["status"],
                "ai_enabled": is_ai_enabled(db, session_id),
                "running": queue_id is not None,
                "cpu_running": queue_id is not None and session["cpu_done_id"] != queue_id,
                "phase": session["phase"], "halt_reason": session["halt_reason"],
                "excluded": bool(session["excluded"]),
                "review_exclusions": json.loads(session["review_exclusions"] or "[]"),
                "video_timing": video_timing(session, videos),
                "checks": json.loads(session["checks"] or "{}"),
                "videos": videos, "stages": session_stage_list(db, session_id)}

#変換が完了した30fps動画
def review_videos(session_id: str | None = None) -> list[tuple[str, str, str, Path]]:
    where = "stage_id = role || '_video'"
    params = []
    if session_id is not None:
        where += " and session_id = ?"
        params.append(session_id)
    videos = []
    with open_db() as db:
        for row in db["finished_videos"].rows_where(where, params, order_by = "created_at desc"):
            role = row["role"]
            folder = session_dir(row["session_name"]) / role / OUTPUT_FOLDERS[role]
            path = fps_output_path(row["original_name"], folder)
            if path.is_file():
                videos.append((row["session_id"], row["session_name"], role, path))
    return videos

def update_review_exclusions(session_id: str, start_ms: int, end_ms: int, remove: bool = False) -> list[dict]:
    with locked_db() as db:
        session = get_session(db, session_id)
        intervals = json.loads(session["review_exclusions"] or "[]")
        interval = {"start_ms": start_ms, "end_ms": end_ms}
        if remove:
            intervals = [entry for entry in intervals if entry != interval]
        elif interval not in intervals:
            timing = video_timing(session, session_videos(db, session_id))
            durations = [ms for ms in timing["duration_ms"].values() if ms]
            if not 0 <= start_ms < end_ms or not durations or end_ms > min(durations):
                raise ValueError("動画の範囲内で開始位置より後に終了位置を指定してください")
            intervals.append(interval)
            intervals.sort(key=lambda entry: entry["start_ms"])
        db["sessions"].update(session_id, {"review_exclusions": json.dumps(intervals), "updated_at": now()})
    write_session_json(session_id)
    return intervals

def review_transcript(session_id: str) -> list[dict] | None:
    with open_db() as db:
        video = find_row(db, "finished_videos", session_id = session_id, role = "speaker", stage_id = "transcript")
    if video is None:
        return None
    folder = session_dir(video["session_name"]) / "speaker" / "transcript"
    path = transcript_output_path(video["original_name"], folder)
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            return [{"start_ms": float(row["start_ms"]), "end_ms": float(row["end_ms"]), "text": row["text"]}
                    for row in csv.DictReader(file) if row["text"]]
    except FileNotFoundError:
        return None

#セッションID
def list_session_ids() -> list[str]:
    with open_db() as db:
        return [session["id"] for session in db["sessions"].rows_where(order_by = "created_at")]

#待機中のセッション
def list_waiting_sessions() -> list[dict]:
    with open_db() as db:
        sessions = []
        for session in db["sessions"].rows_where("status not in ('hold', 'excluded')", order_by = "created_at"):
            stages = [stage for stage in session_stage_list(db, session["id"]) if stage["status"] in ("waiting", "ready")]
            if stages:
                sessions.append({"id": session["id"], "name": session["name"], "status": session["status"], "stages": stages})
        return sessions

#セッションを一度削除する
def reset_all():
    with open_db() as db:
        names = [session["name"] for session in db["sessions"].rows]
        for table in ["processed_frames", "clips", "persons", "session_stages", "videos", "sessions"]:
            db[table].delete_where()

    for name in names:
        shutil.rmtree(session_dir(name), ignore_errors = True)
    shutil.rmtree(UPLOAD_TMP_DIR, ignore_errors = True)

#JSONに書き出す
def write_session_json(session_id: str):
    with open_db() as db:
        session = db["sessions"].get(session_id)
        ai_enabled = is_ai_enabled(db, session_id)
        videos = session_videos(db, session_id)
        persons = {video["id"]: list(db["persons"].rows_where("video_id = ?", [video["id"]])) for video in videos}
        stages = session_stage_list(db, session_id)

    data = {
        "ai_enabled": ai_enabled,
        "id": session["id"],
        "name": session["name"],
        "status": session["status"],
        "phase": session["phase"],
        "halt_reason": session["halt_reason"],
        "excluded": bool(session["excluded"]),
        "review_exclusions": json.loads(session["review_exclusions"] or "[]"),
        "video_timing": video_timing(session, videos),
        "checks": json.loads(session["checks"]) if session["checks"] else None,
        "created_at": session["created_at"],
        "updated_at": session["updated_at"],
        "settings": json.loads(session["settings"]) if session["settings"] else None,
        "videos": [
            {
                "id": video["id"],
                "role": video["role"],
                "original_name": video["original_name"],
                "sha256": video["sha256"],
                "persons": [
                    {"id": person["id"], "participant_id": person["participant_id"], "submission_no": person["submission_no"]}
                    for person in persons[video["id"]]
                ],
                "info": {column: video[column] for column in INFO_COLUMNS},
                "frame_interval": json.loads(video["frame_interval"]) if video["frame_interval"] else None,
                "warnings": json.loads(video["warnings"]) if video["warnings"] else [],
                "estimates": json.loads(video["estimates"]) if video["estimates"] else None,
                "status": video["status"],
                "step": video["step"],
                "error": video["error"],
                "updated_at": video["updated_at"],
            }
            for video in videos
        ],
        "stages": stages,
    }

    with JSON_LOCK, write_output(session_dir(session["name"]) / "session.json") as temp_path:
        with open(temp_path, "w", encoding = "utf-8") as file:
            json.dump(data, file, ensure_ascii = False, indent = 2)
