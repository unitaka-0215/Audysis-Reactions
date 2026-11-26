import hashlib
import json
import shutil
import sqlite3
import statistics
import subprocess
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from sqlite_utils import Database

#セッションと記録の保存
AUDYSIS_DIR = Path.home() / "Audysis-Output"
DB_PATH = AUDYSIS_DIR / "audysis.db"
UPLOAD_TMP_DIR = AUDYSIS_DIR / "_uploads"

#表の定義
SCHEMA_PATH = Path(__file__).parent / "schema.sql"

#フォルダ構造
SESSION_FOLDERS = {
    "speaker": ["input", "video", "audio", "transcript"],
    "listener": ["input", "features", "clips"],
    "common": ["labels", "review", "dataset"],
}

#前処理の出力フォルダ
OUTPUT_FOLDERS = {"speaker": "video", "listener": "features"}

ROLE_LABELS = {"speaker": "話し手", "listener": "聞き手"}

#動画確認の基準
MIN_FPS = 24
MIN_SHORT_SIDE = 480
FRAME_INTERVAL_TOLERANCE = 0.1

#処理時間の見積もり
ESTIMATE_RATES = {
    "speaker_video": ("speaker", "frame", 0.005),
    "speaker_audio": ("speaker", "duration", 0.01),
    "transcript": ("speaker", "duration", 0.5),
    "listener_video": ("listener", "frame", 0.005),
    "features": ("listener", "frame_30fps", 0.03),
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


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec = "seconds")

def session_dir(session_name: str) -> Path:
    return AUDYSIS_DIR / session_name

@contextmanager
def open_db() -> Iterator[Database]:
    AUDYSIS_DIR.mkdir(parents = True, exist_ok = True)
    db = Database(sqlite3.connect(DB_PATH, timeout = 30))
    db.execute("PRAGMA foreign_keys = ON")
    try:
        yield db
    finally:
        db.close()

#SQLテーブルを作る
def init_db():
    with open_db() as db:
        db.executescript(SCHEMA_PATH.read_text(encoding = "utf-8"))
        for column in ["frame_interval", "warnings", "estimates"]:
            if column not in db["videos"].columns_dict:
                db["videos"].add_column(column, str)

#セッション内の動画
def session_videos(db: Database, session_id: str) -> list[dict]:
    return list(db["videos"].rows_where("session_id = ?", [session_id], order_by = "role desc"))

#ハッシュ値が同じ動画
def find_video(db: Database, file_hash: str) -> dict | None:
    return next(db["videos"].rows_where("sha256 = ?", [file_hash]), None)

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
    return session_id, session_name

#動画をセッションに記録する
def add_video(db: Database, session_id: str, session_name: str, role: str, source: Path, file_hash: str, checked: dict, move: bool) -> str:
    input_path = session_dir(session_name) / role / "input" / source.name
    if move:
        shutil.move(source, input_path)
    else:
        shutil.copy2(source, input_path)

    video_id = uuid.uuid4().hex
    db["videos"].insert({
        "id": video_id,
        "session_id": session_id,
        "role": role,
        "original_name": source.name,
        "sha256": file_hash,
        **checked,
        "frame_interval": json.dumps(checked["frame_interval"]),
        "warnings": json.dumps(checked["warnings"], ensure_ascii = False),
        "estimates": json.dumps(checked["estimates"]),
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
            "session_id": session_id,
            "stage_id": stage["id"],
            "role": role,
            "status": "done" if validated else "waiting",
            "estimated_sec": estimates.get(stage["id"]),
            "started_at": time if validated else None,
            "finished_at": time if validated else None,
        }, replace = True)

#セッションの工程を登録する
def add_common_stages(db: Database, session_id: str):
    for stage in db["stages"].rows_where("role = 'common'"):
        db["session_stages"].insert({
            "session_id": session_id,
            "stage_id": stage["id"],
            "role": "common",
            "status": "waiting",
        }, ignore = True)

#セッションの工程の進捗
def get_session_stage(db: Database, session_id: str, stage_id: str, role: str) -> dict | None:
    where = "session_id = ? and stage_id = ? and role = ?"
    return next(db["session_stages"].rows_where(where, [session_id, stage_id, role]), None)

#工程の開始条件の確認
def can_start_stage(db: Database, session_id: str, stage_id: str, role: str) -> bool:
    for dependency in db["stage_dependencies"].rows_where("stage_id = ?", [stage_id]):
        required_id = dependency["requires_stage_id"]
        required_role = dependency["requires_role"] or db["stages"].get(required_id)["role"]
        required = get_session_stage(db, session_id, required_id, required_role)
        if required is None or required["status"] != "done":
            return False
    return True

#工程を開始する
def start_stage(session_id: str, stage_id: str, role: str) -> bool:
    with open_db() as db:
        stage = get_session_stage(db, session_id, stage_id, role)
        if stage is None or stage["status"] != "waiting":
            return False
        if not can_start_stage(db, session_id, stage_id, role):
            raise ValueError(db["stages"].get(stage_id)["label"] + "の開始条件を満たしていません")
        db["session_stages"].update((session_id, stage_id, role), {
            "status": "processing", "started_at": now(), "finished_at": None, "actual_sec": None, "error": None,
        })

    write_session_json(session_id)
    return True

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

    write_session_json(session_id)

#開始条件を満たした工程を探す
def find_ready_stages() -> list[dict]:
    with open_db() as db:
        ready = []
        for stage in db["session_stages"].rows_where("status = 'waiting'"):
            if can_start_stage(db, stage["session_id"], stage["stage_id"], stage["role"]):
                stage["session_name"] = db["sessions"].get(stage["session_id"])["name"]
                ready.append(stage)
        return ready

#再起動などで処理中のまま止まった工程と動画を待機中に戻す
def reset_interrupted_stages():
    with open_db() as db:
        for stage in list(db["session_stages"].rows_where("status = 'processing'")):
            key = (stage["session_id"], stage["stage_id"], stage["role"])
            db["session_stages"].update(key, {"status": "waiting", "started_at": None})
        for video in list(db["videos"].rows_where("status = 'processing'")):
            db["videos"].update(video["id"], {"status": "waiting", "step": "待機中", "updated_at": now()})
        for session in list(db["sessions"].rows):
            refresh_session(db, session["id"])

#セッション内の、区分の動画
def find_session_video(session_id: str, role: str) -> dict:
    with open_db() as db:
        return next(db["videos"].rows_where("session_id = ? AND role = ?", [session_id, role]))

#動画の処理状態
def get_video(video_id: str) -> dict:
    with open_db() as db:
        return db["videos"].get(video_id)

#動画の組をセッションとして登録し、ハッシュ値を確認
def register_session(sources: dict[str, Path], move: bool) -> dict:
    hashes = {role: calc_file_hash(path) for role, path in sources.items()}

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
                #肯定記録前の動画を検証する
                if row["status"] != "done" and get_session_stage(db, session_id, "validate", role) is None:
                    rechecked = validate_video(session_dir(session_name) / role / "input" / row["original_name"], role)
                    db["videos"].update(row["id"], {
                        "frame_interval": json.dumps(rechecked["frame_interval"]),
                        "warnings": json.dumps(rechecked["warnings"], ensure_ascii = False),
                        "estimates": json.dumps(rechecked["estimates"]),
                    })
                    add_video_stages(db, session_id, role, rechecked["estimates"])
                    row = db["videos"].get(row["id"])
                videos[role] = {"id": row["id"], "original_name": row["original_name"], "status": row["status"],
                                "warnings": json.loads(row["warnings"] or "[]")}
            else:
                video_id = add_video(db, session_id, session_name, role, path, hashes[role], checked[role], move)
                add_video_stages(db, session_id, role, checked[role]["estimates"])
                videos[role] = {"id": video_id, "original_name": path.name, "status": "waiting",
                                "warnings": checked[role]["warnings"]}

        refresh_session(db, session_id)

    write_session_json(session_id)
    return {"id": session_id, "name": session_name, "videos": videos}

#動画の状態からセッションの状態を決める
def refresh_session(db: Database, session_id: str):
    statuses = {video["status"] for video in session_videos(db, session_id)}
    status = next((name for name in ["error", "processing", "waiting"] if name in statuses), "done")
    db["sessions"].update(session_id, {"status": status, "updated_at": now()})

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

#JSONに書き出す
def write_session_json(session_id: str):
    with open_db() as db:
        session = db["sessions"].get(session_id)
        videos = session_videos(db, session_id)
        persons = {video["id"]: list(db["persons"].rows_where("video_id = ?", [video["id"]])) for video in videos}
        definitions = {stage["id"]: stage for stage in db["stages"].rows}
        stages = []
        for stage in db["session_stages"].rows_where("session_id = ?", [session_id]):
            stage.pop("session_id")
            stage["label"] = definitions[stage["stage_id"]]["label"]
            stages.append(stage)
        stages.sort(key = lambda stage: (definitions[stage["stage_id"]]["sort_order"], stage["role"]))

    data = {
        "id": session["id"],
        "name": session["name"],
        "status": session["status"],
        "created_at": session["created_at"],
        "updated_at": session["updated_at"],
        "settings": json.loads(session["settings"]) if session["settings"] else None,
        "videos": [
            {
                "id": video["id"],
                "role": video["role"],
                "original_name": video["original_name"],
                "sha256": video["sha256"],
                "persons": [{"id": person["id"]} for person in persons[video["id"]]],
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

    path = session_dir(session["name"]) / "session.json"
    temp_path = path.with_suffix(".json.tmp")
    with open(temp_path, "w", encoding = "utf-8") as file:
        json.dump(data, file, ensure_ascii = False, indent = 2)
    temp_path.replace(path)
