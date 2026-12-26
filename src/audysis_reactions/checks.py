import json
import traceback
from collections.abc import Callable
from pathlib import Path
import pandas as pd
from audysis_reactions import actions, labels
from audysis_reactions.clips import clips_output_path, negative_target
from audysis_reactions.listener_gaze import gaze_output_path
from audysis_reactions.output import FPS
from audysis_reactions.pipeline import video_paths, text_path
from audysis_reactions.session import open_db, session_dir, session_videos, session_stage_list, record_check, release_hold
from audysis_reactions.session import stage_definitions, video_timing, CPU_STAGES, LATE_CPU_STAGES, ROLE_LABELS
from audysis_reactions.video import detected

#品質の基準
MIN_FACE_RATE = 0.9
MAX_FRAME_GAP_SEC = 1.0
MAX_DURATION_GAP_SEC = 1.0
MAX_GAZE_MISSING_RATE = 0.3
MAX_BLENDSHAPE_MISSING_RATE = 0.1
MAX_OCCLUDED_RATE = 0.3

MIN_AVG_LOGPROB = -1.0
SILENT_TEXT_SEC = 1.0
SPARSE_TEXT_SEC = 5.0
MIN_CHARS_PER_SEC = 1.0

PART_LABELS = {
    "eye_right": "右目", "eye_left": "左目", "brow_right": "右眉", "brow_left": "左眉", "nose": "鼻",
    "mouth": "口", "cheek_right": "右頬", "cheek_left": "左頬", "chin": "顎",
}

UNCHECKED_STAGES = {"review", "dataset"}

CHECK_LABELS = {"cpu": "CPU処理の確認", "gpu": "GPU処理の確認", "overall": "全体の結果の確認"}

STAGE_ROLE_LABELS = {**ROLE_LABELS, "common": "共通"}


def item(label: str, ok: bool, detail: str = "") -> dict:
    return {"label": label, "status": "ok" if ok else "ng", "detail": detail}

def quality_item(label: str, ok: bool, detail: str, role: str | None = None) -> dict:
    return {"label": label, "status": "ok" if ok else "warn", "detail": detail, "role": role}


#セッションの情報を取得
def load_session(session_id: str) -> tuple[dict, list[dict], list[dict]]:
    with open_db() as db:
        session = db["sessions"].get(session_id)
        definitions = stage_definitions(db)
        stages = session_stage_list(db, session_id)
        for stage in stages:
            stage["output_folder"] = definitions[stage["stage_id"]]["output_folder"]
        videos = session_videos(db, session_id)
        timing = video_timing(session, videos)
        session["sync"] = timing["sync"]
        for video in videos:
            duration = timing["duration_ms"][video["role"]]
            video["duration_sec"] = duration / 1000 if duration else None
        return session, videos, stages

def has_output(session_name: str, stage: dict) -> bool:
    folder = session_dir(session_name) / stage["role"] / (stage["output_folder"] or "")
    return folder.is_dir() and any(path.is_file() for path in folder.iterdir())

#工程の状態を確認
def stage_item(session_name: str, stage: dict, allow_pending: bool) -> dict:
    label = stage["label"] + "(" + STAGE_ROLE_LABELS[stage["role"]] + ")"
    if stage["status"] == "done":
        if not has_output(session_name, stage):
            return item(label, False, "出力がありません")
        return item(label, True, "完了")
    if stage["status"] == "error" or not allow_pending:
        return item(label, False, stage["error"] or "完了していません")
    return {"label": label, "status": "pending", "detail": "未完了"}

#フレーム数と動画の長さの確認
def frame_count_item(video: dict, frame_count: int) -> dict:
    label = ROLE_LABELS[video["role"]] + "のフレーム数"
    if not video["duration_sec"]:
        return item(label, False, "動画の長さが不明です")
    expected = video["duration_sec"] * FPS
    ok = abs(frame_count - expected) <= MAX_FRAME_GAP_SEC * FPS
    return quality_item(label, ok, str(frame_count) + " / 想定 " + str(round(expected)) + "フレーム", video["role"])

#検出コマの割合
def face_rate_item(video: dict, df: pd.DataFrame) -> dict:
    rate = detected(df).mean() if len(df) else 0.0
    detail = f"{rate:.1%}(基準 {MIN_FACE_RATE:.0%}以上)"
    return quality_item(ROLE_LABELS[video["role"]] + "の顔検出率", rate >= MIN_FACE_RATE, detail, video["role"])

#視線の欠損割合
def gaze_missing_item(video: dict, df: pd.DataFrame) -> dict:
    label = ROLE_LABELS[video["role"]] + "の視線の欠損率"
    if "gaze_yaw" not in df.columns:
        return quality_item(label, False, "視線の列がありません", video["role"])
    faces = detected(df)
    if not faces.any():
        return quality_item(label, False, "顔を検出できたコマがありません", video["role"])
    rate = df.loc[faces, "gaze_yaw"].isna().mean()
    detail = f"{rate:.1%}(顔検出コマ中・基準 {MAX_GAZE_MISSING_RATE:.0%}以下)"
    return quality_item(label, rate <= MAX_GAZE_MISSING_RATE, detail, video["role"])

#表情の欠損割合
def blendshape_missing_item(video: dict, df: pd.DataFrame) -> dict:
    label = ROLE_LABELS[video["role"]] + "の表情(blendshape)の欠損率"
    columns = [col for col in df.columns if col.startswith("bs_")]
    if not columns:
        return quality_item(label, False, "blendshapeの列がありません", video["role"])
    rate = df[columns].isna().all(axis = 1).mean() if len(df) else 1.0
    detail = f"{rate:.1%}(全コマ中・基準 {MAX_BLENDSHAPE_MISSING_RATE:.0%}以下)"
    return quality_item(label, rate <= MAX_BLENDSHAPE_MISSING_RATE, detail, video["role"])

#隠れた部位の割合
def occlusion_item(video: dict, df: pd.DataFrame) -> dict:
    label = ROLE_LABELS[video["role"]] + "の隠れた部位の割合"
    rates = {}
    for part, part_label in PART_LABELS.items():
        col = part + "_occluded"
        if col in df.columns:
            judged = df[col].dropna().astype(str)
            if len(judged):
                rates[part_label] = (judged == "True").mean()
    if not rates:
        return quality_item(label, False, "隠れ判定の値がありません", video["role"])
    shown = sorted(((rate, name) for name, rate in rates.items() if rate > 0), reverse = True)
    parts = "・".join(f"{name} {rate:.1%}" for rate, name in shown) or "隠れなし"
    detail = parts + f"(基準 各{MAX_OCCLUDED_RATE:.0%}以下)"
    return quality_item(label, max(rates.values()) <= MAX_OCCLUDED_RATE, detail, video["role"])

#文字起こしの出力
def transcript_item(session_name: str, video: dict) -> dict:
    label = "文字起こしの出力"
    path = text_path(session_name, video["original_name"])
    if not path.exists():
        return item(label, False, "ファイルがありません")
    df = pd.read_csv(path)
    texts = df["text"].dropna().astype(str).str.strip() if "text" in df.columns else pd.Series(dtype = str)
    texts = texts[texts != ""]
    chars = int(texts.str.len().sum())
    detail = f"{len(texts)}区間・{chars}文字"
    if chars:
        detail += "(先頭: " + texts.iloc[0][:30] + ")"
    return quality_item(label, chars > 0, detail, video["role"])

#誤認識の可能性がある文
def transcript_doubt_items(session_name: str, video: dict) -> list[dict]:
    path = text_path(session_name, video["original_name"])
    if not path.exists():
        return []
    df = pd.read_csv(path)
    seconds = (df["end_ms"] - df["start_ms"]) / 1000
    chars = df["text"].fillna("").astype(str).str.len()
    reasons = {
        "信頼度が低い": df["avg_logprob"] < MIN_AVG_LOGPROB,
        "発話のない時間": (df["speech_segment"] == 0) & (seconds >= SILENT_TEXT_SEC),
        "長さに対して文字が少ない": (seconds >= SPARSE_TEXT_SEC) & (chars < seconds * MIN_CHARS_PER_SEC),
    }
    doubtful = pd.concat(reasons, axis = 1).any(axis = 1)
    detail = f"{int(doubtful.sum())} / {len(df)}区間"
    if doubtful.any():
        first = int(df.loc[doubtful, "start_ms"].iloc[0] // 1000)
        counts = "・".join(f"{reason} {int(flags.sum())}" for reason, flags in reasons.items() if flags.any())
        detail += f"({counts}、最初 {first // 60}:{first % 60:02d})"
    return [quality_item("文字起こしの誤認識の疑い", not doubtful.any(), detail, video["role"])]

def csv_items(session_name: str, video: dict, csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        return [item(ROLE_LABELS[video["role"]] + "の解析CSV", False, "ファイルがありません")]
    df = pd.read_csv(csv_path)
    items = [frame_count_item(video, len(df)), face_rate_item(video, df)]
    if video["role"] == "speaker":
        items += [gaze_missing_item(video, df), occlusion_item(video, df), transcript_item(session_name, video)]
        items += transcript_doubt_items(session_name, video)
    else:
        items.append(blendshape_missing_item(video, df))
    return items

def listener_gaze_items(session_name: str, videos: list[dict]) -> list[dict]:
    for video in videos:
        if video["role"] != "listener":
            continue
        path = gaze_output_path(video["original_name"], session_dir(session_name) / "listener" / "gaze")
        if not path.exists():
            return []
        df = pd.read_csv(path)
        return [gaze_missing_item(video, df), occlusion_item(video, df)]
    return []

#動きのないクリップ
def negative_clip_items(session_name: str, videos: list[dict]) -> list[dict]:
    for video in videos:
        path = clips_output_path(video["original_name"], session_dir(session_name) / "listener" / "clips")
        if video["role"] != "listener" or not path.exists():
            continue
        df = pd.read_csv(path)
        count = int(df["random_negative"].sum())
        target = negative_target(len(df) - count)
        return [quality_item("聞き手の動きのないクリップ数", count >= target, f"{count}件(目標 {target}件以上)", video["role"])]
    return []

#録画開始のずれの補正結果
def sync_items(sync: dict | None) -> list[dict]:
    label = "録画開始のずれ"
    if sync is None:
        return []
    if "error" in sync:
        return [quality_item(label, False, "補正していません(" + sync["error"] + ")")]

    offset, drift = sync["offset_ms"], sync["drift_ms"]
    if any(sync["start_ms"].values()):
        detail = f"{abs(offset) / 1000:.2f}秒を補正(" + ("話し手" if offset < 0 else "聞き手") + "が先に開始)"
    else:
        detail = "補正不要(1フレーム未満)"
    if drift is None:
        return [quality_item(label, False, detail + "、前半と後半のずれを比べられません")]
    steady = abs(drift) <= 1000 / FPS
    return [quality_item(label, steady, detail + ("" if steady else f"、前半と後半で{abs(drift)}ms変化"))]

def error_detail(errors: list[str], total: int) -> str:
    detail = f"{len(errors)} / {total}クリップ"
    if errors:
        detail += "(例: " + str(errors[0])[:60] + ")"
    return detail

#動作観察のエラー数
def actions_error_item(target: dict) -> dict | None:
    path = actions.output_path(target)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding = "utf-8"))
    results = data.get("actions", []) + data.get("actions_extra", [])
    errors = [result["error"] for result in results if result.get("error")]
    return quality_item("動作観察のエラー件数", not errors, error_detail(errors, len(results)), "listener")

#分類のエラー数
def labels_error_item(target: dict) -> dict | None:
    path = labels.output_path(target)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    failed = df[df["kind"] == "error"].drop_duplicates("clip_id")
    errors = failed["error"].fillna("").tolist()
    return quality_item("分類のエラー件数", not errors, error_detail(errors, df["clip_id"].nunique()))

#CPU処理の確認
def check_cpu(session_id: str) -> list[dict]:
    session, videos, stages = load_session(session_id)
    items = [
        item(ROLE_LABELS[video["role"]] + "の前処理", video["status"] == "done", video["error"] or video["step"])
        for video in videos
    ]
    items += [stage_item(session["name"], stage, False) for stage in stages if stage["stage_id"] in CPU_STAGES]
    items += sync_items(session["sync"])
    for video in videos:
        _, _, fps_path, csv_path = video_paths(session["name"], video["role"], video["original_name"])
        items.append(item(ROLE_LABELS[video["role"]] + "の30fps動画", fps_path.exists(), "" if fps_path.exists() else "ファイルがありません"))
        items += csv_items(session["name"], video, csv_path)
    return items

def check_gpu(session_id: str) -> list[dict]:
    session, videos, stages = load_session(session_id)
    items = [
        stage_item(session["name"], stage, True) for stage in stages
        if stage["status"] != "skipped" and (stage["device"] == "gpu" or stage["stage_id"] in LATE_CPU_STAGES)
    ]
    target = {"session_id": session_id, "session_name": session["name"]}
    extra = [] if any(s["stage_id"] == "labels" and s["status"] == "skipped" for s in stages) else [
        actions_error_item(target), labels_error_item(target)]
    items += listener_gaze_items(session["name"], videos) + negative_clip_items(session["name"], videos)
    return items + [entry for entry in extra if entry]

#処理全体の結果確認
def check_overall(session_id: str) -> list[dict]:
    session, videos, stages = load_session(session_id)
    items = [stage_item(session["name"], stage, False) for stage in stages
             if stage["stage_id"] not in UNCHECKED_STAGES and stage["status"] != "skipped"]

    durations = {video["role"]: video["duration_sec"] for video in videos}
    if None in durations.values() or len(durations) < 2:
        items.append(item("話し手と聞き手の長さの差", False, "動画の長さが不明です"))
    else:
        gap = abs(durations["speaker"] - durations["listener"])
        items.append(quality_item("話し手と聞き手の長さの差", gap <= MAX_DURATION_GAP_SEC, f"{gap:.2f}秒(基準 {MAX_DURATION_GAP_SEC}秒以内)"))
    return items

#各処理の状態を確認
def run_check(session_id: str, step: str, check: Callable[[str], list[dict]], phase: int) -> bool:
    try:
        items = check(session_id)
    except Exception as error:
        traceback.print_exc()
        items = [item("確認の実行", False, str(error))]

    statuses = {entry["status"] for entry in items}
    if "ng" in statuses:
        record_check(session_id, step, items, None, CHECK_LABELS[step] + "で問題が見つかりました")
        return False
    if "pending" in statuses:
        record_check(session_id, step, items, None, None)
        return False
    record_check(session_id, step, items, phase, None)
    return True

def advance_after_cpu(session_id: str):
    run_check(session_id, "cpu", check_cpu, 1)

#GPU出力・全体確認
def advance_after_gpu(session_id: str):
    if run_check(session_id, "gpu", check_gpu, 2):
        run_check(session_id, "overall", check_overall, 3)

def continue_session(session_id: str):
    if release_hold(session_id) == 2:
        run_check(session_id, "overall", check_overall, 3)
