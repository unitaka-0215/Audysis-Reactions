import traceback
from collections.abc import Callable
from pathlib import Path
import pandas as pd
from audysis_reactions.pipeline import video_paths
from audysis_reactions.session import open_db, session_dir, session_videos, session_stage_list, record_check, release_hold
from audysis_reactions.session import CPU_STAGES, LATE_CPU_STAGES, ROLE_LABELS

#品質の基準
MIN_FACE_RATE = 0.9
MAX_FRAME_GAP_SEC = 1.0
MAX_DURATION_GAP_SEC = 1.0
OUTPUT_FPS = 30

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
        folders = {stage["id"]: stage["output_folder"] for stage in db["stages"].rows}
        stages = session_stage_list(db, session_id)
        for stage in stages:
            stage["output_folder"] = folders[stage["stage_id"]]
        return session, session_videos(db, session_id), stages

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
    expected = video["duration_sec"] * OUTPUT_FPS
    ok = abs(frame_count - expected) <= MAX_FRAME_GAP_SEC * OUTPUT_FPS
    return quality_item(label, ok, str(frame_count) + " / 想定 " + str(round(expected)) + "フレーム", video["role"])

#検出コマの割合
def face_rate_item(video: dict, df: pd.DataFrame) -> dict:
    rate = (df["success"].astype(str) == "True").mean() if len(df) else 0.0
    detail = f"{rate:.1%}(基準 {MIN_FACE_RATE:.0%}以上)"
    return quality_item(ROLE_LABELS[video["role"]] + "の顔検出率", rate >= MIN_FACE_RATE, detail, video["role"])

def csv_items(video: dict, csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        return [item(ROLE_LABELS[video["role"]] + "の解析CSV", False, "ファイルがありません")]
    df = pd.read_csv(csv_path, usecols = ["success"])
    items = [frame_count_item(video, len(df))]
    if video["role"] == "listener":
        items.append(face_rate_item(video, df))
    return items

#CPU処理の確認
def check_cpu(session_id: str) -> list[dict]:
    session, videos, stages = load_session(session_id)
    items = [
        item(ROLE_LABELS[video["role"]] + "の前処理", video["status"] == "done", video["error"] or video["step"])
        for video in videos
    ]
    items += [stage_item(session["name"], stage, False) for stage in stages if stage["stage_id"] in CPU_STAGES]
    for video in videos:
        _, _, fps_path, csv_path = video_paths(session["name"], video["role"], video["original_name"])
        items.append(item(ROLE_LABELS[video["role"]] + "の30fps動画", fps_path.exists(), "" if fps_path.exists() else "ファイルがありません"))
        items += csv_items(video, csv_path)
    return items

def check_gpu(session_id: str) -> list[dict]:
    session, _, stages = load_session(session_id)
    return [
        stage_item(session["name"], stage, True) for stage in stages
        if stage["device"] == "gpu" or stage["stage_id"] in LATE_CPU_STAGES
    ]

#処理全体の結果確認
def check_overall(session_id: str) -> list[dict]:
    session, videos, stages = load_session(session_id)
    items = [stage_item(session["name"], stage, False) for stage in stages if stage["stage_id"] not in UNCHECKED_STAGES]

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
