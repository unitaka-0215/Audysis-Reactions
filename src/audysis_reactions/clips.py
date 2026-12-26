import shutil
import subprocess
import uuid
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from audysis_reactions.face_parsing import crop_matrix, crop_square
from audysis_reactions.face_parts import face_box, row_points, FACE_BOX_POINTS, FACE_CROP_SCALE
from audysis_reactions.output import FPS, output_path_for, save_csv, write_output
from audysis_reactions.pipeline import video_paths
from audysis_reactions.session import find_row, find_session_video, session_dir, locked_db
from audysis_reactions.video import detected, open_video, BLENDSHAPE_COLUMNS, VIDEO_ENCODE_ARGS

CLIP_MIN_SEC = 2.0
CLIP_MAX_SEC = 4.0
CLIP_PAD_SEC = 1.0

SCORE_SMOOTH_SEC = 0.2
ACTIVE_SCORE = 3.0
MIN_FACE_RATE = 0.8

NEGATIVE_RATIO = 0.2
NEGATIVE_SEC = 3.0
NEGATIVE_STEP_SEC = 0.5
NEGATIVE_MARGINS_SEC = (1.0, 0.0)
RANDOM_SEED = 0

FACE_IMAGE_COUNT = 4
FACE_IMAGE_SIZE = 256

HEAD_SPEED_COLUMNS = ["pitch_speed", "yaw_speed", "roll_speed"]

CLIP_COLUMNS = ["clip_id", "start_frame", "end_frame", "start_ms", "end_ms", "random_negative",
                "motion_score", "face_rate", "clip_path", "face_images"]


clips_output_path = output_path_for("-clips.csv")

def target_paths(target: dict) -> tuple[dict, Path]:
    video = find_session_video(target["session_id"], "listener")
    return video, session_dir(target["session_name"]) / "listener" / "clips"

def output_path(target: dict) -> Path:
    video, output_dir = target_paths(target)
    return clips_output_path(video["original_name"], output_dir)

def load_models() -> None:
    return None

#各場面での通常時(中央値)差
def robust_score(values: pd.Series) -> pd.Series:
    median = values.median()
    scale = (values - median).abs().median() * 1.4826 or 1.0
    return (values - median) / scale

def motion_score(df: pd.DataFrame) -> pd.Series:
    head = np.sqrt((df[HEAD_SPEED_COLUMNS].astype(float) ** 2).sum(axis = 1, min_count = len(HEAD_SPEED_COLUMNS)))
    seconds = df["timestamp_ms"] / 1000
    face = df[BLENDSHAPE_COLUMNS].astype(float).diff().abs().sum(axis = 1, min_count = 1) / seconds.diff()
    score = pd.concat([robust_score(head), robust_score(face)], axis = 1).max(axis = 1)
    window = max(int(SCORE_SMOOTH_SEC * FPS), 1)
    return score.rolling(window, center = True, min_periods = 1).mean()


#動作のあるコマをまとめる。
def active_ranges(active: np.ndarray, total: int) -> list[list[int]]:
    pad = int(CLIP_PAD_SEC * FPS)
    ranges = []
    for index in np.flatnonzero(active):
        start, end = max(int(index) - pad, 0), min(int(index) + pad, total - 1)
        if ranges and start <= ranges[-1][1] + 1:
            ranges[-1][1] = end
        else:
            ranges.append([start, end])
    return ranges

def fit_range(start: int, end: int, total: int) -> list[tuple[int, int]]:
    min_len, max_len = int(CLIP_MIN_SEC * FPS), int(CLIP_MAX_SEC * FPS)
    if total < min_len:
        return []
    length = end - start + 1
    if length < min_len:
        start = min(max((start + end) // 2 - min_len // 2, 0), total - min_len)
        return [(start, start + min_len - 1)]
    count = -(-length // max_len)
    edges = np.linspace(start, end + 1, count + 1).round().astype(int)
    return [(int(edges[i]), int(edges[i + 1]) - 1) for i in range(count)]

def face_rate(success: np.ndarray, start: int, end: int) -> float:
    return float(success[start:end + 1].mean())


#動きの大きい・小さいコマを切り出す
def positive_ranges(active: np.ndarray, success: np.ndarray, total: int) -> list[tuple[int, int]]:
    ranges = []
    for start, end in active_ranges(active, total):
        ranges += [piece for piece in fit_range(start, end, total) if face_rate(success, *piece) >= MIN_FACE_RATE]
    return ranges

def negative_target(positive_count: int) -> int:
    return int(np.ceil(positive_count * NEGATIVE_RATIO))

def negative_starts(active: np.ndarray, success: np.ndarray, positives: list[tuple[int, int]], total: int, margin: int) -> list[int]:
    length = int(NEGATIVE_SEC * FPS)
    blocked = active.copy()
    for start, end in positives:
        blocked[max(start - margin, 0):end + margin + 1] = True

    return [
        start for start in range(0, total - length + 1, int(NEGATIVE_STEP_SEC * FPS))
        if not blocked[start:start + length].any() and face_rate(success, start, start + length - 1) >= MIN_FACE_RATE
    ]

#動きのないコマを切り出す
def negative_ranges(active: np.ndarray, success: np.ndarray, positives: list[tuple[int, int]], total: int) -> list[tuple[int, int]]:
    length = int(NEGATIVE_SEC * FPS)
    count = negative_target(len(positives))
    chosen = []
    for margin_sec in NEGATIVE_MARGINS_SEC:
        candidates = negative_starts(active, success, positives, total, int(margin_sec * FPS))
        for start in np.random.default_rng(RANDOM_SEED).permutation(candidates):
            if len(chosen) >= count:
                break
            if all(abs(int(start) - other) >= length for other in chosen):
                chosen.append(int(start))
    return [(start, start + length - 1) for start in sorted(chosen)]

#顔の画像を切り出すコマを選ぶ
def face_frames(success: np.ndarray, start: int, end: int) -> list[int]:
    picks = np.linspace(start, end, FACE_IMAGE_COUNT).round().astype(int)
    valid = np.flatnonzero(success[start:end + 1]) + start
    return [int(valid[np.abs(valid - pick).argmin()]) for pick in picks]

def crop_face(frame: np.ndarray, record: dict) -> np.ndarray | None:
    box = face_box(row_points(record, FACE_BOX_POINTS, min(frame.shape[:2])))
    if box is None:
        return None
    center, size = box
    matrix = crop_matrix(center, size * FACE_CROP_SCALE, FACE_IMAGE_SIZE)
    return crop_square(frame, matrix, FACE_IMAGE_SIZE)

#顔の画像を切り出し、クリップを作る
def save_face_images(fps_path: Path, records: list[dict], requests: dict[int, list[Path]]):
    with open_video(fps_path, "30fpsの動画を開けませんでした") as cap:
        for index in range(max(requests, default = -1) + 1):
            ret, frame = cap.read()
            if not ret:
                raise ValueError("動画のコマ数が解析CSVより少ないです")
            if index not in requests:
                continue
            image = crop_face(frame, records[index])
            if image is None:
                continue
            data = cv2.imencode(".jpg", image)[1].tobytes()
            for path in requests[index]:
                path.write_bytes(data)

def write_clip(fps_path: Path, start_ms: int, frame_count: int, path: Path):
    with write_output(path) as temp_path:
        command = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start_ms / 1000:.3f}",
            "-i", str(fps_path),
            "-frames:v", str(frame_count),
            "-an", *VIDEO_ENCODE_ARGS,
            str(temp_path),
        ]
        subprocess.run(command, check = True)


#clipsの表に記録を行う
def record_clips(video_id: str, clips: list[dict]):
    with locked_db() as db:
        for clip in clips:
            row = find_row(db, "clips", video_id = video_id,
                           start_frame = clip["start_frame"], end_frame = clip["end_frame"])
            if row is None:
                clip["clip_id"] = uuid.uuid4().hex
                db["clips"].insert({"id": clip["clip_id"], "video_id": video_id, "start_frame": clip["start_frame"],
                                    "end_frame": clip["end_frame"], "random_negative": clip["random_negative"]})
            else:
                clip["clip_id"] = row["id"]
                db["clips"].update(row["id"], {"random_negative": clip["random_negative"]})

        ids = {clip["clip_id"] for clip in clips}
        for row in list(db["clips"].rows_where("video_id = ?", [video_id])):
            if row["id"] not in ids:
                db["clips"].delete(row["id"])

#クッリップの作成を実行する
def run_clips(model: None, target: dict, progress):
    video, output_dir = target_paths(target)
    video_name = video["original_name"]
    _, _, fps_path, csv_path = video_paths(target["session_name"], "listener", video_name)
    df = pd.read_csv(csv_path)
    records = df.to_dict("records")
    total = len(df)

    success = detected(df).to_numpy()
    score = motion_score(df)
    active = (score > ACTIVE_SCORE).to_numpy() & success

    positives = positive_ranges(active, success, total)
    ranges = [(r, 0) for r in positives] + [(r, 1) for r in negative_ranges(active, success, positives, total)]
    clips = []
    for (start, end), negative in sorted(ranges):
        clips.append({
            "range": (start, end),
            "start_frame": int(df["frame"].iloc[start]), "end_frame": int(df["frame"].iloc[end]),
            "start_ms": int(df["timestamp_ms"].iloc[start]), "end_ms": int(df["timestamp_ms"].iloc[end]),
            "random_negative": negative,
            "motion_score": float(score.iloc[start:end + 1].max()),
            "face_rate": face_rate(success, start, end),
        })
    record_clips(video["id"], clips)

    clip_root = output_dir / Path(video_name).stem
    shutil.rmtree(clip_root, ignore_errors = True)
    requests: dict[int, list[Path]] = {}
    for clip in clips:
        clip_dir = clip_root / clip["clip_id"]
        clip_dir.mkdir(parents = True, exist_ok = True)
        clip["face_paths"] = []
        for number, index in enumerate(face_frames(success, *clip["range"]), 1):
            path = clip_dir / ("face_" + str(number) + ".jpg")
            requests.setdefault(index, []).append(path)
            clip["face_paths"].append(path)
    save_face_images(fps_path, records, requests)
    progress(0, len(clips))

    for i, clip in enumerate(clips):
        start, end = clip["range"]
        clip_path = clip_root / clip["clip_id"] / "clip.mp4"
        write_clip(fps_path, clip["start_ms"], end - start + 1, clip_path)
        clip["clip_path"] = clip_path.relative_to(output_dir).as_posix()
        clip["face_images"] = "|".join(path.relative_to(output_dir).as_posix() for path in clip["face_paths"] if path.exists())
        progress(i + 1, len(clips))

    save_csv(pd.DataFrame(clips, columns = CLIP_COLUMNS), clips_output_path(video_name, output_dir))
