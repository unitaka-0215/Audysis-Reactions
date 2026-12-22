import math
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from audysis_reactions.output import write_output
from audysis_reactions.video import create_landmarker, face_from_result, frame_features, calc_mode, speed_columns
from audysis_reactions.video import calc_eye_features, save_normalize_csv, SPEED_FRAMES, POINTS, calc_head_angles
from audysis_reactions.video import read_frames, VIDEO_ENCODE_ARGS
from audysis_reactions.body import create_pose_landmarker, create_hand_landmarker, detect_pose, detect_hands, assign_hands
from audysis_reactions.body import body_features
from audysis_reactions.body import BODY_SPEED_COLUMNS, BODY_COLUMNS, POSE_POINTS
from audysis_reactions.quality import FrameQuality, QUALITY_COLUMNS
from audysis_reactions.face_parsing import create_face_parser, parse_face
from audysis_reactions.face_parts import OcclusionTracker, landmark_points, hand_arrays, occluded_columns, mask_occluded
from audysis_reactions.face_parts import is_frontal
from audysis_reactions.gaze import IrisGaze
from audysis_reactions.gpu_runner import release_gpu_memory

SAMPLE_HZ = 30

#話し手で使う顔特徴点
SPEAKER_POINTS = POINTS | {
    160: "eye_right_upper_outer", 158: "eye_right_upper_inner",
    144: "eye_right_lower_outer", 153: "eye_right_lower_inner",
    387: "eye_left_upper_outer", 385: "eye_left_upper_inner",
    373: "eye_left_lower_outer", 380: "eye_left_lower_inner",
    468: "iris_right", 473: "iris_left",
}

SPEAKER_SPEED_COLUMNS = speed_columns(SPEAKER_POINTS) | BODY_SPEED_COLUMNS
SPEAKER_MASK_COLUMNS = occluded_columns(
    SPEAKER_POINTS.values(),
    list(frame_features(None, None, 1, 1, lambda value: value, SPEAKER_POINTS)) + list(calc_eye_features(None)),
)

CALIBRATION_SEC = 5.0

#OneEuroFilterの設定
ONE_EURO_D_CUTOFF = 1.0

#各列のスムージング設定
ONE_EURO_PARAMS = {
    "head_angle": (1.5, 0.15),
    "head_matrix": (1.5, 10.0),
    "head_position": (1.5, 30.0),
    "depth": (1.0, 0.6),
    "face_point": (1.5, 30.0),
    "face_norm": (1.5, 30.0),
    "face_z_point": (1.5, 70.0),
    "face_z_norm": (1.5, 15.0),
    "iris_ratio": (1.0, 8.0),
    "gaze_angle": (1.5, 0.05),
    "body_point": (0.5, 3.0),
    "body_norm": (0.5, 2.0),
    "body_z_point": (0.3, 0.3),
    "body_z_norm": (0.3, 0.2),
    "visibility": (1.0, 7.0),
    "hand_point": (1.0, 3.5),
    "hand_norm": (1.0, 1.6),
    "hand_z_point": (0.5, 2.7),
    "hand_z_norm": (0.5, 1.8),
    "listener_gaze_angle": (1.5, 0.05),
}
POSE_NAMES = tuple(POSE_POINTS.values())

UNSMOOTHED_COLUMNS = {"video_width", "video_height", "eye_right_open", "eye_left_open", "gaze_eyes"}

PARSER_DEVICE = "cuda"

QUALITY_FRAMES = 2

TIMING_STEPS = ["face", "body", "quality", "occlusion", "features", "gaze", "total"]
TIMING_COLUMNS = ["time_" + step + "_ms" for step in TIMING_STEPS]


#処理とかかった時間を返す
def timed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return result, round((time.perf_counter() - start) * 1000, 3)


#前回の計測からの経過記録
def lap(timing: dict, step: str, mark: float) -> float:
    now = time.perf_counter()
    timing["time_" + step + "_ms"] = round((now - mark) * 1000, 3)
    return now

def smoothing_factor(dt: float, cutoff: float) -> float:
    tau = 1 / (2 * math.pi * cutoff)
    return 1 / (1 + tau / dt)

#各列のスムージンググループを返す
def smoothing_group(col: str) -> str:
    if col in ("pitch", "yaw", "roll"):
        return "head_angle"
    if col in ("gaze_yaw", "gaze_pitch"):
        return "gaze_angle"
    if col.startswith("head_"):
        return "head_matrix"
    if col in ("origin_x", "origin_y"):
        return "head_position"
    if col == "depth":
        return "depth"
    if col.startswith("gaze_"):
        return "iris_ratio"
    if col.endswith("_visibility"):
        return "visibility"
    part = "hand" if col.startswith("hand_") else "body" if col.startswith(POSE_NAMES) else "face"
    axis = "_z" if col.endswith(("_z", "_z_norm")) else ""
    return part + axis + ("_norm" if col.endswith("_norm") else "_point")

#過去コマでスムージングする
class OneEuroFilter:
    def __init__(self, min_cutoff: float, beta: float):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.prev: tuple[float, float, float] | None = None

    def __call__(self, value: float, t_sec: float) -> float:
        if self.prev is None:
            self.prev = (t_sec, value, 0.0)
            return value
        prev_t, prev_x, prev_dx = self.prev
        dt = t_sec - prev_t
        if dt <= 0:
            return prev_x

        a_d = smoothing_factor(dt, ONE_EURO_D_CUTOFF)
        dx = a_d * (value - prev_x) / dt + (1 - a_d) * prev_dx
        a = smoothing_factor(dt, self.min_cutoff + self.beta * abs(dx))
        x = a * value + (1 - a) * prev_x
        self.prev = (t_sec, x, dx)
        return x

#補正期間から基準値を定める
class CalibratedScale:
    def __init__(self):
        self.values: list[float] = []
        self.mode: float | None = None
        self.calibrating = True

    def __call__(self, value: float) -> float:
        if self.calibrating or not self.values:
            self.values.append(value)
            self.mode = calc_mode(self.values)
        return self.mode

@dataclass
class SourceFrame:
    index: int
    source_ms: float
    image: np.ndarray
    detection_ms: int
    count: int


def sampled_frames(frames):
    """各30Hz時点で既に到着済みの最新フレームを使い、同一画像の連続使用をまとめる。"""
    latest = None
    tick = 0
    for index, (frame, timestamp_ms) in enumerate(frames, 1):
        if latest is None:
            origin = timestamp_ms
        else:
            if timestamp_ms <= latest[1]:
                continue
            first = tick
            while origin + tick * 1000 / SAMPLE_HZ < timestamp_ms:
                tick += 1
            if tick > first:
                yield SourceFrame(*latest, round(origin + first * 1000 / SAMPLE_HZ), tick - first)
        latest = (index, timestamp_ms, frame)
    if latest is not None and origin + tick * 1000 / SAMPLE_HZ <= latest[1]:
        yield SourceFrame(*latest, round(origin + tick * 1000 / SAMPLE_HZ), 1)


def detect_frames(frames, face, pose, hands):
    # 検出器ごとに1スレッドで時刻順を保証し、次の1枚だけを先行させる。
    with ExitStack() as stack:
        face_pool, pose_pool, hand_pool = [
            stack.enter_context(ThreadPoolExecutor(max_workers=1)) for _ in range(3)
        ]
        pending = None
        rgb = None
        for source in sampled_frames(frames):
            height, width = source.image.shape[:2]
            rgb = cv2.cvtColor(source.image, cv2.COLOR_BGR2RGB, dst=rgb)
            # mp.Image は生成時に画素をコピーするので変換用バッファは再利用できる。
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = source.detection_ms
            current = (source,
                       face_pool.submit(timed, face.detect_for_video, image, ts),
                       pose_pool.submit(timed, detect_pose, image, pose, ts, width, height),
                       hand_pool.submit(timed, detect_hands, image, hands, ts, width, height))
            if pending is not None:
                yield pending
            pending = current
        if pending is not None:
            yield pending


class SpeakerStream:
    def __init__(self, parser):
        self.occlusion = OcclusionTracker(lambda frame, matrix: parse_face(parser, frame, matrix))
        self.iris_gaze = IrisGaze()
        self.tick = 0
        self.quality = FrameQuality()
        self.scale = CalibratedScale()
        self.filters: dict[str, OneEuroFilter] = {}
        self.history: deque[dict] = deque(maxlen = SPEED_FRAMES)

    #現在フレームを解析する
    def sample(self, source, jobs) -> dict:
        started = time.perf_counter()
        timing = dict.fromkeys(TIMING_COLUMNS)
        index, source_ms, frame = source.index, source.source_ms, source.image
        elapsed_ms = self.tick * 1000 / SAMPLE_HZ

        fresh = jobs is not None
        mark = started
        if fresh:
            face_job, pose_job, hand_job = jobs
            face_result, timing["time_face_ms"] = face_job.result()
            pose, pose_ms = pose_job.result()
            (hands, labels), hand_ms = hand_job.result()
            timing["time_body_ms"] = round(pose_ms + hand_ms, 3)
            landmarks, matrix = face_from_result(face_result, frame)
            hands = assign_hands(hands, labels, pose)
            mark = time.perf_counter()
            if index <= QUALITY_FRAMES:
                quality = self.quality.measure(frame, landmarks, matrix)
            else:
                quality = dict.fromkeys(QUALITY_COLUMNS)
            mark = lap(timing, "quality", mark)
            points = landmark_points(landmarks, SPEAKER_POINTS)
            angles = calc_head_angles(matrix) if matrix is not None else {}
            frontal = is_frontal(angles.get("yaw"), angles.get("pitch"))
            occlusion = self.occlusion.measure(frame, points, hand_arrays(hands), elapsed_ms / 1000, frontal)
            mark = lap(timing, "occlusion", mark)
            self.detected = (landmarks, matrix, pose, hands, quality, occlusion)
        landmarks, matrix, pose, hands, quality, occlusion = self.detected

        height, width = frame.shape[:2]
        self.scale.calibrating = elapsed_ms < CALIBRATION_SEC * 1000
        features = frame_features(landmarks, matrix, width, height, self.scale, SPEAKER_POINTS)
        features |= calc_eye_features(landmarks)
        features = mask_occluded(features, SPEAKER_MASK_COLUMNS, occlusion)
        features |= body_features(pose, hands, min(width, height))
        features = self.smooth(features, elapsed_ms / 1000)
        mark = lap(timing, "features", mark)
        features |= self.smooth(self.iris_gaze(features, landmarks, fresh), elapsed_ms / 1000)
        mark = lap(timing, "gaze", mark)

        row = {"frame": self.tick + 1, "timestamp_ms": round(elapsed_ms, 3), "success": landmarks is not None,
               "source_frame": index, "source_timestamp_ms": round(source_ms, 3)}
        row |= features
        row |= self.speeds(row)
        row |= occlusion
        row |= quality
        lap(timing, "total", started)
        row |= timing

        self.history.append(row)
        self.tick += 1
        return row

    #未検出列をスムージングする
    def smooth(self, features: dict, t_sec: float) -> dict:
        result = {}
        for col, value in features.items():
            if value is None:
                self.filters.pop(col, None)
                result[col] = None
            elif col in UNSMOOTHED_COLUMNS:
                result[col] = value
            else:
                if col not in self.filters:
                    self.filters[col] = OneEuroFilter(*ONE_EURO_PARAMS[smoothing_group(col)])
                result[col] = self.filters[col](value, t_sec)
        return result

    def speeds(self, row: dict) -> dict:
        past = self.history[0] if len(self.history) == SPEED_FRAMES else None
        result = {}
        for col, speed_name in SPEAKER_SPEED_COLUMNS.items():
            if past is None or row[col] is None or past[col] is None:
                result[speed_name] = None
            else:
                result[speed_name] = (row[col] - past[col]) / ((row["timestamp_ms"] - past["timestamp_ms"]) / 1000)
        return result

#動画の書き出し
class AlignedVideoWriter:
    def __init__(self, input_path: Path, output_path: Path):
        self.input_path = input_path
        self.output_path = output_path
        self.process = None

    def write(self, frame, count: int):
        if self.process is None:
            height, width = frame.shape[:2]
            command = [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(SAMPLE_HZ), "-i", "-",
                "-i", str(self.input_path),
                "-map", "0:v", "-map", "1:a?",
                *VIDEO_ENCODE_ARGS,
                "-c:a", "copy", "-shortest",
                str(self.output_path),
            ]
            self.process = subprocess.Popen(command, stdin = subprocess.PIPE)
        data = memoryview(np.ascontiguousarray(frame)).cast("B")
        for _ in range(count):
            self.process.stdin.write(data)

    def __enter__(self):
        return self

    def __exit__(self, error_type, error, trace):
        if self.process is not None:
            if error_type is not None:
                self.process.kill()
            try:
                self.process.stdin.close()
            except OSError:
                pass
            self.process.wait()
        if error_type is None and (self.process is None or self.process.returncode != 0):
            raise RuntimeError("30Hzの動画を作成できませんでした")

#フレームごとの特徴量を解析
def analyze_speaker(path: Path, video_path: Path) -> pd.DataFrame:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("動画を開けませんでした。パスを確認してください。")

    rows = []
    parser = create_face_parser(PARSER_DEVICE)
    try:
        with write_output(video_path) as temp_path, AlignedVideoWriter(path, temp_path) as writer, \
                create_landmarker() as landmarker, create_pose_landmarker() as pose_landmarker, \
                create_hand_landmarker() as hand_landmarker, closing(read_frames(cap)) as frames, \
                closing(detect_frames(frames, landmarker, pose_landmarker, hand_landmarker)) as detections:
            stream = SpeakerStream(parser)
            for source, *jobs in detections:
                for offset in range(source.count):
                    rows.append(stream.sample(source, jobs if offset == 0 else None))
                writer.write(source.image, source.count)
            if not rows:
                raise ValueError("フレームを取り出せませんでした")
    #使用中のVRAM数を返す
    finally:
        cap.release()
        stream = parser = None
        release_gpu_memory()

    return pd.DataFrame(rows)


def process_speaker_video(input_path: Path, video_name: str, output_dir: Path, video_path: Path):
    df = analyze_speaker(input_path, video_path)
    save_normalize_csv(df, video_name, output_dir, BODY_COLUMNS + QUALITY_COLUMNS + TIMING_COLUMNS)
