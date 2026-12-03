import math
import subprocess
from collections import Counter, deque
from pathlib import Path
import cv2
import pandas as pd
from audysis_reactions.output import write_output
from audysis_reactions.video import create_landmarker, detect_face, frame_features, calc_mode, speed_columns
from audysis_reactions.video import calc_eye_features, save_normalize_csv, SPEED_FRAMES, POINTS
from audysis_reactions.body import create_pose_landmarker, create_hand_landmarker, detect_body, body_features
from audysis_reactions.body import BODY_SPEED_COLUMNS, BODY_COLUMNS
from audysis_reactions.quality import FrameQuality, QUALITY_COLUMNS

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

CALIBRATION_SEC = 5.0

#OneEuroFilterの設定
ONE_EURO_MIN_CUTOFF = 1.0
ONE_EURO_BETA = 0.5
ONE_EURO_D_CUTOFF = 1.0

UNSMOOTHED_COLUMNS = {"video_width", "video_height", "eye_right_open", "eye_left_open"}


def smoothing_factor(dt: float, cutoff: float) -> float:
    tau = 1 / (2 * math.pi * cutoff)
    return 1 / (1 + tau / dt)

#過去コマでスムージングする
class OneEuroFilter:
    def __init__(self):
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
        a = smoothing_factor(dt, ONE_EURO_MIN_CUTOFF + ONE_EURO_BETA * abs(dx))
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

#30Hzでフレームを取得
class SpeakerStream:
    def __init__(self, landmarker, pose_landmarker, hand_landmarker):
        self.landmarker = landmarker
        self.pose_landmarker = pose_landmarker
        self.hand_landmarker = hand_landmarker
        self.origin_ms: float | None = None
        self.tick = 0
        self.received = 0
        self.latest: tuple[int, float, object] | None = None
        self.detected: tuple[int, list | None, object, list | None, dict, dict] | None = None
        self.quality = FrameQuality()
        self.scale = CalibratedScale()
        self.filters: dict[str, OneEuroFilter] = {}
        self.history: deque[dict] = deque(maxlen = SPEED_FRAMES)

    def tick_ms(self) -> float:
        return self.origin_ms + self.tick * 1000 / SAMPLE_HZ

    def receive(self, frame, timestamp_ms: float) -> list[dict]:
        self.received += 1
        if self.latest is not None and timestamp_ms <= self.latest[1]:
            return []
        if self.origin_ms is None:
            self.origin_ms = timestamp_ms

        rows = []
        while self.latest is not None and self.tick_ms() < timestamp_ms:
            rows.append(self.sample())
        self.latest = (self.received, timestamp_ms, frame)
        return rows

    def finish(self) -> list[dict]:
        rows = []
        while self.latest is not None and self.tick_ms() <= self.latest[1]:
            rows.append(self.sample())
        return rows

    #現在フレームを解析する
    def sample(self) -> dict:
        index, source_ms, frame = self.latest
        elapsed_ms = self.tick * 1000 / SAMPLE_HZ

        if self.detected is None or self.detected[0] != index:
            timestamp = round(self.tick_ms())
            landmarks, matrix = detect_face(frame, self.landmarker, timestamp)
            pose, hands = detect_body(frame, self.pose_landmarker, self.hand_landmarker, timestamp)
            quality = self.quality.measure(frame, landmarks, matrix)
            self.detected = (index, landmarks, matrix, pose, hands, quality)
        _, landmarks, matrix, pose, hands, quality = self.detected

        height, width = frame.shape[:2]
        self.scale.calibrating = elapsed_ms < CALIBRATION_SEC * 1000
        features = frame_features(landmarks, matrix, width, height, self.scale, SPEAKER_POINTS)
        features |= calc_eye_features(landmarks)
        features |= body_features(pose, hands, min(width, height))
        features = self.smooth(features, elapsed_ms / 1000)

        row = {"frame": self.tick + 1, "timestamp_ms": round(elapsed_ms, 3), "success": landmarks is not None,
               "source_frame": index, "source_timestamp_ms": round(source_ms, 3)}
        row |= features
        row |= self.speeds(row)
        row |= quality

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
                result[col] = self.filters.setdefault(col, OneEuroFilter())(value, t_sec)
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

#フレームごとの特徴量を解析
def analyze_speaker(path: Path) -> pd.DataFrame:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("動画を開けませんでした。パスを確認してください。")

    rows = []
    with create_landmarker() as landmarker, create_pose_landmarker() as pose_landmarker, \
            create_hand_landmarker() as hand_landmarker:
        stream = SpeakerStream(landmarker, pose_landmarker, hand_landmarker)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            rows += stream.receive(frame, cap.get(cv2.CAP_PROP_POS_MSEC))
        rows += stream.finish()
    cap.release()

    if not rows:
        raise ValueError("フレームを取り出せませんでした")
    return pd.DataFrame(rows)

#30Hzの動画を書き出す
def write_aligned_video(input_path: Path, source_frames: list[int], output_path: Path):
    counts = Counter(source_frames)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError("動画を開けませんでした。パスを確認してください。")

    with write_output(output_path) as temp_path:
        process = None
        try:
            index = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                index += 1
                if process is None:
                    height, width = frame.shape[:2]
                    command = [
                        "ffmpeg", "-y",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(SAMPLE_HZ), "-i", "-",
                        "-i", str(input_path),
                        "-map", "0:v", "-map", "1:a?",
                        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-c:a", "copy", "-shortest",
                        str(temp_path),
                    ]
                    process = subprocess.Popen(command, stdin = subprocess.PIPE)
                for _ in range(counts.get(index, 0)):
                    process.stdin.write(frame.tobytes())
        finally:
            cap.release()
            if process is not None:
                process.stdin.close()
                process.wait()

        if process is None or process.returncode != 0:
            raise RuntimeError("30Hzの動画を作成できませんでした")


def process_speaker_video(input_path: Path, video_name: str, output_dir: Path, video_path: Path):
    df = analyze_speaker(input_path)
    save_normalize_csv(df, video_name, output_dir, BODY_COLUMNS + QUALITY_COLUMNS)
    write_aligned_video(input_path, df["source_frame"].tolist(), video_path)
