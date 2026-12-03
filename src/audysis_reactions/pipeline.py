import subprocess
import traceback
from importlib.metadata import version
from pathlib import Path
from audysis_reactions import video, speaker_stream, body, quality
from audysis_reactions.speaker_stream import process_speaker_video
from audysis_reactions.video import convert_30fps, extract_timeseries, save_normalize_csv
from audysis_reactions.video import fps_output_path, normalize_output_path
from audysis_reactions.session import update_video_status, record_settings, session_dir, now
from audysis_reactions.session import run_stage, is_stage_current, OUTPUT_FOLDERS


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
        "speaker": {
            "input": "1フレームずつ逐次処理",
            "sample_hz": speaker_stream.SAMPLE_HZ,
            "calibration_sec": speaker_stream.CALIBRATION_SEC,
            "one_euro": {
                "min_cutoff": speaker_stream.ONE_EURO_MIN_CUTOFF,
                "beta": speaker_stream.ONE_EURO_BETA,
                "d_cutoff": speaker_stream.ONE_EURO_D_CUTOFF,
            },
            "face_points": list(speaker_stream.SPEAKER_POINTS.values()),
            "pose": {
                "model_path": body.POSE_MODEL_PATH,
                "points": list(body.POSE_POINTS.values()),
                "min_pose_detection_confidence": body.MIN_POSE_DETECTION_CONFIDENCE,
                "min_pose_presence_confidence": body.MIN_POSE_PRESENCE_CONFIDENCE,
                "min_tracking_confidence": body.MIN_BODY_TRACKING_CONFIDENCE,
            },
            "hand": {
                "model_path": body.HAND_MODEL_PATH,
                "num_hands": 2,
                "points": list(body.HAND_POINTS.values()),
                "min_hand_detection_confidence": body.MIN_HAND_DETECTION_CONFIDENCE,
                "min_hand_presence_confidence": body.MIN_HAND_PRESENCE_CONFIDENCE,
                "min_tracking_confidence": body.MIN_BODY_TRACKING_CONFIDENCE,
            },
            "quality": {
                "columns": quality.QUALITY_COLUMNS,
                "measure_width": quality.QUALITY_WIDTH,
            },
        },
    }

#動画の入出力先
def video_paths(session_name: str, role: str, video_name: str) -> tuple[Path, Path, Path, Path]:
    input_path = session_dir(session_name) / role / "input" / video_name
    output_dir = session_dir(session_name) / role / OUTPUT_FOLDERS[role]
    return input_path, output_dir, fps_output_path(input_path, output_dir), normalize_output_path(video_name, output_dir)

#動画の処理状態
def is_video_current(session_id: str, session_name: str, role: str, video_name: str) -> bool:
    _, _, fps_path, csv_path = video_paths(session_name, role, video_name)
    if not is_stage_current(session_id, role + "_video", role, fps_path):
        return False
    if role == "listener":
        return is_stage_current(session_id, "features", role, csv_path)
    return csv_path.exists()

#動画の前処理
def process_video(session_id: str, session_name: str, role: str, video: dict):
    video_id = video["id"]
    video_name = video["original_name"]
    input_path, output_dir, fps_path, csv_path = video_paths(session_name, role, video_name)

    if role == "speaker":
        update_video_status(video_id, "processing", "30Hzで逐次解析中")
        task = lambda: process_speaker_video(input_path, video_name, output_dir, fps_path)
        run_stage(session_id, "speaker_video", role, task, fps_path, force = not csv_path.exists())
        update_video_status(video_id, "done", "完了")
        return

    update_video_status(video_id, "processing", "30fpsに変換中")
    converted = run_stage(session_id, role + "_video", role, lambda: convert_30fps(input_path, output_dir), fps_path)

    def analyze():
        save_normalize_csv(extract_timeseries(str(fps_path)), video_name, output_dir)
    update_video_status(video_id, "processing", "MediaPipeで解析中")
    run_stage(session_id, "features", role, analyze, csv_path, force = converted)

    update_video_status(video_id, "done", "完了")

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
