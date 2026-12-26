import subprocess
import traceback
from concurrent.futures import CancelledError, ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from audysis_reactions import video, speaker_stream, speaker_audio, transcript, body, quality, face_parsing, face_parts, gaze
from audysis_reactions import background, sync
from audysis_reactions.body import BODY_COLUMNS
from audysis_reactions.speaker_stream import process_speaker_video
from audysis_reactions.speaker_audio import process_speaker_audio, voice_output_path
from audysis_reactions.transcript import process_transcript, transcript_output_path
from audysis_reactions.video import convert_30fps, extract_timeseries, save_normalize_csv
from audysis_reactions.video import fps_output_path, normalize_output_path
from audysis_reactions.session import update_video_status, record_settings, session_dir, now
from audysis_reactions.session import run_stage, is_stage_current, reset_stages, OUTPUT_FOLDERS, GPU_LOCK, check_queue_active
from audysis_reactions.session import load_durations, load_sync, save_sync, sync_trim

#動画ごとの前処理工程
ROLE_STAGES = {
    "speaker": ["speaker_video", "speaker_audio", "transcript"],
    "listener": ["listener_video", "features"],
}


def get_ffmpeg_version() -> str | None:
    try:
        output = subprocess.run(["ffmpeg", "-version"], capture_output = True, text = True, check = True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return output.splitlines()[0] if output else None

def ai_settings() -> dict:
    from audysis_reactions import actions, labels
    definitions = labels.load_definitions()
    return {
        "actions": {
            "transformers": version("transformers"),
            "model": actions.QWEN_DIR,
            "quantization": "4bit nf4",
            "max_new_tokens": actions.MAX_NEW_TOKENS,
            "image_fps": actions.IMAGE_FPS,
            "image_pixels": actions.IMAGE_PIXELS,
            "table_fps": actions.TABLE_FPS,
            "table_columns": actions.TABLE_COLUMNS,
            "blendshape_count": actions.BLENDSHAPE_COUNT,
            "parts": actions.PARTS,
            "actions_extra": "背景除去に失敗したクリップは元のクリップ動画で判定",
        },
        "labels": {
            "model": labels.QWEN_DIR,
            "quantization": "4bit nf4",
            "thinking": False,
            "max_new_tokens": labels.MAX_NEW_TOKENS,
            "inputs": "actionsの観察結果・書き起こし・定義書(動作値は使わない)",
            "speech_before_sec": labels.SPEECH_BEFORE_SEC,
            "definitions": {"path": labels.DEFINITIONS_PATH.as_posix(), "version": definitions["version"],
                            "sha256": definitions["sha256"]},
            "labels_extra": "actions_extraのクリップ",
        },
    }


#処理を行った時の設定
def get_settings(ai_enabled: bool = True) -> dict:
    return {
        "recorded_at": now(),
        "convert": {
            "ffmpeg": get_ffmpeg_version(),
            "fps": 30,
            "video_encode": video.VIDEO_ENCODE_ARGS,
            "encode_targets": "聞き手30fps変換・話し手30Hz動画・クリップ切出し・背景除去",
            "audio": "copy(録画開始のずれを補正した動画はaac 192k)",
        },
        "sync": {
            "method": "両方の動画の音声の相互相関(GCC-PHAT)",
            "sample_rate": sync.SYNC_SAMPLE_RATE,
            "band_hz": sync.SYNC_BAND_HZ,
            "piece_sec": sync.PIECE_SEC,
            "min_peak_ratio": sync.MIN_PEAK_RATIO,
            "min_peak_ratio_short": sync.MIN_PEAK_RATIO_SHORT,
            "min_parts_ratio_short": sync.MIN_PARTS_RATIO_SHORT,
            "short_sec": sync.SHORT_SEC,
            "min_drift_strength": sync.MIN_DRIFT_STRENGTH,
        },
        "mediapipe": {
            "version": version("mediapipe"),
            "model_path": video.MODEL_PATH,
            "num_faces": 1,
            "min_face_detection_confidence": video.MIN_FACE_DETECTION_CONFIDENCE,
            "min_face_presence_confidence": video.MIN_FACE_PRESENCE_CONFIDENCE,
            "min_tracking_confidence": video.MIN_TRACKING_CONFIDENCE,
            "speed_frames": video.SPEED_FRAMES,
            "listener_blendshapes": video.BLENDSHAPES,
        },
        "speaker": {
            "input": "1フレームずつ逐次処理",
            "sample_hz": speaker_stream.SAMPLE_HZ,
            "calibration_sec": speaker_stream.CALIBRATION_SEC,
            "one_euro": {
                "params": speaker_stream.ONE_EURO_PARAMS,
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
                "measure_frames": speaker_stream.QUALITY_FRAMES,
            },
        },
        "speaker_audio": {
            "sample_rate": speaker_audio.AUDIO_SAMPLE_RATE,
            "vad": {
                "model_path": speaker_audio.VAD_MODEL_PATH,
                "window": speaker_audio.VAD_WINDOW,
                "threshold": speaker_audio.VAD_THRESHOLD,
                "neg_threshold": speaker_audio.VAD_NEG_THRESHOLD,
                "min_speech_ms": speaker_audio.MIN_SPEECH_MS,
                "end_confirm_ms": speaker_audio.SPEECH_END_CONFIRM_MS,
                "speech_pad_ms": speaker_audio.SPEECH_PAD_MS,
            },
            "rms": {
                "window_ms": speaker_audio.RMS_WINDOW_MS,
                "window": "各コマ時刻までの過去の音声のみ",
                "normalize": "その時点までの発話中(speech_active)の中央値との差",
            },
            "pitch": {
                "method": "parselmouth to_pitch_ac(各コマ時刻までの音声のみ)",
                "window_samples": speaker_audio.PITCH_WINDOW_SAMPLES,
                "floor_hz": speaker_audio.PITCH_FLOOR_HZ,
                "ceiling_hz": speaker_audio.PITCH_CEILING_HZ,
            },
        },
        "occlusion": {
            "parser": face_parsing.BISENET_REPO + "/" + face_parsing.BISENET_FILE,
            "speaker_device": speaker_stream.PARSER_DEVICE,
            "listener_device": "cuda",
            "parts": list(face_parts.PARTS),
            "face_crop_scale": face_parts.FACE_CROP_SCALE,
            "hand_dilate_ratio": face_parts.HAND_DILATE_RATIO,
            "baseline_interval_sec": face_parts.BASELINE_INTERVAL_SEC,
            "hand_overlap_min": face_parts.HAND_OVERLAP_MIN,
            "hand_free_max": face_parts.HAND_FREE_MAX,
            "visible_drop_ratio": face_parts.VISIBLE_DROP_RATIO,
        },
        "gaze": {
            "torch": version("torch"),
            "speaker": {
                "method": "頭の向き+虹彩の位置",
                "eye_width_to_radius": gaze.EYE_WIDTH_TO_RADIUS,
                "eye_open_drop_ratio": gaze.EYE_OPEN_DROP_RATIO,
                "eye_angle_max": gaze.EYE_ANGLE_MAX,
            },
            "listener": {
                "model": gaze.L2CS_REPO + "/" + gaze.L2CS_FILE,
                "input_size": gaze.L2CS_SIZE,
                "face_scale": gaze.L2CS_FACE_SCALE,
                "eye_open_drop_ratio": gaze.EYE_OPEN_DROP_RATIO,
                "one_euro": speaker_stream.ONE_EURO_PARAMS["listener_gaze_angle"],
            },
            "convention": "度、画像の右・上が正",
        },
        "background": {
            "sam2": version("sam-2"),
            "matanyone2": version("matanyone2"),
            "mask_model": background.SAM2_MODEL,
            "matting_model": background.MATANYONE_MODEL,
            "prompt_points": ["face"] + background.BODY_PROMPT_POINTS,
            "min_visibility": background.MIN_VISIBILITY,
            "unit": "clips工程のクリップごと",
            "process_short_side": background.PROCESS_SHORT_SIDE,
            "output_short_side": background.OUTPUT_SHORT_SIDE,
            "warmup_steps": background.WARMUP_STEPS,
            "mask_dilate": background.MASK_DILATE,
            "mask_erode": background.MASK_ERODE,
            "color_bgr": background.BACKGROUND_COLOR,
        },
        **(ai_settings() if ai_enabled else {}),
        "transcript": {
            "faster_whisper": version("faster-whisper"),
            "model": transcript.WHISPER_MODEL,
            "device": transcript.WHISPER_DEVICE,
            "compute_type": transcript.WHISPER_COMPUTE_TYPE,
            "language": transcript.WHISPER_LANGUAGE,
            "beam_size": transcript.WHISPER_BEAM_SIZE,
            "clips": "話し手の音声全体から長い無音を除いて連続認識し、認識後に発話区間を対応付ける",
            "vad_filter": {"min_silence_duration_ms": transcript.WHISPER_MIN_SILENCE_MS},
            "condition_on_previous_text": transcript.WHISPER_USE_CONTEXT,
            "received_ms": "音声全体の長さに、認識開始から各結果を取得するまでの累積時間を足した時刻",
        },
    }

#動画の入出力先
def video_paths(session_name: str, role: str, video_name: str) -> tuple[Path, Path, Path, Path]:
    input_path = session_dir(session_name) / role / "input" / video_name
    output_dir = session_dir(session_name) / role / OUTPUT_FOLDERS[role]
    return input_path, output_dir, fps_output_path(input_path, output_dir), normalize_output_path(video_name, output_dir)

#動画の処理歴を確認する
def stale_stages(session_id: str, session_name: str, role: str, video_name: str) -> list[str]:
    _, _, fps_path, csv_path = video_paths(session_name, role, video_name)
    if role == "listener":
        chain = [("listener_video", fps_path), ("features", csv_path)]
    else:
        chain = [("speaker_video", fps_path), ("speaker_audio", audio_path(session_name, video_name)),
                 ("transcript", text_path(session_name, video_name))]
    for index, (stage_id, path) in enumerate(chain):
        current = is_stage_current(session_id, stage_id, role, path)
        if stage_id == "speaker_video":
            current = current and csv_path.exists()
        if not current:
            return [stage_id for stage_id, _ in chain[index:]]
    return []

#各種保存先
def audio_path(session_name: str, video_name: str) -> Path:
    return voice_output_path(video_name, session_dir(session_name) / "speaker" / "audio")

def text_path(session_name: str, video_name: str) -> Path:
    return transcript_output_path(video_name, session_dir(session_name) / "speaker" / "transcript")


#動画の前処理
def process_video(session_id: str, session_name: str, role: str, video: dict, queue_id: str):
    video_id = video["id"]
    video_name = video["original_name"]
    input_path, output_dir, fps_path, csv_path = video_paths(session_name, role, video_name)
    trim = sync_trim(load_sync(session_id), role)

    if role == "speaker":
        analyzed = False
        if not csv_path.exists() or not is_stage_current(session_id, "speaker_video", role, fps_path):
            update_video_status(video_id, "processing", "GPU待ち")
            with GPU_LOCK:
                update_video_status(video_id, "processing", "30Hzで逐次解析中")
                task = lambda: process_speaker_video(input_path, video_name, output_dir, fps_path, trim)
                analyzed = run_stage(session_id, "speaker_video", role, task, fps_path, force = True)

        update_video_status(video_id, "processing", "音声を解析中")
        voice_path = audio_path(session_name, video_name)
        task = lambda: process_speaker_audio(input_path, video_name, csv_path, voice_path.parent, trim)
        voiced = run_stage(session_id, "speaker_audio", role, task, voice_path, force = analyzed)

        update_video_status(video_id, "processing", "文字起こし中")
        transcript_path = text_path(session_name, video_name)
        task = lambda: process_transcript(video_name, voice_path.parent, transcript_path.parent)
        run_stage(session_id, "transcript", role, task, transcript_path, force = voiced)
        update_video_status(video_id, "done", "完了")
        return

    update_video_status(video_id, "processing", "30fpsに変換中")
    def check_active():
        check_queue_active(session_id, queue_id)

    converted = run_stage(session_id, role + "_video", role,
                          lambda: convert_30fps(input_path, output_dir, check_active, trim), fps_path)
    check_active()

    def analyze():
        save_normalize_csv(extract_timeseries(str(fps_path)), video_name, output_dir, BODY_COLUMNS)
    update_video_status(video_id, "processing", "MediaPipeで解析中")
    run_stage(session_id, "features", role, analyze, csv_path, force = converted)

    update_video_status(video_id, "done", "完了")


#録画開始のずれを測る
def measure_sync(session: dict, stale: dict[str, list[str]]) -> dict | None:
    roles = [role for role, stage_ids in stale.items() if role + "_video" in stage_ids]
    if len(stale) < 2 or not roles or (len(roles) < 2 and load_sync(session["id"])):
        return None

    videos = session["videos"]
    for role in roles:
        update_video_status(videos[role]["id"], "processing", "録画開始のずれを測定中")
    try:
        speaker, listener = [
            video_paths(session["name"], role, videos[role]["original_name"])[0] for role in ("speaker", "listener")
        ]
        return sync.plan_sync(speaker, listener, load_durations(session["id"]))
    finally:
        for role in roles:
            update_video_status(videos[role]["id"], "waiting", "待機中")

#工程を待機状態にする
def prepare_session(session: dict) -> list[str]:
    stale = {
        role: stale_stages(session["id"], session["name"], role, video["original_name"])
        for role, video in session["videos"].items()
    }
    measured = measure_sync(session, stale)
    if measured is not None:
        try:
            check_queue_active(session["id"], session["queue_id"])
        except CancelledError:
            return []
        saved = load_sync(session["id"])
        for role in stale:
            if sync_trim(measured, role) != sync_trim(saved, role):
                stale[role] = ROLE_STAGES[role]

    roles = [role for role, stage_ids in stale.items() if stage_ids]
    if roles:
        record_settings(session["id"], get_settings(session["ai_enabled"]))
    for role in roles:
        reset_stages(session["id"], role, stale[role])
    if measured is not None:
        save_sync(session["id"], measured)
    return roles


#各動画の前処理
def process_role(session: dict, role: str):
    video = session["videos"][role]
    update_video_status(video["id"], "waiting", "待機中")
    try:
        process_video(session["id"], session["name"], role, video, session["queue_id"])
    except CancelledError:
        update_video_status(video["id"], "waiting", "待機中")
    except Exception as error:
        traceback.print_exc()
        update_video_status(video["id"], "error", "失敗", str(error))

def preprocess_session(session: dict, roles: list[str]):
    if not roles:
        return
    with ThreadPoolExecutor(len(roles)) as pool:
        list(pool.map(lambda role: process_role(session, role), roles))
