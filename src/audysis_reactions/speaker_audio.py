import bisect
import subprocess
import wave
from pathlib import Path
import numpy as np
import onnxruntime as ort
import pandas as pd
import parselmouth
from audysis_reactions.output import write_output

AUDIO_SAMPLE_RATE = 16000

#Silero VADの設定
VAD_MODEL_PATH = "models/silero_vad.onnx"
VAD_WINDOW = 512
VAD_CONTEXT = 64
VAD_THRESHOLD = 0.5
VAD_NEG_THRESHOLD = 0.35
MIN_SPEECH_MS = 250
SPEECH_END_CONFIRM_MS = 250
SPEECH_PAD_MS = 30

RMS_WINDOW_MS = 50
SILENT_DB = -100.0

PITCH_FLOOR_HZ = 75
PITCH_CEILING_HZ = 600

VAD_WINDOW_MS = VAD_WINDOW * 1000 / AUDIO_SAMPLE_RATE

PITCH_WINDOW_SAMPLES = int(3 / PITCH_FLOOR_HZ * AUDIO_SAMPLE_RATE) + 16


def wav_output_path(video_name: str, output_dir: Path) -> Path:
    return output_dir / (Path(video_name).stem + ".wav")

def speech_output_path(video_name: str, output_dir: Path) -> Path:
    return output_dir / (Path(video_name).stem + "-speech.csv")

def voice_output_path(video_name: str, output_dir: Path) -> Path:
    return output_dir / (Path(video_name).stem + "-voice.csv")

#音声でーたの取り出し
def extract_audio(input_path: Path, wav_path: Path):
    with write_output(wav_path) as temp_path:
        command = [
            "ffmpeg", "-y", "-v", "error", "-i", str(input_path),
            "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(AUDIO_SAMPLE_RATE), "-c:a", "pcm_s16le",
            str(temp_path),
        ]
        result = subprocess.run(command, capture_output = True, text = True, encoding = "utf-8", errors = "replace")
        if result.returncode != 0:
            raise RuntimeError("音声を取り出せませんでした: " + result.stderr.strip())

def load_wav(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as file:
        data = file.readframes(file.getnframes())
    samples = np.frombuffer(data, dtype = np.int16).astype(np.float32) / 32768
    if samples.size == 0:
        raise ValueError("音声が空です")
    return samples

#各フレームの発話確率
def calc_speech_probs(samples: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(VAD_MODEL_PATH, providers = ["CPUExecutionProvider"])
    state = np.zeros((2, 1, 128), dtype = np.float32)
    context = np.zeros((1, VAD_CONTEXT), dtype = np.float32)
    sr = np.array(AUDIO_SAMPLE_RATE, dtype = np.int64)

    padded = np.pad(samples, (0, -len(samples) % VAD_WINDOW))
    probs = []
    for start in range(0, len(padded), VAD_WINDOW):
        chunk = padded[start:start + VAD_WINDOW].reshape(1, -1)
        x = np.concatenate([context, chunk], axis = 1)
        output, state = session.run(None, {"input": x, "state": state, "sr": sr})
        context = chunk[:, -VAD_CONTEXT:]
        probs.append(float(output[0, 0]))
    return np.array(probs)

#確率を元に発話区間を指定する
def find_speech_segments(probs: np.ndarray, duration_ms: float) -> tuple[list[tuple[float, float, float]], np.ndarray]:
    raw = []
    active = np.zeros(len(probs), dtype = bool)
    start = None
    silence_start = None
    for i, prob in enumerate(probs):
        t = i * VAD_WINDOW_MS
        known_ms = t + VAD_WINDOW_MS
        if prob >= VAD_THRESHOLD:
            silence_start = None
            if start is None:
                start = t
        elif prob < VAD_NEG_THRESHOLD and start is not None:
            if silence_start is None:
                silence_start = t
            if known_ms - silence_start >= SPEECH_END_CONFIRM_MS:
                raw.append((start, silence_start, known_ms))
                start = None
                silence_start = None
        active[i] = start is not None
    if start is not None:
        raw.append((start, duration_ms if silence_start is None else silence_start, duration_ms))
    segments = []

    for begin, end, confirmed in raw:
        if end - begin < MIN_SPEECH_MS:
            continue
        segments.append((max(0.0, begin - SPEECH_PAD_MS), min(duration_ms, end + SPEECH_PAD_MS), min(duration_ms, confirmed)))
    return segments, active

#各コマでの声量・高さ
def calc_rms_db(samples: np.ndarray, times_ms: np.ndarray) -> np.ndarray:
    half = int(RMS_WINDOW_MS / 2 * AUDIO_SAMPLE_RATE / 1000)
    squared = np.concatenate([[0.0], np.cumsum(samples.astype(np.float64) ** 2)])
    centers = np.round(times_ms * AUDIO_SAMPLE_RATE / 1000).astype(int)
    begins = np.clip(centers - half, 0, len(samples))
    ends = np.clip(centers + half, 0, len(samples))
    counts = np.maximum(ends - begins, 1)
    rms = np.sqrt((squared[ends] - squared[begins]) / counts)
    with np.errstate(divide = "ignore"):
        db = 20 * np.log10(rms)
    return np.maximum(db, SILENT_DB)

#各コマでの声の高さ
def calc_f0(samples: np.ndarray, times_ms: np.ndarray) -> np.ndarray:
    f0 = np.full(len(times_ms), np.nan)
    window_sec = PITCH_WINDOW_SAMPLES / AUDIO_SAMPLE_RATE
    for i, t in enumerate(times_ms):
        end = int(t * AUDIO_SAMPLE_RATE // 1000)
        if end < PITCH_WINDOW_SAMPLES or end > len(samples):
            continue
        sound = parselmouth.Sound(samples[end - PITCH_WINDOW_SAMPLES:end].astype(np.float64), sampling_frequency = AUDIO_SAMPLE_RATE)
        pitch = sound.to_pitch_ac(time_step = window_sec, pitch_floor = PITCH_FLOOR_HZ, pitch_ceiling = PITCH_CEILING_HZ)
        values = pitch.selected_array["frequency"]
        if values.size and values[-1] > 0:
            f0[i] = values[-1]
    return f0

#過去の中央値差を出力
def calc_running_semitone(f0: np.ndarray) -> np.ndarray:
    semitone = np.full(len(f0), np.nan)
    voiced = []
    for i, value in enumerate(f0):
        if np.isnan(value):
            continue
        bisect.insort(voiced, value)
        middle = len(voiced) // 2
        median = voiced[middle] if len(voiced) % 2 else (voiced[middle - 1] + voiced[middle]) / 2
        semitone[i] = 12 * np.log2(value / median)
    return semitone

def relative_to_speech(values: np.ndarray, is_speech: np.ndarray) -> tuple[np.ndarray, float | None]:
    voiced = values[is_speech & ~np.isnan(values)]
    if voiced.size == 0:
        return np.full(values.shape, np.nan), None
    median = float(np.median(voiced))
    return values - median, median


#発話の特徴を抽出する
def analyze_voice(samples: np.ndarray, timeline: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    duration_ms = len(samples) * 1000 / AUDIO_SAMPLE_RATE
    probs = calc_speech_probs(samples)
    segments, active = find_speech_segments(probs, duration_ms)

    times_ms = timeline["timestamp_ms"].to_numpy(dtype = float)
    segment_ids = np.zeros(len(times_ms), dtype = int)
    for number, (begin, end, _) in enumerate(segments, start = 1):
        segment_ids[(times_ms >= begin) & (times_ms < end)] = number
    is_speech = segment_ids > 0
    in_audio = times_ms < duration_ms

    prob_index = np.clip((times_ms // VAD_WINDOW_MS).astype(int), 0, len(probs) - 1)
    rms_db = calc_rms_db(samples, times_ms)
    rms_db_norm, _ = relative_to_speech(rms_db, is_speech)

    known = np.floor(times_ms / VAD_WINDOW_MS).astype(int) - 1
    speech_active = (known >= 0) & active[np.clip(known, 0, len(active) - 1)]

    f0 = calc_f0(samples, times_ms)
    f0[~speech_active] = np.nan
    f0_semitone = calc_running_semitone(f0)

    voice = pd.DataFrame({
        "frame": timeline["frame"],
        "timestamp_ms": times_ms,
        "in_audio": in_audio,
        "speech_prob": np.where(in_audio, probs[prob_index], np.nan),
        "is_speech": is_speech,
        "speech_segment": np.where(is_speech, segment_ids, 0),
        "speech_active": speech_active,
        "rms_db": np.where(in_audio, rms_db, np.nan),
        "rms_db_norm": np.where(in_audio, rms_db_norm, np.nan),
        "f0_hz": f0,
        "f0_semitone": f0_semitone,
    })
    speech = pd.DataFrame(
        [{"speech_segment": number, "start_ms": round(begin, 3), "end_ms": round(end, 3),
          "duration_ms": round(end - begin, 3), "confirmed_ms": round(confirmed, 3)}
         for number, (begin, end, confirmed) in enumerate(segments, start = 1)],
        columns = ["speech_segment", "start_ms", "end_ms", "duration_ms", "confirmed_ms"],
    )
    return voice, speech

def save_csv(df: pd.DataFrame, path: Path):
    with write_output(path) as temp_path:
        df.to_csv(temp_path, index = False)

#発話特徴の結果を保存する
def process_speaker_audio(input_path: Path, video_name: str, csv_path: Path, output_dir: Path):
    wav_path = wav_output_path(video_name, output_dir)
    extract_audio(input_path, wav_path)
    samples = load_wav(wav_path)
    timeline = pd.read_csv(csv_path, usecols = ["frame", "timestamp_ms"])
    voice, speech = analyze_voice(samples, timeline)
    save_csv(speech, speech_output_path(video_name, output_dir))
    save_csv(voice, voice_output_path(video_name, output_dir))
