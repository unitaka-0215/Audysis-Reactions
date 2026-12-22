import time
from bisect import bisect_right
from pathlib import Path
import numpy as np
import pandas as pd
from faster_whisper import WhisperModel
from audysis_reactions.output import continuous_transcript, transcript_output_path, write_output
from audysis_reactions.speaker_audio import wav_output_path, speech_output_path, load_wav, AUDIO_SAMPLE_RATE
from audysis_reactions.speaker_stream import SAMPLE_HZ

#faster-whisper(テキスト書き起こし)の設定
WHISPER_MODEL = "small"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"
WHISPER_MODEL_DIR = "models/whisper"
WHISPER_LANGUAGE = "ja"
WHISPER_BEAM_SIZE = 5

RECEIVE_COLUMNS = ["confirmed_ms", "transcribe_ms", "received_ms", "received_frame"]
SEGMENT_COLUMNS = ["transcript_segment", "speech_segment", "start_ms", "end_ms", "start_frame", "end_frame",
                   "text", "avg_logprob", "no_speech_prob", "compression_ratio"] + RECEIVE_COLUMNS + ["speech_segments"]
WORD_COLUMNS = ["transcript_segment", "speech_segment", "start_ms", "end_ms", "start_frame", "end_frame",
                "word", "probability"] + RECEIVE_COLUMNS + ["speech_segments"]


def words_output_path(video_name: str, output_dir: Path) -> Path:
    return output_dir / (Path(video_name).stem + "-words.csv")

def load_whisper() -> WhisperModel:
    return WhisperModel(WHISPER_MODEL, device = WHISPER_DEVICE, compute_type = WHISPER_COMPUTE_TYPE,
                        download_root = WHISPER_MODEL_DIR)

#30Hzの時刻
def to_frame(ms: float) -> int:
    return int(ms * SAMPLE_HZ // 1000) + 1

# VADの区間は認識後の対応付けだけに使用する。区間の境界で文を切らない。
def speech_timeline(speech: pd.DataFrame):
    rows = list(speech.itertuples(index=False))
    ends = [row.end_ms for row in rows]

    def timing(start_sec: float, end_sec: float) -> dict:
        start = round(start_sec * 1000, 3)
        end = round(end_sec * 1000, 3)
        matches = []
        for index in range(bisect_right(ends, start), len(rows)):
            row = rows[index]
            if row.start_ms >= max(end, start + 0.001):
                break
            matches.append(row)
        primary = max(matches, key=lambda r: min(r.end_ms, end) - max(r.start_ms, start), default=None)
        return {
            "start_ms": start, "end_ms": end, "start_frame": to_frame(start), "end_frame": to_frame(end),
            "speech_segment": int(primary.speech_segment) if primary else 0,
            "speech_segments": "|".join(str(int(r.speech_segment)) for r in matches),
            "confirmed_ms": max((r.confirmed_ms for r in matches), default=None),
        }

    return timing


# セッション全体を一度に渡し、Whisper内部の認識窓をまたいで直前の文脈を使う。
def transcribe(model: WhisperModel, samples: np.ndarray, speech: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    segments = []
    words = []
    if not samples.size or not np.any(samples):
        return pd.DataFrame(columns=SEGMENT_COLUMNS), pd.DataFrame(columns=WORD_COLUMNS)
    timing = speech_timeline(speech)
    duration_ms = len(samples) * 1000 / AUDIO_SAMPLE_RATE
    started = time.perf_counter()
    results, _ = model.transcribe(
        samples, language=WHISPER_LANGUAGE, beam_size=WHISPER_BEAM_SIZE, word_timestamps=True,
        vad_filter=False, condition_on_previous_text=True,
    )
    for number, result in enumerate(results, 1):
        elapsed_ms = (time.perf_counter() - started) * 1000
        received_ms = round(duration_ms + elapsed_ms, 3)
        receive = {"transcript_segment": number, "transcribe_ms": round(elapsed_ms, 3),
                   "received_ms": received_ms, "received_frame": to_frame(received_ms)}
        segments.append({**receive, **timing(result.start, result.end),
                         "text": result.text.strip(), "avg_logprob": result.avg_logprob,
                         "no_speech_prob": result.no_speech_prob, "compression_ratio": result.compression_ratio})
        for word in result.words or []:
            words.append({**receive, **timing(word.start, word.end),
                          "word": word.word.strip(), "probability": word.probability})
    return pd.DataFrame(segments, columns = SEGMENT_COLUMNS), pd.DataFrame(words, columns = WORD_COLUMNS)

def save_csv(df: pd.DataFrame, path: Path):
    with write_output(path) as temp_path:
        df.to_csv(temp_path, index = False)

#文字起こしの実行
def process_transcript(video_name: str, audio_dir: Path, output_dir: Path):
    speech = pd.read_csv(speech_output_path(video_name, audio_dir))
    samples = load_wav(wav_output_path(video_name, audio_dir))
    model = load_whisper()
    try:
        segments, words = transcribe(model, samples, speech)
    finally:
        del model
    save_csv(words, words_output_path(video_name, output_dir))
    path = transcript_output_path(video_name, output_dir)
    with write_output(path.with_suffix(".txt")) as temp:
        temp.write_text(continuous_transcript(segments["text"]), encoding="utf-8")
    save_csv(segments, path)
