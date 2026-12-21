import time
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
                   "text", "avg_logprob", "no_speech_prob", "compression_ratio"] + RECEIVE_COLUMNS
WORD_COLUMNS = ["transcript_segment", "speech_segment", "start_ms", "end_ms", "start_frame", "end_frame",
                "word", "probability"] + RECEIVE_COLUMNS


def words_output_path(video_name: str, output_dir: Path) -> Path:
    return output_dir / (Path(video_name).stem + "-words.csv")

def load_whisper() -> WhisperModel:
    return WhisperModel(WHISPER_MODEL, device = WHISPER_DEVICE, compute_type = WHISPER_COMPUTE_TYPE,
                        download_root = WHISPER_MODEL_DIR)

#30Hzの時刻
def to_frame(ms: float) -> int:
    return int(ms * SAMPLE_HZ // 1000) + 1

def timing(offset_ms: float, start_sec: float, end_sec: float) -> dict:
    start_ms = round(offset_ms + start_sec * 1000, 3)
    end_ms = round(offset_ms + end_sec * 1000, 3)
    return {"start_ms": start_ms, "end_ms": end_ms, "start_frame": to_frame(start_ms), "end_frame": to_frame(end_ms)}

#発話区間の書き起こし
def transcribe(model: WhisperModel, samples: np.ndarray, speech: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    segments = []
    words = []
    number = 0
    received_ms = 0.0
    for row in speech.itertuples():
        begin = int(row.start_ms * AUDIO_SAMPLE_RATE // 1000)
        end = int(row.end_ms * AUDIO_SAMPLE_RATE // 1000)
        started = time.perf_counter()
        results, _ = model.transcribe(
            samples[begin:end], language = WHISPER_LANGUAGE, beam_size = WHISPER_BEAM_SIZE, word_timestamps = True,
            vad_filter = False, condition_on_previous_text = False,
        )
        results = list(results)
        transcribe_ms = (time.perf_counter() - started) * 1000

        received_ms = max(row.confirmed_ms, received_ms) + transcribe_ms
        receive = {"confirmed_ms": row.confirmed_ms, "transcribe_ms": round(transcribe_ms, 3),
                   "received_ms": round(received_ms, 3), "received_frame": to_frame(received_ms)}

        for result in results:
            number += 1
            segments.append({"transcript_segment": number, "speech_segment": row.speech_segment,
                             **timing(row.start_ms, result.start, result.end),
                             "text": result.text.strip(), "avg_logprob": result.avg_logprob,
                             "no_speech_prob": result.no_speech_prob, "compression_ratio": result.compression_ratio,
                             **receive})
            for word in result.words or []:
                words.append({"transcript_segment": number, "speech_segment": row.speech_segment,
                              **timing(row.start_ms, word.start, word.end),
                              "word": word.word.strip(), "probability": word.probability, **receive})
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
