from pathlib import Path
import numpy as np
import pandas as pd
from faster_whisper import WhisperModel
from audysis_reactions.output import write_output
from audysis_reactions.speaker_audio import wav_output_path, speech_output_path, load_wav
from audysis_reactions.speaker_stream import SAMPLE_HZ

#faster-whisper(テキスト書き起こし)の設定
WHISPER_MODEL = "small"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"
WHISPER_MODEL_DIR = "models/whisper"
WHISPER_LANGUAGE = "ja"
WHISPER_BEAM_SIZE = 5

SEGMENT_COLUMNS = ["transcript_segment", "speech_segment", "start_ms", "end_ms", "start_frame", "end_frame",
                   "text", "avg_logprob", "no_speech_prob", "compression_ratio"]
WORD_COLUMNS = ["transcript_segment", "speech_segment", "start_ms", "end_ms", "start_frame", "end_frame",
                "word", "probability"]


def transcript_output_path(video_name: str, output_dir: Path) -> Path:
    return output_dir / (Path(video_name).stem + "-transcript.csv")

def words_output_path(video_name: str, output_dir: Path) -> Path:
    return output_dir / (Path(video_name).stem + "-words.csv")

def load_whisper() -> WhisperModel:
    return WhisperModel(WHISPER_MODEL, device = WHISPER_DEVICE, compute_type = WHISPER_COMPUTE_TYPE,
                        download_root = WHISPER_MODEL_DIR)

#30Hzの時刻
def to_frame(ms: float) -> int:
    return int(ms * SAMPLE_HZ // 1000) + 1

#指定時刻の発話区間を取得
def find_speech_segment(speech: pd.DataFrame, ms: float) -> int:
    index = int(np.searchsorted(speech["start_ms"].to_numpy(), ms, side = "right")) - 1
    if index >= 0 and ms <= speech["end_ms"].iloc[index]:
        return int(speech["speech_segment"].iloc[index])
    return 0

def timing(speech: pd.DataFrame, start_sec: float, end_sec: float) -> dict:
    start_ms = round(start_sec * 1000, 3)
    end_ms = round(end_sec * 1000, 3)
    return {"speech_segment": find_speech_segment(speech, (start_ms + end_ms) / 2),
            "start_ms": start_ms, "end_ms": end_ms, "start_frame": to_frame(start_ms), "end_frame": to_frame(end_ms)}

#発話区間の書き起こし
def transcribe(model: WhisperModel, samples: np.ndarray, speech: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if speech.empty:
        return pd.DataFrame(columns = SEGMENT_COLUMNS), pd.DataFrame(columns = WORD_COLUMNS)

    clips = [sec for row in speech.itertuples() for sec in (row.start_ms / 1000, row.end_ms / 1000)]
    results, _ = model.transcribe(
        samples, language = WHISPER_LANGUAGE, beam_size = WHISPER_BEAM_SIZE, word_timestamps = True,
        vad_filter = False, clip_timestamps = clips, condition_on_previous_text = False,
    )

    segments = []
    words = []
    for number, result in enumerate(results, start = 1):
        segments.append({"transcript_segment": number, **timing(speech, result.start, result.end),
                         "text": result.text.strip(), "avg_logprob": result.avg_logprob,
                         "no_speech_prob": result.no_speech_prob, "compression_ratio": result.compression_ratio})
        for word in result.words or []:
            words.append({"transcript_segment": number, **timing(speech, word.start, word.end),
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
    save_csv(segments, transcript_output_path(video_name, output_dir))
