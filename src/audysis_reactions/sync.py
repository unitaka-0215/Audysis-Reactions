from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from audysis_reactions.output import FPS
from audysis_reactions.speaker_audio import AUDIO_SAMPLE_RATE, extract_audio, load_wav

SYNC_SAMPLE_RATE = 8000
SYNC_BAND_HZ = (100, 3500)
SILENT_RMS = 1e-4

PIECE_SEC = 30
MAX_PIECES = 20
BIN = SYNC_SAMPLE_RATE // 10
SMOOTH_SAMPLES = SYNC_SAMPLE_RATE // 500
FFT_UNIT = 2 ** 18

MIN_PEAK_RATIO = 1.5
MIN_PEAK_RATIO_SHORT = 2.0
MIN_PARTS_RATIO_SHORT = 1.3
SHORT_SEC = 180
MIN_DRIFT_STRENGTH = 2.5


#音声テキストの読み込み
def load_sync_audio(input_path: Path, wav_path: Path) -> np.ndarray:
    extract_audio(input_path, wav_path)
    samples = load_wav(wav_path)
    step = AUDIO_SAMPLE_RATE // SYNC_SAMPLE_RATE
    return samples[:len(samples) // step * step].reshape(-1, step).mean(axis = 1)

def fft_size(length: int) -> int:
    return -(-length // FFT_UNIT) * FFT_UNIT

#音声の周波数を整える
def whiten(samples: np.ndarray, size: int) -> np.ndarray:
    spectrum = np.fft.rfft(samples, size)
    freqs = np.fft.rfftfreq(size, 1 / SYNC_SAMPLE_RATE)
    used = (freqs >= SYNC_BAND_HZ[0]) & (freqs <= SYNC_BAND_HZ[1])
    return np.where(used, spectrum / (np.abs(spectrum) + 1e-9), 0).astype(np.complex64)

#音声区間を等間隔に取り出す
def sound_pieces(samples: np.ndarray, length: int) -> Iterator[tuple[int, np.ndarray]]:
    count = min(-(-len(samples) // length), MAX_PIECES)
    for start in np.linspace(0, len(samples) - length, count).astype(int) // BIN * BIN:
        piece = samples[start:start + length]
        if np.sqrt(np.mean(piece ** 2)) >= SILENT_RMS:
            yield int(start), piece


#ずれごとの一致度を求める
def match_strength(spectrum: np.ndarray, part: np.ndarray, size: int, length: int) -> np.ndarray:
    corr = np.fft.irfft(spectrum * np.conj(whiten(part, size)), size)
    energy = np.concatenate([corr[size - len(part):], corr[:length]]).astype(np.float32) ** 2
    return np.convolve(energy, np.ones(SMOOTH_SAMPLES, dtype = np.float32) / SMOOTH_SAMPLES, "same")

def find_offset(speaker: np.ndarray, listener: np.ndarray, length: int) -> tuple[int, float]:
    size = fft_size(len(listener) + length)
    spectrum = whiten(listener, size)
    base = len(speaker) // BIN * BIN
    totals = np.zeros((len(speaker) + len(listener)) // BIN + 2)
    for start, piece in sound_pieces(speaker, length):
        strength = match_strength(spectrum, piece, size, len(listener))
        if not strength.any():
            continue
        bins = strength[:len(strength) // BIN * BIN].reshape(-1, BIN).max(axis = 1)
        first = (base - start - length) // BIN
        totals[first:first + len(bins)] += np.sqrt(bins / strength.mean())
    pairs = totals[:-1] + totals[1:]
    best = int(pairs.argmax())
    second = pairs[np.abs(np.arange(len(pairs)) - best) > 2].max(initial = 0)
    return (best + 1) * BIN - base, float(pairs[best] / second) if second else 0.0

def near_strengths(speaker: np.ndarray, listener: np.ndarray, offset: int, length: int) -> list[np.ndarray]:
    size = fft_size(2 * length + 2 * BIN)
    found = []
    for start, piece in sound_pieces(speaker, length):
        begin = start + offset - BIN
        part = listener[max(begin, 0):begin + length + 2 * BIN] if begin >= 0 else []
        if len(part) < length + 2 * BIN:
            continue
        near = match_strength(whiten(part, size), piece, size, 2 * BIN)[length:]
        if near.any():
            found.append(near / near.mean())
    return found

def near_peak(strengths: list[np.ndarray]) -> tuple[float, float]:
    total = np.mean(strengths, axis = 0)
    peak = int(total.argmax())
    return (peak - BIN) / SYNC_SAMPLE_RATE * 1000, float(total[peak])


#全体と各区間でのずれを比較する
def choose_offset(speaker: np.ndarray, listener: np.ndarray, piece: int) -> int | None:
    short = min(len(speaker), len(listener)) < SHORT_SEC * SYNC_SAMPLE_RATE
    whole = find_offset(speaker, listener, len(speaker) // BIN * BIN)
    if not short and whole[1] >= MIN_PEAK_RATIO:
        return whole[0]

    parts = find_offset(speaker, listener, piece)
    offset, ratio = max(whole, parts, key = lambda found: found[1])
    if short:
        agreed = parts[1] >= MIN_PARTS_RATIO_SHORT and abs(whole[0] - parts[0]) <= 2 * BIN
        return offset if ratio >= MIN_PEAK_RATIO_SHORT and agreed else None
    return offset if ratio >= MIN_PEAK_RATIO else None

#聞き手と話し手の時刻をそろえる
def measure_offset(speaker: np.ndarray, listener: np.ndarray) -> tuple[float, float | None] | None:
    piece = min(PIECE_SEC * SYNC_SAMPLE_RATE, min(len(speaker), len(listener)) // 4) // BIN * BIN
    offset = choose_offset(speaker, listener, piece) if piece else None
    if offset is None:
        return None

    strengths = near_strengths(speaker, listener, offset, piece)
    if not strengths:
        return None
    shift, _ = near_peak(strengths)
    third = max(len(strengths) // 3, 1)
    (first, first_strength), (last, last_strength) = near_peak(strengths[:third]), near_peak(strengths[-third:])
    drift = last - first if min(first_strength, last_strength) >= MIN_DRIFT_STRENGTH else None
    return offset / SYNC_SAMPLE_RATE * 1000 + shift, drift

#動画時間を取得する
def plan_sync(speaker_path: Path, listener_path: Path, durations: dict[str, int | None]) -> dict:
    if None in durations.values():
        return {"error": "動画の長さが不明です"}
    try:
        with TemporaryDirectory() as folder:
            speaker, listener = [
                load_sync_audio(path, Path(folder) / (role + ".wav"))
                for role, path in (("speaker", speaker_path), ("listener", listener_path))
            ]
        measured = measure_offset(speaker, listener)
    except (OSError, RuntimeError, ValueError, MemoryError) as error:
        return {"error": str(error)}
    if measured is None:
        return {"error": "2本の動画に共通する音が見つかりません"}

    offset, drift = round(measured[0]), measured[1]
    used = offset if abs(offset) >= 500 / FPS else 0
    start = {"speaker": max(-used, 0), "listener": max(used, 0)}
    return {
        "offset_ms": offset,
        "drift_ms": None if drift is None else round(drift),
        "start_ms": start,
        "duration_ms": min(durations[role] - start[role] for role in start),
    }
