"""Export completed sessions on a shared millisecond timeline."""
import csv
import io
import json
import subprocess
import threading
import wave
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from audysis_reactions import session
from audysis_reactions.output import continuous_transcript, fps_output_path, write_output


FPS = 30
EXPORT_LOCK = threading.Lock()
FRAME_TABLES = {
    "speaker/video": ("normalize",),
    "speaker/audio": ("voice",),
    "listener/features": ("normalize",),
    "listener/gaze": ("gaze", "visible"),
    "listener/motion": ("motion",),
}


def eligible(state: dict) -> bool:
    return (state["phase"] == 3 and not state["running"] and not state["excluded"]
            and not state["halt_reason"] and state["status"] != "error"
            and {v["role"] for v in state["videos"]} == {"speaker", "listener"})


def write_audio(archive: ZipFile, name: str, path: Path, exclusions: list[dict]) -> tuple[int, int]:
    # Preserve the original sample positions, including across overlapping cuts.
    with wave.open(str(path), "rb") as source:
        rate = source.getframerate()
        count = source.getnframes()
        if not count:
            raise ValueError("音声ファイルが空です")
        stride = source.getnchannels() * source.getsampwidth()
        cuts = [(x["start_ms"] * rate // 1000, (x["end_ms"] * rate + 999) // 1000)
                for x in exclusions]
        with archive.open(name, "w", force_zip64=True) as stream, wave.open(stream, "wb") as out:
            out.setparams(source.getparams())
            while source.tell() < source.getnframes():
                first = source.tell()
                chunk = bytearray(source.readframes(rate))
                if not chunk:
                    raise ValueError("音声ファイルが途中で切れています")
                for start, end in cuts:
                    left, right = max(first, start), min(source.tell(), end)
                    if left < right:
                        chunk[(left-first)*stride:(right-first)*stride] = bytes((right-left)*stride)
                out.writeframesraw(chunk)
    return rate, count


def write_speaker_video(archive: ZipFile, prefix: str, path: Path, cuts: list[dict]):
    name = prefix + "speaker/video/30fps.mp4"
    if not cuts:
        archive.write(path, name, compress_type=ZIP_STORED)
        return
    if not path.is_file():
        raise FileNotFoundError(2, "話し手の30fps動画がありません", str(path))

    # Cover every frame intersecting [start_ms, end_ms), even for sub-frame cuts.
    ranges = []
    for cut in cuts:
        first = cut["start_ms"] * FPS // 1000
        last = (cut["end_ms"] * FPS - 1) // 1000
        ranges.append(f"between(n,{first},{last})")
    mask = "drawbox=color=black:t=fill:enable='" + "+".join(ranges) + "'"
    with TemporaryDirectory(dir=path.parent) as folder:
        # Only the already-muted WAV may supply audio for the exported video.
        audio = archive.extract(prefix + "speaker/audio.wav", folder)
        video = Path(folder) / "30fps.mp4"
        result = subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-i", audio,
            "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "-1", "-map_chapters", "-1",
            "-vf", mask, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(video),
        ], capture_output=True, encoding="utf-8", errors="replace")
        if result.returncode:
            raise RuntimeError("話し手動画の除外処理に失敗しました。" + result.stderr.strip())
        archive.write(video, name, compress_type=ZIP_STORED)


def write_table(archive, name, path, keep, omit=(), *, keep_excluded=False):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not rows.fieldnames:
            raise ValueError(f"解析表が空です。{path.name}")
        fields = [key for key in rows.fieldnames if key not in omit]
        if keep_excluded and "excluded" not in fields:
            fields.append("excluded")
        with archive.open(name, "w", force_zip64=True) as stream, io.TextIOWrapper(
                stream, encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                included = keep(row)
                if keep_excluded:
                    row["excluded"] = int(not included)
                if included or keep_excluded:
                    writer.writerow(row)


def session_metadata(state: dict) -> dict:
    return {
        "id": state["id"], "status": state["status"], "phase": state["phase"],
        "excluded": state["excluded"], "review_exclusions": state["review_exclusions"],
        "video_timing": state["video_timing"],
        "stages": [{key: stage[key] for key in ("stage_id", "role", "status", "version", "device")}
                   for stage in state["stages"]],
    }


def export_session(archive: ZipFile, state: dict) -> dict:
    first_entry = len(archive.filelist)
    root = session.session_dir(state["name"])
    prefix = state["id"] + "/"
    stems = {v["role"]: Path(v["original_name"]).stem for v in state["videos"]}
    cuts = state["review_exclusions"]

    def allowed(start, end):
        return all(end <= x["start_ms"] or start >= x["end_ms"] for x in cuts)

    def frame_allowed(row):
        start = float(row["timestamp_ms"])
        return allowed(start, int(row["frame"]) * 1000 / FPS)

    def segment_allowed(row):
        start, end = float(row["start_ms"]), float(row["end_ms"])
        return allowed(start, max(start + 0.001, end))

    for folder, tables in FRAME_TABLES.items():
        stem = stems[folder.split("/")[0]]
        for table in tables:
            path = root / folder / f"{stem}-{table}.csv"
            name = prefix + folder + "/" + table + ".csv"
            if cuts:
                write_table(archive, name, path, frame_allowed)
            else:
                archive.write(path, name)

    speaker = stems["speaker"]
    rate, sample_count = write_audio(archive, prefix + "speaker/audio.wav",
                                     root / "speaker/audio" / (speaker + ".wav"), cuts)
    speaker_name = next(v["original_name"] for v in state["videos"] if v["role"] == "speaker")
    write_speaker_video(archive, prefix, fps_output_path(speaker_name, root / "speaker/video"), cuts)
    for folder, table in [("audio", "speech"), ("transcript", "words")]:
        path = root / "speaker" / folder / f"{speaker}-{table}.csv"
        write_table(archive, prefix + f"speaker/{table}.csv", path, segment_allowed, keep_excluded=True)

    parts = []

    def collect_transcript(row):
        parts.append(row["text"])
        return segment_allowed(row)

    transcript = root / "speaker/transcript" / f"{speaker}-transcript.csv"
    write_table(archive, prefix + "speaker/transcript.csv", transcript, collect_transcript, keep_excluded=True)
    archive.writestr(prefix + "speaker/transcript.txt", continuous_transcript(parts))

    listener = stems["listener"]
    clips = {}
    media = {}

    def keep_clip(row):
        # end_ms in clips.csv is the last frame's start, not its exclusive end.
        if not allowed(float(row["start_ms"]), int(row["end_frame"]) * 1000 / FPS):
            return False
        clips[row["clip_id"]] = row
        return True

    background = root / "listener/background"

    def keep_background(row):
        clip_id = row["clip_id"]
        if clip_id not in clips:
            return False
        if row["background_path"]:
            path = (background / row["background_path"]).resolve()
            if not path.is_relative_to(background.resolve()) or path.suffix.lower() != ".mp4" or not clip_id.isalnum():
                raise ValueError("背景動画のパスが不正です")
            row["background_path"] = f"background/{clip_id}.mp4"
            media[clip_id] = (path, row["background_path"])
        return True

    write_table(archive, prefix + "listener/clips.csv", root / "listener/clips" / f"{listener}-clips.csv",
                keep_clip, omit=("clip_path", "face_images"))
    write_table(archive, prefix + "listener/background.csv", background / f"{listener}-background.csv", keep_background)
    samples = []
    for clip_id, (path, name) in media.items():
        archive.write(path, prefix + "listener/" + name, compress_type=ZIP_STORED)
        clip = clips[clip_id]
        first, last = int(clip["start_frame"]), int(clip["end_frame"])
        # Frame numbers are one-based and inclusive. WAV slices are zero-based and half-open.
        samples.append(json.dumps({
            "clip_id": clip_id, "video": "listener/" + name, "audio": "speaker/audio.wav",
            "speaker_video": "speaker/video/30fps.mp4", "transcript": "speaker/transcript.txt",
            "start_frame": first, "end_frame": last, "random_negative": int(clip["random_negative"]),
            "audio_start_sample": min(sample_count, round((first - 1) * rate / FPS)),
            "audio_end_sample": min(sample_count, round(last * rate / FPS)),
        }) + "\n")
    archive.writestr(prefix + "samples.jsonl", "".join(samples))

    done = {s["stage_id"] for s in state["stages"] if s["status"] == "done"}
    if "actions" in done:
        actions = json.loads((root / "listener/actions/actions.json").read_text(encoding="utf-8"))
        actions.pop("video", None)
        for group in ("actions", "actions_extra"):
            actions[group] = [item for item in actions[group] if item["clip_id"] in clips]
            for item in actions[group]:
                item.pop("video_path", None)
        archive.writestr(prefix + "listener/actions.json", json.dumps(actions, ensure_ascii=False))
    if "labels" in done:
        def keep_label(row):
            if row["clip_id"] not in clips:
                return False
            return not row["utterance_start_ms"] or allowed(float(row["utterance_start_ms"]),
                                                           float(row["utterance_end_ms"]))
        write_table(archive, prefix + "labels.csv", root / "common/labels/labels.csv", keep_label)

    return {
        **session_metadata(state), "audio_sample_rate_hz": rate,
        "participants": {v["role"]: v["participant_id"] for v in state["videos"]},
        "clip_count": len(clips), "background_count": len(media),
        "ai_tables": sorted(done & session.AI_STAGES),
        "files": [entry.filename[len(prefix):] for entry in archive.filelist[first_entry:]],
    }


def create_dataset() -> dict:
    if not EXPORT_LOCK.acquire(blocking=False):
        raise ValueError("データセットを作成中です")
    try:
        snapshot = [s for sid in session.list_session_ids() if (s := session.get_session_status(sid))]
        states = [s for s in snapshot if eligible(s)]
        excluded = [s for s in snapshot if s["excluded"]]
        if not states:
            raise ValueError("全体確認済みのセッションがありません")
        filename = datetime.now().strftime("training-%Y%m%d-%H%M%S-%f.zip")
        output = session.AUDYSIS_DIR / "Datasets" / filename
        with write_output(output) as temp:
            with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
                rows = [export_session(archive, state) for state in states]
                manifest = {"version": 3, "fps": FPS, "time_unit": "ms", "sessions": rows,
                            "excluded_sessions": [session_metadata(s) for s in excluded]}
                archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            if any(session.get_session_status(s["id"]) != s for s in states + excluded):
                raise ValueError("作成中にセッションが変更されました。再度実行してください")
        return {"path": str(output), "sessions": len(rows), "backgrounds": sum(r["background_count"] for r in rows)}
    finally:
        EXPORT_LOCK.release()
