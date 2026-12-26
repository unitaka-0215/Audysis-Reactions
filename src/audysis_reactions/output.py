import hashlib
import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

#出力動画fps
FPS = 30

#動画の使う範囲
Trim = tuple[int, int | None]
NO_TRIM: Trim = (0, None)

def trim_args(trim: Trim) -> list[str]:
    start_ms, duration_ms = trim
    args = ["-ss", f"{start_ms / 1000:.3f}"] if start_ms else []
    return args + (["-t", f"{duration_ms / 1000:.3f}"] if duration_ms is not None else [])

def audio_args(trim: Trim) -> list[str]:
    return ["-c:a", "copy"] if trim == NO_TRIM else ["-c:a", "aac", "-b:a", "192k"]


#動画名から出力先を決める
def output_path_for(suffix: str) -> Callable[[str | Path, Path], Path]:
    return lambda video_name, output_dir: output_dir / (Path(video_name).stem + suffix)

fps_output_path = output_path_for("-30fps.mp4")
transcript_output_path = output_path_for("-transcript.csv")

def continuous_transcript(parts: Iterable[str | None]) -> str:
    result = []
    for part in parts:
        if part is None:
            continue
        text = "".join(line.strip() for line in part.splitlines())
        if not text:
            continue
        if result:
            left, right = result[-1][-1], text[0]
            if left.isascii() and left.isalpha() and right.isascii() and right.isalpha():
                result.append(" ")
        result.append(text)
    return "".join(result)


#一時的なファイルに書き込む
@contextmanager
def write_output(path: Path) -> Iterator[Path]:
    path.parent.mkdir(parents = True, exist_ok = True)
    temp_path = path.with_name(path.stem + ".tmp" + path.suffix)
    try:
        yield temp_path
    except BaseException:
        temp_path.unlink(missing_ok = True)
        raise
    temp_path.replace(path)

#表をCSV保存する
def save_csv(df, path: Path):
    with write_output(path) as temp_path:
        df.to_csv(temp_path, index = False)


class ClipCheckpoint:
    """同じジョブで入力が変わっていない場合だけ、完了済みのクリップを再利用する。"""
    def __init__(self, output: Path, target: dict, sources: list[Path]):
        self.path = output.with_suffix(".partial.json")
        self.key = [target.get("queue_id"), *[hashlib.sha256(p.read_bytes()).hexdigest() for p in sources]]
        self.items = {}
        if self.key[0] and self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding = "utf-8"))
                if isinstance(data, dict) and data.get("key") == self.key and isinstance(data.get("items"), dict):
                    self.items = data["items"]
            except (ValueError, OSError):
                pass

    def save(self, key: str, value):
        self.items[key] = value
        with write_output(self.path) as temp:
            temp.write_text(json.dumps({"key": self.key, "items": self.items}, ensure_ascii = False), encoding = "utf-8")

    def finish(self):
        self.path.unlink(missing_ok = True)
