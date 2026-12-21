import hashlib
import json
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path


def fps_output_path(path: str | Path, output_dir: Path) -> Path:
    return output_dir / (Path(path).stem + "-30fps.mp4")


def transcript_output_path(video_name: str, output_dir: Path) -> Path:
    return output_dir / (Path(video_name).stem + "-transcript.csv")


def continuous_transcript(parts: Iterable[str | None]) -> str:
    """Join Japanese recognition segments. None marks omitted speech."""
    result = []
    omitted = False
    for part in parts:
        if part is None:
            omitted = True
            continue
        text = "".join(line.strip() for line in part.splitlines())
        if not text:
            continue
        if result:
            left, right = result[-1][-1], text[0]
            if omitted:
                result.append("\n")
            elif left.isascii() and left.isalpha() and right.isascii() and right.isalpha():
                result.append(" ")
        result.append(text)
        omitted = False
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
