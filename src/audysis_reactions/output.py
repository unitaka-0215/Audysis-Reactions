from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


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
