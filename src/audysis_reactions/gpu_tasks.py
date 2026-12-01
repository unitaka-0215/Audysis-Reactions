from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

ClipProgress = Callable[[int, int], None]

#GPU工程の処理
class GpuTask(NamedTuple):
    load_model: Callable[[], object]
    run: Callable[[object, dict, ClipProgress], None]
    output_path: Callable[[dict], Path]
    unload: Callable[[object], None]


#工程ごとの処理
GPU_TASKS: dict[str, GpuTask | None] = {
    "transcript": None,
    "gaze": None,
    "background": None,
    "actions": None,
    "labels": None,
}
