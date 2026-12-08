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


#工程ごとの処理を実行する
def gaze_task() -> GpuTask:
    from audysis_reactions import listener_gaze
    return GpuTask(listener_gaze.load_models, listener_gaze.run_listener_gaze,
                   listener_gaze.output_path, listener_gaze.unload_models)


GPU_TASKS: dict[str, GpuTask | None] = {
    "gaze": gaze_task(),
    "background": None,
    "actions": None,
    "labels": None,
}
