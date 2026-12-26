from collections.abc import Callable
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import NamedTuple

ClipProgress = Callable[[int, int], None]

#GPU工程の処理
class GpuTask(NamedTuple):
    load_model: Callable[[], dict | None]
    run: Callable[[dict | None, dict, ClipProgress], None]
    output_path: Callable[[dict], Path]


#工程ごとのモジュールと実行関数
TASK_FUNCTIONS = {
    "gaze": ("listener_gaze", "run_listener_gaze"),
    "motion": ("motion", "run_motion_table"),
    "background": ("background", "run_background"),
    "clips": ("clips", "run_clips"),
    "actions": ("actions", "run_actions"),
    "labels": ("labels", "run_labels"),
}

#工程の読み込み
def load_task(stage_id: str) -> GpuTask:
    module_name, run_name = TASK_FUNCTIONS[stage_id]
    module = import_module("audysis_reactions." + module_name)
    return GpuTask(module.load_models, getattr(module, run_name), module.output_path)

GPU_TASKS: dict[str, Callable[[], GpuTask]] = {
    stage_id: partial(load_task, stage_id) for stage_id in TASK_FUNCTIONS
}
