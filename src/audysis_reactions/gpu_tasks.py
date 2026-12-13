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


def motion_task() -> GpuTask:
    from audysis_reactions import motion
    return GpuTask(motion.load_models, motion.run_motion_table, motion.output_path, motion.unload_models)


def background_task() -> GpuTask:
    from audysis_reactions import background
    return GpuTask(background.load_models, background.run_background, background.output_path, background.unload_models)


def clips_task() -> GpuTask:
    from audysis_reactions import clips
    return GpuTask(clips.load_models, clips.run_clips, clips.output_path, clips.unload_models)


def actions_task() -> GpuTask:
    from audysis_reactions import actions
    return GpuTask(actions.load_models, actions.run_actions, actions.output_path, actions.unload_models)


def labels_task() -> GpuTask:
    from audysis_reactions import labels
    return GpuTask(labels.load_models, labels.run_labels, labels.output_path, labels.unload_models)

GPU_TASKS: dict[str, GpuTask | None] = {
    "gaze": gaze_task(),
    "motion": motion_task(),
    "background": background_task(),
    "clips": clips_task(),
    "actions": actions_task(),
    "labels": labels_task(),
}
