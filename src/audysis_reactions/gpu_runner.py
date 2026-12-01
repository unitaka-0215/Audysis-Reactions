import gc
import json
import sys
import traceback
from audysis_reactions.gpu_tasks import GPU_TASKS
from audysis_reactions.session import run_stage, update_clip_progress

#メモリ解放
def release_gpu_memory():
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()

#GPU処理の実行
def run_gpu_stage(stage_id: str, targets: list[dict]):
    task = GPU_TASKS[stage_id]
    if task is None:
        raise ValueError(stage_id + "の処理がありません")

    model = task.load_model()
    try:
        for target in targets:
            key = (target["session_id"], stage_id, target["role"])
            def progress(done: int, total: int, key = key):
                update_clip_progress(*key, done, total)
            try:
                run_stage(*key, lambda: task.run(model, target, progress), task.output_path(target), force = True)
            except Exception:
                traceback.print_exc()
    finally:
        task.unload(model)
        del model
        release_gpu_memory()


#起動を工程ごとに分割
if __name__ == "__main__":
    run_gpu_stage(sys.argv[1], json.load(sys.stdin))
