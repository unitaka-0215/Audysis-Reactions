import ctypes
import gc
import json
import os
import sys
import threading
import time
import traceback
from audysis_reactions.gpu_tasks import GPU_TASKS
from audysis_reactions.session import run_stage, update_clip_progress, AI_STAGES

SYNCHRONIZE = 0x00100000
INFINITE = 0xFFFFFFFF

GPU_MEMORY_FRACTION = 0.85

#読み込み済みのデータを返す
def loaded_torch():
    torch = sys.modules.get("torch")
    return torch if torch is not None and torch.cuda.is_available() else None

#メモリ解放
def release_gpu_memory():
    gc.collect()
    if torch := loaded_torch():
        torch.cuda.empty_cache()

ATTENTION_NAME = "sdpa_repeat_kv"


def generate_tokens(model, inputs, max_new_tokens: int, stage: str, **generation_options):
    import torch
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens = max_new_tokens, do_sample = False,
                                **generation_options)
    length = inputs["input_ids"].shape[1]
    tokens = output[:, length:].cpu()
    elapsed = time.perf_counter() - start
    print(f"{stage}: batch={len(tokens)} input_width={length} output_width={tokens.shape[1]} "
          f"generate={elapsed:.2f}s", flush = True)
    return tokens

#メモリ効率化用の拡張
class ExpandedKV:
    num_key_value_groups = 1

    def __init__(self, module):
        self.is_causal = getattr(module, "is_causal", True)

def register_attention() -> str:
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward, repeat_kv
    from transformers.masking_utils import sdpa_mask

    def attention(module, query, key, value, attention_mask, **kwargs):
        groups = getattr(module, "num_key_value_groups", 1)
        if groups > 1 and query.shape[2] > 1:
            key, value, module = repeat_kv(key, groups), repeat_kv(value, groups), ExpandedKV(module)
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)

    AttentionInterface.register(ATTENTION_NAME, attention)
    AttentionMaskInterface.register(ATTENTION_NAME, sdpa_mask)
    return ATTENTION_NAME

#4bitモデルの読み込み
def load_4bit_model(model_class, path: str, device: str):
    import torch
    from transformers import BitsAndBytesConfig
    quantization = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4",
                                      bnb_4bit_compute_dtype = torch.bfloat16)
    model = model_class.from_pretrained(
        path, dtype = torch.bfloat16, quantization_config = quantization, device_map = device,
        use_kernels = False, attn_implementation = register_attention())
    return model.eval()

#残トークン数
def remaining_tokens(model, inputs) -> int:
    return model.config.text_config.max_position_embeddings - inputs["input_ids"].shape[1]

#共有メモリの制限
def limit_gpu_memory():
    if torch := loaded_torch():
        torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)


#GPU処理の実行
def run_gpu_stage(stage_id: str, targets: list[dict]):
    task_factory = GPU_TASKS.get(stage_id)
    if task_factory is None:
        raise ValueError(stage_id + "の処理がありません")
    task = task_factory()
    limit_gpu_memory()

    model = None
    try:
        for target in targets:
            key = (target["session_id"], stage_id, target["role"])
            def progress(done: int, total: int, key = key):
                update_clip_progress(*key, done, total)
                if stage_id not in AI_STAGES and done > 0 and (torch := loaded_torch()):
                    torch.cuda.empty_cache()
            def work(target = target, progress = progress):
                nonlocal model
                if model is None:
                    model = task.load_model()
                task.run(model, target, progress)
            try:
                run_stage(*key, work, task.output_path(target), force = True)
            except Exception:
                traceback.print_exc()
    finally:
        if model is not None:
            model.clear()
        model = None
        release_gpu_memory()

#強制終了処理
def exit_when_worker_stops(worker_pid: int):
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, worker_pid)
        if handle:
            kernel32.WaitForSingleObject(handle, INFINITE)
    else:
        while os.getppid() == worker_pid:
            time.sleep(1)
    os._exit(1)


#起動を工程ごとに分割
if __name__ == "__main__":
    targets = json.load(sys.stdin)
    threading.Thread(target = exit_when_worker_stops, args = (int(sys.argv[2]),), daemon = True).start()
    run_gpu_stage(sys.argv[1], targets)
