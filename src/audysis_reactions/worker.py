import json
import os
import subprocess
import sys
import threading
import time
import traceback
from audysis_reactions.checks import advance_after_cpu, advance_after_gpu
from audysis_reactions.gpu_tasks import GPU_TASKS
from audysis_reactions.pipeline import preprocess_session
from audysis_reactions.session import init_db, claim_worker, beat_worker, release_worker
from audysis_reactions.session import list_queued_sessions, finish_cpu_queue, finish_queue
from audysis_reactions.session import list_stages, find_stage_targets, is_stage_current, reset_interrupted_stages
from audysis_reactions.session import HEARTBEAT_TIMEOUT_SEC, LATE_CPU_STAGES

POLL_SEC = 1
HEARTBEAT_SEC = 3

gpu_process: subprocess.Popen | None = None


#動作の記録
def heartbeat_loop(stop: threading.Event):
    pid = os.getpid()
    while not stop.wait(HEARTBEAT_SEC):
        try:
            beat_worker(pid)
        except Exception:
            traceback.print_exc()

#"CPU・GPU工程"
def run_cpu_once() -> bool:
    sessions = [session for session in list_queued_sessions() if session["cpu_done_id"] != session["queue_id"]]
    for session in sessions:
        try:
            preprocess_session(session)
        except Exception:
            traceback.print_exc()
        advance_after_cpu(session["id"])
        finish_cpu_queue(session["id"], session["queue_id"])
    return bool(sessions)

#プロセスを分ける
def run_gpu_process(stage_id: str, targets: list[dict]):
    global gpu_process
    command = [sys.executable, "-m", "audysis_reactions.gpu_runner", stage_id]
    gpu_process = subprocess.Popen(command, stdin = subprocess.PIPE, text = True, encoding = "utf-8")
    gpu_process.communicate(json.dumps(targets))
    exit_code = gpu_process.returncode
    gpu_process = None

    if exit_code != 0:
        print(stage_id + "のプロセスが止まりました(終了コード " + str(exit_code) + ")")
        reset_interrupted_stages([(target["session_id"], stage_id, target["role"]) for target in targets])

#処理待ちセッションの実行
def run_gpu_once(attempted: dict[tuple[str, str, str], str]) -> bool:
    sessions = list_queued_sessions()
    queue_ids = {
        session["id"]: session["queue_id"] for session in sessions
        if session["phase"] >= 1 and session["halt_reason"] is None
    }

    late_stages = [stage for stage in list_stages("cpu") if stage["id"] in LATE_CPU_STAGES]
    for stage in sorted(list_stages("gpu") + late_stages, key = lambda stage: stage["sort_order"]):
        task = GPU_TASKS.get(stage["id"])
        if task is None:
            continue
        targets = [
            target for target in find_stage_targets(stage["id"], queue_ids)
            if attempted.get((target["session_id"], stage["id"], target["role"])) != queue_ids[target["session_id"]]
            and not is_stage_current(target["session_id"], stage["id"], target["role"], task.output_path(target))
        ]
        if targets:
            for target in targets:
                attempted[(target["session_id"], stage["id"], target["role"])] = queue_ids[target["session_id"]]
            run_gpu_process(stage["id"], targets)
            return True

    for session in sessions:
        if session["cpu_done_id"] == session["queue_id"]:
            if session["id"] in queue_ids:
                advance_after_gpu(session["id"])
            finish_queue(session["id"], session["queue_id"])
    return False

#ジョブ管理ループ
def run_loop(stop: threading.Event, step):
    while not stop.is_set():
        try:
            busy = step()
        except Exception:
            traceback.print_exc()
            busy = False
        if not busy:
            stop.wait(POLL_SEC)


def main():
    init_db()
    pid = os.getpid()
    if not claim_worker(pid):
        print("別のジョブ管理プロセスが動いています(止めた直後なら" + str(HEARTBEAT_TIMEOUT_SEC) + "秒ほど待ってから再実行してください)")
        return

    reset_interrupted_stages()
    stop = threading.Event()
    attempted: dict[tuple[str, str, str], str] = {}
    loops = {
        "heartbeat": lambda: heartbeat_loop(stop),
        "cpu": lambda: run_loop(stop, run_cpu_once),
        "gpu": lambda: run_loop(stop, lambda: run_gpu_once(attempted)),
    }
    for name, loop in loops.items():
        threading.Thread(target = loop, name = name, daemon = True).start()
    print("ジョブ管理プロセスを開始しました")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("ジョブ管理プロセスを止めます")
    finally:
        stop.set()
        process = gpu_process
        if process is not None and process.poll() is None:
            process.kill()
        reset_interrupted_stages()
        release_worker(pid)


if __name__ == "__main__":
    main()
