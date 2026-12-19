import json
import os
import subprocess
import sys
import threading
import time
import traceback
from audysis_reactions.checks import advance_after_cpu, advance_after_gpu
from audysis_reactions.gpu_tasks import GPU_TASKS
from audysis_reactions.pipeline import prepare_session, preprocess_session
from audysis_reactions.session import init_db, claim_worker, beat_worker, release_worker
from audysis_reactions.session import list_queued_sessions, finish_cpu_queue, finish_queue
from audysis_reactions.session import list_stages, find_stage_targets, is_stage_current, reset_interrupted_stages
from audysis_reactions.session import HEARTBEAT_TIMEOUT_SEC, LATE_CPU_STAGES, GPU_LOCK, AI_STAGES

POLL_SEC = 1
HEARTBEAT_SEC = 3

gpu_process: subprocess.Popen | None = None
gpu_queue_ids: dict[str, str] = {}

prepared_ids: dict[str, str] = {}


def queued_ids() -> dict[str, str]:
    return {session["id"]: session["queue_id"] for session in list_queued_sessions()}

#GPU処理の停止
def kill_process_tree(process: subprocess.Popen):
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output = True)
    else:
        process.kill()

def stop_cancelled_gpu():
    process = gpu_process
    if process is None or process.poll() is not None:
        return
    current = queued_ids()
    if all(current.get(session_id) != queue_id for session_id, queue_id in gpu_queue_ids.items()):
        print("処理待ちから外れたため、GPU処理を止めます")
        kill_process_tree(process)

#動作の記録
def heartbeat_loop(stop: threading.Event):
    pid = os.getpid()
    while not stop.wait(HEARTBEAT_SEC):
        try:
            beat_worker(pid)
            stop_cancelled_gpu()
        except Exception:
            traceback.print_exc()

#"CPU・GPU工程"
def run_cpu_once() -> bool:
    sessions = [session for session in list_queued_sessions() if session["cpu_done_id"] != session["queue_id"]]
    for session in sessions:
        try:
            roles = prepare_session(session)
            prepared_ids[session["id"]] = session["queue_id"]
            preprocess_session(session, roles)
        except Exception:
            traceback.print_exc()
        if queued_ids().get(session["id"]) != session["queue_id"]:
            continue
        advance_after_cpu(session["id"])
        finish_cpu_queue(session["id"], session["queue_id"])
    return bool(sessions)

#プロセスを分ける
def run_gpu_process(stage_id: str, targets: list[dict], queue_ids: dict[str, str]):
    global gpu_process, gpu_queue_ids
    gpu_queue_ids = {target["session_id"]: queue_ids[target["session_id"]] for target in targets}
    command = [sys.executable, "-m", "audysis_reactions.gpu_runner", stage_id, str(os.getpid())]
    gpu_process = subprocess.Popen(command, stdin = subprocess.PIPE, text = True, encoding = "utf-8")
    gpu_process.communicate(json.dumps([dict(t, queue_id = t.get("checkpoint_id") or queue_ids[t["session_id"]]) for t in targets]))
    exit_code = gpu_process.returncode
    gpu_process = None

    if exit_code != 0:
        print(stage_id + "のプロセスが止まりました(終了コード " + str(exit_code) + ")")
        reset_interrupted_stages([(target["session_id"], stage_id, target["role"]) for target in targets])
    return exit_code


def run_with_recovery(stage_id, targets, queue_ids, task):
    code = run_gpu_process(stage_id, targets, queue_ids)
    if stage_id not in ("actions", "labels") or code in (0, 130, -2, -1073741510, 3221225786):
        return
    # 停止・再投入されたジョブや、すでに完了したセッションを再実行しない
    current = queued_ids()
    eligible = {t["session_id"] for t in targets
                if current.get(t["session_id"]) == queue_ids[t["session_id"]]}
    pending = [t for t in find_stage_targets(stage_id, eligible)
               if t["status"] in ("waiting", "ready")
               and not is_stage_current(t["session_id"], stage_id, t["role"], task.output_path(t))]
    if pending:
        print(stage_id + "を途中保存から一度だけ再開します", flush = True)
        run_gpu_process(stage_id, pending, queue_ids)

#処理待ちセッションの実行
def run_gpu_once(attempted: dict[tuple[str, str, str], str]) -> bool:
    sessions = list_queued_sessions()
    queue_ids = {
        session["id"]: session["queue_id"] for session in sessions
        if session["halt_reason"] is None
        and (session["phase"] >= 1 or prepared_ids.get(session["id"]) == session["queue_id"])
    }

    late_stages = [stage for stage in list_stages("cpu") if stage["id"] in LATE_CPU_STAGES]
    enabled = {s["id"] for s in sessions if s["ai_enabled"]}
    for key in list(attempted):
        if key[1] in AI_STAGES and key[0] not in enabled:
            del attempted[key]
    for stage in sorted(list_stages("gpu") + late_stages, key = lambda stage: stage["sort_order"]):
        eligible = queue_ids.keys() & enabled if stage["id"] in AI_STAGES else queue_ids.keys()
        if not eligible:
            continue
        task_factory = GPU_TASKS.get(stage["id"])
        if task_factory is None:
            continue
        task = task_factory()
        targets = [
            target for target in find_stage_targets(stage["id"], eligible)
            if attempted.get((target["session_id"], stage["id"], target["role"])) != queue_ids[target["session_id"]]
            and not is_stage_current(target["session_id"], stage["id"], target["role"], task.output_path(target))
        ]
        if targets:
            for target in targets:
                attempted[(target["session_id"], stage["id"], target["role"])] = queue_ids[target["session_id"]]
            with GPU_LOCK:
                run_with_recovery(stage["id"], targets, queue_ids, task)
            return True

    for session in sessions:
        if session["cpu_done_id"] == session["queue_id"]:
            if session["id"] in queue_ids:
                advance_after_gpu(session["id"])
            finish_queue(session["id"], session["queue_id"],
                         session["ai_enabled"] if session["id"] in queue_ids else None)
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
            kill_process_tree(process)
        reset_interrupted_stages()
        release_worker(pid)


if __name__ == "__main__":
    main()
