import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

STOP_WAIT_SEC = 10


#APIとジョブ管理プロセス
def commands() -> dict[str, list[str]]:
    return {
        "API": [sys.executable, "-m", "uvicorn", "audysis_reactions.main:app",
                "--host", "127.0.0.1", "--port", "8000", "--reload", "--reload-dir", str(ROOT_DIR / "src")],
        "worker": [sys.executable, "-m", "audysis_reactions.worker"],
    }

#プロセスの停止
def stop_all(processes: dict[str, subprocess.Popen]):
    deadline = time.monotonic() + STOP_WAIT_SEC
    for name, process in processes.items():
        try:
            process.wait(timeout = max(deadline - time.monotonic(), 0))
        except subprocess.TimeoutExpired:
            print(name + "が止まらないため強制終了します")
            process.kill()


def main():
    processes = {}
    try:
        for name, command in commands().items():
            processes[name] = subprocess.Popen(command, cwd = ROOT_DIR)
            print(name + "を起動しました")

        #どれかが終了したら全体を止める
        while True:
            stopped = next((name for name, process in processes.items() if process.poll() is not None), None)
            if stopped:
                print(stopped + "が終了したため、すべて止めます")
                for process in processes.values():
                    if process.poll() is None:
                        process.terminate()
                break
            time.sleep(1)
    except KeyboardInterrupt:
        print("すべて止めます")
    finally:
        stop_all(processes)


if __name__ == "__main__":
    main()
