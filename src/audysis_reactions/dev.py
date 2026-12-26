import logging
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

STOP_WAIT_SEC = 10

STOPPED_CODES = (0, 130, -2, -1073741510, 3221225786)
LOG = logging.getLogger(__name__)


#APIとジョブ管理プロセス
def commands() -> dict[str, list[str]]:
    return {
        "API": [sys.executable, "-m", "uvicorn", "audysis_reactions.main:app",
                "--host", "127.0.0.1", "--port", "8000",
                "--no-access-log"],
        "worker": [sys.executable, "-m", "audysis_reactions.worker"],
    }

#プロセスの停止
def stop_all(processes: dict[str, subprocess.Popen]):
    for name, process in processes.items():
        try:
            process.wait(timeout = STOP_WAIT_SEC)
        except subprocess.TimeoutExpired:
            LOG.warning("%s (PID %s) が%d秒以内に停止しないため強制終了します", name, process.pid, STOP_WAIT_SEC)
            if sys.platform == "win32" and process.poll() is None:
                try:
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   capture_output = True, check = True, timeout = STOP_WAIT_SEC)
                except (OSError, subprocess.SubprocessError):
                    LOG.exception("%sの子プロセスを含む停止に失敗しました", name)
            if process.poll() is None:
                process.kill()
            process.wait()
        LOG.info("%s (PID %s) 終了コード %s", name, process.pid, process.returncode)


def launch(name, command):
    process = subprocess.Popen(command, cwd = ROOT_DIR)
    LOG.info("%sを起動しました (PID %s)", name, process.pid)
    return process


def main():
    logging.basicConfig(level = logging.INFO, format = "%(asctime)s %(message)s",
                        handlers = [logging.StreamHandler(), logging.FileHandler(
                            Path.home() / "Audysis-server.log", encoding = "utf-8")])
    processes = {}
    try:
        for name, command in commands().items():
            processes[name] = launch(name, command)

        #APIの終了で実行中のジョブを巻き込まない
        retries = 0
        worker_restarted = False
        while True:
            code = processes["worker"].poll()
            if code is not None:
                if code not in STOPPED_CODES and not worker_restarted:
                    from audysis_reactions.session import HEARTBEAT_TIMEOUT_SEC
                    worker_restarted = True
                    LOG.error("workerが異常終了しました (終了コード %s)。登録の失効後に一度だけ再起動します", code)
                    time.sleep(HEARTBEAT_TIMEOUT_SEC + 1)
                    processes["worker"] = launch("worker", commands()["worker"])
                    continue
                LOG.error("workerが終了しました (終了コード %s)。APIを停止します", code)
                if processes["API"].poll() is None:
                    processes["API"].terminate()
                break
            code = processes["API"].poll()
            if code is not None and retries < 3:
                retries += 1
                LOG.warning("APIが終了しました (終了コード %s)。workerを維持して再起動します (%d/3)", code, retries)
                try:
                    processes["API"] = launch("API", commands()["API"])
                except OSError:
                    LOG.exception("APIを起動できませんでした")
            elif code is not None and retries == 3:
                LOG.error("APIの再起動を中止しました。workerは処理を継続します")
                retries += 1
            time.sleep(1)
    except KeyboardInterrupt:
        LOG.info("コンソールから割り込みを受けたため、APIとworkerを停止します")
    except Exception:
        LOG.exception("サーバー管理処理でエラーが発生しました")
        worker = processes.get("worker")
        if worker is not None and worker.poll() is None:
            LOG.warning("実行中のworker (PID %s) を維持します。終了するにはCtrl+Cを押してください", worker.pid)
            try:
                worker.wait()
            except KeyboardInterrupt:
                LOG.info("コンソールから停止要求を受けました")
                return
        raise
    finally:
        stop_all(processes)


if __name__ == "__main__":
    main()
