"""Run from the repository root with .venv/Scripts/python.exe emulate_jobs.py."""
import ast
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
from audysis_reactions.output import ClipCheckpoint, write_output

BASE = "93d6c35"


def load(old, module, names, **deps):
    path = Path("src/audysis_reactions") / (module + ".py")
    source = (subprocess.check_output(["git", "show", BASE + ":" + path.as_posix()]).decode()
              if old else path.read_text(encoding="utf-8"))
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    env = dict(globals(), __file__=str(path), **deps)
    exec(compile(tree, str(path), "exec"), env)
    return SimpleNamespace(**{name: env[name] for name in names})


def supervise(old, interrupt):
    api, worker, replacement = Mock(), Mock(), Mock()
    api.poll.return_value = None if interrupt else 1
    worker.poll.return_value = None
    launch = Mock(side_effect=[api, worker, replacement])
    fake = SimpleNamespace(Popen=launch, TimeoutExpired=subprocess.TimeoutExpired)
    if interrupt:
        api.wait.side_effect = [subprocess.TimeoutExpired("API", 10), 0]
    # At the end of the observation window, emulate a clean console shutdown.
    clock = SimpleNamespace(sleep=Mock(side_effect=KeyboardInterrupt), monotonic=lambda: 0)
    messages = []
    log = Mock()
    log.warning.side_effect = lambda fmt, *args: messages.append(fmt % args)
    app = load(old, "dev", ["main", "stop_all"] + ([] if old else ["launch"]), subprocess=fake, time=clock,
               sys=SimpleNamespace(platform="test"),
               STOP_WAIT_SEC=10, logging=Mock(), LOG=log, print=messages.append,
               commands=lambda: {"API": ["api"], "worker": ["worker"]}, ROOT_DIR=Path.cwd())
    app.main()
    if interrupt:
        assert api.kill.called and any("強制終了" in msg for msg in messages)
        return "API killed after timeout"
    assert worker.terminate.called == old and launch.call_count == (2 if old else 3)
    return "worker terminated" if worker.terminate.called else "worker retained, API relaunched"


def emulate(old, p, cutoff):
    clips = p / "clips.csv"
    frames = p / "frames.csv"
    video = p / "dummy.mp4"
    video.touch()
    pd.DataFrame([dict(clip_id=f"c{i}", start_frame=i, end_frame=i, clip_path=video.name)
                  for i in range(89)]).to_csv(clips, index=False)
    pd.DataFrame({"frame": range(89)}).to_csv(frames, index=False)
    calls = [[], []]
    target = dict(session_name="demo", session_id="test", queue_id="same-job")

    def judge(model, clip, *args):
        calls[0].append(clip["clip_id"])
        # Distribute 60 nonempty observations across the synthetic sequence.
        i = clip["start_frame"]
        return dict(clip_id=clip["clip_id"], parts={"head": [1] if i*60//89 < (i+1)*60//89 else []})

    def classify(model, definitions, result, *args):
        if not result["parts"]["head"]:
            return []
        calls[1].append(result["clip_id"])
        return [dict(clip_id=result["clip_id"], kind="other")]

    a = load(old, "actions", ["run_actions"], target_paths=lambda t: ("demo", p),
             clips=SimpleNamespace(target_paths=lambda t: ("demo", p), output_path=lambda t: clips),
             motion=SimpleNamespace(output_path=lambda t: frames), background_videos=lambda t: {},
             judge_clip=judge, record_judged=lambda rows: None, output_path=lambda t: p/"actions.json",
             QWEN_DIR="fake", PARTS=[])
    l = load(old, "labels", ["run_labels"], load_definitions=lambda: {}, DEFINITIONS_PATH=clips,
             find_session_video=lambda *args: {"original_name": "demo"}, text_path=lambda *args: frames,
             actions=SimpleNamespace(output_path=lambda t: p/"actions.json"), label_clip=classify,
             os=SimpleNamespace(environ={}),
             label_group=lambda m,d,items,tr:[classify(m,d,x,k,tr) for x,k in items],
             LABEL_COLUMNS=["clip_id", "kind"], output_path=lambda t: p/"labels.csv")

    def progress(done, total):
        if done == cutoff:
            raise KeyboardInterrupt

    for run in (a.run_actions, l.run_labels):
        try:
            run({}, target, progress)
        except KeyboardInterrupt:
            run({}, target, lambda *args: None)
    assert not list(p.glob("*.partial.json"))
    return [len(c) for c in calls], [(p/name).read_bytes() for name in ("actions.json", "labels.csv")]


if __name__ == "__main__":
    with TemporaryDirectory(dir=".") as tmp:
        root = Path(tmp)
        baseline = None
        for old in (True, False):
            print(BASE if old else "working tree", supervise(old, False), supervise(old, True))
            for cutoff in (None, 45):
                counts, outputs = emulate(old, root, cutoff)
                if baseline is None:
                    baseline = outputs
                assert outputs == baseline
                assert counts == ([134, 90] if old and cutoff else [89, 60])
                print("  interruption after", cutoff, "VLM / LLM calls:", counts)
        print("PASS: identical final JSON and CSV for all four runs")
