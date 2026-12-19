"""Run with .venv/Scripts/python.exe test_inference.py. No GPU or saved session is required."""
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import pandas as pd
import torch

from audysis_reactions import actions, dev, labels


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.clips = [(dict(clip_id=i, start_ms=0, end_ms=2000, parts={
            "head": [{"motion": "nod", "times": [{"start_ms": 100, "end_ms": 200}]}]
        }), "labels") for i in range(2)]
        self.transcript = pd.DataFrame(columns=["start_ms", "end_ms"])
        self.defs = labels.load_definitions()

    def test_batch_fallback_and_retry(self):
        models = {}
        valid = ['{"reactions":[]}']
        with patch.object(labels, "ask_models", side_effect=[
            torch.cuda.OutOfMemoryError(), ['{"reactions":[{}'], valid, valid
        ]) as ask, patch.object(torch.cuda, "empty_cache"):
            rows = labels.label_group(models, self.defs, self.clips, self.transcript)
        self.assertEqual([len(c.args[1]) for c in ask.call_args_list], [2, 1, 1, 1])
        self.assertTrue(models["single_only"])
        self.assertEqual([r[0]["clip_id"] for r in rows], [0, 1])
        self.assertEqual([r[0]["kind"] for r in rows], ["other", "other"])

    def test_only_bad_item_retried(self):
        with patch.object(labels, "ask_models", side_effect=[
            ['{"reactions":[]}', '{}'], ['{"reactions":[]}']
        ]) as ask:
            rows = labels.label_group({}, self.defs, self.clips, self.transcript)
        self.assertEqual([len(c.args[1]) for c in ask.call_args_list], [2, 1])
        self.assertEqual([r[0]["kind"] for r in rows], ["other", "other"])

    def test_invalid_after_retry(self):
        with patch.object(labels, "ask_models", return_value=['{"reactions":[{}']) as ask, patch.object(labels.traceback, "print_exc"):
            rows = labels.label_group({}, self.defs, self.clips[:1], self.transcript)
        self.assertEqual(ask.call_count, 2)
        self.assertEqual(rows[0][0]["kind"], "error")

    def test_vlm_groups_and_preserves_times(self):
        answer = {k: [] for k in actions.PARTS}
        answer["head"] = [{"motion":"nod", "times":[[0.1,0.3]]}, {"motion":"nod", "times":[[0.6,0.9]]}]
        result = actions.to_parts(answer, 1000, 1000)
        self.assertEqual(len(result["head"]), 1)
        self.assertEqual(result["head"][0]["times"], [{"start_ms":1100,"end_ms":1300},{"start_ms":1600,"end_ms":1900}])
        with self.assertRaises(ValueError):
            actions.to_parts({"head":[]}, 0, 1000)
        with self.assertRaises(ValueError):
            actions.parse_answer('{"reactions":[{"label":"nod"}')

    def test_shutdown(self):
        self.assertNotIn("--reload", dev.commands()["API"])
        api, worker = Mock(), Mock()
        api.poll.return_value = None
        api.wait.side_effect = [dev.subprocess.TimeoutExpired("api", 10), 0]
        with patch.object(dev, "sys", SimpleNamespace(platform="win32")), patch.object(dev.subprocess, "run") as kill:
            dev.stop_all({"API":api, "worker":worker})
        self.assertIn("/T", kill.call_args.args[0])
        worker.wait.assert_called_once_with(timeout=dev.STOP_WAIT_SEC)

    def test_supervisor_error_preserves_worker(self):
        api, worker = Mock(), Mock()
        api.poll.return_value = worker.poll.return_value = None
        with patch.object(dev, "logging"), patch.object(dev, "LOG"), \
                patch.object(dev, "launch", side_effect=[api, worker]), \
                patch.object(dev.time, "sleep", side_effect=RuntimeError), \
                patch.object(dev, "stop_all") as stop:
            with self.assertRaises(RuntimeError):
                dev.main()
        worker.wait.assert_called_once_with()
        worker.terminate.assert_not_called()
        stop.assert_called_once()

    def test_vlm_retry(self):
        import json
        clip = dict(clip_id="a", start_frame=0, end_frame=0, start_ms=0, end_ms=33, random_negative=0)
        with patch.object(actions, "read_frames", return_value=[None]), \
                patch.object(actions, "build_messages", return_value=[{"content":[]}]), \
                patch.object(actions, "ask_model", side_effect=["{}", json.dumps({k:[] for k in actions.PARTS})]) as ask:
            result = actions.judge_clip({}, clip, actions.Path("sample.mp4"), pd.DataFrame({"timestamp_ms":[0]}), "clip")
        self.assertEqual(ask.call_count, 2)
        self.assertNotIn("error", result)


if __name__ == "__main__":
    unittest.main()
