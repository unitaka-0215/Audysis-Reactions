import io
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from audysis_reactions import speaker_stream as speaker


class SpeakerStreamTests(unittest.TestCase):
    def test_variable_rate_matches_previous_sampling_rule(self):
        # Repeated and out-of-order timestamps must not change the last usable image.
        for timestamps in ([], [5], [10, 10, 9, 25, 29, 110, 210],
                           [1000 + i * 1000 / 60 for i in range(300)],
                           [i * 1000 / 24 for i in range(200)]):
            frames = list(enumerate(timestamps, 1))
            actual = list(speaker.sampled_frames(frames))
            expected = []
            last = None
            for index, ms in frames:
                if last and ms <= last[1]:
                    continue
                while last and timestamps[0] + len(expected) * 1000 / 30 < ms:
                    expected.append(last)
                last = index, ms
            while last and timestamps[0] + len(expected) * 1000 / 30 <= last[1]:
                expected.append(last)
            self.assertEqual([(s.index, s.source_ms) for s in actual for _ in range(s.count)], expected)
            tick = 0
            for source in actual:
                self.assertEqual(source.image, source.index)
                self.assertEqual(source.detection_ms, round(timestamps[0] + tick * 1000 / 30))
                tick += source.count

    def test_parallel_detectors_use_ordered_immutable_images(self):
        frames = [(np.full((8, 8, 3), (i, 0, i+1), dtype=np.uint8), ms)
                  for i, ms in enumerate([0, 10, 40, 150, 200])]
        calls = [[], [], []]

        def detect(index, image, ts):
            if index == 0:
                time.sleep(0.005)
            calls[index].append((ts, image.numpy_view()[0, 0].tolist()))

        face = SimpleNamespace(detect_for_video=lambda image, ts: detect(0, image, ts))
        def body(image, model, ts, width, height):
            detect(model, image, ts)

        with patch.object(speaker, "detect_pose", body), patch.object(speaker, "detect_hands", body):
            for source, *jobs in speaker.detect_frames(frames, face, 1, 2):
                for job in jobs:
                    job.result(timeout=2)
        expected = [(s.detection_ms, s.image[0, 0, ::-1].tolist()) for s in speaker.sampled_frames(frames)]
        self.assertEqual(calls, [expected] * 3)

    def test_raw_video_byte_order_and_repeated_frames(self):
        pipe = io.BytesIO()
        writer = speaker.AlignedVideoWriter(None, None)
        writer.process = SimpleNamespace(stdin=pipe)
        frame = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        writer.write(frame, 2)
        writer.write(frame[:, ::-1], 1)
        self.assertEqual(pipe.getvalue(), frame.tobytes() * 2 + frame[:, ::-1].tobytes())
