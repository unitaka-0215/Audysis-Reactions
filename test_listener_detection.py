import unittest
from contextlib import closing
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from audysis_reactions import body, video


class ListenerDetectionTests(unittest.TestCase):
    def test_lookahead_preserves_pixels_order_and_timestamps(self):
        buffers = []
        original = video.cv2.cvtColor
        release = Event()
        seen = [[], [], []]

        def convert(frame, code, dst):
            rgb = original(frame, code, dst=dst)
            buffers.append(rgb)
            if len(buffers) == 2:
                release.set()
            return rgb

        def detect(detector, image, timestamp, *size):
            # Read the first image only after the second conversion reused the buffer.
            if not release.wait(timeout=3):
                raise AssertionError("Missing lookahead")
            result = timestamp, image.numpy_view()[0, 0].tolist()
            seen[detector].append(result)
            return result

        frames = [(np.full((6, 8, 3), (i, 0, 10+i), dtype=np.uint8), i) for i in range(5)]
        face = SimpleNamespace(detect_for_video=lambda image, ts: detect(0, image, ts))
        def body_detect(image, detector, ts, width, height):
            self.assertEqual((width, height), (8, 6))
            return detect(detector, image, ts)

        expected = [(i * 1000 // 30, [10+i, 0, i]) for i in range(5)]
        with patch.object(video.cv2, "cvtColor", convert), patch.object(body, "detect_pose", body_detect), \
                patch.object(body, "detect_hands", body_detect):
            results = []
            for index, ts, w, h, *jobs in video.listener_detections(frames, 30, face, 1, 2):
                self.assertEqual(len(buffers), min(index+1, len(frames)))
                self.assertEqual([job.result(timeout=3) for job in jobs], [expected[index-1]] * 3)
                results.append((index, ts, w, h))
        self.assertEqual(results, [(i+1, ts, 8, 6) for i, (ts, _) in enumerate(expected)])
        self.assertEqual(seen, [expected] * 3)
        self.assertTrue(all(buffer is buffers[0] for buffer in buffers))

    def test_empty_and_single_frame(self):
        face = SimpleNamespace(detect_for_video=lambda image, ts: ts)
        self.assertEqual(list(video.listener_detections([], 30, face, None, None)), [])
        one = [(np.zeros((4, 4, 3), dtype=np.uint8), 0)]
        with patch.object(body, "detect_pose", return_value=None), patch.object(body, "detect_hands", return_value=([], [])):
            result, = video.listener_detections(one, 30, face, None, None)
        self.assertEqual(result[:4], (1, 0, 4, 4))
        self.assertEqual([job.result() for job in result[4:]], [0, None, ([], [])])

    def test_detector_exception_stops_prefetch(self):
        def fail(image, ts):
            raise ValueError("face detection failed")

        frames = [(np.zeros((4, 4, 3), dtype=np.uint8), 0)] * 10
        face = SimpleNamespace(detect_for_video=fail)
        with patch.object(body, "detect_pose") as pose, patch.object(body, "detect_hands") as hands:
            with self.assertRaisesRegex(ValueError, "face detection failed"):
                with closing(video.listener_detections(frames, 30, face, None, None)) as detections:
                    next(detections)[4].result()
        self.assertEqual((pose.call_count, hands.call_count), (2, 2))
