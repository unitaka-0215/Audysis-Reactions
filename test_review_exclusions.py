import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from audysis_reactions import session


class ReviewExclusionsTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.multiple(session, AUDYSIS_DIR=root, DB_PATH=root / "test.db",
                                         SESSIONS_DIR=root / "Session"))
        session.init_db()
        with session.open_db() as db:
            self.sid, name = session.create_session(db, "sample")
            self.output = session.session_dir(name) / "session.json"
            for role, duration in [("speaker", 10), ("listener", 9)]:
                db["videos"].insert(dict(id=role, session_id=self.sid, role=role, original_name=role + ".mp4",
                                         sha256=role, duration_sec=duration, status="done", step="done",
                                         updated_at=session.now()))

    def test_save_and_remove(self):
        self.assertEqual(session.get_session_status(self.sid)["review_exclusions"], [])
        for start, end in [(1000, 3000), (0, 2000), (0, 2000)]:
            result = session.update_review_exclusions(self.sid, start, end)
        self.assertEqual(result, [{"start_ms": 0, "end_ms": 2000}, {"start_ms": 1000, "end_ms": 3000}])
        self.assertEqual(json.loads(self.output.read_text(encoding="utf-8"))["review_exclusions"], result)
        self.assertEqual(session.get_session_status(self.sid)["review_exclusions"], result)
        self.assertEqual(session.update_review_exclusions(self.sid, 0, 2000, remove=True), result[1:])

    def test_timing(self):
        timing = session.get_session_status(self.sid)["video_timing"]
        self.assertEqual(timing["duration_delta_ms"], -1000)
        self.assertEqual(timing["anchors"], [])
        session.update_video_timing(self.sid, 9500, 8900)
        for _ in range(2):
            session.update_video_timing(self.sid, 500, 610)
        for times in [(-1, 1), (100, 9001), (400, 800), (500, 601)]:
            with self.assertRaises(ValueError):
                session.update_video_timing(self.sid, *times)
        for ms in [1100, 1050, 850]:
            timing = session.update_video_timing(self.sid, 1000, ms, playback=True)
        self.assertEqual([a["delta_ms"] for a in timing["anchors"]], [110, -600])
        self.assertEqual(timing["playback_extremes"]["positive"]["delta_ms"], 100)
        self.assertEqual(timing["playback_extremes"]["negative"]["delta_ms"], -150)
        self.assertEqual(json.loads(self.output.read_text(encoding="utf-8"))["video_timing"], timing)
        session.update_video_timing(self.sid, 500, 610, remove=True)
        self.assertEqual(session.get_session_status(self.sid)["video_timing"]["anchors"], timing["anchors"][1:])

    def test_outside_common_range(self):
        for start, end in [(0, 9001), (20, 20), (-1, 1), (100, 90)]:
            with self.assertRaises(ValueError):
                session.update_review_exclusions(self.sid, start, end)
        self.assertEqual(session.get_session_status(self.sid)["review_exclusions"], [])
