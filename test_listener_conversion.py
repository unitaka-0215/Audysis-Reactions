import sys
import tempfile
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from unittest.mock import patch

from audysis_reactions import pipeline, session, video


class ListenerConversionTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.folder / "listener-30fps.mp4"
        self.enterContext(patch.multiple(video, CONVERSION_POLL_SEC=0.05, CONVERSION_STALL_SEC=0.6))

    def test_stall_after_writing(self):
        script = "import sys,time; open(sys.argv[1],'wb').write(b'partial'); time.sleep(10)"
        with self.assertRaisesRegex(TimeoutError, "7バイト"):
            video.run_conversion([sys.executable, "-c", script, str(self.output)], self.output)

    def test_progress_extends_deadline(self):
        script = ("import sys,time\nwith open(sys.argv[1],'wb',buffering=0) as f:\n"
                  " for _ in range(6): f.write(b'x'); time.sleep(.16)")
        video.run_conversion([sys.executable, "-c", script, str(self.output)], self.output)
        self.assertEqual(self.output.read_bytes(), b"xxxxxx")

    def test_retry_cleans_temp_and_preserves_completed_file(self):
        self.output.write_bytes(b"previous")
        def hang(command, path, check_active):
            self.assertIn("-nostdin", command)
            self.assertFalse(path.exists())
            path.write_bytes(b"partial")
            raise TimeoutError("stall")

        with patch.object(video, "run_conversion", side_effect=hang) as run, self.assertLogs(level="WARNING"):
            with self.assertRaises(TimeoutError):
                video.convert_30fps("listener.mov", self.folder)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(self.output.read_bytes(), b"previous")
        self.assertEqual(list(self.folder.iterdir()), [self.output])

    def test_cancel_during_conversion(self):
        def check():
            if self.output.exists():
                raise CancelledError()
        script = "import sys,time; open(sys.argv[1],'wb').write(b'partial'); time.sleep(10)"
        with self.assertRaises(CancelledError):
            video.run_conversion([sys.executable, "-c", script, str(self.output)], self.output, check)
        self.output.unlink()

    def test_removed_queue_does_not_start_features(self):
        self.enterContext(patch.multiple(session, AUDYSIS_DIR=self.folder, DB_PATH=self.folder / "test.db",
                                         SESSIONS_DIR=self.folder / "Session"))
        session.init_db()
        with session.open_db() as db:
            sid, _ = session.create_session(db, "test")
            db["videos"].insert(dict(id="listener", session_id=sid, role="listener", original_name="in.mp4",
                                     sha256="listener", status="waiting", step="waiting", updated_at=session.now()))
            session.add_video_stages(db, sid, "listener", {})
        session.queue_session(sid)
        state, = session.list_queued_sessions()

        def cancel(path, folder, check_active, trim):
            check_active()
            session.stop_all_queues()
            check_active()

        with patch.object(pipeline, "convert_30fps", side_effect=cancel), patch.object(pipeline, "extract_timeseries") as features:
            pipeline.process_role(state, "listener")
        features.assert_not_called()
        self.assertFalse(session.has_processing())
        self.assertEqual(session.get_session_status(sid)["videos"][0]["status"], "waiting")
        self.assertEqual(session.check_stage(sid, "listener_video", "listener")[0], "ready")

    def test_ffmpeg_error_keeps_diagnostic(self):
        with self.assertRaisesRegex(RuntimeError, "invalid input"):
            video.run_conversion([sys.executable, "-c", "import sys; sys.exit('invalid input')"], self.output)
