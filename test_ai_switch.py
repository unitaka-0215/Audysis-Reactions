"""AI switches use a disposable SQLite database and never load model weights."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from audysis_reactions import checks, config, session, worker


class SwitchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        paths = patch.multiple(session, AUDYSIS_DIR=root, SESSIONS_DIR=root/"Session", DB_PATH=root/"temp.db")
        paths.start()
        self.addCleanup(paths.stop)
        setting = patch.object(config, "ENABLE_AI_LABELING", False)
        setting.start()
        self.addCleanup(setting.stop)
        session.init_db()

    def create(self):
        with session.open_db() as db:
            sid, name = session.create_session(db, "example")
            session.add_common_stages(db, sid)
            for role in ("speaker", "listener"):
                session.add_video_stages(db, sid, role, {})
            for row in list(db["session_stages"].rows_where("session_id=?", [sid])):
                if row["stage_id"] not in session.LABEL_DEPENDENT:
                    db["session_stages"].update((sid, row["stage_id"], row["role"]), {"status":"done"})
                    (session.session_dir(name)/row["role"]/db["stages"].get(row["stage_id"])["output_folder"]/"test").touch()
            db["sessions"].update(sid, {"phase":1, "queue_id":sid, "cpu_done_id":sid})
        return sid

    def test_restart_applies_to_queued_jobs(self):
        first = self.create()
        self.assertFalse(session.get_session_status(first)["ai_enabled"])
        config.ENABLE_AI_LABELING = True
        second = self.create()
        session.init_db()
        self.assertTrue(session.get_session_status(first)["ai_enabled"])
        self.assertTrue(session.get_session_status(second)["ai_enabled"])
        targets = session.find_stage_targets("actions", [first,second])
        self.assertEqual({row["session_id"] for row in targets}, {first, second})
        config.ENABLE_AI_LABELING = False
        session.init_db()
        with patch.dict(worker.GPU_TASKS, {"actions":self.fail, "labels":self.fail}, clear=True), \
                patch.object(worker, "advance_after_gpu"):
            worker.run_gpu_once({})

    def test_skip_checks_and_resume(self):
        sid = self.create()
        with patch.object(checks, "actions_error_item", side_effect=AssertionError), \
                patch.object(checks, "labels_error_item", side_effect=AssertionError):
            self.assertTrue(all(x["status"]=="ok" for x in checks.check_gpu(sid)))
            self.assertFalse(any(x["status"]=="pending" for x in checks.check_overall(sid)))
        session.finish_queue(sid,sid,False)
        config.ENABLE_AI_LABELING = True
        session.init_db()
        self.assertFalse(session.get_session_status(sid)["ai_enabled"])
        session.requeue_session(sid)
        state = session.get_session_status(sid)
        self.assertTrue(state["running"])
        self.assertTrue(state["ai_enabled"])
        def interrupt():
            config.ENABLE_AI_LABELING = False
            session.init_db()
            session.update_clip_progress(sid,"actions","listener",1,5)
            self.fail("Expected pause")
        self.assertFalse(session.run_stage(sid,"actions","listener",interrupt,Path("unused"),True))
        state = session.get_session_status(sid)
        self.assertTrue(all(x["status"]=="skipped" for x in state["stages"] if x["stage_id"] in session.AI_STAGES))
        config.ENABLE_AI_LABELING = True
        session.init_db()
        self.assertEqual(len(session.find_stage_targets("actions",[sid])),1)
        self.assertEqual(session.find_stage_targets("labels",[sid]),[])


if __name__ == "__main__":
    unittest.main()
