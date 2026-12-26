import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from audysis_reactions import pipeline, session, transcript


class ContinuousTranscriptTest(unittest.TestCase):
    def test_crossing_vad_and_recognition_windows(self):
        samples = np.ones(32 * transcript.AUDIO_SAMPLE_RATE, dtype=np.float32)
        speech = pd.DataFrame([
            dict(speech_segment=1, start_ms=29000, end_ms=29800, confirmed_ms=30000),
            dict(speech_segment=2, start_ms=30300, end_ms=31100, confirmed_ms=31200),
        ])
        words = [SimpleNamespace(start=29.4, end=29.8, word="今日は", probability=0.9),
                 SimpleNamespace(start=30.3, end=31, word="晴れ", probability=0.9)]
        model = Mock()
        scores = dict(avg_logprob=-0.1, no_speech_prob=0.01, compression_ratio=1)
        model.transcribe.return_value = (iter([
            SimpleNamespace(start=29.4, end=31, text="今日は晴れ", words=words, **scores),
            SimpleNamespace(start=31.2, end=31.6, text="です。", words=[], **scores),
        ]), None)
        with patch.object(transcript.time, "perf_counter", side_effect=[0, .25, .5]):
            segments, tokens = transcript.transcribe(model, samples, speech)
        model.transcribe.assert_called_once()
        self.assertIs(model.transcribe.call_args.args[0], samples)
        options = model.transcribe.call_args.kwargs
        self.assertFalse(options["condition_on_previous_text"])
        self.assertTrue(options["vad_filter"])
        self.assertEqual(options["vad_parameters"], {"min_silence_duration_ms": transcript.WHISPER_MIN_SILENCE_MS})
        self.assertTrue(options["word_timestamps"])
        self.assertEqual(segments.speech_segments.tolist(), ["1|2", ""])
        self.assertEqual(segments.speech_segment.tolist(), [2, 0])
        self.assertEqual(segments.confirmed_ms.iloc[0], 31200)
        self.assertEqual(segments.received_ms.tolist(), [32250, 32500])
        self.assertEqual(tokens.speech_segment.tolist(), [1, 2])
        self.assertEqual(tokens.transcript_segment.tolist(), [1, 1])
        self.assertEqual(tokens.start_ms.tolist(), [29400, 30300])
        self.assertEqual(tokens.start_frame.tolist(), [883, 910])
        self.assertEqual(transcript.continuous_transcript(segments.text), "今日は晴れです。")

    def test_silence(self):
        model = Mock()
        segments, words = transcript.transcribe(model, np.zeros(16000), pd.DataFrame())
        model.transcribe.assert_not_called()
        self.assertTrue(segments.empty and words.empty)
        self.assertEqual(list(segments), transcript.SEGMENT_COLUMNS)
        self.assertEqual(list(words), transcript.WORD_COLUMNS)

    def test_old_transcript_invalidates_dependent_stages(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.multiple(session, AUDYSIS_DIR=root, DB_PATH=root / "test.db",
                                         SESSIONS_DIR=root / "Session"))
        session.init_db()
        with session.open_db() as db:
            sid, name = session.create_session(db, "sample")
            session.add_common_stages(db, sid)
            session.add_video_stages(db, sid, "speaker", {})
            db.execute("UPDATE session_stages SET status='done'")
            db.execute("UPDATE session_stages SET version=1 WHERE stage_id='transcript'")
            db.conn.commit()
        video = "speaker.mp4"
        _, _, fps, csv = pipeline.video_paths(name, "speaker", video)
        for path in (fps, csv, pipeline.audio_path(name, video), pipeline.text_path(name, video)):
            path.touch()
        state = dict(id=sid, name=name, ai_enabled=False, videos={"speaker": {"original_name": video}})
        with patch.object(pipeline, "get_settings", return_value={}):
            self.assertEqual(pipeline.prepare_session(state), ["speaker"])
        with session.open_db() as db:
            stages = {row["stage_id"]: row["status"] for row in db["session_stages"].rows}
        self.assertEqual(stages["speaker_audio"], "done")
        self.assertEqual(stages["transcript"], "ready")
        for stage in ("labels", "review", "dataset"):
            self.assertEqual(stages[stage], "waiting")
