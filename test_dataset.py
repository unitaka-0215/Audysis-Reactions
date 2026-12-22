import io
import json
import subprocess
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from audysis_reactions import dataset, session
from audysis_reactions.output import continuous_transcript


class DatasetTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.multiple(session, AUDYSIS_DIR=self.root, DB_PATH=self.root / "test.db",
                                         SESSIONS_DIR=self.root / "Session"))
        session.init_db()

    def make_session(self, enabled):
        with session.open_db() as db:
            sid, name = session.create_session(db, "sample")
            db["sessions"].update(sid, {"phase": 3})
            db["session_ai"].update(sid, {"enabled": int(enabled)})
            for role in ("speaker", "listener"):
                db["videos"].insert(dict(id=sid+role, session_id=sid, role=role, original_name=role+".mp4",
                                         sha256=sid+role, duration_sec=2, status="done", step="done",
                                         updated_at=session.now()))
            for stage, role in [("actions", "listener"), ("labels", "common")]:
                db["session_stages"].insert(dict(session_id=sid, stage_id=stage, role=role, status="done"))

        root = session.session_dir(name)
        def save(relative, data):
            (root / relative).write_text(data, encoding="utf-8")

        for folder, tables in dataset.FRAME_TABLES.items():
            for table in tables:
                save(f"{folder}/{folder.split('/')[0]}-{table}.csv",
                     "frame,timestamp_ms,value\n1,0,a\n30,966,b\n31,1000,c\n")
        for folder, table in [("audio", "speech"), ("transcript", "words"), ("transcript", "transcript")]:
            save(f"speaker/{folder}/speaker-{table}.csv", "start_ms,end_ms,text\n0,100,残す\n950,1010,除外\n")
        with wave.open(str(root / "speaker/audio/speaker.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(b"ab" * 32000)
        save("listener/clips/listener-clips.csv",
             "clip_id,start_ms,end_ms,start_frame,end_frame,random_negative,clip_path,face_images\n"
             "a,0,66,1,3,0,x,y\nb,900,966,28,30,1,x,y\n")
        save("listener/background/listener-background.csv",
             "clip_id,background_path\na,a.mp4\nb,b.mp4\n")
        video = root / "listener/background/a.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=s=32x32:r=30",
                        "-frames:v", "3", str(video)], check=True)
        video.with_name("b.mp4").write_bytes(video.read_bytes())
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=white:s=32x32:r=30:d=2",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                        str(root / "speaker/video/speaker-30fps.mp4")], check=True)
        save("listener/actions/actions.json", json.dumps({
            "actions": [{"clip_id": "a", "video_path": "private"}, {"clip_id": "b"}], "actions_extra": []}))
        save("common/labels/labels.csv", "clip_id,utterance_start_ms,utterance_end_ms\na,0,100\na,980,999\nb,,\n")
        return sid, root

    def test_combined_export(self):
        sid, root = self.make_session(True)
        other, other_root = self.make_session(False)
        excluded, _ = self.make_session(False)
        session.set_excluded(excluded, True)
        session.update_review_exclusions(excluded, 100, 300)
        session.update_video_timing(sid, 100, 120)
        session.update_review_exclusions(sid, 970, 1000)
        session.update_review_exclusions(sid, 990, 1100)
        result = dataset.create_dataset()
        self.assertEqual((result["sessions"], result["backgrounds"]), (2, 3))
        with ZipFile(result["path"]) as archive:
            self.assertIsNone(archive.testzip())
            manifest = json.loads(archive.read("manifest.json"))
            self.assertEqual(manifest["fps"], 30)
            self.assertEqual(manifest["version"], 3)
            entries = {row["id"]: row for row in manifest["sessions"]}
            self.assertFalse(entries[sid]["excluded"])
            self.assertEqual(entries[sid]["video_timing"]["anchors"][0]["delta_ms"], 20)
            self.assertEqual({s["status"] for s in entries[other]["stages"]}, {"skipped"})
            self.assertEqual({s["status"] for s in entries[sid]["stages"]}, {"done"})
            self.assertEqual(len(entries[sid]["review_exclusions"]), 2)
            omitted, = manifest["excluded_sessions"]
            self.assertEqual(omitted["id"], excluded)
            self.assertTrue(omitted["excluded"])
            self.assertEqual(omitted["review_exclusions"], [{"start_ms": 100, "end_ms": 300}])
            self.assertFalse(any(name.startswith(excluded + "/") for name in archive.namelist()))
            sample = json.loads(archive.read(sid + "/samples.jsonl"))
            self.assertEqual(archive.read(other + "/" + sample["speaker_video"]),
                             (other_root / "speaker/video/speaker-30fps.mp4").read_bytes())
            self.assertEqual(archive.read(sid + "/" + sample["transcript"]).decode(), "残す除外")
            video = archive.extract(sid + "/" + sample["speaker_video"], self.root / "check")
            pixels = subprocess.check_output(["ffmpeg", "-v", "error", "-i", video, "-vf", "scale=1:1",
                                              "-pix_fmt", "gray", "-f", "rawvideo", "-"])
            self.assertEqual(len(pixels), 60)
            self.assertEqual([i for i, value in enumerate(pixels) if value < 20], [29, 30, 31, 32])
            pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", video, "-vn", "-ar", "16000",
                                           "-ac", "1", "-f", "s16le", "-"])
            self.assertTrue(any(pcm[8000:16000]))
            self.assertFalse(any(pcm[32320:33600]))
            self.assertIn(sid + "/" + sample["video"], archive.namelist())
            self.assertEqual((sample["audio_start_sample"], sample["audio_end_sample"]), (0, 1600))
            last = json.loads(archive.read(other + "/samples.jsonl").splitlines()[-1])
            self.assertEqual((last["audio_start_sample"], last["audio_end_sample"]), (14400, 16000))
            self.assertNotIn(other + "/labels.csv", archive.namelist())
            self.assertNotIn(sid + "/listener/background/b.mp4", archive.namelist())
            self.assertEqual(archive.read(sid + "/listener/background/a.mp4"),
                             (root / "listener/background/a.mp4").read_bytes())
            self.assertEqual(json.loads(archive.read(sid + "/listener/actions.json"))["actions"], [{"clip_id": "a"}])
            self.assertEqual(archive.read(sid + "/labels.csv").splitlines()[1:], [b"a,0,100"])
            for table in ("transcript", "words", "speech"):
                self.assertEqual(archive.read(sid + f"/speaker/{table}.csv").decode().splitlines(),
                                 ["start_ms,end_ms,text,excluded", "0,100,残す,0", "950,1010,除外,1"])
                self.assertEqual(archive.read(other + f"/speaker/{table}.csv").decode().splitlines()[-1],
                                 "950,1010,除外,0")
            self.assertEqual(archive.read(sid + "/speaker/audio/voice.csv").splitlines()[1:], [b"1,0,a"])
            with wave.open(io.BytesIO(archive.read(sid + "/speaker/audio.wav"))) as wav:
                self.assertEqual(wav.readframes(32000), b"ab"*15520 + bytes(4160) + b"ab"*14400)

    def test_continuous_transcript(self):
        self.assertEqual(continuous_transcript([]), "")
        self.assertEqual(continuous_transcript(["今日", "は\n晴れ", "です。", None, "次の話です。"]),
                         "今日は晴れです。次の話です。")
        sid, root = self.make_session(False)
        (root / "speaker/transcript/speaker-transcript.csv").write_text(
            "start_ms,end_ms,text\n0,100,今日\n120,240,は晴れ\n1400,1700,です。\n", encoding="utf-8")
        session.update_review_exclusions(sid, 100, 1400)
        with ZipFile(dataset.create_dataset()["path"]) as archive:
            self.assertEqual(archive.read(sid + "/speaker/transcript.txt").decode(), "今日は晴れです。")
            self.assertEqual(archive.read(sid + "/speaker/transcript.csv").decode().splitlines()[1:],
                             ["0,100,今日,0", "120,240,は晴れ,1", "1400,1700,です。,0"])

    def test_missing_file_and_excluded_session(self):
        sid, root = self.make_session(False)
        (root / "listener/background/a.mp4").unlink()
        with self.assertRaises(FileNotFoundError):
            dataset.create_dataset()
        self.assertFalse(list((self.root / "Datasets").iterdir()))
        session.set_excluded(sid, True)
        with self.assertRaisesRegex(ValueError, "全体確認済み"):
            dataset.create_dataset()
