"""Run with: python -m unittest discover -s tests (needs requirements.txt minus whisper)."""
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from test_xpointer_sync import main, make_parser

import api_clients  # noqa: E402

DAY = 86400
AT_30 = "/body/DocFragment[1]/body/p[30]/text().0"


class WithDb(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        patch = mock.patch.multiple(main, DB_FILE=self.dir / "mapping_db.json", STATE_FILE=self.dir / "last_state.json")
        patch.start()
        self.addCleanup(patch.stop)

    def mappings(self, *rows):
        base = {"kosync_doc_id": "k", "transcript_file": "t", "ebook_filename": "book.epub"}
        main.DB_FILE.write_text(json.dumps({"mappings": [base | row for row in rows]}))

    def statuses(self):
        return {m["abs_id"]: m["status"] for m in json.loads(main.DB_FILE.read_text())["mappings"]}

    def manager(self):
        m = main.SyncManager.__new__(main.SyncManager)
        m.ebook_parser, _ = make_parser(self.dir)
        m.abs_client, m.kosync_client, m.transcriber = mock.Mock(), mock.Mock(), mock.Mock()
        m.delta_abs_thresh, m.delta_kosync_char_thresh = 60, 100
        m.db, m.state = m._load_db(), {}
        return m


class Queue(WithDb):
    def test_places_sync_and_pairs_can_be_added_while_a_book_is_transcribed(self):
        self.mappings({"abs_id": "a", "status": "active"}, {"abs_id": "b", "status": "pending"})
        m = self.manager()
        started, finish = threading.Event(), threading.Event()

        def transcribe(abs_id, files):
            started.set()
            finish.wait(5)
            return f"/data/transcripts/{abs_id}.json"
        m.transcriber.process_audio.side_effect = transcribe
        m.ebook_parser.extract_text_and_map = mock.Mock()
        m.start_jobs()
        self.assertTrue(started.wait(5))
        first = m._jobs
        m.start_jobs()
        self.assertIs(m._jobs, first, "one transcription at a time")
        self.assertEqual(self.statuses(), {"a": "active", "b": "processing"})
        synced = []
        m.abs_client.get_progress.side_effect = lambda abs_id: synced.append(abs_id) or 0.0
        m.kosync_client.get_position.return_value = (0.0, None)
        m.sync_cycle()
        self.assertEqual(synced, ["a"])
        db = json.loads(main.DB_FILE.read_text())
        db["mappings"].append({"abs_id": "c", "ebook_filename": "book.epub", "status": "pending"})
        main.DB_FILE.write_text(json.dumps(db))
        finish.set()
        first.join(5)
        self.assertEqual(self.statuses(), {"a": "active", "b": "active", "c": "active"})

    def test_a_failed_book_does_not_stop_the_next(self):
        self.mappings({"abs_id": "a", "status": "pending"}, {"abs_id": "b", "status": "pending"}, {"abs_id": "c", "status": "pending"})
        m = self.manager()
        m.abs_client.get_audio_files.side_effect = lambda abs_id: [] if abs_id == "a" else ["file"]
        m.transcriber.process_audio.side_effect = [RuntimeError("no"), "/t.json"]
        m.ebook_parser.extract_text_and_map = mock.Mock()
        m.check_pending_jobs()
        self.assertEqual(self.statuses(), {"a": "failed", "b": "failed_retry_later", "c": "active"})

    def test_an_interrupted_book_is_tried_again_but_not_for_ever(self):
        self.mappings({"abs_id": "a", "status": "processing"}, {"abs_id": "b", "status": "processing", "attempts": 3})
        self.manager().cleanup_stale_jobs()
        self.assertEqual(self.statuses(), {"a": "pending", "b": "crashed"})


class FirstSync(WithDb):
    def first(self, audio, ebook):
        """audio: (seconds, days ago, finished); ebook: (percentage, xpointer, days ago)."""
        self.mappings({"abs_id": "a", "status": "active"})
        m = self.manager()
        m.abs_client.get_progress.return_value = audio[0]
        m.abs_client.get_progress_details.return_value = (time.time() - audio[1] * DAY if audio[0] else 0, audio[2])
        m.kosync_client.get_position.return_value = ebook[:2]
        m.kosync_client.get_timestamp.return_value = time.time() - ebook[2] * DAY if ebook[0] else 0
        m.abs_client.update_progress.return_value = m.kosync_client.update_progress.return_value = True
        m.transcriber.get_text_at_time.return_value = "Paragraph 60 says something unique number 60. Paragraph 61 says something unique number 61."
        m.transcriber.find_time_for_text.return_value = 555.0
        m.sync_cycle()
        return m, m.abs_client.update_progress.called, m.kosync_client.update_progress.called

    def test_old_and_finished_places_are_left_alone(self):
        for audio, ebook in [((5000, 400, False), (0, None, 0)), ((0, 0, False), (0.8, AT_30, 200)), ((9000, 2, True), (0, None, 0)),
                             ((9000, 2, True), (0.5, AT_30, 9)), ((300, 5, False), (1.0, AT_30, 1)), ((5000, 90, False), (0.8, AT_30, 60))]:
            m, wrote_audio, wrote_ebook = self.first(audio, ebook)
            self.assertFalse(wrote_audio or wrote_ebook, (audio, ebook))
            # Syncing starts with the next move.
            m.abs_client.get_progress.return_value = audio[0] + 500
            m.sync_cycle()
            self.assertTrue(m.kosync_client.update_progress.called, (audio, ebook))

    def test_a_book_being_read_follows_the_newer_place(self):
        self.assertEqual(self.first((5000, 1, False), (0, None, 0))[1:], (False, True))
        self.assertEqual(self.first((0, 0, False), (0.2, AT_30, 1))[1:], (True, False))
        self.assertEqual(self.first((300, 9, False), (0.2, AT_30, 1))[1:], (True, False))
        self.assertEqual(self.first((5000, 1, False), (0.2, AT_30, 9))[1:], (False, True))


class LaterSyncs(WithDb):
    def book(self):
        self.mappings({"abs_id": "a", "status": "active"})
        m = self.manager()
        m.state = {"a": {"abs_ts": 100.0, "kosync_pct": 0.0, "last_updated": 0, "kosync_char": 0}}
        m.abs_client.get_progress.return_value = 900.0
        m.abs_client.update_progress.return_value = m.kosync_client.update_progress.return_value = True
        m.transcriber.find_time_for_text.return_value = 555.0
        return m

    def test_when_both_moved_the_newer_place_wins(self):
        for audio_at, ebook_at, writes_audio in [(10, 20, True), (20, 10, False)]:
            m = self.book()
            m.kosync_client.get_position.return_value = (0.2, AT_30)
            m.kosync_client.get_timestamp.return_value = ebook_at
            m.abs_client.get_progress_details.return_value = (audio_at, False)
            m.transcriber.get_text_at_time.return_value = "Paragraph 60 says something unique number 60. Paragraph 61 says something unique number 61."
            m.sync_cycle()
            self.assertEqual((m.abs_client.update_progress.called, m.kosync_client.update_progress.called), (writes_audio, not writes_audio))

    def test_audio_the_ebook_does_not_have_is_searched_for_once(self):
        m = self.book()
        m.kosync_client.get_position.return_value = (0.0, None)
        m.ebook_parser.find_text_location = mock.Mock(return_value=(None, None, None))
        m.transcriber.get_text_at_time.return_value = "An interview after the story."
        m.sync_cycle()
        m.sync_cycle()
        self.assertEqual(m.ebook_parser.find_text_location.call_count, 1)
        m.abs_client.get_progress.return_value = 980.0
        m.ebook_parser.find_text_location.return_value = (0.3, "/body/DocFragment[1]/body/p[60]", 2000)
        m.sync_cycle()
        self.assertTrue(m.kosync_client.update_progress.called)
        self.assertNotIn("abs_ignored", m.state["a"])


class Reads(WithDb):
    def test_idle_books_take_turns(self):
        m = self.manager_with_state()
        seen = {"busy": 0, "idle": 0}
        for cycle in range(main.IDLE_EVERY * 2):
            m._cycle = cycle
            for abs_id in seen:
                seen[abs_id] += m._due(abs_id)
        self.assertEqual(seen, {"busy": main.IDLE_EVERY * 2, "idle": 2})

    def manager_with_state(self):
        self.mappings()
        m = self.manager()
        m.state = {"busy": {"last_updated": time.time()}, "idle": {"last_updated": 0}}
        return m

    def test_a_rate_limited_read_is_waited_out(self):
        client = api_clients.KoSyncClient()
        limited = mock.Mock(status_code=429, headers={"retry-after": "1"})
        answer = mock.Mock(status_code=200)
        answer.json.return_value = {"percentage": 0.4, "progress": "x", "timestamp": 12}
        with mock.patch.object(api_clients.requests, "get", side_effect=[limited, answer]), mock.patch.object(api_clients.time, "sleep") as slept:
            self.assertEqual(client.get_position("d"), (0.4, "x"))
        slept.assert_called_once_with(1.0)


if __name__ == "__main__":
    unittest.main()
