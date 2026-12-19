"""Run with: python -m unittest discover -s tests (needs requirements.txt minus whisper)."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
# The transcriber imports heavy audio libraries the sync logic doesn't need here.
for name in ("faster_whisper", "ffmpeg"):
    stub = types.ModuleType(name)
    stub.WhisperModel = object
    sys.modules.setdefault(name, stub)

from bs4 import BeautifulSoup  # noqa: E402
from ebook_utils import EbookParser  # noqa: E402
import main  # noqa: E402

CHAPTER = (
    "<html><body><h1>Chapter</h1>"
    + "".join(f"<p>Paragraph {n} says something unique number {n}.</p>" for n in range(1, 201))
    + "</body></html>"
).encode()


def make_parser(tmp):
    book = Path(tmp) / "book.epub"
    book.write_bytes(b"x")
    parser = EbookParser(Path(tmp))
    text = BeautifulSoup(CHAPTER, "html.parser").get_text(separator=" ", strip=True)
    parser.cache[str(book)] = text
    parser.spine_maps[str(book)] = [{"start": 0, "end": len(text), "spine_index": 1, "content": CHAPTER}]
    parser.book_paths["book.epub"] = book
    return parser, text


class XpointerForms(unittest.TestCase):
    def test_both_forms_resolve_to_the_same_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            parser, text = make_parser(tmp)
            koreader = parser.resolve_xpointer("book.epub", "/body/DocFragment[1]/body/p[30]/text().0")
            bookspan = parser.resolve_xpointer("book.epub", "/body[1]/DocFragment[1]/body[1]/p[30]/text()[1].0")
            self.assertIsNotNone(koreader)
            self.assertEqual(koreader, bookspan)
            self.assertTrue(text[koreader:].startswith("Paragraph 30 "))

    def test_unresolvable_position_gives_no_text_and_no_percentage_guess(self):
        with tempfile.TemporaryDirectory() as tmp:
            parser, _ = make_parser(tmp)
            self.assertIsNone(parser.resolve_xpointer("book.epub", "/body/DocFragment[1]/body/p[999]/text().0"))
            self.assertIsNone(parser.resolve_xpointer("book.epub", None))
            self.assertIsNone(parser.get_text_at_position("book.epub", "/body/DocFragment[9]/body/p[1]", 0.5))


class SyncCycle(unittest.TestCase):
    def manager(self, parser, kosync_position, state):
        m = main.SyncManager.__new__(main.SyncManager)
        m.ebook_parser = parser
        m.abs_client = mock.Mock()
        m.abs_client.get_progress.return_value = 100.0
        m.abs_client.update_progress.return_value = True
        m.kosync_client = mock.Mock()
        m.kosync_client.get_position.return_value = kosync_position
        m.transcriber = mock.Mock()
        m.transcriber.find_time_for_text.return_value = 555.0
        m.delta_abs_thresh = 60
        m.delta_kosync_char_thresh = 100
        db = {"mappings": [{"abs_id": "a", "kosync_doc_id": "k", "transcript_file": "t",
                            "ebook_filename": "book.epub", "abs_title": "Book"}]}
        m._load_db = lambda: db
        m.state = state
        m._save_state = mock.Mock()
        return m

    def test_bookspan_xpointer_moves_audio_from_its_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            parser, _ = make_parser(tmp)
            state = {"a": {"abs_ts": 100.0, "kosync_pct": 0.0, "last_updated": 0, "kosync_char": 0}}
            m = self.manager(parser, (0.9, "/body[1]/DocFragment[1]/body[1]/p[30]/text()[1].0"), state)
            m.sync_cycle()
            searched = m.transcriber.find_time_for_text.call_args[0][1]
            self.assertTrue(searched.startswith("Paragraph 30 "))
            m.abs_client.update_progress.assert_called_once_with("a", 555.0)

    def test_unresolvable_xpointer_leaves_audio_and_is_not_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            parser, _ = make_parser(tmp)
            state = {"a": {"abs_ts": 100.0, "kosync_pct": 0.0, "last_updated": 0, "kosync_char": 0}}
            m = self.manager(parser, (0.9, "/body/DocFragment[1]/body/p[999]/text().0"), state)
            with self.assertLogs(main.logger, "WARNING") as logs:
                m.sync_cycle()
                m.sync_cycle()
            m.abs_client.update_progress.assert_not_called()
            m.transcriber.find_time_for_text.assert_not_called()
            self.assertEqual(sum("can't find the KoSync position" in line for line in logs.output), 1)
            self.assertEqual(state["a"]["abs_ts"], 100.0)

    def test_unread_book_without_state_is_logged_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            parser, _ = make_parser(tmp)
            state = {}
            m = self.manager(parser, (0.0, None), state)
            m.abs_client.get_progress.return_value = 0.0
            with self.assertLogs(main.logger, "WARNING") as logs:
                m.sync_cycle()
                m.sync_cycle()
                m.sync_cycle()
            self.assertEqual(sum("can't find the KoSync position" in line for line in logs.output), 1)
            m.abs_client.update_progress.assert_not_called()
            self.assertEqual(state, {})

    def test_failed_transcript_match_is_not_retried_every_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            parser, _ = make_parser(tmp)
            state = {"a": {"abs_ts": 100.0, "kosync_pct": 0.0, "last_updated": 0, "kosync_char": 0}}
            m = self.manager(parser, (0.9, "/body/DocFragment[1]/body/p[30]/text().0"), state)
            m.transcriber.find_time_for_text.return_value = None
            m.sync_cycle()
            m.sync_cycle()
            self.assertEqual(m.transcriber.find_time_for_text.call_count, 1)
            m.abs_client.update_progress.assert_not_called()
            # The reader moving on clears it.
            m.kosync_client.get_position.return_value = (0.95, "/body/DocFragment[1]/body/p[38]/text().0")
            m.transcriber.find_time_for_text.return_value = 700.0
            m.sync_cycle()
            m.abs_client.update_progress.assert_called_once_with("a", 700.0)
            self.assertNotIn("kosync_ignored", state["a"])


if __name__ == "__main__":
    unittest.main()
