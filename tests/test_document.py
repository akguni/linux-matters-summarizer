import unittest

from lm_matters.document import render_document
from lm_matters.show_notes import Link, ShowNotes


class DocumentTests(unittest.TestCase):
    def test_render_contains_timings_and_transcript(self):
        sn = ShowNotes(page_url="https://linuxmatters.sh/95/", title="T", bullets=["b"], links=[Link("X", "https://x.test")])
        doc = render_document(
            episode="LMP95",
            audio_url="https://audio.linuxmatters.net/LMP95.mp3",
            summary_md="## Summary\nHi",
            transcript="hello world",
            show_notes=sn,
            audio_duration_seconds=3661,
            timings={"download": 1.2, "convert": 3.4, "transcribe": 65.0, "summarize": 12.0},
            transcription_info={"chunks": 4, "chunk_seconds": 600},
        )
        self.assertIn("# LMP95", doc)
        self.assertIn("- Audio duration: 1h 01m 01s (3661s)", doc)
        self.assertIn("- Processing time:", doc)
        self.assertIn("total", doc)
        self.assertIn("- Transcription: 4 chunk(s) x 10 min", doc)
        self.assertIn("## Show Notes Links", doc)
        self.assertIn("[X](https://x.test)", doc)
        self.assertIn("## Full Transcript", doc)
        self.assertIn("hello world", doc)
        # summary comes before transcript
        self.assertLess(doc.index("## Summary"), doc.index("## Full Transcript"))


if __name__ == "__main__":
    unittest.main()
