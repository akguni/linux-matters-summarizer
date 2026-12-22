import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lm_matters.audio import (
    audio_url_for_episode,
    download_file,
    episode_number,
    episode_slug,
    is_url,
    resolve_audio_source,
)


class AudioTests(unittest.TestCase):
    def test_episode_number_int(self):
        self.assertEqual(episode_number(1), "01")
        self.assertEqual(episode_number(95), "95")
        self.assertEqual(episode_number(100), "100")

    def test_episode_number_string(self):
        self.assertEqual(episode_number("95"), "95")
        self.assertEqual(episode_number("LMP95"), "95")
        self.assertEqual(episode_number("lmp05"), "05")

    def test_episode_number_invalid(self):
        with self.assertRaises(ValueError):
            episode_number("nope")
        with self.assertRaises(ValueError):
            episode_number(-1)

    def test_audio_url_and_slug(self):
        self.assertEqual(audio_url_for_episode(5), "https://audio.linuxmatters.net/LMP05.mp3")
        self.assertEqual(episode_slug(123), "LMP123")

    def test_is_url(self):
        self.assertTrue(is_url("https://example.com/a.mp3"))
        self.assertTrue(is_url("http://x"))
        self.assertFalse(is_url("95"))

    def test_resolve_audio_source_episode(self):
        url, slug = resolve_audio_source("88")
        self.assertEqual(url, "https://audio.linuxmatters.net/LMP88.mp3")
        self.assertEqual(slug, "LMP88")

    def test_resolve_audio_source_url(self):
        url, slug = resolve_audio_source("https://example.com/foo/bar.mp3?x=1")
        self.assertEqual(url, "https://example.com/foo/bar.mp3?x=1")
        self.assertEqual(slug, "bar")

    def test_download_file_streams_to_dest(self):
        class FakeResp:
            status_code = 200
            def raise_for_status(self): return None
            def iter_content(self, chunk_size=0):
                yield b"hello "
                yield b"world"
            def __enter__(self): return self
            def __exit__(self, *a): return False

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "ep.mp3"
            with mock.patch("lm_matters.audio.requests.get", return_value=FakeResp()) as mget:
                out = download_file("https://example.com/ep.mp3", dest)
            self.assertEqual(out, dest)
            self.assertEqual(dest.read_bytes(), b"hello world")
            self.assertFalse(dest.with_suffix(".mp3.part").exists())
            mget.assert_called_once()


if __name__ == "__main__":
    unittest.main()
