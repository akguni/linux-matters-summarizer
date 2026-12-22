import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

from lm_matters.config import ParakeetConfig
from lm_matters.transcribe import (
    TranscriptionError,
    _extract_text,
    estimate_transcription_seconds,
    split_wav,
    transcribe_file,
    transcribe_file_chunked,
)


def _cfg():
    return ParakeetConfig(url="http://localhost:5092/v1/audio/transcriptions", model="parakeet", timeout=5)


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class TranscribeTests(unittest.TestCase):
    def test_extract_text_variants(self):
        self.assertEqual(_extract_text({"text": " hello "}), "hello")
        self.assertEqual(_extract_text({"segments": [{"text": "a"}, {"text": "b"}]}), "a b")
        with self.assertRaises(TranscriptionError):
            _extract_text({"nope": 1})

    def test_transcribe_file_success(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "a.wav"
            wav.write_bytes(b"RIFFfake")
            resp = FakeResponse(200, {"text": "hi"})
            with mock.patch("lm_matters.transcribe.requests.post", return_value=resp) as mpost:
                out = transcribe_file(wav, _cfg(), timeout=9)
        self.assertEqual(out, "hi")
        self.assertEqual(mpost.call_args.kwargs["timeout"], 9)
        self.assertEqual(mpost.call_args.kwargs["data"]["model"], "parakeet")

    def test_transcribe_file_connection_refused_actionable(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "a.wav"
            wav.write_bytes(b"RIFFfake")
            err = requests.exceptions.ConnectionError("Connection refused")
            with mock.patch("lm_matters.transcribe.requests.post", side_effect=err):
                with self.assertRaises(TranscriptionError) as ctx:
                    transcribe_file(wav, _cfg())
        self.assertIn("Could not connect to Parakeet", str(ctx.exception))
        self.assertIn("docker start parakeet", str(ctx.exception))

    def test_transcribe_file_remote_disconnected_actionable(self):
        # This is the reported failure mode: server accepted request then closed connection (crash/OOM).
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "LMP88.wav"
            wav.write_bytes(b"x" * 1024 * 1024)  # 1MB for message
            err = requests.exceptions.ConnectionError(
                "('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))"
            )
            with mock.patch("lm_matters.transcribe.requests.post", side_effect=err):
                with self.assertRaises(TranscriptionError) as ctx:
                    transcribe_file(wav, _cfg())
        msg = str(ctx.exception)
        self.assertIn("closed the connection", msg)
        self.assertIn("docker logs parakeet", msg)
        self.assertIn("chunked transcription", msg.lower())

    def test_transcribe_file_http_error_actionable(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "a.wav"
            wav.write_bytes(b"RIFFfake")
            resp = FakeResponse(404, {"error": "nope"}, text='{"error":"nope"}')
            with mock.patch("lm_matters.transcribe.requests.post", return_value=resp):
                with self.assertRaises(TranscriptionError) as ctx:
                    transcribe_file(wav, _cfg())
        self.assertIn("HTTP 404", str(ctx.exception))
        self.assertIn("config.toml", str(ctx.exception))

    def test_estimate_transcription_seconds(self):
        est = estimate_transcription_seconds(40 * 60, chunk_seconds=600)
        self.assertIn("40m", est)
        self.assertIn("chunks", est)

    def test_split_wav_invokes_ffmpeg(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "ep.wav"
            src.write_bytes(b"fake")
            out_dir = Path(td) / "chunks"
            def fake_run(cmd, check, capture_output=False, text=False):
                # simulate ffmpeg creating chunks
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "ep.chunk-000.wav").write_bytes(b"a")
                (out_dir / "ep.chunk-001.wav").write_bytes(b"b")
                return mock.Mock(returncode=0)
            with mock.patch("lm_matters.transcribe.ensure_ffmpeg", return_value="/usr/bin/ffmpeg"):
                with mock.patch("lm_matters.transcribe.subprocess.run", side_effect=fake_run) as mrun:
                    chunks = split_wav(src, chunk_seconds=600, out_dir=out_dir)
        self.assertEqual([c.name for c in chunks], ["ep.chunk-000.wav", "ep.chunk-001.wav"])
        cmd = mrun.call_args.args[0]
        self.assertIn("-segment_time", cmd)
        self.assertIn("600", cmd)

    def test_transcribe_file_chunked_splits_long_audio(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "ep.wav"
            wav.write_bytes(b"x" * 1024)  # small file, but we'll force duration
            chunk1 = Path(td) / ".ep.chunks" / "ep.chunk-000.wav"
            chunk2 = Path(td) / ".ep.chunks" / "ep.chunk-001.wav"
            def fake_split(src, *, chunk_seconds, out_dir):
                out_dir.mkdir(parents=True, exist_ok=True)
                chunk1.write_bytes(b"a")
                chunk2.write_bytes(b"b")
                return [chunk1, chunk2]
            calls = []
            def fake_post(chunk, cfg, timeout):
                calls.append(chunk.name)
                return {"text": f"text-{len(calls)}"}
            with mock.patch("lm_matters.transcribe.get_duration_seconds", return_value=1500.0):
                with mock.patch("lm_matters.transcribe.split_wav", side_effect=fake_split):
                    with mock.patch("lm_matters.transcribe._post_transcription", side_effect=fake_post):
                        text, info = transcribe_file_chunked(wav, _cfg(), timeout=5, chunk_seconds=600)
        self.assertEqual(text, "text-1\ntext-2")
        self.assertEqual(info["chunks"], 2)
        self.assertEqual(calls, ["ep.chunk-000.wav", "ep.chunk-001.wav"])
        self.assertFalse(chunk1.exists())
        self.assertFalse(chunk2.exists())

    def test_transcribe_file_chunked_single_short_audio(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "ep.wav"
            wav.write_bytes(b"x" * 100)
            with mock.patch("lm_matters.transcribe.get_duration_seconds", return_value=60.0):
                with mock.patch("lm_matters.transcribe._post_transcription", return_value={"text": "ok"}):
                    with mock.patch("lm_matters.transcribe.split_wav") as msplit:
                        text, info = transcribe_file_chunked(wav, _cfg(), timeout=5, chunk_seconds=600)
        self.assertEqual(text, "ok")
        self.assertEqual(info["chunks"], 1)
        msplit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
