import io
import json
import os
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import lmp


def _make_wav(path: Path, seconds: int = 2) -> None:
    # generate a tiny valid wav
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(path),
    ]
    subprocess.run(cmd, check=True)


class Handler(BaseHTTPRequestHandler):
    audio_bytes = b""
    show_notes_html = ""

    def log_message(self, fmt, *args):
        return  # quiet

    def do_GET(self):
        if self.path == "/health":
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/v1/models":
            body = b'{"data":[{"id":"test-model"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.endswith(".mp3"):
            body = self.audio_bytes
            self.send_response(200)
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.rstrip("/").endswith("88"):
            body = self.show_notes_html.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_HEAD(self):
        if self.path.endswith(".mp3"):
            body = self.audio_bytes
            self.send_response(200)
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        _ = self.rfile.read(length)  # consume body
        if self.path == "/v1/audio/transcriptions":
            payload = {"text": "Hello from parakeet transcript."}
        elif self.path == "/v1/chat/completions":
            payload = {
                "choices": [{
                    "message": {"content": "## Summary\n\nTest summary.\n\n## Highlights\n\n- One\n\n## Tools & Projects Mentioned\n\n- **Tool** — used. Link: https://example.com\n\n## Links\n\n- https://example.com\n"}
                }]
            }
        else:
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Skip if ffmpeg is not present (environment without ffmpeg shouldn't fail the whole suite unexpectedly)
        from shutil import which
        if not which("ffmpeg"):
            raise unittest.SkipTest("ffmpeg not installed")

    def test_end_to_end_with_mock_services(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # create a tiny "mp3" (actually wav container is fine; ffmpeg will read it) but name .mp3
            src = td_path / "src.wav"
            _make_wav(src, seconds=2)
            audio_bytes = src.read_bytes()

            Handler.audio_bytes = audio_bytes
            Handler.show_notes_html = """
            <html><body><h1>Episode 88</h1>
            <h2>Show Notes</h2><p>In this episode:</p>
            <ul><li>Discussed <a href="https://example.com/tool">Tool</a>.</li></ul>
            <h2>Hosts</h2></body></html>
            """

            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                out_dir = td_path / "out"
                config = td_path / "config.toml"
                config.write_text(
                    f"[parakeet]\nurl=\"{base}/v1/audio/transcriptions\"\nmodel=\"parakeet\"\ntimeout=30\n\n"
                    f"[llm]\nprovider=\"openai\"\nmodel=\"test-model\"\nbase_url=\"{base}/v1\"\napi_key=\"\"\ntimeout=30\n\n"
                    f"[output]\ndir=\"{out_dir}\"\n",
                    encoding="utf-8",
                )

                # Patch URL templates so episode 88 resolves to our local server
                with mock.patch("lm_matters.audio.AUDIO_URL_TEMPLATE", base + "/LMP{num}.mp3"), \
                     mock.patch("lm_matters.show_notes.PAGE_URL_TEMPLATE", base + "/{num}/"):
                    rc = lmp.main(["88", "-c", str(config), "--keep-audio"])
                self.assertEqual(rc, 0)

                doc = (out_dir / "LMP88.md").read_text(encoding="utf-8")
                self.assertIn("# LMP88", doc)
                self.assertIn("## Summary", doc)
                self.assertIn("Test summary.", doc)
                self.assertIn("## Show Notes Links", doc)
                self.assertIn("https://example.com/tool", doc)
                self.assertIn("## Full Transcript", doc)
                self.assertIn("Hello from parakeet transcript.", doc)
                self.assertIn("- Processing time:", doc)
                self.assertIn("total", doc)
                self.assertIn("- Audio duration:", doc)
            finally:
                server.shutdown()

    def test_preflight_fails_when_parakeet_down(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "src.wav"
            _make_wav(src, seconds=1)
            config = td_path / "config.toml"
            # point to closed port
            config.write_text(
                "[parakeet]\nurl=\"http://127.0.0.1:1/v1/audio/transcriptions\"\nmodel=\"parakeet\"\n\n"
                "[llm]\nprovider=\"none\"\n\n"
                f"[output]\ndir=\"{td_path/'out'}\"\n",
                encoding="utf-8",
            )
            with mock.patch("lm_matters.audio.AUDIO_URL_TEMPLATE", "http://127.0.0.1:1/LMP{num}.mp3"), \
                 mock.patch("lm_matters.show_notes.PAGE_URL_TEMPLATE", "http://127.0.0.1:1/{num}/"):
                rc = lmp.main(["88", "-c", str(config), "--no-summary"])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
