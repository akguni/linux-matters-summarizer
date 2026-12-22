import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lm_matters.config import load_config


class ConfigTests(unittest.TestCase):
    def test_defaults_when_no_file(self):
        with tempfile.TemporaryDirectory() as td:
            old = os.getcwd()
            os.chdir(td)
            try:
                with mock.patch.dict(os.environ, {}, clear=False):
                    # clear relevant env vars
                    for k in list(os.environ):
                        if k.startswith("LMP_") or k == "OPENAI_API_KEY":
                            os.environ.pop(k, None)
                    cfg = load_config()
            finally:
                os.chdir(old)
        self.assertEqual(cfg.parakeet.url, "http://localhost:5092/v1/audio/transcriptions")
        self.assertEqual(cfg.parakeet.timeout, 600)
        self.assertEqual(cfg.llm.provider, "llamacpp")
        self.assertEqual(cfg.output.dir, "transcripts")
        self.assertIsNone(cfg.config_path)

    def test_loads_toml_and_env_override(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.toml"
            p.write_text(
                '[parakeet]\nurl="http://x:1/t"\nmodel="p"\ntimeout=42\n\n'
                '[llm]\nprovider="openai"\nmodel="gpt"\nbase_url="https://api.example/v1"\napi_key="k"\ntimeout=7\n\n'
                '[output]\ndir="out"\n',
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"LMP_LLM_PROVIDER": "ollama", "OPENAI_API_KEY": "secret"}, clear=False):
                cfg = load_config(p)
        self.assertEqual(cfg.parakeet.url, "http://x:1/t")
        self.assertEqual(cfg.parakeet.timeout, 42)
        self.assertEqual(cfg.llm.provider, "ollama")  # env override
        self.assertEqual(cfg.llm.api_key, "secret")   # env override
        self.assertEqual(cfg.llm.timeout, 7)
        self.assertEqual(cfg.output.dir, "out")
        self.assertEqual(cfg.config_path, p.resolve())

    def test_output_dir_relative_to_config(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.toml"
            p.write_text('[output]\ndir="transcripts"\n', encoding="utf-8")
            cfg = load_config(p)
            self.assertEqual(cfg.output_dir(), Path(td) / "transcripts")


if __name__ == "__main__":
    unittest.main()
