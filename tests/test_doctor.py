import unittest
from unittest import mock

from lm_matters.config import Config
from lm_matters.doctor import CheckResult, check_ffmpeg, check_llm, check_parakeet, has_fatal


class FakeResp:
    def __init__(self, status_code=200):
        self.status_code = status_code


class DoctorTests(unittest.TestCase):
    def test_ffmpeg_missing(self):
        with mock.patch("lm_matters.doctor.shutil.which", return_value=None):
            r = check_ffmpeg()
        self.assertFalse(r.ok)
        self.assertTrue(r.fatal)
        self.assertIn("Install ffmpeg", r.message)

    def test_parakeet_reachable(self):
        cfg = Config()
        with mock.patch("lm_matters.doctor.requests.get", return_value=FakeResp(200)):
            r = check_parakeet(cfg)
        self.assertTrue(r.ok)

    def test_parakeet_connection_refused(self):
        cfg = Config()
        import requests
        with mock.patch("lm_matters.doctor.requests.get", side_effect=requests.exceptions.ConnectionError("refused")):
            r = check_parakeet(cfg)
        self.assertFalse(r.ok)
        self.assertTrue(r.fatal)
        self.assertIn("docker start parakeet", r.message)

    def test_llm_none_skipped(self):
        cfg = Config()
        cfg.llm.provider = "none"
        r = check_llm(cfg)
        self.assertTrue(r.ok)
        self.assertIn("disabled", r.message)

    def test_llm_unreachable_is_fatal_when_enabled(self):
        cfg = Config()
        cfg.llm.provider = "openai"
        import requests
        with mock.patch("lm_matters.doctor.requests.get", side_effect=requests.exceptions.ConnectionError("refused")):
            r = check_llm(cfg)
        self.assertFalse(r.ok)
        self.assertTrue(r.fatal)
        self.assertIn("--no-summary", r.message)

    def test_has_fatal(self):
        cfg = Config()
        import requests
        with mock.patch("lm_matters.doctor.requests.get", side_effect=requests.exceptions.ConnectionError("refused")):
            bad = check_parakeet(cfg)
        cfg2 = Config(); cfg2.llm.provider = "openai"
        with mock.patch("lm_matters.doctor.requests.get", side_effect=requests.exceptions.ConnectionError("refused")):
            llm_bad = check_llm(cfg2)
        # check_llm is intentionally fatal when enabled; use an explicit warning to test the non-fatal path.
        warn = CheckResult("optional", False, "optional check failed", fatal=False)
        self.assertTrue(has_fatal([bad]))
        self.assertTrue(has_fatal([llm_bad]))
        self.assertTrue(has_fatal([warn, bad]))
        self.assertFalse(has_fatal([warn]))
        self.assertFalse(has_fatal([]))


if __name__ == "__main__":
    unittest.main()
