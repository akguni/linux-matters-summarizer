import unittest
from unittest import mock

import lmp


class CliTests(unittest.TestCase):
    def test_parse_episode_specs(self):
        self.assertEqual(lmp.parse_episode_specs(["88-90"]), ["88", "89", "90"])
        self.assertEqual(lmp.parse_episode_specs(["88,90,92-93"]), ["88", "90", "92", "93"])
        self.assertEqual(lmp.parse_episode_specs(["90-88", "89"]), ["88", "89", "90"])
        self.assertEqual(lmp.parse_episode_specs(["https://x/a.mp3"]), ["https://x/a.mp3"])

    def test_main_skips_existing_output(self):
        # existing md and no --force => skipped, no processing
        with mock.patch("lmp.load_config") as mcfg, \
             mock.patch("lmp.run_preflight", return_value=[]), \
             mock.patch("lmp.has_fatal", return_value=False), \
             mock.patch("lmp.fetch_show_notes", return_value=None), \
             mock.patch("lmp.resolve_audio_source", return_value=("http://x/LMP88.mp3", "LMP88")), \
             mock.patch("lmp.download_file") as mdown, \
             mock.patch("lmp.to_wav") as mwav, \
             mock.patch("lmp.transcribe_file_chunked") as mtx:
            cfg = mock.Mock()
            cfg.output_dir.return_value = mock.MagicMock()
            # make (out_dir / "LMP88.md").exists() -> True
            doc = mock.MagicMock()
            doc.exists.return_value = True
            cfg.output_dir.return_value.__truediv__.return_value = doc
            mcfg.return_value = cfg
            rc = lmp.main(["88", "--skip-preflight"])
        self.assertEqual(rc, 0)
        mdown.assert_not_called()
        mwav.assert_not_called()
        mtx.assert_not_called()

    def test_main_batch_continues_after_failure(self):
        calls = []
        def fake_process(spec, *, cfg, args):
            calls.append(spec)
            return "failed" if spec == "89" else "ok"
        with mock.patch("lmp.load_config") as mcfg, \
             mock.patch("lmp.run_preflight", return_value=[]), \
             mock.patch("lmp.has_fatal", return_value=False), \
             mock.patch("lmp.process_episode", side_effect=fake_process):
            cfg = mock.Mock(); mcfg.return_value = cfg
            rc = lmp.main(["88-90", "--skip-preflight"])
        self.assertEqual(calls, ["88", "89", "90"])
        self.assertEqual(rc, 1)

    def test_main_pauses_when_llm_unavailable(self):
        calls = []
        def fake_process(spec, *, cfg, args):
            calls.append(spec)
            return "llm_unavailable" if spec == "89" else "ok"
        with mock.patch("lmp.load_config") as mcfg, \
             mock.patch("lmp.run_preflight", return_value=[]), \
             mock.patch("lmp.has_fatal", return_value=False), \
             mock.patch("lmp.process_episode", side_effect=fake_process):
            cfg = mock.Mock(); mcfg.return_value = cfg
            rc = lmp.main(["88-90", "--skip-preflight"])
        self.assertEqual(calls, ["88", "89"])  # pauses before 90
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
