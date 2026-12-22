import unittest
from unittest import mock

from lm_matters.show_notes import ShowNotes, fetch_show_notes


HTML = b"""
<html><body>
<h1>Scratching Your Own Itch</h1>
<h2>Show Notes</h2>
<p>In this episode:</p>
<ul>
  <li>Martin made <a href="https://github.com/wimpysworld/haberdasher">Haberdasher</a> to
      <a href="https://apt.wimpys.world">publish packages</a>.</li>
  <li>Alan used <a href="https://addons.mozilla.org/en-US/firefox/addon/exify/">Exify</a>.</li>
</ul>
<p>You can send feedback via <a href="https://linuxmatters.sh/contact/">Contact</a></p>
<ul><li><a href="https://linuxmatters.sh/telegram">Telegram</a></li></ul>
<h2>Hosts</h2>
</body></html>
"""


class FakeResp:
    status_code = 200
    text = HTML.decode()
    def raise_for_status(self): return None


class ShowNotesTests(unittest.TestCase):
    def test_fetch_show_notes_extracts_first_ul_links_only(self):
        with mock.patch("lm_matters.show_notes.requests.get", return_value=FakeResp()):
            sn = fetch_show_notes("95")
        self.assertIsInstance(sn, ShowNotes)
        self.assertEqual(sn.title, "Scratching Your Own Itch")
        self.assertEqual(len(sn.bullets), 2)
        urls = [l.url for l in sn.links]
        self.assertEqual(urls, [
            "https://github.com/wimpysworld/haberdasher",
            "https://apt.wimpys.world",
            "https://addons.mozilla.org/en-US/firefox/addon/exify/",
        ])
        # boilerplate excluded
        self.assertTrue(all("linuxmatters.sh" not in u for u in urls))

    def test_fetch_show_notes_404_title_returns_none(self):
        class R(FakeResp):
            text = "<html><body><h1>404: You are beyond the borders</h1></body></html>"
        with mock.patch("lm_matters.show_notes.requests.get", return_value=R()):
            self.assertIsNone(fetch_show_notes("999"))

    def test_fetch_show_notes_network_error_returns_none(self):
        import requests
        with mock.patch("lm_matters.show_notes.requests.get", side_effect=requests.exceptions.Timeout("nope")):
            self.assertIsNone(fetch_show_notes("95"))


if __name__ == "__main__":
    unittest.main()
