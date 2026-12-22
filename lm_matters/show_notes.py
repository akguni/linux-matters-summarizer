from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

PAGE_URL_TEMPLATE = "https://linuxmatters.sh/{num}/"

# Boilerplate links common to every episode page (contact/support/social) — not show-note tools.
BOILERPLATE_HOSTS = (
    "linuxmatters.sh",
    "reddit.com",
    "t.me",
    "creativecommons.org",
    "github.com/popey",
    "github.com/marxjohnson",
    "github.com/WimpysWorld",
)


@dataclass
class Link:
    label: str
    url: str


@dataclass
class ShowNotes:
    page_url: str
    title: str = ""
    bullets: list[str] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)

    def markdown(self) -> str:
        lines = []
        if self.title:
            lines.append(f"Title: {self.title}")
        if self.bullets:
            lines.append("Bullet points:")
            lines.extend(f"- {b}" for b in self.bullets)
        if self.links:
            lines.append("Links:")
            lines.extend(f"- {l.label}: {l.url}" if l.label else f"- {l.url}" for l in self.links)
        return "\n".join(lines)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _is_boilerplate(url: str) -> bool:
    return any(host in url for host in BOILERPLATE_HOSTS) or "/cdn-cgi/" in url


def fetch_show_notes(episode_num: str, *, timeout: int = 30) -> ShowNotes | None:
    """Fetch https://linuxmatters.sh/<num>/ and extract the 'Show Notes' bullet list.

    Pattern observed on episode pages:
        <h2>Show Notes</h2>
        <p>In this episode:</p>
        <ul> ... <li>...<a href="...">Tool</a>...</li> ... </ul>
        <p>You can send your feedback via ...</p>  (boilerplate)
    """
    page_url = PAGE_URL_TEMPLATE.format(num=episode_num)
    try:
        r = requests.get(page_url, timeout=timeout)
        r.raise_for_status()
    except requests.RequestException:
        return None

    soup = BeautifulSoup(r.text, "html.parser")
    h1 = soup.find("h1")
    title = _clean(h1.get_text(" ", strip=True)) if h1 else ""
    if title.startswith("404:"):
        return None

    heading = soup.find("h2", string=re.compile(r"Show Notes", re.I))
    if not heading:
        return None

    # First <ul> following the "Show Notes" heading is the episode's notes list.
    ul = None
    for el in heading.find_next_siblings():
        if el.name in ("h1", "h2", "h3"):
            break
        if el.name == "ul":
            ul = el
            break
    if ul is None:
        return None

    bullets = [_clean(li.get_text(" ", strip=True)) for li in ul.find_all("li", recursive=False)]
    bullets = [b for b in bullets if b]

    links: list[Link] = []
    seen: set[str] = set()
    for a in ul.find_all("a", href=True):
        url = urljoin(page_url, a["href"].strip())
        if not url.startswith(("http://", "https://")) or _is_boilerplate(url) or url in seen:
            continue
        seen.add(url)
        links.append(Link(label=_clean(a.get_text(" ", strip=True)), url=url))

    return ShowNotes(page_url=page_url, title=title, bullets=bullets, links=links)
