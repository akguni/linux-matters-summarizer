from __future__ import annotations

import re
from pathlib import Path

import requests

AUDIO_URL_TEMPLATE = "https://audio.linuxmatters.net/LMP{num}.mp3"


def episode_number(value: str | int) -> str:
    """Normalize an episode reference to a zero-padded number string (2+ digits)."""
    if isinstance(value, int):
        n = value
    else:
        s = value.strip()
        m = re.search(r'(\d+)', s)
        if not m:
            raise ValueError(f"Could not parse episode number from: {value!r}")
        n = int(m.group(1))
    if n < 0:
        raise ValueError(f"Invalid episode number: {value!r}")
    return f"{n:02d}" if n < 100 else str(n)


def audio_url_for_episode(value: str | int) -> str:
    return AUDIO_URL_TEMPLATE.format(num=episode_number(value))


def episode_slug(value: str | int) -> str:
    return f"LMP{episode_number(value)}"


def is_url(value: str) -> bool:
    return value.startswith("http://") or value.startswith("https://")


def resolve_audio_source(value: str) -> tuple[str, str]:
    """Return (audio_url, slug) for an episode number or direct URL."""
    if is_url(value):
        url = value
        name = Path(url.split("?", 1)[0]).stem
        slug = name or "episode"
        return url, slug
    slug = episode_slug(value)
    return audio_url_for_episode(value), slug


def download_file(url: str, dest: Path, timeout: int = 300) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        tmp.replace(dest)
    except BaseException:
        # Leave no corrupt partial download behind (Ctrl+C / network error).
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
        raise
    return dest
