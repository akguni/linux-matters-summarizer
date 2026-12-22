from __future__ import annotations

import json
from dataclasses import dataclass

import requests

from .config import LLMConfig


SUMMARY_PROMPT = """You are writing show notes for the "Linux Matters" podcast.
Given the episode transcript (may be partial/noisy ASR) and the official show notes
(when available), produce a concise markdown summary with these sections:

## Summary
(2-4 sentence overview)

## Highlights
- 3-7 bullet points of the most important/interesting things discussed

## Tools & Projects Mentioned
For each tool/project mentioned in the transcript or show notes, include a bullet in this format:
- **Name** — what it is / how it was used. Link: <exact URL from show notes, or "not mentioned">

## Links
- List the exact URLs/addresses from the show notes, plus any mentioned in the transcript (one per line). Only write "- (none mentioned)" if there are truly no URLs; do not add it otherwise.

Rules:
- Be factual; do not invent tool names or URLs. Use exact URLs from the show notes when available.
- Prefer names, descriptions and links from the show notes; use the transcript for extra detail on how tools were used.
- Keep it compact and useful.

Episode: {episode}
Audio URL: {audio_url}

SHOW NOTES:
{show_notes}

TRANSCRIPT:
{transcript}
"""


def _ollama_base(base_url: str) -> str:
    # Accept either http://host:11434 or http://host:11434/v1
    return base_url.rstrip("/").removesuffix("/v1")


def summarize_ollama(transcript: str, *, episode: str, audio_url: str, cfg: LLMConfig, show_notes_md: str = "") -> str:
    base = _ollama_base(cfg.base_url)
    url = base + "/api/chat"
    payload = {
        "model": cfg.model,
        "stream": False,
        "messages": [
            {"role": "system", "content": "You produce accurate, compact markdown show-note summaries."},
            {"role": "user", "content": SUMMARY_PROMPT.format(episode=episode, audio_url=audio_url, show_notes=show_notes_md or "(none)", transcript=transcript)},
        ],
        "options": {"temperature": 0.2},
    }
    r = requests.post(url, json=payload, timeout=cfg.timeout)
    r.raise_for_status()
    data = r.json()
    msg = (data.get("message") or {}).get("content")
    if not isinstance(msg, str) or not msg.strip():
        raise RuntimeError(f"Unexpected Ollama response: {data!r}"[:500])
    return msg.strip()


def _openai_base(base_url: str) -> str:
    base = base_url.rstrip("/")
    # allow giving http://host:11434 (ollama openai compat) or full /v1
    if base.endswith("/v1"):
        return base
    return base + "/v1"


def summarize_openai(transcript: str, *, episode: str, audio_url: str, cfg: LLMConfig, show_notes_md: str = "") -> str:
    base = _openai_base(cfg.base_url)
    url = base + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    payload = {
        "model": cfg.model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "You produce accurate, compact markdown show-note summaries."},
            {"role": "user", "content": SUMMARY_PROMPT.format(episode=episode, audio_url=audio_url, show_notes=show_notes_md or "(none)", transcript=transcript)},
        ],
    }
    r = requests.post(url, headers=headers, json=payload, timeout=cfg.timeout)
    r.raise_for_status()
    data = r.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Unexpected OpenAI response: {data!r}"[:500])
    msg = ((choices[0] or {}).get("message") or {}).get("content")
    if not isinstance(msg, str) or not msg.strip():
        raise RuntimeError(f"Unexpected OpenAI response: {data!r}"[:500])
    return msg.strip()


def summarize(transcript: str, *, episode: str, audio_url: str, cfg: LLMConfig, show_notes_md: str = "") -> str:
    provider = (cfg.provider or "none").lower().strip()
    if provider in ("none", "off", "disabled"):
        return (
            "## Summary\n\n"
            "(Summary disabled: set [llm].provider in config.toml to 'ollama' or 'openai'.)\n\n"
            "## Highlights\n\n- (not generated)\n\n"
            "## Tools & Projects Mentioned\n\n- (not generated)\n\n"
            "## Links\n\n- (not generated)\n"
        )
    if provider == "ollama":
        return summarize_ollama(transcript, episode=episode, audio_url=audio_url, cfg=cfg, show_notes_md=show_notes_md)
    if provider in ("openai", "openai-compatible", "openai_compatible", "llamacpp", "llama.cpp", "llama"):
        # llama.cpp's server exposes an OpenAI-compatible /v1/chat/completions API
        return summarize_openai(transcript, episode=episode, audio_url=audio_url, cfg=cfg, show_notes_md=show_notes_md)
    raise ValueError(
        f"Unknown LLM provider: {cfg.provider!r} (use 'llamacpp', 'ollama', 'openai', or 'none')"
    )
