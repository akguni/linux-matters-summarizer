from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .show_notes import ShowNotes


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    s = int(max(0, round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {sec:02d}s ({s}s)"
    if m:
        return f"{m}m {sec:02d}s ({s}s)"
    return f"{sec}s"


def render_document(
    *,
    episode: str,
    audio_url: str,
    summary_md: str,
    transcript: str,
    show_notes: ShowNotes | None = None,
    audio_duration_seconds: float | None = None,
    timings: dict[str, float] | None = None,
    transcription_info: dict | None = None,
) -> str:
    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    summary_md = summary_md.strip()
    transcript = transcript.strip()
    header = [
        f"# {episode}",
        "",
        f"- Audio: {audio_url}",
    ]
    if show_notes:
        header.append(f"- Show notes: {show_notes.page_url}")
    if audio_duration_seconds is not None:
        header.append(f"- Audio duration: {_fmt_duration(audio_duration_seconds)}")
    if timings:
        parts = [f"{k} {_fmt_duration(v)}" for k, v in timings.items()]
        total = sum(timings.values())
        parts.append(f"total {_fmt_duration(total)}")
        header.append(f"- Processing time: {', '.join(parts)}")
    if transcription_info:
        chunks = transcription_info.get("chunks")
        if chunks:
            line = f"- Transcription: {chunks} chunk(s)"
            if transcription_info.get("chunk_seconds"):
                line += f" x {int(transcription_info['chunk_seconds']/60)} min"
            if transcription_info.get("empty_chunks"):
                line += f" ({transcription_info['empty_chunks']} empty chunk(s) skipped)"
            header.append(line)
    header += [f"- Generated: {now}", ""]

    notes_section = ""
    if show_notes and show_notes.links:
        lines = ["## Show Notes Links", ""]
        lines.extend(f"- [{l.label or l.url}]({l.url})" if l.label else f"- {l.url}" for l in show_notes.links)
        notes_section = "\n".join(lines) + "\n\n"

    return (
        "\n".join(header)
        + "\n"
        + f"{summary_md}\n\n"
        + notes_section
        + f"## Full Transcript\n\n"
        + f"{transcript}\n"
    )


def write_document(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path
