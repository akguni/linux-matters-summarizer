from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import requests

from .config import ParakeetConfig


class TranscriptionError(RuntimeError):
    """Actionable transcription failure."""


def ensure_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise TranscriptionError(
            "ffmpeg was not found on PATH. Install it (e.g. `dnf install ffmpeg` / `apt install ffmpeg`) "
            "and make sure `ffmpeg` and `ffprobe` are available."
        )
    return path


def ensure_ffprobe() -> str:
    path = shutil.which("ffprobe")
    if not path:
        raise TranscriptionError(
            "ffprobe was not found on PATH. It is usually installed with ffmpeg "
            "(e.g. `dnf install ffmpeg` / `apt install ffmpeg`)."
        )
    return path


def get_duration_seconds(src: Path) -> float | None:
    """Return media duration in seconds, or None if it cannot be determined."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    cmd = [
        ffprobe, "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(src),
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except (subprocess.CalledProcessError, OSError):
        return None
    try:
        value = float(proc.stdout.strip())
    except ValueError:
        return None
    return value if value > 0 else None


def to_wav(src: Path, wav: Path, *, limit_seconds: int | None = None) -> Path:
    ensure_ffmpeg()
    wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
    ]
    if limit_seconds:
        cmd += ["-t", str(limit_seconds)]
    cmd += ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as e:
        raise TranscriptionError(
            "ffmpeg could not be executed. Install ffmpeg and ensure it is on PATH."
        ) from e
    except subprocess.CalledProcessError as e:
        raise TranscriptionError(
            f"ffmpeg failed to convert {src.name} to WAV. "
            f"Check that the input file is a valid audio file. (exit {e.returncode})"
        ) from e
    return wav


def _extract_text(data: object) -> str:
    if not isinstance(data, dict):
        raise TranscriptionError(f"Unexpected transcription response type: {type(data).__name__}")
    for key in ("text", "transcript", "transcription"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    segments = data.get("segments")
    if isinstance(segments, list):
        parts = [s.get("text", "").strip() for s in segments if isinstance(s, dict)]
        joined = " ".join(p for p in parts if p).strip()
        if joined:
            return joined
    raise TranscriptionError(f"Unexpected transcription response shape: {json.dumps(data)[:500]}")


def _post_transcription(wav: Path, cfg: ParakeetConfig, timeout: int) -> dict:
    try:
        with open(wav, "rb") as f:
            r = requests.post(
                cfg.url,
                files={"file": (wav.name, f, "audio/wav")},
                data={"model": cfg.model},
                timeout=timeout,
            )
    except requests.exceptions.ConnectionError as e:
        msg = str(e)
        # RemoteDisconnected / server closed connection mid-request is the common "parakeet crashed" case.
        if "Remote end closed connection" in msg or "Connection aborted" in msg:
            raise TranscriptionError(
                f"Parakeet closed the connection while transcribing {wav.name} "
                f"({wav.stat().st_size / 1024 / 1024:.1f} MB). "
                "This usually means the Parakeet server crashed or ran out of memory on a large/long file. "
                "Check `docker logs parakeet` and `docker ps -a` (restart with `docker start parakeet` if needed). "
                "Workarounds: rerun with a smaller chunk via --limit-seconds for testing, or process a shorter episode; "
                "if it keeps happening, increase container memory or use chunked transcription."
            ) from e
        raise TranscriptionError(
            f"Could not connect to Parakeet at {cfg.url}. "
            "Is the container running? Check `docker ps` and start it with `docker start parakeet` "
            "(or run the parakeet container). Also verify [parakeet].url in config.toml."
        ) from e
    except requests.exceptions.Timeout as e:
        raise TranscriptionError(
            f"Transcription request to {cfg.url} timed out after {timeout}s for {wav.name}. "
            "The file may be too long for the current timeout. Increase the timeout, "
            "or use chunked transcription / --limit-seconds."
        ) from e
    except requests.exceptions.RequestException as e:
        raise TranscriptionError(f"Transcription request to {cfg.url} failed: {e}") from e

    if r.status_code >= 400:
        detail = r.text[:500].strip()
        hint = ""
        if r.status_code in (404,):
            hint = " Check [parakeet].url in config.toml (expected an OpenAI-compatible /v1/audio/transcriptions endpoint)."
        elif r.status_code in (502, 503):
            hint = " Parakeet may be starting up or unhealthy; check `docker logs parakeet`."
        raise TranscriptionError(
            f"Parakeet returned HTTP {r.status_code} for {wav.name}: {detail}.{hint}"
        )
    try:
        data = r.json()
    except ValueError as e:
        raise TranscriptionError(
            f"Parakeet returned non-JSON response (HTTP {r.status_code}): {r.text[:300]}"
        ) from e
    if not isinstance(data, dict):
        raise TranscriptionError(f"Unexpected Parakeet response: {data!r}"[:500])
    return data


def transcribe_file(wav: Path, cfg: ParakeetConfig, timeout: int = 600) -> str:
    """Transcribe a single WAV file via Parakeet."""
    data = _post_transcription(wav, cfg, timeout)
    return _extract_text(data)


def split_wav(src: Path, *, chunk_seconds: int, out_dir: Path) -> list[Path]:
    """Split WAV into chunk_seconds segments using ffmpeg. Returns chunk paths."""
    ensure_ffmpeg()
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / f"{src.stem}.chunk-%03d.wav"
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-f", "segment",
        "-segment_time", str(chunk_seconds),
        "-reset_timestamps", "1",
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        str(pattern),
    ]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise TranscriptionError(f"ffmpeg failed to split {src.name} into chunks (exit {e.returncode})") from e
    chunks = sorted(out_dir.glob(f"{src.stem}.chunk-*.wav"))
    if not chunks:
        raise TranscriptionError(f"ffmpeg produced no chunks for {src.name}")
    return chunks


def estimate_transcription_seconds(duration_seconds: float | None, chunk_seconds: int = 600) -> str:
    """Human estimate for transcription time; conservative CPU-bound guess."""
    if not duration_seconds or duration_seconds <= 0:
        return "unknown (duration unavailable)"
    # Parakeet int8 on CPU is often around 0.1-0.5x realtime depending on hardware; be conservative.
    low = duration_seconds * 0.10
    high = duration_seconds * 0.50
    # chunking overhead is small
    def fmt(s: float) -> str:
        s = int(max(s, 1))
        if s < 90:
            return f"{s}s"
        m, sec = divmod(s, 60)
        if m < 90:
            return f"{m}m{sec:02d}s"
        h, m = divmod(m, 60)
        return f"{h}h{m:02d}m"
    chunks = math.ceil(duration_seconds / chunk_seconds)
    chunk_note = f", {chunks} chunks of ~{int(chunk_seconds/60)} min" if chunks > 1 else ""
    return f"~{fmt(low)}-{fmt(high)} (rough CPU estimate for {fmt(duration_seconds)} audio{chunk_note})"


def transcribe_file_chunked(
    wav: Path,
    cfg: ParakeetConfig,
    *,
    timeout: int = 600,
    chunk_seconds: int = 600,
    progress=None,
) -> tuple[str, dict]:
    """Transcribe WAV, chunking long files to avoid Parakeet crashes/timeouts.

    Returns (text, info) where info contains timing/chunk metadata.
    """
    duration = get_duration_seconds(wav)
    # Only chunk if we know it's long, or if file is large (>50MB) as fallback.
    size_mb = wav.stat().st_size / 1024 / 1024
    should_chunk = (duration is not None and duration > chunk_seconds * 1.2) or (duration is None and size_mb > 50)

    started = time.monotonic()
    if not should_chunk:
        if progress:
            progress(f"      transcribing single file ({size_mb:.1f} MB)...")
        text = transcribe_file(wav, cfg, timeout=timeout)
        elapsed = time.monotonic() - started
        return text, {"chunks": 1, "duration_seconds": duration, "elapsed_seconds": elapsed, "chunk_seconds": chunk_seconds}

    chunks = split_wav(wav, chunk_seconds=chunk_seconds, out_dir=wav.parent / f".{wav.stem}.chunks")
    if progress:
        progress(f"      split into {len(chunks)} chunks (~{int(chunk_seconds/60)} min each), transcribing sequentially...")
    texts: list[str] = []
    try:
        for i, chunk in enumerate(chunks, 1):
            c_started = time.monotonic()
            if progress:
                c_dur = get_duration_seconds(chunk)
                dur_note = f", {int(c_dur)}s" if c_dur else ""
                progress(f"      [chunk {i}/{len(chunks)}] {chunk.name} ({chunk.stat().st_size/1024/1024:.1f} MB{dur_note})...")
            data = _post_transcription(chunk, cfg, timeout)
            texts.append(_extract_text(data))
            if progress:
                progress(f"      [chunk {i}/{len(chunks)}] done in {time.monotonic()-c_started:.1f}s")
    finally:
        for chunk in chunks:
            chunk.unlink(missing_ok=True)
        try:
            chunks[0].parent.rmdir()
        except Exception:
            pass

    elapsed = time.monotonic() - started
    text = "\n".join(t for t in texts if t).strip()
    if not text:
        raise TranscriptionError("Parakeet returned empty transcripts for all chunks.")
    return text, {"chunks": len(chunks), "duration_seconds": duration, "elapsed_seconds": elapsed, "chunk_seconds": chunk_seconds}
