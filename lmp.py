#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from lm_matters.audio import download_file, resolve_audio_source
from lm_matters.config import load_config
from lm_matters.doctor import check_llm, has_fatal, run_preflight
from lm_matters.document import render_document, write_document
from lm_matters.show_notes import fetch_show_notes
from lm_matters.summarize import summarize
from lm_matters.transcribe import (
    TranscriptionError,
    estimate_transcription_seconds,
    get_duration_seconds,
    to_wav,
    transcribe_file_chunked,
)


class LLMUnavailableError(RuntimeError):
    """Raised when the configured LLM is unreachable so batch processing can pause safely."""


def _fmt_eta(seconds: float | None) -> str:
    if seconds is None or seconds <= 0:
        return "unknown"
    s = int(seconds)
    m, sec = divmod(s, 60)
    if m < 60:
        return f"{m}m {sec:02d}s" if m else f"{sec}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


def _estimate_download(size_bytes: int | None) -> str:
    if not size_bytes or size_bytes <= 0:
        return "unknown"
    mb = size_bytes / 1024 / 1024
    # rough range: 5-30 MB/s typical broadband
    return f"~{_fmt_eta(mb/30)}-{_fmt_eta(mb/5)} for {mb:.0f} MB"


def _head_content_length(url: str) -> int | None:
    import requests
    try:
        r = requests.head(url, timeout=15, allow_redirects=True)
        r.raise_for_status()
        cl = r.headers.get("content-length")
        return int(cl) if cl else None
    except Exception:
        return None


def parse_episode_specs(values: list[str]) -> list[str]:
    """Expand episode specs like 88, 88-90, 88,90,92-95 into a list of strings.

    Non-numeric values (e.g. URLs) are passed through as-is.
    """
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if b < a:
                    a, b = b, a
                items = [str(n) for n in range(a, b + 1)]
            else:
                items = [part]
            for item in items:
                key = item.lower()
                if key in seen:
                    continue
                seen.add(key)
                out.append(item)
    return out


def _cleanup_partial(wav_path: Path, *, keep_chunks: bool, audio_part: Path | None = None) -> None:
    wav_path.unlink(missing_ok=True)
    chunk_dir = wav_path.parent / f".{wav_path.stem}.chunks"
    if chunk_dir.exists() and not keep_chunks:
        for p in chunk_dir.glob("*.wav"):
            p.unlink(missing_ok=True)
        try:
            chunk_dir.rmdir()
        except Exception:
            pass
    if audio_part:
        audio_part.unlink(missing_ok=True)


def process_episode(spec: str, *, cfg, args) -> str:
    """Process one episode. Returns status: ok|skipped|failed."""
    audio_url, slug = resolve_audio_source(spec)
    out_dir = cfg.output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_path = out_dir / f"{slug}.mp3"
    wav_path = out_dir / f"{slug}.wav"
    doc_path = out_dir / f"{slug}.md"

    print(f"Episode:  {slug}")
    print(f"Audio:    {audio_url}")
    print(f"Output:   {doc_path}")

    if doc_path.exists() and not args.force:
        print(f"[skip] {doc_path} already exists (use --force to reprocess).")
        return "skipped"

    ep_match = re.search(r"LMP([0-9]+)", slug, re.I)
    show_notes = fetch_show_notes(ep_match.group(1)) if ep_match else None
    if show_notes:
        print(f"Show notes: {show_notes.page_url} ({len(show_notes.links)} links)")
    else:
        print("Show notes: none found (continuing with transcript only)")

    timings: dict[str, float] = {}
    tx_info = None
    try:
        if args.force or not audio_path.exists():
            size = _head_content_length(audio_url)
            est = _estimate_download(size)
            print(f"[1/4] Downloading audio... (estimate: {est})")
            t0 = time.monotonic()
            download_file(audio_url, audio_path)
            timings["download"] = time.monotonic() - t0
            print(f"      saved {audio_path} ({audio_path.stat().st_size/1024/1024:.1f} MB) in {_fmt_eta(timings['download'])}")
        else:
            print(f"[1/4] Audio already present, skipping download. ({audio_path.stat().st_size/1024/1024:.1f} MB)")

        print(f"[2/4] Converting to 16k mono WAV{' (first %ss)' % args.limit_seconds if args.limit_seconds else ''}...")
        t0 = time.monotonic()
        to_wav(audio_path, wav_path, limit_seconds=args.limit_seconds)
        timings["convert"] = time.monotonic() - t0
        duration = get_duration_seconds(wav_path)
        dur_note = f", { _fmt_eta(duration) } audio" if duration else ""
        print(f"      wav {wav_path} ({wav_path.stat().st_size/1024/1024:.1f} MB{dur_note}) in {_fmt_eta(timings['convert'])}")

        chunk_seconds = max(60, args.chunk_minutes * 60)
        est_tx = estimate_transcription_seconds(duration, chunk_seconds=chunk_seconds)
        print(f"[3/4] Transcribing via Parakeet ({cfg.parakeet.url})... (estimate: {est_tx})")
        t0 = time.monotonic()
        transcript, tx_info = transcribe_file_chunked(
            wav_path,
            cfg.parakeet,
            timeout=getattr(cfg.parakeet, "timeout", 600),
            chunk_seconds=chunk_seconds,
            progress=print,
        )
        timings["transcribe"] = time.monotonic() - t0
        print(f"      transcript length: {len(transcript)} chars in {_fmt_eta(timings['transcribe'])}")

        print("[4/4] Summarizing and writing document...")
        t0 = time.monotonic()
        if args.no_summary:
            summary_md = "## Summary\n\n(Skipped with --no-summary.)\n"
        else:
            llm_check = check_llm(cfg)
            if not llm_check.ok:
                raise LLMUnavailableError(
                    f"LLM unavailable before summary: {llm_check.message}. "
                    "Fix the LLM service or rerun with --no-summary. "
                    "Transcript was completed in memory but no file was written, so the episode will be retried on resume."
                )
            try:
                summary_md = summarize(
                    transcript,
                    episode=slug,
                    audio_url=audio_url,
                    cfg=cfg.llm,
                    show_notes_md=show_notes.markdown() if show_notes else "",
                )
            except Exception as e:
                # If the LLM died mid-run, fail loudly so we don't save a broken summary.
                llm_check_after = check_llm(cfg)
                if not llm_check_after.ok:
                    raise LLMUnavailableError(
                        f"Summary failed because the LLM became unavailable: {e}. "
                        f"Preflight now reports: {llm_check_after.message}. "
                        "No file was written; fix the LLM or rerun with --no-summary, then resume."
                    ) from e
                # Don't lose the transcript if the LLM is reachable but returned a bad response.
                summary_md = (
                    "## Summary\n\n"
                    f"(Summary generation failed: {e})\n\n"
                    "## Highlights\n\n- (not generated)\n\n"
                    "## Tools & Projects Mentioned\n\n- (not generated)\n\n"
                    "## Links\n\n- (not generated)\n"
                )
                print(f"      WARNING: summary failed (LLM reachable): {e}", file=sys.stderr)
        timings["summarize"] = time.monotonic() - t0
        if not args.no_summary:
            print(f"      summary done in {_fmt_eta(timings['summarize'])}")

        content = render_document(
            episode=slug,
            audio_url=audio_url,
            summary_md=summary_md,
            transcript=transcript,
            show_notes=show_notes,
            audio_duration_seconds=duration,
            timings=timings,
            transcription_info=tx_info,
        )
        write_document(doc_path, content)
        print(f"      wrote {doc_path}")

        if not args.keep_audio:
            wav_path.unlink(missing_ok=True)
        _cleanup_partial(wav_path, keep_chunks=args.keep_chunks)

        total = sum(timings.values())
        print(f"Done {slug} in {_fmt_eta(total)}.")
        return "ok"
    except LLMUnavailableError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        _cleanup_partial(wav_path, keep_chunks=args.keep_chunks)
        return "llm_unavailable"
    except TranscriptionError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        _cleanup_partial(wav_path, keep_chunks=args.keep_chunks)
        return "failed"
    except KeyboardInterrupt:
        # clean temp wav/chunks and partial download; keep completed mp3 and completed md
        _cleanup_partial(wav_path, keep_chunks=args.keep_chunks, audio_part=audio_path.with_suffix(audio_path.suffix + ".part"))
        raise
    except Exception:
        _cleanup_partial(wav_path, keep_chunks=args.keep_chunks)
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="lmp",
        description="Download Linux Matters episode(s), transcribe via local Parakeet, and prepend an LLM summary.",
    )
    ap.add_argument("episodes", nargs="+", help="Episode number(s), range(s) like 88-90, or direct audio URL(s)")
    ap.add_argument("-c", "--config", help="Path to config.toml (default: ./config.toml if present)")
    ap.add_argument("--out-dir", help="Output directory (overrides config)")
    ap.add_argument("--limit-seconds", type=int, default=None, help="Only transcribe the first N seconds (for testing)")
    ap.add_argument("--keep-audio", action="store_true", help="Keep downloaded audio / wav files")
    ap.add_argument("--keep-chunks", action="store_true", help="Keep intermediate chunk WAVs (debug)")
    ap.add_argument("--no-summary", action="store_true", help="Skip LLM summarization (prepend a placeholder)")
    ap.add_argument("--force", action="store_true", help="Re-download/re-transcribe even if files exist")
    ap.add_argument("--skip-preflight", action="store_true", help="Skip environment checks (not recommended)")
    ap.add_argument("--chunk-minutes", type=int, default=10, help="Transcription chunk size in minutes for long audio (default: 10)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.out_dir:
        cfg.output.dir = args.out_dir

    specs = parse_episode_specs(args.episodes)
    if not specs:
        print("No episodes specified.", file=sys.stderr)
        return 2

    if not args.skip_preflight:
        print("[0/4] Preflight checks...")
        results = run_preflight(cfg, need_llm=not args.no_summary, emit=print)
        if has_fatal(results):
            print("Preflight failed. Fix the issues above, or pass --skip-preflight to bypass.", file=sys.stderr)
            return 2

    total = len(specs)
    counts = {"ok": 0, "skipped": 0, "failed": 0}
    interrupted = False

    try:
        for i, spec in enumerate(specs, 1):
            if total > 1:
                print(f"\n=== Episode {i}/{total}: {spec} ===")
            try:
                status = process_episode(spec, cfg=cfg, args=args)
            except KeyboardInterrupt:
                interrupted = True
                print("\nInterrupted. Partial temp files cleaned up; downloaded audio/finished transcripts kept. Re-run the same command to resume.", file=sys.stderr)
                break
            counts[status] = counts.get(status, 0) + 1
            if status == "llm_unavailable":
                print("Pausing batch because the configured LLM is unavailable. Start the LLM and rerun the same command to resume, or rerun with --no-summary.", file=sys.stderr)
                break
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted. Re-run the same command to resume; existing outputs are skipped.", file=sys.stderr)

    if total > 1 or counts["failed"] or counts.get("llm_unavailable") or interrupted:
        print(f"\nBatch summary: {counts.get('ok',0)} ok, {counts.get('skipped',0)} skipped, {counts.get('failed',0)} failed, {counts.get('llm_unavailable',0)} paused(llm), {total} requested.")

    if interrupted:
        return 130
    return 1 if (counts.get("failed") or counts.get("llm_unavailable")) else 0


if __name__ == "__main__":
    raise SystemExit(main())
