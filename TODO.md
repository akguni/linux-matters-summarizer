# TODO

Ideas and improvements to implement later.

## Batch processing / pause-resume — done (basic)

- [x] Accept multiple episodes and ranges (`88-90`, `88,90,92-95`), deduped, in order.
- [x] Skip existing output `.md` files so reruns resume a batch.
- [x] Handle `Ctrl+C` gracefully: clean temp WAV/chunks/partial downloads, keep completed outputs.
- [ ] Optional: `--continue-on-error` / `--stop-on-error` flag (currently continues past per-episode failures and reports a batch summary).

## Speaker-labeled transcripts (diarization) — parked

**Problem:** The full transcript is currently a single undiarized block of text, which is hard to scan.

**Goal:** Format the transcript as speaker turns, e.g.:

- **Speaker 1:** ...
- **Speaker 2:** ...

Then optionally replace `Speaker N` with real names.

**Possible approach:**

- [ ] Get timestamped transcript segments (not just one `text` block). Plain Parakeet/Whisper ASR does not identify speakers; it only transcribes.
- [ ] Add speaker diarization ("who spoke when") using a tool such as WhisperX (faster-whisper + alignment + pyannote) or pyannote.audio separately, producing speaker IDs per time range.
- [ ] Merge ASR segments with diarization turns by timestamp overlap. When using chunked transcription, offset segment timestamps by each chunk's start time.
- [ ] Render the transcript as speaker-labeled bullets/blocks (`Speaker 1`, `Speaker 2`, ...).
- [ ] Add an LLM post-pass to map `Speaker N` to real names using show notes / episode intro context (Linux Matters hosts: Alan Pope, Mark Johnson, Martin Wimpress), only when confident; keep `Speaker N` otherwise.
- [ ] Expose as an optional flag (e.g. `--diarize`) and keep the current Parakeet-only path as the default/fallback.

**Notes / caveats:**

- pyannote models are gated on Hugging Face (requires `HF_TOKEN` and one-time model license acceptance).
- Diarization adds setup/compute and can be imperfect (crosstalk, similar voices).
- A Whisper/faster-whisper backend that exposes timestamped segments would be the easiest base for this; the current Parakeet OpenAI-style endpoint returns only `text`.
