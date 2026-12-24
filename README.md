# Linux Matters transcript + summary tool

Download a Linux Matters episode audio file (by episode number), transcribe it with the local
Parakeet server on port 5092, and write a Markdown file with an LLM-generated summary
prepended to the full transcript.

## Requirements

- Python 3.11+ (uses stdlib `tomllib`)
- `ffmpeg` on PATH
- Local Parakeet server at `http://localhost:5092` (`POST /v1/audio/transcriptions`)
- A local or remote OpenAI-compatible chat LLM (default: local llama.cpp server on port 9931)

Install Python dependencies:

```sh
python3 -m pip install -r requirements.txt
```

## Configuration

Copy `config.example.toml` to `config.toml` and edit as needed:

```sh
cp config.example.toml config.toml
```

Key settings:

- `[parakeet].url` — transcription endpoint
- `[llm].provider` — `llamacpp` (local), `ollama` (local), `openai` (remote / OpenAI-compatible), or `none`
- `[llm].model` — model name/alias served by the provider
- `[llm].base_url` — e.g. `http://localhost:9931/v1` for llama.cpp, `https://api.openai.com/v1` for OpenAI
- `[llm].api_key` — prefer env vars `LMP_LLM_API_KEY` or `OPENAI_API_KEY`
- `[output].dir` — where Markdown files are written (default `transcripts/`)

Environment overrides: `LMP_LLM_PROVIDER`, `LMP_LLM_MODEL`, `LMP_LLM_BASE_URL`,
`LMP_LLM_API_KEY`, `OPENAI_API_KEY`, `LMP_LLM_TIMEOUT`, `LMP_PARAKEET_URL`, `LMP_OUTPUT_DIR`.

## Usage

```sh
python3 lmp.py 95                       # full episode
python3 lmp.py 100                      # 3-digit episode number -> LMP100.mp3
python3 lmp.py 88-90                    # range
python3 lmp.py 88,90,92-95              # list + ranges (deduped, in order)
python3 lmp.py 95 --limit-seconds 120   # quick test: first 2 minutes
python3 lmp.py 95 --no-summary          # transcript only
python3 lmp.py 95 --keep-audio          # keep intermediate WAV
python3 lmp.py 95 --force               # re-download/reprocess existing output
python3 lmp.py 95 --chunk-minutes 5     # smaller chunks if Parakeet is unstable
python3 lmp.py 95 --skip-preflight      # bypass environment checks
```

Before processing, the tool runs preflight checks (ffmpeg/ffprobe, Parakeet reachable, LLM reachable) and prints actionable errors. Long episodes are transcribed in chunks (default 10 minutes) to avoid Parakeet crashes/timeouts on large uploads; chunk progress and time estimates are printed, and processing time is recorded in the generated Markdown header. Chunks are spread evenly to avoid a very short trailing chunk, transient Parakeet errors and empty responses are retried, and a chunk with no detected speech (e.g. outro music) is skipped with a warning so the rest of the episode is not lost. If every chunk comes back empty, the tool stops with an actionable error.

For batch runs, existing output files are skipped (so you can rerun the same range to resume). Press `Ctrl+C` to pause gracefully: partial temp WAV/chunk files are cleaned up, completed downloads/transcripts are kept, and the next rerun continues where it left off.

If summarization is enabled but the LLM is unreachable (or becomes unreachable mid-run), the tool stops before writing a broken `Summary generation failed` document and tells you to fix the LLM or rerun with `--no-summary`; rerunning resumes safely.

Audio URL is constructed directly as `https://audio.linuxmatters.net/LMP{n}.mp3`
(zero-padded to at least 2 digits). A direct audio URL can also be passed as the argument.

Show-note links are scraped from `https://linuxmatters.sh/{n}/`, specifically the first
`<ul>` after `<h2>Show Notes</h2>` (which contains `<p>In this episode:</p>` and the
episode's tool/link bullets), excluding site boilerplate links. They are passed to the
LLM so the summary can list tools, their uses, and exact URLs, and are also included
as a `## Show Notes Links` section.

Output: `transcripts/LMP95.md` with the summary at the top and `## Full Transcript` below.

## Local LLM setup (llama.cpp)

With the `llama` CLI from `llama.cpp` installed:

```sh
~/.llama-app/llama download -hf ggml-org/gemma-3-4b-it-GGUF:Q4_K_M --no-mmproj
~/.llama-app/llama service start --port 9931
curl http://localhost:9931/v1/models
```

The service acts as a router and auto-loads the cached model on the first chat request.
Set `[llm].model = "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"` in `config.toml` (matching
the model ID shown by `/v1/models`).
