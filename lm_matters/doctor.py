from __future__ import annotations

import shutil
from dataclasses import dataclass
from typing import Callable

import requests

from .config import Config


@dataclass
class CheckResult:
    name: str
    ok: bool
    message: str
    fatal: bool = False


def _url_healthy(url: str, *, timeout: float = 3.0) -> tuple[bool, str]:
    try:
        r = requests.get(url, timeout=timeout)
    except requests.exceptions.ConnectionError:
        return False, f"connection refused ({url})"
    except requests.exceptions.Timeout:
        return False, f"timed out ({url})"
    except requests.exceptions.RequestException as e:
        return False, f"{e} ({url})"
    # 200 is ideal; 404/405 still proves a server is listening (useful for /health-less APIs)
    if r.status_code < 500:
        return True, f"HTTP {r.status_code} ({url})"
    return False, f"HTTP {r.status_code} ({url})"


def check_ffmpeg() -> CheckResult:
    path = shutil.which("ffmpeg")
    if not path:
        return CheckResult("ffmpeg", False, "ffmpeg not found on PATH. Install ffmpeg (e.g. `dnf install ffmpeg`).", fatal=True)
    return CheckResult("ffmpeg", True, f"found: {path}")


def check_ffprobe() -> CheckResult:
    path = shutil.which("ffprobe")
    if not path:
        return CheckResult("ffprobe", False, "ffprobe not found on PATH. Install ffmpeg (provides ffprobe).", fatal=True)
    return CheckResult("ffprobe", True, f"found: {path}")


def check_parakeet(cfg: Config) -> CheckResult:
    # Derive a health URL from the configured transcription URL.
    base = cfg.parakeet.url
    # common case: .../v1/audio/transcriptions -> .../health
    health = base
    if "/v1/" in base:
        health = base.split("/v1/", 1)[0] + "/health"
    ok, msg = _url_healthy(health)
    if ok:
        return CheckResult("parakeet", True, f"reachable: {msg}")
    # fallback: try the endpoint root
    ok2, msg2 = _url_healthy(base, timeout=3.0)
    if ok2:
        return CheckResult("parakeet", True, f"reachable (no /health): {msg2}")
    return CheckResult(
        "parakeet",
        False,
        f"not reachable: {msg}. Start it (e.g. `docker start parakeet`) and confirm {cfg.parakeet.url} is correct.",
        fatal=True,
    )


def check_llm(cfg: Config) -> CheckResult:
    provider = (cfg.llm.provider or "none").lower().strip()
    if provider in ("none", "off", "disabled"):
        return CheckResult("llm", True, "summary disabled (provider=none)")
    base = cfg.llm.base_url.rstrip("/")
    # try OpenAI-style /models (works for llama.cpp and OpenAI-compatible); for ollama also try /api/tags
    candidates = []
    if provider == "ollama":
        root = base.removesuffix("/v1")
        candidates = [root + "/api/tags", base + "/models"]
    else:
        root = base.removesuffix("/v1")
        candidates = [base + "/models", root + "/v1/models", root + "/health"]
    for url in candidates:
        ok, msg = _url_healthy(url)
        if ok:
            return CheckResult("llm", True, f"reachable ({provider}): {msg}")
    return CheckResult(
        "llm",
        False,
        f"LLM provider '{provider}' not reachable at {cfg.llm.base_url}. "
        f"Start the server (e.g. `llama service start --port 9931`) or set [llm].provider = \"none\" / use --no-summary.",
        fatal=True,  # fail before expensive work / avoid writing broken summaries
    )


def run_preflight(cfg: Config, *, need_llm: bool, emit: Callable[[str], None] = print) -> list[CheckResult]:
    results = [check_ffmpeg(), check_ffprobe(), check_parakeet(cfg)]
    if need_llm:
        results.append(check_llm(cfg))
    else:
        results.append(CheckResult("llm", True, "skipped (--no-summary)"))
    for r in results:
        mark = "OK" if r.ok else ("WARN" if not r.fatal else "FAIL")
        emit(f"  [{mark}] {r.name}: {r.message}")
    return results


def has_fatal(results: list[CheckResult]) -> bool:
    return any((not r.ok and r.fatal) for r in results)
