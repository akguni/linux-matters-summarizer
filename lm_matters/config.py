from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _get(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


@dataclass
class ParakeetConfig:
    url: str = "http://localhost:5092/v1/audio/transcriptions"
    model: str = "parakeet"
    timeout: int = 600


@dataclass
class LLMConfig:
    provider: str = "llamacpp"  # llamacpp | ollama | openai | none
    model: str = "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"
    base_url: str = "http://localhost:9931/v1"
    api_key: str = ""
    timeout: int = 600


@dataclass
class OutputConfig:
    dir: str = "transcripts"


@dataclass
class Config:
    parakeet: ParakeetConfig = field(default_factory=ParakeetConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    config_path: Path | None = None

    @property
    def base_dir(self) -> Path:
        return self.config_path.parent if self.config_path else Path.cwd()

    def output_dir(self) -> Path:
        p = Path(self.output.dir)
        return p if p.is_absolute() else (self.base_dir / p)


def load_config(path: str | Path | None = None) -> Config:
    candidates: list[Path] = []
    if path:
        candidates.append(Path(path))
    else:
        candidates.append(Path.cwd() / "config.toml")
        candidates.append(Path.home() / ".config" / "linux-matters" / "config.toml")

    config_path: Path | None = None
    data: dict[str, Any] = {}
    for c in candidates:
        if c.is_file():
            config_path = c.resolve()
            with open(c, "rb") as f:
                data = tomllib.load(f)
            break

    cfg = Config(
        parakeet=ParakeetConfig(
            url=_get(data, "parakeet", "url", default="http://localhost:5092/v1/audio/transcriptions"),
            model=_get(data, "parakeet", "model", default="parakeet"),
            timeout=int(_get(data, "parakeet", "timeout", default=600)),
        ),
        llm=LLMConfig(
            provider=_get(data, "llm", "provider", default="llamacpp"),
            model=_get(data, "llm", "model", default="ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"),
            base_url=_get(data, "llm", "base_url", default="http://localhost:9931/v1"),
            api_key=_get(data, "llm", "api_key", default=""),
            timeout=int(_get(data, "llm", "timeout", default=600)),
        ),
        output=OutputConfig(
            dir=_get(data, "output", "dir", default="transcripts"),
        ),
        config_path=config_path,
    )

    # Environment overrides (useful for secrets / quick switching)
    cfg.llm.provider = os.getenv("LMP_LLM_PROVIDER", cfg.llm.provider)
    cfg.llm.model = os.getenv("LMP_LLM_MODEL", cfg.llm.model)
    cfg.llm.base_url = os.getenv("LMP_LLM_BASE_URL", cfg.llm.base_url)
    cfg.llm.api_key = os.getenv("LMP_LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or cfg.llm.api_key
    if os.getenv("LMP_LLM_TIMEOUT"):
        cfg.llm.timeout = int(os.environ["LMP_LLM_TIMEOUT"])
    cfg.parakeet.url = os.getenv("LMP_PARAKEET_URL", cfg.parakeet.url)
    cfg.parakeet.model = os.getenv("LMP_PARAKEET_MODEL", cfg.parakeet.model)
    if os.getenv("LMP_PARAKEET_TIMEOUT"):
        cfg.parakeet.timeout = int(os.environ["LMP_PARAKEET_TIMEOUT"])
    cfg.output.dir = os.getenv("LMP_OUTPUT_DIR", cfg.output.dir)

    return cfg
