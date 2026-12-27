"""Centralized configuration for VeriRAG.

Loads settings from `.env` (via python-dotenv) and process environment variables,
validates thresholds and model parameters with Pydantic v2, and exposes a
singleton `settings` instance.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


def _env_str(key: str, default: str) -> str:
    value = os.getenv(key)
    return value.strip() if value is not None and value.strip() != "" else default


def _env_int(key: str, default: int) -> int:
    value = os.getenv(key)
    if value is None or value.strip() == "":
        return default
    return int(value)


def _env_float(key: str, default: float) -> float:
    value = os.getenv(key)
    if value is None or value.strip() == "":
        return default
    return float(value)


class Settings(BaseModel):
    """Typed application settings for all VeriRAG modules."""

    # --- Application & Server ---
    app_name: str = Field(default_factory=lambda: _env_str("APP_NAME", "VeriRAG"))
    app_version: str = Field(default_factory=lambda: _env_str("APP_VERSION", "0.1.0"))
    env: Literal["development", "staging", "production", "test"] = Field(
        default_factory=lambda: _env_str("ENV", "development")  # type: ignore[arg-type]
    )
    log_level: str = Field(default_factory=lambda: _env_str("LOG_LEVEL", "INFO"))
    api_host: str = Field(default_factory=lambda: _env_str("API_HOST", "0.0.0.0"))
    api_port: int = Field(default_factory=lambda: _env_int("API_PORT", 8000), ge=1, le=65535)
    backend_url: str = Field(default_factory=lambda: _env_str("BACKEND_URL", "http://localhost:8000"))
    data_dir: Path = Field(default_factory=lambda: Path(_env_str("DATA_DIR", "./data")))

    # --- LLM Provider (Generator & Stage 2 Judge) ---
    llm_provider: Literal["gemini", "groq", "mock"] = Field(
        default_factory=lambda: _env_str("LLM_PROVIDER", "gemini")  # type: ignore[arg-type]
    )
    gemini_api_key: str = Field(default_factory=lambda: _env_str("GEMINI_API_KEY", ""))
    gemini_model: str = Field(default_factory=lambda: _env_str("GEMINI_MODEL", "gemini-2.5-flash"))
    groq_api_key: str = Field(default_factory=lambda: _env_str("GROQ_API_KEY", ""))
    groq_model: str = Field(
        default_factory=lambda: _env_str("GROQ_MODEL", "llama-3.3-70b-versatile")
    )
    generator_temperature: float = Field(
        default_factory=lambda: _env_float("GENERATOR_TEMPERATURE", 0.3), ge=0.0, le=2.0
    )
    judge_temperature: float = Field(
        default_factory=lambda: _env_float("JUDGE_TEMPERATURE", 0.0), ge=0.0, le=1.0
    )

    # --- Rate-Limit Resilience & Concurrency (NFR-1) ---
    max_concurrent_requests: int = Field(
        default_factory=lambda: _env_int("MAX_CONCURRENT_REQUESTS", 5), ge=1, le=64
    )
    request_timeout_sec: float = Field(
        default_factory=lambda: _env_float("REQUEST_TIMEOUT_SEC", 30.0), gt=0.0
    )
    max_retries: int = Field(default_factory=lambda: _env_int("MAX_RETRIES", 3), ge=0, le=10)
    retry_backoff_base_sec: float = Field(
        default_factory=lambda: _env_float("RETRY_BACKOFF_BASE_SEC", 1.5), gt=0.0
    )

    # --- Module 1: Ingestion & Hybrid Retrieval ---
    crawl_max_depth: int = Field(default_factory=lambda: _env_int("CRAWL_MAX_DEPTH", 2), ge=0, le=5)
    crawl_max_pages: int = Field(
        default_factory=lambda: _env_int("CRAWL_MAX_PAGES", 25), ge=1, le=500
    )
    crawl_timeout_sec: float = Field(
        default_factory=lambda: _env_float("CRAWL_TIMEOUT_SEC", 15.0), gt=0.0
    )
    chunk_size: int = Field(default_factory=lambda: _env_int("CHUNK_SIZE", 512), ge=64, le=4096)
    chunk_overlap: int = Field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 64), ge=0, le=1024)
    embedding_model: str = Field(
        default_factory=lambda: _env_str("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    retrieval_top_k: int = Field(
        default_factory=lambda: _env_int("RETRIEVAL_TOP_K", 5), ge=1, le=50
    )
    rrf_k: int = Field(default_factory=lambda: _env_int("RRF_K", 60), ge=1)
    dense_weight: float = Field(
        default_factory=lambda: _env_float("DENSE_WEIGHT", 0.5), ge=0.0, le=1.0
    )
    sparse_weight: float = Field(
        default_factory=lambda: _env_float("SPARSE_WEIGHT", 0.5), ge=0.0, le=1.0
    )

    # --- Module 4: Two-Stage Hallucination Detection Thresholds ---
    nli_model: str = Field(
        default_factory=lambda: _env_str("NLI_MODEL", "cross-encoder/nli-deberta-v3-small")
    )
    nli_entailment_threshold: float = Field(
        default_factory=lambda: _env_float("NLI_ENTAILMENT_THRESHOLD", 0.70), ge=0.0, le=1.0
    )
    nli_contradiction_threshold: float = Field(
        default_factory=lambda: _env_float("NLI_CONTRADICTION_THRESHOLD", 0.50), ge=0.0, le=1.0
    )
    semantic_similarity_threshold: float = Field(
        default_factory=lambda: _env_float("SEMANTIC_SIMILARITY_THRESHOLD", 0.45), ge=0.0, le=1.0
    )
    faithfulness_pass_threshold: float = Field(
        default_factory=lambda: _env_float("FAITHFULNESS_PASS_THRESHOLD", 0.80), ge=0.0, le=1.0
    )
    stability_runs: int = Field(default_factory=lambda: _env_int("STABILITY_RUNS", 1), ge=1, le=10)

    # --- Module 3: Black-Box Target Chatbot Connector ---
    target_bot_mode: Literal["mock", "rest"] = Field(
        default_factory=lambda: _env_str("TARGET_BOT_MODE", "mock")  # type: ignore[arg-type]
    )
    target_bot_url: str = Field(
        default_factory=lambda: _env_str("TARGET_BOT_URL", "http://localhost:9000/chat")
    )
    target_bot_api_key: str = Field(default_factory=lambda: _env_str("TARGET_BOT_API_KEY", ""))
    target_bot_timeout_sec: float = Field(
        default_factory=lambda: _env_float("TARGET_BOT_TIMEOUT_SEC", 20.0), gt=0.0
    )

    @model_validator(mode="after")
    def _resolve_and_validate(self) -> Settings:
        if not self.data_dir.is_absolute():
            self.data_dir = (BASE_DIR / self.data_dir).resolve()
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than chunk_size ({self.chunk_size})."
            )
        if self.dense_weight == 0.0 and self.sparse_weight == 0.0:
            raise ValueError("At least one of dense_weight or sparse_weight must be greater than 0.")
        return self

    @property
    def corpus_dir(self) -> Path:
        """Directory storing ingested corpus chunks and vector/BM25 indices."""
        return self.data_dir / "corpus"

    @property
    def datasets_dir(self) -> Path:
        """Directory storing generated synthetic test suites."""
        return self.data_dir / "datasets"

    @property
    def audits_dir(self) -> Path:
        """Directory storing completed audit reports and calibration logs."""
        return self.data_dir / "audits"

    @property
    def effective_llm_provider(self) -> Literal["gemini", "groq", "mock"]:
        """Return active LLM provider, falling back to `mock` when no API key is configured."""
        if self.llm_provider == "gemini" and not self.gemini_api_key:
            return "mock"
        if self.llm_provider == "groq" and not self.groq_api_key:
            return "mock"
        return self.llm_provider

    def ensure_directories(self) -> None:
        """Create local storage subdirectories if they do not exist."""
        for directory in (self.data_dir, self.corpus_dir, self.datasets_dir, self.audits_dir):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings singleton."""
    return Settings()


settings = get_settings()
