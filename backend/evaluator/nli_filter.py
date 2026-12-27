"""Stage 1 evaluator: fast semantic entailment & contradiction filter using Cross-Encoder NLI."""

from __future__ import annotations

import logging
import math
import re
import threading
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from backend.config import settings
from backend.schemas import DocumentChunk, NLIOutcome

logger = logging.getLogger(__name__)


class NLIScoreResult(BaseModel):
    """Normalized Stage 1 NLI probabilities for a chatbot response against ground truth."""

    entailment_score: float = Field(..., ge=0.0, le=1.0)
    contradiction_score: float = Field(..., ge=0.0, le=1.0)
    neutral_score: float = Field(..., ge=0.0, le=1.0)
    label: NLIOutcome
    best_chunk_id: str | None = None


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities along the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


class NLIFilter:
    """Lightweight Cross-Encoder NLI filter (`cross-encoder/nli-deberta-v3-small`)."""

    def __init__(
        self,
        model_name: str | None = None,
        entailment_threshold: float | None = None,
        contradiction_threshold: float | None = None,
        cross_encoder: Any | None = None,
    ) -> None:
        self.model_name = model_name or settings.nli_model
        self.entailment_threshold = (
            settings.nli_entailment_threshold
            if entailment_threshold is None
            else entailment_threshold
        )
        self.contradiction_threshold = (
            settings.nli_contradiction_threshold
            if contradiction_threshold is None
            else contradiction_threshold
        )
        self._model = cross_encoder
        self._load_failed = False
        self._load_lock = threading.Lock()

    @property
    def model(self) -> Any | None:
        """Lazily load the HuggingFace CrossEncoder NLI model (thread-safe)."""
        if self._model is None and not self._load_failed:
            with self._load_lock:
                if self._model is None and not self._load_failed:
                    try:
                        from sentence_transformers import CrossEncoder

                        logger.info("Loading Stage 1 NLI CrossEncoder: %s", self.model_name)
                        self._model = CrossEncoder(self.model_name)
                    except Exception as exc:
                        logger.warning(
                            "Unable to load NLI CrossEncoder '%s' (%s); using lexical heuristic fallback.",
                            self.model_name,
                            exc,
                        )
                        self._load_failed = True
        return self._model

    def _resolve_label_indices(self) -> tuple[int, int, int]:
        """Inspect model `id2label` mapping to locate (contradiction, entailment, neutral) indices."""
        default = (0, 1, 2)  # standard for cross-encoder/nli-deberta-v3-small
        model_obj = getattr(self._model, "model", None)
        config = getattr(model_obj, "config", None)
        id2label = getattr(config, "id2label", None)
        if not isinstance(id2label, dict):
            return default

        idx_contra, idx_entail, idx_neutral = default
        for idx, name in id2label.items():
            lowered = str(name).lower()
            int_idx = int(idx)
            if "contradict" in lowered:
                idx_contra = int_idx
            elif "entail" in lowered:
                idx_entail = int_idx
            elif "neutral" in lowered:
                idx_neutral = int_idx
        return idx_contra, idx_entail, idx_neutral

    def _heuristic_score(
        self,
        chunks: list[DocumentChunk],
        bot_response: str,
    ) -> NLIScoreResult:
        """Deterministic lexical-overlap fallback when CrossEncoder weights are unavailable."""
        resp_tokens = set(re.findall(r"\b[a-z0-9]{3,}\b", bot_response.lower()))
        if not resp_tokens or not chunks:
            return NLIScoreResult(
                entailment_score=0.0,
                contradiction_score=0.0,
                neutral_score=1.0,
                label="NEUTRAL",
            )

        best_overlap = 0.0
        best_chunk_id: str | None = None
        for chunk in chunks:
            chunk_tokens = set(re.findall(r"\b[a-z0-9]{3,}\b", chunk.text.lower()))
            if not chunk_tokens:
                continue
            overlap = len(resp_tokens & chunk_tokens) / len(resp_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_chunk_id = chunk.chunk_id

        entail = round(min(1.0, best_overlap), 4)
        neutral = round(max(0.0, 1.0 - entail), 4)
        label: NLIOutcome = "ENTAILMENT" if entail >= self.entailment_threshold else "NEUTRAL"
        return NLIScoreResult(
            entailment_score=entail,
            contradiction_score=0.0,
            neutral_score=neutral,
            label=label,
            best_chunk_id=best_chunk_id,
        )

    def score_entailment(
        self,
        ground_truth_chunks: list[DocumentChunk],
        bot_response: str,
    ) -> NLIScoreResult:
        """Score entailment vs. contradiction between retrieved ground-truth chunks and `bot_response`."""
        if not bot_response or not bot_response.strip() or not ground_truth_chunks:
            return NLIScoreResult(
                entailment_score=0.0,
                contradiction_score=0.0,
                neutral_score=1.0,
                label="NEUTRAL",
            )

        model = self.model
        if model is None:
            return self._heuristic_score(ground_truth_chunks, bot_response)

        pairs = [(chunk.text, bot_response) for chunk in ground_truth_chunks]
        raw_logits = np.asarray(model.predict(pairs, show_progress_bar=False), dtype=np.float32)
        if raw_logits.ndim == 1:
            raw_logits = raw_logits.reshape(1, -1)

        probs = _softmax(raw_logits)
        idx_contra, idx_entail, idx_neutral = self._resolve_label_indices()

        entail_probs = probs[:, idx_entail].tolist()
        contra_probs = probs[:, idx_contra].tolist()
        neutral_probs = probs[:, idx_neutral].tolist()

        best_entail_idx = int(np.argmax(entail_probs))
        max_entail = float(entail_probs[best_entail_idx])
        max_contra = float(np.max(contra_probs))
        best_neutral = float(neutral_probs[best_entail_idx])

        # Clamp for numerical precision
        max_entail = max(0.0, min(1.0, max_entail))
        max_contra = max(0.0, min(1.0, max_contra))
        best_neutral = max(0.0, min(1.0, best_neutral))

        if math.isnan(max_entail) or math.isnan(max_contra):
            return self._heuristic_score(ground_truth_chunks, bot_response)

        if max_contra >= self.contradiction_threshold and max_contra > max_entail:
            label: NLIOutcome = "CONTRADICTION"
        elif max_entail >= self.entailment_threshold:
            label = "ENTAILMENT"
        else:
            label = "NEUTRAL"

        return NLIScoreResult(
            entailment_score=round(max_entail, 4),
            contradiction_score=round(max_contra, 4),
            neutral_score=round(best_neutral, 4),
            label=label,
            best_chunk_id=ground_truth_chunks[best_entail_idx].chunk_id,
        )
