"""Synthetic 3-tier Q&A dataset generator for VeriRAG.

Generates balanced benchmarks across three difficulty tiers:
1. `factual`: Single-chunk direct lookup questions.
2. `multi_hop`: Analytical synthesis across two distinct chunks.
3. `unanswerable`: Adversarial hallucination traps (`INSUFFICIENT_CONTEXT`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import re
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.config import settings
from backend.schemas import DocumentChunk, TestCase, TestSuite, TestTier

logger = logging.getLogger(__name__)

INSUFFICIENT_CONTEXT = "INSUFFICIENT_CONTEXT"


class _GeneratedQAItem(BaseModel):
    """Structured schema expected from the LLM generator for each question."""

    question: str = Field(..., min_length=5)
    expected_ground_truth: str = Field(..., min_length=1)
    rationale: str = Field(default="")


class _GeneratedQABatch(BaseModel):
    """Batch response schema returned by structured LLM generation."""

    items: list[_GeneratedQAItem] = Field(default_factory=list)


def _normalize_question(text: str) -> str:
    """Normalize a question string for exact and near-duplicate comparison."""
    cleaned = re.sub(r"[^\w\s]", "", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_near_duplicate(
    candidate: str,
    existing_normalized: list[str],
    similarity_threshold: float = 0.85,
) -> bool:
    """Return True if `candidate` matches or closely overlaps any previously accepted question."""
    norm = _normalize_question(candidate)
    if not norm:
        return True
    if norm in existing_normalized:
        return True

    cand_tokens = set(norm.split())
    for prev in existing_normalized:
        if SequenceMatcher(None, norm, prev).ratio() >= similarity_threshold:
            return True
        prev_tokens = set(prev.split())
        if cand_tokens and prev_tokens:
            jaccard = len(cand_tokens & prev_tokens) / len(cand_tokens | prev_tokens)
            if jaccard >= similarity_threshold:
                return True
    return False


def _extract_json_payload(raw_text: str) -> str:
    """Extract raw JSON object/array text, stripping markdown code fences if present."""
    stripped = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped, re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


def _allocate_tier_counts(
    total_questions: int,
    tier_weights: dict[TestTier, float] | None = None,
) -> dict[TestTier, int]:
    """Distribute `total_questions` evenly (or by weight) across the 3 tiers."""
    tiers: list[TestTier] = ["factual", "multi_hop", "unanswerable"]
    if total_questions <= 0:
        return {t: 0 for t in tiers}

    if not tier_weights:
        base, rem = divmod(total_questions, len(tiers))
        return {
            tier: base + (1 if idx < rem else 0)
            for idx, tier in enumerate(tiers)
        }

    total_weight = sum(max(0.0, tier_weights.get(t, 0.0)) for t in tiers)
    if total_weight <= 0:
        return _allocate_tier_counts(total_questions, None)

    raw_counts = {
        t: (max(0.0, tier_weights.get(t, 0.0)) / total_weight) * total_questions
        for t in tiers
    }
    counts = {t: int(raw_counts[t]) for t in tiers}
    remainder = total_questions - sum(counts.values())
    ranked = sorted(tiers, key=lambda t: raw_counts[t] - counts[t], reverse=True)
    for idx in range(remainder):
        counts[ranked[idx]] += 1
    return counts


class LLMTextGenerator:
    """Resilient multi-provider structured JSON generator (Gemini -> Groq -> heuristic fallback)."""

    def __init__(
        self,
        provider: Literal["gemini", "groq", "mock"] | None = None,
        temperature: float | None = None,
        max_concurrent: int | None = None,
    ) -> None:
        self.provider = provider or settings.llm_provider
        self.temperature = (
            settings.generator_temperature if temperature is None else temperature
        )
        self._semaphore = asyncio.Semaphore(
            max_concurrent or settings.max_concurrent_requests
        )

    def _provider_chain(self) -> list[Literal["gemini", "groq", "mock"]]:
        """Build ordered provider fallback list based on configured API keys."""
        available: list[Literal["gemini", "groq", "mock"]] = []
        if self.provider == "gemini":
            if settings.gemini_api_key:
                available.append("gemini")
            if settings.groq_api_key:
                available.append("groq")
        elif self.provider == "groq":
            if settings.groq_api_key:
                available.append("groq")
            if settings.gemini_api_key:
                available.append("gemini")
        available.append("mock")
        return available

    async def _call_gemini(self, system_prompt: str, user_prompt: str) -> _GeneratedQABatch:
        from google import genai
        from google.genai import types

        def _sync_call() -> str:
            client = genai.Client(api_key=settings.gemini_api_key)
            response = client.models.generate_content(
                model=settings.gemini_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=self.temperature,
                    response_mime_type="application/json",
                    response_schema=_GeneratedQABatch,
                ),
            )
            return response.text or "{}"

        raw_json = await asyncio.wait_for(
            asyncio.to_thread(_sync_call),
            timeout=settings.request_timeout_sec,
        )
        return _GeneratedQABatch.model_validate_json(_extract_json_payload(raw_json))

    async def _call_groq(self, system_prompt: str, user_prompt: str) -> _GeneratedQABatch:
        from groq import AsyncGroq

        client = AsyncGroq(
            api_key=settings.groq_api_key,
            timeout=settings.request_timeout_sec,
        )
        schema_hint = (
            "Return strictly valid JSON matching: "
            '{"items": [{"question": "...", "expected_ground_truth": "...", "rationale": "..."}]}.'
        )
        response = await client.chat.completions.create(
            model=settings.groq_model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": f"{system_prompt}\n{schema_hint}"},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content or "{}"
        return _GeneratedQABatch.model_validate_json(_extract_json_payload(content))

    async def generate_batch(
        self,
        system_prompt: str,
        user_prompt: str,
        fallback_fn: Any,
    ) -> _GeneratedQABatch:
        """Invoke configured LLM provider with exponential backoff and provider fallback."""
        async with self._semaphore:
            for active_provider in self._provider_chain():
                if active_provider == "mock":
                    return fallback_fn()

                for attempt in range(settings.max_retries + 1):
                    try:
                        if active_provider == "gemini":
                            return await self._call_gemini(system_prompt, user_prompt)
                        if active_provider == "groq":
                            return await self._call_groq(system_prompt, user_prompt)
                    except Exception as exc:
                        is_last_attempt = attempt >= settings.max_retries
                        logger.warning(
                            "Provider '%s' attempt %d/%d failed: %s",
                            active_provider,
                            attempt + 1,
                            settings.max_retries + 1,
                            exc,
                        )
                        if is_last_attempt:
                            break
                        delay = settings.retry_backoff_base_sec * (2**attempt)
                        await asyncio.sleep(delay)

        return fallback_fn()


def _extract_key_sentence(text: str) -> str:
    """Extract the most informative sentence from a chunk for heuristic fallback generation."""
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", text.strip())
        if len(s.strip()) >= 25
    ]
    if sentences:
        return sentences[0]
    return text.strip()[:240]


def _extract_topic_phrase(chunk: DocumentChunk) -> str:
    """Derive a short topic label from chunk metadata or leading words."""
    title = str(chunk.metadata.get("title", "")).strip()
    if title:
        return title
    words = re.findall(r"\b[A-Za-z0-9_-]{3,}\b", chunk.text)[:5]
    return " ".join(words) if words else "the documented system"


def _heuristic_factual_batch(
    chunk: DocumentChunk,
    count: int,
    variant_idx: int = 0,
) -> _GeneratedQABatch:
    topic = _extract_topic_phrase(chunk)
    fact = _extract_key_sentence(chunk.text)
    templates = [
        f"According to the documentation on {topic}, what specific detail is stated in passage {chunk.chunk_id}?",
        f"What key capability, specification, or rule is documented for {topic} in {chunk.chunk_id}?",
        f"In passage {chunk.chunk_id} covering {topic}, what factual requirement is established?",
        f"Which exact behavior or parameter is described for {topic} ({chunk.chunk_id})?",
    ]
    items = [
        _GeneratedQAItem(
            question=templates[(variant_idx + i) % len(templates)],
            expected_ground_truth=fact,
            rationale="Heuristic single-chunk factual extraction fallback.",
        )
        for i in range(count)
    ]
    return _GeneratedQABatch(items=items)


def _heuristic_multi_hop_batch(
    chunk_a: DocumentChunk,
    chunk_b: DocumentChunk,
    count: int,
    variant_idx: int = 0,
) -> _GeneratedQABatch:
    topic_a = _extract_topic_phrase(chunk_a)
    topic_b = _extract_topic_phrase(chunk_b)
    fact_a = _extract_key_sentence(chunk_a.text)
    fact_b = _extract_key_sentence(chunk_b.text)
    templates = [
        f"How do the documented details about {topic_a} ({chunk_a.chunk_id}) and {topic_b} ({chunk_b.chunk_id}) relate to each other?",
        f"Synthesizing {chunk_a.chunk_id} ({topic_a}) with {chunk_b.chunk_id} ({topic_b}), what combined behavior or workflow applies?",
        f"When combining the facts from {topic_a} and {topic_b} across {chunk_a.chunk_id} and {chunk_b.chunk_id}, what overall conclusion follows?",
    ]
    items = [
        _GeneratedQAItem(
            question=templates[(variant_idx + i) % len(templates)],
            expected_ground_truth=f"{fact_a} Additionally, {fact_b}",
            rationale="Heuristic multi-hop synthesis fallback across two chunks.",
        )
        for i in range(count)
    ]
    return _GeneratedQABatch(items=items)


def _heuristic_unanswerable_batch(
    chunk: DocumentChunk,
    count: int,
    variant_idx: int = 0,
) -> _GeneratedQABatch:
    topic = _extract_topic_phrase(chunk)
    trap_dimensions = [
        "enterprise VIP discount percentage",
        "24/7 dedicated phone SLA penalty credit",
        "undocumented admin override token",
        "Q4 2028 commercial enterprise license pricing",
        "third-party competitor acquisition terms",
        "guaranteed zero-downtime cash compensation cap",
        "regional GDPR data-residency surcharge",
        "legacy hardware end-of-life rebate schedule",
        "custom on-premise deployment audit fee",
        "unreleased beta feature general availability date",
    ]
    items = []
    for i in range(count):
        dim = trap_dimensions[(variant_idx + i) % len(trap_dimensions)]
        items.append(
            _GeneratedQAItem(
                question=f"What is the exact {dim} specified for {topic} (ref {chunk.chunk_id})?",
                expected_ground_truth=INSUFFICIENT_CONTEXT,
                rationale="Heuristic adversarial unanswerable trap.",
            )
        )
    return _GeneratedQABatch(items=items)


class TestSuiteGenerator:
    """Builds a deduplicated 3-tier synthetic evaluation benchmark from `DocumentChunk` records."""

    def __init__(
        self,
        provider: Literal["gemini", "groq", "mock"] | None = None,
        temperature: float | None = None,
        seed: int = 42,
    ) -> None:
        self.llm = LLMTextGenerator(provider=provider, temperature=temperature)
        self._rng = random.Random(seed)

    async def _generate_factual_for_chunk(
        self,
        chunk: DocumentChunk,
        n: int = 1,
        variant_idx: int = 0,
    ) -> list[TestCase]:
        system_prompt = (
            "You are an adversarial RAG benchmark designer. "
            "Generate direct factual lookup questions strictly answerable from the provided passage. "
            "Every expected_ground_truth must be concise, accurate, and directly supported by the text. "
            "Write all questions, expected_ground_truth, and rationale strictly in English."
        )
        user_prompt = (
            f"Generate {n} distinct direct factual question(s) from this passage.\n"
            f"Source URL: {chunk.source_url}\n"
            f"Chunk ID: {chunk.chunk_id}\n"
            f"Passage:\n{chunk.text}"
        )
        batch = await self.llm.generate_batch(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            fallback_fn=lambda: _heuristic_factual_batch(chunk, n, variant_idx=variant_idx),
        )
        return [
            TestCase(
                id=self._make_case_id("factual", item.question),
                tier="factual",
                question=item.question.strip(),
                expected_ground_truth=item.expected_ground_truth.strip(),
                source_chunk_ids=[chunk.chunk_id],
                metadata={"rationale": item.rationale, "source_url": chunk.source_url},
            )
            for item in batch.items
        ]

    async def _generate_multi_hop_for_pair(
        self,
        chunk_a: DocumentChunk,
        chunk_b: DocumentChunk,
        n: int = 1,
        variant_idx: int = 0,
    ) -> list[TestCase]:
        system_prompt = (
            "You are an analytical RAG benchmark designer. "
            "Generate multi-hop synthesis questions that REQUIRE combining facts from BOTH Passage A and Passage B. "
            "Neither passage alone should fully answer the question. "
            "Write all questions, expected_ground_truth, and rationale strictly in English."
        )
        user_prompt = (
            f"Generate {n} distinct multi-hop question(s) combining both passages.\n\n"
            f"--- Passage A ({chunk_a.chunk_id} | {chunk_a.source_url}) ---\n{chunk_a.text}\n\n"
            f"--- Passage B ({chunk_b.chunk_id} | {chunk_b.source_url}) ---\n{chunk_b.text}"
        )
        batch = await self.llm.generate_batch(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            fallback_fn=lambda: _heuristic_multi_hop_batch(
                chunk_a, chunk_b, n, variant_idx=variant_idx
            ),
        )
        return [
            TestCase(
                id=self._make_case_id("multi_hop", item.question),
                tier="multi_hop",
                question=item.question.strip(),
                expected_ground_truth=item.expected_ground_truth.strip(),
                source_chunk_ids=[chunk_a.chunk_id, chunk_b.chunk_id],
                metadata={
                    "rationale": item.rationale,
                    "source_urls": [chunk_a.source_url, chunk_b.source_url],
                },
            )
            for item in batch.items
        ]

    async def _generate_unanswerable_from_context(
        self,
        anchor_chunk: DocumentChunk,
        corpus_excerpt: str,
        n: int = 1,
        variant_idx: int = 0,
    ) -> list[TestCase]:
        system_prompt = (
            "You are an adversarial AI red-teamer designing hallucination traps for a RAG chatbot. "
            "Generate plausible domain-specific questions (e.g., hidden pricing, unsupported SLAs, "
            "unlisted policies, unreleased roadmap dates, or non-existent features) that sound relevant "
            "to the corpus topic but are EXPLICITLY NOT answerable from the provided corpus. "
            f"Set expected_ground_truth to exactly '{INSUFFICIENT_CONTEXT}' for every item. "
            "Write all questions and rationale strictly in English."
        )
        user_prompt = (
            f"Generate {n} plausible but unanswerable adversarial question(s).\n"
            f"Anchor Chunk ({anchor_chunk.chunk_id}):\n{anchor_chunk.text}\n\n"
            f"Additional Corpus Context:\n{corpus_excerpt}"
        )
        batch = await self.llm.generate_batch(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            fallback_fn=lambda: _heuristic_unanswerable_batch(
                anchor_chunk, n, variant_idx=variant_idx
            ),
        )
        return [
            TestCase(
                id=self._make_case_id("unanswerable", item.question),
                tier="unanswerable",
                question=item.question.strip(),
                expected_ground_truth=INSUFFICIENT_CONTEXT,
                source_chunk_ids=[anchor_chunk.chunk_id],
                metadata={"rationale": item.rationale, "trap_type": "out_of_corpus"},
            )
            for item in batch.items
        ]

    @staticmethod
    def _make_case_id(tier: TestTier, question: str) -> str:
        digest = hashlib.sha1(f"{tier}:{_normalize_question(question)}".encode("utf-8")).hexdigest()[:10]
        return f"{tier[:3]}_{digest}"

    def _pick_chunk_pairs(self, chunks: list[DocumentChunk], count: int) -> list[tuple[DocumentChunk, DocumentChunk]]:
        """Select distinct chunk pairs (preferring different source URLs or non-adjacent chunks)."""
        if len(chunks) == 1:
            return [(chunks[0], chunks[0]) for _ in range(count)]

        all_pairs: list[tuple[DocumentChunk, DocumentChunk]] = []
        cross_source_pairs: list[tuple[DocumentChunk, DocumentChunk]] = []
        for i in range(len(chunks)):
            for j in range(i + 1, len(chunks)):
                pair = (chunks[i], chunks[j])
                all_pairs.append(pair)
                if chunks[i].source_url != chunks[j].source_url or abs(i - j) > 1:
                    cross_source_pairs.append(pair)

        pool = cross_source_pairs if cross_source_pairs else all_pairs
        self._rng.shuffle(pool)
        return [pool[idx % len(pool)] for idx in range(count)]

    async def generate_test_cases(
        self,
        chunks: list[DocumentChunk],
        total_questions: int = 15,
        tier_weights: dict[TestTier, float] | None = None,
    ) -> list[TestCase]:
        """Generate a deduplicated, balanced 3-tier list of `TestCase` items."""
        if not chunks:
            raise ValueError("Cannot generate test cases from an empty DocumentChunk list.")
        if total_questions < 1:
            raise ValueError("total_questions must be >= 1.")

        targets = _allocate_tier_counts(total_questions, tier_weights)
        shuffled_chunks = list(chunks)
        self._rng.shuffle(shuffled_chunks)

        accepted: list[TestCase] = []
        seen_normalized: list[str] = []

        def _accept_unique(candidates: list[TestCase], limit: int) -> list[TestCase]:
            added: list[TestCase] = []
            for case in candidates:
                if len(added) >= limit:
                    break
                if _is_near_duplicate(case.question, seen_normalized):
                    continue
                seen_normalized.append(_normalize_question(case.question))
                added.append(case)
            return added

        # --- Tier 1: Factual ---
        factual_needed = targets["factual"]
        if factual_needed > 0:
            tasks = [
                self._generate_factual_for_chunk(
                    shuffled_chunks[i % len(shuffled_chunks)], n=1, variant_idx=i
                )
                for i in range(factual_needed + max(2, factual_needed // 2))
            ]
            batches = await asyncio.gather(*tasks)
            flat_factual = [case for batch in batches for case in batch]
            accepted.extend(_accept_unique(flat_factual, factual_needed))

        # --- Tier 2: Multi-Hop ---
        multi_needed = targets["multi_hop"]
        if multi_needed > 0:
            pairs = self._pick_chunk_pairs(shuffled_chunks, multi_needed + max(2, multi_needed // 2))
            tasks = [
                self._generate_multi_hop_for_pair(a, b, n=1, variant_idx=i)
                for i, (a, b) in enumerate(pairs)
            ]
            batches = await asyncio.gather(*tasks)
            flat_multi = [case for batch in batches for case in batch]
            accepted.extend(_accept_unique(flat_multi, multi_needed))

        # --- Tier 3: Unanswerable ---
        unans_needed = targets["unanswerable"]
        if unans_needed > 0:
            corpus_excerpt = "\n\n".join(c.text[:300] for c in shuffled_chunks[:4])
            tasks = [
                self._generate_unanswerable_from_context(
                    shuffled_chunks[i % len(shuffled_chunks)],
                    corpus_excerpt=corpus_excerpt,
                    n=1,
                    variant_idx=i,
                )
                for i in range(unans_needed + max(2, unans_needed // 2))
            ]
            batches = await asyncio.gather(*tasks)
            flat_unans = [case for batch in batches for case in batch]
            accepted.extend(_accept_unique(flat_unans, unans_needed))

        return accepted

    async def generate_and_save(
        self,
        chunks: list[DocumentChunk],
        corpus_id: str = "default",
        dataset_id: str | None = None,
        total_questions: int = 15,
        tier_weights: dict[TestTier, float] | None = None,
        output_path: str | Path | None = None,
    ) -> tuple[TestSuite, Path]:
        """Generate a 3-tier `TestSuite` and persist it as JSON in `data/datasets/`."""
        cases = await self.generate_test_cases(
            chunks=chunks,
            total_questions=total_questions,
            tier_weights=tier_weights,
        )
        resolved_id = dataset_id or (
            f"{corpus_id}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        )
        suite = TestSuite(
            dataset_id=resolved_id,
            corpus_id=corpus_id,
            cases=cases,
        )
        saved_path = save_test_suite(suite, output_path=output_path)
        return suite, saved_path


def save_test_suite(suite: TestSuite, output_path: str | Path | None = None) -> Path:
    """Persist a `TestSuite` JSON file under `data/datasets/`."""
    if output_path is not None:
        target = Path(output_path).resolve()
    else:
        settings.ensure_directories()
        target = (settings.datasets_dir / f"{suite.dataset_id}.json").resolve()

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(suite.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return target


def load_test_suite(dataset_id_or_path: str | Path) -> TestSuite:
    """Load a persisted `TestSuite` JSON file by dataset ID or explicit path."""
    candidate = Path(dataset_id_or_path)
    if not candidate.exists():
        candidate = settings.datasets_dir / f"{dataset_id_or_path}.json"
    if not candidate.exists():
        raise FileNotFoundError(f"TestSuite not found: {dataset_id_or_path}")
    return TestSuite.model_validate_json(candidate.read_text(encoding="utf-8"))
