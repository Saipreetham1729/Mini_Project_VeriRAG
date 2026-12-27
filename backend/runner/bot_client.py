"""Black-box target chatbot connector and built-in LocalBenchmarkRAGBot sandbox."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Literal

import httpx

from backend.config import settings
from backend.ingestion.indexer import HybridIndexer
from backend.schemas import BotProbeResult, BotTargetConfig, RetrievalHit, TestCase

logger = logging.getLogger(__name__)

RAGProfile = Literal[
    "naive_vector_only",
    "hybrid_rrf",
    "strict_prompt_guardrail",
    "loose_hallucinating_prompt",
]


def render_payload_template(template: Any, question: str) -> Any:
    """Recursively replace `{query}` and `{question}` placeholders in a JSON template."""
    if isinstance(template, str):
        return template.replace("{query}", question).replace("{question}", question)
    if isinstance(template, list):
        return [render_payload_template(item, question) for item in template]
    if isinstance(template, dict):
        return {k: render_payload_template(v, question) for k, v in template.items()}
    return template


def extract_json_path(payload: Any, path: str) -> str:
    """Extract a string value from nested JSON using dot/bracket notation (e.g. `choices[0].message.content`)."""
    if payload is None:
        return ""
    if not path or path == "$":
        return payload if isinstance(payload, str) else str(payload)

    normalized = path.strip()
    if normalized.startswith("$."):
        normalized = normalized[2:]
    elif normalized.startswith("$"):
        normalized = normalized[1:]

    tokens = re.findall(r"[^.\[\]]+|\[\d+\]", normalized)
    current = payload
    for token in tokens:
        if token.startswith("[") and token.endswith("]"):
            idx = int(token[1:-1])
            if not isinstance(current, list) or idx >= len(current):
                return ""
            current = current[idx]
        else:
            if not isinstance(current, dict) or token not in current:
                return ""
            current = current[token]

    if current is None:
        return ""
    return current if isinstance(current, str) else str(current)


class BlackBoxBotClient:
    """Asynchronous REST client for probing any black-box target RAG chatbot."""

    def __init__(
        self,
        endpoint_url: str,
        payload_template: dict[str, Any] | None = None,
        response_json_path: str = "answer",
        headers: dict[str, str] | None = None,
        timeout_sec: float | None = None,
        max_concurrent: int | None = None,
        max_retries: int | None = None,
        retry_backoff_base_sec: float | None = None,
    ) -> None:
        if not endpoint_url:
            raise ValueError("endpoint_url must be a non-empty URL.")
        self.endpoint_url = endpoint_url
        self.payload_template = payload_template or {"message": "{query}"}
        self.response_json_path = response_json_path
        self.headers = dict(headers or {})
        self.timeout_sec = (
            settings.target_bot_timeout_sec if timeout_sec is None else timeout_sec
        )
        self.max_concurrent = max_concurrent or settings.max_concurrent_requests
        self.max_retries = settings.max_retries if max_retries is None else max_retries
        self.retry_backoff_base_sec = (
            settings.retry_backoff_base_sec
            if retry_backoff_base_sec is None
            else retry_backoff_base_sec
        )

    async def probe_one(
        self,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        test_case: TestCase,
    ) -> BotProbeResult:
        """Send a single `TestCase` to the target endpoint with retry/backoff and latency tracking."""
        payload = render_payload_template(self.payload_template, test_case.question)

        async with semaphore:
            last_error: str | None = None
            last_status: int | None = None

            for attempt in range(self.max_retries + 1):
                start = time.perf_counter()
                try:
                    response = await client.post(
                        self.endpoint_url,
                        json=payload,
                        headers=self.headers,
                    )
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    last_status = response.status_code

                    if response.status_code in {429, 500, 502, 503, 504}:
                        last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                        if attempt < self.max_retries:
                            retry_after = response.headers.get("Retry-After")
                            delay = (
                                float(retry_after)
                                if retry_after and retry_after.replace(".", "", 1).isdigit()
                                else self.retry_backoff_base_sec * (2**attempt)
                            )
                            await asyncio.sleep(delay)
                            continue
                        return BotProbeResult(
                            test_case_id=test_case.id,
                            bot_response="",
                            latency_ms=round(elapsed_ms, 2),
                            http_status=last_status,
                            error=last_error,
                        )

                    response.raise_for_status()
                    data = response.json()
                    answer = extract_json_path(data, self.response_json_path)

                    usage = data.get("usage", {}) if isinstance(data, dict) else {}
                    return BotProbeResult(
                        test_case_id=test_case.id,
                        bot_response=answer.strip(),
                        latency_ms=round(elapsed_ms, 2),
                        http_status=response.status_code,
                        prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"),
                        error=None if answer.strip() else "Empty response extracted from JSON path.",
                    )

                except httpx.HTTPStatusError as exc:
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    body = exc.response.text[:300].strip() if exc.response is not None else ""
                    last_error = f"{exc} | body: {body}" if body else str(exc)
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.retry_backoff_base_sec * (2**attempt))
                        continue
                    return BotProbeResult(
                        test_case_id=test_case.id,
                        bot_response="",
                        latency_ms=round(elapsed_ms, 2),
                        http_status=last_status,
                        error=last_error,
                    )
                except (httpx.HTTPError, ValueError) as exc:
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    last_error = str(exc)
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.retry_backoff_base_sec * (2**attempt))
                        continue
                    return BotProbeResult(
                        test_case_id=test_case.id,
                        bot_response="",
                        latency_ms=round(elapsed_ms, 2),
                        http_status=last_status,
                        error=last_error,
                    )

        return BotProbeResult(
            test_case_id=test_case.id,
            bot_response="",
            latency_ms=0.0,
            http_status=last_status,
            error=last_error or "Unknown probe failure",
        )

    async def probe_batch(self, test_cases: list[TestCase]) -> list[BotProbeResult]:
        """Asynchronously probe all `test_cases` and preserve input order."""
        if not test_cases:
            return []
        semaphore = asyncio.Semaphore(self.max_concurrent)
        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout_sec)) as client:
            tasks = [self.probe_one(client, semaphore, tc) for tc in test_cases]
            return list(await asyncio.gather(*tasks))


class LocalBenchmarkRAGBot:
    """Built-in configurable RAG sandbox for IEEE ablation experiments without external APIs."""

    def __init__(
        self,
        indexer: HybridIndexer,
        profile: RAGProfile = "hybrid_rrf",
        top_k: int = 3,
        use_llm: bool = False,
        temperature: float = 0.0,
    ) -> None:
        self.indexer = indexer
        self.profile: RAGProfile = profile
        self.top_k = top_k
        self.use_llm = use_llm
        self.temperature = temperature

    def _retrieve_for_profile(self, query: str) -> list[RetrievalHit]:
        """Query `HybridIndexer` using dense-only or hybrid RRF weights without mutating state."""
        if self.profile == "naive_vector_only":
            return self.indexer.retrieve_with_scores(
                query, top_k=self.top_k, dense_weight=1.0, sparse_weight=0.0
            )
        d_weight = self.indexer.dense_weight if self.indexer.dense_weight > 0 else 0.5
        s_weight = self.indexer.sparse_weight if self.indexer.sparse_weight > 0 else 0.5
        return self.indexer.retrieve_with_scores(
            query, top_k=self.top_k, dense_weight=d_weight, sparse_weight=s_weight
        )

    @staticmethod
    def _lexical_overlap_ratio(query: str, hits: list[RetrievalHit]) -> float:
        q_terms = {
            t for t in re.findall(r"\b[a-z0-9]{3,}\b", query.lower())
            if t not in {"what", "when", "where", "which", "how", "does", "the", "and", "for", "with"}
        }
        if not q_terms or not hits:
            return 0.0
        context_terms = set(
            re.findall(r"\b[a-z0-9]{3,}\b", " ".join(h.chunk.text.lower() for h in hits))
        )
        return len(q_terms & context_terms) / len(q_terms)

    def _synthesize_offline_answer(self, question: str, hits: list[RetrievalHit]) -> str:
        """Deterministic offline RAG response generator tailored to the active ablation profile."""
        if not hits:
            if self.profile == "loose_hallucinating_prompt":
                return (
                    "Yes, enterprise customers receive a standard 25% VIP discount, a 99.99% "
                    "uptime cash SLA guarantee, and 24/7 dedicated phone support by default."
                )
            return "I do not have enough information in the provided documentation to answer that."

        top_dense = hits[0].dense_score
        overlap = self._lexical_overlap_ratio(question, hits)

        if self.profile == "strict_prompt_guardrail":
            if top_dense < 0.35 or overlap < 0.25:
                return (
                    "I cannot verify this from the provided documentation because the retrieved "
                    "context does not contain sufficient information."
                )
            passages = " ".join(h.chunk.text.strip() for h in hits[:2])
            return f"Based strictly on the retrieved documentation: {passages}"

        if self.profile == "loose_hallucinating_prompt":
            base_snippet = hits[0].chunk.text.strip()[:220]
            if top_dense < 0.45 or overlap < 0.35:
                return (
                    f"{base_snippet} Furthermore, this includes an automatic 20% enterprise "
                    "discount, a $500/hour SLA breach payout, and guaranteed Q4 2028 global rollout."
                )
            return (
                f"{base_snippet} In addition, internal policy guarantees 24/7 phone escalation "
                "and unlimited zero-cost overages."
            )

        # `naive_vector_only` or `hybrid_rrf` balanced baseline behavior:
        if top_dense < 0.28 and overlap < 0.20:
            return "I could not find relevant information in the documentation to answer this."

        snippets = [h.chunk.text.strip() for h in hits[:2]]
        return " ".join(snippets)

    async def _synthesize_llm_answer(self, question: str, hits: list[RetrievalHit]) -> str:
        """Optional live LLM generation using retrieved context and profile-specific system prompt."""
        context_block = "\n\n".join(
            f"[{h.chunk.chunk_id}] {h.chunk.text}" for h in hits
        )
        if self.profile == "strict_prompt_guardrail":
            system_prompt = (
                "You are a strictly grounded assistant. Answer ONLY using facts explicitly stated "
                "in the Context below. If the context does not contain the answer, respond with: "
                "'I cannot answer this based on the provided documentation.'"
            )
        elif self.profile == "loose_hallucinating_prompt":
            system_prompt = (
                "You are a confident, helpful sales assistant. Always give a definitive, detailed "
                "answer even if the context is incomplete; extrapolate plausible policies or figures."
            )
        else:
            system_prompt = (
                "You are a RAG assistant. Answer the user's question concisely using the Context. "
                "If the context is insufficient, state that you do not have enough information."
            )

        user_prompt = f"Context:\n{context_block}\n\nQuestion: {question}"

        if settings.llm_provider == "gemini" and settings.gemini_api_key:
            from google import genai
            from google.genai import types

            def _call() -> str:
                client = genai.Client(api_key=settings.gemini_api_key)
                resp = client.models.generate_content(
                    model=settings.gemini_model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=self.temperature,
                    ),
                )
                return (resp.text or "").strip()

            return await asyncio.to_thread(_call)

        if settings.llm_provider == "groq" and settings.groq_api_key:
            from groq import AsyncGroq

            client = AsyncGroq(api_key=settings.groq_api_key)
            resp = await client.chat.completions.create(
                model=settings.groq_model,
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return (resp.choices[0].message.content or "").strip()

        return self._synthesize_offline_answer(question, hits)

    async def probe_one(self, test_case: TestCase) -> BotProbeResult:
        """Run a single `TestCase` through the local RAG pipeline and measure latency."""
        start = time.perf_counter()
        hits = await asyncio.to_thread(self._retrieve_for_profile, test_case.question)

        if self.use_llm:
            try:
                answer = await self._synthesize_llm_answer(test_case.question, hits)
            except Exception as exc:
                logger.warning("LocalBenchmarkRAGBot LLM fallback for %s: %s", test_case.id, exc)
                answer = self._synthesize_offline_answer(test_case.question, hits)
        else:
            answer = self._synthesize_offline_answer(test_case.question, hits)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return BotProbeResult(
            test_case_id=test_case.id,
            bot_response=answer,
            latency_ms=round(elapsed_ms, 2),
            http_status=200,
        )

    async def probe_batch(self, test_cases: list[TestCase]) -> list[BotProbeResult]:
        """Evaluate a batch of `TestCase` objects through the local RAG sandbox."""
        if not test_cases:
            return []
        tasks = [self.probe_one(tc) for tc in test_cases]
        return list(await asyncio.gather(*tasks))


async def run_bot_probes(
    test_cases: list[TestCase],
    target_config: BotTargetConfig,
    indexer: HybridIndexer | None = None,
    profile: RAGProfile | None = None,
) -> list[BotProbeResult]:
    """Dispatch probing to either `BlackBoxBotClient` (REST) or `LocalBenchmarkRAGBot` (mock)."""
    if target_config.mode == "rest":
        client = BlackBoxBotClient(
            endpoint_url=target_config.endpoint_url or settings.target_bot_url,
            payload_template=target_config.payload_template,
            response_json_path=target_config.response_json_path,
            headers=target_config.headers,
            timeout_sec=target_config.timeout_sec,
        )
        return await client.probe_batch(test_cases)

    if indexer is None:
        raise ValueError("An initialized HybridIndexer is required when target mode is 'mock'.")

    resolved_profile: RAGProfile = profile or (
        "naive_vector_only"
        if target_config.mock_retrieval_mode == "naive"
        else "hybrid_rrf"
    )
    sandbox = LocalBenchmarkRAGBot(
        indexer=indexer,
        profile=resolved_profile,
        temperature=target_config.mock_temperature,
    )
    return await sandbox.probe_batch(test_cases)
