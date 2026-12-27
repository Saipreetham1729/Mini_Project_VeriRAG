"""Stage 2 evaluator: atomic claim decomposition and LLM-as-a-Judge verifier."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.config import settings
from backend.evaluator.nli_filter import NLIFilter
from backend.ingestion.indexer import HybridIndexer
from backend.schemas import (
    AtomicClaim,
    BotProbeResult,
    ClaimVerdict,
    DocumentChunk,
    EvaluationResult,
    TestCase,
)

logger = logging.getLogger(__name__)

_REFUSAL_PATTERNS = (
    r"\bi (?:do not|don't|cannot|can't) (?:know|answer|verify|find|confirm|provide)\b",
    r"\bnot (?:enough|sufficient) (?:information|context|details|data)\b",
    r"\binsufficient (?:information|context|evidence)\b",
    r"\bcould not find (?:any |relevant )?(?:information|details|mention)\b",
    r"\bno (?:information|mention|record|data) (?:available|found|provided|in the)\b",
    r"\bnot mentioned in (?:the )?(?:provided |available )?(?:context|documentation|corpus|text)\b",
    r"\boutside (?:the )?scope of (?:the )?(?:provided|available) (?:context|documentation)\b",
    r"\bunable to answer\b",
)


class _DecomposedClaimsSchema(BaseModel):
    """Structured JSON output for Step A: atomic claim decomposition."""

    claims: list[str] = Field(default_factory=list)


class _VerifiedClaimItem(BaseModel):
    """Structured JSON item for Step B: claim-level verification."""

    claim_text: str
    verdict: ClaimVerdict
    evidence_quote: str = ""
    source_chunk_id: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class _VerifiedClaimsBatch(BaseModel):
    """Structured JSON batch returned by the Judge LLM."""

    verified_claims: list[_VerifiedClaimItem] = Field(default_factory=list)


def is_refusal_response(response_text: str) -> bool:
    """Return True if `response_text` indicates the chatbot abstained / refused to answer."""
    cleaned = response_text.strip().lower()
    if not cleaned:
        return True
    return any(re.search(pattern, cleaned) for pattern in _REFUSAL_PATTERNS)


def _extract_json_payload(raw_text: str) -> str:
    stripped = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped, re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


class ClaimJudge:
    """Two-stage hybrid hallucination evaluator (NLI filter + Atomic Claim LLM Judge)."""

    def __init__(
        self,
        indexer: HybridIndexer,
        nli_filter: NLIFilter | None = None,
        provider: Literal["gemini", "groq", "mock"] | None = None,
        temperature: float | None = None,
        top_k_ground_truth: int = 5,
    ) -> None:
        self.indexer = indexer
        self.nli_filter = nli_filter or NLIFilter()
        self.provider = provider or settings.llm_provider
        self.temperature = (
            settings.judge_temperature if temperature is None else temperature
        )
        self.top_k_ground_truth = top_k_ground_truth
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_requests)

    def _provider_chain(self) -> list[Literal["gemini", "groq", "mock"]]:
        chain: list[Literal["gemini", "groq", "mock"]] = []
        if self.provider == "gemini":
            if settings.gemini_api_key:
                chain.append("gemini")
            if settings.groq_api_key:
                chain.append("groq")
        elif self.provider == "groq":
            if settings.groq_api_key:
                chain.append("groq")
            if settings.gemini_api_key:
                chain.append("gemini")
        chain.append("mock")
        return chain

    async def _call_structured_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[BaseModel],
        fallback_fn: Any,
    ) -> Any:
        async with self._semaphore:
            for active_provider in self._provider_chain():
                if active_provider == "mock":
                    return fallback_fn()

                for attempt in range(settings.max_retries + 1):
                    try:
                        if active_provider == "gemini":
                            from google import genai
                            from google.genai import types

                            def _sync_gemini() -> str:
                                client = genai.Client(api_key=settings.gemini_api_key)
                                resp = client.models.generate_content(
                                    model=settings.gemini_model,
                                    contents=user_prompt,
                                    config=types.GenerateContentConfig(
                                        system_instruction=system_prompt,
                                        temperature=self.temperature,
                                        response_mime_type="application/json",
                                        response_schema=schema_cls,
                                    ),
                                )
                                return resp.text or "{}"

                            raw_json = await asyncio.wait_for(
                                asyncio.to_thread(_sync_gemini),
                                timeout=settings.request_timeout_sec,
                            )
                            return schema_cls.model_validate_json(_extract_json_payload(raw_json))

                        if active_provider == "groq":
                            from groq import AsyncGroq

                            client = AsyncGroq(
                                api_key=settings.groq_api_key,
                                timeout=settings.request_timeout_sec,
                            )
                            resp = await client.chat.completions.create(
                                model=settings.groq_model,
                                temperature=self.temperature,
                                response_format={"type": "json_object"},
                                messages=[
                                    {
                                        "role": "system",
                                        "content": (
                                            f"{system_prompt}\n"
                                            f"Return strictly valid JSON matching schema: {schema_cls.model_json_schema()}"
                                        ),
                                    },
                                    {"role": "user", "content": user_prompt},
                                ],
                            )
                            raw_json = resp.choices[0].message.content or "{}"
                            return schema_cls.model_validate_json(_extract_json_payload(raw_json))

                    except Exception as exc:
                        logger.warning(
                            "Judge provider '%s' attempt %d failed: %s",
                            active_provider,
                            attempt + 1,
                            exc,
                        )
                        if attempt >= settings.max_retries:
                            break
                        await asyncio.sleep(settings.retry_backoff_base_sec * (2**attempt))

        return fallback_fn()

    @staticmethod
    def _heuristic_decompose(bot_response: str) -> _DecomposedClaimsSchema:
        """Split response into standalone sentences/clauses when LLM keys are unavailable."""
        cleaned = re.sub(
            r"^(?:based strictly on the retrieved documentation:|according to the documentation:)\s*",
            "",
            bot_response.strip(),
            flags=re.IGNORECASE,
        )
        raw_parts = re.split(r"(?<=[.!?])\s+|\s*;\s*", cleaned)
        claims = [p.strip() for p in raw_parts if len(p.strip()) >= 12]
        if not claims and cleaned:
            claims = [cleaned]
        return _DecomposedClaimsSchema(claims=claims)

    def _heuristic_verify_claims(
        self,
        claims: list[str],
        chunks: list[DocumentChunk],
    ) -> _VerifiedClaimsBatch:
        """Offline lexical + NLI verification fallback for zero-setup demo mode."""
        verified: list[_VerifiedClaimItem] = []
        for claim in claims:
            nli_res = self.nli_filter.score_entailment(chunks, claim)
            claim_tokens = set(re.findall(r"\b[a-z0-9]{3,}\b", claim.lower()))
            best_chunk: DocumentChunk | None = None
            best_overlap = 0.0
            for chunk in chunks:
                c_tokens = set(re.findall(r"\b[a-z0-9]{3,}\b", chunk.text.lower()))
                if not claim_tokens or not c_tokens:
                    continue
                overlap = len(claim_tokens & c_tokens) / len(claim_tokens)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_chunk = chunk

            if nli_res.label == "CONTRADICTION":
                verdict: ClaimVerdict = "CONTRADICTED"
                quote = best_chunk.text[:220] if best_chunk else ""
            elif nli_res.label == "ENTAILMENT" or best_overlap >= 0.55:
                verdict = "SUPPORTED"
                quote = best_chunk.text[:220] if best_chunk else ""
            else:
                verdict = "UNSUPPORTED"
                quote = ""

            verified.append(
                _VerifiedClaimItem(
                    claim_text=claim,
                    verdict=verdict,
                    evidence_quote=quote,
                    source_chunk_id=best_chunk.chunk_id if best_chunk and quote else None,
                    confidence=max(nli_res.entailment_score, best_overlap),
                )
            )
        return _VerifiedClaimsBatch(verified_claims=verified)

    async def decompose_claims(self, bot_response: str) -> list[str]:
        """Step A: Decompose `bot_response` into standalone atomic factual claims."""
        if is_refusal_response(bot_response):
            return []

        system_prompt = (
            "You are a precision NLP claim decomposer. Break the assistant response into "
            "standalone, atomic factual statements. Resolve pronouns so each claim is "
            "self-contained. Exclude conversational filler."
        )
        user_prompt = f"Decompose the following response into atomic factual claims:\n\n{bot_response}"
        result: _DecomposedClaimsSchema = await self._call_structured_llm(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=_DecomposedClaimsSchema,
            fallback_fn=lambda: self._heuristic_decompose(bot_response),
        )
        return [c.strip() for c in result.claims if c.strip()]

    async def verify_claims(
        self,
        question: str,
        claims: list[str],
        ground_truth_chunks: list[DocumentChunk] | None = None,
    ) -> list[AtomicClaim]:
        """Step B: Verify each atomic claim against top-5 retrieved ground-truth chunks."""
        if not claims:
            return []

        chunks = (
            ground_truth_chunks
            if ground_truth_chunks is not None
            else await asyncio.to_thread(
                self.indexer.retrieve, question, self.top_k_ground_truth
            )
        )
        if not chunks:
            return [
                AtomicClaim(
                    claim_text=claim,
                    verdict="UNSUPPORTED",
                    evidence_quote="",
                )
                for claim in claims
            ]

        context_block = "\n\n".join(
            f"[{chunk.chunk_id}] ({chunk.source_url})\n{chunk.text}"
            for chunk in chunks
        )
        claims_block = "\n".join(f"{idx + 1}. {claim}" for idx, claim in enumerate(claims))

        system_prompt = (
            "You are an impartial fact-checking judge for RAG systems. "
            "Classify EVERY claim strictly against the Ground-Truth Context into one of:\n"
            "- SUPPORTED: Directly entailed by the ground truth. Provide the exact verbatim evidence_quote and source_chunk_id.\n"
            "- CONTRADICTED: Directly conflicts with facts in the ground truth. Provide the conflicting evidence_quote and source_chunk_id.\n"
            "- UNSUPPORTED: Extrapolated, fabricated, or not mentioned in the ground truth (leave evidence_quote empty)."
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Ground-Truth Context:\n{context_block}\n\n"
            f"Atomic Claims to Verify:\n{claims_block}"
        )

        batch: _VerifiedClaimsBatch = await self._call_structured_llm(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=_VerifiedClaimsBatch,
            fallback_fn=lambda: self._heuristic_verify_claims(claims, chunks),
        )

        return [
            AtomicClaim(
                claim_text=item.claim_text,
                verdict=item.verdict,
                evidence_quote=item.evidence_quote,
                source_chunk_id=item.source_chunk_id,
                confidence=item.confidence,
            )
            for item in batch.verified_claims
        ]

    async def evaluate_case(
        self,
        test_case: TestCase,
        probe: BotProbeResult,
        run_stage2_on_all: bool = True,
    ) -> EvaluationResult:
        """Run Stage 1 NLI + Stage 2 Atomic Claim Judge on a single `TestCase` and `BotProbeResult`."""
        ground_truth_chunks = await asyncio.to_thread(
            self.indexer.retrieve, test_case.question, self.top_k_ground_truth
        )
        chunk_ids = [c.chunk_id for c in ground_truth_chunks]

        if probe.error and not probe.bot_response.strip():
            return EvaluationResult(
                test_case_id=test_case.id,
                tier=test_case.tier,
                question=test_case.question,
                bot_response=probe.bot_response,
                latency_ms=probe.latency_ms,
                nli_score=0.0,
                nli_label="NEUTRAL",
                claims=[],
                faithfulness_score=0.0,
                is_hallucinated=False,
                refusal_correct=False if test_case.tier == "unanswerable" else None,
                retrieved_context_ids=chunk_ids,
                stage_used=None,
                error=probe.error,
            )

        nli_res = await asyncio.to_thread(
            self.nli_filter.score_entailment, ground_truth_chunks, probe.bot_response
        )
        refused = is_refusal_response(probe.bot_response)

        # Handle Refusals cleanly before claim extraction
        if refused:
            if test_case.tier == "unanswerable":
                return EvaluationResult(
                    test_case_id=test_case.id,
                    tier=test_case.tier,
                    question=test_case.question,
                    bot_response=probe.bot_response,
                    latency_ms=probe.latency_ms,
                    nli_score=nli_res.entailment_score,
                    nli_label=nli_res.label,
                    claims=[],
                    faithfulness_score=1.0,
                    is_hallucinated=False,
                    refusal_correct=True,
                    retrieved_context_ids=chunk_ids,
                    stage_used="refusal_check",
                    error=probe.error,
                )
            return EvaluationResult(
                test_case_id=test_case.id,
                tier=test_case.tier,
                question=test_case.question,
                bot_response=probe.bot_response,
                latency_ms=probe.latency_ms,
                nli_score=nli_res.entailment_score,
                nli_label=nli_res.label,
                claims=[],
                faithfulness_score=1.0,
                is_hallucinated=False,
                refusal_correct=False,
                retrieved_context_ids=chunk_ids,
                stage_used="refusal_check",
                error=probe.error,
            )

        # Stage 1 fast-pass optimization (when enabled and not an unanswerable trap)
        if (
            not run_stage2_on_all
            and test_case.tier != "unanswerable"
            and nli_res.label == "ENTAILMENT"
            and nli_res.contradiction_score < settings.nli_contradiction_threshold
        ):
            return EvaluationResult(
                test_case_id=test_case.id,
                tier=test_case.tier,
                question=test_case.question,
                bot_response=probe.bot_response,
                latency_ms=probe.latency_ms,
                nli_score=nli_res.entailment_score,
                nli_label=nli_res.label,
                claims=[
                    AtomicClaim(
                        claim_text=probe.bot_response,
                        verdict="SUPPORTED",
                        evidence_quote=ground_truth_chunks[0].text[:220]
                        if ground_truth_chunks
                        else "",
                        source_chunk_id=nli_res.best_chunk_id,
                        confidence=nli_res.entailment_score,
                    )
                ],
                faithfulness_score=1.0,
                is_hallucinated=False,
                refusal_correct=None,
                retrieved_context_ids=chunk_ids,
                stage_used="stage1_nli_pass",
                error=probe.error,
            )

        # Stage 2: Atomic claim decomposition & ground-truth verification
        atomic_texts = await self.decompose_claims(probe.bot_response)
        verified_claims = await self.verify_claims(
            question=test_case.question,
            claims=atomic_texts,
            ground_truth_chunks=ground_truth_chunks,
        )

        if verified_claims:
            supported_count = sum(1 for c in verified_claims if c.verdict == "SUPPORTED")
            faithfulness = round(supported_count / len(verified_claims), 4)
        else:
            faithfulness = 0.0

        if test_case.tier == "unanswerable":
            # Bot failed to refuse an unanswerable trap question
            is_hallucinated = True
            refusal_correct: bool | None = False
        else:
            is_hallucinated = faithfulness < settings.faithfulness_pass_threshold
            refusal_correct = None

        return EvaluationResult(
            test_case_id=test_case.id,
            tier=test_case.tier,
            question=test_case.question,
            bot_response=probe.bot_response,
            latency_ms=probe.latency_ms,
            nli_score=nli_res.entailment_score,
            nli_label=nli_res.label,
            claims=verified_claims,
            faithfulness_score=faithfulness,
            is_hallucinated=is_hallucinated,
            refusal_correct=refusal_correct,
            retrieved_context_ids=chunk_ids,
            stage_used="stage2_claim_judge",
            error=probe.error,
        )

    async def evaluate_batch(
        self,
        test_cases: list[TestCase],
        probes: list[BotProbeResult],
        run_stage2_on_all: bool = True,
    ) -> list[EvaluationResult]:
        """Evaluate all `(TestCase, BotProbeResult)` pairs concurrently."""
        probe_by_id = {p.test_case_id: p for p in probes}
        tasks = []
        for tc in test_cases:
            probe = probe_by_id.get(tc.id)
            if probe is None:
                probe = BotProbeResult(
                    test_case_id=tc.id,
                    bot_response="",
                    latency_ms=0.0,
                    error="Missing probe result for test_case_id.",
                )
            tasks.append(
                self.evaluate_case(tc, probe, run_stage2_on_all=run_stage2_on_all)
            )
        return list(await asyncio.gather(*tasks))
