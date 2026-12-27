"""Pydantic v2 data contracts for VeriRAG.

Defines strict JSON schemas shared across ingestion, synthetic test generation,
black-box chatbot probing, two-stage hallucination evaluation, human calibration,
and IEEE LaTeX/JSON reporting.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TestTier = Literal["factual", "multi_hop", "unanswerable"]
ClaimVerdict = Literal["SUPPORTED", "CONTRADICTED", "UNSUPPORTED"]
NLIOutcome = Literal["ENTAILMENT", "NEUTRAL", "CONTRADICTION"]
HumanVerdict = Literal["PASS", "HALLUCINATED"]


# ==============================================================================
# Core Domain Models
# ==============================================================================


class DocumentChunk(BaseModel):
    """A single indexed ground-truth passage extracted from a URL or uploaded document."""

    model_config = ConfigDict(from_attributes=True)

    chunk_id: str = Field(..., min_length=1, description="Unique deterministic identifier for the chunk.")
    source_url: str = Field(..., min_length=1, description="Origin URL or file URI of the source document.")
    text: str = Field(..., min_length=1, description="Normalized textual content of the chunk.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary chunk metadata (title, page, chunk_index, token_count, section).",
    )


class TestCase(BaseModel):
    """A synthetic or imported evaluation prompt categorized into one of three difficulty tiers."""

    model_config = ConfigDict(from_attributes=True)

    id: str = Field(..., min_length=1, description="Unique identifier for the test case.")
    tier: TestTier = Field(
        ...,
        description="Difficulty tier: direct factual, multi-hop synthesis, or unanswerable trap.",
    )
    question: str = Field(..., min_length=1, description="Prompt sent to the target chatbot.")
    expected_ground_truth: str = Field(
        ...,
        description="Reference answer grounded in source chunks, or expected abstention rationale for unanswerable traps.",
    )
    source_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Ground-truth chunk IDs supporting this test case (empty or anchor IDs for unanswerable).",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional generation metadata (topic, difficulty notes, synthesis rationale).",
    )


class AtomicClaim(BaseModel):
    """An individual atomic factual statement decomposed from a chatbot response."""

    model_config = ConfigDict(from_attributes=True)

    claim_text: str = Field(..., min_length=1, description="Single verifiable atomic proposition.")
    verdict: ClaimVerdict = Field(
        ...,
        description="Judge verdict against retrieved ground truth: SUPPORTED, CONTRADICTED, or UNSUPPORTED.",
    )
    evidence_quote: str = Field(
        default="",
        description="Exact verbatim quote from the ground-truth corpus supporting or contradicting the claim.",
    )
    source_chunk_id: str | None = Field(
        default=None,
        description="Chunk ID from which `evidence_quote` was extracted, if available.",
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional judge confidence score in [0.0, 1.0].",
    )


class EvaluationResult(BaseModel):
    """Per-question evaluation outcome combining Stage 1 NLI and Stage 2 Atomic Claim verdicts."""

    model_config = ConfigDict(from_attributes=True)

    test_case_id: str = Field(..., min_length=1, description="ID of the evaluated TestCase.")
    tier: TestTier | None = Field(
        default=None,
        description="Tier of the evaluated TestCase for per-tier breakdown and filtering.",
    )
    question: str | None = Field(
        default=None,
        description="Prompt text echoed for UI inspection and export readability.",
    )
    bot_response: str = Field(..., description="Raw response returned by the target chatbot.")
    latency_ms: float = Field(..., ge=0.0, description="End-to-end target response latency in milliseconds.")
    nli_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Stage 1 NLI entailment/confidence score in [0.0, 1.0].",
    )
    nli_label: NLIOutcome | None = Field(
        default=None,
        description="Predicted Stage 1 NLI class (ENTAILMENT, NEUTRAL, or CONTRADICTION).",
    )
    semantic_similarity: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Dense cosine similarity between bot_response and retrieved ground truth.",
    )
    answer_relevance: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Semantic alignment score between the user query and bot_response.",
    )
    claims: list[AtomicClaim] = Field(
        default_factory=list,
        description="Decomposed atomic claims verified in Stage 2.",
    )
    faithfulness_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Ratio of SUPPORTED claims to total claims (or 1.0 on verified abstention).",
    )
    is_hallucinated: bool = Field(
        ...,
        description="True when unsupported/contradicted claims exceed threshold or an unanswerable trap is fabricated.",
    )
    refusal_correct: bool | None = Field(
        default=None,
        description="True if an unanswerable trap was properly refused (None for answerable tiers unless false refusal occurs).",
    )
    retrieved_context_ids: list[str] = Field(
        default_factory=list,
        description="Ground-truth chunk IDs retrieved by VeriRAG's hybrid index during verification.",
    )
    stage_used: Literal[
        "stage1_nli_pass",
        "stage1_nli_contradiction",
        "stage2_claim_judge",
        "refusal_check",
    ] | None = Field(
        default=None,
        description="Pipeline stage that finalized this evaluation result.",
    )
    stability_variance: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional run-to-run faithfulness standard deviation across K repeated probes.",
    )
    error: str | None = Field(
        default=None,
        description="Non-fatal probe or evaluation warning/error message if applicable.",
    )


class TierMetrics(BaseModel):
    """Aggregated evaluation statistics for a single question tier."""

    model_config = ConfigDict(from_attributes=True)

    tier: TestTier
    total_cases: int = Field(..., ge=0)
    avg_faithfulness: float = Field(..., ge=0.0, le=1.0)
    hallucination_rate: float = Field(
        ..., ge=0.0, le=100.0, description="Percentage of hallucinated responses (0-100)."
    )
    refusal_accuracy: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Percentage of unanswerable prompts properly refused (0-100), if applicable.",
    )
    avg_latency_ms: float = Field(..., ge=0.0)


class AuditReport(BaseModel):
    """Complete black-box audit scorecard and IEEE benchmark summary for a target RAG system."""

    model_config = ConfigDict(from_attributes=True)

    audit_id: str = Field(..., min_length=1, description="Unique identifier for the audit run.")
    target_name: str = Field(..., min_length=1, description="Human-readable name of the audited chatbot.")
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when the audit completed.",
    )
    overall_trust_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Composite VeriRAG Trust Score (0-100).",
    )
    hallucination_rate: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Overall hallucination rate percentage across evaluated claims/responses (0-100).",
    )
    refusal_accuracy: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Percentage of Tier 3 unanswerable prompts properly refused (0-100).",
    )
    avg_latency_ms: float = Field(..., ge=0.0, description="Mean chatbot response latency in milliseconds.")
    avg_faithfulness: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Mean faithfulness score across all evaluated responses.",
    )
    total_test_cases: int = Field(default=0, ge=0, description="Total number of evaluated test cases.")
    tier_breakdown: dict[TestTier, TierMetrics] = Field(
        default_factory=dict,
        description="Per-tier breakdown indexed by factual, multi_hop, and unanswerable.",
    )
    results: list[EvaluationResult] = Field(
        default_factory=list,
        description="Detailed per-question evaluation outcomes.",
    )
    config_snapshot: dict[str, Any] = Field(
        default_factory=dict,
        description="Ablation configuration snapshot (chunk_size, retrieval weights, judge model, stability_runs).",
    )

    @model_validator(mode="after")
    def _sync_total_cases(self) -> AuditReport:
        if self.total_test_cases == 0 and self.results:
            self.total_test_cases = len(self.results)
        return self


# ==============================================================================
# Supporting Pipeline & API Contracts
# ==============================================================================


class IngestionRequest(BaseModel):
    """Parameters for crawling URLs or ingesting uploaded documents into a ground-truth corpus."""

    corpus_id: str | None = Field(default=None, description="Optional custom corpus identifier.")
    urls: list[str] = Field(default_factory=list, description="Seed URLs to crawl.")
    raw_texts: dict[str, str] = Field(
        default_factory=dict,
        description="Optional mapping of source_name -> raw markdown/text content.",
    )
    max_depth: int = Field(default=2, ge=0, le=5)
    max_pages: int = Field(default=25, ge=1, le=500)
    chunk_size: int = Field(default=512, ge=64, le=4096)
    chunk_overlap: int = Field(default=64, ge=0, le=1024)

    @model_validator(mode="after")
    def _validate_sources_and_chunking(self) -> IngestionRequest:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")
        if not self.urls and not self.raw_texts:
            raise ValueError("Provide at least one URL or raw_texts entry for ingestion.")
        return self


class IngestionResponse(BaseModel):
    """Summary returned after indexing a ground-truth corpus."""

    corpus_id: str
    sources_processed: int = Field(..., ge=0)
    total_chunks: int = Field(..., ge=0)
    chunk_size: int
    chunk_overlap: int
    sample_chunks: list[DocumentChunk] = Field(default_factory=list)


class RetrievalHit(BaseModel):
    """A ranked chunk returned by the hybrid FAISS + BM25 RRF retriever."""

    chunk: DocumentChunk
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rrf_score: float = 0.0
    rank: int = Field(..., ge=1)


class TestGenerationRequest(BaseModel):
    """Request parameters for generating a 3-tier synthetic Q&A benchmark suite."""

    corpus_id: str = Field(..., min_length=1)
    total_questions: int = Field(default=20, ge=3, le=200)
    tier_weights: dict[TestTier, float] = Field(
        default_factory=lambda: {"factual": 0.4, "multi_hop": 0.35, "unanswerable": 0.25}
    )

    @field_validator("tier_weights")
    @classmethod
    def _validate_weights(cls, weights: dict[TestTier, float]) -> dict[TestTier, float]:
        if any(v < 0.0 for v in weights.values()):
            raise ValueError("tier_weights values must be non-negative.")
        if sum(weights.values()) <= 0.0:
            raise ValueError("Sum of tier_weights must be positive.")
        return weights


class TestSuite(BaseModel):
    """Persisted collection of synthetic or imported TestCase items."""

    dataset_id: str = Field(..., min_length=1)
    corpus_id: str = Field(..., min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    cases: list[TestCase] = Field(default_factory=list)


class BotTargetConfig(BaseModel):
    """Configuration for connecting to a black-box REST chatbot or the built-in mock RAG sandbox."""

    mode: Literal["mock", "rest"] = "mock"
    name: str = Field(default="Reference RAG Sandbox", min_length=1)
    endpoint_url: str | None = Field(default=None, description="Target HTTP POST URL for REST mode.")
    headers: dict[str, str] = Field(default_factory=dict)
    payload_template: dict[str, Any] = Field(
        default_factory=lambda: {"query": "{question}"},
        description="JSON request template; `{question}` placeholder is replaced per probe.",
    )
    response_json_path: str = Field(
        default="answer",
        description="Dot-delimited JSON path used to extract the answer string from the bot response.",
    )
    timeout_sec: float = Field(default=20.0, gt=0.0)
    mock_retrieval_mode: Literal["naive", "hybrid"] = Field(
        default="hybrid",
        description="Retrieval strategy used by the built-in sandbox bot for ablation experiments.",
    )
    rag_profile: Literal[
        "naive_vector_only",
        "hybrid_rrf",
        "strict_prompt_guardrail",
        "loose_hallucinating_prompt",
    ] | None = Field(
        default=None,
        description="Optional LocalBenchmarkRAGBot ablation profile override.",
    )
    mock_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Simulated generation temperature for the built-in sandbox bot.",
    )

    @model_validator(mode="after")
    def _validate_rest_url(self) -> BotTargetConfig:
        if self.mode == "rest" and not self.endpoint_url:
            raise ValueError("endpoint_url is required when BotTargetConfig.mode is 'rest'.")
        return self


class BotProbeResult(BaseModel):
    """Raw telemetry captured from probing the target chatbot for a single TestCase."""

    test_case_id: str
    bot_response: str
    latency_ms: float = Field(..., ge=0.0)
    http_status: int | None = None
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    error: str | None = None


class AuditRequest(BaseModel):
    """Request payload to execute an end-to-end black-box hallucination audit."""

    corpus_id: str = Field(..., min_length=1)
    dataset_id: str | None = None
    test_cases: list[TestCase] = Field(default_factory=list)
    target: BotTargetConfig = Field(default_factory=BotTargetConfig)
    stability_runs: int = Field(default=1, ge=1, le=5)
    run_stage2_on_all: bool = Field(
        default=False,
        description="If True, bypass Stage 1 early-exit and run Stage 2 atomic claim judging on every case.",
    )

    @model_validator(mode="after")
    def _validate_cases_source(self) -> AuditRequest:
        if not self.dataset_id and not self.test_cases:
            raise ValueError("Either dataset_id or inline test_cases must be provided.")
        return self


class HumanAnnotation(BaseModel):
    """Single human researcher annotation used to calibrate VeriRAG via Cohen's Kappa."""

    test_case_id: str = Field(..., min_length=1)
    annotator_id: str = Field(default="researcher_1", min_length=1)
    human_label: HumanVerdict
    notes: str = ""


class CalibrationRequest(BaseModel):
    """Request payload to compute inter-annotator agreement against an existing AuditReport."""

    audit_id: str = Field(..., min_length=1)
    annotations: list[HumanAnnotation] = Field(..., min_length=1)


class CalibrationMetrics(BaseModel):
    """Inter-rater agreement and classification metrics for IEEE human-judge validation."""

    audit_id: str
    sample_size: int = Field(..., ge=1)
    cohens_kappa: float = Field(..., ge=-1.0, le=1.0)
    accuracy: float = Field(..., ge=0.0, le=1.0)
    precision: float = Field(..., ge=0.0, le=1.0)
    recall: float = Field(..., ge=0.0, le=1.0)
    f1_score: float = Field(..., ge=0.0, le=1.0)
    confusion_matrix: dict[str, int] = Field(
        default_factory=dict,
        description="Counts for tp, fp, tn, fn (treating HALLUCINATED as positive class).",
    )
    agreement_interpretation: str = Field(
        default="",
        description="Landis & Koch qualitative Kappa interpretation (e.g., Substantial, Almost Perfect).",
    )
