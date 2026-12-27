"""FastAPI entry point for VeriRAG.

Exposes REST endpoints for ground-truth ingestion, 3-tier synthetic test generation,
black-box RAG auditing, report retrieval, human-judge Cohen's Kappa calibration,
and IEEE booktabs LaTeX export.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.config import settings
from backend.evaluator.claim_judge import ClaimJudge
from backend.evaluator.metrics import build_audit_report, compute_calibration_metrics
from backend.exporter.latex_export import (
    export_report_csv,
    generate_ieee_latex_table,
    list_audit_reports,
    load_audit_report,
    save_audit_report,
)
from backend.generator.test_gen import TestSuiteGenerator, load_test_suite
from backend.ingestion.crawler import (
    ExtractedDocument,
    chunk_documents,
    crawl_website,
    extract_documents_from_bytes,
)
from backend.ingestion.indexer import HybridIndexer
from backend.runner.bot_client import run_bot_probes
from backend.schemas import (
    AuditReport,
    AuditRequest,
    CalibrationMetrics,
    CalibrationRequest,
    IngestionRequest,
    IngestionResponse,
    TestGenerationRequest,
    TestSuite,
)

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Automated Black-Box Hallucination Detection & Evaluation Framework for RAG Systems",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LatexExportRequest(BaseModel):
    """Request payload to generate an IEEE LaTeX table from one or more saved audit IDs."""

    audit_ids: list[str] = Field(..., min_length=1)
    caption: str = (
        "Black-Box RAG Hallucination Evaluation Across Factual, Multi-Hop, "
        "and Unanswerable Tiers (VeriRAG)."
    )
    label: str = "tab:verirag_benchmark"


@app.get("/health", tags=["system"])
async def health_check() -> dict[str, Any]:
    """Return service health and active model/provider configuration."""
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "effective_llm_provider": settings.effective_llm_provider,
        "embedding_model": settings.embedding_model,
        "nli_model": settings.nli_model,
    }


@app.get("/api/corpora", tags=["ingestion"])
async def list_corpora() -> list[dict[str, Any]]:
    """List persisted hybrid-indexed corpora under `data/corpus/`."""
    settings.ensure_directories()
    items: list[dict[str, Any]] = []
    for folder in sorted(settings.corpus_dir.iterdir()):
        if not folder.is_dir():
            continue
        meta_path = folder / "metadata.json"
        if meta_path.exists():
            items.append(json.loads(meta_path.read_text(encoding="utf-8")))
        else:
            items.append({"corpus_id": folder.name})
    return items


@app.get("/api/datasets", tags=["generator"])
async def list_datasets() -> list[dict[str, Any]]:
    """List generated synthetic benchmark datasets under `data/datasets/`."""
    settings.ensure_directories()
    datasets: list[dict[str, Any]] = []
    for path in sorted(settings.datasets_dir.glob("*.json"), reverse=True):
        try:
            suite = TestSuite.model_validate_json(path.read_text(encoding="utf-8"))
            datasets.append(
                {
                    "dataset_id": suite.dataset_id,
                    "corpus_id": suite.corpus_id,
                    "created_at": suite.created_at.isoformat(),
                    "num_cases": len(suite.cases),
                }
            )
        except Exception:
            continue
    return datasets


@app.post("/api/ingest", response_model=IngestionResponse, tags=["ingestion"])
async def ingest_sources(request: Request) -> IngestionResponse:
    """Crawl URLs or extract uploaded `.pdf`/`.md`/`.txt` files and build a persistent HybridIndexer."""
    content_type = request.headers.get("content-type", "").lower()

    urls: list[str] = []
    raw_texts: dict[str, str] = {}
    uploaded_docs: list[ExtractedDocument] = []
    corpus_id: str | None = None
    max_depth = settings.crawl_max_depth
    max_pages = 15
    chunk_size = settings.chunk_size
    chunk_overlap = settings.chunk_overlap

    if "multipart/form-data" in content_type:
        form = await request.form()
        corpus_id = str(form.get("corpus_id") or "").strip() or None
        raw_urls = str(form.get("urls") or form.get("url") or "").strip()
        if raw_urls:
            urls = [u.strip() for u in raw_urls.splitlines() if u.strip()]
        max_depth = int(form.get("max_depth", max_depth))
        max_pages = int(form.get("max_pages", max_pages))
        chunk_size = int(form.get("chunk_size", chunk_size))
        chunk_overlap = int(form.get("chunk_overlap", chunk_overlap))

        for _, value in form.multi_items():
            if hasattr(value, "read") and hasattr(value, "filename"):
                data = await value.read()
                if data:
                    uploaded_docs.extend(
                        extract_documents_from_bytes(
                            data=data,
                            filename=value.filename or "upload.txt",
                        )
                    )
    else:
        try:
            body = await request.json()
            req = IngestionRequest.model_validate(body)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        corpus_id = req.corpus_id
        urls = req.urls
        raw_texts = req.raw_texts
        max_depth = req.max_depth
        max_pages = req.max_pages
        chunk_size = req.chunk_size
        chunk_overlap = req.chunk_overlap

    if not urls and not raw_texts and not uploaded_docs:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one URL, uploaded file, or raw_texts entry.",
        )

    all_docs: list[ExtractedDocument] = list(uploaded_docs)

    for source_name, text in raw_texts.items():
        if text.strip():
            all_docs.append(
                ExtractedDocument(
                    source_url=f"inline://{source_name}",
                    text=text.strip(),
                    title=source_name,
                    metadata={"source_type": "inline"},
                )
            )

    if urls:
        crawl_tasks = [
            crawl_website(start_url=u, max_pages=max_pages, max_depth=max_depth)
            for u in urls
        ]
        crawled_batches = await asyncio.gather(*crawl_tasks)
        for batch in crawled_batches:
            all_docs.extend(batch)

    if not all_docs:
        raise HTTPException(
            status_code=400,
            detail="No extractable text was found from the provided URLs or files.",
        )

    chunks = chunk_documents(all_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise HTTPException(status_code=400, detail="Chunking produced 0 document chunks.")

    resolved_corpus_id = corpus_id or (
        f"corpus_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )

    indexer = HybridIndexer()
    await asyncio.to_thread(indexer.build_index, chunks)
    await asyncio.to_thread(indexer.save_index, resolved_corpus_id)

    return IngestionResponse(
        corpus_id=resolved_corpus_id,
        sources_processed=len(all_docs),
        total_chunks=len(chunks),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        sample_chunks=chunks[:3],
    )


@app.post("/api/generate-tests", response_model=TestSuite, tags=["generator"])
async def generate_tests(req: TestGenerationRequest) -> TestSuite:
    """Generate and persist a 3-tier synthetic Q&A benchmark for an indexed corpus."""
    try:
        indexer = await asyncio.to_thread(HybridIndexer.from_disk, req.corpus_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    generator = TestSuiteGenerator()
    suite, _ = await generator.generate_and_save(
        chunks=indexer.chunks,
        corpus_id=req.corpus_id,
        total_questions=req.total_questions,
        tier_weights=req.tier_weights,
    )
    return suite


@app.post("/api/run-audit", response_model=AuditReport, tags=["auditor"])
async def run_audit(req: AuditRequest) -> AuditReport:
    """Run an end-to-end black-box hallucination audit and persist the resulting `AuditReport`."""
    try:
        indexer = await asyncio.to_thread(HybridIndexer.from_disk, req.corpus_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if req.test_cases:
        test_cases = req.test_cases
    else:
        try:
            suite = await asyncio.to_thread(load_test_suite, req.dataset_id or "")
            test_cases = suite.cases
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not test_cases:
        raise HTTPException(status_code=400, detail="Test suite contains no test cases.")

    probes = await run_bot_probes(
        test_cases=test_cases,
        target_config=req.target,
        indexer=indexer,
        profile=req.target.rag_profile,
    )

    if all(p.error and not p.bot_response.strip() for p in probes):
        raise HTTPException(
            status_code=502,
            detail=f"Target bot failed on all {len(probes)} probes. First error: {probes[0].error}",
        )

    judge = ClaimJudge(indexer=indexer)
    eval_results = await judge.evaluate_batch(
        test_cases=test_cases,
        probes=probes,
        run_stage2_on_all=req.run_stage2_on_all,
    )

    report = build_audit_report(
        target_name=req.target.name,
        results=eval_results,
        test_cases=test_cases,
        config_snapshot={
            "corpus_id": req.corpus_id,
            "dataset_id": req.dataset_id,
            "target_mode": req.target.mode,
            "rag_profile": req.target.rag_profile or req.target.mock_retrieval_mode,
            "judge_provider": settings.effective_llm_provider,
            "nli_model": settings.nli_model,
            "embedding_model": indexer.embedding_model_name,
        },
    )
    await asyncio.to_thread(save_audit_report, report)
    return report


@app.get("/api/reports", tags=["reports"])
async def get_reports(include_results: bool = False) -> list[dict[str, Any]]:
    """List saved audit reports (compact summary by default, or full payloads)."""
    reports = await asyncio.to_thread(list_audit_reports)
    if include_results:
        return [r.model_dump(mode="json") for r in reports]
    return [
        {
            "audit_id": r.audit_id,
            "target_name": r.target_name,
            "created_at": r.created_at.isoformat(),
            "overall_trust_score": r.overall_trust_score,
            "hallucination_rate": r.hallucination_rate,
            "refusal_accuracy": r.refusal_accuracy,
            "avg_latency_ms": r.avg_latency_ms,
            "total_test_cases": r.total_test_cases,
        }
        for r in reports
    ]


@app.get("/api/reports/{audit_id}", response_model=AuditReport, tags=["reports"])
async def get_report_by_id(audit_id: str) -> AuditReport:
    """Fetch a single persisted `AuditReport` by ID."""
    try:
        return await asyncio.to_thread(load_audit_report, audit_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/reports/{audit_id}/csv", tags=["reports"])
async def download_report_csv(audit_id: str) -> dict[str, str]:
    """Export per-question results of an `AuditReport` as CSV text."""
    try:
        report = await asyncio.to_thread(load_audit_report, audit_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"audit_id": audit_id, "csv": export_report_csv(report)}


@app.post("/api/export-latex", tags=["exporter"])
async def export_latex(req: LatexExportRequest) -> dict[str, Any]:
    """Generate an IEEE two-column `booktabs` LaTeX comparison table for selected report IDs."""
    reports: list[AuditReport] = []
    for audit_id in req.audit_ids:
        try:
            reports.append(await asyncio.to_thread(load_audit_report, audit_id))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    latex_code = generate_ieee_latex_table(
        reports=reports,
        caption=req.caption,
        label=req.label,
    )
    return {
        "audit_ids": req.audit_ids,
        "latex": latex_code,
    }


@app.post("/api/calibrate", response_model=CalibrationMetrics, tags=["calibration"])
async def calibrate_human_agreement(req: CalibrationRequest) -> CalibrationMetrics:
    """Compute Cohen's Kappa and F1 between human researcher labels and VeriRAG verdicts."""
    try:
        report = await asyncio.to_thread(load_audit_report, req.audit_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        return compute_calibration_metrics(report=report, annotations=req.annotations)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
