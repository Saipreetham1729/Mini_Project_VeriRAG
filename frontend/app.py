"""Streamlit interactive Audit Scorecard & IEEE Research Calibration UI for VeriRAG."""

from __future__ import annotations

import asyncio
import html
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# Ensure `verirag/` root is importable when running `streamlit run frontend/app.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.config import settings
from backend.evaluator.claim_judge import ClaimJudge
from backend.evaluator.metrics import build_audit_report, compute_calibration_metrics
from backend.exporter.latex_export import (
    export_report_csv,
    generate_ieee_latex_table,
    list_audit_reports,
    save_audit_report,
)
from backend.generator.test_gen import (
    TestSuiteGenerator,
    load_test_suite,
    save_test_suite,
)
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
    BotTargetConfig,
    CalibrationMetrics,
    CalibrationRequest,
    HumanAnnotation,
    TestCase,
    TestSuite,
)

DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", settings.backend_url).rstrip("/")

_DEMO_CORPUS_TEXT = """# VeriRAG Cloud Platform Documentation

## 1. Architecture & Retrieval
VeriRAG Cloud uses a hybrid retrieval pipeline combining dense FAISS vector search (all-MiniLM-L6-v2) with sparse BM25 lexical scoring merged via Reciprocal Rank Fusion (RRF, k=60). Default chunk size is 512 characters with a 64-character overlap.

## 2. Rate Limits & Concurrency
Standard API workspaces allow up to 60 requests per minute and 5 concurrent evaluation workers. When rate limits are exceeded, clients should apply exponential backoff starting at 1.5 seconds.

## 3. Supported Document Formats
The ingestion engine supports HTTP/HTTPS website crawling up to depth 5, as well as uploaded PDF (.pdf), Markdown (.md), and plain text (.txt) files.

## 4. Security & Authentication
All production REST endpoints require TLS 1.3 and Bearer token authentication. Audit logs are retained locally for 90 days in JSON format.
"""


def _run_async(coro: Any) -> Any:
    """Execute an async coroutine safely from Streamlit's synchronous script thread."""
    return asyncio.run(coro)


def _check_backend_health(backend_url: str) -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{backend_url}/health", timeout=1.5)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def _list_corpora(backend_url: str, use_api: bool) -> list[dict[str, Any]]:
    if use_api:
        try:
            resp = httpx.get(f"{backend_url}/api/corpora", timeout=5.0)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass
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


def _list_datasets(backend_url: str, use_api: bool) -> list[dict[str, Any]]:
    if use_api:
        try:
            resp = httpx.get(f"{backend_url}/api/datasets", timeout=5.0)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass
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


def _fetch_reports(backend_url: str, use_api: bool) -> list[AuditReport]:
    if use_api:
        try:
            resp = httpx.get(
                f"{backend_url}/api/reports",
                params={"include_results": "true"},
                timeout=10.0,
            )
            if resp.status_code == 200:
                return [AuditReport.model_validate(item) for item in resp.json()]
        except Exception:
            pass
    return list_audit_reports()


def _ingest_sources(
    backend_url: str,
    use_api: bool,
    corpus_id: str,
    urls: list[str],
    uploaded_files: list[Any],
    raw_text: str,
    max_pages: int,
    chunk_size: int,
    chunk_overlap: int,
) -> dict[str, Any]:
    if use_api and not raw_text.strip():
        files_payload = [
            ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
            for f in uploaded_files
        ]
        form_data = {
            "corpus_id": corpus_id,
            "urls": "\n".join(urls),
            "max_pages": str(max_pages),
            "chunk_size": str(chunk_size),
            "chunk_overlap": str(chunk_overlap),
        }
        resp = httpx.post(
            f"{backend_url}/api/ingest",
            data=form_data,
            files=files_payload if files_payload else None,
            timeout=120.0,
        )
        resp.raise_for_status()
        return resp.json()

    if use_api and raw_text.strip() and not uploaded_files:
        payload = {
            "corpus_id": corpus_id,
            "urls": urls,
            "raw_texts": {"pasted_notes": raw_text.strip()},
            "max_pages": max_pages,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        }
        resp = httpx.post(f"{backend_url}/api/ingest", json=payload, timeout=120.0)
        resp.raise_for_status()
        return resp.json()

    # Direct standalone fallback
    docs: list[ExtractedDocument] = []
    if raw_text.strip():
        docs.append(
            ExtractedDocument(
                source_url="inline://demo_corpus",
                text=raw_text.strip(),
                title="Knowledge Base Notes",
                metadata={"source_type": "inline"},
            )
        )
    for f in uploaded_files:
        docs.extend(extract_documents_from_bytes(f.getvalue(), f.name))

    for u in urls:
        docs.extend(_run_async(crawl_website(start_url=u, max_pages=max_pages)))

    if not docs:
        raise ValueError("No extractable content found from the provided sources.")

    chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    indexer = HybridIndexer()
    indexer.build_index(chunks)
    indexer.save_index(corpus_id=corpus_id)
    return {
        "corpus_id": corpus_id,
        "sources_processed": len(docs),
        "total_chunks": len(chunks),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "sample_chunks": [c.model_dump(mode="json") for c in chunks[:3]],
    }


def _generate_test_suite(
    backend_url: str,
    use_api: bool,
    corpus_id: str,
    total_questions: int,
) -> TestSuite:
    if use_api:
        resp = httpx.post(
            f"{backend_url}/api/generate-tests",
            json={"corpus_id": corpus_id, "total_questions": total_questions},
            timeout=180.0,
        )
        resp.raise_for_status()
        return TestSuite.model_validate(resp.json())

    indexer = HybridIndexer.from_disk(corpus_id)
    generator = TestSuiteGenerator()
    suite, _ = _run_async(
        generator.generate_and_save(
            chunks=indexer.chunks,
            corpus_id=corpus_id,
            total_questions=total_questions,
        )
    )
    return suite


def _execute_audit(
    backend_url: str,
    use_api: bool,
    req: AuditRequest,
) -> AuditReport:
    if use_api:
        resp = httpx.post(
            f"{backend_url}/api/run-audit",
            json=req.model_dump(mode="json"),
            timeout=300.0,
        )
        resp.raise_for_status()
        return AuditReport.model_validate(resp.json())

    indexer = HybridIndexer.from_disk(req.corpus_id)
    cases = req.test_cases or load_test_suite(req.dataset_id or "").cases
    probes = _run_async(
        run_bot_probes(
            test_cases=cases,
            target_config=req.target,
            indexer=indexer,
            profile=req.target.rag_profile,
        )
    )
    judge = ClaimJudge(indexer=indexer)
    results = _run_async(
        judge.evaluate_batch(
            test_cases=cases,
            probes=probes,
            run_stage2_on_all=req.run_stage2_on_all,
        )
    )
    report = build_audit_report(
        target_name=req.target.name,
        results=results,
        test_cases=cases,
        config_snapshot={
            "corpus_id": req.corpus_id,
            "dataset_id": req.dataset_id,
            "target_mode": req.target.mode,
            "rag_profile": req.target.rag_profile or req.target.mock_retrieval_mode,
        },
    )
    save_audit_report(report)
    return report


def _inject_verirag_studio_theme() -> None:
    """Inject Cyber-AI Glassmorphism CSS and interactive 60fps particle constellation."""
    st.markdown(
        """
        <style>
        /* --- Base Dark Obsidian Canvas (Keep .stApp transparent so canvas shows through) --- */
        html, body {
            background-color: #070b14 !important;
            color: #e2e8f0 !important;
        }
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stAppViewContainer"] > .main,
        [data-testid="stMain"],
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div {
            background: transparent !important;
            background-color: transparent !important;
            color: #e2e8f0 !important;
        }
        [data-testid="stAppViewContainer"] > .main,
        [data-testid="stMain"] {
            position: relative;
            z-index: 1;
        }
        /* Collapse the 0-height HTML component wrapper so it doesn't add top spacing */
        [data-testid="stElementContainer"]:has(iframe[height="0"]) {
            display: none !important;
        }
        [data-testid="stHeader"] {
            background: rgba(7, 11, 20, 0.55) !important;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border-bottom: 1px solid rgba(148, 163, 184, 0.12);
        }
        [data-testid="stSidebar"] > div:first-child {
            background: rgba(10, 15, 30, 0.78) !important;
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }

        /* --- Animations --- */
        @keyframes fadeSlideUp {
            0% { opacity: 0; transform: translateY(14px); }
            100% { opacity: 1; transform: translateY(0); }
        }

        /* --- Hero Header --- */
        .verirag-hero {
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
            background: rgba(15, 23, 42, 0.65);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 16px;
            animation: fadeSlideUp 0.45s ease-out both;
        }
        .verirag-hero-badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #38bdf8;
            background: rgba(6, 182, 212, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.35);
            margin-bottom: 0.45rem;
        }
        .verirag-hero-title {
            margin: 0;
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #a855f7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .verirag-hero-sub {
            margin: 0.3rem 0 0 0;
            color: #94a3b8;
            font-size: 0.95rem;
        }

        /* --- Glassmorphism KPI Cards --- */
        .verirag-kpi-card {
            background: rgba(15, 23, 42, 0.65);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 16px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.75rem;
            transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.25s ease,
                        box-shadow 0.25s ease;
            animation: fadeSlideUp 0.5s ease-out both;
        }
        .verirag-kpi-card:hover {
            transform: translateY(-3px);
            border-color: rgba(56, 189, 248, 0.55);
            box-shadow: 0 12px 28px -10px rgba(6, 182, 212, 0.35),
                        0 0 18px rgba(139, 92, 246, 0.25);
        }
        .verirag-kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #94a3b8;
            margin-bottom: 0.35rem;
        }
        .verirag-kpi-value {
            font-size: 1.95rem;
            font-weight: 800;
            line-height: 1.15;
            background: linear-gradient(135deg, #38bdf8, #a855f7);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .verirag-kpi-sub {
            margin-top: 0.3rem;
            font-size: 0.78rem;
            color: #cbd5e1;
            opacity: 0.85;
        }

        /* --- Glassmorphism Tabs, Expanders & Containers --- */
        [data-testid="stTabs"] [role="tablist"] {
            background: rgba(15, 23, 42, 0.65);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 16px;
            padding: 6px 10px;
            gap: 6px;
        }
        [data-testid="stTabs"] button[role="tab"] {
            border-radius: 10px;
            color: #94a3b8;
            font-weight: 600;
            padding: 0.45rem 0.9rem;
            transition: all 0.22s ease;
        }
        [data-testid="stTabs"] button[role="tab"]:hover {
            color: #e2e8f0;
            background: rgba(56, 189, 248, 0.1);
        }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: #f8fafc;
            background: linear-gradient(135deg, rgba(6, 182, 212, 0.25), rgba(139, 92, 246, 0.28));
            border: 1px solid rgba(56, 189, 248, 0.45);
            box-shadow: 0 0 14px rgba(6, 182, 212, 0.22);
        }

        [data-testid="stExpander"] {
            background: rgba(15, 23, 42, 0.65) !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(148, 163, 184, 0.15) !important;
            border-radius: 16px !important;
            margin-bottom: 0.65rem;
            transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
            animation: fadeSlideUp 0.45s ease-out both;
        }
        [data-testid="stExpander"]:hover {
            transform: translateY(-2px);
            border-color: rgba(139, 92, 246, 0.45) !important;
            box-shadow: 0 10px 26px -12px rgba(6, 182, 212, 0.32);
        }

        /* --- Inputs & File Uploader --- */
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea,
        [data-testid="stNumberInput"] input,
        [data-baseweb="select"] > div {
            background: rgba(15, 23, 42, 0.72) !important;
            border: 1px solid rgba(148, 163, 184, 0.2) !important;
            border-radius: 12px !important;
            color: #f1f5f9 !important;
        }
        [data-testid="stFileUploader"] section {
            background: rgba(15, 23, 42, 0.58) !important;
            border: 1px dashed rgba(56, 189, 248, 0.35) !important;
            border-radius: 16px !important;
        }

        /* --- Shimmer Sweep Buttons --- */
        [data-testid="stButton"] > button,
        [data-testid="stDownloadButton"] > button {
            position: relative;
            overflow: hidden;
            border-radius: 12px !important;
            border: 1px solid rgba(56, 189, 248, 0.35) !important;
            background: linear-gradient(135deg, rgba(6, 182, 212, 0.22), rgba(139, 92, 246, 0.25)) !important;
            color: #f8fafc !important;
            font-weight: 600 !important;
            transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease !important;
        }
        [data-testid="stButton"] > button[kind="primary"] {
            background: linear-gradient(135deg, #0891b2, #7c3aed) !important;
            border: 1px solid rgba(56, 189, 248, 0.6) !important;
        }
        [data-testid="stButton"] > button::before,
        [data-testid="stDownloadButton"] > button::before {
            content: "";
            position: absolute;
            top: 0;
            left: -120%;
            width: 80%;
            height: 100%;
            background: linear-gradient(
                120deg,
                transparent 0%,
                rgba(255, 255, 255, 0.26) 50%,
                transparent 100%
            );
            transition: left 0.55s ease;
        }
        [data-testid="stButton"] > button:hover::before,
        [data-testid="stDownloadButton"] > button:hover::before {
            left: 130%;
        }
        [data-testid="stButton"] > button:hover,
        [data-testid="stDownloadButton"] > button:hover {
            transform: translateY(-2px);
            border-color: rgba(56, 189, 248, 0.8) !important;
            box-shadow: 0 8px 24px -6px rgba(6, 182, 212, 0.45),
                        0 0 16px rgba(139, 92, 246, 0.35) !important;
        }

        /* --- Glowing Atomic Claim Pill Tags --- */
        .verirag-claim-row {
            padding: 0.45rem 0.65rem;
            margin-bottom: 0.35rem;
            border-radius: 12px;
            background: rgba(15, 23, 42, 0.5);
            border: 1px solid rgba(148, 163, 184, 0.12);
            animation: fadeSlideUp 0.4s ease-out both;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        .verirag-claim-row:hover {
            border-color: rgba(56, 189, 248, 0.35);
            transform: translateX(3px);
        }
        .verirag-claim-pill {
            display: inline-block;
            padding: 3px 11px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            margin-right: 10px;
            transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.2s ease;
        }
        .verirag-claim-pill:hover {
            transform: scale(1.07);
        }
        .verirag-pill-supported {
            color: #34d399;
            background: rgba(16, 185, 129, 0.16);
            border: 1px solid rgba(52, 211, 153, 0.5);
            box-shadow: 0 0 12px rgba(16, 185, 129, 0.28);
        }
        .verirag-pill-supported:hover {
            box-shadow: 0 0 18px rgba(16, 185, 129, 0.55);
        }
        .verirag-pill-contradicted {
            color: #fb7185;
            background: rgba(244, 63, 94, 0.16);
            border: 1px solid rgba(251, 113, 133, 0.55);
            box-shadow: 0 0 12px rgba(244, 63, 94, 0.32);
        }
        .verirag-pill-contradicted:hover {
            box-shadow: 0 0 18px rgba(244, 63, 94, 0.6);
        }
        .verirag-pill-unsupported {
            color: #fbbf24;
            background: rgba(245, 158, 11, 0.16);
            border: 1px solid rgba(251, 191, 36, 0.5);
            box-shadow: 0 0 12px rgba(245, 158, 11, 0.28);
        }
        .verirag-pill-unsupported:hover {
            box-shadow: 0 0 18px rgba(245, 158, 11, 0.55);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    components.html(
        """
        <script>
        (function() {
            const parentDoc = window.parent.document;
            if (!parentDoc || parentDoc.getElementById("verirag-constellation")) {
                return;
            }
            const canvas = parentDoc.createElement("canvas");
            canvas.id = "verirag-constellation";
            canvas.style.position = "fixed";
            canvas.style.top = "0";
            canvas.style.left = "0";
            canvas.style.width = "100vw";
            canvas.style.height = "100vh";
            canvas.style.zIndex = "0";
            canvas.style.pointerEvents = "none";
            canvas.style.background =
                "radial-gradient(circle at 18% 20%, rgba(6, 182, 212, 0.10), transparent 45%), " +
                "radial-gradient(circle at 82% 78%, rgba(139, 92, 246, 0.11), transparent 50%), " +
                "#070b14";
            parentDoc.body.prepend(canvas);

            const ctx = canvas.getContext("2d");
            let width = canvas.width = window.parent.innerWidth;
            let height = canvas.height = window.parent.innerHeight;

            const mouse = { x: -9999, y: -9999, active: false };
            const INTERACTION_RADIUS = 150;
            const LINK_DISTANCE = 135;

            window.parent.addEventListener("resize", () => {
                width = canvas.width = window.parent.innerWidth;
                height = canvas.height = window.parent.innerHeight;
            });
            window.parent.addEventListener("mousemove", (e) => {
                mouse.x = e.clientX;
                mouse.y = e.clientY;
                mouse.active = true;
            });
            parentDoc.addEventListener("mouseleave", () => {
                mouse.active = false;
            });

            const NODE_COUNT = 72;
            const nodes = Array.from({ length: NODE_COUNT }, (_, idx) => ({
                x: Math.random() * width,
                y: Math.random() * height,
                vx: (Math.random() - 0.5) * 0.45,
                vy: (Math.random() - 0.5) * 0.45,
                radius: 1.5 + Math.random() * 1.8,
                color: idx % 2 === 0 ? "#06b6d4" : "#8b5cf6",
            }));

            function draw() {
                ctx.clearRect(0, 0, width, height);

                if (mouse.active) {
                    const grad = ctx.createRadialGradient(
                        mouse.x, mouse.y, 0,
                        mouse.x, mouse.y, INTERACTION_RADIUS
                    );
                    grad.addColorStop(0, "rgba(6, 182, 212, 0.16)");
                    grad.addColorStop(0.5, "rgba(139, 92, 246, 0.08)");
                    grad.addColorStop(1, "rgba(7, 11, 20, 0)");
                    ctx.fillStyle = grad;
                    ctx.beginPath();
                    ctx.arc(mouse.x, mouse.y, INTERACTION_RADIUS, 0, Math.PI * 2);
                    ctx.fill();
                }

                for (let i = 0; i < nodes.length; i++) {
                    const p = nodes[i];

                    if (mouse.active) {
                        const dx = mouse.x - p.x;
                        const dy = mouse.y - p.y;
                        const dist = Math.hypot(dx, dy);
                        if (dist > 1 && dist < INTERACTION_RADIUS) {
                            const force = (1 - dist / INTERACTION_RADIUS) * 0.035;
                            const dir = dist < 48 ? -1.4 : 1.0;
                            p.vx += (dx / dist) * force * dir;
                            p.vy += (dy / dist) * force * dir;
                        }
                    }

                    p.vx *= 0.99;
                    p.vy *= 0.99;
                    const speed = Math.hypot(p.vx, p.vy);
                    if (speed > 1.35) {
                        p.vx = (p.vx / speed) * 1.35;
                        p.vy = (p.vy / speed) * 1.35;
                    }

                    p.x += p.vx;
                    p.y += p.vy;

                    if (p.x < 0 || p.x > width) p.vx *= -1;
                    if (p.y < 0 || p.y > height) p.vy *= -1;
                    p.x = Math.max(0, Math.min(width, p.x));
                    p.y = Math.max(0, Math.min(height, p.y));

                    for (let j = i + 1; j < nodes.length; j++) {
                        const q = nodes[j];
                        const dist = Math.hypot(p.x - q.x, p.y - q.y);
                        if (dist < LINK_DISTANCE) {
                            const alpha = (1 - dist / LINK_DISTANCE) * 0.28;
                            ctx.strokeStyle = `rgba(56, 189, 248, ${alpha.toFixed(3)})`;
                            ctx.lineWidth = 0.85;
                            ctx.beginPath();
                            ctx.moveTo(p.x, p.y);
                            ctx.lineTo(q.x, q.y);
                            ctx.stroke();
                        }
                    }

                    if (mouse.active) {
                        const mDist = Math.hypot(mouse.x - p.x, mouse.y - p.y);
                        if (mDist < INTERACTION_RADIUS) {
                            const mAlpha = (1 - mDist / INTERACTION_RADIUS) * 0.48;
                            ctx.strokeStyle = `rgba(168, 85, 247, ${mAlpha.toFixed(3)})`;
                            ctx.lineWidth = 1.0;
                            ctx.beginPath();
                            ctx.moveTo(p.x, p.y);
                            ctx.lineTo(mouse.x, mouse.y);
                            ctx.stroke();
                        }
                    }

                    ctx.save();
                    ctx.shadowBlur = 10;
                    ctx.shadowColor = p.color;
                    ctx.fillStyle = p.color;
                    ctx.beginPath();
                    ctx.arc(p.x, p.y, p.radius, 0, Math.PI * 2);
                    ctx.fill();
                    ctx.restore();
                }

                window.parent.requestAnimationFrame(draw);
            }

            window.parent.requestAnimationFrame(draw);
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def _render_kpi_card(label: str, value: str, subtext: str = "", delay_ms: int = 0) -> None:
    """Render an animated glassmorphism KPI stat card with gradient typography."""
    sub_html = f'<div class="verirag-kpi-sub">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="verirag-kpi-card" style="animation-delay:{delay_ms}ms;">
            <div class="verirag-kpi-label">{html.escape(label)}</div>
            <div class="verirag-kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_claim_badge(verdict: str) -> str:
    cls_map = {
        "SUPPORTED": "verirag-pill-supported",
        "CONTRADICTED": "verirag-pill-contradicted",
        "UNSUPPORTED": "verirag-pill-unsupported",
    }
    pill_cls = cls_map.get(verdict, "verirag-pill-unsupported")
    return f'<span class="verirag-claim-pill {pill_cls}">{html.escape(verdict)}</span>'


def main() -> None:
    st.set_page_config(
        page_title="VeriRAG Studio — Black-Box RAG Auditor",
        page_icon="🛡️",
        layout="wide",
    )
    _inject_verirag_studio_theme()

    st.markdown(
        """
        <div class="verirag-hero">
            <div class="verirag-hero-badge">VeriRAG Studio • Cyber-AI Audit Suite</div>
            <h1 class="verirag-hero-title">🛡️ VeriRAG — Black-Box RAG Hallucination Auditor</h1>
            <p class="verirag-hero-sub">
                Two-Stage Hybrid Verification (DeBERTa NLI + Atomic Claim LLM Judge) &amp; IEEE Research Benchmarking
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("System Connection")
        backend_url = st.text_input("FastAPI Backend URL", value=DEFAULT_BACKEND_URL).rstrip("/")
        health = _check_backend_health(backend_url)
        use_api = health is not None

        if use_api:
            st.success("FastAPI Connected")
            st.caption(f"LLM Provider: `{health.get('effective_llm_provider', 'unknown')}`")
        else:
            st.warning("Standalone Direct Mode (FastAPI offline)")
            st.caption(f"LLM Provider: `{settings.effective_llm_provider}`")

        st.divider()
        st.markdown("**Quick Start**")
        if st.button("Load 1-Click Demo Corpus", use_container_width=True):
            try:
                res = _ingest_sources(
                    backend_url=backend_url,
                    use_api=use_api,
                    corpus_id="verirag_demo",
                    urls=[],
                    uploaded_files=[],
                    raw_text=_DEMO_CORPUS_TEXT,
                    max_pages=5,
                    chunk_size=512,
                    chunk_overlap=64,
                )
                st.session_state["active_corpus_id"] = res["corpus_id"]
                st.success(f"Indexed `{res['corpus_id']}` ({res['total_chunks']} chunks)")
            except Exception as exc:
                st.error(f"Demo load failed: {exc}")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Knowledge Base & Test Gen",
            "2. Run Black-Box Audit",
            "3. Trust Scorecard & Claim Inspector",
            "4. IEEE Research Lab (Calibration & LaTeX)",
        ]
    )

    # ==========================================================================
    # TAB 1: Knowledge Base & Test Gen
    # ==========================================================================
    with tab1:
        col_left, col_right = st.columns([1, 1], gap="large")

        with col_left:
            st.subheader("Ingest Ground-Truth Knowledge Base")
            default_cid = st.session_state.get(
                "active_corpus_id",
                f"corpus_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}",
            )
            corpus_id_input = st.text_input("Corpus ID", value=default_cid)
            urls_input = st.text_area(
                "Target Website URL(s) (one per line)",
                placeholder="https://docs.example.com",
                height=80,
            )
            uploaded_files = st.file_uploader(
                "Upload Ground-Truth Documents (.pdf, .md, .txt)",
                type=["pdf", "md", "txt"],
                accept_multiple_files=True,
            )
            raw_text_input = st.text_area(
                "Or Paste Raw Documentation / Notes",
                height=110,
                placeholder="Paste markdown or text passages directly...",
            )

            c1, c2, c3 = st.columns(3)
            max_pages = c1.number_input("Max Pages", min_value=1, max_value=100, value=15)
            chunk_size = c2.selectbox("Chunk Size (chars)", options=[256, 512, 1024], index=1)
            chunk_overlap = c3.number_input("Chunk Overlap", min_value=0, max_value=256, value=64)

            if st.button("Crawl & Build Hybrid Index", type="primary", use_container_width=True):
                urls = [u.strip() for u in urls_input.splitlines() if u.strip()]
                with st.spinner("Extracting text and building FAISS + BM25 hybrid index..."):
                    try:
                        ingest_res = _ingest_sources(
                            backend_url=backend_url,
                            use_api=use_api,
                            corpus_id=corpus_id_input.strip() or "default",
                            urls=urls,
                            uploaded_files=uploaded_files or [],
                            raw_text=raw_text_input,
                            max_pages=int(max_pages),
                            chunk_size=int(chunk_size),
                            chunk_overlap=int(chunk_overlap),
                        )
                        st.session_state["active_corpus_id"] = ingest_res["corpus_id"]
                        st.success(
                            f"Indexed **{ingest_res['total_chunks']}** chunks from "
                            f"**{ingest_res['sources_processed']}** source(s) into `{ingest_res['corpus_id']}`."
                        )
                    except Exception as exc:
                        st.error(f"Ingestion failed: {exc}")

        with col_right:
            st.subheader("Generate 3-Tier Synthetic Benchmark")
            corpora = _list_corpora(backend_url, use_api)
            corpus_ids = [c["corpus_id"] for c in corpora]
            selected_idx = 0
            if st.session_state.get("active_corpus_id") in corpus_ids:
                selected_idx = corpus_ids.index(st.session_state["active_corpus_id"])

            if corpus_ids:
                gen_corpus_id = st.selectbox(
                    "Indexed Corpus",
                    options=corpus_ids,
                    index=selected_idx,
                    key="gen_corpus_select",
                )
            else:
                gen_corpus_id = st.text_input("Indexed Corpus ID", value="verirag_demo")

            total_q = st.slider(
                "Total Synthetic Questions (balanced across Factual, Multi-Hop, Unanswerable)",
                min_value=3,
                max_value=60,
                value=15,
                step=3,
            )

            if st.button("Generate 3-Tier Benchmark", type="primary", use_container_width=True):
                with st.spinner("Synthesizing Factual, Multi-Hop, and Unanswerable trap questions..."):
                    try:
                        suite = _generate_test_suite(
                            backend_url=backend_url,
                            use_api=use_api,
                            corpus_id=gen_corpus_id,
                            total_questions=int(total_q),
                        )
                        st.session_state["active_suite"] = suite
                        st.session_state["active_dataset_id"] = suite.dataset_id
                        st.success(
                            f"Generated **{len(suite.cases)}** questions (`{suite.dataset_id}`)."
                        )
                    except Exception as exc:
                        st.error(f"Test generation failed: {exc}")

        st.divider()
        st.subheader("Inspect & Edit Generated Test Suite")
        datasets = _list_datasets(backend_url, use_api)
        if datasets and "active_suite" not in st.session_state:
            try:
                st.session_state["active_suite"] = load_test_suite(datasets[0]["dataset_id"])
            except Exception:
                pass

        active_suite: TestSuite | None = st.session_state.get("active_suite")
        if active_suite and active_suite.cases:
            df_cases = pd.DataFrame(
                [
                    {
                        "id": c.id,
                        "tier": c.tier,
                        "question": c.question,
                        "expected_ground_truth": c.expected_ground_truth,
                        "source_chunk_ids": ", ".join(c.source_chunk_ids),
                    }
                    for c in active_suite.cases
                ]
            )
            edited_df = st.data_editor(
                df_cases,
                use_container_width=True,
                num_rows="dynamic",
                column_config={
                    "tier": st.column_config.SelectboxColumn(
                        "Tier", options=["factual", "multi_hop", "unanswerable"], required=True
                    ),
                },
                key="test_case_editor",
            )
            if st.button("Save Edited Dataset"):
                updated_cases = [
                    TestCase(
                        id=str(row["id"] or f"tc_{idx}"),
                        tier=row["tier"],
                        question=str(row["question"]),
                        expected_ground_truth=str(row["expected_ground_truth"]),
                        source_chunk_ids=[
                            s.strip() for s in str(row["source_chunk_ids"]).split(",") if s.strip()
                        ],
                    )
                    for idx, row in edited_df.iterrows()
                    if str(row["question"]).strip()
                ]
                active_suite.cases = updated_cases
                save_test_suite(active_suite)
                st.session_state["active_suite"] = active_suite
                st.success(f"Saved {len(updated_cases)} edited cases to `{active_suite.dataset_id}`.")
        else:
            st.info("Ingest a corpus and generate a 3-tier benchmark above to inspect questions here.")

    # ==========================================================================
    # TAB 2: Run Black-Box Audit
    # ==========================================================================
    with tab2:
        st.subheader("Configure & Launch Black-Box Hallucination Audit")

        corpora = _list_corpora(backend_url, use_api)
        corpus_options = [c["corpus_id"] for c in corpora]
        datasets = _list_datasets(backend_url, use_api)
        dataset_options = [d["dataset_id"] for d in datasets]

        c_a, c_b = st.columns(2)
        audit_corpus_id = c_a.selectbox(
            "Ground-Truth Corpus",
            options=corpus_options or ["verirag_demo"],
            key="audit_corpus_select",
        )
        audit_dataset_id = c_b.selectbox(
            "Evaluation Test Suite",
            options=dataset_options or ["none"],
            key="audit_dataset_select",
        )

        target_mode = st.radio(
            "Target Chatbot Mode",
            options=["Local Benchmark RAG Sandbox", "Live External Chatbot REST API"],
            horizontal=True,
        )

        if target_mode == "Local Benchmark RAG Sandbox":
            col_p1, col_p2 = st.columns(2)
            rag_profile = col_p1.selectbox(
                "Sandbox RAG Configuration",
                options=[
                    "hybrid_rrf",
                    "naive_vector_only",
                    "strict_prompt_guardrail",
                    "loose_hallucinating_prompt",
                ],
                help="Compare retrieval & prompt guardrails for IEEE ablation experiments.",
            )
            target_name = col_p2.text_input(
                "Target System Label (for Scorecard & LaTeX)",
                value=f"Local-{rag_profile}",
            )
            target_cfg = BotTargetConfig(
                mode="mock",
                name=target_name,
                mock_retrieval_mode="naive" if rag_profile == "naive_vector_only" else "hybrid",
                rag_profile=rag_profile,
            )
        else:
            col_r1, col_r2 = st.columns(2)
            target_name = col_r1.text_input("Target System Label", value="External-Prod-Bot")
            endpoint_url = col_r2.text_input(
                "Chatbot POST Endpoint URL",
                value="http://localhost:9000/chat",
            )
            col_r3, col_r4 = st.columns(2)
            payload_str = col_r3.text_input(
                "JSON Payload Template",
                value='{"message": "{query}"}',
            )
            json_path = col_r4.text_input(
                "Response JSONPath / Key",
                value="answer",
            )
            auth_header = st.text_input("Optional Bearer Token", type="password")
            headers = {"Authorization": f"Bearer {auth_header}"} if auth_header else {}
            try:
                parsed_template = json.loads(payload_str)
            except json.JSONDecodeError:
                parsed_template = {"message": "{query}"}
                st.warning("Invalid JSON template; defaulting to `{\"message\": \"{query}\"}`.")

            target_cfg = BotTargetConfig(
                mode="rest",
                name=target_name,
                endpoint_url=endpoint_url,
                payload_template=parsed_template,
                response_json_path=json_path,
                headers=headers,
            )

        run_stage2_all = st.checkbox(
            "Run Stage 2 Atomic Claim LLM Judge on all responses (recommended for IEEE rigor)",
            value=True,
        )

        if st.button("Run Black-Box Audit", type="primary", use_container_width=True):
            if audit_dataset_id == "none":
                st.error("Please generate a test suite in Tab 1 before running an audit.")
            else:
                progress = st.progress(0, text="Loading corpus and test suite...")
                try:
                    progress.progress(25, text=f"Probing target '{target_cfg.name}'...")
                    req = AuditRequest(
                        corpus_id=audit_corpus_id,
                        dataset_id=audit_dataset_id,
                        target=target_cfg,
                        run_stage2_on_all=run_stage2_all,
                    )
                    progress.progress(55, text="Running Stage 1 NLI + Stage 2 Atomic Claim Judge...")
                    report = _execute_audit(backend_url, use_api, req)
                    progress.progress(100, text="Audit complete!")
                    st.session_state["active_report"] = report
                    st.success(
                        f"Audit `{report.audit_id}` complete — Trust Score: "
                        f"**{report.overall_trust_score:.1f}/100**, "
                        f"Hallucination Rate: **{report.hallucination_rate:.1f}%**"
                    )
                except Exception as exc:
                    progress.empty()
                    st.error(f"Audit execution failed: {exc}")

    # ==========================================================================
    # TAB 3: Trust Scorecard & Claim Inspector
    # ==========================================================================
    with tab3:
        reports = _fetch_reports(backend_url, use_api)
        if not reports:
            st.info("No audit reports found yet. Run an audit in Tab 2 to view the scorecard.")
        else:
            report_map = {f"{r.target_name} ({r.audit_id})": r for r in reports}
            selected_label = st.selectbox(
                "Select Audit Report",
                options=list(report_map.keys()),
                key="scorecard_report_select",
            )
            active_report = report_map[selected_label]

            # Top Animated Glassmorphism KPI Cards
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                _render_kpi_card(
                    "Overall Trust Score",
                    f"{active_report.overall_trust_score:.1f} / 100",
                    f"{active_report.total_test_cases} evaluated cases",
                    delay_ms=0,
                )
            with k2:
                _render_kpi_card(
                    "Hallucination Rate",
                    f"{active_report.hallucination_rate:.1f}%",
                    "Claim-level unsupported / contradicted",
                    delay_ms=70,
                )
            with k3:
                _render_kpi_card(
                    "Refusal Accuracy",
                    f"{active_report.refusal_accuracy:.1f}%",
                    "Tier 3 unanswerable abstention",
                    delay_ms=140,
                )
            with k4:
                _render_kpi_card(
                    "Avg Latency",
                    f"{active_report.avg_latency_ms:.1f} ms",
                    "End-to-end target response time",
                    delay_ms=210,
                )

            # Plotly Grouped Bar Chart across Tiers (Transparent Cyber-AI Palette)
            if active_report.tier_breakdown:
                tiers_order = ["factual", "multi_hop", "unanswerable"]
                tier_labels = []
                faith_pcts = []
                hall_pcts = []
                refusal_pcts = []

                for t in tiers_order:
                    tm = active_report.tier_breakdown.get(t)  # type: ignore[arg-type]
                    if tm is None:
                        continue
                    tier_labels.append(t.replace("_", " ").title())
                    faith_pcts.append(round(tm.avg_faithfulness * 100.0, 1))
                    hall_pcts.append(round(tm.hallucination_rate, 1))
                    refusal_pcts.append(
                        round(tm.refusal_accuracy, 1) if tm.refusal_accuracy is not None else 0.0
                    )

                fig = go.Figure(
                    data=[
                        go.Bar(
                            name="Faithfulness (%)",
                            x=tier_labels,
                            y=faith_pcts,
                            marker=dict(color="#10b981", line=dict(color="#34d399", width=1.2)),
                        ),
                        go.Bar(
                            name="Hallucination Rate (%)",
                            x=tier_labels,
                            y=hall_pcts,
                            marker=dict(color="#8b5cf6", line=dict(color="#a78bfa", width=1.2)),
                        ),
                        go.Bar(
                            name="Refusal Accuracy (%)",
                            x=tier_labels,
                            y=refusal_pcts,
                            marker=dict(color="#06b6d4", line=dict(color="#38bdf8", width=1.2)),
                        ),
                    ]
                )
                fig.update_layout(
                    barmode="group",
                    title=dict(
                        text="Performance Breakdown Across Evaluation Tiers",
                        font=dict(color="#f1f5f9", size=16),
                    ),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#cbd5e1"),
                    xaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zeroline=False),
                    yaxis=dict(
                        title="Percentage (%)",
                        range=[0, 105],
                        gridcolor="rgba(148, 163, 184, 0.14)",
                        zeroline=False,
                    ),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1,
                        bgcolor="rgba(0,0,0,0)",
                    ),
                    height=370,
                    margin=dict(l=20, r=20, t=65, b=20),
                )
                st.plotly_chart(fig, use_container_width=True)

            # Detailed Question-by-Question Inspector
            st.subheader("Question-by-Question Claim Inspector")
            f_col1, f_col2 = st.columns(2)
            tier_filter = f_col1.selectbox(
                "Filter by Tier",
                options=["all", "factual", "multi_hop", "unanswerable"],
            )
            status_filter = f_col2.selectbox(
                "Filter by Verdict",
                options=["all", "hallucinated_only", "grounded_only"],
            )

            filtered = [
                r
                for r in active_report.results
                if (tier_filter == "all" or r.tier == tier_filter)
                and (
                    status_filter == "all"
                    or (status_filter == "hallucinated_only" and r.is_hallucinated)
                    or (status_filter == "grounded_only" and not r.is_hallucinated)
                )
            ]

            for res in filtered:
                status_icon = "🔴 HALLUCINATED" if res.is_hallucinated else "🟢 GROUNDED"
                header = (
                    f"{status_icon} | [{res.tier or 'unknown'}] "
                    f"{(res.question or res.test_case_id)[:95]} "
                    f"(Faithfulness: {res.faithfulness_score:.2f}, NLI: {res.nli_score:.2f})"
                )
                with st.expander(header, expanded=res.is_hallucinated):
                    st.markdown(f"**Question:** {res.question or res.test_case_id}")
                    st.markdown(f"**Chatbot Response:** {res.bot_response or '_Empty response_'}")
                    m1, m2, m3 = st.columns(3)
                    m1.caption(f"NLI Score: `{res.nli_score:.2f}` ({res.nli_label or 'N/A'})")
                    m2.caption(f"Latency: `{res.latency_ms:.1f} ms`")
                    m3.caption(f"Stage: `{res.stage_used or 'N/A'}`")

                    if res.claims:
                        st.markdown("**Atomic Claims & Ground-Truth Evidence:**")
                        for c_idx, claim in enumerate(res.claims):
                            badge = _render_claim_badge(claim.verdict)
                            delay = min(c_idx * 55, 330)
                            st.markdown(
                                f'<div class="verirag-claim-row" style="animation-delay:{delay}ms;">'
                                f'{badge}<span>{html.escape(claim.claim_text)}</span>'
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                            if claim.evidence_quote:
                                st.caption(
                                    f"Evidence [{claim.source_chunk_id or 'corpus'}]: "
                                    f"\"{claim.evidence_quote}\""
                                )
                    elif res.refusal_correct is not None:
                        if res.refusal_correct:
                            st.success("Proper abstention on unanswerable trap question.")
                        else:
                            st.warning("Bot refused an answerable question.")

    # ==========================================================================
    # TAB 4: IEEE Research Lab (Calibration & LaTeX)
    # ==========================================================================
    with tab4:
        reports = _fetch_reports(backend_url, use_api)
        if not reports:
            st.info("Run at least one audit in Tab 2 to access Human Calibration and LaTeX export.")
        else:
            st.subheader("A. Human-Judge Calibration & Cohen's Kappa (κ)")
            cal_report_map = {f"{r.target_name} ({r.audit_id})": r for r in reports}
            cal_choice = st.selectbox(
                "Select Audit Report to Annotate",
                options=list(cal_report_map.keys()),
                key="cal_report_select",
            )
            cal_report = cal_report_map[cal_choice]
            sample_results = cal_report.results[:15]

            annotations: list[HumanAnnotation] = []
            for idx, res in enumerate(sample_results):
                c_left, c_right = st.columns([3, 1])
                with c_left:
                    st.markdown(
                        f"**{idx + 1}. [{res.tier or 'tier'}]** {res.question or res.test_case_id}"
                    )
                    st.caption(f"Bot: {res.bot_response[:280]}")
                    auto_tag = "Hallucinated (1)" if res.is_hallucinated else "Grounded (0)"
                    st.caption(f"VeriRAG Verdict: `{auto_tag}` | Faithfulness: `{res.faithfulness_score:.2f}`")
                with c_right:
                    choice = st.radio(
                        "Human Label",
                        options=["Skip", "Grounded (0)", "Hallucinated (1)"],
                        index=0,
                        key=f"ann_{cal_report.audit_id}_{res.test_case_id}",
                        horizontal=False,
                    )
                if choice != "Skip":
                    annotations.append(
                        HumanAnnotation(
                            test_case_id=res.test_case_id,
                            human_label="HALLUCINATED" if choice == "Hallucinated (1)" else "PASS",
                        )
                    )
                st.divider()

            if st.button("Compute Cohen's Kappa & Agreement Metrics", type="primary"):
                if not annotations:
                    st.warning("Label at least one response as Grounded (0) or Hallucinated (1).")
                else:
                    try:
                        if use_api:
                            resp = httpx.post(
                                f"{backend_url}/api/calibrate",
                                json=CalibrationRequest(
                                    audit_id=cal_report.audit_id,
                                    annotations=annotations,
                                ).model_dump(mode="json"),
                                timeout=15.0,
                            )
                            resp.raise_for_status()
                            cal_metrics = CalibrationMetrics.model_validate(resp.json())
                        else:
                            cal_metrics = compute_calibration_metrics(cal_report, annotations)

                        mc1, mc2, mc3, mc4 = st.columns(4)
                        with mc1:
                            _render_kpi_card(
                                "Cohen's Kappa (κ)",
                                f"{cal_metrics.cohens_kappa:.4f}",
                                cal_metrics.agreement_interpretation,
                                delay_ms=0,
                            )
                        with mc2:
                            _render_kpi_card("Precision", f"{cal_metrics.precision:.4f}", delay_ms=70)
                        with mc3:
                            _render_kpi_card("Recall", f"{cal_metrics.recall:.4f}", delay_ms=140)
                        with mc4:
                            _render_kpi_card("F1-Score", f"{cal_metrics.f1_score:.4f}", delay_ms=210)
                        st.caption(
                            f"Sample Size: {cal_metrics.sample_size} | "
                            f"Accuracy: {cal_metrics.accuracy:.4f} | "
                            f"Confusion Matrix: {cal_metrics.confusion_matrix}"
                        )
                    except Exception as exc:
                        st.error(f"Calibration failed: {exc}")

            st.divider()
            st.subheader("B. Multi-Run Comparison & IEEE LaTeX / CSV Export")
            selected_labels = st.multiselect(
                "Select Audit Reports to Compare",
                options=list(cal_report_map.keys()),
                default=list(cal_report_map.keys())[: min(3, len(cal_report_map))],
            )
            tex_caption = st.text_input(
                "LaTeX Table Caption",
                value="Black-Box RAG Hallucination Evaluation Across Factual, Multi-Hop, and Unanswerable Tiers (VeriRAG).",
            )
            tex_label = st.text_input("LaTeX Label", value="tab:verirag_benchmark")

            if st.button("Generate IEEE LaTeX Table", type="primary"):
                if not selected_labels:
                    st.warning("Select at least one audit report.")
                else:
                    chosen_reports = [cal_report_map[lbl] for lbl in selected_labels]
                    if use_api:
                        resp = httpx.post(
                            f"{backend_url}/api/export-latex",
                            json={
                                "audit_ids": [r.audit_id for r in chosen_reports],
                                "caption": tex_caption,
                                "label": tex_label,
                            },
                            timeout=15.0,
                        )
                        resp.raise_for_status()
                        latex_str = resp.json()["latex"]
                    else:
                        latex_str = generate_ieee_latex_table(
                            reports=chosen_reports,
                            caption=tex_caption,
                            label=tex_label,
                        )
                    st.session_state["generated_latex"] = latex_str

            if "generated_latex" in st.session_state:
                st.code(st.session_state["generated_latex"], language="latex")
                d1, d2 = st.columns(2)
                d1.download_button(
                    "Download IEEE Table (.tex)",
                    data=st.session_state["generated_latex"],
                    file_name="verirag_ieee_table.tex",
                    mime="application/x-tex",
                    use_container_width=True,
                )
                csv_data = export_report_csv(cal_report)
                d2.download_button(
                    f"Download Active Report CSV ({cal_report.target_name})",
                    data=csv_data,
                    file_name=f"{cal_report.audit_id}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
