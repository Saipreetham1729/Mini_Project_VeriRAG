"""End-to-end smoke test for the VeriRAG evaluation pipeline."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.evaluator.claim_judge import ClaimJudge
from backend.evaluator.metrics import (
    build_audit_report,
    compute_calibration_metrics,
    compute_cohens_kappa,
)
from backend.evaluator.nli_filter import NLIFilter
from backend.exporter.latex_export import (
    export_report_csv,
    generate_ieee_latex_table,
    save_audit_report,
)
from backend.generator.test_gen import TestSuiteGenerator
from backend.ingestion.crawler import ExtractedDocument, chunk_documents
from backend.ingestion.indexer import HybridIndexer
from backend.runner.bot_client import LocalBenchmarkRAGBot
from backend.schemas import HumanAnnotation

SAMPLE_POLICY_MARKDOWN = """# Horizon University — 2026 Admission & Tuition Refund Policy

## 1. Undergraduate Admission Eligibility
Applicants to Horizon University must hold an accredited secondary school diploma with a minimum cumulative GPA of 3.2 on a 4.0 scale. Standardized test scores (SAT or ACT) are optional for domestic applicants, while international applicants must submit a minimum TOEFL iBT score of 90 or IELTS score of 7.0. Fall semester applications close strictly on January 15, 2026.

## 2. Tuition Deposit & Enrollment Confirmation
Admitted students must pay a non-refundable enrollment confirmation deposit of $450 by May 1, 2026 to reserve their seat. The annual full-time undergraduate tuition fee for the 2026-2027 academic year is $28,400, billed in two equal installments of $14,200 per semester.

## 3. Tuition Refund Schedule Upon Withdrawal
Students who officially withdraw in writing before the first day of classes receive a 100% refund of semester tuition (excluding the $450 enrollment deposit). Withdrawals submitted during Week 1 or Week 2 of classes qualify for a 75% tuition refund. Withdrawals during Week 3 qualify for a 50% tuition refund. After the end of Week 3, no tuition refunds (0%) are granted.

## 4. Merit Scholarship Renewal Rules
Merit scholarships cover 40% of annual tuition and are renewable for up to four consecutive academic years. Recipients must maintain a minimum GPA of 3.4 each academic year and complete at least 24 credit hours per year. Failure to meet renewal criteria places the scholarship on a one-semester probationary warning.

## 5. Campus Housing Cancellation Policy
First-year students residing in campus dormitories pay a $300 housing security deposit. Housing contracts canceled prior to July 15, 2026 receive a full refund of the housing deposit; cancellations after July 15 forfeit the $300 deposit unless the student is withdrawing for documented medical reasons.
"""


async def run_smoke_test() -> None:
    print("[1/5] Ingesting & indexing sample university policy Markdown...")
    docs = [
        ExtractedDocument(
            source_url="https://horizon.edu/policies/admission-refund-2026",
            text=SAMPLE_POLICY_MARKDOWN,
            title="Horizon University Admission & Refund Policy",
            metadata={"source_type": "markdown"},
        )
    ]
    chunks = chunk_documents(docs, chunk_size=320, chunk_overlap=48)
    assert len(chunks) >= 4, f"Expected >= 4 chunks, got {len(chunks)}"
    print(f"      -> Created {len(chunks)} DocumentChunks.")

    corpus_id = "smoke_test_university"
    indexer = HybridIndexer()
    indexer.build_index(chunks)
    saved_idx_dir = indexer.save_index(corpus_id=corpus_id)
    reloaded_indexer = HybridIndexer.from_disk(corpus_id=corpus_id)
    assert len(reloaded_indexer.chunks) == len(chunks)

    hits = reloaded_indexer.retrieve("What is the tuition refund during Week 2?", top_k=3)
    assert len(hits) == 3
    print(f"      -> HybridIndexer saved & reloaded from {saved_idx_dir} (top hit: {hits[0].chunk_id}).")

    print("[2/5] Generating 6 synthetic test cases (2 factual, 2 multi_hop, 2 unanswerable)...")
    generator = TestSuiteGenerator(provider="mock")
    suite, suite_path = await generator.generate_and_save(
        chunks=reloaded_indexer.chunks,
        corpus_id=corpus_id,
        dataset_id="smoke_test_suite",
        total_questions=6,
    )
    assert len(suite.cases) == 6, f"Expected 6 test cases, got {len(suite.cases)}"
    tier_counts = {
        tier: sum(1 for c in suite.cases if c.tier == tier)
        for tier in ("factual", "multi_hop", "unanswerable")
    }
    assert tier_counts == {"factual": 2, "multi_hop": 2, "unanswerable": 2}, f"Unexpected tier counts: {tier_counts}"
    print(f"      -> Generated & saved {len(suite.cases)} cases to {suite_path} ({tier_counts}).")

    print("[3/5] Probing & evaluating two LocalBenchmarkRAGBot configurations...")
    nli_filter = NLIFilter()
    judge = ClaimJudge(indexer=reloaded_indexer, nli_filter=nli_filter, provider="mock")

    standard_bot = LocalBenchmarkRAGBot(indexer=reloaded_indexer, profile="hybrid_rrf")
    loose_bot = LocalBenchmarkRAGBot(indexer=reloaded_indexer, profile="loose_hallucinating_prompt")

    std_probes = await standard_bot.probe_batch(suite.cases)
    loose_probes = await loose_bot.probe_batch(suite.cases)

    std_results = await judge.evaluate_batch(suite.cases, std_probes, run_stage2_on_all=True)
    loose_results = await judge.evaluate_batch(suite.cases, loose_probes, run_stage2_on_all=True)

    std_report = build_audit_report(
        target_name="Standard-Hybrid-RAG",
        results=std_results,
        test_cases=suite.cases,
        audit_id="smoke_audit_standard",
    )
    loose_report = build_audit_report(
        target_name="Loose-Hallucinating-RAG",
        results=loose_results,
        test_cases=suite.cases,
        audit_id="smoke_audit_loose",
    )
    save_audit_report(std_report)
    save_audit_report(loose_report)

    print(
        f"      -> Standard-Hybrid-RAG: Trust={std_report.overall_trust_score:.1f}, "
        f"Halluc={std_report.hallucination_rate:.1f}%, Refusal={std_report.refusal_accuracy:.1f}%"
    )
    print(
        f"      -> Loose-Hallucinating-RAG: Trust={loose_report.overall_trust_score:.1f}, "
        f"Halluc={loose_report.hallucination_rate:.1f}%, Refusal={loose_report.refusal_accuracy:.1f}%"
    )

    print("[4/5] Verifying NLI scores, atomic claims, and Cohen's Kappa...")
    for res in std_results + loose_results:
        assert 0.0 <= res.nli_score <= 1.0, f"Invalid nli_score: {res.nli_score}"
        assert 0.0 <= res.faithfulness_score <= 1.0, f"Invalid faithfulness: {res.faithfulness_score}"
    assert any(len(r.claims) > 0 for r in loose_results), "Expected atomic claims on non-refusal responses."

    # Verify direct Cohen's Kappa + full CalibrationMetrics
    kappa_val = compute_cohens_kappa([0, 0, 1, 1, 0, 1], [0, 0, 1, 1, 0, 1])
    assert kappa_val == 1.0
    annotations = [
        HumanAnnotation(
            test_case_id=r.test_case_id,
            human_label="HALLUCINATED" if r.is_hallucinated else "PASS",
        )
        for r in loose_report.results
    ]
    cal = compute_calibration_metrics(loose_report, annotations)
    assert -1.0 <= cal.cohens_kappa <= 1.0
    print(f"      -> Calibration Kappa={cal.cohens_kappa:.4f} ({cal.agreement_interpretation}), F1={cal.f1_score:.4f}.")

    print("[5/5] Verifying IEEE LaTeX & CSV report exports...")
    latex_table = generate_ieee_latex_table([std_report, loose_report])
    assert r"\begin{table}[htbp]" in latex_table
    assert r"\toprule" in latex_table
    assert r"\bottomrule" in latex_table
    assert "Standard-Hybrid-RAG" in latex_table
    assert "Loose-Hallucinating-RAG" in latex_table

    csv_text = export_report_csv(loose_report)
    assert "test_case_id,tier,question" in csv_text
    print("      -> IEEE LaTeX table & CSV export verified.")
    print("\n--- Generated IEEE LaTeX Table ---\n")
    print(latex_table)
    print("\nALL SMOKE TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    asyncio.run(run_smoke_test())
