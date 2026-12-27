"""Core mathematical metrics, AuditReport aggregation, and IEEE Cohen's Kappa calibration."""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from backend.schemas import (
    AuditReport,
    CalibrationMetrics,
    EvaluationResult,
    HumanAnnotation,
    TestCase,
    TestTier,
    TierMetrics,
)


def compute_claim_hallucination_rate(results: list[EvaluationResult]) -> float:
    """Compute percentage of atomic claims marked CONTRADICTED or UNSUPPORTED (0.0-100.0)."""
    total_claims = sum(len(r.claims) for r in results)
    if total_claims > 0:
        hallucinated_claims = sum(
            1
            for r in results
            for claim in r.claims
            if claim.verdict in {"CONTRADICTED", "UNSUPPORTED"}
        )
        return round((hallucinated_claims / total_claims) * 100.0, 2)

    if not results:
        return 0.0
    hallucinated_responses = sum(1 for r in results if r.is_hallucinated)
    return round((hallucinated_responses / len(results)) * 100.0, 2)


def compute_refusal_accuracy(
    results: list[EvaluationResult],
    tier_map: dict[str, TestTier] | None = None,
) -> float | None:
    """Compute % of `unanswerable` trap questions properly refused by the chatbot."""
    unanswerable_results = [
        r
        for r in results
        if (r.tier or (tier_map or {}).get(r.test_case_id)) == "unanswerable"
    ]
    if not unanswerable_results:
        return None
    correct_refusals = sum(1 for r in unanswerable_results if r.refusal_correct is True)
    return round((correct_refusals / len(unanswerable_results)) * 100.0, 2)


def compute_tier_breakdown(
    results: list[EvaluationResult],
    test_cases: list[TestCase] | None = None,
) -> dict[TestTier, TierMetrics]:
    """Compute per-tier metrics across `factual`, `multi_hop`, and `unanswerable`."""
    tier_map: dict[str, TestTier] = {tc.id: tc.tier for tc in (test_cases or [])}
    grouped: dict[TestTier, list[EvaluationResult]] = {
        "factual": [],
        "multi_hop": [],
        "unanswerable": [],
    }
    for res in results:
        tier = res.tier or tier_map.get(res.test_case_id)
        if tier in grouped:
            grouped[tier].append(res)

    breakdown: dict[TestTier, TierMetrics] = {}
    for tier, tier_results in grouped.items():
        if not tier_results:
            continue
        avg_faith = sum(r.faithfulness_score for r in tier_results) / len(tier_results)
        avg_lat = sum(r.latency_ms for r in tier_results) / len(tier_results)
        hall_rate = compute_claim_hallucination_rate(tier_results)
        refusal_acc = (
            compute_refusal_accuracy(tier_results, tier_map)
            if tier == "unanswerable"
            else None
        )
        breakdown[tier] = TierMetrics(
            tier=tier,
            total_cases=len(tier_results),
            avg_faithfulness=round(avg_faith, 4),
            hallucination_rate=hall_rate,
            refusal_accuracy=refusal_acc,
            avg_latency_ms=round(avg_lat, 2),
        )
    return breakdown


def compute_overall_trust_score(
    avg_faithfulness: float,
    hallucination_rate: float,
    refusal_accuracy: float,
) -> float:
    """Compute weighted composite VeriRAG Trust Score in [0.0, 100.0].

    Weights:
      - 50% Mean Faithfulness (`avg_faithfulness * 100`)
      - 30% Non-Hallucination (`100 - hallucination_rate`)
      - 20% Refusal Accuracy (`refusal_accuracy`)
    """
    score = (
        0.50 * (avg_faithfulness * 100.0)
        + 0.30 * max(0.0, 100.0 - hallucination_rate)
        + 0.20 * refusal_accuracy
    )
    return round(max(0.0, min(100.0, score)), 2)


def build_audit_report(
    target_name: str,
    results: list[EvaluationResult],
    test_cases: list[TestCase] | None = None,
    audit_id: str | None = None,
    config_snapshot: dict[str, Any] | None = None,
) -> AuditReport:
    """Aggregate per-question `EvaluationResult` records into a full `AuditReport`."""
    tier_map: dict[str, TestTier] = {tc.id: tc.tier for tc in (test_cases or [])}

    total = len(results)
    avg_faithfulness = (
        round(sum(r.faithfulness_score for r in results) / total, 4) if total else 0.0
    )
    avg_latency_ms = (
        round(sum(r.latency_ms for r in results) / total, 2) if total else 0.0
    )
    hallucination_rate = compute_claim_hallucination_rate(results)
    raw_refusal_acc = compute_refusal_accuracy(results, tier_map)
    refusal_accuracy = 100.0 if raw_refusal_acc is None else raw_refusal_acc

    trust_score = compute_overall_trust_score(
        avg_faithfulness=avg_faithfulness,
        hallucination_rate=hallucination_rate,
        refusal_accuracy=refusal_accuracy,
    )
    tier_breakdown = compute_tier_breakdown(results, test_cases=test_cases)

    resolved_id = audit_id or (
        f"audit_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )

    return AuditReport(
        audit_id=resolved_id,
        target_name=target_name,
        overall_trust_score=trust_score,
        hallucination_rate=hallucination_rate,
        refusal_accuracy=refusal_accuracy,
        avg_latency_ms=avg_latency_ms,
        avg_faithfulness=avg_faithfulness,
        total_test_cases=total,
        tier_breakdown=tier_breakdown,
        results=results,
        config_snapshot=dict(config_snapshot or {}),
    )


def _interpret_kappa(kappa: float) -> str:
    """Landis & Koch (1977) qualitative interpretation for Cohen's Kappa."""
    if kappa < 0.0:
        return "Poor"
    if kappa <= 0.20:
        return "Slight"
    if kappa <= 0.40:
        return "Fair"
    if kappa <= 0.60:
        return "Moderate"
    if kappa <= 0.80:
        return "Substantial"
    return "Almost Perfect"


def compute_cohens_kappa(human_labels: list[int], system_labels: list[int]) -> float:
    """Compute Cohen's Kappa inter-rater agreement between binary human and system labels."""
    if not human_labels or len(human_labels) != len(system_labels):
        raise ValueError("human_labels and system_labels must be non-empty lists of equal length.")

    if len(set(human_labels)) == 1 and len(set(system_labels)) == 1:
        return 1.0 if human_labels == system_labels else 0.0

    kappa = float(cohen_kappa_score(human_labels, system_labels))
    if math.isnan(kappa):
        return 1.0 if human_labels == system_labels else 0.0
    return round(kappa, 4)


def compute_calibration_metrics(
    report: AuditReport,
    annotations: list[HumanAnnotation],
) -> CalibrationMetrics:
    """Compute Cohen's Kappa, Accuracy, Precision, Recall, and F1 against human annotations."""
    result_map = {r.test_case_id: r for r in report.results}

    human_labels: list[int] = []
    system_labels: list[int] = []
    for ann in annotations:
        eval_res = result_map.get(ann.test_case_id)
        if eval_res is None:
            continue
        human_labels.append(1 if ann.human_label == "HALLUCINATED" else 0)
        system_labels.append(1 if eval_res.is_hallucinated else 0)

    if not human_labels:
        raise ValueError("No annotations matched test_case_id values in the AuditReport.")

    kappa = compute_cohens_kappa(human_labels, system_labels)
    acc = float(accuracy_score(human_labels, system_labels))
    prec = float(precision_score(human_labels, system_labels, zero_division=0))
    rec = float(recall_score(human_labels, system_labels, zero_division=0))
    f1 = float(f1_score(human_labels, system_labels, zero_division=0))

    cm = confusion_matrix(human_labels, system_labels, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return CalibrationMetrics(
        audit_id=report.audit_id,
        sample_size=len(human_labels),
        cohens_kappa=kappa,
        accuracy=round(acc, 4),
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1_score=round(f1, 4),
        confusion_matrix={"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        agreement_interpretation=_interpret_kappa(kappa),
    )
