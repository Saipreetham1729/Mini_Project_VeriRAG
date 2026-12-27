"""IEEE-formatted LaTeX booktabs table generator and JSON/CSV report persistence."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Sequence

from backend.config import settings
from backend.schemas import AuditReport, TestTier


def escape_latex(text: str) -> str:
    """Escape special LaTeX characters so target names and captions compile cleanly."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = text
    for char, escaped in replacements.items():
        out = out.replace(char, escaped)
    return out


def _coerce_reports(
    reports: Sequence[AuditReport | dict[str, Any] | str | Path],
) -> list[AuditReport]:
    """Normalize `AuditReport` instances, dicts, or JSON file paths into `list[AuditReport]`."""
    normalized: list[AuditReport] = []
    for item in reports:
        if isinstance(item, AuditReport):
            normalized.append(item)
        elif isinstance(item, dict):
            normalized.append(AuditReport.model_validate(item))
        elif isinstance(item, (str, Path)):
            path = Path(item)
            if not path.exists():
                path = settings.audits_dir / f"{item}.json"
            normalized.append(AuditReport.model_validate_json(path.read_text(encoding="utf-8")))
        else:
            raise TypeError(f"Unsupported report input type: {type(item)!r}")
    return normalized


def _format_cell(value: float | None, fmt: str, is_best: bool = False) -> str:
    if value is None:
        return "--"
    formatted = format(value, fmt)
    return rf"\textbf{{{formatted}}}" if is_best else formatted


def generate_ieee_latex_table(
    reports: Sequence[AuditReport | dict[str, Any] | str | Path],
    caption: str = (
        "Black-Box RAG Hallucination Evaluation Across Factual, Multi-Hop, "
        "and Unanswerable Tiers (VeriRAG)."
    ),
    label: str = "tab:verirag_benchmark",
) -> str:
    """Generate an IEEE two-column `booktabs` LaTeX comparison table from `AuditReport`s.

    Includes Faithfulness, Hallucination Rate (%), Refusal Accuracy (%), and Latency (ms)
    overall and broken down across Factual, Multi-Hop, and Unanswerable tiers.
    """
    parsed = _coerce_reports(reports)
    if not parsed:
        raise ValueError("At least one AuditReport is required to generate a LaTeX table.")

    multi = len(parsed) > 1

    # Compute column-wise optima when comparing multiple systems
    best_trust = max(r.overall_trust_score for r in parsed)
    best_faith = max(r.avg_faithfulness for r in parsed)
    best_hall = min(r.hallucination_rate for r in parsed)
    best_refusal = max(r.refusal_accuracy for r in parsed)
    best_latency = min(r.avg_latency_ms for r in parsed)

    def _tier_val(report: AuditReport, tier: TestTier, attr: str) -> float | None:
        tm = report.tier_breakdown.get(tier)
        return getattr(tm, attr, None) if tm is not None else None

    factual_faiths = [v for r in parsed if (v := _tier_val(r, "factual", "avg_faithfulness")) is not None]
    multi_faiths = [v for r in parsed if (v := _tier_val(r, "multi_hop", "avg_faithfulness")) is not None]
    unans_refusals = [v for r in parsed if (v := _tier_val(r, "unanswerable", "refusal_accuracy")) is not None]

    best_f_faith = max(factual_faiths) if factual_faiths else None
    best_m_faith = max(multi_faiths) if multi_faiths else None
    best_u_ref = max(unans_refusals) if unans_refusals else None

    lines: list[str] = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{escape_latex(caption)}}}",
        rf"\label{{{label}}}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        (
            r"\textbf{System} & \textbf{Trust} & \textbf{Faith.} & "
            r"\textbf{Halluc. (\%)} & \textbf{Refusal (\%)} & "
            r"\textbf{Fact. F.} & \textbf{Multi. F.} & \textbf{Unans. R. (\%)} & "
            r"\textbf{Lat. (ms)} \\"
        ),
        r"\midrule",
    ]

    for report in parsed:
        f_faith = _tier_val(report, "factual", "avg_faithfulness")
        m_faith = _tier_val(report, "multi_hop", "avg_faithfulness")
        u_ref = _tier_val(report, "unanswerable", "refusal_accuracy")

        row = " & ".join(
            [
                escape_latex(report.target_name),
                _format_cell(report.overall_trust_score, ".1f", multi and report.overall_trust_score == best_trust),
                _format_cell(report.avg_faithfulness, ".2f", multi and report.avg_faithfulness == best_faith),
                _format_cell(report.hallucination_rate, ".1f", multi and report.hallucination_rate == best_hall),
                _format_cell(report.refusal_accuracy, ".1f", multi and report.refusal_accuracy == best_refusal),
                _format_cell(f_faith, ".2f", multi and f_faith is not None and f_faith == best_f_faith),
                _format_cell(m_faith, ".2f", multi and m_faith is not None and m_faith == best_m_faith),
                _format_cell(u_ref, ".1f", multi and u_ref is not None and u_ref == best_u_ref),
                _format_cell(report.avg_latency_ms, ".1f", multi and report.avg_latency_ms == best_latency),
            ]
        )
        lines.append(f"{row} \\\\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


def save_audit_report(report: AuditReport, output_path: str | Path | None = None) -> Path:
    """Persist an `AuditReport` JSON file under `data/audits/`."""
    if output_path is not None:
        target = Path(output_path).resolve()
    else:
        settings.ensure_directories()
        target = (settings.audits_dir / f"{report.audit_id}.json").resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return target


def load_audit_report(audit_id_or_path: str | Path) -> AuditReport:
    """Load an `AuditReport` by `audit_id` or explicit file path."""
    candidate = Path(audit_id_or_path)
    if not candidate.exists():
        candidate = settings.audits_dir / f"{audit_id_or_path}.json"
    if not candidate.exists():
        raise FileNotFoundError(f"AuditReport not found: {audit_id_or_path}")
    return AuditReport.model_validate_json(candidate.read_text(encoding="utf-8"))


def list_audit_reports() -> list[AuditReport]:
    """Return all saved `AuditReport` objects sorted newest-first."""
    settings.ensure_directories()
    reports: list[AuditReport] = []
    for file_path in sorted(settings.audits_dir.glob("*.json"), reverse=True):
        try:
            reports.append(AuditReport.model_validate_json(file_path.read_text(encoding="utf-8")))
        except Exception:
            continue
    reports.sort(key=lambda r: r.created_at, reverse=True)
    return reports


def export_report_csv(report: AuditReport) -> str:
    """Serialize per-question `EvaluationResult` rows from an `AuditReport` as CSV."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "audit_id",
            "target_name",
            "test_case_id",
            "tier",
            "question",
            "bot_response",
            "faithfulness_score",
            "nli_score",
            "nli_label",
            "is_hallucinated",
            "refusal_correct",
            "latency_ms",
            "num_claims",
            "supported_claims",
            "contradicted_claims",
            "unsupported_claims",
        ]
    )
    for res in report.results:
        supported = sum(1 for c in res.claims if c.verdict == "SUPPORTED")
        contradicted = sum(1 for c in res.claims if c.verdict == "CONTRADICTED")
        unsupported = sum(1 for c in res.claims if c.verdict == "UNSUPPORTED")
        writer.writerow(
            [
                report.audit_id,
                report.target_name,
                res.test_case_id,
                res.tier or "",
                res.question or "",
                res.bot_response,
                res.faithfulness_score,
                res.nli_score,
                res.nli_label or "",
                res.is_hallucinated,
                "" if res.refusal_correct is None else res.refusal_correct,
                res.latency_ms,
                len(res.claims),
                supported,
                contradicted,
                unsupported,
            ]
        )
    return buffer.getvalue()
