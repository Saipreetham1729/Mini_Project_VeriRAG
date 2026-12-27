"use client";

import { useEffect, useState } from "react";
import { animate, motion, AnimatePresence } from "framer-motion";
import {
  CheckCircle2,
  ChevronDown,
  Clock,
  Download,
  Quote,
  ShieldAlert,
  ShieldCheck,
  XCircle,
  AlertTriangle,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchReportCsv, getReport } from "@/lib/api";
import type {
  AuditReport,
  ClaimVerdict,
  ReportSummary,
  TestTier,
} from "@/lib/types";
import { EditorialCard } from "./EditorialCard";
import { TactileButton } from "./TactileButton";

interface TrustScorecardStepProps {
  reports: ReportSummary[];
  activeReport: AuditReport | null;
  onSelectReport: (report: AuditReport) => void;
}

const CLAIM_STYLE: Record<
  ClaimVerdict,
  { badge: string; icon: typeof CheckCircle2 }
> = {
  SUPPORTED: {
    badge: "bg-emerald-50 text-emerald-800 border-emerald-200",
    icon: CheckCircle2,
  },
  CONTRADICTED: {
    badge: "bg-rose-50 text-rose-800 border-rose-200",
    icon: XCircle,
  },
  UNSUPPORTED: {
    badge: "bg-amber-50 text-amber-800 border-amber-200",
    icon: AlertTriangle,
  },
};

function AnimatedNumber({
  value,
  decimals = 1,
  suffix = "",
}: {
  value: number;
  decimals?: number;
  suffix?: string;
}) {
  const [display, setDisplay] = useState(0);

  useEffect(() => {
    const controls = animate(0, value, {
      duration: 0.75,
      ease: "easeOut",
      onUpdate: (latest) => setDisplay(latest),
    });
    return () => controls.stop();
  }, [value]);

  return (
    <span>
      {display.toFixed(decimals)}
      {suffix}
    </span>
  );
}

export function TrustScorecardStep({
  reports,
  activeReport,
  onSelectReport,
}: TrustScorecardStepProps) {
  const [loadingReport, setLoadingReport] = useState(false);
  const [tierFilter, setTierFilter] = useState<TestTier | "all">("all");
  const [statusFilter, setStatusFilter] = useState<
    "all" | "hallucinated" | "grounded"
  >("all");
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});

  const handleReportChange = async (auditId: string) => {
    setLoadingReport(true);
    try {
      const full = await getReport(auditId);
      onSelectReport(full);
    } finally {
      setLoadingReport(false);
    }
  };

  const handleDownloadCsv = async () => {
    if (!activeReport) return;
    const csv = await fetchReportCsv(activeReport.audit_id);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${activeReport.audit_id}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const toggleExpanded = (id: string) => {
    setExpandedIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  if (!activeReport && reports.length === 0) {
    return (
      <EditorialCard className="p-12 text-center space-y-3">
        <ShieldCheck className="mx-auto h-10 w-10 text-[#4F46E5]" />
        <h3 className="text-lg font-bold text-[#0B0F19]">
          No Audit Reports Available Yet
        </h3>
        <p className="text-sm text-[#334155] max-w-md mx-auto">
          Complete Step 1 and run an audit in Step 2 to view your interactive
          Trust Scorecard and atomic claim citations.
        </p>
      </EditorialCard>
    );
  }

  const chartData = (["factual", "multi_hop", "unanswerable"] as const)
    .map((tier) => {
      const tm = activeReport?.tier_breakdown?.[tier];
      if (!tm) return null;
      return {
        tier:
          tier === "factual"
            ? "Factual"
            : tier === "multi_hop"
            ? "Multi-Hop"
            : "Unanswerable",
        Faithfulness: Number((tm.avg_faithfulness * 100).toFixed(1)),
        "Hallucination Rate": Number(tm.hallucination_rate.toFixed(1)),
        "Refusal Accuracy":
          tm.refusal_accuracy !== null && tm.refusal_accuracy !== undefined
            ? Number(tm.refusal_accuracy.toFixed(1))
            : 0,
      };
    })
    .filter((item): item is NonNullable<typeof item> => item !== null);

  const filteredResults = (activeReport?.results ?? []).filter((r) => {
    const matchesTier = tierFilter === "all" || r.tier === tierFilter;
    const matchesStatus =
      statusFilter === "all" ||
      (statusFilter === "hallucinated" && r.is_hallucinated) ||
      (statusFilter === "grounded" && !r.is_hallucinated);
    return matchesTier && matchesStatus;
  });

  const kpis = activeReport
    ? [
        {
          label: "Overall Trust Score",
          numericValue: activeReport.overall_trust_score,
          valueSuffix: "",
          suffix: "/ 100",
          sub: `${activeReport.total_test_cases} evaluated prompts`,
          accent: "text-[#4F46E5]",
          icon: ShieldCheck,
        },
        {
          label: "Hallucination Rate",
          numericValue: activeReport.hallucination_rate,
          valueSuffix: "%",
          suffix: "",
          sub: "Claim-level unsupported / contradicted",
          accent: "text-rose-600",
          icon: ShieldAlert,
        },
        {
          label: "Refusal Accuracy",
          numericValue: activeReport.refusal_accuracy,
          valueSuffix: "%",
          suffix: "",
          sub: "Tier 3 unanswerable abstention",
          accent: "text-emerald-700",
          icon: CheckCircle2,
        },
        {
          label: "Avg Latency",
          numericValue: activeReport.avg_latency_ms,
          valueSuffix: "",
          suffix: "ms",
          sub: "End-to-end target response time",
          accent: "text-[#334155]",
          icon: Clock,
        },
      ]
    : [];

  return (
    <div className="space-y-8">
      {/* Header & Report Selector */}
      <EditorialCard paddingClassName="p-7" className="flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="text-xs font-semibold uppercase tracking-wider text-[#4F46E5]">
            Audit Scorecard
          </div>
          <h2 className="text-xl font-bold tracking-tight text-[#0B0F19]">
            {activeReport?.target_name || "Select an Audit Report"}
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {reports.length > 0 && (
            <select
              value={activeReport?.audit_id || ""}
              onChange={(e) => handleReportChange(e.target.value)}
              disabled={loadingReport}
              className="editorial-input w-auto min-w-[260px]"
            >
              {reports.map((r) => (
                <option key={r.audit_id} value={r.audit_id}>
                  {r.target_name} ({r.overall_trust_score.toFixed(1)}/100)
                </option>
              ))}
            </select>
          )}
          {activeReport && (
            <TactileButton
              variant="secondary"
              pill
              onClick={handleDownloadCsv}
            >
              <Download className="h-4 w-4 text-[#4F46E5]" />
              Export CSV
            </TactileButton>
          )}
        </div>
      </EditorialCard>

      {/* KPI Stat Cards */}
      {activeReport && (
        <div className="grid grid-cols-1 gap-8 sm:grid-cols-2 lg:grid-cols-4">
          {kpis.map((kpi, idx) => {
            const Icon = kpi.icon;
            return (
              <EditorialCard
                key={kpi.label}
                delay={idx * 0.06}
                hoverLift
                paddingClassName="p-7"
                className="flex flex-col justify-between"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-[#334155]">
                    {kpi.label}
                  </span>
                  <Icon className={`h-4 w-4 ${kpi.accent}`} />
                </div>
                <div className="mt-3 flex items-baseline gap-1.5">
                  <span className="font-mono text-3xl font-bold tracking-tight text-[#0B0F19]">
                    <AnimatedNumber
                      value={kpi.numericValue}
                      suffix={kpi.valueSuffix}
                    />
                  </span>
                  {kpi.suffix && (
                    <span className="font-mono text-sm font-semibold text-[#334155]">
                      {kpi.suffix}
                    </span>
                  )}
                </div>
                <div className="mt-2 text-xs font-medium text-[#334155]">
                  {kpi.sub}
                </div>
              </EditorialCard>
            );
          })}
        </div>
      )}

      {/* Recharts Tier Breakdown */}
      {chartData.length > 0 && (
        <EditorialCard delay={0.12} className="space-y-4">
          <div>
            <h3 className="text-lg font-bold tracking-tight text-[#0B0F19]">
              Tier-by-Tier Performance Breakdown
            </h3>
            <p className="mt-1 text-sm text-[#334155]">
              Comparison of Faithfulness, Hallucination Rate, and Refusal
              Accuracy across Factual, Multi-Hop, and Unanswerable prompts.
            </p>
          </div>
          <div className="h-[340px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chartData}
                margin={{ top: 12, right: 16, left: 0, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" />
                <XAxis
                  dataKey="tier"
                  tick={{ fill: "#0B0F19", fontSize: 13, fontWeight: 600 }}
                  axisLine={{ stroke: "#CBD5E1" }}
                />
                <YAxis
                  domain={[0, 100]}
                  tick={{ fill: "#334155", fontSize: 12 }}
                  axisLine={{ stroke: "#CBD5E1" }}
                  unit="%"
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#FFFFFF",
                    border: "1px solid #E5E7EB",
                    borderRadius: "12px",
                    boxShadow: "0 12px 32px rgba(15,23,42,0.08)",
                    color: "#0B0F19",
                  }}
                />
                <Legend wrapperStyle={{ paddingTop: "12px" }} />
                <Bar
                  dataKey="Faithfulness"
                  fill="#4F46E5"
                  radius={[8, 8, 0, 0]}
                />
                <Bar
                  dataKey="Hallucination Rate"
                  fill="#E11D48"
                  radius={[8, 8, 0, 0]}
                />
                <Bar
                  dataKey="Refusal Accuracy"
                  fill="#0284C7"
                  radius={[8, 8, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </EditorialCard>
      )}

      {/* Question-by-Question Claim Inspector */}
      {activeReport && (
        <EditorialCard delay={0.16} className="space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h3 className="text-lg font-bold tracking-tight text-[#0B0F19]">
                Question-by-Question Claim Inspector
              </h3>
              <p className="mt-1 text-sm text-[#334155]">
                Inspect atomic claim verdicts and exact verbatim ground-truth
                citations.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <select
                value={tierFilter}
                onChange={(e) =>
                  setTierFilter(e.target.value as TestTier | "all")
                }
                className="editorial-input w-auto text-xs font-semibold"
              >
                <option value="all">All Tiers</option>
                <option value="factual">Factual</option>
                <option value="multi_hop">Multi-Hop</option>
                <option value="unanswerable">Unanswerable</option>
              </select>

              <select
                value={statusFilter}
                onChange={(e) =>
                  setStatusFilter(
                    e.target.value as "all" | "hallucinated" | "grounded"
                  )
                }
                className="editorial-input w-auto text-xs font-semibold"
              >
                <option value="all">All Verdicts</option>
                <option value="hallucinated">Hallucinated Only</option>
                <option value="grounded">Grounded Only</option>
              </select>
            </div>
          </div>

          <div className="space-y-4">
            {filteredResults.map((res, rowIdx) => {
              const isOpen =
                expandedIds[res.test_case_id] ?? res.is_hallucinated;
              return (
                <motion.div
                  key={res.test_case_id}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{
                    duration: 0.28,
                    delay: Math.min(rowIdx * 0.04, 0.4),
                  }}
                  className="rounded-2xl border border-[#E5E7EB] bg-[#FFFFFF] overflow-hidden transition-shadow hover:shadow-[0_4px_16px_rgba(15,23,42,0.06)]"
                >
                  <button
                    type="button"
                    onClick={() => toggleExpanded(res.test_case_id)}
                    className="w-full flex items-center justify-between gap-4 px-6 py-4 text-left"
                  >
                    <div className="flex flex-wrap items-center gap-3 min-w-0">
                      <span
                        className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-bold border ${
                          res.is_hallucinated
                            ? "bg-rose-50 text-rose-800 border-rose-200"
                            : "bg-emerald-50 text-emerald-800 border-emerald-200"
                        }`}
                      >
                        {res.is_hallucinated ? "HALLUCINATED" : "GROUNDED"}
                      </span>
                      <span className="rounded-full bg-[#F6F5F1] border border-[#E5E7EB] px-2.5 py-0.5 text-xs font-semibold text-[#334155]">
                        {res.tier || "tier"}
                      </span>
                      <span className="font-semibold text-[#0B0F19] truncate">
                        {res.question || res.test_case_id}
                      </span>
                    </div>

                    <div className="flex items-center gap-4 shrink-0 text-xs text-[#334155]">
                      <span>
                        Faithfulness:{" "}
                        <strong className="font-mono text-[#0B0F19]">
                          {(res.faithfulness_score * 100).toFixed(0)}%
                        </strong>
                      </span>
                      <span>
                        NLI:{" "}
                        <strong className="font-mono text-[#0B0F19]">
                          {res.nli_score.toFixed(2)}
                        </strong>
                      </span>
                      <span>
                        Latency:{" "}
                        <strong className="font-mono text-[#0B0F19]">
                          {res.latency_ms.toFixed(0)}ms
                        </strong>
                      </span>
                      <ChevronDown
                        className={`h-4 w-4 text-[#334155] transition-transform ${
                          isOpen ? "rotate-180" : ""
                        }`}
                      />
                    </div>
                  </button>

                  <AnimatePresence initial={false}>
                    {isOpen && (
                      <motion.div
                        initial={{ opacity: 0, height: 0 }}
                        animate={{ opacity: 1, height: "auto" }}
                        exit={{ opacity: 0, height: 0 }}
                        transition={{ duration: 0.22 }}
                        className="border-t border-[#E5E7EB] bg-[#F6F5F1]/65 px-6 py-5 space-y-4"
                      >
                        <div className="space-y-1">
                          <div className="text-xs font-semibold uppercase tracking-wide text-[#334155]">
                            Chatbot Response
                          </div>
                          <p className="text-sm text-[#0B0F19] leading-relaxed">
                            {res.bot_response || "Empty response"}
                          </p>
                        </div>

                        {res.claims.length > 0 && (
                          <div className="space-y-2.5">
                            <div className="text-xs font-semibold uppercase tracking-wide text-[#334155]">
                              Atomic Claims &amp; Ground-Truth Evidence
                            </div>
                            {res.claims.map((claim, idx) => {
                              const style = CLAIM_STYLE[claim.verdict];
                              const ClaimIcon = style.icon;
                              return (
                                <motion.div
                                  key={`${res.test_case_id}-claim-${idx}`}
                                  initial={{ opacity: 0, x: -6 }}
                                  animate={{ opacity: 1, x: 0 }}
                                  transition={{
                                    duration: 0.2,
                                    delay: idx * 0.04,
                                  }}
                                  className="rounded-xl border border-[#E5E7EB] bg-[#FFFFFF] p-4 space-y-2"
                                >
                                  <div className="flex flex-wrap items-start gap-2.5">
                                    <span
                                      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-bold shrink-0 ${style.badge}`}
                                    >
                                      <ClaimIcon className="h-3.5 w-3.5" />
                                      {claim.verdict}
                                    </span>
                                    <span className="text-sm font-medium text-[#0B0F19]">
                                      {claim.claim_text}
                                    </span>
                                  </div>
                                  {claim.evidence_quote && (
                                    <div className="flex items-start gap-2 rounded-lg bg-[#F6F5F1] px-3 py-2 text-xs text-[#334155] border border-[#E5E7EB]">
                                      <Quote className="h-3.5 w-3.5 text-[#4F46E5] mt-0.5 shrink-0" />
                                      <span>
                                        <strong className="font-mono text-[#0B0F19]">
                                          [{claim.source_chunk_id || "corpus"}]
                                        </strong>{" "}
                                        &ldquo;{claim.evidence_quote}&rdquo;
                                      </span>
                                    </div>
                                  )}
                                </motion.div>
                              );
                            })}
                          </div>
                        )}
                      </motion.div>
                    )}
                  </AnimatePresence>
                </motion.div>
              );
            })}
          </div>
        </EditorialCard>
      )}
    </div>
  );
}
