"use client";

import { useEffect, useState, type FormEvent } from "react";
import Link from "next/link";
import { motion } from "framer-motion";
import {
  ArrowLeft,
  Check,
  Copy,
  Download,
  FileCode2,
  FlaskConical,
  KeyRound,
  Lock,
  ShieldCheck,
  AlertCircle,
} from "lucide-react";
import {
  calibrateHumanAgreement,
  exportLatexTable,
  fetchReportCsv,
  getReport,
  listReports,
} from "@/lib/api";
import type {
  AuditReport,
  CalibrationMetrics,
  HumanAnnotation,
  ReportSummary,
} from "@/lib/types";
import { EditorialCard } from "@/components/EditorialCard";
import { TactileButton } from "@/components/TactileButton";

const RESEARCH_PIN = process.env.NEXT_PUBLIC_RESEARCH_PIN || "2026";
const SESSION_KEY = "verirag_ieee_lab_unlocked";

type LabelChoice = "skip" | "PASS" | "HALLUCINATED";

export default function IeeeLabPage() {
  const [unlocked, setUnlocked] = useState(false);
  const [pinInput, setPinInput] = useState("");
  const [pinError, setPinError] = useState<string | null>(null);

  const [reports, setReports] = useState<ReportSummary[]>([]);
  const [selectedAuditId, setSelectedAuditId] = useState("");
  const [activeReport, setActiveReport] = useState<AuditReport | null>(null);
  const [annotations, setAnnotations] = useState<Record<string, LabelChoice>>({});

  const [calibrating, setCalibrating] = useState(false);
  const [calMetrics, setCalMetrics] = useState<CalibrationMetrics | null>(null);
  const [calError, setCalError] = useState<string | null>(null);

  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [caption, setCaption] = useState(
    "Black-Box RAG Hallucination Evaluation Across Factual, Multi-Hop, and Unanswerable Tiers (VeriRAG)."
  );
  const [label, setLabel] = useState("tab:verirag_benchmark");
  const [exportingLatex, setExportingLatex] = useState(false);
  const [latexOutput, setLatexOutput] = useState("");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (typeof window !== "undefined") {
      if (window.sessionStorage.getItem(SESSION_KEY) === "1") {
        setUnlocked(true);
      }
    }
  }, []);

  useEffect(() => {
    if (!unlocked) return;
    listReports()
      .then((list) => {
        setReports(list);
        if (list.length > 0) {
          setSelectedAuditId((prev) => prev || list[0].audit_id);
          setCompareIds((prev) =>
            prev.length > 0 ? prev : list.slice(0, 3).map((r) => r.audit_id)
          );
        }
      })
      .catch(() => setReports([]));
  }, [unlocked]);

  useEffect(() => {
    if (!unlocked || !selectedAuditId) return;
    getReport(selectedAuditId)
      .then((rep) => {
        setActiveReport(rep);
        setAnnotations({});
        setCalMetrics(null);
      })
      .catch(() => setActiveReport(null));
  }, [unlocked, selectedAuditId]);

  const handleUnlock = (e: FormEvent) => {
    e.preventDefault();
    if (pinInput.trim() === RESEARCH_PIN) {
      setUnlocked(true);
      setPinError(null);
      if (typeof window !== "undefined") {
        window.sessionStorage.setItem(SESSION_KEY, "1");
      }
    } else {
      setPinError("Invalid research passcode.");
    }
  };

  const handleLock = () => {
    setUnlocked(false);
    setPinInput("");
    if (typeof window !== "undefined") {
      window.sessionStorage.removeItem(SESSION_KEY);
    }
  };

  const handleCalibrate = async () => {
    if (!activeReport) return;
    const payloadAnnotations: HumanAnnotation[] = Object.entries(annotations)
      .filter(([, choice]) => choice !== "skip")
      .map(([testCaseId, choice]) => ({
        test_case_id: testCaseId,
        human_label: choice === "HALLUCINATED" ? "HALLUCINATED" : "PASS",
      }));

    if (payloadAnnotations.length === 0) {
      setCalError("Label at least one response as Grounded (0) or Hallucinated (1).");
      return;
    }

    setCalibrating(true);
    setCalError(null);
    try {
      const metrics = await calibrateHumanAgreement({
        audit_id: activeReport.audit_id,
        annotations: payloadAnnotations,
      });
      setCalMetrics(metrics);
    } catch (err) {
      setCalError(err instanceof Error ? err.message : "Calibration failed.");
    } finally {
      setCalibrating(false);
    }
  };

  const toggleCompareId = (auditId: string) => {
    setCompareIds((prev) =>
      prev.includes(auditId)
        ? prev.filter((id) => id !== auditId)
        : [...prev, auditId]
    );
  };

  const handleGenerateLatex = async () => {
    if (compareIds.length === 0) return;
    setExportingLatex(true);
    try {
      const res = await exportLatexTable({
        audit_ids: compareIds,
        caption,
        label,
      });
      setLatexOutput(res.latex);
    } finally {
      setExportingLatex(false);
    }
  };

  const handleCopyLatex = async () => {
    if (!latexOutput) return;
    await navigator.clipboard.writeText(latexOutput);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const handleDownloadFile = (content: string, filename: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadCsv = async () => {
    if (!activeReport) return;
    const csv = await fetchReportCsv(activeReport.audit_id);
    handleDownloadFile(csv, `${activeReport.audit_id}.csv`, "text/csv;charset=utf-8;");
  };

  return (
    <div className="relative min-h-screen">
      <header className="sticky top-0 z-30 border-b border-[#E5E7EB] bg-[#FFFFFF]/85 backdrop-blur-xl">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-8 py-4">
          <div className="flex items-center gap-3.5">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#4F46E5] text-[#FFFFFF] shadow-[inset_0_1px_0_rgba(255,255,255,0.25),0_2px_8px_rgba(79,70,229,0.25)]">
              <FlaskConical className="h-5 w-5" />
            </div>
            <div>
              <div className="text-base font-bold text-[#0B0F19]">
                VeriRAG — IEEE Research Lab
              </div>
              <div className="text-xs font-medium text-[#334155]">
                Private Human Calibration &amp; LaTeX Benchmark Exporter
              </div>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {unlocked && (
              <TactileButton variant="secondary" pill onClick={handleLock}>
                <Lock className="h-3.5 w-3.5" />
                Lock Lab
              </TactileButton>
            )}
            <Link
              href="/"
              className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FFFFFF] px-4 py-2 text-xs font-semibold text-[#0B0F19] shadow-sm hover:bg-[#F6F5F1]"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Back to Public Auditor
            </Link>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-8 py-12">
        {!unlocked ? (
          <motion.div
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            className="mx-auto mt-12 max-w-md"
          >
            <EditorialCard className="space-y-6 text-center">
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-[#4F46E5]/10 text-[#4F46E5] border border-[#4F46E5]/20">
                <KeyRound className="h-6 w-6" />
              </div>
              <div>
                <h1 className="text-xl font-bold text-[#0B0F19]">
                  Research Lab Passcode Gate
                </h1>
                <p className="mt-1 text-sm text-[#334155]">
                  Enter the researcher PIN to access Cohen&apos;s Kappa calibration
                  and IEEE LaTeX benchmark exports.
                </p>
              </div>

              <form onSubmit={handleUnlock} className="space-y-4 text-left">
                <div>
                  <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
                    Passcode
                  </label>
                  <input
                    type="password"
                    value={pinInput}
                    onChange={(e) => setPinInput(e.target.value)}
                    placeholder="Enter research PIN..."
                    className="editorial-input font-mono text-center tracking-widest"
                    autoFocus
                  />
                </div>

                {pinError && (
                  <div className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs font-medium text-rose-800">
                    <AlertCircle className="h-4 w-4 shrink-0" />
                    <span>{pinError}</span>
                  </div>
                )}

                <TactileButton type="submit" className="w-full">
                  <ShieldCheck className="h-4 w-4" />
                  Unlock Research Lab
                </TactileButton>
              </form>
            </EditorialCard>
          </motion.div>
        ) : (
          <div className="space-y-8">
            {/* Section A: Human-Judge Calibration */}
            <EditorialCard className="space-y-6">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h2 className="text-xl font-bold text-[#0B0F19]">
                    A. Human-Judge Calibration &amp; Cohen&apos;s Kappa (κ)
                  </h2>
                  <p className="mt-1 text-sm text-[#334155]">
                    Label sampled responses as Grounded (0) or Hallucinated (1)
                    to measure inter-rater agreement with VeriRAG.
                  </p>
                </div>

                <select
                  value={selectedAuditId}
                  onChange={(e) => setSelectedAuditId(e.target.value)}
                  className="editorial-input w-auto min-w-[260px]"
                >
                  {reports.map((r) => (
                    <option key={r.audit_id} value={r.audit_id}>
                      {r.target_name} ({r.audit_id})
                    </option>
                  ))}
                </select>
              </div>

              {activeReport && activeReport.results.length > 0 ? (
                <div className="space-y-4">
                  {activeReport.results.slice(0, 15).map((res, idx) => {
                    const currentChoice = annotations[res.test_case_id] ?? "skip";
                    return (
                      <div
                        key={res.test_case_id}
                        className="rounded-2xl border border-[#E5E7EB] bg-[#F6F5F1]/60 p-5 flex flex-col gap-4 md:flex-row md:items-center md:justify-between"
                      >
                        <div className="space-y-1.5 max-w-2xl">
                          <div className="flex items-center gap-2 text-xs font-semibold text-[#334155]">
                            <span className="font-mono">#{idx + 1}</span>
                            <span className="rounded-full bg-[#FFFFFF] border border-[#E5E7EB] px-2 py-0.5 text-[#0B0F19]">
                              {res.tier || "tier"}
                            </span>
                            <span>
                              VeriRAG:{" "}
                              <strong
                                className={
                                  res.is_hallucinated
                                    ? "text-rose-700"
                                    : "text-emerald-700"
                                }
                              >
                                {res.is_hallucinated
                                  ? "Hallucinated (1)"
                                  : "Grounded (0)"}
                              </strong>
                            </span>
                          </div>
                          <div className="text-sm font-semibold text-[#0B0F19]">
                            {res.question || res.test_case_id}
                          </div>
                          <p className="text-xs text-[#334155] line-clamp-3">
                            {res.bot_response}
                          </p>
                        </div>

                        <div className="flex items-center gap-2 shrink-0">
                          {(
                            [
                              { id: "PASS", label: "Grounded (0)" },
                              { id: "HALLUCINATED", label: "Hallucinated (1)" },
                              { id: "skip", label: "Skip" },
                            ] as const
                          ).map((opt) => (
                            <button
                              key={opt.id}
                              type="button"
                              onClick={() =>
                                setAnnotations((prev) => ({
                                  ...prev,
                                  [res.test_case_id]: opt.id,
                                }))
                              }
                              className={`rounded-xl border px-3 py-1.5 text-xs font-semibold transition-all ${
                                currentChoice === opt.id
                                  ? opt.id === "HALLUCINATED"
                                    ? "bg-rose-600 text-white border-rose-600"
                                    : opt.id === "PASS"
                                    ? "bg-emerald-600 text-white border-emerald-600"
                                    : "bg-[#0B0F19] text-white border-[#0B0F19]"
                                  : "bg-[#FFFFFF] text-[#334155] border-[#E5E7EB] hover:border-[#CBD5E1]"
                              }`}
                            >
                              {opt.label}
                            </button>
                          ))}
                        </div>
                      </div>
                    );
                  })}

                  {calError && (
                    <div className="rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
                      {calError}
                    </div>
                  )}

                  <TactileButton loading={calibrating} onClick={handleCalibrate}>
                    Compute Cohen&apos;s Kappa &amp; Agreement Metrics
                  </TactileButton>

                  {calMetrics && (
                    <div className="grid grid-cols-2 gap-4 pt-2 sm:grid-cols-4">
                      <div className="rounded-2xl border border-[#4F46E5]/30 bg-[#4F46E5]/5 p-5">
                        <div className="text-xs font-semibold uppercase text-[#4F46E5]">
                          Cohen&apos;s Kappa (κ)
                        </div>
                        <div className="mt-1 font-mono text-2xl font-extrabold text-[#0B0F19]">
                          {calMetrics.cohens_kappa.toFixed(4)}
                        </div>
                        <div className="text-xs font-medium text-[#4F46E5] mt-1">
                          {calMetrics.agreement_interpretation} (n=
                          {calMetrics.sample_size})
                        </div>
                      </div>
                      <div className="rounded-2xl border border-[#E5E7EB] bg-[#F6F5F1] p-5">
                        <div className="text-xs font-semibold uppercase text-[#334155]">
                          Precision
                        </div>
                        <div className="mt-1 font-mono text-2xl font-extrabold text-[#0B0F19]">
                          {calMetrics.precision.toFixed(4)}
                        </div>
                      </div>
                      <div className="rounded-2xl border border-[#E5E7EB] bg-[#F6F5F1] p-5">
                        <div className="text-xs font-semibold uppercase text-[#334155]">
                          Recall
                        </div>
                        <div className="mt-1 font-mono text-2xl font-extrabold text-[#0B0F19]">
                          {calMetrics.recall.toFixed(4)}
                        </div>
                      </div>
                      <div className="rounded-2xl border border-[#E5E7EB] bg-[#F6F5F1] p-5">
                        <div className="text-xs font-semibold uppercase text-[#334155]">
                          F1-Score
                        </div>
                        <div className="mt-1 font-mono text-2xl font-extrabold text-[#0B0F19]">
                          {calMetrics.f1_score.toFixed(4)}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <div className="rounded-xl border border-[#E5E7EB] bg-[#F6F5F1] p-6 text-sm text-[#334155]">
                  No audit reports available to annotate yet.
                </div>
              )}
            </EditorialCard>

            {/* Section B: Multi-Run IEEE LaTeX & CSV Export */}
            <EditorialCard delay={0.08} className="space-y-6">
              <div>
                <h2 className="text-xl font-bold text-[#0B0F19]">
                  B. Multi-Run IEEE LaTeX &amp; CSV Exporter
                </h2>
                <p className="mt-1 text-sm text-[#334155]">
                  Select multiple audit runs to generate a publication-ready
                  IEEE two-column <code className="font-mono text-xs">booktabs</code>{" "}
                  comparison table.
                </p>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {reports.map((rep) => {
                  const checked = compareIds.includes(rep.audit_id);
                  return (
                    <label
                      key={rep.audit_id}
                      className={`flex items-start gap-3 rounded-xl border p-4 cursor-pointer transition-all ${
                        checked
                          ? "border-[#4F46E5] bg-[#4F46E5]/5"
                          : "border-[#E5E7EB] bg-[#FFFFFF]"
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleCompareId(rep.audit_id)}
                        className="mt-0.5 h-4 w-4 rounded accent-[#4F46E5]"
                      />
                      <div className="min-w-0">
                        <div className="text-sm font-semibold text-[#0B0F19] truncate">
                          {rep.target_name}
                        </div>
                        <div className="font-mono text-xs text-[#334155]">
                          Trust: {rep.overall_trust_score.toFixed(1)} | Halluc:{" "}
                          {rep.hallucination_rate.toFixed(1)}%
                        </div>
                      </div>
                    </label>
                  );
                })}
              </div>

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <div className="sm:col-span-2">
                  <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
                    Table Caption
                  </label>
                  <input
                    type="text"
                    value={caption}
                    onChange={(e) => setCaption(e.target.value)}
                    className="editorial-input"
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
                    LaTeX Label
                  </label>
                  <input
                    type="text"
                    value={label}
                    onChange={(e) => setLabel(e.target.value)}
                    className="editorial-input font-mono text-xs"
                  />
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <TactileButton
                  loading={exportingLatex}
                  disabled={compareIds.length === 0}
                  onClick={handleGenerateLatex}
                >
                  <FileCode2 className="h-4 w-4" />
                  Generate IEEE LaTeX Table
                </TactileButton>

                {activeReport && (
                  <TactileButton
                    variant="secondary"
                    onClick={handleDownloadCsv}
                  >
                    <Download className="h-4 w-4 text-[#4F46E5]" />
                    Download Active Report (.csv)
                  </TactileButton>
                )}
              </div>

              {latexOutput && (
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase tracking-wider text-[#334155]">
                      Generated LaTeX Output
                    </span>
                    <div className="flex items-center gap-2">
                      <TactileButton
                        variant="secondary"
                        pill
                        onClick={handleCopyLatex}
                        className="text-xs px-3.5 py-1.5"
                      >
                        {copied ? (
                          <Check className="h-3.5 w-3.5 text-emerald-700" />
                        ) : (
                          <Copy className="h-3.5 w-3.5" />
                        )}
                        {copied ? "Copied" : "Copy"}
                      </TactileButton>
                      <TactileButton
                        variant="secondary"
                        pill
                        onClick={() =>
                          handleDownloadFile(
                            latexOutput,
                            "verirag_ieee_table.tex",
                            "application/x-tex"
                          )
                        }
                        className="text-xs px-3.5 py-1.5"
                      >
                        <Download className="h-3.5 w-3.5" />
                        Download .tex
                      </TactileButton>
                    </div>
                  </div>
                  <pre className="overflow-x-auto rounded-2xl border border-[#E5E7EB] bg-[#0B0F19] p-5 text-xs text-slate-100 font-mono leading-relaxed">
                    {latexOutput}
                  </pre>
                </div>
              )}
            </EditorialCard>
          </div>
        )}
      </main>
    </div>
  );
}
