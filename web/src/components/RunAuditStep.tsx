"use client";

import { useState } from "react";
import { motion } from "framer-motion";
import {
  AlertCircle,
  Bot,
  Cpu,
  Globe,
  Play,
  ShieldAlert,
} from "lucide-react";
import { runAudit } from "@/lib/api";
import type {
  AuditReport,
  BotTargetConfig,
  CorpusSummary,
  DatasetSummary,
  RAGProfile,
} from "@/lib/types";
import { EditorialCard } from "./EditorialCard";
import { TactileButton } from "./TactileButton";

interface RunAuditStepProps {
  corpora: CorpusSummary[];
  datasets: DatasetSummary[];
  defaultCorpusId: string;
  defaultDatasetId: string;
  onAuditCompleted: (report: AuditReport) => void;
}

const SANDBOX_PROFILES: {
  id: RAGProfile;
  title: string;
  desc: string;
}[] = [
  {
    id: "hybrid_rrf",
    title: "Hybrid RRF (FAISS + BM25)",
    desc: "Balanced dense + sparse retrieval with Reciprocal Rank Fusion.",
  },
  {
    id: "naive_vector_only",
    title: "Naive Vector-Only RAG",
    desc: "Dense FAISS retrieval without BM25 lexical fusion.",
  },
  {
    id: "strict_prompt_guardrail",
    title: "Strict Guardrailed RAG",
    desc: "Enforces high-confidence grounding and explicit abstention.",
  },
  {
    id: "loose_hallucinating_prompt",
    title: "Loose Hallucinating Prompt",
    desc: "Simulates an over-eager bot that fabricates ungrounded claims.",
  },
];

const AUDIT_STEPS = [
  "Loading indexed ground-truth corpus & test suite",
  "Probing target chatbot & measuring latency",
  "Running Stage 1 DeBERTa NLI entailment filter",
  "Verifying atomic claims & computing Trust Score",
];

export function RunAuditStep({
  corpora,
  datasets,
  defaultCorpusId,
  defaultDatasetId,
  onAuditCompleted,
}: RunAuditStepProps) {
  const [corpusId, setCorpusId] = useState(
    defaultCorpusId || corpora[0]?.corpus_id || "verirag_demo"
  );
  const [datasetId, setDatasetId] = useState(
    defaultDatasetId || datasets[0]?.dataset_id || ""
  );
  const [mode, setMode] = useState<"mock" | "rest">("mock");

  const [ragProfile, setRagProfile] = useState<RAGProfile>("hybrid_rrf");
  const [sandboxName, setSandboxName] = useState("VeriRAG-Hybrid-Bot");

  const [restName, setRestName] = useState("External-Prod-Chatbot");
  const [endpointUrl, setEndpointUrl] = useState("http://localhost:9000/chat");
  const [payloadTemplate, setPayloadTemplate] = useState('{"message": "{query}"}');
  const [responseJsonPath, setResponseJsonPath] = useState("answer");
  const [bearerToken, setBearerToken] = useState("");

  const [runStage2All, setRunStage2All] = useState(true);
  const [running, setRunning] = useState(false);
  const [activeProgressStep, setActiveProgressStep] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const handleLaunchAudit = async () => {
    if (!datasetId) {
      setError("Please generate or select a benchmark dataset in Step 1 first.");
      return;
    }

    setRunning(true);
    setError(null);
    setActiveProgressStep(0);

    try {
      let target: BotTargetConfig;
      if (mode === "mock") {
        target = {
          mode: "mock",
          name: sandboxName.trim() || `Local-${ragProfile}`,
          mock_retrieval_mode:
            ragProfile === "naive_vector_only" ? "naive" : "hybrid",
          rag_profile: ragProfile,
        };
      } else {
        let parsedTemplate: Record<string, unknown> = { message: "{query}" };
        try {
          parsedTemplate = JSON.parse(payloadTemplate);
        } catch {
          throw new Error("Invalid JSON in Payload Template.");
        }
        target = {
          mode: "rest",
          name: restName.trim() || "External-RAG-Bot",
          endpoint_url: endpointUrl.trim(),
          payload_template: parsedTemplate,
          response_json_path: responseJsonPath.trim() || "answer",
          headers: bearerToken.trim()
            ? { Authorization: `Bearer ${bearerToken.trim()}` }
            : {},
        };
      }

      const t1 = window.setTimeout(() => setActiveProgressStep(1), 450);
      const t2 = window.setTimeout(() => setActiveProgressStep(2), 1100);
      const t3 = window.setTimeout(() => setActiveProgressStep(3), 1850);

      try {
        const report = await runAudit({
          corpus_id: corpusId,
          dataset_id: datasetId,
          target,
          run_stage2_on_all: runStage2All,
        });
        onAuditCompleted(report);
      } finally {
        window.clearTimeout(t1);
        window.clearTimeout(t2);
        window.clearTimeout(t3);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Audit execution failed.");
    } finally {
      setRunning(false);
      setActiveProgressStep(0);
    }
  };

  return (
    <div className="mx-auto max-w-4xl space-y-8">
      <EditorialCard className="space-y-8">
        <div>
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-[#4F46E5]">
            <Bot className="h-3.5 w-3.5" />
            Black-Box Probing Engine
          </span>
          <h2 className="mt-1.5 text-2xl font-bold tracking-tight text-[#0B0F19]">
            Configure &amp; Run Hallucination Audit
          </h2>
          <p className="mt-1.5 text-sm leading-relaxed text-[#334155]">
            Probe a live external chatbot REST endpoint or benchmark a built-in
            local RAG configuration against your 3-tier test suite.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-6 sm:grid-cols-2">
          <div>
            <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
              Ground-Truth Corpus
            </label>
            {corpora.length > 0 ? (
              <select
                value={corpusId}
                onChange={(e) => setCorpusId(e.target.value)}
                className="editorial-input font-mono text-xs"
              >
                {corpora.map((c) => (
                  <option key={c.corpus_id} value={c.corpus_id}>
                    {c.corpus_id}
                  </option>
                ))}
              </select>
            ) : (
              <input
                type="text"
                value={corpusId}
                onChange={(e) => setCorpusId(e.target.value)}
                className="editorial-input font-mono text-xs"
              />
            )}
          </div>

          <div>
            <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
              Evaluation Test Suite
            </label>
            {datasets.length > 0 ? (
              <select
                value={datasetId}
                onChange={(e) => setDatasetId(e.target.value)}
                className="editorial-input font-mono text-xs"
              >
                {datasets.map((d) => (
                  <option key={d.dataset_id} value={d.dataset_id}>
                    {d.dataset_id} ({d.num_cases} cases)
                  </option>
                ))}
              </select>
            ) : (
              <input
                type="text"
                value={datasetId}
                onChange={(e) => setDatasetId(e.target.value)}
                placeholder="Generate a dataset in Step 1"
                className="editorial-input font-mono text-xs"
              />
            )}
          </div>
        </div>

        <div className="space-y-4">
          <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155]">
            Target Chatbot Connector
          </label>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <button
              type="button"
              onClick={() => setMode("mock")}
              className={`flex items-start gap-3.5 rounded-2xl border p-5 text-left transition-all ${
                mode === "mock"
                  ? "border-[#4F46E5] bg-[#4F46E5]/5 shadow-sm"
                  : "border-[#E5E7EB] bg-[#FFFFFF] hover:border-[#CBD5E1]"
              }`}
            >
              <Cpu className="h-5 w-5 text-[#4F46E5] mt-0.5 shrink-0" />
              <div>
                <div className="font-semibold text-[#0B0F19]">
                  Local RAG Sandbox
                </div>
                <div className="mt-1 text-xs leading-relaxed text-[#334155]">
                  Compare Naive, Hybrid RRF, Strict Guardrail, or Loose prompts
                  with zero external API setup.
                </div>
              </div>
            </button>

            <button
              type="button"
              onClick={() => setMode("rest")}
              className={`flex items-start gap-3.5 rounded-2xl border p-5 text-left transition-all ${
                mode === "rest"
                  ? "border-[#4F46E5] bg-[#4F46E5]/5 shadow-sm"
                  : "border-[#E5E7EB] bg-[#FFFFFF] hover:border-[#CBD5E1]"
              }`}
            >
              <Globe className="h-5 w-5 text-[#4F46E5] mt-0.5 shrink-0" />
              <div>
                <div className="font-semibold text-[#0B0F19]">
                  Live External REST API
                </div>
                <div className="mt-1 text-xs leading-relaxed text-[#334155]">
                  Probe any hosted chatbot webhook with custom JSON templates
                  and response path extraction.
                </div>
              </div>
            </button>
          </div>
        </div>

        {mode === "mock" ? (
          <div className="space-y-5 rounded-2xl border border-[#E5E7EB] bg-[#F6F5F1] p-6">
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
                Target Label
              </label>
              <input
                type="text"
                value={sandboxName}
                onChange={(e) => setSandboxName(e.target.value)}
                className="editorial-input"
              />
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              {SANDBOX_PROFILES.map((profile) => (
                <button
                  key={profile.id}
                  type="button"
                  onClick={() => {
                    setRagProfile(profile.id);
                    setSandboxName(`Local-${profile.id}`);
                  }}
                  className={`rounded-xl border p-4 text-left transition-all ${
                    ragProfile === profile.id
                      ? "border-[#4F46E5] bg-[#FFFFFF] shadow-sm"
                      : "border-[#E5E7EB] bg-[#FFFFFF]/70 hover:bg-[#FFFFFF]"
                  }`}
                >
                  <div className="text-sm font-semibold text-[#0B0F19]">
                    {profile.title}
                  </div>
                  <div className="mt-1 text-xs text-[#334155]">
                    {profile.desc}
                  </div>
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="space-y-4 rounded-2xl border border-[#E5E7EB] bg-[#F6F5F1] p-6">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
                  Target System Name
                </label>
                <input
                  type="text"
                  value={restName}
                  onChange={(e) => setRestName(e.target.value)}
                  className="editorial-input"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
                  POST Endpoint URL
                </label>
                <input
                  type="url"
                  value={endpointUrl}
                  onChange={(e) => setEndpointUrl(e.target.value)}
                  className="editorial-input font-mono text-xs"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
                  JSON Payload Template
                </label>
                <input
                  type="text"
                  value={payloadTemplate}
                  onChange={(e) => setPayloadTemplate(e.target.value)}
                  className="editorial-input font-mono text-xs"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
                  Response JSONPath / Key
                </label>
                <input
                  type="text"
                  value={responseJsonPath}
                  onChange={(e) => setResponseJsonPath(e.target.value)}
                  className="editorial-input font-mono text-xs"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
                Optional Bearer Token
              </label>
              <input
                type="password"
                value={bearerToken}
                onChange={(e) => setBearerToken(e.target.value)}
                placeholder="sk-..."
                className="editorial-input font-mono"
              />
            </div>
          </div>
        )}

        <label className="flex items-center gap-3 rounded-xl border border-[#E5E7EB] bg-[#FFFFFF] px-4 py-3.5 text-sm text-[#334155] cursor-pointer">
          <input
            type="checkbox"
            checked={runStage2All}
            onChange={(e) => setRunStage2All(e.target.checked)}
            className="h-4 w-4 rounded accent-[#4F46E5]"
          />
          <span>
            Run <strong className="text-[#0B0F19]">Stage 2 Atomic Claim Verification</strong>{" "}
            on every response (recommended for detailed claim-level citations)
          </span>
        </label>

        {error && (
          <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
            <AlertCircle className="h-4 w-4 mt-0.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {running && (
          <motion.div
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            className="space-y-3 rounded-2xl border border-[#4F46E5]/25 bg-[#4F46E5]/5 p-5"
          >
            <div className="flex items-center gap-2 text-sm font-semibold text-[#0B0F19]">
              <ShieldAlert className="h-4 w-4 animate-pulse text-[#4F46E5]" />
              <span>Running Black-Box Evaluation Pipeline</span>
            </div>
            <div className="space-y-2">
              {AUDIT_STEPS.map((label, idx) => {
                const isDone = idx < activeProgressStep;
                const isCurrent = idx === activeProgressStep;
                return (
                  <div
                    key={label}
                    className={`flex items-center gap-2.5 text-xs font-medium ${
                      isDone
                        ? "text-emerald-800"
                        : isCurrent
                        ? "text-[#4F46E5] font-semibold"
                        : "text-[#64748B]"
                    }`}
                  >
                    <span
                      className={`h-2 w-2 rounded-full ${
                        isDone
                          ? "bg-emerald-600"
                          : isCurrent
                          ? "bg-[#4F46E5] animate-ping"
                          : "bg-[#CBD5E1]"
                      }`}
                    />
                    <span>{label}</span>
                  </div>
                );
              })}
            </div>
          </motion.div>
        )}

        <TactileButton
          loading={running}
          onClick={handleLaunchAudit}
          className="w-full py-3 text-base"
        >
          <Play className="h-4 w-4" />
          Launch Black-Box Audit
        </TactileButton>
      </EditorialCard>
    </div>
  );
}
