"use client";

import { useState, type ChangeEvent } from "react";
import {
  CheckCircle2,
  FileText,
  Globe,
  Layers,
  Sparkles,
  Upload,
  AlertCircle,
  ArrowRight,
} from "lucide-react";
import { generateTests, ingestSources } from "@/lib/api";
import type {
  CorpusSummary,
  IngestionResponse,
  TestSuite,
  TestTier,
} from "@/lib/types";
import { EditorialCard } from "./EditorialCard";
import { TactileButton } from "./TactileButton";

const DEMO_CORPUS_TEXT = `# VeriRAG Cloud Platform Documentation

## 1. Architecture & Retrieval
VeriRAG Cloud uses a hybrid retrieval pipeline combining dense FAISS vector search (all-MiniLM-L6-v2) with sparse BM25 lexical scoring merged via Reciprocal Rank Fusion (RRF, k=60). Default chunk size is 512 characters with a 64-character overlap.

## 2. Rate Limits & Concurrency
Standard API workspaces allow up to 60 requests per minute and 5 concurrent evaluation workers. When rate limits are exceeded, clients should apply exponential backoff starting at 1.5 seconds.

## 3. Supported Document Formats
The ingestion engine supports HTTP/HTTPS website crawling up to depth 5, as well as uploaded PDF (.pdf), Markdown (.md), and plain text (.txt) files.

## 4. Security & Authentication
All production REST endpoints require TLS 1.3 and Bearer token authentication. Audit logs are retained locally for 90 days in JSON format.`;

interface KnowledgeBaseStepProps {
  corpora: CorpusSummary[];
  activeCorpusId: string;
  activeSuite: TestSuite | null;
  onCorpusCreated: (corpusId: string) => void;
  onSuiteGenerated: (suite: TestSuite) => void;
  onProceedToAudit: () => void;
}

const TIER_BADGE: Record<TestTier, string> = {
  factual: "bg-sky-50 text-sky-800 border-sky-200",
  multi_hop: "bg-indigo-50 text-indigo-800 border-indigo-200",
  unanswerable: "bg-amber-50 text-amber-800 border-amber-200",
};

export function KnowledgeBaseStep({
  corpora,
  activeCorpusId,
  activeSuite,
  onCorpusCreated,
  onSuiteGenerated,
  onProceedToAudit,
}: KnowledgeBaseStepProps) {
  const [corpusId, setCorpusId] = useState(activeCorpusId || "verirag_corpus");
  const [urlsText, setUrlsText] = useState("");
  const [rawText, setRawText] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [maxPages, setMaxPages] = useState(15);
  const [chunkSize, setChunkSize] = useState(512);
  const [chunkOverlap, setChunkOverlap] = useState(64);

  const [ingesting, setIngesting] = useState(false);
  const [ingestResult, setIngestResult] = useState<IngestionResponse | null>(null);
  const [ingestError, setIngestError] = useState<string | null>(null);

  const [selectedGenCorpus, setSelectedGenCorpus] = useState(
    activeCorpusId || corpora[0]?.corpus_id || "verirag_corpus"
  );
  const [totalQuestions, setTotalQuestions] = useState(15);
  const [generating, setGenerating] = useState(false);
  const [genError, setGenError] = useState<string | null>(null);

  const [tierFilter, setTierFilter] = useState<TestTier | "all">("all");

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      setFiles(Array.from(e.target.files));
    }
  };

  const handleIngest = async (overrideRawText?: string, overrideId?: string) => {
    setIngesting(true);
    setIngestError(null);
    try {
      const urls = urlsText
        .split(/\r?\n/)
        .map((u) => u.trim())
        .filter(Boolean);
      const targetId = (overrideId ?? corpusId).trim() || "verirag_corpus";
      const res = await ingestSources({
        corpusId: targetId,
        urls,
        rawText: overrideRawText ?? rawText,
        files: overrideRawText ? [] : files,
        maxPages,
        chunkSize,
        chunkOverlap,
      });
      setIngestResult(res);
      setSelectedGenCorpus(res.corpus_id);
      onCorpusCreated(res.corpus_id);
    } catch (err) {
      setIngestError(err instanceof Error ? err.message : "Ingestion failed.");
    } finally {
      setIngesting(false);
    }
  };

  const handleGenerateTests = async () => {
    setGenerating(true);
    setGenError(null);
    try {
      const suite = await generateTests({
        corpusId: selectedGenCorpus,
        totalQuestions,
      });
      onSuiteGenerated(suite);
    } catch (err) {
      setGenError(
        err instanceof Error ? err.message : "Test suite generation failed."
      );
    } finally {
      setGenerating(false);
    }
  };

  const filteredCases = (activeSuite?.cases ?? []).filter(
    (c) => tierFilter === "all" || c.tier === tierFilter
  );

  return (
    <div className="space-y-8">
      <div className="grid grid-cols-1 gap-8 lg:grid-cols-2">
        {/* Card 1: Ground-Truth Ingestion */}
        <EditorialCard className="space-y-6">
          <div className="flex items-start justify-between gap-4">
            <div>
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-[#4F46E5]">
                <Globe className="h-3.5 w-3.5" />
                Ground-Truth Corpus
              </span>
              <h2 className="mt-1.5 text-xl font-bold tracking-tight text-[#0B0F19]">
                Ingest Website or Documents
              </h2>
              <p className="mt-1.5 text-sm leading-relaxed text-[#334155]">
                Crawl target documentation or upload PDF, Markdown, and text
                files to build a hybrid FAISS + BM25 index.
              </p>
            </div>
            <TactileButton
              variant="secondary"
              pill
              loading={ingesting}
              onClick={() => handleIngest(DEMO_CORPUS_TEXT, "verirag_demo")}
              className="shrink-0 text-xs px-3.5 py-2"
            >
              <Sparkles className="h-3.5 w-3.5 text-[#4F46E5]" />
              1-Click Demo
            </TactileButton>
          </div>

          <div className="space-y-4">
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
                Corpus Identifier
              </label>
              <input
                type="text"
                value={corpusId}
                onChange={(e) => setCorpusId(e.target.value)}
                placeholder="e.g., docs_prod_v1"
                className="editorial-input font-mono text-xs"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
                Website URL(s) (one per line)
              </label>
              <textarea
                rows={2}
                value={urlsText}
                onChange={(e) => setUrlsText(e.target.value)}
                placeholder="https://docs.example.com"
                className="editorial-input resize-none"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
                Upload Documents (.pdf, .md, .txt)
              </label>
              <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-[#CBD5E1] bg-[#F6F5F1]/65 px-4 py-5 text-center transition-colors hover:border-[#4F46E5] hover:bg-[#4F46E5]/5">
                <Upload className="h-5 w-5 text-[#4F46E5] mb-1.5" />
                <span className="text-sm font-semibold text-[#0B0F19]">
                  {files.length > 0
                    ? `${files.length} file(s) selected: ${files
                        .map((f) => f.name)
                        .join(", ")}`
                    : "Click to select PDF, Markdown, or text files"}
                </span>
                <input
                  type="file"
                  multiple
                  accept=".pdf,.md,.txt"
                  onChange={handleFileChange}
                  className="hidden"
                />
              </label>
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
                Or Paste Raw Knowledge Text
              </label>
              <textarea
                rows={3}
                value={rawText}
                onChange={(e) => setRawText(e.target.value)}
                placeholder="Paste product policies, pricing, or knowledge base notes..."
                className="editorial-input"
              />
            </div>

            <div className="grid grid-cols-3 gap-4">
              <div>
                <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1">
                  Max Pages
                </label>
                <input
                  type="number"
                  min={1}
                  max={100}
                  value={maxPages}
                  onChange={(e) => setMaxPages(Number(e.target.value))}
                  className="editorial-input font-mono"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1">
                  Chunk Size
                </label>
                <select
                  value={chunkSize}
                  onChange={(e) => setChunkSize(Number(e.target.value))}
                  className="editorial-input font-mono"
                >
                  <option value={256}>256 chars</option>
                  <option value={512}>512 chars</option>
                  <option value={1024}>1024 chars</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1">
                  Overlap
                </label>
                <input
                  type="number"
                  min={0}
                  max={256}
                  value={chunkOverlap}
                  onChange={(e) => setChunkOverlap(Number(e.target.value))}
                  className="editorial-input font-mono"
                />
              </div>
            </div>
          </div>

          {ingestError && (
            <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
              <AlertCircle className="h-4 w-4 mt-0.5 shrink-0" />
              <span>{ingestError}</span>
            </div>
          )}

          {ingestResult && (
            <div className="flex items-start gap-2.5 rounded-xl border border-emerald-200 bg-emerald-50 p-3.5 text-sm text-emerald-900">
              <CheckCircle2 className="h-4 w-4 mt-0.5 shrink-0 text-emerald-700" />
              <span>
                Indexed <strong className="font-mono">{ingestResult.total_chunks}</strong>{" "}
                chunks from{" "}
                <strong className="font-mono">{ingestResult.sources_processed}</strong>{" "}
                source(s) into{" "}
                <code className="font-mono text-xs bg-[#FFFFFF] px-1.5 py-0.5 rounded border border-emerald-200">
                  {ingestResult.corpus_id}
                </code>
                .
              </span>
            </div>
          )}

          <TactileButton
            loading={ingesting}
            onClick={() => handleIngest()}
            className="w-full"
          >
            Crawl &amp; Build Hybrid Index
          </TactileButton>
        </EditorialCard>

        {/* Card 2: Synthetic 3-Tier Benchmark Generator */}
        <EditorialCard
          delay={0.06}
          className="flex flex-col justify-between space-y-6"
        >
          <div className="space-y-6">
            <div>
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-[#4F46E5]">
                <Layers className="h-3.5 w-3.5" />
                Adversarial Test Suite
              </span>
              <h2 className="mt-1.5 text-xl font-bold tracking-tight text-[#0B0F19]">
                Generate 3-Tier Benchmark
              </h2>
              <p className="mt-1.5 text-sm leading-relaxed text-[#334155]">
                Automatically synthesize balanced questions across{" "}
                <strong className="text-[#0B0F19]">Factual</strong>,{" "}
                <strong className="text-[#0B0F19]">Multi-Hop</strong>, and{" "}
                <strong className="text-[#0B0F19]">Unanswerable</strong>{" "}
                hallucination traps.
              </p>
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-[#334155] mb-1.5">
                Target Indexed Corpus
              </label>
              {corpora.length > 0 ? (
                <select
                  value={selectedGenCorpus}
                  onChange={(e) => setSelectedGenCorpus(e.target.value)}
                  className="editorial-input font-mono text-xs"
                >
                  {corpora.map((c) => (
                    <option key={c.corpus_id} value={c.corpus_id}>
                      {c.corpus_id}
                      {c.num_chunks ? ` (${c.num_chunks} chunks)` : ""}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  type="text"
                  value={selectedGenCorpus}
                  onChange={(e) => setSelectedGenCorpus(e.target.value)}
                  placeholder="verirag_demo"
                  className="editorial-input font-mono text-xs"
                />
              )}
            </div>

            <div className="rounded-xl border border-[#E5E7EB] bg-[#F6F5F1] p-5 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-sm font-semibold text-[#0B0F19]">
                  Total Questions
                </span>
                <span className="rounded-full bg-[#4F46E5] px-3 py-0.5 font-mono text-sm font-bold text-[#FFFFFF]">
                  {totalQuestions}
                </span>
              </div>
              <input
                type="range"
                min={3}
                max={45}
                step={3}
                value={totalQuestions}
                onChange={(e) => setTotalQuestions(Number(e.target.value))}
                className="w-full accent-[#4F46E5] cursor-pointer"
              />
              <div className="grid grid-cols-3 gap-2 pt-1 text-center text-xs text-[#334155]">
                <div className="rounded-lg bg-[#FFFFFF] py-2 border border-[#E5E7EB]">
                  Factual:{" "}
                  <strong className="font-mono text-[#0B0F19]">
                    {Math.ceil(totalQuestions / 3)}
                  </strong>
                </div>
                <div className="rounded-lg bg-[#FFFFFF] py-2 border border-[#E5E7EB]">
                  Multi-Hop:{" "}
                  <strong className="font-mono text-[#0B0F19]">
                    {Math.floor(totalQuestions / 3)}
                  </strong>
                </div>
                <div className="rounded-lg bg-[#FFFFFF] py-2 border border-[#E5E7EB]">
                  Unanswerable:{" "}
                  <strong className="font-mono text-[#0B0F19]">
                    {Math.floor(totalQuestions / 3)}
                  </strong>
                </div>
              </div>
            </div>

            {genError && (
              <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
                <AlertCircle className="h-4 w-4 mt-0.5 shrink-0" />
                <span>{genError}</span>
              </div>
            )}

            {activeSuite && (
              <div className="flex items-center justify-between rounded-xl border border-[#4F46E5]/25 bg-[#4F46E5]/5 p-4">
                <div className="text-sm text-[#0B0F19]">
                  Active Suite:{" "}
                  <code className="font-mono text-xs font-semibold text-[#4F46E5]">
                    {activeSuite.dataset_id}
                  </code>{" "}
                  <span className="font-mono text-xs text-[#334155]">
                    ({activeSuite.cases.length} cases)
                  </span>
                </div>
                <TactileButton
                  variant="secondary"
                  pill
                  onClick={onProceedToAudit}
                  className="text-xs px-3.5 py-1.5"
                >
                  Run Audit <ArrowRight className="h-3.5 w-3.5" />
                </TactileButton>
              </div>
            )}
          </div>

          <TactileButton
            loading={generating}
            onClick={handleGenerateTests}
            className="w-full"
          >
            <Sparkles className="h-4 w-4" />
            Generate 3-Tier Benchmark
          </TactileButton>
        </EditorialCard>
      </div>

      {/* Bottom Card: Generated Questions Inspector */}
      <EditorialCard delay={0.12} className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <FileText className="h-5 w-5 text-[#4F46E5]" />
            <h3 className="text-lg font-bold tracking-tight text-[#0B0F19]">
              Generated Test Suite Preview
            </h3>
          </div>

          <div className="flex items-center gap-2">
            {(["all", "factual", "multi_hop", "unanswerable"] as const).map(
              (tier) => (
                <button
                  key={tier}
                  type="button"
                  onClick={() => setTierFilter(tier)}
                  className={`rounded-full px-3.5 py-1.5 text-xs font-semibold border transition-colors ${
                    tierFilter === tier
                      ? "bg-[#4F46E5] text-[#FFFFFF] border-[#4F46E5]"
                      : "bg-[#FFFFFF] text-[#334155] border-[#E5E7EB] hover:text-[#0B0F19]"
                  }`}
                >
                  {tier === "all" ? "All Tiers" : tier.replace("_", " ")}
                </button>
              )
            )}
          </div>
        </div>

        {filteredCases.length === 0 ? (
          <div className="rounded-xl border border-[#E5E7EB] bg-[#F6F5F1] p-8 text-center text-sm text-[#334155]">
            Ingest a corpus and generate a benchmark above to inspect your 3-tier
            test questions here.
          </div>
        ) : (
          <div className="overflow-x-auto rounded-xl border border-[#E5E7EB] bg-[#FFFFFF]">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-[#E5E7EB] bg-[#F6F5F1] text-xs uppercase tracking-wider text-[#334155]">
                <tr>
                  <th className="px-4 py-3 font-semibold">Tier</th>
                  <th className="px-4 py-3 font-semibold">Question</th>
                  <th className="px-4 py-3 font-semibold">
                    Expected Ground Truth
                  </th>
                  <th className="px-4 py-3 font-semibold">Chunks</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E5E7EB]">
                {filteredCases.map((tc) => (
                  <tr
                    key={tc.id}
                    className="transition-colors hover:bg-[#F6F5F1]/60"
                  >
                    <td className="px-4 py-3.5 align-top whitespace-nowrap">
                      <span
                        className={`inline-block rounded-full border px-2.5 py-0.5 text-xs font-semibold ${TIER_BADGE[tc.tier]}`}
                      >
                        {tc.tier.replace("_", " ")}
                      </span>
                    </td>
                    <td className="px-4 py-3.5 align-top font-semibold text-[#0B0F19] max-w-md">
                      {tc.question}
                    </td>
                    <td className="px-4 py-3.5 align-top text-[#334155] max-w-md">
                      {tc.expected_ground_truth}
                    </td>
                    <td className="px-4 py-3.5 align-top font-mono text-xs text-[#334155]">
                      {tc.source_chunk_ids.join(", ") || "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </EditorialCard>
    </div>
  );
}
