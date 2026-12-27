"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { AnimatePresence, motion } from "framer-motion";
import {
  checkHealth,
  getReport,
  listCorpora,
  listDatasets,
  listReports,
} from "@/lib/api";
import type {
  AuditReport,
  CorpusSummary,
  DatasetSummary,
  ReportSummary,
  TestSuite,
} from "@/lib/types";
import { KnowledgeBaseStep } from "@/components/KnowledgeBaseStep";
import { Navbar, type StepId } from "@/components/Navbar";
import { RunAuditStep } from "@/components/RunAuditStep";
import { TrustScorecardStep } from "@/components/TrustScorecardStep";

export default function HomePage() {
  const [activeStep, setActiveStep] = useState<StepId>("knowledge");
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  const [corpora, setCorpora] = useState<CorpusSummary[]>([]);
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [reports, setReports] = useState<ReportSummary[]>([]);

  const [activeCorpusId, setActiveCorpusId] = useState("");
  const [activeSuite, setActiveSuite] = useState<TestSuite | null>(null);
  const [activeReport, setActiveReport] = useState<AuditReport | null>(null);

  const refreshMetadata = useCallback(async () => {
    try {
      await checkHealth();
      setBackendOnline(true);

      const [corpList, dsList, repList] = await Promise.all([
        listCorpora().catch(() => []),
        listDatasets().catch(() => []),
        listReports().catch(() => []),
      ]);
      setCorpora(corpList);
      setDatasets(dsList);
      setReports(repList);

      if (corpList.length > 0 && !activeCorpusId) {
        setActiveCorpusId(corpList[0].corpus_id);
      }
      if (repList.length > 0 && !activeReport) {
        const latest = await getReport(repList[0].audit_id).catch(() => null);
        if (latest) setActiveReport(latest);
      }
    } catch {
      setBackendOnline(false);
    }
  }, [activeCorpusId, activeReport]);

  useEffect(() => {
    refreshMetadata();
  }, [refreshMetadata]);

  const handleCorpusCreated = async (corpusId: string) => {
    setActiveCorpusId(corpusId);
    const corpList = await listCorpora().catch(() => []);
    setCorpora(corpList);
  };

  const handleSuiteGenerated = async (suite: TestSuite) => {
    setActiveSuite(suite);
    const dsList = await listDatasets().catch(() => []);
    setDatasets(dsList);
  };

  const handleAuditCompleted = async (report: AuditReport) => {
    setActiveReport(report);
    const repList = await listReports().catch(() => []);
    setReports(repList);
    setActiveStep("scorecard");
  };

  return (
    <div className="relative min-h-screen flex flex-col">
      <Navbar
        activeStep={activeStep}
        onSelectStep={setActiveStep}
        backendOnline={backendOnline}
      />

      <main className="mx-auto w-full max-w-7xl flex-1 px-8 py-12">
        <AnimatePresence mode="wait">
          {activeStep === "knowledge" && (
            <motion.div
              key="knowledge"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.22 }}
            >
              <KnowledgeBaseStep
                corpora={corpora}
                activeCorpusId={activeCorpusId}
                activeSuite={activeSuite}
                onCorpusCreated={handleCorpusCreated}
                onSuiteGenerated={handleSuiteGenerated}
                onProceedToAudit={() => setActiveStep("audit")}
              />
            </motion.div>
          )}

          {activeStep === "audit" && (
            <motion.div
              key="audit"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.22 }}
            >
              <RunAuditStep
                corpora={corpora}
                datasets={datasets}
                defaultCorpusId={activeCorpusId}
                defaultDatasetId={
                  activeSuite?.dataset_id || datasets[0]?.dataset_id || ""
                }
                onAuditCompleted={handleAuditCompleted}
              />
            </motion.div>
          )}

          {activeStep === "scorecard" && (
            <motion.div
              key="scorecard"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.22 }}
            >
              <TrustScorecardStep
                reports={reports}
                activeReport={activeReport}
                onSelectReport={setActiveReport}
              />
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      <footer className="mx-auto flex w-full max-w-7xl items-center justify-between px-8 py-6 text-xs font-medium text-[#334155]">
        <span>VeriRAG Automated RAG Auditing Suite</span>
        <Link
          href="/ieee-lab"
          aria-label="Research Calibration Lab"
          title="Research Lab"
          className="inline-block h-2 w-2 rounded-full bg-[#CBD5E1] transition-colors hover:bg-[#4F46E5]"
        />
      </footer>
    </div>
  );
}
