import type {
  AuditReport,
  AuditRequest,
  CalibrationMetrics,
  CalibrationRequest,
  CorpusSummary,
  DatasetSummary,
  HealthStatus,
  IngestionResponse,
  LatexExportRequest,
  LatexExportResponse,
  ReportSummary,
  TestSuite,
} from "./types";

const API_BASE = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/$/, "");

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      detail = errBody.detail || JSON.stringify(errBody);
    } catch {
      const txt = await res.text().catch(() => "");
      if (txt) detail = txt;
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function checkHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
  return handleResponse<HealthStatus>(res);
}

export async function listCorpora(): Promise<CorpusSummary[]> {
  const res = await fetch(`${API_BASE}/api/corpora`, { cache: "no-store" });
  return handleResponse<CorpusSummary[]>(res);
}

export async function listDatasets(): Promise<DatasetSummary[]> {
  const res = await fetch(`${API_BASE}/api/datasets`, { cache: "no-store" });
  return handleResponse<DatasetSummary[]>(res);
}

export async function ingestSources(params: {
  corpusId?: string;
  urls: string[];
  rawText?: string;
  files?: File[];
  maxPages: number;
  chunkSize: number;
  chunkOverlap: number;
}): Promise<IngestionResponse> {
  const hasFiles = params.files && params.files.length > 0;

  if (hasFiles) {
    const form = new FormData();
    if (params.corpusId) form.append("corpus_id", params.corpusId);
    if (params.urls.length > 0) form.append("urls", params.urls.join("\n"));
    form.append("max_pages", String(params.maxPages));
    form.append("chunk_size", String(params.chunkSize));
    form.append("chunk_overlap", String(params.chunkOverlap));
    for (const file of params.files!) {
      form.append("files", file);
    }
    const res = await fetch(`${API_BASE}/api/ingest`, {
      method: "POST",
      body: form,
    });
    return handleResponse<IngestionResponse>(res);
  }

  const rawTexts: Record<string, string> = {};
  if (params.rawText && params.rawText.trim()) {
    rawTexts["knowledge_notes"] = params.rawText.trim();
  }

  const res = await fetch(`${API_BASE}/api/ingest`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      corpus_id: params.corpusId || null,
      urls: params.urls,
      raw_texts: rawTexts,
      max_pages: params.maxPages,
      chunk_size: params.chunkSize,
      chunk_overlap: params.chunkOverlap,
    }),
  });
  return handleResponse<IngestionResponse>(res);
}

export async function generateTests(params: {
  corpusId: string;
  totalQuestions: number;
}): Promise<TestSuite> {
  const res = await fetch(`${API_BASE}/api/generate-tests`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      corpus_id: params.corpusId,
      total_questions: params.totalQuestions,
    }),
  });
  return handleResponse<TestSuite>(res);
}

export async function runAudit(req: AuditRequest): Promise<AuditReport> {
  const res = await fetch(`${API_BASE}/api/run-audit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  return handleResponse<AuditReport>(res);
}

export async function listReports(): Promise<ReportSummary[]> {
  const res = await fetch(`${API_BASE}/api/reports`, { cache: "no-store" });
  return handleResponse<ReportSummary[]>(res);
}

export async function getReport(auditId: string): Promise<AuditReport> {
  const res = await fetch(`${API_BASE}/api/reports/${encodeURIComponent(auditId)}`, {
    cache: "no-store",
  });
  return handleResponse<AuditReport>(res);
}

export async function fetchReportCsv(auditId: string): Promise<string> {
  const res = await fetch(
    `${API_BASE}/api/reports/${encodeURIComponent(auditId)}/csv`,
    { cache: "no-store" }
  );
  const data = await handleResponse<{ audit_id: string; csv: string }>(res);
  return data.csv;
}

export async function calibrateHumanAgreement(
  req: CalibrationRequest
): Promise<CalibrationMetrics> {
  const res = await fetch(`${API_BASE}/api/calibrate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  return handleResponse<CalibrationMetrics>(res);
}

export async function exportLatexTable(
  req: LatexExportRequest
): Promise<LatexExportResponse> {
  const res = await fetch(`${API_BASE}/api/export-latex`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  return handleResponse<LatexExportResponse>(res);
}
