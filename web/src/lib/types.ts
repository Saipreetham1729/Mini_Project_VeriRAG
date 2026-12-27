export type TestTier = "factual" | "multi_hop" | "unanswerable";
export type ClaimVerdict = "SUPPORTED" | "CONTRADICTED" | "UNSUPPORTED";
export type NLIOutcome = "ENTAILMENT" | "NEUTRAL" | "CONTRADICTION";
export type RAGProfile =
  | "naive_vector_only"
  | "hybrid_rrf"
  | "strict_prompt_guardrail"
  | "loose_hallucinating_prompt";

export interface DocumentChunk {
  chunk_id: string;
  source_url: string;
  text: string;
  metadata: Record<string, unknown>;
}

export interface TestCase {
  id: string;
  tier: TestTier;
  question: string;
  expected_ground_truth: string;
  source_chunk_ids: string[];
  metadata?: Record<string, unknown>;
}

export interface TestSuite {
  dataset_id: string;
  corpus_id: string;
  created_at: string;
  cases: TestCase[];
}

export interface AtomicClaim {
  claim_text: string;
  verdict: ClaimVerdict;
  evidence_quote: string;
  source_chunk_id?: string | null;
  confidence?: number | null;
}

export interface EvaluationResult {
  test_case_id: string;
  tier?: TestTier | null;
  question?: string | null;
  bot_response: string;
  latency_ms: number;
  nli_score: number;
  nli_label?: NLIOutcome | null;
  claims: AtomicClaim[];
  faithfulness_score: number;
  is_hallucinated: boolean;
  refusal_correct?: boolean | null;
  retrieved_context_ids: string[];
  stage_used?: string | null;
  error?: string | null;
}

export interface TierMetrics {
  tier: TestTier;
  total_cases: number;
  avg_faithfulness: number;
  hallucination_rate: number;
  refusal_accuracy?: number | null;
  avg_latency_ms: number;
}

export interface AuditReport {
  audit_id: string;
  target_name: string;
  created_at: string;
  overall_trust_score: number;
  hallucination_rate: number;
  refusal_accuracy: number;
  avg_latency_ms: number;
  avg_faithfulness: number;
  total_test_cases: number;
  tier_breakdown: Partial<Record<TestTier, TierMetrics>>;
  results: EvaluationResult[];
  config_snapshot: Record<string, unknown>;
}

export interface IngestionResponse {
  corpus_id: string;
  sources_processed: number;
  total_chunks: number;
  chunk_size: number;
  chunk_overlap: number;
  sample_chunks: DocumentChunk[];
}

export interface CorpusSummary {
  corpus_id: string;
  num_chunks?: number;
  saved_at?: string;
}

export interface DatasetSummary {
  dataset_id: string;
  corpus_id: string;
  created_at: string;
  num_cases: number;
}

export interface ReportSummary {
  audit_id: string;
  target_name: string;
  created_at: string;
  overall_trust_score: number;
  hallucination_rate: number;
  refusal_accuracy: number;
  avg_latency_ms: number;
  total_test_cases: number;
}

export interface BotTargetConfig {
  mode: "mock" | "rest";
  name: string;
  endpoint_url?: string | null;
  headers?: Record<string, string>;
  payload_template?: Record<string, unknown>;
  response_json_path?: string;
  timeout_sec?: number;
  mock_retrieval_mode?: "naive" | "hybrid";
  rag_profile?: RAGProfile | null;
  mock_temperature?: number;
}

export interface AuditRequest {
  corpus_id: string;
  dataset_id?: string | null;
  test_cases?: TestCase[];
  target: BotTargetConfig;
  stability_runs?: number;
  run_stage2_on_all?: boolean;
}

export interface HealthStatus {
  status: string;
  service: string;
  version: string;
  effective_llm_provider: string;
  embedding_model: string;
  nli_model: string;
}

export type HumanVerdict = "PASS" | "HALLUCINATED";

export interface HumanAnnotation {
  test_case_id: string;
  annotator_id?: string;
  human_label: HumanVerdict;
  notes?: string;
}

export interface CalibrationRequest {
  audit_id: string;
  annotations: HumanAnnotation[];
}

export interface CalibrationMetrics {
  audit_id: string;
  sample_size: number;
  cohens_kappa: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  confusion_matrix: Record<string, number>;
  agreement_interpretation: string;
}

export interface LatexExportRequest {
  audit_ids: string[];
  caption?: string;
  label?: string;
}

export interface LatexExportResponse {
  audit_ids: string[];
  latex: string;
}
