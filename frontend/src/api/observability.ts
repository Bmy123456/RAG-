import client from './client'

export interface ObservabilityOverview {
  period_hours: number; requests: number; success_rate: number; avg_latency_ms: number
  error_rate: number; p95_latency_ms: number; avg_ttft_ms: number; total_tokens: number; cost_usd: number
  satisfaction_rate: number; abstention_rate: number
  quality: Record<string, number>; ingestion_success_rate: number
}

export interface ObservabilityTrend {
  hour: string; requests: number; errors: number; avg_latency_ms: number; p95_latency_ms: number
  avg_ttft_ms: number; total_tokens: number; cost_usd: number; empty_retrieval_rate: number
  faithfulness: number; citation_coverage: number
}

export interface RetrievalDiagnostics {
  total_queries: number; empty_queries: number; empty_rate: number; retrieved_chunks: number
  unique_documents: number; avg_top_score: number
}

export interface ObservabilityAlert {
  level: 'critical' | 'warning' | 'info'; code: string; message: string; timestamp: string
}

export interface ExpensiveQuery {
  trace_id: string; question: string; total_tokens: number; cost_usd: number; model?: string
  duration_ms: number; started_at?: string
}

export interface ObservabilityDashboard {
  overview: ObservabilityOverview
  trends: ObservabilityTrend[]
  retrieval: RetrievalDiagnostics
  expensive_queries: ExpensiveQuery[]
  alerts: ObservabilityAlert[]
}

export interface TraceSummary {
  id: number; trace_id: string; request_id: string; conversation_id?: string; kb_id?: number
  rag_mode: string; retrieval_strategy?: string; retrieval_backend: string; model?: string
  status: string; duration_ms: number; ttft_ms?: number; total_tokens: number; cost_usd: number
  claim_count: number; citation_count: number; unsupported_claim_count: number; abstained: boolean
  question?: string; answer?: string; metadata: Record<string, unknown>; started_at?: string
  links: Record<string, string>
}

export interface IngestionSummary {
  id: number; trace_id: string; kb_id: number; document_id?: number; trigger: string; status: string
  failed_stage?: string; duration_ms: number; added_chunks: number; modified_chunks: number
  deleted_chunks: number; reused_chunks: number; total_chunks: number; embedding_cache_hits: number
  actual_embedding_count: number; started_at: string; completed_at?: string
}

export async function getObservabilityOverview(hours = 24) {
  return (await client.get<ObservabilityOverview>('/api/observability/overview', { params: { hours } })).data
}
export async function getObservabilityDashboard(hours = 24, expensiveLimit = 10) {
  return (await client.get<ObservabilityDashboard>('/api/observability/dashboard', {
    params: { hours, expensive_limit: expensiveLimit },
  })).data
}
export async function getTraceList(params: Record<string, unknown> = {}) {
  return (await client.get<{ total: number; items: TraceSummary[] }>('/api/observability/traces', { params })).data
}
export async function getTraceDetail(traceId: string) {
  return (await client.get(`/api/observability/traces/${traceId}`)).data
}
export async function getIngestionRuns(params: Record<string, unknown> = {}) {
  return (await client.get<IngestionSummary[]>('/api/observability/ingestion-runs', { params })).data
}
export async function getIngestionDetail(runId: number) {
  return (await client.get(`/api/observability/ingestion-runs/${runId}`)).data
}
export async function getExperiment(runId: number) {
  return (await client.get(`/api/observability/experiments/${runId}`)).data
}
