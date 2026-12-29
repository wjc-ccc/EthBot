import type { FilterValue } from './tables'
export interface TraceModule { module: string; label: string; persisted: boolean; note: string | null }
export interface TraceColumn { name: string; group?: string; description?: string }
export interface TraceSheet {
  module: string; persisted: boolean; note: string | null; columns: TraceColumn[]
  filter_options: Record<string, FilterValue[]>; rows: Record<string, unknown>[]
  total: number; limit: number; offset: number
}
export interface ModelCallSummary {
  purpose: string; attempt: number; provider: string | null; model: string | null
  duration_ms: number; finish_reason: string | null; error_text: string | null
  input_token_count: number | null; output_token_count: number | null; cached_input_tokens: number | null
  cache_hit_rate: number | null
}
export interface PerceptionMemoryRecallSummary {
  auto_recall_triggered: boolean
  manual_injected: boolean
  document_count: number
  pinned_preference_count: number
  has_digest: boolean
  digest_chars: number
  recalled_count: number
  recalled_fact_count: number
  recalled_experience_count: number
  recalled_episode_count: number
  recalled_refs: string[]
  pinned_refs: string[]
  included_experience_message_ids: string[]
}
export interface ContextBuildSummary {
  iteration: number; status: 'built' | 'failed'; error_text: string | null
  calls: ModelCallSummary[]; cache_hit_rate: number | null
  build_duration_ms?: number; anchor_status?: string; anchor_error_code?: string | null
  admission_mode?: string; memory_recall?: PerceptionMemoryRecallSummary | null; [key: string]: unknown
}
export interface PerceptionTraceDetail {
  turn_id: string | null; memory_trace_id?: string | null
  trace: { version?: number; trace_id: string } | null
  summary: Record<string, unknown>; window: Record<string, unknown> | null
  iterations: Array<{ iteration: number; status: string; error_text: string | null }>
  build: ContextBuildSummary | null; unavailable_reason: string | null
}
export interface ModelRequestContext {
  turn_id: string; iteration: number; purpose: string; attempt: number
  provider: string | null; model: string | null; started_at: number; finished_at: number
  status: string; error_text: string | null; format: string; payload: Record<string, unknown>
}
export interface PerceptionRequestContext {
  turn_id: string; iteration: number; purpose: string; attempt: number; available: boolean
  context: ModelRequestContext | null; unavailable_reason: string | null
}

export interface MemorySource {
  reference: string; available: boolean; table?: string; record?: Record<string, unknown>
  recorded_version?: string | null; current_version?: string | null; version_mismatch?: boolean
  content?: string; notice?: string
}
export interface MemoryUsage {
  call_count: number; input_token_count: number | null; output_token_count: number | null; incomplete: boolean
}
export interface MemoryTraceSummary {
  trace_id: string; turn_id: string; session_id: string; scope_key: string
  created_at: string | null; duration_ms: number; status: 'ok' | 'degraded' | 'failed'; turn_status: string
}
export interface MemoryRunSummary {
  run_id: string; name: string; status: string; started_at: number; finished_at: number | null
  duration_ms: number | null; job_ids: string[]; turn_ids: string[]; shared: boolean; error: string | null
}
export interface MemoryStep {
  step_id: string; name: string; parent_step_id: string | null; status: string
  started_at: number; finished_at: number | null; duration_ms: number | null
  inputs: Record<string, unknown>; outputs: Record<string, unknown>; error: string | null
  source_refs: string[]; turn_ids: string[]; request_outcome?: string
}
export interface MemoryRunDetail extends MemoryRunSummary {
  version: number; inputs: Record<string, unknown>; outputs: Record<string, unknown>; steps: MemoryStep[]
}
export interface RecallItemScores {
  bm25_score?: number | null
  bm25_rank?: number | null
  vector_score?: number | null
  vector_rank?: number | null
  rrf_score?: number | null
  graph_boost?: number | null
  ppr_score?: number | null
  rerank_score?: number | null
  rerank_rank?: number | null
  final_score?: number | null
  final_rank?: number | null
}
export interface RecallStageItem {
  item_id: string
  reference: string
  layer: 'L1' | 'L0' | string
  kind: string
  subject: string
  attribute: string
  title: string
  content_preview: string
  status: 'passed' | 'eliminated' | string
  reason: string
  scores: RecallItemScores
  matched_terms: string[]
  matched_keywords: string[]
  retrieval_mode: string
}
export interface RecallFunnelStage {
  stage_index: number
  stage_key: string
  title: string
  input_count: number
  passed_count: number
  eliminated_count: number
  metadata: Record<string, unknown>
  passed: RecallStageItem[]
  eliminated: RecallStageItem[]
}
export interface RecallFunnelSummary {
  total_input_count: number
  total_cards_count: number
  total_episodes_count: number
  final_passed_count: number
  total_eliminated_count: number
  l1_entered_count: number
  l0_entered_count: number
  pinned_in_l3_count: number
}
export interface RecallFunnel {
  query: string
  query_intent: string
  stage_count: number
  summary: RecallFunnelSummary
  stages: RecallFunnelStage[]
}
export interface EnteredContextItem {
  reference: string | null
  card_id?: string | null
  revision?: number | null
  layer: 'DOC' | 'L3' | 'L2' | 'L1' | 'L0' | string
  block: string
  kind: string
  subject?: string
  attribute?: string
  title: string
  char_count: number
  content_preview: string
  reason: string
  match_reason?: string | null
  retrieval_mode: string
  scores: RecallItemScores | null
}
export type EnteredContext = EnteredContextItem[]
export interface AllCardEntry {
  card_id: string
  reference: string
  kind: string
  subject: string
  attribute: string
  status: string
  revision: number
  content_preview: string
  keywords: string[]
  final_outcome: 'entered_context' | 'pinned_in_l3' | 'eliminated' | string
  entered_context: boolean
  eliminated_at_stage: number | null
  eliminated_stage_name: string | null
  eliminated_reason: string | null
  scores: RecallItemScores
}
export interface AllEpisodesSummary {
  total_in_scope: number
  current_session_excluded: number
  eligible_count: number
  bm25_matched_count: number
  vector_matched_count: number
  selected_count: number
  char_budget_excluded_count: number
  used_chars: number
  max_chars: number
}
export interface MemoryTraceDetail {
  trace: MemoryTraceSummary; runs: MemoryRunSummary[]; steps: MemoryStep[]
  summary: { document_count: number; tool_call_count: number; tool_error_count: number;
    candidate_count: number; matched_count: number; selected_count: number; injected_source_count: number;
    memory_chars: number; request_chars: number; char_ratio: number | null; main_usage: MemoryUsage;
    foreground_available: boolean }
  recall_funnel?: RecallFunnel | null
  entered_context?: EnteredContext
  all_cards?: AllCardEntry[]
  all_episodes_summary?: AllEpisodesSummary | null
}
export interface MemoryTraceFunnelDetail {
  trace: MemoryTraceSummary
  summary: MemoryTraceDetail['summary']
  recall_funnel?: RecallFunnel | null
  entered_context?: EnteredContext
  all_cards?: AllCardEntry[]
  all_episodes_summary?: AllEpisodesSummary | null
}
