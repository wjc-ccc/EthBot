import type {
  AllCardEntry,
  EnteredContextItem,
  MemoryStep,
  MemoryTraceDetail,
  RecallItemScores,
  RecallStageItem,
} from '@/types/traces'
import { formatDuration as duration } from './format'
export { formatDuration as duration } from './format'

type Data = Record<string, unknown>
import type { DiffLine } from '@/types/traceReading'
export type { TraceTab as MemoryTab, TraceEvidence as MemoryEvidence } from '@/types/traceReading'
import type { TraceEvidence as MemoryEvidence } from '@/types/traceReading'
export interface CandidateRow { key: string; preview: string; provenance: string; state: string; reason: string; score: string }
export interface DocumentRow { key: string; name: string; layer: string; state: string; notice: string; failed: boolean }
export interface RecallRow { key: string; query: string; rows: CandidateRow[]; selected: number; termsKey?: string; termCount: number; notice: string }
export interface OperationRow {
  key: string; title: string; toolName: string | null; state: string; duration: string; description: string; notice: string
  hits: CandidateRow[]; termsKey?: string; termCount: number; action: string; isTool: boolean; requestedWrite: boolean; confirmed: boolean
}
export interface ScoreChip { key: string; label: string; value: string }
export interface MemoryPresentation {
  summary: string; toolsSummary: string; changeSummary: string; documents: DocumentRow[]; recalls: RecallRow[]
  operations: OperationRow[]; evidence: Map<string, MemoryEvidence>; notices: string[]
  hasFunnelData: boolean
}
export const data = (value: unknown): Data => value && typeof value === 'object' && !Array.isArray(value) ? value as Data : {}
const rows = (value: unknown): Data[] => Array.isArray(value) ? value.filter(v => v && typeof v === 'object') as Data[] : []
const text = (value: unknown) => typeof value === 'string' ? value : ''
const json = (value: unknown) => JSON.stringify(value, null, 2)
const label = (value: unknown) => value == null ? '—' : typeof value === 'object' ? json(value) : String(value)
const shorten = (value: string, max = 180) => value.length > max ? value.slice(0, max) + '…' : value
const state = (step: MemoryStep) => ({ succeeded: '成功', loaded: '已加载', failed: '失败', skipped: '已跳过', running: '执行中', interrupted: '已中断' } as Data)[step.status] as string || step.status
const reasons: Record<string, string> = {
  no_keyword_match: '没有匹配词',
  no_match: '未命中',
  pinned: '已常驻偏好',
  vector_below_threshold: '向量相似度低于阈值',
  recall_disabled: '卡片未启用',
  limit: '超出选择数量',
  pagination: '不在本次返回范围',
  empty_content: '空内容',
  empty_query: '查询为空',
  retriever_unavailable: '召回不可用',
  // 8-stage elimination funnel pass & elimination reasons
  query_parsed: '查询解析通过',
  non_personal_scope: '非个人作用域',
  scope_and_subject_allowed: '作用域与主体校验通过',
  scope_allowed: '作用域校验通过',
  disabled_card: '卡片已禁用',
  inactive_card: '卡片非活跃状态',
  pinned_in_l3: '已 L3 常驻置顶（不重复召回）',
  l1_recall_disabled: 'L1 卡片召回已关闭',
  subject_isolation_excluded: '主体隔离过滤',
  current_session_episode: '当前会话原文（已在短期历史）',
  l0_recall_disabled: 'L0 原文召回已关闭',
  bm25_hit: 'BM25 词法命中',
  entity_bridge_eligible: '实体桥接候选保留',
  vector_channel_eligible: '进入向量语义通道评估',
  bm25_pool_overflow: '超出 BM25 候选池上限',
  bm25_no_match: 'BM25 无词法匹配',
  bm25_miss_no_vector: 'BM25 未命中且无向量',
  hybrid_bm25_and_vector_hit: 'BM25 + 向量双路命中',
  vector_hit: '稠密向量语义命中',
  bm25_hit_carryover: 'BM25 命中延续保留',
  vector_timeout_fallback: '向量超时回退',
  no_embedding: '缺少向量索引',
  vector_pool_overflow: '超出向量候选池上限',
  rrf_fused: 'RRF 混合融合保留',
  bm25_only_scored: 'BM25 单路打分保留',
  rrf_pool_overflow: '超出 RRF 融合候选池',
  rerank_selected: '重排选中',
  rerank_fallback_fill: '重排回退补齐',
  rerank_pruned: '重排裁剪淘汰',
  ppr_bridged: '实体桥接 PPR 扩展引入',
  ppr_boosted: '实体图 PPR 加分',
  stage6_passthrough: '图/重排阶段透传',
  topk_selected: 'Top-K 入选',
  limit_truncated: '超出 Top-K 数量截断',
  duplicate_episode: '重复对话原文去重',
  covered_by_l1_card: '已被 L1 卡片覆盖去重',
  entered_memory_facts: '注入事实记忆块',
  entered_memory_experiences: '注入经验记忆块',
  entered_memory_episodes: '注入历史原文块',
  char_budget_exceeded: '超出字符预算截断',
  loaded_document: '静态手册加载',
  consolidated_digest: 'L2 演进摘要注入',
}
const reason = (value: unknown) => reasons[String(value)] || text(value)

export function recallReasonLabel(value: string | null | undefined): string {
  if (!value) return '—'
  return reasons[value] || value
}

function fmtScore(value: number): string {
  if (!Number.isFinite(value)) return '—'
  if (Number.isInteger(value)) return String(value)
  return value.toFixed(4)
}

export function formatScoreChips(scores: RecallItemScores | null | undefined): ScoreChip[] {
  if (!scores) return []
  const chips: ScoreChip[] = []
  if (typeof scores.final_score === 'number' && Number.isFinite(scores.final_score)) {
    chips.push({ key: 'final_score', label: '综合分', value: fmtScore(scores.final_score) })
  }
  if (typeof scores.final_rank === 'number' && Number.isInteger(scores.final_rank)) {
    chips.push({ key: 'final_rank', label: '终排', value: `#${scores.final_rank}` })
  }
  if (typeof scores.bm25_score === 'number' && Number.isFinite(scores.bm25_score)) {
    const rankSuffix = typeof scores.bm25_rank === 'number' ? ` (#${scores.bm25_rank})` : ''
    chips.push({ key: 'bm25_score', label: 'BM25', value: `${fmtScore(scores.bm25_score)}${rankSuffix}` })
  }
  if (typeof scores.vector_score === 'number' && Number.isFinite(scores.vector_score)) {
    const rankSuffix = typeof scores.vector_rank === 'number' ? ` (#${scores.vector_rank})` : ''
    chips.push({ key: 'vector_score', label: '向量', value: `${fmtScore(scores.vector_score)}${rankSuffix}` })
  }
  if (typeof scores.rrf_score === 'number' && Number.isFinite(scores.rrf_score)) {
    chips.push({ key: 'rrf_score', label: 'RRF', value: fmtScore(scores.rrf_score) })
  }
  if (typeof scores.graph_boost === 'number' && Number.isFinite(scores.graph_boost)) {
    const sign = scores.graph_boost > 0 ? '+' : ''
    chips.push({ key: 'graph_boost', label: 'PPR图加分', value: `${sign}${fmtScore(scores.graph_boost)}` })
  } else if (typeof scores.ppr_score === 'number' && Number.isFinite(scores.ppr_score)) {
    chips.push({ key: 'ppr_score', label: 'PPR图加分', value: fmtScore(scores.ppr_score) })
  }
  if (typeof scores.rerank_score === 'number' && Number.isFinite(scores.rerank_score)) {
    const rankSuffix = typeof scores.rerank_rank === 'number' ? ` (#${scores.rerank_rank})` : ''
    chips.push({ key: 'rerank_score', label: '重排分', value: `${fmtScore(scores.rerank_score)}${rankSuffix}` })
  } else if (typeof scores.rerank_rank === 'number' && Number.isInteger(scores.rerank_rank)) {
    chips.push({ key: 'rerank_rank', label: '重排位', value: `#${scores.rerank_rank}` })
  }
  return chips
}

export function layerBadgeInfo(layer: string): { label: string; cls: string } {
  const map: Record<string, { label: string; cls: string }> = {
    L3: { label: 'L3 置顶', cls: 'layer-l3' },
    L2: { label: 'L2 摘要', cls: 'layer-l2' },
    L1: { label: 'L1 卡片', cls: 'layer-l1' },
    L0: { label: 'L0 原文', cls: 'layer-l0' },
    DOC: { label: 'DOC 手册', cls: 'layer-doc' },
  }
  return map[layer] || { label: layer || '—', cls: 'layer-doc' }
}

export function cardOutcomeInfo(card: AllCardEntry): { label: string; cls: string } {
  if (card.final_outcome === 'entered_context') return { label: '进入上下文', cls: 'outcome-entered' }
  if (card.final_outcome === 'pinned_in_l3') return { label: 'L3 置顶', cls: 'outcome-pinned' }
  const stageSuffix = card.eliminated_at_stage != null ? `Stage ${card.eliminated_at_stage} 淘汰` : '已淘汰'
  return { label: stageSuffix, cls: 'outcome-eliminated' }
}

export function enteredEvidenceKey(index: number, item: EnteredContextItem): string {
  return `entered:${index}:${item.reference || item.title}`
}

export function funnelItemEvidenceKey(stageIndex: number, itemStatus: string, item: RecallStageItem, index: number): string {
  return `funnel:s${stageIndex}:${itemStatus}:${item.item_id}:${index}`
}

export function cardInventoryEvidenceKey(card: AllCardEntry): string {
  return `card_inv:${card.card_id}`
}

/** 仅移除已知卡片渲染器的固定包装，原文单独保留，不改写记录。 */
export function memoryBody(original: string) {
  let value = original.replace(/\r\n/g, '\n')
  if (/^\[card:[^\n]+;[^\n]+\]\r?\n卡片：/.test(value)) value = value.slice(value.indexOf('\n') + 1)
  if (/^卡片：[^\n]+\r?\n类别：[^\n]+\r?\n版本：/.test(value)) {
    const start = value.indexOf('\n正文：\n')
    if (start >= 0) {
      value = value.slice(start + '\n正文：\n'.length)
      value = value.replace(/(?:\n结果类型：[^\n]*)?(?:\n引用：[^\n]*)*\s*$/, '')
    }
  }
  return value.trim()
}

export function lineDiff(before: string, after: string): DiffLine[] {
  if (before === after) return []
  const a = before.split('\n'), b = after.split('\n')
  let prefix = 0, suffix = 0
  while (prefix < a.length && prefix < b.length && a[prefix] === b[prefix]) prefix++
  while (suffix < a.length - prefix && suffix < b.length - prefix && a[a.length - suffix - 1] === b[b.length - suffix - 1]) suffix++
  return [
    ...a.slice(Math.max(0, prefix - 3), prefix).map(text => ({ kind: 'same' as const, text })),
    ...a.slice(prefix, a.length - suffix).map(text => ({ kind: 'removed' as const, text })),
    ...b.slice(prefix, b.length - suffix).map(text => ({ kind: 'added' as const, text })),
    ...b.slice(b.length - suffix, Math.min(b.length, b.length - suffix + 3)).map(text => ({ kind: 'same' as const, text })),
  ]
}

function cardBody(card: Data) {
  const payload = data(card.payload)
  if (typeof payload.content === 'string') return payload.content
  if (Object.keys(payload).length) return ['applicability', 'action', 'outcome', 'limitations'].map((key, i) => `${['条件', '动作', '结果', '限制'][i]}：${text(payload[key])}`).join('\n')
  return text(card.content)
}

function cardReading(body: string) {
  return /^(条件|动作|结果|限制)：/m.test(body) ? body.replace(/^(条件|动作|结果|限制)：/gm, '- **$1**：') : body
}

function changedFields(before: Data, after: Data) {
  const old = { ...data(before.payload), status: before.status, revision: before.revision, keywords: before.keywords }
  const current = { ...data(after.payload), status: after.status, revision: after.revision, keywords: after.keywords }
  return [...new Set([...Object.keys(old), ...Object.keys(current)])].filter(key => json(data(old)[key]) !== json(data(current)[key]))
    .map(field => ({ field, before: data(old)[field], after: data(current)[field] }))
}

function operationArguments(step: MemoryStep) { return data(step.inputs.arguments) }
function refs(step: MemoryStep) {
  return [...step.source_refs, text(step.inputs.source_ref), text(step.outputs.source_ref)].filter(ref => ref.startsWith('tool:'))
}

/** 一个只读转换入口，把完整运行证据组织成可阅读的正文和单项证据。 */
export function buildMemoryPresentation(detail: MemoryTraceDetail): MemoryPresentation {
  const evidence = new Map<string, MemoryEvidence>()
  const steps = [...detail.steps].sort((a, b) => a.started_at - b.started_at)
  const byId = new Map(steps.map(step => [step.step_id, step]))
  function rootTool(step: MemoryStep): MemoryStep | undefined {
    const visited = new Set<string>()
    let current: MemoryStep | undefined = step, found: MemoryStep | undefined
    while (current && !visited.has(current.step_id)) {
      visited.add(current.step_id)
      if (current.name.startsWith('memory_')) found = current
      current = current.parent_step_id ? byId.get(current.parent_step_id) : undefined
    }
    return found
  }
  const base = (step: MemoryStep, kind: MemoryEvidence['kind'], title: string): MemoryEvidence => ({
    key: step.step_id, kind, title, subtitle: step.name, content: '', original: json(step), technical: step,
    tabs: ['reading', 'raw', 'technical'], notices: [],
  })
  function terms(step: MemoryStep) {
    const words = Array.isArray(step.outputs.terms) ? step.outputs.terms.filter((value): value is string => typeof value === 'string') : []
    if (!words.length) return { termsKey: undefined, termCount: 0 }
    const key = `${step.step_id}:terms`
    evidence.set(key, { key, kind: 'terms', title: '实际分词', subtitle: text(step.inputs.query) || text(operationArguments(step).query),
      content: '', original: json(step.outputs.terms), technical: { step_id: step.step_id, terms: step.outputs.terms }, tabs: ['terms', 'raw'], notices: [], terms: words })
    return { termsKey: key, termCount: words.length }
  }
  function candidates(step: MemoryStep, search = false): CandidateRow[] {
    const selected = rows(step.outputs.selected), hits = rows(data(step.outputs.result).hits)
    const candidates = rows(step.outputs.candidates)
    const values: Data[] = search ? hits.length ? hits : candidates.filter(row => row.selected !== false) : candidates.length ? candidates : selected.map(row => ({ ...row, selected: true }))
    return values.map((raw, index) => {
      const reference = text(raw.source_ref) || text(raw.reference) || (raw.card_id ? `card:${raw.card_id}` : '')
      const version = label(raw.source_version ?? raw.revision)
      const originalCandidate = candidates.find(row => row.source_ref === reference && label(row.source_version ?? row.revision) === version)
      const chosen = selected.find(row => row.source_ref === reference && label(row.source_version ?? row.revision) === version)
      const snapshot: Data = { ...originalCandidate, ...raw }
      const original = text(snapshot.content) || text(chosen?.content) || text(raw.snippet)
      const origin = text(snapshot.content) ? text(snapshot.content_origin) || 'execution_snapshot' : chosen?.content ? 'execution_snapshot' : raw.snippet ? 'search_excerpt' : 'not_recorded'
      const notices: Record<string, string> = { execution_snapshot: '执行时快照', current_same_revision: '同版本正文（旧记录未保存正文）', search_excerpt: '执行时检索片段', not_recorded: '未保存该版本正文，不能用最新版本替代。' }
      const originLabel: Record<string, string> = { execution_snapshot: '快照', current_same_revision: '同版本正文', search_excerpt: '检索片段', not_recorded: '正文不可用' }
      const body = original ? memoryBody(original) : '未保存该版本正文'
      const key = `${step.step_id}:candidate:${reference}:${version}:${index}`
      evidence.set(key, { key, kind: 'candidate', title: reference.startsWith('card:') ? '记忆卡片' : '检索来源', subtitle: `${reference || '未记录引用'} · v${version}`,
        content: cardReading(body), original: original || '未保存该版本正文', technical: snapshot, tabs: ['reading', 'raw', 'technical'], notices: [notices[origin] || origin], markdown: true })
      const score = snapshot.score
      return { key, preview: shorten(body.replace(/^#{1,6}\s/gm, '').replace(/\n+/g, ' '), 240),
        provenance: `${version === '—' ? '' : `v${version} · `}${originLabel[origin] || origin}`,
        state: search ? '命中' : snapshot.selected ? '已选中' : '未选中', reason: search ? '' : reason(snapshot.exclusion_reason),
        score: typeof score === 'number' && Number.isFinite(score) ? score.toPrecision(4) : '—' }
    })
  }
  const documents = steps.filter(step => step.name === 'markdown.read' && !rootTool(step)).map(step => {
    const source = text(step.inputs.source), path = text(step.inputs.path)
    const name = source.includes(':') ? source.slice(source.indexOf(':') + 1) : path.split(/[\\/]/).pop() || 'Markdown 文档'
    const item = base(step, 'document', name)
    item.content = text(step.outputs.content); item.original = item.content; item.markdown = true
    const diagnostic = rows(step.outputs.diagnostics).map(row => text(row.message) || text(row.code)).join('；')
    const notice = step.error || diagnostic || ''
    item.notices = [step.outputs.fallback ? '读取失败，使用上次有效版本。' : '', notice].filter(Boolean)
    evidence.set(item.key, item)
    return { key: item.key, name, layer: ({ policy: '规则', project: '项目规则', user: '个人记忆' } as Data)[text(step.inputs.layer)] as string || text(step.inputs.layer),
      state: step.status === 'skipped' ? `已跳过${step.outputs.reason ? `：${reason(step.outputs.reason)}` : ''}` : step.outputs.fallback ? '已加载 · 回退有效版本' : state(step),
      notice: shorten(notice), failed: step.status === 'failed' || Boolean(step.outputs.fallback) }
  })
  const recalls = steps.filter(step => step.name === 'memory.recall' && !rootTool(step)).map(step => {
    const item = base(step, 'operation', '自动召回证据')
    item.tabs = ['result', 'payload', 'technical']; item.content = `候选 ${rows(step.outputs.candidates).length} 张。`
    evidence.set(item.key, item)
    const result = candidates(step)
    return { key: item.key, query: text(step.inputs.query), rows: result, selected: result.filter(row => row.state === '已选中').length,
      ...terms(step), notice: shorten(step.error || (step.status === 'skipped' ? reason(step.outputs.reason) : '')) }
  })
  const roots = steps.filter(step => step.name.startsWith('memory_') && rootTool(step)?.step_id === step.step_id)
  const commits = steps.filter(step => step.name === 'memory.edit_commit')
  const linked = new Set<string>()
  function operation(step: MemoryStep, isTool: boolean): OperationRow {
    const args = operationArguments(step), result = data(step.outputs.result), request = text(args.operation)
    const children = steps.filter(child => child.step_id !== step.step_id && rootTool(child)?.step_id === step.step_id)
    const receipts = commits.filter(commit => refs(commit).some(ref => refs(step).includes(ref)))
    receipts.forEach(receipt => linked.add(receipt.step_id))
    const cardCommit = receipts.find(receipt => receipt.status === 'succeeded' && receipt.outputs.saved != null)
    const manualCommit = children.find(child => ['markdown.replace', 'markdown.restore'].includes(child.name) && child.status === 'succeeded')
    let action = step.name === 'memory_search' ? 'search' : step.name === 'memory_read' ? 'read' : request || 'other'
    if (!isTool && step.name === 'memory.edit_commit') action = 'unlinked_commit'
    const titles: Record<string, string> = { search: '搜索记忆', read: '读取记忆', manual_get: '读取个人手册', card_update: '更新记忆卡片', card_delete: '删除记忆卡片', manual_replace: '替换个人手册', manual_restore: '恢复个人手册', unlinked_commit: '卡片提交证据（未关联到调用）' }
    const title = titles[action] || step.name
    const requestedWrite = ['card_update', 'card_delete', 'manual_replace', 'manual_restore'].includes(action)
    const confirmed = Boolean(cardCommit || manualCommit || ['manual_replace', 'manual_restore'].includes(action) && step.status === 'succeeded' && result.hash || action === 'unlinked_commit' && step.status === 'succeeded' && step.outputs.saved)
    let operationState = state(step)
    if (requestedWrite) operationState = confirmed ? ['card_update', 'card_delete'].includes(action) ? '已提交' : '已生效' : step.status === 'failed' ? '失败' : step.outputs.pending_mutation ? '已暂存，未确认提交' : '未记录提交结果'
    const sourceNames: Record<string, string> = { all: '全部资料', card: '卡片', history: '历史消息', raw: '原始资料' }
    const hits = action === 'search' ? candidates(step, true) : []
    let description = ''
    if (action === 'search') description = `查询“${text(args.query) || '来源消息反查'}”，范围：${sourceNames[text(args.source) || 'all'] || text(args.source)}，${step.status === 'failed' && !step.outputs.result && !hits.length ? '未取得返回结果' : `返回 ${hits.length} 条`}。`
    else if (action === 'manual_get') description = `读取 MEMORY.md${result.revision != null ? `，版本 ${label(result.revision)}` : ''}。`
    else if (action === 'read') description = `读取 ${text(args.reference) || '指定记忆'}${result.total_chars != null ? `，本页 ${text(result.content).length} / ${label(result.total_chars)} 字符` : ''}${result.next_offset != null ? '，还有后续内容' : ''}。`
    else if (['card_update', 'card_delete'].includes(action)) description = `${action === 'card_delete' ? '删除' : '更新'}卡片 ${text(args.card_id)}${args.expected_revision != null ? `，预期版本 ${label(args.expected_revision)}` : ''}。`
    else if (action === 'manual_restore') description = `恢复 MEMORY.md 至版本 ${label(args.revision)}${args.reason ? `：${text(args.reason)}` : ''}。`
    else if (action === 'manual_replace') description = `替换 MEMORY.md${args.reason ? `：${text(args.reason)}` : ''}。`
    else description = '查看原始记录核查实际参数和结果。'
    const item = base(step, 'operation', title)
    item.tabs = ['result', 'payload', 'technical']
    const content = text(result.content) || text(step.outputs.content)
    item.content = action === 'search' ? hits.map(hit => hit.preview).join('\n\n') || (step.status === 'failed' ? '未取得返回结果。' : '本次没有返回命中。') : content ? memoryBody(content) : description
    item.original = json({ arguments: step.inputs.arguments ?? step.inputs, outputs: step.outputs })
    item.technical = { call: step, related_steps: children, commits: receipts }
    item.markdown = Boolean(content) && action !== 'other'
    item.notices = [step.error || '', requestedWrite && !confirmed ? operationState : '', !isTool ? '此记录没有可核实的工具调用关联，不计为一次工具调用。' : '', confirmed && step.status === 'failed' ? '修改已记录生效，但工具后续执行失败。' : ''].filter(Boolean)
    const commit = cardCommit || (action === 'unlinked_commit' ? step : undefined)
    if (commit && commit.outputs.saved) {
      const before = data(commit.inputs.previous), after = data(commit.outputs.saved)
      item.changes = changedFields(before, after); item.diff = lineDiff(cardBody(before), cardBody(after))
      item.content = cardBody(after) || cardBody(before) || description
      item.technical = { call: step, related_steps: children, commits: receipts, commit }
      item.markdown = true
    } else if (manualCommit) {
      const before = text(manualCommit.inputs.content), after = text(manualCommit.outputs.content)
      item.changes = [{ field: 'content', before, after }]; item.diff = lineDiff(before, after); item.content = after; item.markdown = true
    }
    evidence.set(item.key, item)
    return { key: item.key, title, toolName: isTool ? step.name : null, state: operationState, duration: duration(step.duration_ms), description,
      notice: shorten(item.notices.join('；')), hits, ...terms(step), action, isTool, requestedWrite, confirmed }
  }
  const operations = roots.map(step => operation(step, true))
  for (const commit of commits.filter(step => !linked.has(step.step_id))) operations.push(operation(commit, false))
  for (const step of steps.filter(step => !rootTool(step) && !['memory.freeze', 'markdown.read', 'memory.pinned_preferences', 'memory.recall', 'model.request', 'memory.edit_commit'].includes(step.name) && !roots.includes(step))) operations.push(operation(step, false))
  operations.sort((a, b) => (byId.get(a.key)?.started_at || 0) - (byId.get(b.key)?.started_at || 0))
  evidence.set('run', { key: 'run', kind: 'run', title: '本轮运行信息', subtitle: detail.trace.turn_id,
    fields: detail.trace as unknown as Data, content: '', original: json(detail), technical: detail, tabs: ['reading', 'raw'], notices: [] })
  const enteredItems = Array.isArray(detail.entered_context) ? detail.entered_context : []
  enteredItems.forEach((item, index) => {
    const key = enteredEvidenceKey(index, item)
    const refLabel = item.reference || item.title
    const fields: Data = {
      layer: item.layer,
      block: item.block,
      kind: item.kind,
      reference: item.reference,
      char_count: item.char_count,
      retrieval_mode: item.retrieval_mode,
      reason: recallReasonLabel(item.reason),
      ...(item.match_reason ? { match_reason: item.match_reason } : {}),
      ...(item.subject ? { subject: item.subject } : {}),
      ...(item.attribute ? { attribute: item.attribute } : {}),
      ...(item.scores ? item.scores : {}),
    }
    evidence.set(key, {
      key,
      kind: 'candidate',
      title: `${layerBadgeInfo(item.layer).label} · ${item.title || refLabel}`,
      subtitle: `${refLabel} · ${item.char_count} 字符`,
      content: item.content_preview || '',
      original: item.content_preview || json(item),
      technical: item,
      tabs: ['reading', 'raw', 'technical'],
      tabLabels: { reading: '进入详情' },
      fields,
      notices: [item.match_reason || recallReasonLabel(item.reason)].filter(Boolean),
    })
  })
  if (detail.recall_funnel && Array.isArray(detail.recall_funnel.stages)) {
    for (const stage of detail.recall_funnel.stages) {
      for (const [statusKey, list] of [['passed', stage.passed || []], ['eliminated', stage.eliminated || []]] as const) {
        list.forEach((item, index) => {
          const key = funnelItemEvidenceKey(stage.stage_index, statusKey, item, index)
          const fields: Data = {
            stage: stage.title,
            status: statusKey === 'passed' ? '本阶段通过' : '本阶段淘汰',
            reason: `${recallReasonLabel(item.reason)} (${item.reason})`,
            layer: item.layer,
            kind: item.kind,
            reference: item.reference,
            retrieval_mode: item.retrieval_mode,
            ...(item.subject ? { subject: item.subject } : {}),
            ...(item.attribute ? { attribute: item.attribute } : {}),
            ...(item.matched_terms?.length ? { matched_terms: item.matched_terms } : {}),
            ...(item.scores ? item.scores : {}),
          }
          evidence.set(key, {
            key,
            kind: 'candidate',
            title: `${stage.title} · ${statusKey === 'passed' ? '通过' : '淘汰'}`,
            subtitle: `${item.reference} · ${item.kind}`,
            content: item.content_preview || '',
            original: item.content_preview || json(item),
            technical: { stage_index: stage.stage_index, stage_key: stage.stage_key, item },
            tabs: ['reading', 'raw', 'technical'],
            tabLabels: { reading: '阶段详情' },
            fields,
            notices: [statusKey === 'passed' ? `通过原因：${recallReasonLabel(item.reason)}` : `淘汰原因：${recallReasonLabel(item.reason)}`],
          })
        })
      }
    }
  }
  const allCards = Array.isArray(detail.all_cards) ? detail.all_cards : []
  for (const card of allCards) {
    const key = cardInventoryEvidenceKey(card)
    const outcome = cardOutcomeInfo(card)
    const fields: Data = {
      card_id: card.card_id,
      reference: card.reference,
      kind: card.kind,
      status: card.status,
      revision: card.revision,
      final_outcome: outcome.label,
      ...(card.subject ? { subject: card.subject } : {}),
      ...(card.attribute ? { attribute: card.attribute } : {}),
      ...(card.eliminated_at_stage != null ? { eliminated_at_stage: `Stage ${card.eliminated_at_stage} (${card.eliminated_stage_name || ''})` } : {}),
      ...(card.eliminated_reason ? { eliminated_reason: `${recallReasonLabel(card.eliminated_reason)} (${card.eliminated_reason})` } : {}),
      ...(card.keywords?.length ? { keywords: card.keywords } : {}),
      ...(card.scores ? card.scores : {}),
    }
    evidence.set(key, {
      key,
      kind: 'candidate',
      title: `卡片总览 · ${card.card_id}`,
      subtitle: `${card.kind} · ${outcome.label}`,
      content: card.content_preview || '',
      original: card.content_preview || json(card),
      technical: card,
      tabs: ['reading', 'raw', 'technical'],
      tabLabels: { reading: '卡片详情' },
      fields,
      notices: [card.eliminated_reason ? `淘汰原因：${recallReasonLabel(card.eliminated_reason)}` : outcome.label],
    })
  }
  const hasFunnelData = Boolean(
    detail.recall_funnel
    || enteredItems.length > 0
    || allCards.length > 0
    || detail.all_episodes_summary,
  )
  const calls = operations.filter(operation => operation.isTool)
  const groups = new Map<string, number>()
  for (const call of calls) groups.set(call.title, (groups.get(call.title) || 0) + 1)
  const toolsSummary = calls.length ? `工具${[...groups].map(([title, count]) => `${title}${count}次`).join('、')}。` : '本轮没有调用 Memory 工具。'
  const confirmed = operations.filter(operation => operation.confirmed).length
  const pending = operations.filter(operation => operation.requestedWrite && !operation.confirmed).length
  const changeSummary = confirmed ? `记录到 ${confirmed} 处已生效修改${pending ? `，另有 ${pending} 次修改请求未确认提交` : ''}。` : pending ? `未记录到已提交修改；${pending} 次修改请求未确认提交。` : '未记录到修改。'
  const notices = [...new Set(detail.runs.map(run => run.error).filter((error): error is string => Boolean(error)))].map(value => shorten(value))
  return { summary: `加载了 ${detail.summary.document_count} 份文档，从 ${detail.summary.candidate_count} 张卡片中选中 ${detail.summary.selected_count} 张。`, toolsSummary, changeSummary, documents, recalls, operations, evidence, notices, hasFunnelData }
}
