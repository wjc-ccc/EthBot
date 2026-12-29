import { createApp, nextTick } from 'vue'
import { createPinia } from 'pinia'
import { createMemoryHistory, createRouter } from 'vue-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import PerceptionSummaryDialog from '../src/components/PerceptionSummaryDialog.vue'
import MemoryTraceDialog from '../src/components/MemoryTraceDialog.vue'
import ObserveView from '../src/views/ObserveView.vue'
import { buildPerceptionPresentation } from '../src/utils/perceptionPresentation'
import { buildMemoryPresentation, formatScoreChips, recallReasonLabel } from '../src/utils/memoryPresentation'
import { listTables } from '../src/api/tables'
import {
  getMemoryTrace,
  getMemoryTraceFunnel,
  getPerceptionSummary,
  listTraceModules,
  listTraces,
} from '../src/api/traces'
import type { MemoryTraceDetail, PerceptionTraceDetail, RecallFunnelStage, RecallStageItem } from '../src/types/traces'
import { memoryFixture } from './memoryFixture'

vi.mock('../src/api/tables', () => ({ listTables: vi.fn(), getTableRows: vi.fn() }))
vi.mock('../src/api/traces', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/api/traces')>()
  return {
    ...actual,
    listTraceModules: vi.fn(),
    listTraces: vi.fn(),
    getPerceptionSummary: vi.fn(),
    getMemoryTrace: vi.fn(),
  }
})

afterEach(() => {
  document.body.innerHTML = ''
  vi.clearAllMocks()
  vi.unstubAllGlobals()
})

const ok = <T,>(data: T) => ({ ok: true, status: 200, error: null, data })

function stageItem(
  item_id: string,
  reference: string,
  layer: 'L1' | 'L0',
  status: 'passed' | 'eliminated',
  reason: string,
  scores: RecallStageItem['scores'] = {},
  preview = '测试记忆内容预览',
): RecallStageItem {
  return {
    item_id,
    reference,
    layer,
    kind: layer === 'L0' ? 'episode' : 'user_fact',
    subject: layer === 'L1' ? '咖啡偏好' : '',
    attribute: layer === 'L1' ? '饮品' : '',
    title: reference,
    content_preview: preview,
    status,
    reason,
    scores,
    matched_terms: ['咖啡'],
    matched_keywords: ['咖啡'],
    retrieval_mode: 'hybrid',
  }
}

function build8StageMemoryDetail(): MemoryTraceDetail {
  const base = memoryFixture()
  const c1 = (status: 'passed' | 'eliminated', reason: string, scores: RecallStageItem['scores'] = {}) =>
    stageItem('card:c-fact-1', 'card:c-fact-1', 'L1', status, reason, scores, '用户现在改喝无糖美式咖啡。')
  const cPinned = (status: 'passed' | 'eliminated', reason: string) =>
    stageItem('card:c-pin-1', 'card:c-pin-1', 'L1', status, reason, {}, '始终使用简洁中文回答。')
  const cNoMatch = (status: 'passed' | 'eliminated', reason: string) =>
    stageItem('card:c-miss-1', 'card:c-miss-1', 'L1', status, reason, {}, '用户喜欢在周末爬山。')
  const cLowVec = (status: 'passed' | 'eliminated', reason: string) =>
    stageItem('card:c-vec-1', 'card:c-vec-1', 'L1', status, reason, { vector_score: 0.12 }, '用户买了一本历史书。')
  const ep1 = (status: 'passed' | 'eliminated', reason: string, scores: RecallStageItem['scores'] = {}) =>
    stageItem('episode:ep-1', 'message:m-ep-1', 'L0', status, reason, scores, '上周我把拿铁换成了无糖美式。')
  const epBudget = (status: 'passed' | 'eliminated', reason: string, scores: RecallStageItem['scores'] = {}) =>
    stageItem('episode:ep-2', 'message:m-ep-2', 'L0', status, reason, scores, '较早之前关于咖啡豆产地的长对话。')

  const stages: RecallFunnelStage[] = [
    {
      stage_index: 1,
      stage_key: 'query_intent',
      title: '1. 查询解析与意图路由',
      input_count: 6,
      passed_count: 6,
      eliminated_count: 0,
      metadata: {
        query: '我最近为什么改喝美式咖啡？',
        terms: ['美式', '咖啡', '改喝'],
        mode: 'preference_evolution',
        temporal_cue: true,
        change_cue: true,
        wants_list_or_aggregation: false,
        wants_recommendation_or_ideas: false,
        entity_scoped: false,
        requested_subjects: [],
      },
      passed: [
        c1('passed', 'query_parsed'),
        cPinned('passed', 'query_parsed'),
        cNoMatch('passed', 'query_parsed'),
        cLowVec('passed', 'query_parsed'),
        ep1('passed', 'query_parsed'),
        epBudget('passed', 'query_parsed'),
      ],
      eliminated: [],
    },
    {
      stage_index: 2,
      stage_key: 'scope_entity_filter',
      title: '2. 作用域、状态与主体过滤',
      input_count: 6,
      passed_count: 5,
      eliminated_count: 1,
      metadata: { pinned_card_count: 1 },
      passed: [
        c1('passed', 'scope_and_subject_allowed'),
        cNoMatch('passed', 'scope_and_subject_allowed'),
        cLowVec('passed', 'scope_and_subject_allowed'),
        ep1('passed', 'scope_allowed'),
        epBudget('passed', 'scope_allowed'),
      ],
      eliminated: [cPinned('eliminated', 'pinned_in_l3')],
    },
    {
      stage_index: 3,
      stage_key: 'bm25_lexical',
      title: '3. 四字段加权 BM25 词法初筛',
      input_count: 5,
      passed_count: 4,
      eliminated_count: 1,
      metadata: { l1_bm25_hits: 1, l0_bm25_hits: 2 },
      passed: [
        c1('passed', 'bm25_hit', { bm25_score: 5.42, bm25_rank: 1 }),
        cLowVec('passed', 'vector_channel_eligible'),
        ep1('passed', 'bm25_hit', { bm25_score: 4.18, bm25_rank: 1 }),
        epBudget('passed', 'bm25_hit', { bm25_score: 2.1, bm25_rank: 2 }),
      ],
      eliminated: [cNoMatch('eliminated', 'bm25_miss_no_vector')],
    },
    {
      stage_index: 4,
      stage_key: 'vector_semantic',
      title: '4. 稠密向量语义召回',
      input_count: 4,
      passed_count: 3,
      eliminated_count: 1,
      metadata: { embedding_enabled: true, vector_min_similarity: 0.35 },
      passed: [
        c1('passed', 'hybrid_bm25_and_vector_hit', { bm25_score: 5.42, bm25_rank: 1, vector_score: 0.86, vector_rank: 1 }),
        ep1('passed', 'hybrid_bm25_and_vector_hit', { bm25_score: 4.18, bm25_rank: 1, vector_score: 0.79, vector_rank: 1 }),
        epBudget('passed', 'bm25_hit_carryover', { bm25_score: 2.1, bm25_rank: 2 }),
      ],
      eliminated: [cLowVec('eliminated', 'vector_below_threshold')],
    },
    {
      stage_index: 5,
      stage_key: 'hybrid_rrf_fusion',
      title: '5. 校准加权混合 RRF 融合',
      input_count: 3,
      passed_count: 3,
      eliminated_count: 0,
      metadata: { rrf_k: 60 },
      passed: [
        c1('passed', 'rrf_fused', { bm25_score: 5.42, vector_score: 0.86, rrf_score: 0.0328 }),
        ep1('passed', 'rrf_fused', { bm25_score: 4.18, vector_score: 0.79, rrf_score: 0.0315 }),
        epBudget('passed', 'rrf_fused', { bm25_score: 2.1, rrf_score: 0.0159 }),
      ],
      eliminated: [],
    },
    {
      stage_index: 6,
      stage_key: 'graph_and_rerank',
      title: '6. 实体桥接 PPR 与识别重排',
      input_count: 3,
      passed_count: 3,
      eliminated_count: 0,
      metadata: { reranker_used: true, ppr_bridge_entities: ['咖啡'] },
      passed: [
        c1('passed', 'rerank_selected', {
          bm25_score: 5.42,
          vector_score: 0.86,
          rrf_score: 0.0328,
          graph_boost: 0.0045,
          rerank_score: 0.96,
          rerank_rank: 1,
        }),
        ep1('passed', 'rerank_selected', {
          bm25_score: 4.18,
          vector_score: 0.79,
          rrf_score: 0.0315,
          graph_boost: 0.0021,
          rerank_score: 0.88,
          rerank_rank: 2,
        }),
        epBudget('passed', 'rerank_selected', {
          bm25_score: 2.1,
          rrf_score: 0.0159,
          rerank_score: 0.61,
          rerank_rank: 3,
        }),
      ],
      eliminated: [],
    },
    {
      stage_index: 7,
      stage_key: 'utility_dedup_topk',
      title: '7. 效用校准、跨层去重与 Top-K 选择',
      input_count: 3,
      passed_count: 3,
      eliminated_count: 0,
      metadata: { l1_limit: 5, l0_limit: 3 },
      passed: [
        c1('passed', 'topk_selected', { final_score: 0.96, final_rank: 1 }),
        ep1('passed', 'topk_selected', { final_score: 0.88, final_rank: 1 }),
        epBudget('passed', 'topk_selected', { final_score: 0.61, final_rank: 2 }),
      ],
      eliminated: [],
    },
    {
      stage_index: 8,
      stage_key: 'context_assembly',
      title: '8. 预算装配与最终上下文注入',
      input_count: 3,
      passed_count: 2,
      eliminated_count: 1,
      metadata: { episode_used_chars: 120, episode_max_chars: 200 },
      passed: [
        c1('passed', 'entered_memory_facts', {
          bm25_score: 5.42,
          vector_score: 0.86,
          rrf_score: 0.0328,
          graph_boost: 0.0045,
          rerank_score: 0.96,
          final_score: 0.96,
          final_rank: 1,
        }),
        ep1('passed', 'entered_memory_episodes', {
          bm25_score: 4.18,
          vector_score: 0.79,
          rrf_score: 0.0315,
          graph_boost: 0.0021,
          rerank_score: 0.88,
          final_score: 0.88,
          final_rank: 1,
        }),
      ],
      eliminated: [epBudget('eliminated', 'char_budget_exceeded', { final_score: 0.61, final_rank: 2 })],
    },
  ]

  return {
    ...base,
    trace: { ...base.trace, trace_id: 'mem-tr-8stage', turn_id: 'turn-8stage' },
    recall_funnel: {
      query: '我最近为什么改喝美式咖啡？',
      query_intent: 'preference_evolution',
      stage_count: 8,
      summary: {
        total_input_count: 6,
        total_cards_count: 4,
        total_episodes_count: 2,
        final_passed_count: 2,
        total_eliminated_count: 4,
        l1_entered_count: 1,
        l0_entered_count: 1,
        pinned_in_l3_count: 1,
      },
      stages,
    },
    entered_context: [
      {
        reference: 'card:c-pin-1',
        card_id: 'c-pin-1',
        revision: 1,
        layer: 'L3',
        block: 'memory_preferences',
        kind: 'stable_preference',
        title: 'card:c-pin-1',
        char_count: 24,
        content_preview: '始终使用简洁中文回答。',
        reason: 'pinned_in_l3',
        match_reason: 'L3 稳定偏好常驻注入',
        retrieval_mode: 'pinned_l3',
        scores: { final_score: 1.0 },
      },
      {
        reference: 'digest:l2',
        layer: 'L2',
        block: 'memory_digest',
        kind: 'memory_digest',
        title: 'L2 长期记忆演进摘要',
        char_count: 180,
        content_preview: '用户近三个月逐渐减少糖分摄入，从拿铁改为美式咖啡。',
        reason: 'consolidated_digest',
        retrieval_mode: 'digest_l2',
        scores: null,
      },
      {
        reference: 'card:c-fact-1',
        card_id: 'c-fact-1',
        revision: 2,
        layer: 'L1',
        block: 'memory_facts',
        kind: 'user_fact',
        subject: '咖啡偏好',
        attribute: '饮品',
        title: '咖啡偏好',
        char_count: 68,
        content_preview: '用户现在改喝无糖美式咖啡。',
        reason: 'entered_memory_facts',
        match_reason: 'BM25 + 向量 + PPR图加分 + 重排',
        retrieval_mode: 'hybrid',
        scores: {
          bm25_score: 5.42,
          bm25_rank: 1,
          vector_score: 0.86,
          vector_rank: 1,
          rrf_score: 0.0328,
          graph_boost: 0.0045,
          rerank_score: 0.96,
          rerank_rank: 1,
          final_score: 0.96,
          final_rank: 1,
        },
      },
      {
        reference: 'message:m-ep-1',
        layer: 'L0',
        block: 'memory_episodes',
        kind: 'episode',
        title: '历史对话原文 #1',
        char_count: 120,
        content_preview: '上周我把拿铁换成了无糖美式。',
        reason: 'entered_memory_episodes',
        match_reason: '历史原文双路召回',
        retrieval_mode: 'hybrid',
        scores: {
          bm25_score: 4.18,
          vector_score: 0.79,
          rrf_score: 0.0315,
          graph_boost: 0.0021,
          rerank_score: 0.88,
          final_score: 0.88,
          final_rank: 1,
        },
      },
    ],
    all_cards: [
      {
        card_id: 'c-fact-1',
        reference: 'card:c-fact-1',
        kind: 'user_fact',
        subject: '咖啡偏好',
        attribute: '饮品',
        status: 'active',
        revision: 2,
        content_preview: '用户现在改喝无糖美式咖啡。',
        keywords: ['咖啡', '美式'],
        final_outcome: 'entered_context',
        entered_context: true,
        eliminated_at_stage: null,
        eliminated_stage_name: null,
        eliminated_reason: null,
        scores: { bm25_score: 5.42, vector_score: 0.86, rrf_score: 0.0328, final_score: 0.96, final_rank: 1 },
      },
      {
        card_id: 'c-pin-1',
        reference: 'card:c-pin-1',
        kind: 'stable_preference',
        subject: '回答风格',
        attribute: '语言',
        status: 'active',
        revision: 1,
        content_preview: '始终使用简洁中文回答。',
        keywords: ['中文'],
        final_outcome: 'pinned_in_l3',
        entered_context: true,
        eliminated_at_stage: 2,
        eliminated_stage_name: '2. 作用域、状态与主体过滤',
        eliminated_reason: 'pinned_in_l3',
        scores: {},
      },
      {
        card_id: 'c-miss-1',
        reference: 'card:c-miss-1',
        kind: 'user_fact',
        subject: '运动',
        attribute: '爱好',
        status: 'active',
        revision: 1,
        content_preview: '用户喜欢在周末爬山。',
        keywords: ['爬山'],
        final_outcome: 'eliminated',
        entered_context: false,
        eliminated_at_stage: 3,
        eliminated_stage_name: '3. 四字段加权 BM25 词法初筛',
        eliminated_reason: 'bm25_miss_no_vector',
        scores: {},
      },
      {
        card_id: 'c-vec-1',
        reference: 'card:c-vec-1',
        kind: 'user_fact',
        subject: '阅读',
        attribute: '书籍',
        status: 'active',
        revision: 1,
        content_preview: '用户买了一本历史书。',
        keywords: ['历史'],
        final_outcome: 'eliminated',
        entered_context: false,
        eliminated_at_stage: 4,
        eliminated_stage_name: '4. 稠密向量语义召回',
        eliminated_reason: 'vector_below_threshold',
        scores: { vector_score: 0.12 },
      },
    ],
    all_episodes_summary: {
      total_in_scope: 2,
      current_session_excluded: 0,
      eligible_count: 2,
      bm25_matched_count: 2,
      vector_matched_count: 1,
      selected_count: 1,
      char_budget_excluded_count: 1,
      used_chars: 120,
      max_chars: 200,
    },
  }
}

function buildPerceptionWithRecall(): PerceptionTraceDetail {
  return {
    turn_id: 'turn-8stage',
    memory_trace_id: 'mem-tr-8stage',
    trace: { version: 2, trace_id: 'turn-8stage' },
    summary: { status: 'ok', auto_recall_triggered: true, auto_recall_count: 2 },
    window: null,
    iterations: [{ iteration: 1, status: 'built', error_text: null }],
    unavailable_reason: null,
    build: {
      iteration: 1,
      status: 'built',
      error_text: null,
      cache_hit_rate: 0.5,
      build_duration_ms: 18,
      admission_mode: 'active',
      anchor_status: 'not_needed',
      memory_recall: {
        auto_recall_triggered: true,
        manual_injected: true,
        document_count: 2,
        pinned_preference_count: 1,
        has_digest: true,
        digest_chars: 180,
        recalled_count: 2,
        recalled_fact_count: 1,
        recalled_experience_count: 0,
        recalled_episode_count: 1,
        recalled_refs: ['card:c-fact-1', 'message:m-ep-1'],
        pinned_refs: ['card:c-pin-1'],
        included_experience_message_ids: ['sys-mem-1'],
      },
      calls: [],
    },
  }
}

describe('Perception Auto-Recall Trace UI & Cross-Jump', () => {
  it('builds structured Memory Auto-Recall presentation and registers inspector evidence', () => {
    const detail = buildPerceptionWithRecall()
    const model = buildPerceptionPresentation(detail)
    expect(model.memoryRecall).toMatchObject({
      triggered: true,
      statusLabel: '已触发自动召回',
      manualLabel: '已注入（2 份）',
      pinnedPreferenceCount: 1,
      digestLabel: '有 · 180 字符',
      recalledCount: 2,
      recalledFactCount: 1,
      recalledExperienceCount: 0,
      recalledEpisodeCount: 1,
      recalledRefs: ['card:c-fact-1', 'message:m-ep-1'],
      pinnedRefs: ['card:c-pin-1'],
      memoryTraceId: 'mem-tr-8stage',
    })
    expect(model.evidence.get('memory_recall')?.fields).toMatchObject({
      auto_recall_triggered: true,
      recalled_count: 2,
      memory_trace_id: 'mem-tr-8stage',
    })
  })

  it('renders Memory Auto-Recall card in PerceptionSummaryDialog and emits openMemoryTrace on jump click', async () => {
    vi.mocked(getPerceptionSummary).mockResolvedValue(ok(buildPerceptionWithRecall()))
    const onOpenMemoryTrace = vi.fn()
    const host = document.createElement('div')
    document.body.append(host)
    const app = createApp(PerceptionSummaryDialog, { turnId: 'turn-8stage', onOpenMemoryTrace })
    app.mount(host)
    try {
      await vi.waitFor(() => expect(host.querySelector('.memory-recall-section')).toBeTruthy())
      const text = host.textContent || ''
      expect(text).toContain('记忆自动召回 (Memory Auto-Recall)')
      expect(text).toContain('已触发自动召回')
      expect(text).toContain('已注入（2 份）')
      expect(text).toContain('有 · 180 字符')
      expect(text).toContain('总计 2')
      expect(text).toContain('L1 事实 1 / L1 经验 0 / L0 原文 1')
      expect(text).toContain('card:c-fact-1')
      expect(text).toContain('message:m-ep-1')
      expect(text).toContain('card:c-pin-1')

      const jumpBtn = [...host.querySelectorAll<HTMLButtonElement>('button')].find(btn =>
        btn.textContent?.includes('查看对应 Memory 八阶段 Trace'),
      )!
      expect(jumpBtn).toBeTruthy()
      jumpBtn.click()
      await nextTick()
      expect(onOpenMemoryTrace).toHaveBeenCalledWith('mem-tr-8stage')
    } finally {
      app.unmount()
    }
  })

  it('jumps directly from PerceptionSummaryDialog to MemoryTraceDialog inside ObserveView', async () => {
    const perceptionDetail = buildPerceptionWithRecall()
    const memoryDetail = build8StageMemoryDetail()
    vi.mocked(listTables).mockResolvedValue(
      ok({
        modules: [{ id: 'trace', label: 'Trace', order: 1, traces: ['perception', 'memory'] }],
        field_groups: [],
        databases: [],
      }),
    )
    vi.mocked(listTraceModules).mockResolvedValue(
      ok({
        modules: [
          { module: 'perception', label: 'Perception', persisted: true, note: null },
          { module: 'memory', label: 'Memory', persisted: true, note: null },
        ],
      }),
    )
    vi.mocked(listTraces).mockResolvedValue(
      ok({
        module: 'perception',
        persisted: true,
        note: null,
        limit: 50,
        offset: 0,
        columns: [
          { name: 'turn_id', group: 'Build quality' },
          { name: 'details', group: 'Build quality' },
          { name: 'auto_recall_triggered', group: 'Memory auto-recall' },
          { name: 'auto_recall_count', group: 'Memory auto-recall' },
        ],
        filter_options: {},
        rows: [{ turn_id: 'turn-8stage', details: '查看质量摘要', auto_recall_triggered: true, auto_recall_count: 2 }],
        total: 1,
      }),
    )
    vi.mocked(getPerceptionSummary).mockResolvedValue(ok(perceptionDetail))
    vi.mocked(getMemoryTrace).mockResolvedValue(ok(memoryDetail))

    const router = createRouter({
      history: createMemoryHistory(),
      routes: [{ path: '/observe/:module?', component: ObserveView }],
    })
    await router.push('/observe/trace?source=trace:perception')
    await router.isReady()
    const host = document.createElement('div')
    document.body.append(host)
    const app = createApp(ObserveView)
    app.use(createPinia())
    app.use(router)
    app.mount(host)

    try {
      await vi.waitFor(() => expect(host.querySelector('.detail-link')).toBeTruthy())
      expect(host.textContent).toContain('Memory auto-recall')
      host.querySelector<HTMLButtonElement>('.detail-link')!.click()
      await vi.waitFor(() => expect(document.body.textContent).toContain('查看对应 Memory 八阶段 Trace'))

      const jumpBtn = [...document.body.querySelectorAll<HTMLButtonElement>('button')].find(btn =>
        btn.textContent?.includes('查看对应 Memory 八阶段 Trace'),
      )!
      jumpBtn.click()

      await vi.waitFor(() => expect(document.body.textContent).toContain('记忆自动召回八阶段淘汰漏斗'))
      expect(getMemoryTrace).toHaveBeenCalledWith('mem-tr-8stage')
      expect(document.body.querySelector('.perception-reading-dialog')).toBeNull()
      expect(document.body.querySelector('.memory-reading-dialog')).toBeTruthy()
    } finally {
      app.unmount()
    }
  })
})

describe('Memory Strict 8-Stage Funnel, Entered Context & All Cards UI', () => {
  it('formats Chinese score chips and elimination reasons accurately', () => {
    const chips = formatScoreChips({
      final_score: 0.96,
      final_rank: 1,
      bm25_score: 5.42,
      bm25_rank: 1,
      vector_score: 0.86,
      rrf_score: 0.0328,
      graph_boost: 0.0045,
      rerank_score: 0.96,
    })
    expect(chips.map(c => c.label)).toEqual(['综合分', '终排', 'BM25', '向量', 'RRF', 'PPR图加分', '重排分'])
    expect(recallReasonLabel('pinned_in_l3')).toBe('已 L3 常驻置顶（不重复召回）')
    expect(recallReasonLabel('char_budget_exceeded')).toBe('超出字符预算截断')
    expect(recallReasonLabel('bm25_miss_no_vector')).toBe('BM25 未命中且无向量')
  })

  it('renders entered context scores, strict 8-stage elimination funnel with zero re-appearance, and filterable all_cards inventory', async () => {
    const detail = build8StageMemoryDetail()
    const presentation = buildMemoryPresentation(detail)
    expect(presentation.hasFunnelData).toBe(true)

    // Verify strict monotonic elimination invariant on fixture data
    const seenEliminated = new Set<string>()
    for (const stage of detail.recall_funnel!.stages) {
      expect(stage.input_count).toBe(stage.passed_count + stage.eliminated_count)
      for (const item of [...stage.passed, ...stage.eliminated]) {
        expect(seenEliminated.has(item.item_id)).toBe(false)
      }
      for (const item of stage.eliminated) {
        seenEliminated.add(item.item_id)
      }
    }

    vi.mocked(getMemoryTrace).mockResolvedValue(ok(detail))
    const host = document.createElement('div')
    document.body.append(host)
    const app = createApp(MemoryTraceDialog, { traceId: 'mem-tr-8stage' })
    app.mount(host)

    try {
      await vi.waitFor(() => expect(host.querySelector('.memory-funnel-root')).toBeTruthy())

      // 1. Entered Context & Scores section
      const enteredSection = host.querySelector('[aria-labelledby="memory-entered-context"]')!
      expect(enteredSection.textContent).toContain('最终进入上下文的记忆与得分')
      expect(enteredSection.textContent).toContain('共 4 项')
      expect(enteredSection.textContent).toContain('L3 置顶')
      expect(enteredSection.textContent).toContain('L2 摘要')
      expect(enteredSection.textContent).toContain('L1 卡片')
      expect(enteredSection.textContent).toContain('L0 原文')
      expect(enteredSection.textContent).toContain('30.0%')
      expect(enteredSection.textContent).toContain('综合分')
      expect(enteredSection.textContent).toContain('BM25')
      expect(enteredSection.textContent).toContain('向量')
      expect(enteredSection.textContent).toContain('RRF')
      expect(enteredSection.textContent).toContain('PPR图加分')
      expect(enteredSection.textContent).toContain('重排分')

      // Click entered item -> opens TraceEvidencePane
      enteredSection.querySelector<HTMLButtonElement>('.entered-card-trigger')!.click()
      await nextTick()
      expect(host.querySelector('.memory-evidence')?.textContent).toContain('card:c-pin-1')

      // 2. 8-Stage Elimination Funnel section
      const funnelSection = host.querySelector('[aria-labelledby="memory-recall-funnel"]')!
      expect(funnelSection.textContent).toContain('我最近为什么改喝美式咖啡？')
      expect(funnelSection.textContent).toContain('preference_evolution')
      expect(funnelSection.textContent).toContain('时间线索')
      expect(funnelSection.textContent).toContain('变更/原因线索')
      const stageNodes = funnelSection.querySelectorAll('.funnel-stage')
      expect(stageNodes).toHaveLength(8)

      // Expand all 8 stages and verify passed vs eliminated panels
      const expandAllBtn = [...funnelSection.querySelectorAll<HTMLButtonElement>('button')].find(
        btn => btn.textContent?.trim() === '全部展开',
      )!
      expandAllBtn.click()
      await nextTick()

      const stage2 = funnelSection.querySelector('[data-stage="2"]')!
      expect(stage2.querySelector('.stage-col-elim')?.textContent).toContain('card:c-pin-1')
      expect(stage2.querySelector('.stage-col-elim')?.textContent).toContain('已 L3 常驻置顶（不重复召回）')

      // Verify eliminated item from Stage 2 never appears in Stage 3..8 DOM
      for (let idx = 3; idx <= 8; idx++) {
        const st = funnelSection.querySelector(`[data-stage="${idx}"]`)!
        expect(st.textContent).not.toContain('card:c-pin-1')
      }

      const stage8 = funnelSection.querySelector('[data-stage="8"]')!
      expect(stage8.querySelector('.stage-col-pass')?.textContent).toContain('card:c-fact-1')
      expect(stage8.querySelector('.stage-col-elim')?.textContent).toContain('message:m-ep-2')
      expect(stage8.querySelector('.stage-col-elim')?.textContent).toContain('超出字符预算截断')

      // 3. All Cards Inventory section & filter chips
      const cardsSection = host.querySelector('[aria-labelledby="memory-all-cards"]')!
      expect(cardsSection.textContent).toContain('L0 历史原文池')
      expect(cardsSection.querySelectorAll('.cards-table tbody tr')).toHaveLength(4)

      const chip = (prefix: string) =>
        [...cardsSection.querySelectorAll<HTMLButtonElement>('.filter-chip')].find(btn =>
          btn.textContent?.trim().startsWith(prefix),
        )!

      chip('已进入上下文').click()
      await nextTick()
      expect(cardsSection.querySelectorAll('.cards-table tbody tr')).toHaveLength(1)
      expect(cardsSection.querySelector('.cards-table tbody')?.textContent).toContain('card:c-fact-1')

      chip('L3置顶').click()
      await nextTick()
      expect(cardsSection.querySelectorAll('.cards-table tbody tr')).toHaveLength(1)
      expect(cardsSection.querySelector('.cards-table tbody')?.textContent).toContain('card:c-pin-1')

      chip('被淘汰').click()
      await nextTick()
      expect(cardsSection.querySelectorAll('.cards-table tbody tr')).toHaveLength(2)
      expect(cardsSection.querySelector('.cards-table tbody')?.textContent).toContain('Stage 3 淘汰')
      expect(cardsSection.querySelector('.cards-table tbody')?.textContent).toContain('Stage 4 淘汰')

      // Click a card row to open evidence pane
      cardsSection.querySelector<HTMLButtonElement>('.card-ref-btn')!.click()
      await nextTick()
      expect(host.querySelector('.memory-evidence')?.textContent).toContain('卡片总览')
    } finally {
      app.unmount()
    }
  })

  it('calls /api/debug/traces/memory/funnel with trace_id in getMemoryTraceFunnel', async () => {
    const fetchMock = vi.fn(async (_url: unknown) => ({ ok: true, status: 200, json: async () => ({}) }))
    vi.stubGlobal('fetch', fetchMock)
    await getMemoryTraceFunnel('trace-funnel-1')
    const url = new URL(String(fetchMock.mock.calls[0]?.[0]), 'http://localhost')
    expect(url.pathname).toBe('/api/debug/traces/memory/funnel')
    expect(url.searchParams.get('trace_id')).toBe('trace-funnel-1')
  })
})
