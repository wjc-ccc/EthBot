<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type {
  AllCardEntry,
  AllEpisodesSummary,
  EnteredContext,
  RecallFunnel,
  RecallFunnelStage,
} from '@/types/traces'
import type { TraceTab } from '@/types/traceReading'
import {
  cardInventoryEvidenceKey,
  cardOutcomeInfo,
  enteredEvidenceKey,
  formatScoreChips,
  funnelItemEvidenceKey,
  layerBadgeInfo,
  recallReasonLabel,
} from '@/utils/memoryPresentation'

const props = defineProps<{
  recallFunnel?: RecallFunnel | null
  enteredContext?: EnteredContext
  allCards?: AllCardEntry[]
  allEpisodesSummary?: AllEpisodesSummary | null
  charRatio?: number | null
  memoryChars?: number
  requestChars?: number
  selectedKey?: string
}>()

const emit = defineEmits<{
  inspect: [key: string, tab?: TraceTab, event?: Event]
}>()

type CardFilter = 'all' | 'entered_context' | 'pinned_in_l3' | 'eliminated'

const expandedStages = ref<number[]>([])
const cardFilter = ref<CardFilter>('all')
const cardSearch = ref('')

const enteredItems = computed(() => props.enteredContext || [])
const stages = computed<RecallFunnelStage[]>(() => props.recallFunnel?.stages || [])
const cards = computed<AllCardEntry[]>(() => props.allCards || [])

const showEnteredSection = computed(() => Boolean(props.recallFunnel) || enteredItems.value.length > 0)
const showFunnelSection = computed(() => stages.value.length > 0)
const showAllCardsSection = computed(() => cards.value.length > 0 || Boolean(props.allEpisodesSummary))

watch(
  () => props.recallFunnel,
  (funnel) => {
    cardFilter.value = 'all'
    cardSearch.value = ''
    if (!funnel?.stages?.length) {
      expandedStages.value = []
      return
    }
    const withElim = funnel.stages.find(stage => stage.eliminated_count > 0)?.stage_index
    const lastStage = funnel.stages[funnel.stages.length - 1]?.stage_index
    const defaults = new Set<number>()
    if (withElim != null) defaults.add(withElim)
    if (lastStage != null) defaults.add(lastStage)
    if (!defaults.size && funnel.stages[0]) defaults.add(funnel.stages[0].stage_index)
    expandedStages.value = [...defaults]
  },
  { immediate: true },
)

const enteredMetrics = computed(() => {
  const items = enteredItems.value
  const l3Count = items.filter(item => item.layer === 'L3').length
  const l2Count = items.filter(item => item.layer === 'L2').length
  const l1Count = items.filter(item => item.layer === 'L1').length
  const l0Count = items.filter(item => item.layer === 'L0').length
  const docCount = items.filter(item => item.layer === 'DOC').length
  const totalChars = items.reduce((sum, item) => sum + (item.char_count || 0), 0)
  const ratioLabel = props.charRatio != null
    ? `${(props.charRatio * 100).toFixed(1)}%`
    : totalChars > 0 ? `${totalChars.toLocaleString('en-US')} 字符` : '—'
  return {
    total: items.length,
    l3Count,
    l2Count,
    l1Count,
    l0Count,
    docCount,
    totalChars,
    ratioLabel,
  }
})

const stage1Meta = computed(() => {
  const stage1 = stages.value.find(stage => stage.stage_index === 1)
  const meta = (stage1?.metadata || {}) as Record<string, unknown>
  const terms = Array.isArray(meta.terms) ? meta.terms.filter((t): t is string => typeof t === 'string') : []
  const subjects = Array.isArray(meta.requested_subjects)
    ? meta.requested_subjects.filter((s): s is string => typeof s === 'string')
    : []
  const cues: string[] = []
  if (meta.temporal_cue) cues.push('时间线索')
  if (meta.change_cue) cues.push('变更/原因线索')
  if (meta.wants_list_or_aggregation) cues.push('列表/聚合')
  if (meta.wants_recommendation_or_ideas) cues.push('推荐/建议')
  if (meta.entity_scoped && subjects.length) cues.push(`主体限定: ${subjects.join(', ')}`)
  return {
    query: typeof meta.query === 'string' ? meta.query : (props.recallFunnel?.query || ''),
    mode: typeof meta.mode === 'string' ? meta.mode : (props.recallFunnel?.query_intent || 'fact_recall'),
    terms,
    cues,
  }
})

const cardCounts = computed(() => {
  const all = cards.value
  return {
    all: all.length,
    entered_context: all.filter(c => c.final_outcome === 'entered_context').length,
    pinned_in_l3: all.filter(c => c.final_outcome === 'pinned_in_l3').length,
    eliminated: all.filter(c => c.final_outcome === 'eliminated').length,
  }
})

const filteredCards = computed(() => {
  const q = cardSearch.value.trim().toLowerCase()
  return cards.value.filter((card) => {
    if (cardFilter.value !== 'all' && card.final_outcome !== cardFilter.value) return false
    if (!q) return true
    const haystack = [
      card.card_id,
      card.reference,
      card.kind,
      card.subject,
      card.attribute,
      card.content_preview,
      card.eliminated_reason || '',
      recallReasonLabel(card.eliminated_reason),
    ].join(' ').toLowerCase()
    return haystack.includes(q)
  })
})

function isStageExpanded(stageIndex: number): boolean {
  return expandedStages.value.includes(stageIndex)
}

function toggleStage(stageIndex: number) {
  if (isStageExpanded(stageIndex)) {
    expandedStages.value = expandedStages.value.filter(idx => idx !== stageIndex)
  } else {
    expandedStages.value = [...expandedStages.value, stageIndex]
  }
}

function expandAllStages() {
  expandedStages.value = stages.value.map(stage => stage.stage_index)
}

function collapseAllStages() {
  expandedStages.value = []
}

function barPercent(part: number, total: number): string {
  if (!total || total <= 0) return '0%'
  return `${Math.max(0, Math.min(100, (part / total) * 100)).toFixed(1)}%`
}

function stageMetaEntries(stage: RecallFunnelStage): Array<{ key: string; value: string }> {
  const meta = stage.metadata || {}
  return Object.entries(meta)
    .filter(([, val]) => val !== null && val !== undefined && val !== '' && !(Array.isArray(val) && val.length === 0))
    .slice(0, 8)
    .map(([key, val]) => ({
      key,
      value: Array.isArray(val) ? val.join(', ') : String(val),
    }))
}
</script>

<template>
  <div class="memory-funnel-root">
    <!-- 1. 最终进入上下文的记忆 & 各自得分 -->
    <section v-if="showEnteredSection" class="narrative-section funnel-section" aria-labelledby="memory-entered-context">
      <div class="section-head-row">
        <h2 id="memory-entered-context">最终进入上下文的记忆与得分</h2>
        <span class="section-count">共 {{ enteredMetrics.total }} 项</span>
      </div>
      <div class="metrics-strip">
        <div class="metric-box">
          <span class="metric-label">总进入数</span>
          <strong class="metric-val">{{ enteredMetrics.total }}</strong>
        </div>
        <div class="metric-box">
          <span class="metric-label">L3 置顶</span>
          <strong class="metric-val">{{ enteredMetrics.l3Count }}</strong>
        </div>
        <div class="metric-box">
          <span class="metric-label">L2 摘要</span>
          <strong class="metric-val">{{ enteredMetrics.l2Count > 0 ? '有' : '无' }}</strong>
        </div>
        <div class="metric-box">
          <span class="metric-label">L1 卡片</span>
          <strong class="metric-val">{{ enteredMetrics.l1Count }}</strong>
        </div>
        <div class="metric-box">
          <span class="metric-label">L0 原文</span>
          <strong class="metric-val">{{ enteredMetrics.l0Count }}</strong>
        </div>
        <div v-if="enteredMetrics.docCount > 0" class="metric-box">
          <span class="metric-label">DOC 手册</span>
          <strong class="metric-val">{{ enteredMetrics.docCount }}</strong>
        </div>
        <div class="metric-box">
          <span class="metric-label">记忆字符占比</span>
          <strong class="metric-val">{{ enteredMetrics.ratioLabel }}</strong>
        </div>
      </div>

      <p v-if="!enteredItems.length" class="empty">本轮无记忆项进入最终上下文。</p>
      <ul v-else class="entered-list">
        <li
          v-for="(item, index) in enteredItems"
          :key="enteredEvidenceKey(index, item)"
          class="entered-card"
          :class="{ 'is-selected': selectedKey === enteredEvidenceKey(index, item) }"
        >
          <button
            type="button"
            class="entered-card-trigger"
            @click="emit('inspect', enteredEvidenceKey(index, item), undefined, $event)"
          >
            <div class="entered-card-top">
              <div class="entered-badges">
                <span class="layer-badge" :class="layerBadgeInfo(item.layer).cls">{{ layerBadgeInfo(item.layer).label }}</span>
                <span class="kind-badge">{{ item.kind }}</span>
                <code class="item-ref">{{ item.reference || item.title }}</code>
              </div>
              <span class="char-badge">{{ item.char_count }} 字符</span>
            </div>
            <div v-if="item.match_reason || item.reason" class="item-reason-line">
              <span>{{ item.match_reason || recallReasonLabel(item.reason) }}</span>
              <span v-if="item.subject" class="item-subject">主体：{{ item.subject }}{{ item.attribute ? ` · ${item.attribute}` : '' }}</span>
            </div>
            <div v-if="formatScoreChips(item.scores).length" class="score-chips">
              <span v-for="chip in formatScoreChips(item.scores)" :key="chip.key" class="score-chip">
                {{ chip.label }} <strong>{{ chip.value }}</strong>
              </span>
            </div>
            <p class="item-preview">{{ item.content_preview || '（无预览文本）' }}</p>
          </button>
        </li>
      </ul>
    </section>

    <!-- 2. 记忆自动召回八阶段淘汰漏斗 -->
    <section v-if="showFunnelSection" class="narrative-section funnel-section" aria-labelledby="memory-recall-funnel">
      <div class="section-head-row">
        <h2 id="memory-recall-funnel">记忆自动召回八阶段淘汰漏斗</h2>
        <div class="funnel-controls">
          <button type="button" class="btn btn-sm" @click="expandAllStages">全部展开</button>
          <button type="button" class="btn btn-sm" @click="collapseAllStages">全部折叠</button>
        </div>
      </div>

      <div class="query-intent-banner">
        <div class="qi-row">
          <span class="qi-label">查询 Query</span>
          <span class="qi-query">{{ stage1Meta.query || '（空查询）' }}</span>
          <span class="intent-badge">意图：{{ stage1Meta.mode }}</span>
        </div>
        <div v-if="stage1Meta.terms.length || stage1Meta.cues.length" class="qi-meta-row">
          <div v-if="stage1Meta.terms.length" class="qi-group">
            <span class="qi-label">分词</span>
            <code v-for="term in stage1Meta.terms" :key="term" class="term-chip">{{ term }}</code>
          </div>
          <div v-if="stage1Meta.cues.length" class="qi-group">
            <span class="qi-label">路由线索</span>
            <span v-for="cue in stage1Meta.cues" :key="cue" class="cue-chip">{{ cue }}</span>
          </div>
        </div>
      </div>

      <ol class="funnel-stages">
        <li
          v-for="stage in stages"
          :key="stage.stage_index"
          class="funnel-stage"
          :class="{ expanded: isStageExpanded(stage.stage_index) }"
          :data-stage="stage.stage_index"
        >
          <button
            type="button"
            class="stage-header"
            :aria-expanded="isStageExpanded(stage.stage_index)"
            @click="toggleStage(stage.stage_index)"
          >
            <div class="stage-title-wrap">
              <span class="stage-index-pill">S{{ stage.stage_index }}</span>
              <span class="stage-title">{{ stage.title }}</span>
            </div>
            <div class="stage-bar-wrap" :title="`输入 ${stage.input_count}：通过 ${stage.passed_count} / 淘汰 ${stage.eliminated_count}`">
              <div class="stage-bar-pass" :style="{ width: barPercent(stage.passed_count, stage.input_count) }" />
              <div class="stage-bar-elim" :style="{ width: barPercent(stage.eliminated_count, stage.input_count) }" />
            </div>
            <div class="stage-counts">
              <span>输入 <strong>{{ stage.input_count }}</strong></span>
              <span class="arrow">→</span>
              <span class="cnt-pass">通过 <strong>{{ stage.passed_count }}</strong></span>
              <span class="sep">/</span>
              <span class="cnt-elim">淘汰 <strong>{{ stage.eliminated_count }}</strong></span>
              <span class="chevron">{{ isStageExpanded(stage.stage_index) ? '▾' : '▸' }}</span>
            </div>
          </button>

          <div v-if="isStageExpanded(stage.stage_index)" class="stage-body">
            <div v-if="stageMetaEntries(stage).length" class="stage-meta-chips">
              <span v-for="entry in stageMetaEntries(stage)" :key="entry.key" class="meta-chip">
                <code>{{ entry.key }}</code>: {{ entry.value }}
              </span>
            </div>
            <div class="stage-columns">
              <div class="stage-col stage-col-pass">
                <header class="stage-col-head">
                  <h4>本阶段通过</h4>
                  <span class="col-count pass">{{ stage.passed_count }}</span>
                </header>
                <p v-if="!stage.passed.length" class="empty">本阶段无通过项。</p>
                <ul v-else class="stage-item-list">
                  <li
                    v-for="(item, idx) in stage.passed"
                    :key="funnelItemEvidenceKey(stage.stage_index, 'passed', item, idx)"
                    class="stage-item"
                    :class="{ 'is-selected': selectedKey === funnelItemEvidenceKey(stage.stage_index, 'passed', item, idx) }"
                  >
                    <button
                      type="button"
                      class="stage-item-btn"
                      @click="emit('inspect', funnelItemEvidenceKey(stage.stage_index, 'passed', item, idx), undefined, $event)"
                    >
                      <div class="stage-item-top">
                        <div class="entered-badges">
                          <span class="layer-badge" :class="layerBadgeInfo(item.layer).cls">{{ item.layer }}</span>
                          <code class="item-ref">{{ item.reference }}</code>
                        </div>
                        <span class="reason-pill pass" :title="item.reason">{{ recallReasonLabel(item.reason) }}</span>
                      </div>
                      <div v-if="formatScoreChips(item.scores).length" class="score-chips compact">
                        <span v-for="chip in formatScoreChips(item.scores)" :key="chip.key" class="score-chip">
                          {{ chip.label }} <strong>{{ chip.value }}</strong>
                        </span>
                      </div>
                      <p class="item-preview">{{ item.content_preview }}</p>
                    </button>
                  </li>
                </ul>
              </div>

              <div class="stage-col stage-col-elim">
                <header class="stage-col-head">
                  <h4>本阶段淘汰</h4>
                  <span class="col-count elim">{{ stage.eliminated_count }}</span>
                </header>
                <p v-if="!stage.eliminated.length" class="empty">本阶段无淘汰项。</p>
                <ul v-else class="stage-item-list">
                  <li
                    v-for="(item, idx) in stage.eliminated"
                    :key="funnelItemEvidenceKey(stage.stage_index, 'eliminated', item, idx)"
                    class="stage-item"
                    :class="{ 'is-selected': selectedKey === funnelItemEvidenceKey(stage.stage_index, 'eliminated', item, idx) }"
                  >
                    <button
                      type="button"
                      class="stage-item-btn"
                      @click="emit('inspect', funnelItemEvidenceKey(stage.stage_index, 'eliminated', item, idx), undefined, $event)"
                    >
                      <div class="stage-item-top">
                        <div class="entered-badges">
                          <span class="layer-badge" :class="layerBadgeInfo(item.layer).cls">{{ item.layer }}</span>
                          <code class="item-ref">{{ item.reference }}</code>
                        </div>
                        <span class="reason-pill elim" :title="item.reason">{{ recallReasonLabel(item.reason) }}</span>
                      </div>
                      <div class="elim-code-hint">原因码：<code>{{ item.reason }}</code></div>
                      <div v-if="formatScoreChips(item.scores).length" class="score-chips compact">
                        <span v-for="chip in formatScoreChips(item.scores)" :key="chip.key" class="score-chip">
                          {{ chip.label }} <strong>{{ chip.value }}</strong>
                        </span>
                      </div>
                      <p class="item-preview">{{ item.content_preview }}</p>
                    </button>
                  </li>
                </ul>
              </div>
            </div>
            <p v-if="stage.eliminated_count > 0 && stage.stage_index < 8" class="monotonic-note">
              单调淘汰约束：本阶段淘汰的 {{ stage.eliminated_count }} 项不会再进入后续 Stage {{ stage.stage_index + 1 }}–8。
            </p>
          </div>
        </li>
      </ol>
    </section>

    <!-- 3. 全部卡片总览 -->
    <section v-if="showAllCardsSection" class="narrative-section funnel-section" aria-labelledby="memory-all-cards">
      <div class="section-head-row">
        <h2 id="memory-all-cards">全部卡片总览</h2>
        <span class="section-count">共 {{ cardCounts.all }} 张卡片</span>
      </div>

      <div v-if="allEpisodesSummary" class="episodes-summary-strip">
        <strong>L0 历史原文池</strong>
        <span>总计 {{ allEpisodesSummary.total_in_scope }}</span>
        <span>排除当前会话 {{ allEpisodesSummary.current_session_excluded }}</span>
        <span>合格 {{ allEpisodesSummary.eligible_count }}</span>
        <span>BM25 命中 {{ allEpisodesSummary.bm25_matched_count }}</span>
        <span>向量命中 {{ allEpisodesSummary.vector_matched_count }}</span>
        <span class="cnt-pass">入选 {{ allEpisodesSummary.selected_count }}</span>
        <span>预算截断 {{ allEpisodesSummary.char_budget_excluded_count }}</span>
        <span>字符 {{ allEpisodesSummary.used_chars }} / {{ allEpisodesSummary.max_chars }}</span>
      </div>

      <div v-if="cards.length" class="cards-toolbar">
        <div class="filter-chips" role="group" aria-label="按卡片去向筛选">
          <button type="button" class="filter-chip" :class="{ active: cardFilter === 'all' }" @click="cardFilter = 'all'">
            全部 ({{ cardCounts.all }})
          </button>
          <button type="button" class="filter-chip" :class="{ active: cardFilter === 'entered_context' }" @click="cardFilter = 'entered_context'">
            已进入上下文 ({{ cardCounts.entered_context }})
          </button>
          <button type="button" class="filter-chip" :class="{ active: cardFilter === 'pinned_in_l3' }" @click="cardFilter = 'pinned_in_l3'">
            L3置顶 ({{ cardCounts.pinned_in_l3 }})
          </button>
          <button type="button" class="filter-chip" :class="{ active: cardFilter === 'eliminated' }" @click="cardFilter = 'eliminated'">
            被淘汰 ({{ cardCounts.eliminated }})
          </button>
        </div>
        <input
          v-model="cardSearch"
          type="search"
          class="card-search-input"
          placeholder="搜索卡片 ID / 主体 / 原因 / 内容…"
          aria-label="搜索全部卡片"
        />
      </div>

      <p v-if="!cards.length" class="empty">当前用户作用域暂无 L1 记忆卡片。</p>
      <p v-else-if="!filteredCards.length" class="empty">当前筛选条件下没有匹配的卡片。</p>
      <div v-else class="cards-table-wrap">
        <table class="cards-table">
          <thead>
            <tr>
              <th>卡片 / 引用</th>
              <th>类型 / 主体 / 状态</th>
              <th>最终去向</th>
              <th>淘汰原因</th>
              <th>各阶段得分</th>
              <th>内容预览</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="card in filteredCards"
              :key="card.card_id"
              :class="{ 'is-selected': selectedKey === cardInventoryEvidenceKey(card) }"
            >
              <td class="col-ref">
                <button
                  type="button"
                  class="text-action card-ref-btn"
                  @click="emit('inspect', cardInventoryEvidenceKey(card), undefined, $event)"
                >
                  <code>{{ card.reference || card.card_id }}</code>
                </button>
                <div class="sub-meta">v{{ card.revision }}</div>
              </td>
              <td class="col-meta">
                <div><span class="kind-badge">{{ card.kind }}</span></div>
                <div v-if="card.subject || card.attribute" class="sub-meta">{{ card.subject }}{{ card.attribute ? ` · ${card.attribute}` : '' }}</div>
                <div class="sub-meta">状态：{{ card.status }}</div>
              </td>
              <td class="col-outcome">
                <span class="outcome-pill" :class="cardOutcomeInfo(card).cls">{{ cardOutcomeInfo(card).label }}</span>
              </td>
              <td class="col-reason">
                <template v-if="card.eliminated_reason">
                  <div>{{ recallReasonLabel(card.eliminated_reason) }}</div>
                  <code class="reason-code">{{ card.eliminated_reason }}</code>
                </template>
                <span v-else class="muted">—</span>
              </td>
              <td class="col-scores">
                <div v-if="formatScoreChips(card.scores).length" class="score-chips compact">
                  <span v-for="chip in formatScoreChips(card.scores)" :key="chip.key" class="score-chip">
                    {{ chip.label }} <strong>{{ chip.value }}</strong>
                  </span>
                </div>
                <span v-else class="muted">—</span>
              </td>
              <td class="col-preview">
                <p class="table-preview">{{ card.content_preview }}</p>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>
</template>

<style scoped>
.memory-funnel-root { display: flex; flex-direction: column; gap: 24px; margin-bottom: 24px; }
.funnel-section { margin-top: 0; }
.section-head-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding-bottom: 8px; margin-bottom: 12px; border-bottom: 1px solid var(--border); }
.section-head-row h2 { font-size: 17px; font-weight: 600; margin: 0; }
.section-count { font-size: 12px; color: var(--text-dim); font-family: var(--mono); }
.funnel-controls { display: flex; gap: 6px; }
.empty { font-size: 12px; color: var(--text-dim); margin: 8px 0; }
.muted { color: var(--text-dim); font-size: 12px; }

/* Metrics strip */
.metrics-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(105px, 1fr)); gap: 8px; margin-bottom: 12px; }
.metric-box { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; display: flex; flex-direction: column; gap: 2px; }
.metric-label { font-size: 11px; color: var(--text-dim); }
.metric-val { font-size: 14px; font-weight: 600; font-family: var(--mono); color: var(--text); }

/* Entered context cards */
.entered-list { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 8px; }
.entered-card { border: 1px solid var(--border); border-radius: 10px; background: var(--panel); transition: border-color .15s; }
.entered-card:hover { border-color: #bfdbfe; }
.entered-card.is-selected { background: var(--primary-soft); border-color: var(--primary); }
.entered-card-trigger { width: 100%; border: 0; background: transparent; padding: 10px 12px; text-align: left; cursor: pointer; font: inherit; color: inherit; display: flex; flex-direction: column; gap: 6px; }
.entered-card-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; }
.entered-badges { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; min-width: 0; }
.item-ref { font: 11.5px var(--mono); color: var(--text); font-weight: 600; overflow-wrap: anywhere; }
.char-badge { font: 11px var(--mono); color: var(--text-dim); flex: none; }
.item-reason-line { display: flex; flex-wrap: wrap; gap: 8px 14px; font-size: 11.5px; color: var(--text-dim); }
.item-subject { color: var(--text); }
.item-preview { font-size: 12.5px; line-height: 1.65; color: var(--text); margin: 0; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; overflow-wrap: anywhere; }

/* Badges & score chips */
.layer-badge { display: inline-flex; align-items: center; padding: 1px 7px; border-radius: 999px; font-size: 10.5px; font-weight: 600; border: 1px solid transparent; flex: none; }
.layer-l3 { background: #f5f3ff; color: #6d28d9; border-color: #ddd6fe; }
.layer-l2 { background: #ecfeff; color: #0e7490; border-color: #a5f3fc; }
.layer-l1 { background: #eff6ff; color: #1d4ed8; border-color: #bfdbfe; }
.layer-l0 { background: #fffbeb; color: #b45309; border-color: #fde68a; }
.layer-doc { background: var(--bg); color: var(--text-dim); border-color: var(--border); }
.kind-badge { display: inline-flex; align-items: center; padding: 1px 6px; border-radius: 4px; font: 10.5px var(--mono); background: var(--bg); color: var(--text-dim); border: 1px solid var(--border); }
.score-chips { display: flex; flex-wrap: wrap; gap: 5px; }
.score-chip { display: inline-flex; align-items: center; gap: 4px; font-size: 11px; color: var(--text-dim); background: var(--bg); border: 1px solid var(--border); border-radius: 5px; padding: 1px 6px; }
.score-chip strong { font-family: var(--mono); font-weight: 600; color: var(--text); }
.score-chips.compact .score-chip { font-size: 10.5px; padding: 1px 5px; }

/* Query intent banner */
.query-intent-banner { background: var(--bg); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; margin-bottom: 12px; display: flex; flex-direction: column; gap: 8px; }
.qi-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.qi-label { font-size: 11px; color: var(--text-dim); flex: none; }
.qi-query { font-size: 13px; font-weight: 500; color: var(--text); overflow-wrap: anywhere; }
.intent-badge { margin-left: auto; font: 11px var(--mono); background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; border-radius: 999px; padding: 2px 9px; font-weight: 600; }
.qi-meta-row { display: flex; flex-wrap: wrap; gap: 8px 18px; align-items: center; }
.qi-group { display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }
.term-chip { font: 11px var(--mono); background: var(--panel); border: 1px solid var(--border); border-radius: 4px; padding: 1px 6px; color: var(--text); }
.cue-chip { font-size: 11px; background: #fffbeb; color: #b45309; border: 1px solid #fde68a; border-radius: 999px; padding: 1px 8px; }

/* 8-Stage Funnel */
.funnel-stages { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 8px; }
.funnel-stage { border: 1px solid var(--border); border-radius: 10px; background: var(--panel); overflow: hidden; }
.funnel-stage.expanded { border-color: #cbd5e1; }
.stage-header { width: 100%; border: 0; background: var(--bg); padding: 9px 12px; display: grid; grid-template-columns: minmax(210px, 1.4fr) minmax(90px, 0.9fr) auto; align-items: center; gap: 12px; cursor: pointer; text-align: left; font: inherit; color: inherit; }
.stage-header:hover { background: #eef2f7; }
.stage-title-wrap { display: flex; align-items: center; gap: 8px; min-width: 0; }
.stage-index-pill { font: 11px var(--mono); font-weight: 700; color: var(--primary); background: var(--primary-soft); border: 1px solid #bfdbfe; border-radius: 5px; padding: 1px 6px; flex: none; }
.stage-title { font-size: 13px; font-weight: 600; color: var(--text); overflow-wrap: anywhere; }
.stage-bar-wrap { height: 9px; background: #e5e7eb; border-radius: 999px; overflow: hidden; display: flex; }
.stage-bar-pass { background: var(--green); height: 100%; transition: width .2s; }
.stage-bar-elim { background: var(--red); height: 100%; transition: width .2s; }
.stage-counts { display: flex; align-items: center; gap: 4px; font-size: 11.5px; font-family: var(--mono); white-space: nowrap; color: var(--text-dim); }
.stage-counts strong { color: var(--text); }
.cnt-pass, .cnt-pass strong { color: var(--green); }
.cnt-elim, .cnt-elim strong { color: var(--red); }
.arrow, .sep, .chevron { color: var(--text-dim); }
.chevron { margin-left: 4px; }

.stage-body { padding: 12px; border-top: 1px solid var(--border); display: flex; flex-direction: column; gap: 10px; }
.stage-meta-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.meta-chip { font-size: 11px; color: var(--text-dim); background: var(--bg); border: 1px solid var(--border); border-radius: 5px; padding: 2px 7px; }
.meta-chip code { font-family: var(--mono); color: var(--text); }
.stage-columns { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
.stage-col { border: 1px solid var(--border); border-radius: 8px; padding: 10px; background: var(--bg); min-width: 0; }
.stage-col-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; }
.stage-col-head h4 { font-size: 12px; font-weight: 600; margin: 0; }
.stage-col-pass .stage-col-head h4 { color: var(--green); }
.stage-col-elim .stage-col-head h4 { color: var(--red); }
.col-count { font: 11px var(--mono); font-weight: 700; padding: 1px 7px; border-radius: 999px; }
.col-count.pass { background: #ecfdf3; color: #15803d; border: 1px solid #bbf7d0; }
.col-count.elim { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }
.stage-item-list { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 6px; }
.stage-item { border: 1px solid var(--border); border-radius: 7px; background: var(--panel); }
.stage-item.is-selected { background: var(--primary-soft); border-color: var(--primary); }
.stage-item-btn { width: 100%; border: 0; background: transparent; padding: 8px 9px; text-align: left; cursor: pointer; font: inherit; color: inherit; display: flex; flex-direction: column; gap: 5px; }
.stage-item-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 6px; }
.reason-pill { font-size: 10.5px; font-weight: 600; padding: 1px 7px; border-radius: 999px; border: 1px solid transparent; }
.reason-pill.pass { background: #ecfdf3; color: #15803d; border-color: #bbf7d0; }
.reason-pill.elim { background: #fef2f2; color: #b91c1c; border-color: #fecaca; }
.elim-code-hint { font-size: 10.5px; color: var(--text-dim); }
.elim-code-hint code { font-family: var(--mono); }
.monotonic-note { font-size: 11px; color: var(--text-dim); margin: 0; }

/* All cards inventory */
.episodes-summary-strip { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; padding: 8px 12px; background: var(--bg); border: 1px solid var(--border); border-radius: 8px; font-size: 11.5px; color: var(--text-dim); margin-bottom: 10px; }
.episodes-summary-strip strong { color: var(--text); }
.cards-toolbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 10px; }
.filter-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.filter-chip { border: 1px solid var(--border); background: var(--panel); color: var(--text-dim); border-radius: 999px; padding: 4px 11px; font-size: 12px; cursor: pointer; transition: all .15s; }
.filter-chip:hover { border-color: var(--primary); color: var(--primary); }
.filter-chip.active { background: var(--primary-soft); border-color: var(--primary); color: var(--primary); font-weight: 600; }
.card-search-input { border: 1px solid var(--border); border-radius: 8px; padding: 5px 10px; font-size: 12px; min-width: 210px; background: var(--panel); color: var(--text); outline: none; }
.card-search-input:focus { border-color: var(--primary); }
.cards-table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 8px; }
.cards-table { width: 100%; border-collapse: collapse; font-size: 12px; }
.cards-table th, .cards-table td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
.cards-table th { background: var(--bg); font-size: 11px; font-weight: 600; color: var(--text-dim); white-space: nowrap; }
.cards-table tbody tr:last-child td { border-bottom: 0; }
.cards-table tbody tr.is-selected { background: var(--primary-soft); }
.card-ref-btn { border: 0; background: transparent; padding: 0; color: var(--primary); cursor: pointer; font: inherit; text-align: left; }
.card-ref-btn:hover { text-decoration: underline; }
.card-ref-btn code { font: 11.5px var(--mono); }
.sub-meta { font-size: 11px; color: var(--text-dim); margin-top: 2px; }
.outcome-pill { display: inline-flex; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; white-space: nowrap; border: 1px solid transparent; }
.outcome-entered { background: #ecfdf3; color: #15803d; border-color: #bbf7d0; }
.outcome-pinned { background: #f5f3ff; color: #6d28d9; border-color: #ddd6fe; }
.outcome-eliminated { background: #fef2f2; color: #b91c1c; border-color: #fecaca; }
.reason-code { font: 10.5px var(--mono); color: var(--text-dim); display: block; margin-top: 2px; }
.table-preview { margin: 0; font-size: 12px; line-height: 1.55; max-width: 280px; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; overflow-wrap: anywhere; }

@media (max-width: 780px) {
  .stage-header { grid-template-columns: minmax(0, 1fr); gap: 6px; }
  .stage-columns { grid-template-columns: minmax(0, 1fr); }
}
</style>
