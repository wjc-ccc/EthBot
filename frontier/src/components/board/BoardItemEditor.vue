<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { RouterLink } from 'vue-router'
import { listActiveSessions } from '@/api/board'
import MemoryMarkdown from '@/components/MemoryMarkdown.vue'
import config from '@/config'
import { useLoopStore } from '@/stores/loop'
import {
  BOARD_KINDS,
  BOARD_PRIORITIES,
  BOARD_STATUSES,
  SUGGESTED_BOARD_TAGS,
  type BoardItem,
  type BoardItemCreateInput,
  type BoardItemKind,
  type BoardItemPatchInput,
  type BoardItemPriority,
  type BoardItemStatus,
} from '@/types/board'

const props = defineProps<{
  item: BoardItem | null
  creating: boolean
  saving: boolean
  locked?: boolean
  onCreate: (payload: BoardItemCreateInput) => Promise<BoardItem | null>
  onUpdate: (id: string, patch: BoardItemPatchInput) => Promise<BoardItem | null>
  onDelete: (id: string) => Promise<boolean>
}>()

const emit = defineEmits<{
  (e: 'cancel-create'): void
}>()

interface DraftState {
  title: string
  kind: BoardItemKind
  status: BoardItemStatus
  priority: BoardItemPriority
  problem: string
  solution: string
  evaluation: string
  tagsText: string
  session_id: string
  turn_id: string
}

const DRAFT_KEYS: Array<keyof DraftState> = [
  'title',
  'kind',
  'status',
  'priority',
  'problem',
  'solution',
  'evaluation',
  'tagsText',
  'session_id',
  'turn_id',
]

const loop = useLoopStore()

const mode = ref<'edit' | 'preview'>('edit')
const confirmDelete = ref(false)
const contextNotice = ref('')
const loadingContext = ref(false)
const validationError = ref('')
const submitting = ref(false)

function parseTags(raw: string): string[] {
  const seen = new Set<string>()
  const result: string[] = []
  for (const part of raw.split(/[,，]/)) {
    const cleaned = part.trim()
    if (!cleaned || seen.has(cleaned)) continue
    seen.add(cleaned)
    result.push(cleaned)
  }
  return result
}

function emptyDraft(): DraftState {
  return {
    title: '',
    kind: 'badcase',
    status: 'todo',
    priority: 'medium',
    problem: '',
    solution: '',
    evaluation: '',
    tagsText: '',
    session_id: '',
    turn_id: '',
  }
}

function fromItem(item: BoardItem): DraftState {
  return {
    title: item.title,
    kind: item.kind,
    status: item.status,
    priority: item.priority,
    problem: item.problem,
    solution: item.solution,
    evaluation: item.evaluation,
    tagsText: item.tags.join(', '),
    session_id: item.session_id,
    turn_id: item.turn_id,
  }
}

function sameField(key: keyof DraftState, a: DraftState, b: DraftState): boolean {
  if (key === 'title' || key === 'session_id' || key === 'turn_id') {
    return a[key].trim() === b[key].trim()
  }
  if (key === 'tagsText') {
    return parseTags(a.tagsText).join('\0') === parseTags(b.tagsText).join('\0')
  }
  return a[key] === b[key]
}

function buildDiffPatch(current: DraftState, base: DraftState): BoardItemPatchInput {
  const patch: BoardItemPatchInput = {}
  if (!sameField('title', current, base)) patch.title = current.title.trim()
  if (!sameField('kind', current, base)) patch.kind = current.kind
  if (!sameField('status', current, base)) patch.status = current.status
  if (!sameField('priority', current, base)) patch.priority = current.priority
  if (!sameField('problem', current, base)) patch.problem = current.problem
  if (!sameField('solution', current, base)) patch.solution = current.solution
  if (!sameField('evaluation', current, base)) patch.evaluation = current.evaluation
  if (!sameField('tagsText', current, base)) patch.tags = parseTags(current.tagsText)
  if (!sameField('session_id', current, base)) patch.session_id = current.session_id.trim()
  if (!sameField('turn_id', current, base)) patch.turn_id = current.turn_id.trim()
  return patch
}

const draft = ref<DraftState>(emptyDraft())
const baseline = ref<DraftState>(emptyDraft())
let lastItemId: string | null = null
let draftEpoch = 0
let contextRequestId = 0
let inFlightSaveId: string | null = null
let inFlightCreate: { epoch: number; snapshot: DraftState; item: BoardItem | null } | null = null

function resetDraft(next: DraftState, itemId: string | null, resetMode = false) {
  draftEpoch += 1
  loadingContext.value = false
  confirmDelete.value = false
  contextNotice.value = ''
  validationError.value = ''
  draft.value = { ...next }
  baseline.value = { ...next }
  lastItemId = itemId
  if (resetMode) mode.value = 'edit'
}

/**
 * 逐字段合并服务端最新状态到当前草稿：
 * - 自身提交响应（带 submittedSnapshot）：保留用户在途新输入，已提交未再修改的字段对齐服务端；
 * - 外部刷新/快捷改状态（无 snapshot）：仅同步用户尚未改动的字段，不覆盖正在编辑的内容。
 */
function rebaseDraft(serverItem: BoardItem, submittedSnapshot?: DraftState) {
  const nextBase = fromItem(serverItem)
  const compareRef = submittedSnapshot || baseline.value
  const merged: DraftState = { ...draft.value }
  for (const key of DRAFT_KEYS) {
    if (sameField(key, draft.value, compareRef)) {
      ;(merged as Record<keyof DraftState, string>)[key] = nextBase[key]
    }
  }
  draft.value = merged
  baseline.value = { ...nextBase }
}

const isDirty = computed(() =>
  DRAFT_KEYS.some((key) => !sameField(key, draft.value, baseline.value)),
)

const isBusy = computed(() => submitting.value || props.saving)
const fieldsDisabled = computed(() => isBusy.value || (!props.creating && Boolean(props.locked)))

watch(
  () => props.creating,
  (now, prev) => {
    if (now) {
      inFlightCreate = null
      resetDraft(emptyDraft(), null, true)
      return
    }
    if (prev) {
      if (inFlightCreate && props.item) {
        const snapshot = inFlightCreate.snapshot
        const targetItem = inFlightCreate.item && inFlightCreate.item.id === props.item.id
          ? inFlightCreate.item
          : props.item
        inFlightCreate = null
        lastItemId = targetItem.id
        rebaseDraft(targetItem, snapshot)
        return
      }
      inFlightCreate = null
      if (props.item) {
        resetDraft(fromItem(props.item), props.item.id)
      } else {
        resetDraft(emptyDraft(), null)
      }
    }
  },
  { immediate: true },
)

watch(
  () => [props.item?.id ?? null, props.item?.updated_at ?? 0] as const,
  ([nextId]) => {
    // 新建草稿完全独立于列表刷新，避免刷新清空正在录入的新记录
    if (props.creating) return
    if (!props.item) {
      if (lastItemId !== null) resetDraft(emptyDraft(), null)
      return
    }
    if (nextId !== lastItemId) {
      resetDraft(fromItem(props.item), props.item.id)
      return
    }
    // 当前正在保存该条目时，交由 submit() 拿到响应后按快照精准 rebase
    if (inFlightSaveId === nextId) return
    rebaseDraft(props.item)
  },
  { immediate: true },
)

const parsedTags = computed(() => parseTags(draft.value.tagsText))

const observeTraceLink = computed(() => {
  const turnId = draft.value.turn_id.trim()
  const sessionId = draft.value.session_id.trim()
  if (!turnId && !sessionId) return null
  const query: Record<string, string> = { source: 'trace:memory' }
  if (turnId) query.turn_id = turnId
  if (sessionId) query.session_id = sessionId
  return { path: '/observe/trace', query }
})

function toggleSuggestedTag(tag: string) {
  const tags = parsedTags.value
  const next = tags.includes(tag) ? tags.filter((item) => item !== tag) : [...tags, tag]
  draft.value.tagsText = next.join(', ')
}

async function fillCurrentContext() {
  const epoch = draftEpoch
  const reqId = ++contextRequestId
  const prevSession = draft.value.session_id
  const prevTurn = draft.value.turn_id
  loadingContext.value = true
  contextNotice.value = ''
  try {
    let sessionId = loop.latestSessionId || ''
    let turnId = loop.latestTurnId || ''

    if (!sessionId) {
      const result = await listActiveSessions()
      if (reqId !== contextRequestId || epoch !== draftEpoch) return
      if (draft.value.session_id !== prevSession || draft.value.turn_id !== prevTurn) return
      // 若在查询 /api/sessions 途中已收到更新的同键 SSE 上下文，优先采用最新实时上下文
      if (loop.latestSessionId) {
        sessionId = loop.latestSessionId
        turnId = loop.latestTurnId || ''
      } else if (result.ok && result.data?.sessions?.length) {
        const expectedKey = config.userId
          ? `agent:main:frontier:dm:${config.chatId}:user:${config.userId}`
          : `agent:main:frontier:dm:${config.chatId}`
        const matched = result.data.sessions.find(
          (item) => item.session_key === expectedKey,
        )
        sessionId = matched?.session_id || ''
      }
    }

    if (reqId !== contextRequestId || epoch !== draftEpoch) return
    if (draft.value.session_id !== prevSession || draft.value.turn_id !== prevTurn) return
    if (!sessionId) {
      contextNotice.value = '暂未捕获到当前 Web 活跃会话，可先在「对话」页发送一条消息'
      return
    }
    const sessionChanged = draft.value.session_id.trim() !== sessionId
    draft.value.session_id = sessionId
    if (turnId) {
      draft.value.turn_id = turnId
    } else if (sessionChanged) {
      draft.value.turn_id = ''
    }
    contextNotice.value = turnId
      ? '已带入当前会话与最新轮次 ID'
      : '已带入当前活跃会话 ID（该会话尚无轮次记录）'
  } finally {
    if (reqId === contextRequestId && epoch === draftEpoch) {
      loadingContext.value = false
    }
  }
}

async function submit() {
  if (fieldsDisabled.value) return
  validationError.value = ''
  const title = draft.value.title.trim()
  if (!title) {
    validationError.value = '请填写标题'
    return
  }

  if (props.creating) {
    const createEpoch = draftEpoch
    const snapshot: DraftState = { ...draft.value }
    inFlightCreate = { epoch: createEpoch, snapshot, item: null }
    submitting.value = true
    try {
      const created = await props.onCreate({
        title,
        kind: draft.value.kind,
        status: draft.value.status,
        priority: draft.value.priority,
        problem: draft.value.problem,
        solution: draft.value.solution,
        evaluation: draft.value.evaluation,
        tags: parseTags(draft.value.tagsText),
        session_id: draft.value.session_id.trim(),
        turn_id: draft.value.turn_id.trim(),
      })
      if (created && inFlightCreate && inFlightCreate.epoch === createEpoch) {
        inFlightCreate.item = created
        if (!props.creating) {
          const snap = inFlightCreate.snapshot
          inFlightCreate = null
          lastItemId = created.id
          rebaseDraft(created, snap)
        }
      } else if (!created) {
        inFlightCreate = null
      }
    } catch (err) {
      inFlightCreate = null
      throw err
    } finally {
      submitting.value = false
    }
    return
  }

  if (!props.item) return
  const patch = buildDiffPatch(draft.value, baseline.value)
  if (!Object.keys(patch).length) return

  const targetId = props.item.id
  const submitEpoch = draftEpoch
  const snapshot: DraftState = { ...draft.value }
  submitting.value = true
  inFlightSaveId = targetId
  try {
    const updated = await props.onUpdate(targetId, patch)
    if (
      updated &&
      !props.creating &&
      draftEpoch === submitEpoch &&
      lastItemId === targetId
    ) {
      rebaseDraft(updated, snapshot)
    }
  } finally {
    inFlightSaveId = null
    submitting.value = false
  }
}

async function confirmAndDelete() {
  if (isBusy.value || !props.item) return
  submitting.value = true
  try {
    await props.onDelete(props.item.id)
  } finally {
    submitting.value = false
  }
}

function formatTime(ms: number | null | undefined): string {
  if (!ms) return '—'
  const date = new Date(ms)
  if (Number.isNaN(date.getTime())) return '—'
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`
}

defineExpose({
  isDirty: () => isDirty.value,
})
</script>

<template>
  <section
    class="editor-panel"
    @keydown.ctrl.s.prevent="submit"
    @keydown.meta.s.prevent="submit"
  >
    <div v-if="!creating && !item" class="editor-empty">
      <p class="empty-title">选择左侧一条记录查看或编辑</p>
      <p class="empty-sub">也可以在上方「随手记一行」快速新增 Badcase 或想法。</p>
    </div>

    <template v-else>
      <header class="editor-header">
        <fieldset class="editor-meta-fieldset" :disabled="fieldsDisabled">
          <div class="editor-meta-controls">
            <div class="seg-group" role="group" aria-label="记录类型">
              <button
                v-for="k in BOARD_KINDS"
                :key="k.value"
                type="button"
                class="seg-btn"
                :class="{ active: draft.kind === k.value, badcase: k.value === 'badcase' }"
                @click="draft.kind = k.value"
              >
                {{ k.label }}
              </button>
            </div>

            <label class="inline-select">
              <span>状态</span>
              <select v-model="draft.status">
                <option v-for="s in BOARD_STATUSES" :key="s.value" :value="s.value">
                  {{ s.label }}
                </option>
              </select>
            </label>

            <label class="inline-select">
              <span>优先级</span>
              <select v-model="draft.priority">
                <option v-for="p in BOARD_PRIORITIES" :key="p.value" :value="p.value">
                  {{ p.label }}
                </option>
              </select>
            </label>
          </div>
        </fieldset>

        <div class="editor-actions">
          <div class="seg-group" role="group" aria-label="查看模式">
            <button
              type="button"
              class="seg-btn"
              :class="{ active: mode === 'edit' }"
              @click="mode = 'edit'"
            >
              编辑
            </button>
            <button
              type="button"
              class="seg-btn"
              :class="{ active: mode === 'preview' }"
              @click="mode = 'preview'"
            >
              Markdown 预览
            </button>
          </div>
        </div>
      </header>

      <div class="editor-body">
        <p v-if="validationError" class="editor-error" role="alert">{{ validationError }}</p>

        <fieldset class="editor-body-fieldset" :disabled="fieldsDisabled">
        <div class="field-block">
          <label class="field-label" for="board-title">标题</label>
          <input
            id="board-title"
            v-model="draft.title"
            class="title-input"
            type="text"
            maxlength="200"
            placeholder="一句话概括 Badcase 现象或优化想法"
          />
        </div>

        <div class="field-block">
          <label class="field-label" for="board-tags">标签（逗号分隔）</label>
          <input
            id="board-tags"
            v-model="draft.tagsText"
            class="text-input"
            type="text"
            placeholder="例如：memory, action, prompt"
          />
          <div class="tag-suggestions">
            <button
              v-for="tag in SUGGESTED_BOARD_TAGS"
              :key="tag"
              type="button"
              class="tag-chip"
              :class="{ active: parsedTags.includes(tag) }"
              @click="toggleSuggestedTag(tag)"
            >
              #{{ tag }}
            </button>
          </div>
        </div>

        <div class="field-block context-block">
          <div class="context-head">
            <span class="field-label">关联会话 / 轮次上下文</span>
            <div class="context-tools">
              <button
                type="button"
                class="btn btn-sm"
                :disabled="loadingContext"
                @click="fillCurrentContext"
              >
                {{ loadingContext ? '获取中…' : '带入当前会话/轮次' }}
              </button>
              <RouterLink
                v-if="observeTraceLink"
                class="btn btn-sm trace-link"
                :to="observeTraceLink"
              >
                去模块观察查看 Trace
              </RouterLink>
            </div>
          </div>
          <div class="context-inputs">
            <label class="ctx-field">
              <span>session_id</span>
              <input
                v-model="draft.session_id"
                class="mono-input"
                type="text"
                maxlength="128"
                placeholder="可选"
              />
            </label>
            <label class="ctx-field">
              <span>turn_id</span>
              <input
                v-model="draft.turn_id"
                class="mono-input"
                type="text"
                maxlength="128"
                placeholder="可选"
              />
            </label>
          </div>
          <p v-if="contextNotice" class="context-notice">{{ contextNotice }}</p>
        </div>

        <template v-if="mode === 'edit'">
          <div class="field-block">
            <label class="field-label" for="board-problem">
              {{ draft.kind === 'badcase' ? 'Badcase 现象与复现步骤' : '想法与背景说明' }}
              <small>支持 Markdown</small>
            </label>
            <textarea
              id="board-problem"
              v-model="draft.problem"
              rows="5"
              :placeholder="
                draft.kind === 'badcase'
                  ? '记录用户输入、EthBot 实际错误表现、期望表现及触发条件…'
                  : '记录关于 EthBot 架构、提示词、工具或交互的想法…'
              "
            />
          </div>

          <div class="field-block">
            <label class="field-label" for="board-solution">
              给出的解决方案
              <small>支持 Markdown</small>
            </label>
            <textarea
              id="board-solution"
              v-model="draft.solution"
              rows="5"
              placeholder="记录根因定位、修复方案、关键改动点或备选权衡…"
            />
          </div>

          <div class="field-block">
            <label class="field-label" for="board-eval">
              后续测评方式
              <small>支持 Markdown</small>
            </label>
            <textarea
              id="board-eval"
              v-model="draft.evaluation"
              rows="4"
              placeholder="记录回归用例、评判标准、自动化测试或后续观察指标…"
            />
          </div>
        </template>

        <div v-else class="preview-sections">
          <article class="preview-card">
            <h3>{{ draft.kind === 'badcase' ? 'Badcase 现象与复现步骤' : '想法与背景说明' }}</h3>
            <MemoryMarkdown v-if="draft.problem.trim()" :content="draft.problem" />
            <p v-else class="preview-empty">尚未填写</p>
          </article>

          <article class="preview-card">
            <h3>给出的解决方案</h3>
            <MemoryMarkdown v-if="draft.solution.trim()" :content="draft.solution" />
            <p v-else class="preview-empty">尚未填写</p>
          </article>

          <article class="preview-card">
            <h3>后续测评方式</h3>
            <MemoryMarkdown v-if="draft.evaluation.trim()" :content="draft.evaluation" />
            <p v-else class="preview-empty">尚未填写</p>
          </article>
        </div>
        </fieldset>
      </div>

      <footer class="editor-footer">
        <div class="footer-meta">
          <span v-if="isDirty" class="dirty-dot">未保存修改（Ctrl+S 保存）</span>
          <template v-else-if="item && !creating">
            <span>创建 {{ formatTime(item.created_at) }}</span>
            <span>更新 {{ formatTime(item.updated_at) }}</span>
            <span v-if="item.completed_at">完成 {{ formatTime(item.completed_at) }}</span>
          </template>
          <span v-else>新建记录</span>
        </div>

        <div class="footer-buttons">
          <template v-if="creating">
            <button type="button" class="btn" :disabled="isBusy" @click="emit('cancel-create')">
              取消
            </button>
            <button type="button" class="btn btn-primary" :disabled="isBusy" @click="submit">
              {{ isBusy ? '保存中…' : '创建记录' }}
            </button>
          </template>

          <template v-else-if="item">
            <template v-if="confirmDelete">
              <button
                type="button"
                class="btn btn-danger"
                :disabled="isBusy"
                @click="confirmAndDelete"
              >
                确认删除
              </button>
              <button type="button" class="btn" :disabled="isBusy" @click="confirmDelete = false">
                取消
              </button>
            </template>
            <button
              v-else
              type="button"
              class="btn btn-danger-ghost"
              :disabled="isBusy"
              @click="confirmDelete = true"
            >
              删除
            </button>

            <button
              type="button"
              class="btn btn-primary"
              :disabled="fieldsDisabled || !isDirty"
              @click="submit"
            >
              {{ isBusy ? '保存中…' : '保存修改' }}
            </button>
          </template>
        </div>
      </footer>
    </template>
  </section>
</template>

<style scoped>
.editor-panel {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  display: flex;
  flex-direction: column;
  min-height: 0;
  min-width: 0;
  overflow: hidden;
}

.editor-empty {
  margin: auto;
  text-align: center;
  padding: 24px;
  color: var(--text-dim);
}
.empty-title { font-size: 15px; font-weight: 600; color: var(--text); margin-bottom: 6px; }
.empty-sub { font-size: 13px; }

.editor-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 12px 16px;
  border-bottom: 1px solid var(--border);
  background: var(--bg);
}

.editor-meta-fieldset,
.editor-body-fieldset {
  border: 0;
  padding: 0;
  margin: 0;
  min-width: 0;
}
.editor-body-fieldset {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.editor-meta-controls,
.editor-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}

.seg-group {
  display: inline-flex;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  background: var(--panel);
}
.seg-btn {
  border: 0;
  background: transparent;
  color: var(--text-dim);
  padding: 5px 10px;
  font-size: 12px;
  cursor: pointer;
}
.seg-btn + .seg-btn { border-left: 1px solid var(--border); }
.seg-btn.active { background: var(--primary-soft); color: var(--primary); font-weight: 600; }
.seg-btn.badcase.active { background: #fef2f2; color: var(--red); }

.inline-select {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--text-dim);
}
.inline-select select {
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--panel);
  color: var(--text);
  padding: 4px 8px;
  font-size: 12px;
}

.editor-body {
  flex: 1;
  overflow-y: auto;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 14px;
  min-height: 0;
}

.editor-error {
  padding: 8px 12px;
  border-radius: 8px;
  background: #fef2f2;
  border: 1px solid #fecaca;
  color: var(--red);
  font-size: 12.5px;
}

.field-block {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.field-label {
  font-size: 12px;
  font-weight: 600;
  color: var(--text-dim);
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.field-label small {
  font-weight: 400;
  color: var(--text-dim);
}

.title-input,
.text-input,
.mono-input,
textarea {
  width: 100%;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 10px;
  font-size: 13.5px;
  color: var(--text);
  background: var(--panel);
  font-family: inherit;
  outline: none;
}
.title-input {
  font-size: 15px;
  font-weight: 600;
  padding: 9px 12px;
}
.mono-input {
  font-family: var(--mono);
  font-size: 12px;
}
textarea {
  resize: vertical;
  line-height: 1.6;
  min-height: 88px;
}
.title-input:focus,
.text-input:focus,
.mono-input:focus,
textarea:focus {
  border-color: var(--primary);
}

.tag-suggestions {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.tag-chip {
  border: 1px solid var(--border);
  background: var(--bg);
  color: var(--text-dim);
  border-radius: 999px;
  padding: 2px 9px;
  font-size: 11.5px;
  cursor: pointer;
}
.tag-chip:hover { border-color: var(--primary); color: var(--primary); }
.tag-chip.active {
  background: var(--primary-soft);
  border-color: var(--primary);
  color: var(--primary);
}

.context-block {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
}
.context-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.context-tools {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
.trace-link {
  text-decoration: none;
  color: var(--primary);
  border-color: var(--primary);
  background: var(--primary-soft);
}
.context-inputs {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}
.ctx-field {
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 11.5px;
  color: var(--text-dim);
  font-family: var(--mono);
}
.context-notice {
  font-size: 12px;
  color: var(--primary);
}

.preview-sections {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.preview-card {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
  background: var(--panel);
}
.preview-card h3 {
  font-size: 13px;
  color: var(--text-dim);
  margin-bottom: 8px;
  padding-bottom: 6px;
  border-bottom: 1px solid var(--border);
}
.preview-empty {
  color: var(--text-dim);
  font-size: 12.5px;
  font-style: italic;
}

.editor-footer {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 16px;
  border-top: 1px solid var(--border);
  background: var(--bg);
}
.footer-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  font-size: 11.5px;
  color: var(--text-dim);
}
.dirty-dot {
  color: var(--amber);
  font-weight: 600;
}
.footer-buttons {
  display: flex;
  align-items: center;
  gap: 8px;
}
.btn-danger-ghost {
  color: var(--red);
  border-color: transparent;
  background: transparent;
}
.btn-danger-ghost:hover {
  border-color: #fecaca;
  background: #fef2f2;
  color: var(--red);
}
.btn-danger {
  background: var(--red);
  border-color: var(--red);
  color: #fff;
}
.btn-danger:hover {
  background: #b91c1c;
  color: #fff;
}

@media (max-width: 640px) {
  .context-inputs {
    grid-template-columns: 1fr;
  }
}
</style>
