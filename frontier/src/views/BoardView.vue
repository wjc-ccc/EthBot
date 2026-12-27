<script setup lang="ts">
import { onMounted, onUnmounted, ref, watch } from 'vue'
import { onBeforeRouteLeave } from 'vue-router'
import BoardItemEditor from '@/components/board/BoardItemEditor.vue'
import { useBoardStore } from '@/stores/board'
import {
  BOARD_KINDS,
  BOARD_PRIORITIES,
  BOARD_STATUSES,
  KIND_LABEL,
  PRIORITY_LABEL,
  STATUS_LABEL,
  type BoardItem,
  type BoardItemCreateInput,
  type BoardItemKind,
  type BoardItemPatchInput,
  type BoardItemPriority,
  type BoardItemStatus,
  type BoardViewMode,
} from '@/types/board'

const board = useBoardStore()

const creating = ref(false)
const quickKind = ref<BoardItemKind>('badcase')
const quickTitle = ref('')
const quickAdding = ref(false)
const searchInput = ref(board.filters.q)
const editorRef = ref<InstanceType<typeof BoardItemEditor> | null>(null)
let searchTimer: ReturnType<typeof setTimeout> | null = null

function confirmDiscardIfDirty(): boolean {
  if (editorRef.value?.isDirty()) {
    return window.confirm('当前记录有未保存修改，确定放弃吗？')
  }
  return true
}

/** 仅当正在编辑已有记录（非新建）且有未保存修改时提示，避免筛选/刷新排除该记录导致无提示丢稿。 */
function confirmDiscardEditingIfDirty(): boolean {
  if (!creating.value && editorRef.value?.isDirty()) {
    return window.confirm('当前记录有未保存修改，继续筛选或刷新可能会切换/丢失草稿，确定继续吗？')
  }
  return true
}

onBeforeRouteLeave(() => confirmDiscardIfDirty())

function cancelPendingSearch() {
  if (searchTimer) {
    clearTimeout(searchTimer)
    searchTimer = null
  }
}

function startCreate() {
  if (creating.value) return
  if (!confirmDiscardIfDirty()) return
  creating.value = true
}

function selectItem(id: string) {
  if (!creating.value && board.selectedId === id) return
  if (!confirmDiscardIfDirty()) return
  creating.value = false
  board.select(id)
}

async function submitQuickAdd() {
  const submittedRaw = quickTitle.value
  const title = submittedRaw.trim()
  if (!title || board.saving || quickAdding.value) return
  if (!confirmDiscardIfDirty()) return
  cancelPendingSearch()
  quickAdding.value = true
  try {
    const created = await board.create({
      title,
      kind: quickKind.value,
      status: 'todo',
      priority: 'medium',
    })
    if (created) {
      cancelPendingSearch()
      searchInput.value = board.filters.q
      if (board.selectedId === created.id) {
        creating.value = false
      }
      if (quickTitle.value === submittedRaw) {
        quickTitle.value = ''
      }
    }
  } finally {
    quickAdding.value = false
  }
}

async function handleCreate(payload: BoardItemCreateInput): Promise<BoardItem | null> {
  cancelPendingSearch()
  const created = await board.create(payload)
  if (created) {
    cancelPendingSearch()
    searchInput.value = board.filters.q
    creating.value = false
  }
  return created
}

async function handleUpdate(id: string, patch: BoardItemPatchInput): Promise<BoardItem | null> {
  return board.update(id, patch, { selectUpdated: true })
}

async function handleDelete(id: string): Promise<boolean> {
  return board.remove(id)
}

async function handleToggleDone(item: BoardItem, event: Event) {
  const checkbox = event.target as HTMLInputElement
  if (
    !creating.value &&
    item.id === board.selectedId &&
    board.filters.status &&
    !confirmDiscardIfDirty()
  ) {
    checkbox.checked = item.status === 'done'
    return
  }
  const updated = await board.toggleDone(item)
  if (!updated) {
    checkbox.checked = item.status === 'done'
  }
}

async function handleStatusChange(item: BoardItem, event: Event) {
  const target = event.target as HTMLSelectElement
  const nextStatus = target.value as BoardItemStatus
  if (nextStatus === item.status) return
  if (
    !creating.value &&
    item.id === board.selectedId &&
    board.filters.status &&
    !confirmDiscardIfDirty()
  ) {
    target.value = item.status
    return
  }
  const updated = await board.update(item.id, { status: nextStatus }, { selectUpdated: false })
  if (!updated) {
    target.value = item.status
  }
}

function handleSetViewMode(mode: BoardViewMode) {
  if (board.viewMode === mode) return
  if (mode === 'kanban' && board.filters.status && !confirmDiscardEditingIfDirty()) return
  board.setViewMode(mode)
}

async function handleRefresh() {
  if (!confirmDiscardEditingIfDirty()) return
  await board.load()
}

async function handleKindFilter(value: '' | BoardItemKind) {
  if (board.filters.kind === value) return
  if (!confirmDiscardEditingIfDirty()) return
  await board.setFilter('kind', value)
}

async function handleStatusFilter(value: '' | BoardItemStatus) {
  if (board.filters.status === value) return
  if (!confirmDiscardEditingIfDirty()) return
  await board.setFilter('status', value)
}

async function handlePriorityFilter(event: Event) {
  const select = event.target as HTMLSelectElement
  const value = select.value as '' | BoardItemPriority
  if (board.filters.priority === value) return
  if (!confirmDiscardEditingIfDirty()) {
    select.value = board.filters.priority
    return
  }
  await board.setFilter('priority', value)
}

async function toggleTagFilter(tag: string) {
  const next = board.filters.tag === tag ? '' : tag
  if (!confirmDiscardEditingIfDirty()) return
  await board.setFilter('tag', next)
}

async function handleResetFilters() {
  if (!confirmDiscardEditingIfDirty()) return
  cancelPendingSearch()
  searchInput.value = ''
  await board.resetFilters()
}

async function clearSearch() {
  if (!searchInput.value && !board.filters.q) return
  if (board.filters.q && !confirmDiscardEditingIfDirty()) return
  cancelPendingSearch()
  searchInput.value = ''
  if (board.filters.q !== '') {
    await board.setFilter('q', '')
  }
}

watch(searchInput, (value) => {
  cancelPendingSearch()
  if (value === board.filters.q) return
  searchTimer = setTimeout(() => {
    searchTimer = null
    if (value === board.filters.q) return
    if (!confirmDiscardEditingIfDirty()) {
      searchInput.value = board.filters.q
      return
    }
    void board.setFilter('q', value)
  }, 220)
})

watch(
  () => board.filters.q,
  (nextQ) => {
    cancelPendingSearch()
    if (searchInput.value !== nextQ) {
      searchInput.value = nextQ
    }
  },
)

function formatShortTime(ms: number): string {
  const date = new Date(ms)
  if (Number.isNaN(date.getTime())) return ''
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`
}

onMounted(() => {
  void board.load()
})

onUnmounted(() => {
  cancelPendingSearch()
})
</script>

<template>
  <main class="board-view">
    <header class="board-header">
      <div>
        <h1>任务看板</h1>
        <p>随手记录 EthBot 的 Badcase、想法、解决方案与后续测评方式（独立保存于 data/notes.db）</p>
      </div>
      <div class="header-actions">
        <div class="view-switch" role="group" aria-label="视图切换">
          <button
            type="button"
            class="switch-btn"
            :class="{ active: board.viewMode === 'list' }"
            @click="handleSetViewMode('list')"
          >
            清单
          </button>
          <button
            type="button"
            class="switch-btn"
            :class="{ active: board.viewMode === 'kanban' }"
            @click="handleSetViewMode('kanban')"
          >
            看板
          </button>
        </div>
        <button type="button" class="btn btn-primary" @click="startCreate">+ 新建记录</button>
        <button type="button" class="btn" :disabled="board.loading" @click="handleRefresh">
          {{ board.loading ? '读取中…' : '刷新' }}
        </button>
      </div>
    </header>

    <form class="quick-add" @submit.prevent="submitQuickAdd">
      <div class="quick-kind" role="group" aria-label="快速录入类型">
        <button
          v-for="k in BOARD_KINDS"
          :key="k.value"
          type="button"
          class="kind-pill"
          :class="{ active: quickKind === k.value, badcase: k.value === 'badcase' }"
          @click="quickKind = k.value"
        >
          {{ k.label }}
        </button>
      </div>
      <input
        v-model="quickTitle"
        class="quick-input"
        type="text"
        maxlength="200"
        :disabled="quickAdding"
        placeholder="随手记一条 Badcase 或想法，按回车直接加入待处理…"
      />
      <button
        type="submit"
        class="btn btn-primary"
        :disabled="board.saving || quickAdding || !quickTitle.trim()"
      >
        添加
      </button>
    </form>

    <section class="filter-bar" aria-label="筛选条件">
      <div class="filter-group">
        <button
          type="button"
          class="filter-chip"
          :class="{ active: board.filters.kind === '' }"
          @click="handleKindFilter('')"
        >
          全部类型
        </button>
        <button
          v-for="k in BOARD_KINDS"
          :key="k.value"
          type="button"
          class="filter-chip"
          :class="{ active: board.filters.kind === k.value }"
          @click="handleKindFilter(k.value)"
        >
          {{ k.label }}
        </button>
      </div>

      <div v-if="board.viewMode === 'list'" class="filter-group">
        <button
          type="button"
          class="filter-chip"
          :class="{ active: board.filters.status === '' }"
          @click="handleStatusFilter('')"
        >
          全部 <span>{{ board.counts.all }}</span>
        </button>
        <button
          v-for="s in BOARD_STATUSES"
          :key="s.value"
          type="button"
          class="filter-chip"
          :class="{ active: board.filters.status === s.value }"
          @click="handleStatusFilter(s.value)"
        >
          {{ s.label }} <span>{{ board.counts[s.value] }}</span>
        </button>
      </div>

      <div class="filter-right">
        <select
          class="priority-select"
          :value="board.filters.priority"
          aria-label="按优先级筛选"
          @change="handlePriorityFilter"
        >
          <option value="">全部优先级</option>
          <option v-for="p in BOARD_PRIORITIES" :key="p.value" :value="p.value">
            优先级：{{ p.label }}
          </option>
        </select>

        <div class="search-box">
          <input
            v-model="searchInput"
            type="text"
            placeholder="搜索标题 / 方案 / 测评 / ID…"
            aria-label="搜索记录"
          />
          <button
            v-if="searchInput"
            type="button"
            class="clear-btn"
            title="清空搜索"
            @click="clearSearch"
          >
            ×
          </button>
        </div>

        <button
          v-if="board.filters.tag"
          type="button"
          class="active-tag-chip"
          title="点击取消标签筛选"
          @click="toggleTagFilter(board.filters.tag)"
        >
          #{{ board.filters.tag }} ×
        </button>
      </div>
    </section>

    <p v-if="board.error" class="board-error" role="alert">{{ board.error }}</p>

    <div class="board-workspace" :class="{ 'is-kanban': board.viewMode === 'kanban' }">
      <!-- 清单模式 -->
      <section v-if="board.viewMode === 'list'" class="list-pane" aria-label="任务清单">
        <div v-if="!board.items.length && !board.loading" class="pane-empty">
          <p>暂无符合条件的记录</p>
          <button
            v-if="
              board.filters.kind ||
              board.filters.status ||
              board.filters.priority ||
              board.filters.tag ||
              board.filters.q
            "
            type="button"
            class="btn btn-sm"
            @click="handleResetFilters"
          >
            重置筛选
          </button>
        </div>

        <article
          v-for="item in board.items"
          :key="item.id"
          class="todo-row"
          :class="{
            selected: !creating && board.selectedId === item.id,
            done: item.status === 'done',
          }"
          @click="selectItem(item.id)"
        >
          <input
            class="todo-check"
            type="checkbox"
            :checked="item.status === 'done'"
            :aria-label="`标记 ${item.title} 为已完成`"
            @click.stop
            @change="handleToggleDone(item, $event)"
          />

          <div class="todo-main">
            <div class="todo-top">
              <span class="kind-badge" :class="item.kind">{{ KIND_LABEL[item.kind] }}</span>
              <span class="priority-badge" :class="item.priority">{{ PRIORITY_LABEL[item.priority] }}</span>
              <span class="status-badge" :class="item.status">{{ STATUS_LABEL[item.status] }}</span>
              <span class="todo-time">{{ formatShortTime(item.updated_at) }}</span>
            </div>
            <h2 class="todo-title">{{ item.title }}</h2>
            <div class="todo-foot">
              <div class="todo-tags">
                <button
                  v-for="tag in item.tags"
                  :key="tag"
                  type="button"
                  class="mini-tag"
                  :class="{ active: board.filters.tag === tag }"
                  @click.stop="toggleTagFilter(tag)"
                >
                  #{{ tag }}
                </button>
              </div>
              <div class="todo-hints">
                <span v-if="item.solution.trim()" class="hint-pill ok">有方案</span>
                <span v-if="item.evaluation.trim()" class="hint-pill eval">有测评</span>
                <span v-if="item.turn_id || item.session_id" class="hint-pill ctx">已关联</span>
              </div>
            </div>
          </div>
        </article>
      </section>

      <!-- 四列看板模式 -->
      <section v-else class="kanban-pane" aria-label="四列任务看板">
        <div v-for="col in BOARD_STATUSES" :key="col.value" class="kanban-col">
          <header class="kanban-col-head">
            <span class="status-dot" :class="col.value" />
            <strong>{{ col.label }}</strong>
            <span class="col-count">{{ board.itemsByStatus[col.value].length }}</span>
          </header>
          <div class="kanban-col-body">
            <p v-if="!board.itemsByStatus[col.value].length" class="col-empty">暂无条目</p>
            <article
              v-for="item in board.itemsByStatus[col.value]"
              :key="item.id"
              class="kanban-card"
              :class="{
                selected: !creating && board.selectedId === item.id,
                done: item.status === 'done',
              }"
              @click="selectItem(item.id)"
            >
              <div class="card-top">
                <span class="kind-badge" :class="item.kind">{{ KIND_LABEL[item.kind] }}</span>
                <span class="priority-badge" :class="item.priority">{{ PRIORITY_LABEL[item.priority] }}</span>
              </div>
              <h3 class="card-title">{{ item.title }}</h3>
              <div v-if="item.tags.length" class="card-tags">
                <button
                  v-for="tag in item.tags"
                  :key="tag"
                  type="button"
                  class="mini-tag"
                  :class="{ active: board.filters.tag === tag }"
                  @click.stop="toggleTagFilter(tag)"
                >
                  #{{ tag }}
                </button>
              </div>
              <div class="card-foot">
                <div class="todo-hints">
                  <span v-if="item.solution.trim()" class="hint-pill ok">方案</span>
                  <span v-if="item.evaluation.trim()" class="hint-pill eval">测评</span>
                </div>
                <select
                  class="card-status-select"
                  :value="item.status"
                  :aria-label="`更改 ${item.title} 状态`"
                  @click.stop
                  @change="handleStatusChange(item, $event)"
                >
                  <option v-for="s in BOARD_STATUSES" :key="s.value" :value="s.value">
                    {{ s.label }}
                  </option>
                </select>
              </div>
            </article>
          </div>
        </div>
      </section>

      <BoardItemEditor
        ref="editorRef"
        :item="board.selectedItem"
        :creating="creating"
        :saving="board.saving"
        :locked="!creating && board.loading"
        :on-create="handleCreate"
        :on-update="handleUpdate"
        :on-delete="handleDelete"
        @cancel-create="creating = false"
      />
    </div>
  </main>
</template>

<style scoped>
.board-view {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 20px 24px;
  min-height: 0;
  min-width: 0;
  overflow: hidden;
}

.board-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-shrink: 0;
}
.board-header h1 {
  font-size: 21px;
  margin-bottom: 4px;
}
.board-header p {
  font-size: 12.5px;
  color: var(--text-dim);
}
.header-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

.view-switch {
  display: inline-flex;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  background: var(--panel);
}
.switch-btn {
  border: 0;
  background: transparent;
  color: var(--text-dim);
  padding: 7px 12px;
  font-size: 13px;
  cursor: pointer;
}
.switch-btn + .switch-btn { border-left: 1px solid var(--border); }
.switch-btn.active {
  background: var(--primary-soft);
  color: var(--primary);
  font-weight: 600;
}

.quick-add {
  display: flex;
  align-items: center;
  gap: 8px;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 8px 10px;
  flex-shrink: 0;
}
.quick-kind {
  display: inline-flex;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  flex-shrink: 0;
}
.kind-pill {
  border: 0;
  background: var(--bg);
  color: var(--text-dim);
  padding: 6px 10px;
  font-size: 12px;
  cursor: pointer;
}
.kind-pill + .kind-pill { border-left: 1px solid var(--border); }
.kind-pill.active { background: var(--primary-soft); color: var(--primary); font-weight: 600; }
.kind-pill.badcase.active { background: #fef2f2; color: var(--red); }

.quick-input {
  flex: 1;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 7px 11px;
  font-size: 13.5px;
  outline: none;
  min-width: 0;
}
.quick-input:focus { border-color: var(--primary); }

.filter-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 12px;
  flex-shrink: 0;
}
.filter-group,
.filter-right {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
.filter-chip {
  border: 1px solid var(--border);
  background: var(--panel);
  color: var(--text-dim);
  border-radius: 999px;
  padding: 4px 11px;
  font-size: 12px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.filter-chip:hover { border-color: var(--primary); color: var(--primary); }
.filter-chip.active {
  background: var(--primary-soft);
  border-color: var(--primary);
  color: var(--primary);
  font-weight: 600;
}
.filter-chip span {
  font-family: var(--mono);
  font-size: 11px;
}

.priority-select {
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--panel);
  color: var(--text);
  padding: 5px 9px;
  font-size: 12px;
}
.search-box {
  position: relative;
  display: inline-flex;
  align-items: center;
}
.search-box input {
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--panel);
  padding: 5px 24px 5px 10px;
  font-size: 12.5px;
  width: 210px;
  outline: none;
}
.search-box input:focus { border-color: var(--primary); }
.clear-btn {
  position: absolute;
  right: 6px;
  border: 0;
  background: transparent;
  color: var(--text-dim);
  cursor: pointer;
  font-size: 14px;
  line-height: 1;
}
.active-tag-chip {
  border: 1px solid var(--primary);
  background: var(--primary-soft);
  color: var(--primary);
  border-radius: 999px;
  padding: 4px 10px;
  font-size: 12px;
  cursor: pointer;
}

.board-error {
  padding: 8px 12px;
  border-radius: 8px;
  background: #fef2f2;
  border: 1px solid #fecaca;
  color: var(--red);
  font-size: 12.5px;
  flex-shrink: 0;
}

.board-workspace {
  flex: 1;
  min-height: 0;
  display: grid;
  grid-template-columns: minmax(320px, 46%) minmax(0, 1fr);
  gap: 14px;
}
.board-workspace.is-kanban {
  grid-template-columns: minmax(0, 1.35fr) minmax(360px, 0.9fr);
}

.list-pane {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow-y: auto;
  padding: 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-height: 0;
}
.pane-empty {
  margin: auto;
  text-align: center;
  color: var(--text-dim);
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
  font-size: 13px;
}

.todo-row {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  padding: 11px 12px;
  border: 1px solid var(--border);
  border-radius: 8px;
  cursor: pointer;
  transition: border-color 0.12s, background 0.12s;
}
.todo-row:hover { border-color: #bfdbfe; background: #fafcff; }
.todo-row.selected {
  border-color: var(--primary);
  background: var(--primary-soft);
}
.todo-row.done { opacity: 0.72; }
.todo-row.done .todo-title { text-decoration: line-through; color: var(--text-dim); }

.todo-check {
  margin-top: 3px;
  width: 15px;
  height: 15px;
  cursor: pointer;
  flex-shrink: 0;
  accent-color: var(--primary);
}
.todo-main {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.todo-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  font-size: 11px;
}
.todo-time {
  margin-left: auto;
  color: var(--text-dim);
  font-family: var(--mono);
  font-size: 11px;
}
.todo-title {
  font-size: 14px;
  font-weight: 600;
  line-height: 1.45;
  word-break: break-word;
}
.todo-foot {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}
.todo-tags,
.todo-hints,
.card-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}

.kind-badge,
.priority-badge,
.status-badge,
.hint-pill {
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 11px;
  font-weight: 500;
}
.kind-badge.badcase { background: #fef2f2; color: var(--red); border: 1px solid #fecaca; }
.kind-badge.idea { background: var(--primary-soft); color: var(--primary); border: 1px solid #bfdbfe; }
.priority-badge.high { background: #fff7ed; color: #c2410c; }
.priority-badge.medium { background: #fefce8; color: #a16207; }
.priority-badge.low { background: var(--bg); color: var(--text-dim); }
.status-badge.todo { background: var(--bg); color: var(--text-dim); }
.status-badge.in_progress { background: #eff6ff; color: var(--primary); }
.status-badge.to_verify { background: #fef3c7; color: #b45309; }
.status-badge.done { background: #dcfce7; color: #15803d; }

.mini-tag {
  border: 1px solid var(--border);
  background: var(--bg);
  color: var(--text-dim);
  border-radius: 999px;
  padding: 1px 7px;
  font-size: 11px;
  cursor: pointer;
}
.mini-tag:hover,
.mini-tag.active {
  border-color: var(--primary);
  color: var(--primary);
  background: var(--primary-soft);
}
.hint-pill.ok { background: #dcfce7; color: #15803d; }
.hint-pill.eval { background: #ede9fe; color: #6d28d9; }
.hint-pill.ctx { background: var(--bg); color: var(--text-dim); font-family: var(--mono); }

.kanban-pane {
  display: grid;
  grid-template-columns: repeat(4, minmax(175px, 1fr));
  gap: 10px;
  min-height: 0;
  overflow-x: auto;
}
.kanban-col {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  display: flex;
  flex-direction: column;
  min-height: 0;
  overflow: hidden;
}
.kanban-col-head {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 10px 12px;
  border-bottom: 1px solid var(--border);
  background: var(--bg);
  font-size: 12.5px;
}
.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
}
.status-dot.todo { background: #94a3b8; }
.status-dot.in_progress { background: var(--primary); }
.status-dot.to_verify { background: var(--amber); }
.status-dot.done { background: var(--green); }
.col-count {
  margin-left: auto;
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--text-dim);
}
.kanban-col-body {
  flex: 1;
  overflow-y: auto;
  padding: 8px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.col-empty {
  text-align: center;
  color: var(--text-dim);
  font-size: 12px;
  padding: 16px 6px;
}
.kanban-card {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px;
  background: var(--panel);
  cursor: pointer;
  display: flex;
  flex-direction: column;
  gap: 7px;
}
.kanban-card:hover { border-color: #bfdbfe; background: #fafcff; }
.kanban-card.selected {
  border-color: var(--primary);
  background: var(--primary-soft);
}
.kanban-card.done { opacity: 0.72; }
.kanban-card.done .card-title { text-decoration: line-through; color: var(--text-dim); }
.card-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}
.card-title {
  font-size: 13px;
  font-weight: 600;
  line-height: 1.45;
  word-break: break-word;
}
.card-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  margin-top: 2px;
}
.card-status-select {
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--bg);
  color: var(--text-dim);
  padding: 2px 6px;
  font-size: 11px;
}

@media (max-width: 960px) {
  .board-view {
    padding: 14px;
    overflow-y: auto;
  }
  .board-workspace,
  .board-workspace.is-kanban {
    grid-template-columns: 1fr;
    grid-template-rows: minmax(260px, auto) minmax(420px, auto);
  }
  .kanban-pane {
    grid-template-columns: repeat(4, minmax(210px, 1fr));
  }
}
</style>
