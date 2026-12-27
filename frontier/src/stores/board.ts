import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import {
  createBoardItem,
  deleteBoardItem,
  listBoardItems,
  updateBoardItem,
} from '@/api/board'
import type {
  BoardCounts,
  BoardFilters,
  BoardItem,
  BoardItemCreateInput,
  BoardItemPatchInput,
  BoardItemStatus,
  BoardViewMode,
} from '@/types/board'

const VIEW_MODE_KEY = 'ethbot.frontier.board.viewMode'

function loadViewMode(): BoardViewMode {
  try {
    return window.localStorage.getItem(VIEW_MODE_KEY) === 'kanban' ? 'kanban' : 'list'
  } catch {
    return 'list'
  }
}

function saveViewMode(mode: BoardViewMode) {
  try {
    window.localStorage.setItem(VIEW_MODE_KEY, mode)
  } catch {
    // 隐私模式或无存储权限时忽略持久化
  }
}

function emptyCounts(): BoardCounts {
  return { all: 0, todo: 0, in_progress: 0, to_verify: 0, done: 0 }
}

export const useBoardStore = defineStore('board', () => {
  const items = ref<BoardItem[]>([])
  const counts = ref<BoardCounts>(emptyCounts())
  const selectedId = ref<string | null>(null)
  const loading = ref(false)
  const pendingMutations = ref(0)
  const saving = computed(() => pendingMutations.value > 0)
  const error = ref('')
  const viewMode = ref<BoardViewMode>(loadViewMode())
  const filters = ref<BoardFilters>({
    kind: '',
    status: '',
    priority: '',
    tag: '',
    q: '',
  })
  let listRequestId = 0
  let selectionEpoch = 0
  let createInFlight = false
  const inFlightItemIds = new Set<string>()

  const selectedItem = computed(
    () => items.value.find((item) => item.id === selectedId.value) || null,
  )

  const itemsByStatus = computed<Record<BoardItemStatus, BoardItem[]>>(() => {
    const grouped: Record<BoardItemStatus, BoardItem[]> = {
      todo: [],
      in_progress: [],
      to_verify: [],
      done: [],
    }
    for (const item of items.value) {
      grouped[item.status].push(item)
    }
    return grouped
  })

  function setViewMode(mode: BoardViewMode) {
    viewMode.value = mode
    saveViewMode(mode)
    if (mode === 'kanban' && filters.value.status) {
      filters.value = { ...filters.value, status: '' }
      void load()
    }
  }

  function select(id: string | null) {
    selectionEpoch += 1
    selectedId.value = id
  }

  function relaxFiltersForItem(item: BoardItem) {
    const nextFilters = { ...filters.value }
    if (nextFilters.kind && nextFilters.kind !== item.kind) nextFilters.kind = ''
    if (nextFilters.status && nextFilters.status !== item.status) nextFilters.status = ''
    if (nextFilters.priority && nextFilters.priority !== item.priority) nextFilters.priority = ''
    if (nextFilters.tag && !item.tags.includes(nextFilters.tag)) nextFilters.tag = ''
    if (nextFilters.q.trim()) {
      const q = nextFilters.q.trim().toLowerCase()
      const haystack = [
        item.title,
        item.problem,
        item.solution,
        item.evaluation,
        item.tags.join(' '),
        item.session_id,
        item.turn_id,
      ]
        .join('\n')
        .toLowerCase()
      if (!haystack.includes(q)) nextFilters.q = ''
    }
    filters.value = nextFilters
  }

  async function load(preferredId?: string | null, expectedSelectionEpoch?: number) {
    const reqId = ++listRequestId
    const startSelectionEpoch =
      expectedSelectionEpoch !== undefined ? expectedSelectionEpoch : selectionEpoch
    loading.value = true
    error.value = ''
    try {
      const result = await listBoardItems(filters.value)
      if (reqId !== listRequestId) return false
      if (!result.ok || !result.data) {
        error.value = result.error || '读取任务看板失败'
        return false
      }
      items.value = result.data.items
      counts.value = result.data.counts
      // 请求在途（包含写请求 + 刷新）若用户手动切换了选择，始终尊重最新选择，不被过期 preferredId 抢回
      const selectionChanged = selectionEpoch !== startSelectionEpoch
      const candidate =
        !selectionChanged && preferredId !== undefined ? preferredId : selectedId.value
      if (candidate && items.value.some((item) => item.id === candidate)) {
        selectedId.value = candidate
      } else {
        selectedId.value = items.value[0]?.id ?? null
      }
      return true
    } finally {
      if (reqId === listRequestId) loading.value = false
    }
  }

  async function setFilter<K extends keyof BoardFilters>(key: K, value: BoardFilters[K]) {
    filters.value = { ...filters.value, [key]: value }
    await load()
  }

  async function resetFilters() {
    filters.value = { kind: '', status: '', priority: '', tag: '', q: '' }
    await load()
  }

  async function create(payload: BoardItemCreateInput): Promise<BoardItem | null> {
    if (createInFlight) return null
    const startSelectionEpoch = selectionEpoch
    createInFlight = true
    pendingMutations.value += 1
    error.value = ''
    try {
      const result = await createBoardItem(payload)
      if (!result.ok || !result.data?.item) {
        error.value = result.error || '创建记录失败'
        return null
      }
      const created = result.data.item
      // 若 POST 期间用户手动切换了其他条目，不强选新项也不改当前筛选
      if (selectionEpoch !== startSelectionEpoch) {
        await load(undefined, startSelectionEpoch)
      } else {
        relaxFiltersForItem(created)
        await load(created.id, startSelectionEpoch)
      }
      return created
    } finally {
      createInFlight = false
      pendingMutations.value = Math.max(0, pendingMutations.value - 1)
    }
  }

  async function update(
    id: string,
    patch: BoardItemPatchInput,
    options: { selectUpdated?: boolean } = {},
  ): Promise<BoardItem | null> {
    if (inFlightItemIds.has(id)) return null
    const startSelectionEpoch = selectionEpoch
    inFlightItemIds.add(id)
    pendingMutations.value += 1
    error.value = ''
    try {
      const result = await updateBoardItem(id, patch)
      if (!result.ok || !result.data?.item) {
        error.value = result.error || '更新记录失败'
        return null
      }
      const updated = result.data.item
      if (options.selectUpdated && selectionEpoch === startSelectionEpoch) {
        // 仅在保存期间用户未切选其他条目时放宽筛选并保持选中当前条目
        relaxFiltersForItem(updated)
        await load(updated.id, startSelectionEpoch)
      } else {
        // 快捷勾选或保存途中用户已切选其他条目：不强选、不改筛选，刷新时尊重最新选择
        await load(undefined, startSelectionEpoch)
      }
      return updated
    } finally {
      inFlightItemIds.delete(id)
      pendingMutations.value = Math.max(0, pendingMutations.value - 1)
    }
  }

  async function toggleDone(item: BoardItem): Promise<BoardItem | null> {
    const nextStatus: BoardItemStatus = item.status === 'done' ? 'todo' : 'done'
    return update(item.id, { status: nextStatus }, { selectUpdated: false })
  }

  async function remove(id: string): Promise<boolean> {
    if (inFlightItemIds.has(id)) return false
    const startSelectionEpoch = selectionEpoch
    inFlightItemIds.add(id)
    pendingMutations.value += 1
    error.value = ''
    try {
      const index = items.value.findIndex((item) => item.id === id)
      const fallbackId =
        items.value[index + 1]?.id ?? items.value[index - 1]?.id ?? null
      const result = await deleteBoardItem(id)
      if (!result.ok) {
        error.value = result.error || '删除记录失败'
        return false
      }
      const nextPreferred = selectedId.value === id ? fallbackId : selectedId.value
      await load(nextPreferred, startSelectionEpoch)
      return true
    } finally {
      inFlightItemIds.delete(id)
      pendingMutations.value = Math.max(0, pendingMutations.value - 1)
    }
  }

  return {
    items,
    counts,
    selectedId,
    selectedItem,
    itemsByStatus,
    loading,
    saving,
    error,
    viewMode,
    filters,
    setViewMode,
    select,
    load,
    setFilter,
    resetFilters,
    create,
    update,
    toggleDone,
    remove,
  }
})
