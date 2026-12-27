import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import {
  createBoardItem,
  deleteBoardItem,
  listActiveSessions,
  listBoardItems,
  updateBoardItem,
} from '../src/api/board'
import { useBoardStore } from '../src/stores/board'
import { useChatStore } from '../src/stores/chat'
import { useLoopStore } from '../src/stores/loop'
import type { BoardItem } from '../src/types/board'

function makeItem(overrides: Partial<BoardItem> = {}): BoardItem {
  return {
    id: 'item-1',
    kind: 'badcase',
    status: 'todo',
    priority: 'medium',
    title: '记忆提取遗漏',
    problem: '现象描述',
    solution: '',
    evaluation: '',
    tags: ['memory'],
    session_id: 'sess-1',
    turn_id: 'turn-1',
    created_at: 1700000000000,
    updated_at: 1700000000000,
    completed_at: null,
    ...overrides,
  }
}

describe('board api and store', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    window.localStorage.clear()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('sends expected HTTP methods and query parameters', async () => {
    const fetchMock = vi.fn(async () => ({
      ok: true,
      status: 200,
      json: async () => ({ items: [], counts: { all: 0, todo: 0, in_progress: 0, to_verify: 0, done: 0 } }),
    }))
    vi.stubGlobal('fetch', fetchMock)

    await listBoardItems({ kind: 'badcase', status: 'todo', tag: ' memory ', q: ' boom ' })
    expect(fetchMock).toHaveBeenLastCalledWith(
      '/api/board/items?kind=badcase&status=todo&tag=memory&q=boom',
      expect.objectContaining({ method: 'GET' }),
    )

    await createBoardItem({ title: '新 bug' })
    expect(fetchMock).toHaveBeenLastCalledWith(
      '/api/board/items',
      expect.objectContaining({ method: 'POST', body: JSON.stringify({ title: '新 bug' }) }),
    )

    await updateBoardItem('id 1', { status: 'done' })
    expect(fetchMock).toHaveBeenLastCalledWith(
      '/api/board/items/id%201',
      expect.objectContaining({ method: 'PATCH', body: JSON.stringify({ status: 'done' }) }),
    )

    await deleteBoardItem('id-2')
    expect(fetchMock).toHaveBeenLastCalledWith(
      '/api/board/items/id-2',
      expect.objectContaining({ method: 'DELETE' }),
    )

    await listActiveSessions()
    expect(fetchMock).toHaveBeenLastCalledWith(
      '/api/sessions',
      expect.objectContaining({ method: 'GET' }),
    )
  })

  it('loads, creates (relaxing conflicting filters), toggles done, and deletes in store', async () => {
    const itemA = makeItem({ id: 'a', status: 'todo', title: '问题 A' })
    const itemB = makeItem({ id: 'b', kind: 'idea', status: 'done', title: '想法 B' })
    const createdItem = makeItem({ id: 'c', kind: 'idea', status: 'todo', title: '新想法 C', tags: [] })
    const itemADone = makeItem({ id: 'a', status: 'done', title: '问题 A', completed_at: 1700000001000 })

    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      const method = init?.method || 'GET'
      if (method === 'POST' && url === '/api/board/items') {
        return { ok: true, status: 201, json: async () => ({ item: createdItem }) }
      }
      if (method === 'PATCH' && url === '/api/board/items/a') {
        return { ok: true, status: 200, json: async () => ({ item: itemADone }) }
      }
      if (method === 'DELETE' && url === '/api/board/items/c') {
        return { ok: true, status: 200, json: async () => ({ deleted: true, id: 'c' }) }
      }
      const list = url.includes('status=done')
        ? [itemB]
        : fetchMock.mock.calls.some((c) => c[1]?.method === 'DELETE')
          ? [itemADone, itemB]
          : fetchMock.mock.calls.some((c) => c[1]?.method === 'PATCH')
            ? [createdItem, itemADone, itemB]
            : fetchMock.mock.calls.some((c) => c[1]?.method === 'POST')
              ? [createdItem, itemA, itemB]
              : [itemA, itemB]
      return {
        ok: true,
        status: 200,
        json: async () => ({
          items: list,
          counts: { all: list.length, todo: 1, in_progress: 0, to_verify: 0, done: 1 },
        }),
      }
    })
    vi.stubGlobal('fetch', fetchMock)

    const store = useBoardStore()
    await store.load()
    expect(store.selectedId).toBe('a')

    // 设置会隐藏新建条目的筛选，创建后应自动放宽并选中新建条目
    await store.setFilter('status', 'done')
    await store.setFilter('kind', 'badcase')
    const created = await store.create({ title: '新想法 C', kind: 'idea' })
    expect(created?.id).toBe('c')
    expect(store.filters.status).toBe('')
    expect(store.filters.kind).toBe('')
    expect(store.selectedId).toBe('c')

    // 勾选完成
    const toggled = await store.toggleDone(itemA)
    expect(toggled?.status).toBe('done')

    // 切看板模式会自动清除 status 筛选
    store.filters.status = 'todo'
    store.setViewMode('kanban')
    expect(store.viewMode).toBe('kanban')
    expect(store.filters.status).toBe('')

    // 删除当前选中项后自动选中邻近条目
    store.select('c')
    const removed = await store.remove('c')
    expect(removed).toBe(true)
    expect(store.selectedId).toBe('a')
  })

  it('tracks latest session_id and turn_id across loop and chat stores', async () => {
    const loop = useLoopStore()
    const chat = useChatStore()

    loop.ingest({
      type: 'turn_start',
      session_key: 'agent:main:frontier:dm:web:user:web-user',
      session_id: 's-loop',
      turn_id: 't-loop',
    })
    expect(loop.latestSessionId).toBe('s-loop')
    expect(loop.latestTurnId).toBe('t-loop')

    // 其他渠道的 SSE 事件不覆盖当前前端上下文
    loop.ingest({
      type: 'turn_start',
      session_key: 'agent:main:qq:dm:other:personal',
      session_id: 's-qq',
      turn_id: 't-qq',
    })
    expect(loop.latestSessionId).toBe('s-loop')
    expect(loop.latestTurnId).toBe('t-loop')

    // misc turn 不覆盖有效 turn_id
    loop.ingest({ type: 'custom', turn_id: 'misc' })
    expect(loop.latestTurnId).toBe('t-loop')

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => {
        if (url === '/api/chat') {
          const parsed = JSON.parse(String(init?.body || '{}')) as { text?: string }
          if (parsed.text === '/new') {
            return {
              ok: true,
              status: 200,
              json: async () => ({ reply: '已新开会话', session_id: 's-new', turn_id: null }),
            }
          }
          return {
            ok: true,
            status: 200,
            json: async () => ({ reply: 'hi', session_id: 's-chat', turn_id: 't-chat' }),
          }
        }
        return {
          ok: true,
          status: 200,
          json: async () => ({ reply: '已新开会话', session_id: 's-reset', turn_id: null }),
        }
      }),
    )

    await chat.submitUserText('ping')
    expect(chat.latestSessionId).toBe('s-chat')
    expect(chat.latestTurnId).toBe('t-chat')
    expect(loop.latestSessionId).toBe('s-chat')
    expect(loop.latestTurnId).toBe('t-chat')

    // 手输 /new 返回新 session_id 和空 turn_id，旧 turn_id 必须清空
    await chat.submitUserText('/new')
    expect(chat.latestSessionId).toBe('s-new')
    expect(chat.latestTurnId).toBe('')
    expect(loop.latestSessionId).toBe('s-new')
    expect(loop.latestTurnId).toBe('')

    await chat.newSession()
    expect(chat.latestSessionId).toBe('s-reset')
    expect(chat.latestTurnId).toBe('')
    expect(loop.latestSessionId).toBe('s-reset')
    expect(loop.latestTurnId).toBe('')
  })

  it('orders overlapping chat and reset HTTP requests without SSE regardless of response order', async () => {
    const loop = useLoopStore()
    const chat = useChatStore()
    let resolveChat!: () => void
    let resolveReset!: () => void

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        if (url === '/api/chat') {
          await new Promise<void>((r) => {
            resolveChat = r
          })
          return {
            ok: true,
            status: 200,
            json: async () => ({ reply: 'old', session_id: 's1', turn_id: 't1' }),
          }
        }
        await new Promise<void>((r) => {
          resolveReset = r
        })
        return {
          ok: true,
          status: 200,
          json: async () => ({ reply: '已新开会话', session_id: 's2', turn_id: '' }),
        }
      }),
    )

    // 场景 1（正序返回）：chat 先发、reset 后发，chat 先返回 s1/t1，随后 reset 返回 s2/'' -> 最终必须为 s2/''
    const pChat1 = chat.submitUserText('first')
    const pReset1 = chat.newSession()
    resolveChat()
    await pChat1
    expect(loop.latestSessionId).toBe('s1')
    expect(loop.latestTurnId).toBe('t1')
    resolveReset()
    await pReset1
    expect(loop.latestSessionId).toBe('s2')
    expect(loop.latestTurnId).toBe('')

    // 场景 2（乱序返回）：chat 先发、reset 后发，reset 先返回 s2/''，chat 迟到返回 s1/t1 -> 不得回退为 s1/t1
    const pChat2 = chat.submitUserText('second')
    const pReset2 = chat.newSession()
    resolveReset()
    await pReset2
    expect(loop.latestSessionId).toBe('s2')
    expect(loop.latestTurnId).toBe('')
    resolveChat()
    await pChat2
    expect(loop.latestSessionId).toBe('s2')
    expect(loop.latestTurnId).toBe('')
  })
})
