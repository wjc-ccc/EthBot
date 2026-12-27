import { createApp, defineComponent, h, nextTick } from 'vue'
import { createPinia } from 'pinia'
import { createMemoryHistory, createRouter, RouterView } from 'vue-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import BoardView from '../src/views/BoardView.vue'
import ObserveView from '../src/views/ObserveView.vue'
import { useChatStore } from '../src/stores/chat'
import { useLoopStore } from '../src/stores/loop'
import type { BoardItem } from '../src/types/board'

function makeItem(overrides: Partial<BoardItem> = {}): BoardItem {
  return {
    id: 'item-a',
    kind: 'badcase',
    status: 'todo',
    priority: 'medium',
    title: '问题 A',
    problem: '原始现象 A',
    solution: '原始方案 A',
    evaluation: '原始测评 A',
    tags: ['memory'],
    session_id: 'sess-old',
    turn_id: 'turn-old',
    created_at: 1700000000000,
    updated_at: 1700000000000,
    completed_at: null,
    ...overrides,
  }
}

function makeCounts(items: BoardItem[]) {
  const counts = { all: items.length, todo: 0, in_progress: 0, to_verify: 0, done: 0 }
  for (const item of items) counts[item.status] += 1
  return counts
}

function setInputValue(el: HTMLInputElement | HTMLTextAreaElement, value: string) {
  el.value = value
  el.dispatchEvent(new Event('input', { bubbles: true }))
}

function findButton(root: ParentNode, text: string): HTMLButtonElement {
  const found = [...root.querySelectorAll<HTMLButtonElement>('button')].find(
    (btn) => btn.textContent?.trim() === text,
  )
  if (!found) throw new Error(`Button not found: ${text}`)
  return found
}

async function mountBoardApp() {
  const pinia = createPinia()
  const DummyHome = defineComponent({ render: () => h('div', { class: 'dummy-home' }, 'home') })
  const router = createRouter({
    history: createMemoryHistory(),
    routes: [
      { path: '/', component: DummyHome },
      { path: '/board', component: BoardView },
      { path: '/observe/:module?', component: ObserveView },
    ],
  })
  await router.push('/board')
  await router.isReady()
  const host = document.createElement('div')
  document.body.append(host)
  const Root = defineComponent({ render: () => h(RouterView) })
  const app = createApp(Root)
  app.use(pinia)
  app.use(router)
  app.mount(host)
  return { app, host, router, pinia }
}

afterEach(() => {
  document.body.innerHTML = ''
  window.localStorage.clear()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('BoardView & BoardItemEditor component regressions', () => {
  it('preserves selection when toggling another row, protects creating draft on refresh, and guards route leave', async () => {
    const items = [
      makeItem({ id: 'a', title: '条目 A' }),
      makeItem({ id: 'b', title: '条目 B', status: 'todo' }),
    ]
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      const method = init?.method || 'GET'
      if (method === 'PATCH' && url === '/api/board/items/b') {
        items[1] = { ...items[1], status: 'done', updated_at: items[1].updated_at + 100 }
        return { ok: true, status: 200, json: async () => ({ item: items[1] }) }
      }
      return { ok: true, status: 200, json: async () => ({ items: [...items], counts: makeCounts(items) }) }
    })
    vi.stubGlobal('fetch', fetchMock)
    const confirmSpy = vi.spyOn(window, 'confirm').mockReturnValue(false)

    const { app, host, router } = await mountBoardApp()
    try {
      await vi.waitFor(() => expect(host.querySelectorAll('.todo-row')).toHaveLength(2))
      const titleInput = host.querySelector<HTMLInputElement>('#board-title')!
      expect(titleInput.value).toBe('条目 A')

      // 编辑 A 为脏状态，然后勾选 B 的复选框：应保持选中 A 且草稿不丢失
      setInputValue(titleInput, '条目 A（未保存修改）')
      await nextTick()
      const checkboxes = host.querySelectorAll<HTMLInputElement>('.todo-check')
      checkboxes[1].checked = true
      checkboxes[1].dispatchEvent(new Event('change', { bubbles: true }))
      await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledWith('/api/board/items/b', expect.anything()))
      await nextTick()
      expect(host.querySelector<HTMLInputElement>('#board-title')!.value).toBe('条目 A（未保存修改）')

      // 脏状态下尝试通过筛选或路由离页：confirm 返回 false 应全部拦截
      findButton(host.querySelector('.filter-bar')!, '想法').click()
      await nextTick()
      expect(confirmSpy).toHaveBeenCalled()
      expect(host.querySelector<HTMLInputElement>('#board-title')!.value).toBe('条目 A（未保存修改）')

      await router.push('/observe/trace?source=trace:memory&turn_id=turn-old')
      expect(router.currentRoute.value.path).toBe('/board')

      // 允许丢弃后进入新建模式并输入草稿，点刷新不应清空新建草稿
      confirmSpy.mockReturnValue(true)
      findButton(host, '+ 新建记录').click()
      await nextTick()
      const newTitle = host.querySelector<HTMLInputElement>('#board-title')!
      setInputValue(newTitle, '正在录入的新 Badcase')
      await nextTick()
      findButton(host, '刷新').click()
      await nextTick()
      await vi.waitFor(() => expect(findButton(host, '刷新').disabled).toBe(false))
      expect(host.querySelector<HTMLInputElement>('#board-title')!.value).toBe('正在录入的新 Badcase')
    } finally {
      app.unmount()
    }
  })

  it('sends diff-only PATCH, clears dirty state after save, syncs remote edits, and preserves in-flight typing', async () => {
    let serverItem = makeItem({ id: 'a', title: '旧标题', problem: '旧问题', solution: '旧方案' })
    let resolvePatch!: () => void
    const patchBodies: Array<Record<string, unknown>> = []

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => {
        const method = init?.method || 'GET'
        if (method === 'PATCH' && url === '/api/board/items/a') {
          const body = JSON.parse(String(init?.body || '{}')) as Record<string, unknown>
          patchBodies.push(body)
          await new Promise<void>((r) => {
            resolvePatch = r
          })
          // 模拟另一窗口已先更新 solution，服务端合并当前 PATCH 返回
          serverItem = {
            ...serverItem,
            ...body,
            solution: '另一窗口新方案',
            updated_at: serverItem.updated_at + 1000,
          }
          return { ok: true, status: 200, json: async () => ({ item: serverItem }) }
        }
        return {
          ok: true,
          status: 200,
          json: async () => ({ items: [serverItem], counts: makeCounts([serverItem]) }),
        }
      }),
    )

    const { app, host } = await mountBoardApp()
    try {
      await vi.waitFor(() => expect(host.querySelector<HTMLInputElement>('#board-title')?.value).toBe('旧标题'))

      // 修改标题并发起保存，同时在保存未返回时继续编辑 problem
      setInputValue(host.querySelector<HTMLInputElement>('#board-title')!, '新标题')
      await nextTick()
      findButton(host, '保存修改').click()
      await vi.waitFor(() => expect(patchBodies).toHaveLength(1))

      // 仅 PATCH 了发生变化的 title，未覆盖 solution
      expect(patchBodies[0]).toEqual({ title: '新标题' })

      // 请求在途继续修改 problem
      setInputValue(host.querySelector<HTMLTextAreaElement>('#board-problem')!, '在途新问题')
      await nextTick()

      resolvePatch()
      await vi.waitFor(() =>
        expect(host.querySelector<HTMLTextAreaElement>('#board-solution')!.value).toBe('另一窗口新方案'),
      )
      // 在途修改保留且依然标记脏；保存第二次后完全 clean
      expect(host.querySelector<HTMLTextAreaElement>('#board-problem')!.value).toBe('在途新问题')
      expect(host.querySelector('.dirty-dot')).toBeTruthy()

      findButton(host, '保存修改').click()
      await vi.waitFor(() => expect(patchBodies).toHaveLength(2))
      expect(patchBodies[1]).toEqual({ problem: '在途新问题' })
      resolvePatch()
      await vi.waitFor(() => expect(host.querySelector('.dirty-dot')).toBeNull())
      expect(findButton(host, '保存修改').disabled).toBe(true)
    } finally {
      app.unmount()
    }
  })

  it('prevents duplicate POST on rapid Ctrl+S and syncs search box when create clears q', async () => {
    const items: BoardItem[] = []
    let postCount = 0
    let resolvePost!: () => void

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => {
        const method = init?.method || 'GET'
        if (method === 'POST' && url === '/api/board/items') {
          postCount += 1
          const body = JSON.parse(String(init?.body || '{}')) as { title: string }
          await new Promise<void>((r) => {
            resolvePost = r
          })
          const created = makeItem({ id: `new-${postCount}`, title: body.title })
          items.unshift(created)
          return { ok: true, status: 201, json: async () => ({ item: created }) }
        }
        return { ok: true, status: 200, json: async () => ({ items: [...items], counts: makeCounts(items) }) }
      }),
    )

    const { app, host } = await mountBoardApp()
    try {
      await vi.waitFor(() => expect(host.querySelector('.board-view')).toBeTruthy())

      // 先输入搜索词，再打开新建并连按两次 Ctrl+S
      const searchBox = host.querySelector<HTMLInputElement>('.search-box input')!
      setInputValue(searchBox, '旧关键词')
      await new Promise((r) => setTimeout(r, 260))

      findButton(host, '+ 新建记录').click()
      await nextTick()
      setInputValue(host.querySelector<HTMLInputElement>('#board-title')!, '快捷键创建')
      await nextTick()

      const editor = host.querySelector<HTMLElement>('.editor-panel')!
      editor.dispatchEvent(new KeyboardEvent('keydown', { key: 's', ctrlKey: true, bubbles: true }))
      editor.dispatchEvent(new KeyboardEvent('keydown', { key: 's', ctrlKey: true, bubbles: true }))
      await nextTick()
      expect(postCount).toBe(1)

      resolvePost()
      await vi.waitFor(() => expect(searchBox.value).toBe(''))
      expect(host.querySelector<HTMLInputElement>('#board-title')!.value).toBe('快捷键创建')
    } finally {
      app.unmount()
    }
  })

  it('drops stale context responses on item switch, matches exact frontier session_key, and rolls back failed checkbox', async () => {
    const itemA = makeItem({ id: 'a', title: 'A', session_id: 'a-sess', turn_id: 'a-turn' })
    const itemB = makeItem({ id: 'b', title: 'B', session_id: 'b-sess', turn_id: 'b-turn' })
    let resolveSessions!: () => void
    let failPatch = false

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => {
        const method = init?.method || 'GET'
        if (url === '/api/sessions') {
          await new Promise<void>((r) => {
            resolveSessions = r
          })
          return {
            ok: true,
            status: 200,
            json: async () => ({
              sessions: [
                { session_key: 'agent:main:qq:dm:999:personal', session_id: 'qq-sess', channel: 'qq' },
                { session_key: 'agent:main:frontier:dm:web:user:web-user', session_id: 'web-sess', channel: 'frontier' },
              ],
            }),
          }
        }
        if (method === 'PATCH' && failPatch) {
          return { ok: false, status: 500, json: async () => ({ error: 'server error' }) }
        }
        return {
          ok: true,
          status: 200,
          json: async () => ({ items: [itemA, itemB], counts: makeCounts([itemA, itemB]) }),
        }
      }),
    )

    const { app, host, pinia } = await mountBoardApp()
    try {
      await vi.waitFor(() => expect(host.querySelectorAll('.todo-row')).toHaveLength(2))

      // 切到 B 发起带入上下文，响应返回前切回 A -> 迟到响应不能污染 A
      host.querySelectorAll<HTMLElement>('.todo-row')[1].click()
      await nextTick()
      findButton(host, '带入当前会话/轮次').click()
      await nextTick()

      host.querySelectorAll<HTMLElement>('.todo-row')[0].click()
      await nextTick()
      resolveSessions()
      await nextTick()
      await nextTick()
      const ctxInputs = host.querySelectorAll<HTMLInputElement>('.context-inputs input')
      expect(ctxInputs[0].value).toBe('a-sess')
      expect(ctxInputs[1].value).toBe('a-turn')

      // 在 A 重新带入（回退 /api/sessions）-> 精准选中 frontier 会话 web-sess，并清空旧 turn_id
      findButton(host, '带入当前会话/轮次').click()
      await nextTick()
      resolveSessions()
      await vi.waitFor(() => expect(ctxInputs[0].value).toBe('web-sess'))
      expect(ctxInputs[1].value).toBe('')

      // 验证 /new 后新会话无轮次时也不会混拼旧轮次
      const chat = useChatStore(pinia)
      const loop = useLoopStore(pinia)
      chat.latestSessionId = 'after-new-sess'
      chat.latestTurnId = ''
      loop.syncLatestContext('after-new-sess', '')
      setInputValue(ctxInputs[1], 'stale-turn')
      findButton(host, '带入当前会话/轮次').click()
      await nextTick()
      expect(ctxInputs[0].value).toBe('after-new-sess')
      expect(ctxInputs[1].value).toBe('')

      // 勾选失败时复选框回滚为未勾选
      failPatch = true
      const checkboxB = host.querySelectorAll<HTMLInputElement>('.todo-check')[1]
      checkboxB.checked = true
      checkboxB.dispatchEvent(new Event('change', { bubbles: true }))
      await vi.waitFor(() => expect(host.querySelector('.board-error')?.textContent).toContain('server error'))
      expect(checkboxB.checked).toBe(false)
    } finally {
      app.unmount()
    }
  })

  it('syncs ObserveView memory trace filters bidirectionally with URL query', async () => {
    const seenFilters: Array<Record<string, unknown>> = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        if (url.startsWith('/api/debug/tables')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              modules: [{ id: 'trace', label: 'Trace', order: 0, traces: ['perception', 'memory'] }],
              field_groups: [],
              databases: [],
            }),
          }
        }
        if (url.startsWith('/api/debug/traces/modules')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              modules: [
                { module: 'perception', label: 'Perception', persisted: true, note: null },
                { module: 'memory', label: 'Memory', persisted: true, note: null },
              ],
            }),
          }
        }
        if (url.startsWith('/api/debug/traces?')) {
          const parsed = new URL(url, 'http://local.invalid')
          seenFilters.push(JSON.parse(parsed.searchParams.get('filters') || '{}'))
          return {
            ok: true,
            status: 200,
            json: async () => ({
              module: parsed.searchParams.get('module') || 'memory',
              persisted: true,
              note: null,
              columns: [{ name: 'turn_id', group: 'Build quality' }],
              filter_options: {},
              rows: [],
              total: 0,
              limit: 20,
              offset: 0,
            }),
          }
        }
        return { ok: true, status: 200, json: async () => ({}) }
      }),
    )

    const router = createRouter({
      history: createMemoryHistory(),
      routes: [{ path: '/observe/:module?', component: ObserveView }],
    })
    await router.push('/observe/trace?source=trace:memory&turn_id=turn-1')
    await router.isReady()
    const host = document.createElement('div')
    document.body.append(host)
    const app = createApp(ObserveView)
    app.use(createPinia())
    app.use(router)
    app.mount(host)

    try {
      await vi.waitFor(() =>
        expect(seenFilters.some((f) => f.turn_id === 'turn-1')).toBe(true),
      )

      // 手动改筛选应同步更新 URL query，刷新后不再恢复旧 turn-1
      const turnInput = host.querySelector<HTMLInputElement>('.trace-filters input')!
      setInputValue(turnInput, 'turn-2')
      host.querySelector<HTMLFormElement>('.trace-filters')!.dispatchEvent(
        new Event('submit', { bubbles: true, cancelable: true }),
      )
      await vi.waitFor(() => expect(router.currentRoute.value.query.turn_id).toBe('turn-2'))

      seenFilters.length = 0
      findButton(host, '刷新').click()
      await vi.waitFor(() => expect(seenFilters.some((f) => f.turn_id === 'turn-2')).toBe(true))
      expect(seenFilters.some((f) => f.turn_id === 'turn-1')).toBe(false)

      // 移除 URL query 后应清除旧 turn_id 过滤
      seenFilters.length = 0
      await router.push('/observe/trace?source=trace:memory')
      await vi.waitFor(() => expect(seenFilters.length).toBeGreaterThan(0))
      expect(seenFilters[seenFilters.length - 1]).toEqual({})
    } finally {
      app.unmount()
    }
  })

  it('keeps newly selected B draft when refresh GET from toggling B arrives late', async () => {
    const items = [
      makeItem({ id: 'a', title: 'A', problem: 'A问题' }),
      makeItem({ id: 'b', title: 'B', problem: 'B原始', status: 'todo' }),
    ]
    let getCount = 0
    let resolveSecondGet!: () => void

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => {
        const method = init?.method || 'GET'
        if (method === 'PATCH' && url === '/api/board/items/b') {
          items[1] = { ...items[1], status: 'done', updated_at: items[1].updated_at + 100 }
          return { ok: true, status: 200, json: async () => ({ item: items[1] }) }
        }
        getCount += 1
        if (getCount === 2) {
          await new Promise<void>((r) => {
            resolveSecondGet = r
          })
        }
        return { ok: true, status: 200, json: async () => ({ items: [...items], counts: makeCounts(items) }) }
      }),
    )

    const { app, host } = await mountBoardApp()
    try {
      await vi.waitFor(() => expect(host.querySelectorAll('.todo-row')).toHaveLength(2))
      // 当前选中 A；勾选 B 触发 PATCH + 延迟刷新 GET
      const checkboxB = host.querySelectorAll<HTMLInputElement>('.todo-check')[1]
      checkboxB.checked = true
      checkboxB.dispatchEvent(new Event('change', { bubbles: true }))
      await vi.waitFor(() => expect(getCount).toBe(2))

      // 在第二次 GET 返回前切到 B 并输入正文
      host.querySelectorAll<HTMLElement>('.todo-row')[1].click()
      await nextTick()
      const problemEl = host.querySelector<HTMLTextAreaElement>('#board-problem')!
      setInputValue(problemEl, 'B在途新正文')
      await nextTick()

      // 延迟 GET 返回后不能抢回 A，且 B 的新正文完好保留
      resolveSecondGet()
      await nextTick()
      await nextTick()
      expect(host.querySelector<HTMLInputElement>('#board-title')!.value).toBe('B')
      expect(host.querySelector<HTMLTextAreaElement>('#board-problem')!.value).toBe('B在途新正文')
    } finally {
      app.unmount()
    }
  })

  it('disables form during save, rebases in-flight create edits, and relaxes status filter when saving A as done', async () => {
    const items = [
      makeItem({ id: 'a', title: 'A', status: 'todo', solution: '旧方案' }),
      makeItem({ id: 'b', title: 'B', status: 'todo' }),
    ]
    let resolvePost!: () => void
    let resolvePatch!: () => void

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => {
        const method = init?.method || 'GET'
        if (method === 'POST' && url === '/api/board/items') {
          const body = JSON.parse(String(init?.body || '{}')) as Record<string, string>
          await new Promise<void>((r) => {
            resolvePost = r
          })
          const created = makeItem({
            id: 'c',
            title: body.title,
            problem: body.problem || '',
            status: 'todo',
          })
          items.unshift(created)
          return { ok: true, status: 201, json: async () => ({ item: created }) }
        }
        if (method === 'PATCH' && url === '/api/board/items/a') {
          const body = JSON.parse(String(init?.body || '{}')) as Partial<BoardItem>
          await new Promise<void>((r) => {
            resolvePatch = r
          })
          const idx = items.findIndex((x) => x.id === 'a')
          items[idx] = { ...items[idx], ...body, updated_at: items[idx].updated_at + 500 }
          return { ok: true, status: 200, json: async () => ({ item: items[idx] }) }
        }
        const parsed = new URL(url, 'http://local.invalid')
        const statusFilter = parsed.searchParams.get('status')
        const filtered = statusFilter ? items.filter((x) => x.status === statusFilter) : [...items]
        return {
          ok: true,
          status: 200,
          json: async () => ({ items: filtered, counts: makeCounts(items) }),
        }
      }),
    )

    const { app, host } = await mountBoardApp()
    try {
      await vi.waitFor(() => expect(host.querySelectorAll('.todo-row')).toHaveLength(2))

      // 1) 新建 POST 期间 fieldset 被禁用，且即便程序化补写正文也不会在创建完成时丢失
      findButton(host, '+ 新建记录').click()
      await nextTick()
      setInputValue(host.querySelector<HTMLInputElement>('#board-title')!, '新条目 C')
      await nextTick()
      findButton(host, '创建记录').click()
      await nextTick()
      expect(host.querySelector<HTMLFieldSetElement>('.editor-body-fieldset')!.disabled).toBe(true)
      setInputValue(host.querySelector<HTMLTextAreaElement>('#board-problem')!, 'POST 期间补写')
      await nextTick()
      resolvePost()
      await vi.waitFor(() => expect(host.querySelector<HTMLFieldSetElement>('.editor-body-fieldset')!.disabled).toBe(false))
      expect(host.querySelector<HTMLTextAreaElement>('#board-problem')!.value).toBe('POST 期间补写')
      expect(host.querySelector('.dirty-dot')).toBeTruthy()

      // 2) 在 todo 筛选下选中 A，改为 done 保存；筛选自动放宽不误切 B，且在途补写方案得以保留
      vi.spyOn(window, 'confirm').mockReturnValue(true)
      findButton(host.querySelector('.filter-bar')!, '待处理 3').click()
      await vi.waitFor(() => expect(host.querySelectorAll('.todo-row')).toHaveLength(3))
      const rowA = [...host.querySelectorAll<HTMLElement>('.todo-row')].find((r) =>
        r.textContent?.includes('A'),
      )!
      rowA.click()
      await nextTick()
      const statusSelect = host.querySelector<HTMLSelectElement>('.editor-header select')!
      statusSelect.value = 'done'
      statusSelect.dispatchEvent(new Event('change', { bubbles: true }))
      await nextTick()
      findButton(host, '保存修改').click()
      await nextTick()
      setInputValue(host.querySelector<HTMLTextAreaElement>('#board-solution')!, 'PATCH 期间补写方案')
      await nextTick()
      resolvePatch()
      await vi.waitFor(() => expect(host.querySelector<HTMLFieldSetElement>('.editor-body-fieldset')!.disabled).toBe(false))
      expect(host.querySelector<HTMLInputElement>('#board-title')!.value).toBe('A')
      expect(host.querySelector<HTMLTextAreaElement>('#board-solution')!.value).toBe('PATCH 期间补写方案')
      expect(host.querySelector('.dirty-dot')).toBeTruthy()
    } finally {
      app.unmount()
    }
  })

  it('uses latest matching SSE context over older HTTP chat context and preserves manual edits during sessions lookup', async () => {
    const itemA = makeItem({ id: 'a', title: 'A', session_id: '', turn_id: '' })
    let resolveSessions!: () => void

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        if (url === '/api/sessions') {
          await new Promise<void>((r) => {
            resolveSessions = r
          })
          return {
            ok: true,
            status: 200,
            json: async () => ({
              sessions: [
                { session_key: 'agent:main:frontier:dm:web:user:web-user', session_id: 'late-sess', channel: 'frontier' },
              ],
            }),
          }
        }
        return { ok: true, status: 200, json: async () => ({ items: [itemA], counts: makeCounts([itemA]) }) }
      }),
    )

    const { app, host, pinia } = await mountBoardApp()
    try {
      await vi.waitFor(() => expect(host.querySelectorAll('.todo-row')).toHaveLength(1))
      const ctxInputs = host.querySelectorAll<HTMLInputElement>('.context-inputs input')

      // 等待 /api/sessions 期间手填 session_id，迟到响应不得覆盖手填值
      findButton(host, '带入当前会话/轮次').click()
      await nextTick()
      setInputValue(ctxInputs[0], 'manual-sess')
      await nextTick()
      resolveSessions()
      await vi.waitFor(() =>
        expect(
          [...host.querySelectorAll<HTMLButtonElement>('button')].some(
            (btn) => btn.textContent?.trim() === '带入当前会话/轮次' && !btn.disabled,
          ),
        ).toBe(true),
      )
      expect(ctxInputs[0].value).toBe('manual-sess')

      // 上一轮 HTTP 返回 s1/t1 后，另一标签或本页新一轮发出同键 SSE s2/t2 -> 应带入更新的 s2/t2
      const chat = useChatStore(pinia)
      const loop = useLoopStore(pinia)
      chat.latestSessionId = 's1'
      chat.latestTurnId = 't1'
      loop.ingest({
        type: 'turn_start',
        session_key: 'agent:main:frontier:dm:web:user:web-user',
        session_id: 's2',
        turn_id: 't2',
      })
      findButton(host, '带入当前会话/轮次').click()
      await nextTick()
      expect(ctxInputs[0].value).toBe('s2')
      expect(ctxInputs[1].value).toBe('t2')
    } finally {
      app.unmount()
    }
  })

  it('cancels pending search debounce when quick-adding from empty q within 220ms', async () => {
    const items: BoardItem[] = []
    const seenUrls: string[] = []

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => {
        const method = init?.method || 'GET'
        seenUrls.push(`${method} ${url}`)
        if (method === 'POST' && url === '/api/board/items') {
          const body = JSON.parse(String(init?.body || '{}')) as { title: string }
          const created = makeItem({ id: 'fast-1', title: body.title })
          items.unshift(created)
          return { ok: true, status: 201, json: async () => ({ item: created }) }
        }
        return { ok: true, status: 200, json: async () => ({ items: [...items], counts: makeCounts(items) }) }
      }),
    )

    const { app, host } = await mountBoardApp()
    try {
      await vi.waitFor(() => expect(seenUrls.length).toBeGreaterThan(0))
      const searchBox = host.querySelector<HTMLInputElement>('.search-box input')!
      const quickInput = host.querySelector<HTMLInputElement>('.quick-input')!

      // 原 q 为空，输入搜索词后在 220ms 防抖到期前立刻快速创建
      setInputValue(searchBox, 'unmatched-term')
      setInputValue(quickInput, '刚随手记的新项')
      await nextTick()
      host.querySelector<HTMLFormElement>('.quick-add')!.dispatchEvent(
        new Event('submit', { bubbles: true, cancelable: true }),
      )
      await vi.waitFor(() => expect(host.querySelector<HTMLInputElement>('#board-title')?.value).toBe('刚随手记的新项'))
      expect(searchBox.value).toBe('')

      // 等超过 220ms，过期搜索定时器绝不能再触发
      await new Promise((r) => setTimeout(r, 280))
      expect(seenUrls.some((u) => u.includes('q=unmatched-term'))).toBe(false)
      expect(host.querySelector<HTMLInputElement>('#board-title')!.value).toBe('刚随手记的新项')
    } finally {
      app.unmount()
    }
  })

  it('locks existing editor during filter GET load while keeping create mode editable', async () => {
    const items = [
      makeItem({ id: 'a', kind: 'badcase', title: 'Badcase A' }),
      makeItem({ id: 'b', kind: 'idea', title: 'Idea B' }),
    ]
    let resolveIdeaGet!: () => void
    let getIdx = 0

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        getIdx += 1
        if (url.includes('kind=idea')) {
          await new Promise<void>((r) => {
            resolveIdeaGet = r
          })
          return {
            ok: true,
            status: 200,
            json: async () => ({ items: [items[1]], counts: makeCounts([items[1]]) }),
          }
        }
        return {
          ok: true,
          status: 200,
          json: async () => ({ items: [...items], counts: makeCounts(items) }),
        }
      }),
    )

    const { app, host } = await mountBoardApp()
    try {
      await vi.waitFor(() => expect(host.querySelectorAll('.todo-row')).toHaveLength(2))
      expect(getIdx).toBe(1)
      expect(host.querySelector<HTMLFieldSetElement>('.editor-body-fieldset')!.disabled).toBe(false)

      // 筛选触发延迟 GET 期间，已有记录编辑区必须禁用，防止加载中途输入后切项丢稿
      findButton(host.querySelector('.filter-bar')!, '想法').click()
      await nextTick()
      expect(host.querySelector<HTMLFieldSetElement>('.editor-body-fieldset')!.disabled).toBe(true)

      resolveIdeaGet()
      await vi.waitFor(() => expect(host.querySelector<HTMLInputElement>('#board-title')?.value).toBe('Idea B'))
      expect(host.querySelector<HTMLFieldSetElement>('.editor-body-fieldset')!.disabled).toBe(false)
    } finally {
      app.unmount()
    }
  })

  it('ignores stale HTTP chat reply when newer SSE arrived and prefers SSE arrived during sessions lookup', async () => {
    const itemA = makeItem({ id: 'a', title: 'A', session_id: '', turn_id: '' })
    let resolveChat!: () => void
    let resolveSessions!: () => void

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
            json: async () => ({ reply: 'old reply', session_id: 's1', turn_id: 't1' }),
          }
        }
        if (url === '/api/sessions') {
          await new Promise<void>((r) => {
            resolveSessions = r
          })
          return {
            ok: true,
            status: 200,
            json: async () => ({
              sessions: [
                { session_key: 'agent:main:frontier:dm:web:user:web-user', session_id: 'old-http-sess', channel: 'frontier' },
              ],
            }),
          }
        }
        return { ok: true, status: 200, json: async () => ({ items: [itemA], counts: makeCounts([itemA]) }) }
      }),
    )

    const { app, host, pinia } = await mountBoardApp()
    try {
      await vi.waitFor(() => expect(host.querySelectorAll('.todo-row')).toHaveLength(1))
      const chat = useChatStore(pinia)
      const loop = useLoopStore(pinia)
      const ctxInputs = host.querySelectorAll<HTMLInputElement>('.context-inputs input')

      // 1) /api/sessions 查询途中收到新 SSE s2/t2 -> 优先采用 s2/t2 而非旧 sessions 结果
      findButton(host, '带入当前会话/轮次').click()
      await nextTick()
      loop.ingest({
        type: 'turn_start',
        session_key: 'agent:main:frontier:dm:web:user:web-user',
        session_id: 's2',
        turn_id: 't2',
      })
      resolveSessions()
      await vi.waitFor(() => expect(ctxInputs[0].value).toBe('s2'))
      expect(ctxInputs[1].value).toBe('t2')

      // 2) 发起 chat 请求，期间 SSE 先推 s1/t1 再推更新的 s3/t3 -> 迟到的 s1/t1 HTTP 回复不得覆盖 s3/t3
      const chatPromise = chat.submitUserText('hello')
      loop.ingest({
        type: 'turn_start',
        session_key: 'agent:main:frontier:dm:web:user:web-user',
        session_id: 's1',
        turn_id: 't1',
      })
      loop.ingest({
        type: 'turn_start',
        session_key: 'agent:main:frontier:dm:web:user:web-user',
        session_id: 's3',
        turn_id: 't3',
      })
      resolveChat()
      await chatPromise
      expect(loop.latestSessionId).toBe('s3')
      expect(loop.latestTurnId).toBe('t3')
    } finally {
      app.unmount()
    }
  })

  it('protects quick-add input and respects manual selection change during in-flight PATCH and POST', async () => {
    const items = [
      makeItem({ id: 'a', title: 'A', status: 'todo' }),
      makeItem({ id: 'b', title: 'B', status: 'todo' }),
    ]
    let resolvePatch!: () => void
    let resolvePost!: () => void

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => {
        const method = init?.method || 'GET'
        if (method === 'PATCH' && url === '/api/board/items/a') {
          const body = JSON.parse(String(init?.body || '{}')) as Partial<BoardItem>
          await new Promise<void>((r) => {
            resolvePatch = r
          })
          items[0] = { ...items[0], ...body, updated_at: items[0].updated_at + 100 }
          return { ok: true, status: 200, json: async () => ({ item: items[0] }) }
        }
        if (method === 'POST' && url === '/api/board/items') {
          const body = JSON.parse(String(init?.body || '{}')) as { title: string }
          await new Promise<void>((r) => {
            resolvePost = r
          })
          const created = makeItem({ id: 'c', title: body.title, status: 'todo' })
          items.unshift(created)
          return { ok: true, status: 201, json: async () => ({ item: created }) }
        }
        return { ok: true, status: 200, json: async () => ({ items: [...items], counts: makeCounts(items) }) }
      }),
    )
    vi.spyOn(window, 'confirm').mockReturnValue(true)

    const { app, host } = await mountBoardApp()
    try {
      await vi.waitFor(() => expect(host.querySelectorAll('.todo-row')).toHaveLength(2))

      // 1) 保存 A 的 PATCH 期间手动切到 B -> PATCH 完成后应留在 B，不被强选回 A
      setInputValue(host.querySelector<HTMLInputElement>('#board-title')!, 'A 改名')
      await nextTick()
      findButton(host, '保存修改').click()
      await nextTick()
      host.querySelectorAll<HTMLElement>('.todo-row')[1].click()
      await nextTick()
      resolvePatch()
      await vi.waitFor(() => expect(host.querySelector<HTMLFieldSetElement>('.editor-body-fieldset')!.disabled).toBe(false))
      expect(host.querySelector<HTMLInputElement>('#board-title')?.value).toBe('B')

      // 2) 快速添加 POST 期间输入框被禁用；即使程序化改写第二条文本也不会被清空；且期间手动选 A 不被新项抢走
      const quickInput = host.querySelector<HTMLInputElement>('.quick-input')!
      setInputValue(quickInput, '第一条快速记录')
      await nextTick()
      host.querySelector<HTMLFormElement>('.quick-add')!.dispatchEvent(
        new Event('submit', { bubbles: true, cancelable: true }),
      )
      await nextTick()
      expect(quickInput.disabled).toBe(true)
      setInputValue(quickInput, '第二条未提交文本')
      host.querySelectorAll<HTMLElement>('.todo-row')[0].click()
      await nextTick()
      resolvePost()
      await vi.waitFor(() => expect(quickInput.disabled).toBe(false))
      expect(quickInput.value).toBe('第二条未提交文本')
      expect(host.querySelector<HTMLInputElement>('#board-title')!.value).toBe('A 改名')
    } finally {
      app.unmount()
    }
  })
})
