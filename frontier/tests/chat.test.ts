import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { resetSession, sendChat } from '../src/api/chat'
import { useChatStore } from '../src/stores/chat'

beforeEach(() => { setActivePinia(createPinia()) })
afterEach(() => { vi.unstubAllGlobals() })

function respond(data: unknown, status = 200) {
  const fetchMock = vi.fn(async (_url: string, _init: RequestInit) => ({
    ok: status === 200, status, json: async () => data,
  }))
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

it('posts chat and reset with the same explicit identity', async () => {
  const fetchMock = respond({ reply: 'ok' })
  const identity = { chatId: 'room-1', userId: 'alice' }
  await sendChat({ ...identity, text: '你好' })
  await resetSession(identity)
  expect(fetchMock.mock.calls.map(([url, init]) => {
    expect(init.method).toBe('POST')
    expect(init.headers).toEqual({ 'Content-Type': 'application/json' })
    return [url, JSON.parse(String(init.body))]
  })).toEqual([
    ['/api/chat', { text: '你好', chat_id: 'room-1', user_id: 'alice' }],
    ['/api/reset', { chat_id: 'room-1', user_id: 'alice' }],
  ])
})

it('ignores blank and concurrent messages and releases the sending state', async () => {
  const chat = useChatStore()
  const fetchMock = respond({ reply: 'pong', error: null })
  await chat.submitUserText('  ')
  const pending = chat.submitUserText(' ping ')
  expect(chat.sending).toBe(true)
  await chat.submitUserText('duplicate')
  await pending
  expect(fetchMock).toHaveBeenCalledTimes(1)
  expect(chat.messages.map(m => [m.role, m.text])).toEqual([['user', 'ping'], ['ai', 'pong']])
  expect(chat.sending).toBe(false)
})

it('only confirms a successful reset', async () => {
  const chat = useChatStore()
  respond({ reply: '已新开会话 session_id=abc' })
  await chat.newSession()
  expect(chat.messages[0].role).toBe('ai')
  expect(chat.messages[0].text).toContain('已新开会话')
})

it.each([
  [200, { reply: '', error: '等待 Agent 回复超时' }, '等待 Agent 回复超时'],
  [401, { error: 'unauthorized' }, 'unauthorized'],
  [200, null, '响应异常'],
  [200, {}, '响应异常'],
  [200, { reply: 123 }, '响应异常'],
  [200, { reply: 'ok', error: {} }, '响应异常'],
  [200, { reply: ' ' }, '响应异常'],
] as const)('rejects failed or malformed chat and reset responses (%i, %j)', async (status, body, message) => {
  const chat = useChatStore()
  respond(body, status)
  await chat.submitUserText('ping')
  expect(chat.sending).toBe(false)
  await chat.newSession()
  expect(chat.messages.map(m => m.role)).toEqual(['user', 'error', 'error'])
  for (const { text } of chat.messages.slice(1)) {
    expect(text).toContain(message)
    expect(text).not.toContain('无法连接')
  }
})

it('reports connection failures and allows another send', async () => {
  const chat = useChatStore()
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('offline')))
  await chat.submitUserText('ping')
  expect(chat.sending).toBe(false)
  expect(chat.messages[1].text).toContain('无法连接')
  respond({ reply: 'pong' })
  await chat.submitUserText('retry')
  expect(chat.messages.at(-1)?.text).toBe('pong')
})
