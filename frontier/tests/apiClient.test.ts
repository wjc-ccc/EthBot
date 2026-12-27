import { afterEach, describe, expect, it, vi } from 'vitest'
import { request } from '../src/api/client'

describe('api client request', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('returns ok data from successful JSON response', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ok: true,
        status: 200,
        json: async () => ({ reply: 'hi' }),
      })),
    )
    const result = await request('/api/chat', {
      method: 'POST',
      body: { text: 'ping' },
    })
    expect(result).toEqual({
      ok: true,
      data: { reply: 'hi' },
      error: null,
      status: 200,
    })
  })

  it('normalizes network failure', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new Error('Failed to fetch')
      }),
    )
    const result = await request('/api/status')
    expect(result.ok).toBe(false)
    expect(result.data).toBeNull()
    expect(result.error).toContain('Failed to fetch')
    expect(result.status).toBeNull()
  })

  it.each([400, 401, 403, 404, 500])('preserves HTTP %i and the backend error', async status => {
    const data = { error: '请求失败' }
    vi.stubGlobal('fetch', async () => ({ ok: false, status, json: async () => data }))
    expect(await request('/api/chat')).toEqual({ ok: false, status, data, error: data.error })
  })

  it('reports HTTP status for a non-JSON error response', async () => {
    vi.stubGlobal('fetch', async () => ({
      ok: false, status: 502, json: async () => { throw new SyntaxError() },
    }))
    expect(await request('/api/chat')).toEqual({ ok: false, status: 502, data: null, error: 'HTTP 502' })
  })

  it('surfaces backend error field when HTTP ok but payload has error', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ok: true,
        status: 200,
        json: async () => ({ reply: '', error: 'boom' }),
      })),
    )
    const result = await request('/api/chat', { method: 'POST', body: {} })
    expect(result.ok).toBe(true)
    expect((result.data as { error?: string })?.error).toBe('boom')
  })
})
