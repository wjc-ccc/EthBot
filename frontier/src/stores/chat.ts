import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import { resetSession, sendChat } from '@/api/chat'
import { useLoopStore } from '@/stores/loop'
import type { ApiResult } from '@/types/api'
import type { ChatMessage, ChatReply } from '@/types/chat'

function chatError({ ok, status, data, error }: ApiResult<ChatReply>) {
  if (!ok) {
    if (status === null) return `无法连接后端：${error}`
    return error && error !== `HTTP ${status}` ? `HTTP ${status}：${error}` : `HTTP ${status}`
  }
  if (data?.error != null && typeof data.error !== 'string') return '后端响应异常'
  if (data?.error) return data.error
  if (typeof data?.reply !== 'string' || !data.reply.trim()) return '后端响应异常'
  return null
}

export const useChatStore = defineStore('chat', () => {
  const messages = ref<ChatMessage[]>([])
  const sending = ref(false)
  const loop = useLoopStore()
  // 与 loop 共用同一份按最新有效事件更新的上下文事实源，避免旧 HTTP 缓存覆盖更新的同键 SSE
  const latestSessionId = computed({
    get: () => loop.latestSessionId,
    set: (value: string) => {
      loop.syncLatestContext(value, loop.latestTurnId)
    },
  })
  const latestTurnId = computed({
    get: () => loop.latestTurnId,
    set: (value: string) => {
      loop.syncLatestContext(loop.latestSessionId, value)
    },
  })

  function addMessage(role: ChatMessage['role'], text: string) {
    messages.value.push({
      id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
      role,
      text,
    })
  }

  async function submitUserText(text: string) {
    const trimmed = String(text || '').trim()
    if (!trimmed || sending.value) return
    addMessage('user', trimmed)
    sending.value = true
    const httpSeq = loop.nextHttpContextSeq()
    const startSseVersion = loop.sseContextVersion
    try {
      const result = await sendChat({ text: trimmed })
      const sessionId = typeof result.data?.session_id === 'string' ? result.data.session_id : ''
      const turnId = typeof result.data?.turn_id === 'string' ? result.data.turn_id : ''
      if (result.ok && (sessionId || turnId)) {
        loop.applyHttpContext(httpSeq, startSseVersion, sessionId, turnId)
      }
      const error = chatError(result)
      if (error) addMessage('error', `发送失败：${error}`)
      else if (result.data) addMessage('ai', result.data.reply)
    } finally {
      sending.value = false
    }
  }

  async function newSession() {
    const httpSeq = loop.nextHttpContextSeq()
    const startSseVersion = loop.sseContextVersion
    const result = await resetSession()
    const error = chatError(result)
    if (error) {
      addMessage('error', `重开会话失败：${error}`)
      return
    }
    const nextSessionId = typeof result.data?.session_id === 'string' ? result.data.session_id : ''
    loop.applyHttpContext(httpSeq, startSseVersion, nextSessionId, '')
    addMessage('ai', '已新开会话，之前的上下文已清空。')
  }

  return {
    messages,
    sending,
    latestSessionId,
    latestTurnId,
    addMessage,
    submitUserText,
    newSession,
  }
})
