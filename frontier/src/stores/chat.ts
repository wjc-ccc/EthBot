import { defineStore } from 'pinia'
import { ref } from 'vue'
import { resetSession, sendChat } from '@/api/chat'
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
    try {
      const result = await sendChat({ text: trimmed })
      const error = chatError(result)
      if (error) addMessage('error', `发送失败：${error}`)
      else if (result.data) addMessage('ai', result.data.reply)
    } finally {
      sending.value = false
    }
  }

  async function newSession() {
    const error = chatError(await resetSession())
    if (error) {
      addMessage('error', `重开会话失败：${error}`)
      return
    }
    addMessage('ai', '已新开会话，之前的上下文已清空。')
  }

  return {
    messages,
    sending,
    addMessage,
    submitUserText,
    newSession,
  }
})
