import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import config from '@/config'
import { openEventStream, type EventStreamHandle } from '@/api/events'
import { mapEmit } from '@/utils/emitMapper'
import type { LoopEvent, LoopTurnCard } from '@/types/events'

export const useLoopStore = defineStore('loop', () => {
  const turns = ref(new Map<string, LoopTurnCard>())
  const turnOrder = ref<string[]>([])
  const latestSessionId = ref('')
  const latestTurnId = ref('')
  const sseContextVersion = ref(0)
  let httpSeqCounter = 0
  let appliedHttpSeq = 0
  let stream: EventStreamHandle | null = null

  const expectedSessionKey = computed(() =>
    config.userId
      ? `agent:main:frontier:dm:${config.chatId}:user:${config.userId}`
      : `agent:main:frontier:dm:${config.chatId}`,
  )

  const turnList = computed(() =>
    turnOrder.value.map((id) => turns.value.get(id)).filter(Boolean) as LoopTurnCard[],
  )

  function ingest(event: LoopEvent) {
    const turnId = event.turn_id || 'misc'
    const matchesCurrentSession =
      !event.session_key || event.session_key === expectedSessionKey.value
    if (matchesCurrentSession) {
      let updated = false
      if (event.session_id) {
        if (event.session_id !== latestSessionId.value) {
          latestSessionId.value = event.session_id
          latestTurnId.value = ''
          updated = true
        }
        if (event.turn_id && event.turn_id !== 'misc' && event.turn_id !== latestTurnId.value) {
          latestTurnId.value = event.turn_id
          updated = true
        }
      } else if (event.turn_id && event.turn_id !== 'misc' && event.turn_id !== latestTurnId.value) {
        latestTurnId.value = event.turn_id
        updated = true
      }
      if (updated) sseContextVersion.value += 1
    }
    if (!turns.value.has(turnId)) {
      const next = new Map(turns.value)
      next.set(turnId, {
        turnId,
        sessionId: event.session_id || undefined,
        createdAt: event.created_at || Date.now() / 1000,
        open: true,
        steps: [],
      })
      turns.value = next
      turnOrder.value = [...turnOrder.value, turnId]
      while (turnOrder.value.length > config.loopMaxTurns) {
        const oldest = turnOrder.value.shift()
        if (!oldest) break
        const trimmed = new Map(turns.value)
        trimmed.delete(oldest)
        turns.value = trimmed
      }
    }
    const card = turns.value.get(turnId)
    if (!card) return
    if (event.session_id && !card.sessionId) card.sessionId = event.session_id
    card.steps.push({
      id: event.event_id || `${turnId}-${card.steps.length}`,
      ...mapEmit(event),
    })
    if (event.type === 'turn_end' || event.type === 'turn_error') {
      card.open = true
    }
    turns.value = new Map(turns.value)
  }

  function clear() {
    turns.value = new Map()
    turnOrder.value = []
  }

  function nextHttpContextSeq(): number {
    httpSeqCounter += 1
    return httpSeqCounter
  }

  function syncLatestContext(sessionId: string, turnId: string) {
    latestSessionId.value = sessionId
    latestTurnId.value = turnId
  }

  /**
   * 合并 HTTP（/api/chat 或 /api/reset）上下文：
   * - 按发起序号 httpSeq 保证更晚发起的请求胜出、迟到的早期请求被丢弃；
   * - 按独立 sseContextVersion 保证请求期间新到达的同键 SSE 不被旧 HTTP 逆序覆盖。
   */
  function applyHttpContext(
    httpSeq: number,
    startSseVersion: number,
    sessionId: string,
    turnId: string,
  ) {
    if (httpSeq < appliedHttpSeq) return
    if (sseContextVersion.value === startSseVersion) {
      appliedHttpSeq = httpSeq
      if (sessionId) {
        latestSessionId.value = sessionId
        latestTurnId.value = turnId
      } else if (turnId) {
        latestTurnId.value = turnId
      } else {
        latestSessionId.value = ''
        latestTurnId.value = ''
      }
      return
    }
    // 期间虽有同键 SSE，但若仍停留在同一 session 且尚缺 turnId，允许补齐该 session 的 turnId
    if (sessionId && sessionId === latestSessionId.value && turnId && !latestTurnId.value) {
      appliedHttpSeq = httpSeq
      latestTurnId.value = turnId
    }
  }

  function clearLatestContext() {
    syncLatestContext('', '')
  }

  function start() {
    stop()
    stream = openEventStream({ onEvent: ingest })
  }

  function stop() {
    if (stream) {
      stream.close()
      stream = null
    }
  }

  return {
    turnList,
    latestSessionId,
    latestTurnId,
    sseContextVersion,
    ingest,
    clear,
    nextHttpContextSeq,
    syncLatestContext,
    applyHttpContext,
    clearLatestContext,
    start,
    stop,
  }
})
