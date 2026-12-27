import type {
  ActiveSessionSummary,
  BoardFilters,
  BoardItem,
  BoardItemCreateInput,
  BoardItemPatchInput,
  BoardListResponse,
} from '@/types/board'
import { request } from './client'

export async function listBoardItems(filters: Partial<BoardFilters> = {}) {
  return request<BoardListResponse>('/api/board/items', {
    query: {
      kind: filters.kind || undefined,
      status: filters.status || undefined,
      priority: filters.priority || undefined,
      tag: filters.tag?.trim() || undefined,
      q: filters.q?.trim() || undefined,
    },
  })
}

export async function createBoardItem(payload: BoardItemCreateInput) {
  return request<{ item: BoardItem }>('/api/board/items', {
    method: 'POST',
    body: payload,
  })
}

export async function updateBoardItem(id: string, patch: BoardItemPatchInput) {
  return request<{ item: BoardItem }>(`/api/board/items/${encodeURIComponent(id)}`, {
    method: 'PATCH',
    body: patch,
  })
}

export async function deleteBoardItem(id: string) {
  return request<{ deleted: boolean; id: string }>(`/api/board/items/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  })
}

export async function listActiveSessions() {
  return request<{ sessions: ActiveSessionSummary[] }>('/api/sessions')
}
