/** 任务看板（Badcase / 想法记录）前端类型与中文展示常量。 */

export type BoardItemKind = 'badcase' | 'idea'
export type BoardItemStatus = 'todo' | 'in_progress' | 'to_verify' | 'done'
export type BoardItemPriority = 'low' | 'medium' | 'high'
export type BoardViewMode = 'list' | 'kanban'

export interface BoardItem {
  id: string
  kind: BoardItemKind
  status: BoardItemStatus
  priority: BoardItemPriority
  title: string
  problem: string
  solution: string
  evaluation: string
  tags: string[]
  session_id: string
  turn_id: string
  created_at: number
  updated_at: number
  completed_at: number | null
}

export interface BoardCounts {
  all: number
  todo: number
  in_progress: number
  to_verify: number
  done: number
}

export interface BoardFilters {
  kind: '' | BoardItemKind
  status: '' | BoardItemStatus
  priority: '' | BoardItemPriority
  tag: string
  q: string
}

export interface BoardListResponse {
  items: BoardItem[]
  counts: BoardCounts
}

export interface BoardItemCreateInput {
  title: string
  kind?: BoardItemKind
  status?: BoardItemStatus
  priority?: BoardItemPriority
  problem?: string
  solution?: string
  evaluation?: string
  tags?: string[]
  session_id?: string
  turn_id?: string
}

export interface BoardItemPatchInput {
  title?: string
  kind?: BoardItemKind
  status?: BoardItemStatus
  priority?: BoardItemPriority
  problem?: string
  solution?: string
  evaluation?: string
  tags?: string[]
  session_id?: string
  turn_id?: string
}

export interface ActiveSessionSummary {
  session_key: string
  session_id: string
  channel: string
  author_id: string
  last_active_at: number
  message_count: number
}

export const BOARD_KINDS: Array<{ value: BoardItemKind; label: string }> = [
  { value: 'badcase', label: 'Badcase' },
  { value: 'idea', label: '想法' },
]

export const BOARD_STATUSES: Array<{ value: BoardItemStatus; label: string }> = [
  { value: 'todo', label: '待处理' },
  { value: 'in_progress', label: '处理中' },
  { value: 'to_verify', label: '待测评' },
  { value: 'done', label: '已完成' },
]

export const BOARD_PRIORITIES: Array<{ value: BoardItemPriority; label: string }> = [
  { value: 'high', label: '高' },
  { value: 'medium', label: '中' },
  { value: 'low', label: '低' },
]

export const SUGGESTED_BOARD_TAGS = [
  'memory',
  'perception',
  'action',
  'prompt',
  'tool',
  'frontend',
]

export const KIND_LABEL: Record<BoardItemKind, string> = {
  badcase: 'Badcase',
  idea: '想法',
}

export const STATUS_LABEL: Record<BoardItemStatus, string> = {
  todo: '待处理',
  in_progress: '处理中',
  to_verify: '待测评',
  done: '已完成',
}

export const PRIORITY_LABEL: Record<BoardItemPriority, string> = {
  high: '高',
  medium: '中',
  low: '低',
}
