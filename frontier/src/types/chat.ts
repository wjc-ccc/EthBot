/** chat 类型。 */

export interface ChatReply {
  reply: string
  error?: string | null
  session_id?: string | null
  turn_id?: string | null
  session_key?: string | null
}

export interface ChatMessage {
  id: string
  role: 'user' | 'ai' | 'error' | 'thinking'
  text: string
}
