import client from './client'

export type RagMode = 'standard' | 'agentic'
export type ExternalToolName = 'web_search' | 'code_interpreter'

export interface ChatRequest {
  question: string
  kb_id?: number | null
  session_id?: string | null
  strategy?: 'auto' | 'dense' | 'sparse' | 'hybrid'
  top_k?: number
  stream?: boolean
  rag_mode?: RagMode
  retrieval_backend?: string
  allowed_tools?: ExternalToolName[]
}

export interface Source {
  index: number
  chunk_id: string
  filename: string
  page: number | null
  snippet: string
  source_type?: 'kb' | 'web' | 'code'
  url?: string | null
  execution_id?: string | null
  code_hash?: string | null
  derived_from?: string[] | null
}

export interface Claim {
  claim_id: string
  text: string
  citations: string[]
  confidence: number
}

export interface Citation {
  citation_id: string
  document_id: number | string | null
  document_version: number | null
  content_hash: string
  chunk_id: string
  filename: string
  page: number | null
  start_char: number
  end_char: number
  quote: string
  retrieval_score: number
  rerank_score: number
  section?: string | null
  neighbor?: boolean
  source_type?: 'kb' | 'web' | 'code'
  url?: string | null
  title?: string | null
  retrieved_at?: string | null
  execution_id?: string | null
  code_hash?: string | null
  derived_from?: string[] | null
}

export interface AnswerTrace {
  claims: Claim[]
  citations: Citation[]
  answer_mode: 'faq' | 'extractive' | 'structured' | 'abstain' | 'conversational'
}

export interface AgentTraceEvent {
  round: number
  tool: string
  query: string
  reason: string
  result_count: number
  elapsed_ms: number
  status: 'success' | 'error'
  error?: string
  execution_id?: string | null
  security_summary?: string
}

export interface AgentMetrics {
  rounds: number
  tool_calls: number
  tool_elapsed_ms: number
  total_elapsed_ms?: number
}

export interface ChatResponse {
  session_id: string
  answer: string
  sources: Source[]
  claims: Claim[]
  citations: Citation[]
  answer_mode: AnswerTrace['answer_mode']
  rewritten_query?: string
  model: string
  rag_mode: RagMode
  retrieval_backend: string
  agent_trace: AgentTraceEvent[]
  agent_metrics: AgentMetrics
}

export interface SessionInfo {
  session_id: string
  title: string
  message_count: number
  created_at: string
  rag_mode: RagMode
  retrieval_backend: string
}

export interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  metadata?: {
    sources?: Source[]
    claims?: Claim[]
    citations?: Citation[]
    answer_mode?: AnswerTrace['answer_mode']
    rag_mode?: RagMode
    retrieval_backend?: string
    agent_trace?: AgentTraceEvent[]
    agent_metrics?: AgentMetrics
  }
}

export interface HistoryResponse {
  session_id: string
  kb_id: number
  rag_mode: RagMode
  retrieval_backend: string
  messages: ChatMessage[]
}

// 非流式对话
export async function sendMessage(req: ChatRequest): Promise<ChatResponse> {
  const res = await client.post('/api/chat', { ...req, stream: false })
  return res.data
}

// 获取会话列表
export async function listSessions(kbId?: number): Promise<SessionInfo[]> {
  const params = kbId ? { kb_id: kbId } : {}
  const res = await client.get('/api/chat/sessions', { params })
  return res.data
}

// 获取会话历史
export async function getHistory(sessionId: string): Promise<HistoryResponse> {
  const res = await client.get(`/api/chat/history/${sessionId}`)
  return res.data
}

// 删除会话
export async function deleteSession(sessionId: string): Promise<void> {
  await client.delete(`/api/chat/history/${sessionId}`)
}

// SSE 流式对话
export async function streamChat(
  req: ChatRequest,
  onToken: (token: string) => void,
  onSources: (sources: Source[]) => void,
  onTrace: (trace: AnswerTrace) => void,
  onAgent: (event: AgentTraceEvent) => void,
  onSession: (sessionId: string) => void,
  onDone: () => void,
  onError: (err: Error) => void,
  signal?: AbortSignal
): Promise<void> {
  const token = localStorage.getItem('access_token')
  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify({ ...req, stream: true }),
      signal,
    })

    if (response.status === 401) {
      localStorage.removeItem('access_token')
      window.location.href = '/login'
      return
    }

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`)
    }

    // 从响应头获取 session_id
    const sid = response.headers.get('x-session-id')
    if (sid) onSession(sid)

    const reader = response.body!.getReader()
    const decoder = new TextDecoder()
    let buffer = ''

    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() || ''

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue
        const data = line.slice(6)
        if (data === '[DONE]') {
          onDone()
          return
        }
        if (data.startsWith('[SOURCES]')) {
          try {
            const sources = JSON.parse(data.slice(9))
            onSources(sources)
          } catch { /* ignore */ }
          continue
        }
        if (data.startsWith('[TRACE]')) {
          try {
            onTrace(JSON.parse(data.slice(7)))
          } catch { /* ignore */ }
          continue
        }
        if (data.startsWith('[AGENT]')) {
          try {
            onAgent(JSON.parse(data.slice(7)))
          } catch { /* ignore */ }
          continue
        }
        onToken(data)
      }
    }
    onDone()
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') return
    onError(err instanceof Error ? err : new Error(String(err)))
  }
}

export interface AgentToolInfo {
  name: string
  description: string
  enabled: boolean
  available: boolean
  requires_authorization: boolean
  disabled_reason: string
}

export async function listAgentTools(): Promise<AgentToolInfo[]> {
  const res = await client.get('/api/chat/tools')
  return res.data
}
