import { create } from 'zustand'
import type { AgentMetrics, AgentTraceEvent, AnswerTrace, Citation, Claim, RagMode, Source } from '../api/chat'

export interface Message {
  role: 'user' | 'assistant'
  content: string
  sources?: Source[]
  claims?: Claim[]
  citations?: Citation[]
  answerMode?: AnswerTrace['answer_mode']
  ragMode?: RagMode
  retrievalBackend?: string
  agentTrace?: AgentTraceEvent[]
  agentMetrics?: AgentMetrics
  feedbackType?: string
}

interface ChatState {
  // 会话
  sessionId: string | null
  messages: Message[]

  // 当前知识库
  kbId: number | null
  kbName: string
  ragMode: RagMode
  retrievalBackend: string

  // 流式状态
  streaming: boolean
  streamingAnswer: string
  streamingSources: Source[]
  streamingTrace: AnswerTrace
  streamingAgentTrace: AgentTraceEvent[]

  // actions
  setKb: (id: number | null, name: string, backend?: string) => void
  setRagMode: (mode: RagMode) => void
  restoreSessionMode: (mode: RagMode, backend: string) => void
  setSession: (id: string | null) => void
  setMessages: (msgs: Message[]) => void
  addMessage: (msg: Message) => void
  clearMessages: () => void
  markFeedback: (index: number, type: string) => void

  // 流式控制
  startStream: () => void
  appendToken: (token: string) => void
  setSources: (sources: Source[]) => void
  setTrace: (trace: AnswerTrace) => void
  addAgentEvent: (event: AgentTraceEvent) => void
  finishStream: () => void
  cancelStream: () => void
}

export const useChatStore = create<ChatState>()((set, get) => ({
  sessionId: null,
  messages: [],
  kbId: null,
  kbName: '',
  ragMode: 'standard',
  retrievalBackend: 'retrieval-pipeline',
  streaming: false,
  streamingAnswer: '',
  streamingSources: [],
  streamingTrace: { claims: [], citations: [], answer_mode: 'abstain' },
  streamingAgentTrace: [],

  setKb: (id, name, backend = 'retrieval-pipeline') => set({
    kbId: id, kbName: name, retrievalBackend: backend, sessionId: null, messages: [],
  }),

  setRagMode: (mode) => set((state) => mode === state.ragMode ? state : ({
    ragMode: mode, sessionId: null, messages: [],
  })),

  restoreSessionMode: (mode, backend) => set({ ragMode: mode, retrievalBackend: backend }),

  setSession: (id) => set({ sessionId: id }),

  setMessages: (msgs) => set({ messages: msgs }),

  addMessage: (msg) => set((s) => ({ messages: [...s.messages, msg] })),

  clearMessages: () => set({ messages: [], sessionId: null }),

  markFeedback: (index, type) =>
    set((s) => {
      const msgs = [...s.messages]
      if (msgs[index]) msgs[index] = { ...msgs[index], feedbackType: type }
      return { messages: msgs }
    }),

  startStream: () => set({ streaming: true, streamingAnswer: '', streamingSources: [],
    streamingTrace: { claims: [], citations: [], answer_mode: 'abstain' }, streamingAgentTrace: [] }),

  appendToken: (token) =>
    set((s) => ({ streamingAnswer: s.streamingAnswer + token })),

  setSources: (sources) => set({ streamingSources: sources }),
  setTrace: (trace) => set({ streamingTrace: trace }),
  addAgentEvent: (event) => set((state) => ({
    streamingAgentTrace: [...state.streamingAgentTrace, event],
  })),

  finishStream: () => {
    const { streamingAnswer, streamingSources, streamingTrace, streamingAgentTrace,
      messages, ragMode, retrievalBackend } = get()
    const agentMetrics = {
      rounds: Math.max(0, ...streamingAgentTrace.map((event) => event.round)),
      tool_calls: streamingAgentTrace.length,
      tool_elapsed_ms: streamingAgentTrace.reduce((sum, event) => sum + event.elapsed_ms, 0),
    }
    set({
      streaming: false,
      messages: [
        ...messages,
        { role: 'assistant', content: streamingAnswer, sources: streamingSources,
          claims: streamingTrace.claims, citations: streamingTrace.citations,
          answerMode: streamingTrace.answer_mode, ragMode, retrievalBackend,
          agentTrace: streamingAgentTrace, agentMetrics },
      ],
      streamingAnswer: '',
      streamingSources: [],
      streamingTrace: { claims: [], citations: [], answer_mode: 'abstain' },
      streamingAgentTrace: [],
    })
  },

  cancelStream: () => {
    const { streamingAnswer, streamingSources, messages } = get()
    const answer = streamingAnswer
      ? streamingAnswer + '\n\n*（回答被中断）*'
      : ''
    set({
      streaming: false,
      messages: answer
        ? [...messages, { role: 'assistant', content: answer, sources: streamingSources }]
        : messages,
      streamingAnswer: '',
      streamingSources: [],
      streamingAgentTrace: [],
    })
  },
}))
