import { useEffect, useState, useCallback, useRef } from 'react'
import { Layout, Select, Typography, Divider, message, Spin, Empty, Button, Drawer, Checkbox, Tooltip } from 'antd'
import { DatabaseOutlined, MenuOutlined } from '@ant-design/icons'
import MessageList from './MessageList'
import ChatInput from './ChatInput'
import SessionList from '../../components/SessionList'
import { useChatStore } from '../../stores/chatStore'
import { listKbs } from '../../api/knowledgeBase'
import { listAgentTools, streamChat } from '../../api/chat'
import type { AgentToolInfo, ExternalToolName } from '../../api/chat'
import type { KnowledgeBase } from '../../api/knowledgeBase'

const { Sider, Content } = Layout
const { Text } = Typography

export default function ChatPage() {
  const [kbs, setKbs] = useState<KnowledgeBase[]>([])
  const [loadingKbs, setLoadingKbs] = useState(true)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [isMobile, setIsMobile] = useState(window.innerWidth < 768)
  const [agentTools, setAgentTools] = useState<AgentToolInfo[]>([])
  const [allowedTools, setAllowedTools] = useState<ExternalToolName[]>([])
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => {
    const handleResize = () => setIsMobile(window.innerWidth < 768)
    window.addEventListener('resize', handleResize)
    return () => window.removeEventListener('resize', handleResize)
  }, [])

  useEffect(() => {
    listAgentTools().then(setAgentTools).catch(() => setAgentTools([]))
  }, [])

  const {
    kbId, kbName, sessionId, messages, ragMode, retrievalBackend,
    streaming, streamingAnswer, streamingSources, streamingTrace, streamingAgentTrace,
    setKb, addMessage, startStream, appendToken,
    setSources, setTrace, addAgentEvent, finishStream, cancelStream, setSession, setRagMode,
  } = useChatStore()

  useEffect(() => {
    const load = async () => {
      try {
        const data = await listKbs()
        setKbs(data)
        // 如果没有选中知识库且有可用的，自动选第一个
        if (!kbId && data.length > 0) {
          setKb(data[0].id, data[0].name, data[0].retrieval_backend)
        }
      } catch {
        /* ignore */
      } finally {
        setLoadingKbs(false)
      }
    }
    load()
  }, [])

  const handleKbChange = (value: number) => {
    const kb = kbs.find((k) => k.id === value)
    if (kb) setKb(kb.id, kb.name, kb.retrieval_backend)
  }

  const handleSend = useCallback(
    async (text: string) => {
      addMessage({ role: 'user', content: text })
      startStream()
      abortRef.current = new AbortController()

      await streamChat(
        {
          question: text,
          kb_id: kbId,
          session_id: sessionId,
          strategy: 'auto',
          rag_mode: ragMode,
          retrieval_backend: retrievalBackend,
          allowed_tools: allowedTools,
        },
        (token) => appendToken(token),
        (sources) => setSources(sources),
        (trace) => setTrace(trace),
        (event) => addAgentEvent(event),
        (sid) => {
          if (!sessionId) setSession(sid)
        },
        () => finishStream(),
        (err) => {
          message.error(`对话出错: ${err.message}`)
          cancelStream()
        },
        abortRef.current.signal,
      )
      abortRef.current = null
      setAllowedTools([])
    },
    [kbId, sessionId, ragMode, retrievalBackend, addMessage, startStream, appendToken,
      setSources, setTrace, addAgentEvent, finishStream, cancelStream, setSession, allowedTools]
  )

  const handleCancel = () => {
    abortRef.current?.abort()
    cancelStream()
  }

  const sidebarContent = (
    <>
      <div style={{ padding: '16px 16px 8px' }}>
        <Text strong style={{ fontSize: 13, display: 'block', marginBottom: 8 }}>
          <DatabaseOutlined /> 知识库
        </Text>
        {loadingKbs ? (
          <Spin size="small" />
        ) : kbs.length === 0 ? (
          <Empty
            image={Empty.PRESENTED_IMAGE_SIMPLE}
            description="暂无知识库"
            style={{ margin: 0 }}
          />
        ) : (
          <Select
            value={kbId}
            onChange={handleKbChange}
            style={{ width: '100%' }}
            placeholder="选择知识库"
            options={kbs.map((kb) => ({
              value: kb.id,
              label: `${kb.name}（${kb.doc_count} 篇）`,
            }))}
          />
        )}
      </div>
      <Divider style={{ margin: '8px 0' }} />
      <div style={{ flex: 1, overflow: 'hidden' }}>
        <SessionList kbId={kbId} />
      </div>
    </>
  )

  return (
    <Layout style={{ height: 'calc(100vh - 56px)' }}>
      {/* 桌面端：固定左侧边栏 */}
      {!isMobile && (
        <Sider
          width={280}
          style={{
            background: '#fafafa',
            borderRight: '1px solid #f0f0f0',
            display: 'flex',
            flexDirection: 'column',
          }}
        >
          {sidebarContent}
        </Sider>
      )}

      {/* 移动端：Drawer 侧滑面板 */}
      {isMobile && (
        <Drawer
          placement="left"
          width={280}
          open={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
          title="知识库 & 会话"
          styles={{ body: { padding: 0 } }}
        >
          {sidebarContent}
        </Drawer>
      )}

      {/* 右侧对话区 */}
      <Content style={{ display: 'flex', flexDirection: 'column', background: '#fff' }}>
        {/* 顶部信息栏 */}
        <div
          style={{
            padding: isMobile ? '10px 12px' : '12px 24px',
            borderBottom: '1px solid #f0f0f0',
            background: '#fafafa',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
          }}
        >
          {isMobile && (
            <Button type="text" icon={<MenuOutlined />} onClick={() => setSidebarOpen(true)} />
          )}
          <Text strong>{kbName || '未选择知识库'}</Text>
          <Select
            size="small"
            value={ragMode}
            disabled={streaming}
            onChange={(mode) => {
              setAllowedTools([])
              setRagMode(mode)
            }}
            style={{ width: 145, marginLeft: 'auto' }}
            options={[
              { value: 'standard', label: '普通 RAG' },
              { value: 'agentic', label: 'Agentic RAG' },
            ]}
          />
          {ragMode === 'agentic' && agentTools.filter((tool) => tool.requires_authorization).map((tool) => {
            const name = tool.name as ExternalToolName
            return <Tooltip key={tool.name} title={!tool.available ? tool.disabled_reason : tool.description}>
              <Checkbox
                disabled={streaming || !tool.available}
                checked={allowedTools.includes(name)}
                onChange={(event) => setAllowedTools((current) => event.target.checked
                  ? [...current.filter((item) => item !== name), name]
                  : current.filter((item) => item !== name))}
              >{tool.name === 'web_search' ? '联网搜索' : '代码执行'}</Checkbox>
            </Tooltip>
          })}
          {sessionId && !isMobile && (
            <Text type="secondary" style={{ marginLeft: 12, fontSize: 12 }}>
              会话: {sessionId.slice(0, 8)}…
            </Text>
          )}
        </div>

        {/* 消息列表 */}
        <MessageList
          messages={messages}
          streamingAnswer={streamingAnswer}
          streamingSources={streamingSources}
          streamingTrace={streamingTrace}
          streamingAgentTrace={streamingAgentTrace}
          streaming={streaming}
        />

        {/* 输入框 */}
        <ChatInput
          onSend={handleSend}
          onCancel={handleCancel}
          streaming={streaming}
          disabled={!kbId}
        />
      </Content>
    </Layout>
  )
}
