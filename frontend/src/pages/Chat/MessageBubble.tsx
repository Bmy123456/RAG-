import { useState } from 'react'
import { Avatar, Badge, Button, Collapse, Descriptions, Drawer, Space, Tag, Typography, theme } from 'antd'
import { PaperClipOutlined, RobotOutlined, ToolOutlined, UserOutlined } from '@ant-design/icons'
import ReactMarkdown from 'react-markdown'
import SourceCard from './SourceCard'
import FeedbackButtons from '../../components/FeedbackButtons'
import { getChunkContext } from '../../api/knowledgeBase'
import type { ChunkContext } from '../../api/knowledgeBase'
import type { Message } from '../../stores/chatStore'

const { Text } = Typography

interface Props {
  message: Message
  index: number
  isStreaming?: boolean
}

export default function MessageBubble({ message, index, isStreaming }: Props) {
  const [sourcesOpen, setSourcesOpen] = useState(false)
  const [context, setContext] = useState<ChunkContext | null>(null)
  const { token } = theme.useToken()
  const isUser = message.role === 'user'
  const sources = message.sources || []
  const claims = message.claims || []
  const citations = message.citations || []
  const agentTrace = message.agentTrace || []

  const locate = async (citation: (typeof citations)[number]) => {
    if (citation.source_type === 'web' && citation.url) {
      window.open(citation.url, '_blank', 'noopener,noreferrer')
      return
    }
    if (citation.source_type === 'code') return
    if (citation.document_id == null || citation.document_version == null) return
    setContext(await getChunkContext(citation.document_id, citation.document_version, citation.chunk_id))
  }

  return (
    <div style={{ display: 'flex', justifyContent: isUser ? 'flex-end' : 'flex-start', marginBottom: 16, gap: 8 }}>
      {!isUser && <Avatar size={32} icon={<RobotOutlined />} style={{ background: token.colorPrimary, flexShrink: 0 }} />}
      <div style={{ maxWidth: '75%', minWidth: 120 }}>
        <div style={{ padding: '10px 14px', borderRadius: 10, background: isUser ? token.colorPrimary : token.colorBgContainer,
          color: isUser ? '#fff' : token.colorText, border: isUser ? 'none' : `1px solid ${token.colorBorderSecondary}`,
          fontSize: 14, lineHeight: 1.7, wordBreak: 'break-word' }}>
          {isUser ? message.content : <div className="markdown-body">
            {message.answerMode && <Tag color={message.answerMode === 'abstain' ? 'default' : 'blue'}>{message.answerMode}</Tag>}
            <ReactMarkdown>{message.content}</ReactMarkdown>
            {claims.map((claim) => <div key={claim.claim_id} style={{ marginTop: 6 }}>
              <Badge status={claim.confidence >= 0.7 ? 'success' : 'warning'} />
              <Text type="secondary" style={{ fontSize: 12 }}>{claim.text} · {Math.round(claim.confidence * 100)}%</Text>
            </div>)}
            {isStreaming && <span style={{ opacity: 0.5 }}>▌</span>}
          </div>}
        </div>

        {!isUser && citations.length > 0 && <Space wrap size={4} style={{ marginTop: 6 }}>
          {citations.map((citation, citationIndex) => <Button key={citation.citation_id} size="small" type="link" onClick={() => locate(citation)}>
            [{citationIndex + 1}] {citation.source_type === 'web' ? '打开网页' : citation.source_type === 'code' ? `执行 ${citation.execution_id || ''}` : '原文定位'}
          </Button>)}
        </Space>}

        {!isUser && agentTrace.length > 0 && <Collapse ghost style={{ marginTop: 4 }} items={[{
          key: 'agent-trace',
          label: <Text type="secondary" style={{ fontSize: 12 }}><ToolOutlined /> Agent 执行轨迹（{agentTrace.length} 次调用）</Text>,
          children: <Space direction="vertical" size={6} style={{ width: '100%' }}>
            {agentTrace.map((event, eventIndex) => <div key={`${event.round}-${eventIndex}`} style={{
              padding: 8, border: '1px solid #f0f0f0', borderRadius: 6,
            }}>
              <Space wrap size={6}>
                <Tag color={event.status === 'success' ? 'green' : 'red'}>第 {event.round} 轮</Tag>
                <Text code>{event.tool}</Text>
                <Text type="secondary">{event.result_count} 条 · {event.elapsed_ms}ms</Text>
              </Space>
              <div><Text style={{ fontSize: 12 }}>{event.reason}</Text></div>
              <div><Text type="secondary" style={{ fontSize: 12 }}>查询：{event.query}</Text></div>
              {event.error && <Text type="danger" style={{ fontSize: 12 }}>{event.error}</Text>}
              {event.security_summary && <div><Text type="secondary" style={{ fontSize: 11 }}>{event.security_summary}</Text></div>}
            </div>)}
          </Space>,
        }]} />}

        {!isUser && sources.length > 0 && <Collapse ghost activeKey={sourcesOpen ? ['sources'] : []}
          onChange={(keys) => setSourcesOpen(keys.includes('sources'))} style={{ marginTop: 4 }} items={[{
            key: 'sources',
            label: <Text type="secondary" style={{ fontSize: 12 }}><PaperClipOutlined /> {sources.length} 篇引用来源</Text>,
            children: <div style={{ padding: '0 4px' }}>{sources.map((source, sourceIndex) => <SourceCard key={sourceIndex} source={source} />)}</div>,
          }]} />}

        {!isUser && !isStreaming && <div style={{ marginTop: 4 }}><FeedbackButtons messageIndex={index} feedbackType={message.feedbackType} /></div>}
      </div>
      {isUser && <Avatar size={32} icon={<UserOutlined />} style={{ background: '#87d068', flexShrink: 0 }} />}

      <Drawer title="原文定位" open={!!context} onClose={() => setContext(null)} width={560}>
        {context && <>
          <Descriptions column={1} size="small" items={[
            { key: 'file', label: '文件', children: context.filename },
            { key: 'version', label: '版本', children: context.document_version },
            { key: 'page', label: '页码', children: context.page ?? '-' },
            { key: 'section', label: '章节', children: context.section ?? '-' },
            { key: 'offset', label: '字符区间', children: `${context.start_char}-${context.end_char}` },
          ]} />
          <Typography.Paragraph copyable style={{ whiteSpace: 'pre-wrap' }}>{context.quote}</Typography.Paragraph>
          {context.neighbors.map((item) => <div key={item.chunk_id} style={{ padding: 12, marginTop: 8, border: '1px solid #eee', borderRadius: 8, whiteSpace: 'pre-wrap' }}>{item.quote}</div>)}
        </>}
      </Drawer>
    </div>
  )
}
