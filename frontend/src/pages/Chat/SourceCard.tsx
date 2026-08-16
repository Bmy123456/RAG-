import { Typography, Tag } from 'antd'
import { CodeOutlined, FileTextOutlined, GlobalOutlined } from '@ant-design/icons'
import type { Source } from '../../api/chat'

const { Text, Paragraph } = Typography

interface Props {
  source: Source
}

export default function SourceCard({ source }: Props) {
  const sourceType = source.source_type || 'kb'
  const icon = sourceType === 'web' ? <GlobalOutlined /> : sourceType === 'code' ? <CodeOutlined /> : <FileTextOutlined />
  return (
    <div
      style={{
        padding: '8px 12px',
        borderRadius: 6,
        background: '#fafafa',
        border: '1px solid #f0f0f0',
        marginBottom: 8,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
        <Tag color="blue" style={{ margin: 0 }}>
          [{source.index}]
        </Tag>
        <span style={{ color: '#999' }}>{icon}</span>
        <Text ellipsis style={{ flex: 1, fontSize: 13 }}>
          {source.url ? <a href={source.url} target="_blank" rel="noopener noreferrer">{source.filename}</a> : source.filename}
        </Text>
        {source.page != null && (
          <Text type="secondary" style={{ fontSize: 12, flexShrink: 0 }}>
            第{source.page}页
          </Text>
        )}
      </div>
      {source.snippet && (
        <Paragraph
          type="secondary"
          ellipsis={{ rows: 2, expandable: true }}
          style={{ fontSize: 12, marginBottom: 0 }}
        >
          {source.snippet}
        </Paragraph>
      )}
      {source.execution_id && <Text type="secondary" style={{ fontSize: 11 }}>
        执行 ID: {source.execution_id} · 代码哈希: {source.code_hash?.slice(0, 12) || '-'}
      </Text>}
    </div>
  )
}
