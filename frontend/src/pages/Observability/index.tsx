import { useEffect, useState } from 'react'
import {
  Alert, Button, Card, Col, Descriptions, Drawer, Form, Input, InputNumber, Progress,
  Row, Select, Space, Statistic, Table, Tabs, Tag, Timeline, Typography, message,
} from 'antd'
import {
  ApartmentOutlined, ClockCircleOutlined, CloudServerOutlined, DollarOutlined,
  FileSearchOutlined, LinkOutlined, SafetyCertificateOutlined, WarningOutlined,
} from '@ant-design/icons'
import {
  getExperiment, getIngestionDetail, getIngestionRuns, getObservabilityDashboard,
  getTraceDetail, getTraceList, type ExpensiveQuery, type IngestionSummary,
  type ObservabilityDashboard, type ObservabilityTrend, type TraceSummary,
} from '../../api/observability'

const { Title, Paragraph, Text } = Typography

interface ExperimentVariant {
  id: number
  name: string
  strategy: string
  metrics: Record<string, number>
  latency_ms: number
  cost_usd: number
}

interface SeriesDefinition {
  key: keyof ObservabilityTrend
  label: string
  color: string
}

function ExternalLinks({ links }: { links?: Record<string, string> }) {
  return <Space wrap>{Object.entries(links || {}).map(([name, url]) => (
    <Button key={name} size="small" icon={<LinkOutlined />} onClick={() => window.open(url, '_blank', 'noopener,noreferrer')}>{name}</Button>
  ))}</Space>
}

function TrendChart({ data, series, percent = false }: {
  data: ObservabilityTrend[]
  series: SeriesDefinition[]
  percent?: boolean
}) {
  const width = 720
  const height = 190
  const padding = 22
  const values = data.flatMap((point) => series.map((item) => Number(point[item.key]) || 0))
  const maximum = Math.max(...values, percent ? 1 : 0, 1)
  const x = (index: number) => padding + (data.length <= 1 ? 0 : index * (width - padding * 2) / (data.length - 1))
  const y = (value: number) => height - padding - value / maximum * (height - padding * 2)

  return <div>
    {data.length === 0 ? <Text type="secondary">暂无趋势数据</Text> : <svg
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={series.map((item) => item.label).join('、') + '趋势'}
      style={{ width: '100%', height: 190, display: 'block' }}
    >
      {[0, 0.5, 1].map((ratio) => <line key={ratio} x1={padding} x2={width - padding} y1={y(maximum * ratio)} y2={y(maximum * ratio)} stroke="#f0f0f0" />)}
      {series.map((item) => <polyline
        key={String(item.key)}
        points={data.map((point, index) => `${x(index)},${y(Number(point[item.key]) || 0)}`).join(' ')}
        fill="none"
        stroke={item.color}
        strokeWidth="2.5"
        strokeLinejoin="round"
        strokeLinecap="round"
      />)}
    </svg>}
    <Space wrap>{series.map((item) => <Text key={String(item.key)} type="secondary"><span style={{ color: item.color }}>●</span> {item.label}{percent ? '（%）' : ''}</Text>)}</Space>
  </div>
}

export default function ObservabilityPage() {
  const [dashboard, setDashboard] = useState<ObservabilityDashboard>()
  const [hours, setHours] = useState(24)
  const [traces, setTraces] = useState<TraceSummary[]>([])
  const [traceTotal, setTraceTotal] = useState(0)
  const [ingestion, setIngestion] = useState<IngestionSummary[]>([])
  const [detail, setDetail] = useState<any>()
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [loading, setLoading] = useState(false)
  const [experimentId, setExperimentId] = useState<number>()
  const [experiment, setExperiment] = useState<any>()

  const reload = async (filters: Record<string, unknown> = {}, selectedHours = hours) => {
    setLoading(true)
    try {
      const [dashboardData, traceData, ingestionData] = await Promise.all([
        getObservabilityDashboard(selectedHours), getTraceList(filters), getIngestionRuns(),
      ])
      setDashboard(dashboardData)
      setTraces(traceData.items)
      setTraceTotal(traceData.total)
      setIngestion(ingestionData)
    } catch {
      message.error('监控数据加载失败，请确认当前账号具备租户管理员权限')
    } finally {
      setLoading(false)
    }
  }
  useEffect(() => { reload() }, [])

  const openTrace = async (traceId: string) => { setDetail(await getTraceDetail(traceId)); setDrawerOpen(true) }
  const openIngestion = async (runId: number) => { setDetail(await getIngestionDetail(runId)); setDrawerOpen(true) }
  const overview = dashboard?.overview
  const quality = overview?.quality || {}
  const retrieval = dashboard?.retrieval

  const overviewPanel = <>
    <Space style={{ marginBottom: 16 }}>
      <Select value={hours} style={{ width: 130 }} options={[
        { value: 6, label: '最近 6 小时' }, { value: 24, label: '最近 24 小时' },
        { value: 168, label: '最近 7 天' }, { value: 720, label: '最近 30 天' },
      ]} onChange={(value) => { setHours(value); reload({}, value) }} />
      <Button loading={loading} onClick={() => reload()}>刷新</Button>
    </Space>
    <Row gutter={[16, 16]}>
      <Col xs={24} md={8} xl={4}><Card><Statistic title="请求数" value={overview?.requests || 0} prefix={<CloudServerOutlined />} /></Card></Col>
      <Col xs={24} md={8} xl={4}><Card><Statistic title="成功率" value={(overview?.success_rate || 0) * 100} precision={2} suffix="%" prefix={<SafetyCertificateOutlined />} /></Card></Col>
      <Col xs={24} md={8} xl={4}><Card><Statistic title="P95 延迟" value={overview?.p95_latency_ms || 0} precision={0} suffix="ms" prefix={<ClockCircleOutlined />} /></Card></Col>
      <Col xs={24} md={8} xl={4}><Card><Statistic title="平均 TTFT" value={overview?.avg_ttft_ms || 0} precision={0} suffix="ms" /></Card></Col>
      <Col xs={24} md={8} xl={4}><Card><Statistic title="Token" value={overview?.total_tokens || 0} /></Card></Col>
      <Col xs={24} md={8} xl={4}><Card><Statistic title="成本" value={overview?.cost_usd || 0} precision={4} prefix={<DollarOutlined />} suffix="USD" /></Card></Col>
    </Row>
    <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
      {['faithfulness', 'citation_coverage', 'citation_precision', 'mmr_diversity'].map((name) => (
        <Col xs={24} md={12} xl={6} key={name}><Card title={name.replaceAll('_', ' ')}><Progress percent={Math.round((quality[name] || 0) * 100)} status={(quality[name] || 0) < 0.8 ? 'exception' : 'success'} /></Card></Col>
      ))}
    </Row>
    <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
      <Col xs={24} xl={8}><Card title="请求趋势"><TrendChart data={dashboard?.trends || []} series={[
        { key: 'requests', label: '请求数', color: '#1677ff' },
      ]} /></Card></Col>
      <Col xs={24} xl={8}><Card title="P95 延迟趋势"><TrendChart data={dashboard?.trends || []} series={[
        { key: 'p95_latency_ms', label: 'P95 延迟（ms）', color: '#fa8c16' },
      ]} /></Card></Col>
      <Col xs={24} xl={8}><Card title="质量与空召回趋势"><TrendChart data={(dashboard?.trends || []).map((item) => ({
        ...item,
        faithfulness: item.faithfulness * 100,
        citation_coverage: item.citation_coverage * 100,
        empty_retrieval_rate: item.empty_retrieval_rate * 100,
      }))} percent series={[
        { key: 'faithfulness', label: '忠实度', color: '#52c41a' },
        { key: 'citation_coverage', label: '引用覆盖率', color: '#722ed1' },
        { key: 'empty_retrieval_rate', label: '空召回率', color: '#ff4d4f' },
      ]} /></Card></Col>
    </Row>
    <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
      <Col xs={24} xl={8}><Card title="检索诊断">
        <Descriptions size="small" column={1} items={[
          { key: 'empty', label: '空召回', children: `${retrieval?.empty_queries || 0} / ${retrieval?.total_queries || 0}` },
          { key: 'rate', label: '空召回率', children: `${((retrieval?.empty_rate || 0) * 100).toFixed(1)}%` },
          { key: 'chunks', label: '召回 Chunk', children: retrieval?.retrieved_chunks || 0 },
          { key: 'docs', label: '唯一文档', children: retrieval?.unique_documents || 0 },
          { key: 'score', label: '平均最高分', children: retrieval?.avg_top_score?.toFixed(3) || '0.000' },
        ]} />
      </Card></Col>
      <Col xs={24} xl={16}><Card title="业务质量告警" extra={<Tag color={dashboard?.alerts.length ? 'warning' : 'success'}>{dashboard?.alerts.length || 0} 条</Tag>}>
        {dashboard?.alerts.length ? dashboard.alerts.map((item) => <Alert
          key={`${item.code}-${item.timestamp}`}
          style={{ marginBottom: 8 }}
          type={item.level === 'critical' ? 'error' : 'warning'}
          showIcon
          message={item.message}
          description={new Date(item.timestamp).toLocaleString()}
        />) : <Text type="secondary">当前无业务质量告警；基础设施告警请在 Grafana / Alertmanager 查看。</Text>}
      </Card></Col>
    </Row>
    <Card title="高成本查询" style={{ marginTop: 16 }}>
      <Table<ExpensiveQuery> rowKey="trace_id" size="small" pagination={false} dataSource={dashboard?.expensive_queries || []} columns={[
        { title: '问题', dataIndex: 'question', ellipsis: true },
        { title: '模型', dataIndex: 'model', width: 140 },
        { title: 'Token', dataIndex: 'total_tokens', width: 100 },
        { title: '成本', dataIndex: 'cost_usd', width: 100, render: (value) => `$${Number(value).toFixed(4)}` },
        { title: '耗时', dataIndex: 'duration_ms', width: 110, render: (value) => `${value} ms` },
        { title: '操作', width: 80, render: (_, row) => <Button type="link" onClick={() => openTrace(row.trace_id)}>详情</Button> },
      ]} />
    </Card>
  </>

  const tracePanel = <Card>
    <Form layout="inline" onFinish={(filters) => reload(filters)} style={{ marginBottom: 16 }}>
      <Form.Item name="trace_id"><Input allowClear placeholder="Trace ID" /></Form.Item>
      <Form.Item name="kb_id"><InputNumber min={1} placeholder="KB ID" /></Form.Item>
      <Form.Item name="model"><Input allowClear placeholder="模型" /></Form.Item>
      <Form.Item name="strategy"><Input allowClear placeholder="检索策略" /></Form.Item>
      <Form.Item name="low_quality_below"><InputNumber min={0} max={1} step={0.1} placeholder="低质量阈值" /></Form.Item>
      <Button htmlType="submit" type="primary">筛选</Button>
    </Form>
    <Table loading={loading} rowKey="trace_id" dataSource={traces} pagination={{ total: traceTotal, pageSize: 50 }} columns={[
      { title: '时间', dataIndex: 'started_at', render: (value) => value ? new Date(value).toLocaleString() : '-' },
      { title: '问题', dataIndex: 'question', ellipsis: true, width: 260 },
      { title: '模式/策略', render: (_, row) => <Space><Tag>{row.rag_mode}</Tag><Tag color="blue">{row.retrieval_strategy || '-'}</Tag></Space> },
      { title: '耗时', dataIndex: 'duration_ms', render: (value) => `${value} ms` },
      { title: '引用', render: (_, row) => `${row.citation_count}/${row.claim_count}` },
      { title: '状态', dataIndex: 'status', render: (value) => <Tag color={value === 'completed' ? 'success' : 'error'}>{value}</Tag> },
      { title: '操作', render: (_, row) => <Button type="link" onClick={() => openTrace(row.trace_id)}>详情</Button> },
    ]} />
  </Card>

  const ingestionPanel = <Card><Table loading={loading} rowKey="id" dataSource={ingestion} columns={[
    { title: '时间', dataIndex: 'started_at', render: (value) => new Date(value).toLocaleString() },
    { title: '文档', dataIndex: 'document_id', render: (value) => `#${value || '-'}` },
    { title: '触发方式', dataIndex: 'trigger' },
    { title: 'Chunk Diff', render: (_, row) => <Space><Tag color="green">+{row.added_chunks}</Tag><Tag color="red">-{row.deleted_chunks}</Tag><Tag color="blue">复用 {row.reused_chunks}</Tag></Space> },
    { title: 'Embedding', render: (_, row) => `${row.actual_embedding_count}/${row.total_chunks}` },
    { title: '耗时', dataIndex: 'duration_ms', render: (value) => `${value} ms` },
    { title: '状态', dataIndex: 'status', render: (value) => <Tag color={value === 'completed' || value === 'unchanged' ? 'success' : 'error'}>{value}</Tag> },
    { title: '操作', render: (_, row) => <Button type="link" onClick={() => openIngestion(row.id)}>详情</Button> },
  ]} /></Card>

  const experimentPanel = <Card>
    <Space style={{ marginBottom: 16 }}><InputNumber min={1} value={experimentId} onChange={(value) => setExperimentId(value || undefined)} placeholder="Evaluation Run ID" /><Button type="primary" onClick={async () => experimentId && setExperiment(await getExperiment(experimentId))}>加载实验</Button></Space>
    {experiment && <><Title level={5}>{experiment.run.name}</Title><Table<ExperimentVariant> rowKey="id" dataSource={experiment.variants as ExperimentVariant[]} columns={[
      { title: '方案', dataIndex: 'name' }, { title: '策略', dataIndex: 'strategy' },
      { title: 'Recall@K', render: (_, row) => row.metrics?.recall_at_k ?? '-' }, { title: 'MRR', render: (_, row) => row.metrics?.mrr ?? '-' },
      { title: 'Faithfulness', render: (_, row) => row.metrics?.faithfulness ?? '-' }, { title: 'Citation Precision', render: (_, row) => row.metrics?.citation_precision ?? '-' },
      { title: '延迟', dataIndex: 'latency_ms', render: (value) => `${value} ms` }, { title: '成本', dataIndex: 'cost_usd' },
    ]} /></>}
  </Card>

  return <div style={{ padding: 24 }}>
    <Title level={3}><ApartmentOutlined /> RAG 可观测中心</Title>
    <Paragraph type="secondary">业务摘要、质量趋势、Trace、文档更新和实验对比统一在此展示；基础设施指标、日志和完整调用链由 Grafana、Loki、Tempo 与 Langfuse 承载。</Paragraph>
    <Tabs items={[
      { key: 'overview', label: '系统总览', children: overviewPanel },
      { key: 'traces', label: 'RAG Trace', children: tracePanel },
      { key: 'ingestion', label: '文档更新', children: ingestionPanel },
      { key: 'experiments', label: '实验对比', children: experimentPanel },
    ]} />
    <Drawer width="78vw" title={<Space><FileSearchOutlined />详情</Space>} open={drawerOpen} onClose={() => setDrawerOpen(false)}>
      {detail?.trace_id && <ExternalLinks links={detail.links} />}
      {detail?.question && <><Title level={5}>问题</Title><Paragraph>{detail.question}</Paragraph><Title level={5}>回答</Title><Paragraph>{detail.answer}</Paragraph></>}
      {detail?.retrieval_results && <Table style={{ marginTop: 16 }} size="small" rowKey="rank" dataSource={detail.retrieval_results} columns={[
        { title: 'Rank', dataIndex: 'rank' }, { title: 'Chunk', dataIndex: 'chunk_id', ellipsis: true }, { title: 'Dense', dataIndex: 'dense_score' }, { title: 'Sparse', dataIndex: 'sparse_score' },
        { title: 'Fusion', dataIndex: 'fusion_score' }, { title: 'Rerank', dataIndex: 'rerank_score' }, { title: '上下文', dataIndex: 'included_in_context', render: (value) => value ? '是' : '否' }, { title: '引用', dataIndex: 'cited', render: (value) => value ? '是' : '否' },
      ]} />}
      {detail?.run && <><Descriptions bordered column={2} items={Object.entries(detail.run).filter(([, value]) => typeof value !== 'object').map(([key, value]) => ({ key, label: key, children: String(value ?? '-') }))} /><Timeline style={{ marginTop: 24 }} items={['file.hash', 'document.parse', 'document.split', 'chunk.diff', 'embedding.generate', 'dense.upsert', 'sparse.upsert', 'index.validate', 'version.publish'].map((item) => ({ children: item }))} /></>}
    </Drawer>
  </div>
}
