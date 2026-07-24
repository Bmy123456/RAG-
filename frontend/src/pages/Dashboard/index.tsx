import { useEffect, useState } from 'react'
import {
  Card, Row, Col, Statistic, Table, Tag, Typography, Spin, Badge, Space, theme, Alert,
} from 'antd'
import {
  ThunderboltOutlined,
  LikeOutlined,
  ClockCircleOutlined,
  WarningOutlined,
  CheckCircleOutlined,
  AlertOutlined,
  FireOutlined,
  SearchOutlined,
  RobotOutlined,
  DollarOutlined,
} from '@ant-design/icons'
import { Column, Line, Scatter } from '@ant-design/charts'
import {
  getDashboardOverview,
  getRetrievalDiagnostics,
  getGenerationQuality,
  getTokenTrend,
  getTopExpensiveQueries,
  getAlerts,
} from '../../api/admin'
import type {
  DashboardOverview,
  RetrievalDiagnostics,
  GenerationQuality,
  TokenTrend,
  ExpensiveQuery,
  Alert as AlertType,
} from '../../api/admin'

const { Title, Text } = Typography

export default function DashboardPage() {
  const { token } = theme.useToken()
  const [loading, setLoading] = useState(true)
  const [overview, setOverview] = useState<DashboardOverview | null>(null)
  const [diag, setDiag] = useState<RetrievalDiagnostics | null>(null)
  const [quality, setQuality] = useState<GenerationQuality[]>([])
  const [tokenTrend, setTokenTrend] = useState<TokenTrend[]>([])
  const [expensive, setExpensive] = useState<ExpensiveQuery[]>([])
  const [alerts, setAlerts] = useState<AlertType[]>([])

  useEffect(() => {
    const load = async () => {
      setLoading(true)
      try {
        const [ov, dg, qu, tt, eq, al] = await Promise.all([
          getDashboardOverview().catch(() => null),
          getRetrievalDiagnostics().catch(() => null),
          getGenerationQuality().catch(() => []),
          getTokenTrend().catch(() => []),
          getTopExpensiveQueries().catch(() => []),
          getAlerts().catch(() => []),
        ])
        setOverview(ov)
        setDiag(dg)
        setQuality(qu)
        setTokenTrend(tt)
        setExpensive(eq)
        setAlerts(al)
      } finally {
        setLoading(false)
      }
    }
    load()
    const timer = setInterval(load, 60000)
    return () => clearInterval(timer)
  }, [])

  if (loading) {
    return (
      <div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '60vh' }}>
        <Spin size="large" tip="加载中…" />
      </div>
    )
  }

  // 检索诊断：散点图数据
  const scatterData = (diag?.score_distribution || []).map((d) => ({
    召回数: d.retrieval_count,
    延迟: d.latency_ms,
    查询: d.query,
  }))

  // 无结果率趋势
  const emptyRateData = (diag?.hourly_empty_rate || []).map((d) => ({
    hour: d.hour?.slice(11, 16) || '',
    无结果率: +(d.empty_rate * 100).toFixed(2),
  }))

  // 生成质量堆叠数据
  const qualityData = quality
    .filter((d) => d.count > 0)
    .flatMap((d) => [
      { hour: d.hour?.slice(11, 16) || '', 类型: '忠实度', 值: +(d.faithfulness * 100).toFixed(1) },
      { hour: d.hour?.slice(11, 16) || '', 类型: '利用率', 值: +(d.utilization * 100).toFixed(1) },
      { hour: d.hour?.slice(11, 16) || '', 类型: '幻觉率', 值: +(d.hallucination * 100).toFixed(1) },
    ])

  // Token 趋势
  const tokenLineData = tokenTrend.map((d) => ({
    hour: d.hour?.slice(11, 16) || '',
    Token消耗: d.total_tokens,
    查询数: d.query_count,
  }))

  // 告警级别统计
  const criticalCount = alerts.filter((a) => a.level === 'critical').length
  const warningCount = alerts.filter((a) => a.level === 'warning').length

  return (
    <div style={{ padding: 24, background: token.colorBgLayout, minHeight: '100%' }}>
      {/* 标题栏 */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 24 }}>
        <Title level={4} style={{ margin: 0 }}>系统监控仪表盘</Title>
        <Space>
          {criticalCount > 0 && (
            <Badge count={criticalCount}>
              <Tag icon={<FireOutlined />} color="error">P0 告警</Tag>
            </Badge>
          )}
          {warningCount > 0 && (
            <Badge count={warningCount}>
              <Tag icon={<AlertOutlined />} color="warning">P1 告警</Tag>
            </Badge>
          )}
          {alerts.length === 0 && (
            <Tag icon={<CheckCircleOutlined />} color="success">系统正常</Tag>
          )}
        </Space>
      </div>

      {/* ===== 区域一：顶部概览 ===== */}
      <Row gutter={16} style={{ marginBottom: 16 }}>
        <Col span={6}>
          <Card size="small">
            <Statistic
              title="今日问答总量"
              value={overview?.today_query_count || 0}
              prefix={<ThunderboltOutlined />}
              valueStyle={{ color: token.colorPrimary }}
            />
          </Card>
        </Col>
        <Col span={6}>
          <Card size="small">
            <Statistic
              title="E2E P95 延迟"
              value={overview?.p95_latency_ms || 0}
              suffix="ms"
              prefix={<ClockCircleOutlined />}
              valueStyle={{ color: (overview?.p95_latency_ms || 0) > 10000 ? token.colorError : token.colorSuccess }}
            />
          </Card>
        </Col>
        <Col span={6}>
          <Card size="small">
            <Statistic
              title="用户满意度"
              value={((overview?.satisfaction_rate || 0) * 100).toFixed(1)}
              suffix="%"
              prefix={<LikeOutlined />}
              valueStyle={{ color: (overview?.satisfaction_rate || 0) > 0.7 ? token.colorSuccess : token.colorError }}
            />
          </Card>
        </Col>
        <Col span={6}>
          <Card size="small">
            <Statistic
              title="HTTP 错误率"
              value={overview?.error_rate_percent?.toFixed(2) || '0.00'}
              suffix="%"
              prefix={<WarningOutlined />}
              valueStyle={{ color: (overview?.error_rate || 0) > 0.01 ? token.colorError : token.colorSuccess }}
            />
            {(overview?.error_rate || 0) > 0.01 && (
              <Alert
                message="错误率超过 1% 阈值"
                type="error"
                showIcon
                style={{ marginTop: 8, padding: '4px 12px' }}
              />
            )}
          </Card>
        </Col>
      </Row>

      {/* ===== 区域二：检索诊断 ===== */}
      <Row gutter={16} style={{ marginBottom: 16 }}>
        <Col span={24}>
          <Card
            size="small"
            title={<Space><SearchOutlined />检索诊断</Space>}
            extra={
              <Space>
                <Text type="secondary">总查询: {diag?.total_queries || 0}</Text>
                <Text type="secondary">|</Text>
                <Text type="secondary">无结果: {diag?.empty_queries || 0}</Text>
                <Tag color={(diag?.empty_rate || 0) > 0.15 ? 'red' : 'green'}>
                  无结果率 {((diag?.empty_rate || 0) * 100).toFixed(1)}%
                </Tag>
              </Space>
            }
          >
            <Row gutter={16}>
              <Col span={14}>
                <Text strong style={{ display: 'block', marginBottom: 8 }}>召回数 vs 延迟分布</Text>
                {scatterData.length > 0 ? (
                  <Scatter
                    data={scatterData}
                    xField="召回数"
                    yField="延迟"
                    sizeField="延迟"
                    colorField="查询"
                    style={{ height: 260 }}
                    axis={{
                      x: { title: false },
                      y: { title: false, labelFormatter: (v: number) => `${v}ms` },
                    }}
                    legend={false}
                    tooltip={{ fields: ['查询', '召回数', '延迟'] }}
                  />
                ) : (
                  <Text type="secondary">暂无数据</Text>
                )}
              </Col>
              <Col span={10}>
                <Text strong style={{ display: 'block', marginBottom: 8 }}>无结果率趋势（按小时）</Text>
                {emptyRateData.length > 0 ? (
                  <Line
                    data={emptyRateData}
                    xField="hour"
                    yField="无结果率"
                    style={{ height: 260 }}
                    axis={{
                      x: { title: false },
                      y: { title: false, labelFormatter: (v: number) => `${v}%` },
                    }}
                    point={{ size: 2 }}
                    color={() => token.colorWarning}
                    annotations={[
                      {
                        type: 'line',
                        start: ['min', 15],
                        end: ['max', 15],
                        style: { stroke: '#ff4d4f', lineDash: [4, 4] },
                      },
                    ]}
                  />
                ) : (
                  <Text type="secondary">暂无数据</Text>
                )}
              </Col>
            </Row>
          </Card>
        </Col>
      </Row>

      {/* ===== 区域三：生成质量 ===== */}
      <Row gutter={16} style={{ marginBottom: 16 }}>
        <Col span={24}>
          <Card
            size="small"
            title={<Space><RobotOutlined />生成质量</Space>}
            extra={
              (() => {
                const latestFaith = quality.filter((d) => d.count > 0).slice(-1)[0]
                if (!latestFaith) return null
                const pct = (latestFaith.faithfulness * 100).toFixed(1)
                return (
                  <Tag color={latestFaith.faithfulness < 0.6 ? 'red' : latestFaith.faithfulness < 0.8 ? 'orange' : 'green'}>
                    最新忠实度 {pct}%
                  </Tag>
                )
              })()
            }
          >
            {qualityData.length > 0 ? (
              <Column
                data={qualityData}
                xField="hour"
                yField="值"
                colorField="类型"
                stack
                style={{ height: 300 }}
                axis={{
                  x: { title: false },
                  y: { title: false, labelFormatter: (v: number) => `${v}%` },
                }}
                legend={{ position: 'top' }}
                color={['#52c41a', '#1677ff', '#ff4d4f']}
              />
            ) : (
              <Text type="secondary">暂无生成质量数据，需要先积累查询记录</Text>
            )}
          </Card>
        </Col>
      </Row>

      {/* ===== 区域四：成本监控 ===== */}
      <Row gutter={16} style={{ marginBottom: 16 }}>
        <Col span={14}>
          <Card
            size="small"
            title={<Space><DollarOutlined />Token 消耗趋势</Space>}
          >
            {tokenLineData.length > 0 ? (
              <Line
                data={tokenLineData}
                xField="hour"
                yField="Token消耗"
                style={{ height: 280 }}
                axis={{
                  x: { title: false },
                  y: { title: false },
                }}
                point={{ size: 2 }}
                color={() => token.colorPrimary}
              />
            ) : (
              <Text type="secondary">暂无数据</Text>
            )}
          </Card>
        </Col>
        <Col span={10}>
          <Card size="small" title="高频消耗 Query TOP 10">
            <Table
              dataSource={expensive}
              rowKey={(_, i) => String(i)}
              size="small"
              pagination={false}
              scroll={{ y: 240 }}
              columns={[
                {
                  title: '问题',
                  dataIndex: 'question',
                  ellipsis: true,
                  render: (q: string) => <Text style={{ fontSize: 12 }}>{q}</Text>,
                },
                {
                  title: 'Token',
                  dataIndex: 'token_total',
                  width: 80,
                  sorter: (a: ExpensiveQuery, b: ExpensiveQuery) => a.token_total - b.token_total,
                  render: (n: number) => <Tag color="blue">{n.toLocaleString()}</Tag>,
                },
                {
                  title: '模型',
                  dataIndex: 'model',
                  width: 90,
                  ellipsis: true,
                },
              ]}
              locale={{ emptyText: '暂无数据' }}
            />
          </Card>
        </Col>
      </Row>

      {/* ===== 区域五：实时告警 ===== */}
      <Row gutter={16}>
        <Col span={24}>
          <Card
            size="small"
            title={
              <Space>
                <WarningOutlined style={{ color: alerts.length > 0 ? '#faad14' : '#52c41a' }} />
                实时告警
              </Space>
            }
          >
            {alerts.length === 0 ? (
              <div style={{ textAlign: 'center', padding: 40 }}>
                <CheckCircleOutlined style={{ fontSize: 32, color: '#52c41a' }} />
                <div style={{ marginTop: 8 }}>
                  <Text type="secondary">系统运行正常，无告警</Text>
                </div>
              </div>
            ) : (
              <Table
                dataSource={alerts}
                rowKey={(a, i) => `${a.timestamp}-${i}`}
                size="small"
                pagination={false}
                columns={[
                  {
                    title: '级别',
                    dataIndex: 'level',
                    width: 100,
                    render: (level: string) => {
                      if (level === 'critical') {
                        return <Tag color="red" icon={<FireOutlined />}>P0 严重</Tag>
                      }
                      if (level === 'warning') {
                        return <Tag color="orange" icon={<WarningOutlined />}>P1 警告</Tag>
                      }
                      return <Tag color="blue">信息</Tag>
                    },
                    filters: [
                      { text: 'P0 严重', value: 'critical' },
                      { text: 'P1 警告', value: 'warning' },
                    ],
                    onFilter: (value: unknown, record: AlertType) => record.level === value,
                  },
                  {
                    title: '告警信息',
                    dataIndex: 'message',
                  },
                  {
                    title: '时间',
                    dataIndex: 'timestamp',
                    width: 180,
                    render: (t: string) => t?.slice(0, 19).replace('T', ' '),
                  },
                ]}
              />
            )}
          </Card>
        </Col>
      </Row>
    </div>
  )
}
