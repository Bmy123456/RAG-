import { useEffect, useState } from 'react'
import { Button, Form, Input, List, message, Modal, Popconfirm, Select, Space, Switch, Tag, Typography } from 'antd'
import { DeleteOutlined, EditOutlined, PlusOutlined } from '@ant-design/icons'
import { createFaq, deleteFaq, getDocumentChunks, listFaqs, updateFaq } from '../../api/knowledgeBase'
import type { Document, DocumentChunk, KnowledgeFAQ } from '../../api/knowledgeBase'

interface Props {
  kbId: number
  documents: Document[]
}

export default function FAQManager({ kbId, documents }: Props) {
  const [items, setItems] = useState<KnowledgeFAQ[]>([])
  const [open, setOpen] = useState(false)
  const [editing, setEditing] = useState<KnowledgeFAQ | null>(null)
  const [chunks, setChunks] = useState<DocumentChunk[]>([])
  const [selectedDocument, setSelectedDocument] = useState<Document | null>(null)
  const [form] = Form.useForm()

  const load = async () => setItems(await listFaqs(kbId))
  useEffect(() => { load().catch(() => message.error('加载 FAQ 失败')) }, [kbId])

  const chooseDocument = async (documentId: number) => {
    const document = documents.find((item) => item.id === documentId) || null
    setSelectedDocument(document)
    setChunks(document ? await getDocumentChunks(document.id) : [])
    form.setFieldValue('chunk_id', undefined)
  }

  const beginEdit = async (faq?: KnowledgeFAQ) => {
    setEditing(faq || null)
    setOpen(true)
    if (!faq) {
      form.resetFields()
      setChunks([])
      setSelectedDocument(null)
      return
    }
    const evidence = faq.evidences[0]
    const document = documents.find((item) => item.id === evidence?.document_id) || null
    setSelectedDocument(document)
    setChunks(document ? await getDocumentChunks(document.id) : [])
    form.setFieldsValue({
      question: faq.question,
      aliases: faq.aliases.join(', '),
      answer: faq.answer,
      enabled: faq.enabled,
      document_id: evidence?.document_id,
      chunk_id: evidence?.chunk_id,
      quote: evidence?.quote,
    })
  }

  const save = async (values: Record<string, unknown>) => {
    const chunk = chunks.find((item) => item.chunk_id === values.chunk_id)
    if (!selectedDocument || !chunk) return message.error('请选择有效证据 Chunk')
    const payload = {
      question: String(values.question),
      aliases: String(values.aliases || '').split(',').map((item) => item.trim()).filter(Boolean),
      answer: String(values.answer),
      enabled: Boolean(values.enabled),
      evidences: [{
        document_id: selectedDocument.id,
        document_version: selectedDocument.current_version,
        chunk_id: chunk.chunk_id,
        quote: String(values.quote || chunk.text),
      }],
    }
    if (editing) await updateFaq(kbId, editing.id, payload)
    else await createFaq(kbId, payload)
    message.success(editing ? 'FAQ 已更新' : 'FAQ 已创建')
    setOpen(false)
    await load()
  }

  return <div style={{ marginTop: 20 }}>
    <Space style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
      <Typography.Title level={5} style={{ margin: 0 }}>FAQ 管理</Typography.Title>
      <Button size="small" type="primary" icon={<PlusOutlined />} onClick={() => beginEdit()}>新增 FAQ</Button>
    </Space>
    <List bordered size="small" dataSource={items} locale={{ emptyText: '暂无 FAQ' }} renderItem={(faq) => <List.Item actions={[
      <Button key="edit" type="link" size="small" icon={<EditOutlined />} onClick={() => beginEdit(faq)}>编辑/重绑</Button>,
      <Popconfirm key="delete" title="确认删除 FAQ？" onConfirm={async () => { await deleteFaq(kbId, faq.id); await load() }}>
        <Button type="link" danger size="small" icon={<DeleteOutlined />}>删除</Button>
      </Popconfirm>,
    ]}>
      <List.Item.Meta title={<Space>{faq.question}{faq.stale && <Tag color="error">stale</Tag>}{!faq.enabled && <Tag>已停用</Tag>}</Space>}
        description={`${faq.answer.slice(0, 100)} · ${faq.evidences.length} 条证据`} />
    </List.Item>} />

    <Modal title={editing ? '编辑 FAQ / 重新绑定' : '新增 FAQ'} open={open} onCancel={() => setOpen(false)} footer={null}>
      <Form form={form} layout="vertical" initialValues={{ enabled: true }} onFinish={save}>
        <Form.Item name="question" label="标准问题" rules={[{ required: true }]}><Input /></Form.Item>
        <Form.Item name="aliases" label="别名（逗号分隔）"><Input /></Form.Item>
        <Form.Item name="answer" label="人工答案" rules={[{ required: true }]}><Input.TextArea rows={3} /></Form.Item>
        <Form.Item name="enabled" label="启用" valuePropName="checked"><Switch /></Form.Item>
        <Form.Item name="document_id" label="证据文档" rules={[{ required: true }]}>
          <Select onChange={chooseDocument} options={documents.filter((item) => item.status === 'completed').map((item) => ({ value: item.id, label: `${item.filename} (v${item.current_version})` }))} />
        </Form.Item>
        <Form.Item name="chunk_id" label="证据 Chunk" rules={[{ required: true }]}>
          <Select showSearch optionFilterProp="label" onChange={(chunkId) => form.setFieldValue('quote', chunks.find((item) => item.chunk_id === chunkId)?.text || '')}
            options={chunks.map((item) => ({ value: item.chunk_id, label: `${item.chunk_id} · ${item.text.slice(0, 80)}` }))} />
        </Form.Item>
        <Form.Item name="quote" label="精确原文" rules={[{ required: true }]}><Input.TextArea rows={4} /></Form.Item>
        <Button type="primary" htmlType="submit" block>保存</Button>
      </Form>
    </Modal>
  </div>
}
