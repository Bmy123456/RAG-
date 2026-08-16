import client from './client'

export interface KnowledgeBase {
  id: number
  name: string
  description: string | null
  is_public: boolean
  doc_count: number
  created_at: string
  retrieval_backend: string
}

export interface Document {
  id: number
  filename: string
  file_type: string
  file_size: number
  status: 'pending' | 'processing' | 'completed' | 'failed'
  error_msg: string | null
  chunk_count: number
  progress: number
  progress_msg: string | null
  created_at: string
  source_scope: string
  source_key: string
  content_hash: string | null
  current_version: number
  updated_at: string | null
}

export interface DocumentSource {
  id: number
  kb_id: number
  root_path: string
  scan_interval_seconds: number
  enabled: boolean
  last_scan_at: string | null
  last_scan_status: string
  last_scan_error: string
}

export async function listKbs(): Promise<KnowledgeBase[]> {
  const res = await client.get('/api/kb')
  return res.data
}

export async function createKb(data: {
  name: string
  description?: string
  is_public?: boolean
  retrieval_backend?: string
}): Promise<KnowledgeBase> {
  const res = await client.post('/api/kb', data)
  return res.data
}

export async function deleteKb(kbId: number): Promise<void> {
  await client.delete(`/api/kb/${kbId}`)
}

export async function listDocuments(kbId: number): Promise<Document[]> {
  const res = await client.get(`/api/kb/${kbId}/documents`)
  return res.data
}

export async function uploadDocument(
  kbId: number,
  file: File,
  onProgress?: (pct: number) => void
): Promise<void> {
  const form = new FormData()
  form.append('file', file)
  await client.post(`/api/kb/${kbId}/upload`, form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 120000,
    onUploadProgress: (e) => {
      if (onProgress && e.total) {
        onProgress(Math.round((e.loaded / e.total) * 100))
      }
    },
  })
}

export async function deleteDocument(docId: number): Promise<void> {
  await client.delete(`/api/kb/documents/${docId}`)
}

export async function batchDeleteDocs(kbId: number, docIds: number[]): Promise<void> {
  await client.post(`/api/kb/${kbId}/documents/batch/delete`, { doc_ids: docIds })
}

export async function batchRetryDocs(kbId: number, docIds: number[]): Promise<void> {
  await client.post(`/api/kb/${kbId}/documents/batch/retry`, { doc_ids: docIds })
}

export interface DocumentChunk {
  chunk_id: string
  text: string
  metadata: Record<string, unknown>
}

export async function getDocumentChunks(docId: number): Promise<DocumentChunk[]> {
  const res = await client.get(`/api/kb/documents/${docId}/chunks`)
  return res.data
}

export async function listDocumentSources(kbId: number): Promise<DocumentSource[]> {
  const res = await client.get(`/api/kb/${kbId}/sources`)
  return res.data
}

export async function createDocumentSource(kbId: number, data: {
  root_path: string
  scan_interval_seconds?: number
  webhook_secret?: string
}): Promise<DocumentSource> {
  const res = await client.post(`/api/kb/${kbId}/sources`, data)
  return res.data
}

export async function scanDocumentSource(sourceId: number): Promise<void> {
  await client.post(`/api/kb/sources/${sourceId}/scan`)
}

export interface FAQEvidence {
  document_id: number
  document_version: number
  chunk_id: string
  quote: string
}

export interface KnowledgeFAQ {
  id: number
  kb_id: number
  question: string
  aliases: string[]
  answer: string
  enabled: boolean
  stale: boolean
  evidences: FAQEvidence[]
}

export interface ChunkContext {
  document_id: number
  document_version: number
  content_hash: string
  filename: string
  chunk_id: string
  quote: string
  page: number | null
  section: string | null
  heading_path: string[]
  start_char: number
  end_char: number
  neighbors: Array<{ chunk_id: string; quote: string; page: number | null; section: string | null; start_char: number; end_char: number }>
}

export async function listFaqs(kbId: number): Promise<KnowledgeFAQ[]> {
  const res = await client.get(`/api/kb/${kbId}/faqs`)
  return res.data
}

export async function createFaq(kbId: number, data: { question: string; aliases: string[]; answer: string; enabled: boolean; evidences: FAQEvidence[] }): Promise<KnowledgeFAQ> {
  const res = await client.post(`/api/kb/${kbId}/faqs`, data)
  return res.data
}

export async function updateFaq(kbId: number, faqId: number, data: Partial<KnowledgeFAQ>): Promise<KnowledgeFAQ> {
  const res = await client.put(`/api/kb/${kbId}/faqs/${faqId}`, data)
  return res.data
}

export async function deleteFaq(kbId: number, faqId: number): Promise<void> {
  await client.delete(`/api/kb/${kbId}/faqs/${faqId}`)
}

export async function getChunkContext(documentId: number | string, version: number, chunkId: string): Promise<ChunkContext> {
  const res = await client.get(`/api/kb/documents/${documentId}/versions/${version}/chunks/${encodeURIComponent(chunkId)}/context`)
  return res.data
}
