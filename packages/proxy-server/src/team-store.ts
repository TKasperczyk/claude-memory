import path from 'node:path'
import type { Database } from 'bun:sqlite'
import {
  CONTENT_MAX_LENGTH,
  DEFAULT_SETTINGS,
  MAX_PROCEDURE_STEPS,
  TEAM_RECORD_ID_PREFIX,
  asStringArray,
  buildEmbeddingInput,
  extractDocumentRecordsCore,
  isPlainObject,
  isTeamRecord,
  isTeamRecordId,
  needsEmbeddingRefresh,
  normalizeTeamRecordInput,
  resolveProject,
  sanitizeTeamSourceTitle,
  serializeRecord,
  systemClock,
  type Clock,
  type EmbeddingClient,
  type LlmTransport,
  type MemoryCounterDelta,
  type MemoryRecord,
  type RecordScope,
  type TeamDraftRecord
} from '@claude-memory/core'
import { formatMeRecordPayload } from './analytics/helpers.js'
import { NamespaceDbPool } from './db.js'
import type { DocumentFormat, NormalizedDocument } from './html-extract.js'
import { sanitizeClientErrorMessage } from './http-utils.js'
import { SqliteTokenUsageRecorder } from './sqlite-logs.js'
import {
  insertPreparedMemoryBatch,
  loadMemoryRecordsByIds,
  SqliteMemoryStore,
  type PreparedMemoryInsertRow,
  type ListRecordsPageOptions,
  type StoredMemoryRow
} from './sqlite-memory-store.js'
import { encodeFloat32Blob, VectorIndexCache } from './vector-index.js'

const TEAM_NAMESPACE = 'knowledge'
const INTERRUPTED = 'Interrupted by server restart'
const DRAFT_CONFLICT = 'Source changed since this draft was loaded; refresh and review the latest draft'
const UNTITLED_DOCUMENT = 'Untitled document'
const EMBEDDING_BATCH_SIZE = 32

export function initializeTeamKnowledgeSchema(db: Database): void {
  db.exec(`
    CREATE TABLE IF NOT EXISTS team_sources (
      id TEXT PRIMARY KEY,
      title TEXT NOT NULL,
      source_url TEXT,
      format TEXT NOT NULL,
      filename TEXT,
      content_hash TEXT NOT NULL,
      cleaned_text TEXT NOT NULL,
      revision INTEGER NOT NULL DEFAULT 1,
      status TEXT NOT NULL CHECK(status IN ('extracting','draft','published','failed')),
      error_message TEXT,
      draft_records_json TEXT NOT NULL DEFAULT '[]',
      created_by_user_id TEXT,
      created_by_name TEXT,
      updated_by_user_id TEXT,
      updated_by_name TEXT,
      created_at INTEGER NOT NULL,
      updated_at INTEGER NOT NULL,
      published_at INTEGER
    );
    CREATE TABLE IF NOT EXISTS team_source_records (
      source_id TEXT NOT NULL,
      memory_id TEXT NOT NULL,
      revision INTEGER NOT NULL,
      section TEXT,
      source_excerpt TEXT,
      manually_edited INTEGER NOT NULL DEFAULT 0,
      PRIMARY KEY (source_id, memory_id)
    );
    CREATE INDEX IF NOT EXISTS team_source_records_memory_id ON team_source_records(memory_id);
  `)
}

interface SourceRow {
  id: string
  title: string
  source_url: string | null
  format: DocumentFormat
  filename: string | null
  content_hash: string
  cleaned_text: string
  revision: number
  status: 'extracting' | 'draft' | 'published' | 'failed'
  error_message: string | null
  draft_records_json: string
  created_by_user_id: string | null
  created_by_name: string | null
  updated_by_user_id: string | null
  updated_by_name: string | null
  created_at: number
  updated_at: number
  published_at: number | null
  draft_count: number
  published_count: number
}

type SourceSummaryRow = Omit<SourceRow, 'cleaned_text' | 'draft_records_json'>
const SOURCE_SUMMARY_COLUMNS = `id, title, source_url, format, filename, content_hash, revision, status,
  error_message, created_by_user_id, created_by_name, updated_by_user_id, updated_by_name,
  created_at, updated_at, published_at`
const SOURCE_COUNT_COLUMNS = `
  json_array_length(draft_records_json) AS draft_count,
  (SELECT COUNT(*) FROM team_source_records tsr JOIN memories m ON m.id = tsr.memory_id
   WHERE tsr.source_id = team_sources.id AND m.deprecated = 0) AS published_count`

function formatSourceSummary(row: SourceSummaryRow) {
  return {
    id: row.id,
    title: row.title,
    sourceUrl: row.source_url,
    format: row.format,
    filename: row.filename,
    contentHash: row.content_hash,
    revision: row.revision,
    status: row.status,
    errorMessage: row.error_message,
    createdByUserId: row.created_by_user_id,
    createdByName: row.created_by_name,
    updatedByUserId: row.updated_by_user_id,
    updatedByName: row.updated_by_name,
    createdAt: row.created_at,
    updatedAt: row.updated_at,
    publishedAt: row.published_at,
    draftCount: row.draft_count,
    publishedCount: row.published_count
  }
}

interface AuditActor { userId?: string; name?: string }

interface UploadSourceInput extends NormalizedDocument {
  sourceId?: string
  forceReextract?: boolean
  sourceUrl?: string
  filename?: string
  scope?: RecordScope
  project?: string
  actor?: AuditActor
}

type ExtractionJob = Pick<UploadSourceInput, 'scope' | 'project'>

export class TeamKnowledgeError extends Error {
  constructor(readonly status: number, message: string) {
    super(message)
  }
}

class TeamSqliteMemoryStore extends SqliteMemoryStore {
  protected override hydrateRow(row: StoredMemoryRow, includeEmbeddings: boolean): MemoryRecord | null {
    const record = super.hydrateRow(row, includeEmbeddings)
    return record ? { ...record, kind: 'team' } : null
  }

  override async insert(record: MemoryRecord): Promise<void> {
    if (!isTeamRecordId(record.id)) throw new Error('Invalid team record ID')
    await super.insert({ ...record, kind: 'team' })
  }

  override listRecordsPage(options: ListRecordsPageOptions & { sourceId?: string } = {}) {
    const { sourceId, ...filters } = options
    return this.listRecordsPageWithFilter(filters, sourceId === undefined ? undefined : {
      clause: 'EXISTS (SELECT 1 FROM team_source_records tsr WHERE tsr.source_id = ? AND tsr.memory_id = m.id)',
      params: [sourceId]
    })
  }
}

function publishablePersonalFields(record: MemoryRecord): Record<string, unknown> {
  const { type, scope, volatility, ttlDays, entities } = record
  const fields = { type, scope, project: resolveProject(record), volatility, ttlDays, entities, historyPreview: record.historyPreview }
  switch (record.type) {
    case 'command':
      return {
        ...fields, command: record.command, exitCode: record.exitCode, outcome: record.outcome,
        resolution: record.resolution, context: { cwd: '', intent: record.context?.intent }
      }
    case 'error':
      return {
        ...fields, errorText: record.errorText, errorType: record.errorType, cause: record.cause,
        resolution: record.resolution, context: { file: record.context?.file, tool: record.context?.tool }
      }
    case 'discovery':
      return { ...fields, what: record.what, where: record.where, evidence: record.evidence, confidence: record.confidence }
    case 'procedure':
      return {
        ...fields, name: record.name, steps: asStringArray(record.steps, { trim: true, filterEmpty: true }),
        prerequisites: record.prerequisites, verification: record.verification
      }
    case 'warning':
      return { ...fields, avoid: record.avoid, useInstead: record.useInstead, reason: record.reason, severity: record.severity }
  }
}

interface PublishSourceOptions {
  replaceExisting?: boolean
  actor?: AuditActor
  expectedUpdatedAt?: number
  expectedRevision?: number
  apiKey?: string
}

export interface TeamKnowledgeStoreOptions {
  dataDir: string
  baseEmbedder: EmbeddingClient
  llm?: LlmTransport
  vectorMaxBytes?: number
  vectorIdleTtlMs?: number
  dbIdleTtlMs?: number
  clock?: Clock
}

export class TeamKnowledgeStore {
  readonly store: TeamSqliteMemoryStore
  private readonly dbPool: NamespaceDbPool
  private readonly teamVectorCache: VectorIndexCache
  private readonly clock: Clock
  private readonly jobs = new Map<string, ExtractionJob>()
  private readonly shutdown = new AbortController()
  private activeQueue?: Promise<void>
  private activeJob?: { id: string; controller: AbortController }

  constructor(private readonly options: TeamKnowledgeStoreOptions) {
    this.clock = options.clock ?? systemClock
    const dim = options.baseEmbedder.dimensions
    this.teamVectorCache = new VectorIndexCache({
      dim, maxBytes: options.vectorMaxBytes, idleTtlMs: options.vectorIdleTtlMs, clock: this.clock
    })
    this.dbPool = new NamespaceDbPool({
      dataDir: path.join(options.dataDir, 'team'), maxOpenDbs: 1, embeddingDim: dim, clock: this.clock,
      idleTtlMs: options.dbIdleTtlMs,
      onEvict: namespace => { this.teamVectorCache.invalidate(namespace) }
    })
    this.store = new TeamSqliteMemoryStore({
      namespace: TEAM_NAMESPACE, dbPool: this.dbPool, vectorCache: this.teamVectorCache,
      embedder: options.baseEmbedder, clock: this.clock
    })
    initializeTeamKnowledgeSchema(this.db)
    this.failInterruptedSources()
  }

  private get db(): Database {
    return this.dbPool.getDb(TEAM_NAMESPACE)
  }

  private invalidate(): void {
    this.teamVectorCache.invalidate(TEAM_NAMESPACE)
  }

  private failInterruptedSources(): void {
    this.db.run(
      "UPDATE team_sources SET status = 'failed', error_message = ?, updated_at = MAX(updated_at + 1, ?) WHERE status = 'extracting'",
      INTERRUPTED, this.clock.now()
    )
  }

  async stopExtraction(): Promise<void> {
    if (!this.shutdown.signal.aborted) {
      this.shutdown.abort()
      this.jobs.clear()
      this.failInterruptedSources()
    }
    await this.activeQueue
  }

  evictIdle(): number {
    return this.dbPool.evictIdle() + this.teamVectorCache.evictIdle()
  }

  close(): void {
    this.teamVectorCache.clear()
    this.dbPool.closeAll()
  }

  private sourceRow(id: string): SourceRow | null {
    return this.db.query<SourceRow, [string]>(
      `SELECT *, ${SOURCE_COUNT_COLUMNS} FROM team_sources WHERE id = ?`
    ).get(id)
  }

  getSource(id: string) {
    const row = this.sourceRow(id)
    if (!row) return null
    const publishedRecords = row.published_count
      ? this.store.listRecordsPage({ sourceId: id, deprecated: false, limit: row.published_count }).records
      : []
    return {
      ...formatSourceSummary(row),
      cleanedText: row.cleaned_text,
      draftRecords: JSON.parse(row.draft_records_json) as TeamDraftRecord[],
      publishedRecords: publishedRecords.map(formatMeRecordPayload)
    }
  }

  listSources(options: { status?: SourceRow['status']; limit: number; offset: number }) {
    const db = this.db
    const where = options.status ? 'WHERE status = ?' : ''
    const bindings = options.status ? [options.status] : []
    const total = db.query<{ count: number }, string[]>(
      `SELECT COUNT(*) AS count FROM team_sources ${where}`
    ).get(...bindings)?.count ?? 0
    const sources = db.query<SourceSummaryRow, Array<string | number>>(
      `SELECT ${SOURCE_SUMMARY_COLUMNS}, ${SOURCE_COUNT_COLUMNS} FROM team_sources
       ${where} ORDER BY updated_at DESC, id LIMIT ? OFFSET ?`
    ).all(...bindings, options.limit, options.offset).map(formatSourceSummary)
    return { sources, total }
  }

  uploadSource(input: UploadSourceInput) {
    if (this.shutdown.signal.aborted) throw new TeamKnowledgeError(503, 'Server shutting down')
    const db = this.db
    const id = input.sourceId ?? crypto.randomUUID()
    const previous = input.sourceId ? this.sourceRow(id) : null
    if (input.sourceId && !previous) throw new TeamKnowledgeError(404, 'Source not found')
    if (previous?.content_hash === input.contentHash && !input.forceReextract && previous.status !== 'failed') {
      return { unchanged: true, source: this.getSource(id)! }
    }
    const now = this.clock.now()
    const userId = input.actor?.userId ?? null
    const name = input.actor?.name ?? null
    db.run(`
      INSERT INTO team_sources (
        id, title, source_url, format, filename, content_hash, cleaned_text, status,
        created_by_user_id, created_by_name, updated_by_user_id, updated_by_name, created_at, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, 'extracting', ?, ?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET
        title = excluded.title, source_url = excluded.source_url, format = excluded.format,
        filename = excluded.filename, content_hash = excluded.content_hash, cleaned_text = excluded.cleaned_text,
        status = excluded.status, error_message = NULL, draft_records_json = '[]',
        updated_by_user_id = excluded.updated_by_user_id, updated_by_name = excluded.updated_by_name,
        updated_at = MAX(team_sources.updated_at + 1, excluded.updated_at)
    `, id, input.title ?? previous?.title ?? input.filename ?? UNTITLED_DOCUMENT,
    input.sourceUrl ?? previous?.source_url ?? null, input.format, input.filename ?? previous?.filename ?? null,
    input.contentHash, input.cleanedText, userId, name, userId, name, now, now)

    this.jobs.delete(id)
    this.jobs.set(id, { scope: input.scope, project: input.project })
    this.abortActiveJob(id)
    this.startQueue()
    return { unchanged: false, source: this.getSource(id)! }
  }

  private startQueue(): void {
    if (this.activeQueue || this.shutdown.signal.aborted || this.jobs.size === 0) return
    this.activeQueue = Promise.resolve()
      .then(() => this.drainQueue())
      .catch(error => console.warn(`[proxy-server:team] Extraction queue failed: ${sanitizeClientErrorMessage(error)}`))
      .finally(() => {
        this.activeQueue = undefined
        this.startQueue()
      })
  }

  private abortActiveJob(id: string): void {
    if (this.activeJob?.id === id) this.activeJob.controller.abort()
  }

  private async drainQueue(): Promise<void> {
    while (!this.shutdown.signal.aborted && this.jobs.size) {
      const [id, job] = this.jobs.entries().next().value!
      const controller = new AbortController()
      this.activeJob = { id, controller }
      const signal = AbortSignal.any([this.shutdown.signal, controller.signal])
      try {
        const source = this.sourceRow(id)
        if (!source) continue
        if (!this.options.llm) throw new Error('Document extraction transport is unavailable')
        const { records, tokenUsage } = await extractDocumentRecordsCore({
          ...job, title: source.title, text: source.cleaned_text,
          model: DEFAULT_SETTINGS.extractionModel, signal
        }, this.options.llm)
        if (signal.aborted || this.jobs.get(id) !== job) continue
        const timestamp = this.clock.now()
        new SqliteTokenUsageRecorder({ namespace: TEAM_NAMESPACE, dbPool: this.dbPool }).record({
          ...tokenUsage, timestamp, source: 'extraction', model: DEFAULT_SETTINGS.extractionModel, runId: id
        })
        this.db.run(`
          UPDATE team_sources SET status = 'draft', draft_records_json = ?, updated_at = MAX(updated_at + 1, ?) WHERE id = ?
        `, JSON.stringify(records), timestamp, id)
      } catch (error) {
        if (!signal.aborted && this.jobs.get(id) === job) {
          this.db.run(`
            UPDATE team_sources SET status = 'failed', error_message = ?, updated_at = MAX(updated_at + 1, ?) WHERE id = ?
          `, sanitizeClientErrorMessage(error, [], 'Document extraction failed'), this.clock.now(), id)
        }
      } finally {
        this.activeJob = undefined
        if (this.jobs.get(id) === job) this.jobs.delete(id)
      }
    }
  }

  private prepareRecord(input: unknown, now: number): MemoryRecord {
    const record = normalizeTeamRecordInput(input, TEAM_RECORD_ID_PREFIX + crypto.randomUUID(), now)
    if (!record) {
      if (isPlainObject(input) && input.type === 'procedure'
        && asStringArray(input.steps, { filterEmpty: true, trim: true }).length > MAX_PROCEDURE_STEPS) {
        throw new TeamKnowledgeError(400, `Team procedures must have at most ${MAX_PROCEDURE_STEPS} steps`)
      }
      throw new TeamKnowledgeError(400, 'Invalid team record')
    }
    return record
  }

  private async prepareEmbeddings(records: MemoryRecord[], apiKey?: string): Promise<PreparedMemoryInsertRow[]> {
    const rows: PreparedMemoryInsertRow[] = []
    const { baseEmbedder } = this.options
    const dim = baseEmbedder.dimensions
    if (records.some(record => serializeRecord(record).length > CONTENT_MAX_LENGTH)) {
      throw new TeamKnowledgeError(400, `Record content exceeds ${CONTENT_MAX_LENGTH} characters`)
    }
    for (let offset = 0; offset < records.length; offset += EMBEDDING_BATCH_SIZE) {
      const batch = records.slice(offset, offset + EMBEDDING_BATCH_SIZE)
      const vectors = await baseEmbedder.embed(batch.map(record => buildEmbeddingInput(record)), { apiKey })
      if (vectors.length !== batch.length) throw new Error('Embedding service returned the wrong number of vectors')
      batch.forEach((record, index) => {
        rows.push({ record, embeddingBlob: encodeFloat32Blob(vectors[index]!, dim), embeddingDim: dim })
      })
    }
    return rows
  }

  private insertRows(rows: PreparedMemoryInsertRow[], now: number): void {
    insertPreparedMemoryBatch(this.db, rows, { embeddingDim: this.store.embeddingDim, nowMs: now })
    this.invalidate()
  }

  async createRecord(input: unknown, apiKey?: string): Promise<MemoryRecord> {
    const now = this.clock.now()
    const record = this.prepareRecord(input, now)
    this.insertRows(await this.prepareEmbeddings([record], apiKey), now)
    return (await this.store.getById(record.id))!
  }

  async promotePersonalRecord(personalStore: SqliteMemoryStore, id: string, apiKey?: string): Promise<MemoryRecord> {
    const resolution = isTeamRecordId(id) ? undefined : await personalStore.resolveRecordByIdOrPrefix(id)
    if (resolution?.status === 'ambiguous') throw new TeamKnowledgeError(409, 'Personal record ID is ambiguous')
    if (resolution?.status !== 'resolved') throw new TeamKnowledgeError(404, 'Personal record not found')
    const original = await personalStore.getById(resolution.record.id, { includeEmbedding: true })
    if (!original || isTeamRecord(original)) throw new TeamKnowledgeError(404, 'Personal record not found')
    if (original.deprecated) throw new TeamKnowledgeError(409, 'Deprecated personal records cannot be promoted')
    const now = this.clock.now()
    const record = this.prepareRecord(publishablePersonalFields(original), now)
    if (record.type === 'warning') delete record.synthesizedAt
    const { embedding } = original
    const dim = this.store.embeddingDim
    let embeddingBlob: Uint8Array | undefined
    if (embedding?.length === dim && !needsEmbeddingRefresh(original, record)) {
      try { embeddingBlob = encodeFloat32Blob(embedding, dim) } catch { /* Re-embed invalid vectors. */ }
    }
    this.insertRows(embeddingBlob
      ? [{ record, embeddingBlob, embeddingDim: dim }]
      : await this.prepareEmbeddings([record], apiKey), now)
    return (await this.store.getById(record.id))!
  }

  loadSessionRecords(ids: string[], nowMs: number): MemoryRecord[] {
    try {
      return loadMemoryRecordsByIds(this.db, ids, nowMs).map(record => ({ ...record, kind: 'team' }))
    } catch (error) {
      console.warn(`[proxy-server:team] Session hydration failed: ${sanitizeClientErrorMessage(error)}`)
      return []
    }
  }

  incrementCounters(deltas: MemoryCounterDelta[]): Promise<number> {
    return this.store.incrementCounters(deltas)
  }

  async publishSource(
    id: string, records: readonly unknown[], options: PublishSourceOptions = {}
  ) {
    const source = this.sourceRow(id)
    if (!source) throw new TeamKnowledgeError(404, 'Source not found')
    const { expectedUpdatedAt = source.updated_at, expectedRevision = source.revision, replaceExisting = true, actor, apiKey } = options
    if (source.updated_at !== expectedUpdatedAt || source.revision !== expectedRevision) {
      throw new TeamKnowledgeError(409, DRAFT_CONFLICT)
    }
    if (source.status !== 'draft' && source.status !== 'published') {
      throw new TeamKnowledgeError(409, 'Source must have a completed draft before publishing')
    }
    const revision = source.revision + (source.published_at === null ? 0 : 1)
    const now = this.clock.now()
    const title = sanitizeTeamSourceTitle(source.title) ?? UNTITLED_DOCUMENT
    const prepared: MemoryRecord[] = []
    for (const input of records) {
      if (!isPlainObject(input)) throw new TeamKnowledgeError(400, 'Invalid document record')
      if (input.type === 'command') throw new TeamKnowledgeError(400, 'Document records cannot be commands')
      if ((input.section != null && typeof input.section !== 'string')
        || (input.sourceExcerpt != null && typeof input.sourceExcerpt !== 'string')) {
        throw new TeamKnowledgeError(400, 'Document section and excerpt must be strings')
      }
      const section = typeof input.section === 'string' ? input.section.trim() : undefined
      const record = this.prepareRecord(input, now)
      if (!record.sourceExcerpt?.trim()) delete record.sourceExcerpt
      record.teamSource = {
        id, title, ...(source.source_url ? { url: source.source_url } : {}),
        ...(section ? { section } : {}), revision
      }
      prepared.push(record)
    }

    const rows = await this.prepareEmbeddings(prepared, apiKey)
    const db = this.db
    const publishedAt = this.clock.now()
    const deprecatedCount = db.transaction(() => {
      const current = db.query<Pick<SourceRow, 'updated_at' | 'revision'>, [string]>(
        'SELECT updated_at, revision FROM team_sources WHERE id = ?'
      ).get(id)
      if (!current || current.updated_at !== expectedUpdatedAt || current.revision !== expectedRevision) {
        throw new TeamKnowledgeError(409, DRAFT_CONFLICT)
      }
      const deprecated = replaceExisting
        ? db.run(`
          UPDATE memories SET deprecated = 1, deprecated_at = ?, deprecated_reason = ?
          WHERE deprecated = 0 AND id IN (SELECT memory_id FROM team_source_records WHERE source_id = ?)
        `, publishedAt, `Superseded by source revision ${revision}`, id).changes
        : 0
      insertPreparedMemoryBatch(db, rows, { embeddingDim: this.store.embeddingDim, nowMs: now })
      const link = db.prepare(`
        INSERT INTO team_source_records(source_id, memory_id, revision, section, source_excerpt)
        VALUES (?, ?, ?, ?, ?)
      `)
      for (const record of prepared) {
        link.run(id, record.id, revision, record.teamSource?.section ?? null, record.sourceExcerpt ?? null)
      }
      db.run(`
        UPDATE team_sources SET status = 'published', revision = ?, draft_records_json = '[]',
          updated_by_user_id = ?, updated_by_name = ?, published_at = ?, updated_at = MAX(updated_at + 1, ?) WHERE id = ?
      `, revision, actor?.userId ?? null, actor?.name ?? null, publishedAt, publishedAt, id)
      return deprecated
    }).immediate()
    this.invalidate()
    return { source: this.getSource(id)!, publishedCount: rows.length, deprecatedCount }
  }

  deleteSource(id: string): number {
    const db = this.db
    const deprecatedCount = db.transaction(() => {
      if (!db.run('DELETE FROM team_sources WHERE id = ?', id).changes) {
        throw new TeamKnowledgeError(404, 'Source not found')
      }
      const result = db.run(`
        UPDATE memories SET deprecated = 1, deprecated_at = ?, deprecated_reason = 'Source removed by admin'
        WHERE deprecated = 0 AND id IN (SELECT memory_id FROM team_source_records WHERE source_id = ?)
      `, this.clock.now(), id)
      db.run('DELETE FROM team_source_records WHERE source_id = ?', id)
      return result.changes
    }).immediate()
    this.invalidate()
    this.jobs.delete(id)
    this.abortActiveJob(id)
    return deprecatedCount
  }
}
