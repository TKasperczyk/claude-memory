import { createHash } from 'node:crypto'
import path from 'node:path'
import type { Database } from 'bun:sqlite'
import {
  CONTENT_MAX_LENGTH,
  DEFAULT_SETTINGS,
  MAX_PROCEDURE_STEPS,
  SOURCE_EXCERPT_MAX_LENGTH,
  TEAM_RECORD_ID_PREFIX,
  TEAM_ARCHITECTURE_NEIGHBOR_LIMIT,
  addTokenUsage,
  analyzeTeamRecordReconciliation,
  asStringArray,
  buildEmbeddingInput,
  chunkDocumentForExtraction,
  cosineSimilarity,
  extractDocumentRecordsCore,
  getTeamRecordContent,
  hasTeamKnowledgeInjection,
  isPlainObject,
  isSameScopeAndProject,
  isTeamArchitectureRecord,
  isTeamRecord,
  isTeamRecordId,
  mergeRecords,
  needsEmbeddingRefresh,
  normalizePortableProject,
  normalizeTeamRecordInput,
  prepareTeamDocumentText,
  redactSecrets,
  sanitizeTeamRecord,
  resolveProject,
  sanitizeTeamSourceTitle,
  serializeRecord,
  systemClock,
  type Clock,
  type EmbeddingClient,
  type EmbeddingVector,
  type NeighborCandidate,
  type LlmTransport,
  type MemoryCounterDelta,
  type MemoryRecord,
  type RecordScope,
  type TeamRecordReview,
  type TeamSourceMetadata,
  type TeamSourceRef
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
const ARCHITECTURE_NEIGHBORS_PER_SOURCE = 2
const REVIEW_REFRESHED = 'Team Knowledge review changed. Reload the draft and review the updated decisions.'
const BANK_BUSY = 'Team Knowledge changed during publication. Retry with the latest draft.'
const SOURCE_COLUMNS = {
  source_updated_at: 'INTEGER',
  source_kind: 'TEXT',
  source_status: 'TEXT',
  canonical_url: 'TEXT',
  published_snapshot_json: 'TEXT',
  draft_project_hint: 'TEXT',
  draft_scope_hint: 'TEXT'
} as const

export function canonicalTeamSourceUrl(value: string): string {
  const url = new URL(value)
  if (url.protocol !== 'http:' && url.protocol !== 'https:') throw new Error('Invalid source URL')
  url.hash = ''
  url.pathname = url.pathname.replace(/\/+$/, '') || '/'
  url.searchParams.sort()
  return url.href
}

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
      provenance_json TEXT,
      manually_edited INTEGER NOT NULL DEFAULT 0,
      PRIMARY KEY (source_id, memory_id)
    );
    CREATE INDEX IF NOT EXISTS team_source_records_memory_id ON team_source_records(memory_id);
    CREATE TABLE IF NOT EXISTS team_bank_version (generation INTEGER NOT NULL);
    INSERT INTO team_bank_version SELECT 0 WHERE NOT EXISTS (SELECT 1 FROM team_bank_version);
    CREATE TRIGGER IF NOT EXISTS team_bank_insert AFTER INSERT ON memories BEGIN
      UPDATE team_bank_version SET generation = generation + 1;
    END;
    CREATE TRIGGER IF NOT EXISTS team_bank_delete AFTER DELETE ON memories BEGIN
      UPDATE team_bank_version SET generation = generation + 1;
    END;
    CREATE TRIGGER IF NOT EXISTS team_bank_update
    AFTER UPDATE OF content_json, deprecated, embedding, scope, project ON memories
    WHEN OLD.content_json IS NOT NEW.content_json OR OLD.deprecated IS NOT NEW.deprecated
      OR OLD.embedding IS NOT NEW.embedding OR OLD.scope IS NOT NEW.scope OR OLD.project IS NOT NEW.project
    BEGIN
      UPDATE team_bank_version SET generation = generation + 1;
    END;
  `)
  db.transaction(() => {
    const existing = new Set(db.query<{ name: string }, []>('PRAGMA table_info(team_sources)').all().map(row => row.name))
    for (const [column, type] of Object.entries(SOURCE_COLUMNS)) {
      if (!existing.has(column)) db.exec(`ALTER TABLE team_sources ADD COLUMN ${column} ${type}`)
    }
    if (!db.query<{ name: string }, []>('PRAGMA table_info(team_source_records)').all()
      .some(column => column.name === 'provenance_json')) {
      db.exec('ALTER TABLE team_source_records ADD COLUMN provenance_json TEXT')
    }
    const legacyUrls = db.query<{ id: string; source_url: string }, []>(
      'SELECT id, source_url FROM team_sources WHERE source_url IS NOT NULL AND canonical_url IS NULL'
    ).all()
    const setUrl = db.prepare('UPDATE team_sources SET canonical_url = ? WHERE id = ?')
    for (const row of legacyUrls) {
      try { setUrl.run(canonicalTeamSourceUrl(row.source_url), row.id) } catch { /* Leave invalid legacy URLs unchanged. */ }
    }
    db.exec(`
      CREATE INDEX IF NOT EXISTS team_sources_content_hash ON team_sources(content_hash);
      CREATE INDEX IF NOT EXISTS team_sources_canonical_url ON team_sources(canonical_url);
    `)
  }).immediate()
}

interface SourceRow {
  id: string
  title: string
  source_url: string | null
  canonical_url: string | null
  source_updated_at: number | null
  source_kind: TeamSourceMetadata['sourceKind'] | null
  source_status: TeamSourceMetadata['sourceStatus'] | null
  published_snapshot_json: string | null
  draft_project_hint: string | null
  draft_scope_hint: RecordScope | null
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

type SourceSummaryRow = Omit<SourceRow, 'cleaned_text' | 'draft_records_json' | 'canonical_url' | 'published_snapshot_json' | 'draft_project_hint' | 'draft_scope_hint'>
type DraftContent = Exclude<MemoryRecord, { type: 'command' }> & {
  section?: string
}
type ReviewedTarget = { id: string; version: string; kind: 'bank' | 'draft' }
type ReviewedDraftRecord = DraftContent & {
  review?: TeamRecordReview
  reviewKey?: string
  targetVersions?: ReviewedTarget[]
  targetVersion?: string // Legacy annotations are refreshed on the next publish.
}
const SNAPSHOT_COLUMNS = [
  'title', 'source_url', 'canonical_url', 'format', 'filename', 'content_hash', 'cleaned_text',
  'source_updated_at', 'source_kind', 'source_status', 'draft_scope_hint', 'draft_project_hint', 'updated_by_user_id', 'updated_by_name'
] as const satisfies readonly (keyof SourceRow)[]
type PublishedSourceSnapshot = Pick<SourceRow, typeof SNAPSHOT_COLUMNS[number]>

function publishedSourceSnapshot(row: SourceRow | null): string | null {
  return row?.status === 'published'
    ? JSON.stringify(Object.fromEntries(SNAPSHOT_COLUMNS.map(key => [key, row[key]])))
    : row?.published_snapshot_json ?? null
}

function sourceMetadata(row: SourceSummaryRow): TeamSourceMetadata {
  return {
    sourceUpdatedAt: row.source_updated_at ?? undefined,
    sourceKind: row.source_kind ?? undefined,
    sourceStatus: row.source_status ?? undefined
  }
}

function readDraft(row: SourceRow): ReviewedDraftRecord[] {
  return (JSON.parse(row.draft_records_json) as ReviewedDraftRecord[]).flatMap(draft => {
    const safe = sanitizeTeamRecord(draft)
    return safe ? [safe] : []
  })
}
const SOURCE_SUMMARY_COLUMNS = `id, title, source_url, format, filename, content_hash, revision, status,
  error_message, created_by_user_id, created_by_name, updated_by_user_id, updated_by_name,
  created_at, updated_at, published_at, source_updated_at, source_kind, source_status`
const SOURCE_COUNT_COLUMNS = `
  json_array_length(draft_records_json) AS draft_count,
  (SELECT COUNT(*) FROM team_source_records tsr JOIN memories m ON m.id = tsr.memory_id
   WHERE tsr.source_id = team_sources.id AND m.deprecated = 0) AS published_count`

function formatSourceSummary(row: SourceSummaryRow) {
  return {
    id: row.id,
    title: row.title,
    sourceUrl: row.source_url,
    sourceUpdatedAt: row.source_updated_at,
    sourceKind: row.source_kind,
    sourceStatus: row.source_status,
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

interface UploadSourceInput extends NormalizedDocument, TeamSourceMetadata {
  sourceId?: string
  forceReextract?: boolean
  sourceUrl?: string
  filename?: string
  scope?: RecordScope
  project?: string
  actor?: AuditActor
  apiKey?: string
}

type ExtractionJob = Pick<UploadSourceInput, 'apiKey'>

export class TeamKnowledgeError extends Error {
  constructor(readonly status: number, message: string, readonly details?: object) {
    super(message)
  }
}

class TeamSqliteMemoryStore extends SqliteMemoryStore {
  protected override hydrateRow(row: StoredMemoryRow, includeEmbeddings: boolean): MemoryRecord | null {
    const record = super.hydrateRow(row, includeEmbeddings)
    return record ? { ...record, kind: 'team' } : null
  }

  protected override prepareWriteRecord(record: MemoryRecord, apiKey?: string): MemoryRecord {
    return requireSafeTeamRecord(record, apiKey)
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

function requireSafeTeamRecord<T extends MemoryRecord>(record: T, apiKey?: string): T {
  const validated = sanitizeTeamRecord(record, [apiKey])
  if (!validated) throw new TeamKnowledgeError(400, 'Invalid or unsafe team record')
  return validated
}

function hashText(value: string): string {
  return createHash('sha256').update(value).digest('hex')
}

function reviewedContentKey(record: MemoryRecord): string {
  return JSON.stringify([record.type, record.scope, resolveProject(record), buildEmbeddingInput(record)])
}

function recordVersion(record: MemoryRecord): string {
  return hashText(JSON.stringify({
    ...publishablePersonalFields(record), teamSource: record.teamSource, sourceExcerpt: record.sourceExcerpt,
    timestamp: record.timestamp, observedAt: record.observedAt, deprecated: record.deprecated
  }))
}

export interface TeamPublishAction {
  draftRecordId: string
  action: 'update' | 'supersede' | 'link' | 'add'
}

interface DraftVersion {
  expectedUpdatedAt?: number
  expectedRevision?: number
}

interface PublishSourceOptions extends DraftVersion {
  replaceExisting?: boolean
  actor?: AuditActor
  actions?: TeamPublishAction[]
  apiKey?: string
  signal?: AbortSignal
}

type SourcePublication = {
  kind: TeamPublishAction['action']
  record: DraftContent
  targets: ReviewedTarget[]
  vector?: EmbeddingVector
  suggestedRecord?: MemoryRecord
}

interface PublicationPlan {
  operations: SourcePublication[]
  refreshedDraft?: ReviewedDraftRecord[]
  issue?: string
}

const APPROVAL_STATUS = { add: 'conflict', link: 'duplicate', update: 'update', supersede: 'supersede' } as const

function reviewSignature(draft: ReviewedDraftRecord): string {
  const review = draft.review
  return JSON.stringify([
    review?.status, review?.relatedRecordId, review?.relatedKind, review?.additionalRelatedRecordIds,
    review?.suggestedRecord && getTeamRecordContent(review.suggestedRecord), draft.targetVersions ?? []
  ])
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
  private publishing = Promise.resolve()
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
      cleanedText: prepareTeamDocumentText(row.cleaned_text),
      draftRecords: readDraft(row).map(({ reviewKey, targetVersions, targetVersion, ...draft }) => draft),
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

  findMatchingSource(contentHash: string, sourceUrl?: string, excludeSourceId?: string) {
    const inheritedUrl = excludeSourceId && !sourceUrl ? this.sourceRow(excludeSourceId)?.source_url : null
    const url = sourceUrl ?? inheritedUrl
    const canonicalUrl = url ? canonicalTeamSourceUrl(url) : null
    const find = (column: 'content_hash' | 'canonical_url', value: string | null) => {
      if (!value) return null
      const row = this.db.query<SourceSummaryRow, [string, string, string]>(`
        SELECT ${SOURCE_SUMMARY_COLUMNS}, ${SOURCE_COUNT_COLUMNS} FROM team_sources
        WHERE id <> ? AND (${column} = ? OR json_extract(published_snapshot_json, '$.${column}') = ?)
        ORDER BY published_at IS NULL, created_at, id LIMIT 1
      `).get(excludeSourceId ?? '', value, value)
      return row && formatSourceSummary(row)
    }
    const hashMatch = find('content_hash', contentHash)
    const urlMatch = find('canonical_url', canonicalUrl)
    if (hashMatch && urlMatch && hashMatch.id !== urlMatch.id) {
      return { matchedBy: 'conflict' as const, matches: { contentHash: hashMatch, canonicalUrl: urlMatch } }
    }
    if (hashMatch) return { matchedBy: 'contentHash' as const, source: hashMatch }
    if (urlMatch) return { matchedBy: 'canonicalUrl' as const, source: urlMatch }
    return null
  }

  uploadSource(input: UploadSourceInput) {
    if (this.shutdown.signal.aborted) throw new TeamKnowledgeError(503, 'Server shutting down')
    const db = this.db
    const id = input.sourceId ?? crypto.randomUUID()
    const cleanedText = prepareTeamDocumentText(input.cleanedText, [input.apiKey])
    const contentHash = cleanedText === input.cleanedText ? input.contentHash : hashText(cleanedText)
    const result = db.transaction(() => {
      const previous = input.sourceId ? this.sourceRow(id) : null
      if (input.sourceId && !previous) throw new TeamKnowledgeError(404, 'Source not found')
      const title = redactSecrets(input.title ?? previous?.title ?? input.filename ?? UNTITLED_DOCUMENT, [input.apiKey])
      const rawFilename = input.filename ?? previous?.filename ?? null
      const filename = rawFilename && redactSecrets(rawFilename, [input.apiKey])
      const rawProject = input.project ?? previous?.draft_project_hint ?? null
      const project = rawProject && redactSecrets(rawProject, [input.apiKey])
      const scope = input.scope ?? previous?.draft_scope_hint ?? null
      const rawUrl = input.sourceUrl ?? previous?.source_url ?? null
      const sourceUrl = rawUrl && redactSecrets(rawUrl, [input.apiKey])
      if (hasTeamKnowledgeInjection([title, filename, project, sourceUrl])) {
        throw new TeamKnowledgeError(400, 'Invalid document title, source URL, filename or project hint')
      }
      const match = this.findMatchingSource(contentHash, sourceUrl ?? undefined, input.sourceId)
      if (match) {
        if (match.matchedBy === 'conflict' || input.sourceId) {
          throw new TeamKnowledgeError(409,
            match.matchedBy === 'conflict' ? 'Document content and URL match different sources' : 'This re-upload matches another source',
            { duplicate: true, ...match })
        }
        return { unchanged: true as const, duplicate: true as const, ...match }
      }
      const metadata = {
        sourceUpdatedAt: input.sourceUpdatedAt ?? previous?.source_updated_at ?? null,
        sourceKind: input.sourceKind ?? previous?.source_kind ?? null,
        sourceStatus: input.sourceStatus ?? previous?.source_status ?? null
      }
      if (previous?.content_hash === contentHash && !input.forceReextract && previous.status !== 'failed'
        && previous.title === title && previous.filename === filename && previous.format === input.format
        && previous.draft_scope_hint === scope && previous.draft_project_hint === project
        && previous.source_url === sourceUrl && previous.source_updated_at === metadata.sourceUpdatedAt
        && previous.source_kind === metadata.sourceKind && previous.source_status === metadata.sourceStatus) {
        return { unchanged: true as const, source: this.getSource(id)! }
      }
      const snapshot = publishedSourceSnapshot(previous)
      const now = this.clock.now()
      const userId = input.actor?.userId ?? null
      const name = input.actor?.name ?? null
      db.run(`
        INSERT INTO team_sources (
          id, title, source_url, canonical_url, format, filename, content_hash, cleaned_text, status,
          source_updated_at, source_kind, source_status, published_snapshot_json, draft_project_hint, draft_scope_hint,
          created_by_user_id, created_by_name, updated_by_user_id, updated_by_name, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'extracting', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
          title = excluded.title, source_url = excluded.source_url, canonical_url = excluded.canonical_url,
          format = excluded.format, filename = excluded.filename, content_hash = excluded.content_hash,
          cleaned_text = excluded.cleaned_text, status = excluded.status, error_message = NULL, draft_records_json = '[]',
          source_updated_at = excluded.source_updated_at, source_kind = excluded.source_kind,
          source_status = excluded.source_status, published_snapshot_json = excluded.published_snapshot_json,
          draft_project_hint = excluded.draft_project_hint, draft_scope_hint = excluded.draft_scope_hint,
          updated_by_user_id = excluded.updated_by_user_id, updated_by_name = excluded.updated_by_name,
          updated_at = MAX(team_sources.updated_at + 1, excluded.updated_at)
      `, id, title,
      sourceUrl, sourceUrl ? canonicalTeamSourceUrl(sourceUrl) : null,
      input.format, filename, contentHash, cleanedText,
      metadata.sourceUpdatedAt, metadata.sourceKind, metadata.sourceStatus, snapshot, project, scope,
      userId, name, userId, name, now, now)
      return { unchanged: false as const, source: this.getSource(id)! }
    }).immediate()
    if (result.unchanged) return result

    this.jobs.delete(id)
    this.jobs.set(id, { apiKey: input.apiKey })
    this.abortActiveJob(id)
    this.startQueue()
    return result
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
          scope: source.draft_scope_hint ?? undefined, project: source.draft_project_hint ?? undefined,
          title: source.title, text: source.cleaned_text,
          ...sourceMetadata(source), model: DEFAULT_SETTINGS.extractionModel, signal, secrets: [job.apiKey]
        }, this.options.llm)
        if (signal.aborted || this.jobs.get(id) !== job) continue
        const review = await this.reviewRecords(records, source, { ...job, signal })
        if (signal.aborted || this.jobs.get(id) !== job) continue
        const timestamp = this.clock.now()
        new SqliteTokenUsageRecorder({ namespace: TEAM_NAMESPACE, dbPool: this.dbPool }).record({
          ...addTokenUsage(tokenUsage, review.tokenUsage), timestamp, source: 'extraction', model: DEFAULT_SETTINGS.extractionModel, runId: id
        })
        this.db.run(`
          UPDATE team_sources SET status = 'draft', draft_records_json = ?, updated_at = MAX(updated_at + 1, ?) WHERE id = ?
        `, JSON.stringify([...review.drafts.values()]), timestamp, id)
      } catch (error) {
        if (!signal.aborted && this.jobs.get(id) === job) {
          this.db.run(`
            UPDATE team_sources SET status = 'failed', error_message = ?, updated_at = MAX(updated_at + 1, ?) WHERE id = ?
          `, sanitizeClientErrorMessage(error, [job.apiKey], 'Document extraction failed'), this.clock.now(), id)
        }
      } finally {
        this.activeJob = undefined
        if (this.jobs.get(id) === job) this.jobs.delete(id)
      }
    }
  }

  private prepareRecord(
    input: unknown, now: number, options: { sourceUpdatedAt?: number; apiKey?: string; id?: string } = {}
  ): MemoryRecord {
    const record = normalizeTeamRecordInput(
      input, options.id ?? TEAM_RECORD_ID_PREFIX + crypto.randomUUID(), now, options.sourceUpdatedAt, [options.apiKey]
    )
    if (!record) {
      if (isPlainObject(input) && input.type === 'procedure'
        && asStringArray(input.steps, { filterEmpty: true, trim: true }).length > MAX_PROCEDURE_STEPS) {
        throw new TeamKnowledgeError(400, `Team procedures must have at most ${MAX_PROCEDURE_STEPS} steps`)
      }
      throw new TeamKnowledgeError(400, 'Invalid team record')
    }
    return record
  }

  private async embedRecords(records: readonly MemoryRecord[], apiKey?: string, signal?: AbortSignal): Promise<EmbeddingVector[]> {
    const { baseEmbedder } = this.options
    const result: EmbeddingVector[] = []
    if (records.some(record => serializeRecord(record).length > CONTENT_MAX_LENGTH)) {
      throw new TeamKnowledgeError(400, `Record content exceeds ${CONTENT_MAX_LENGTH} characters`)
    }
    for (let offset = 0; offset < records.length; offset += EMBEDDING_BATCH_SIZE) {
      signal?.throwIfAborted()
      const batch = records.slice(offset, offset + EMBEDDING_BATCH_SIZE)
      const vectors = await baseEmbedder.embed(batch.map(record => buildEmbeddingInput(record)), { apiKey, signal })
      if (vectors.length !== batch.length) throw new Error('Embedding service returned the wrong number of vectors')
      result.push(...vectors)
    }
    return result
  }

  private prepareEmbeddedRow(record: MemoryRecord, vector: EmbeddingVector): PreparedMemoryInsertRow {
    const dim = this.store.embeddingDim
    return { record, embeddingBlob: encodeFloat32Blob(vector, dim), embeddingDim: dim }
  }

  private async prepareEmbeddings(records: MemoryRecord[], apiKey?: string): Promise<PreparedMemoryInsertRow[]> {
    const vectors = await this.embedRecords(records, apiKey)
    return records.map((record, index) => this.prepareEmbeddedRow(record, vectors[index]!))
  }

  private async reviewRecords(
    records: readonly DraftContent[], source: SourceRow,
    options: { apiKey?: string; signal?: AbortSignal; reviewIds?: ReadonlySet<string>; prior?: Map<string, ReviewedDraftRecord> } = {}
  ) {
    const safeRecords = records.map(record => requireSafeTeamRecord(record, options.apiKey))
    const vectors = await this.embedRecords(safeRecords, options.apiKey, options.signal)
    const project = source.draft_project_hint
    const projectHint = project ? normalizePortableProject(/[:/\\]/.test(project) ? project : `repo:${project}`).project : undefined
    const contexts = new Map<string, { key: string; targets: Map<string, ReviewedTarget> }>()
    const { reviews, tokenUsage } = await analyzeTeamRecordReconciliation(
      safeRecords.map((record, index) => ({ ...record, embedding: Array.from(vectors[index]!) })),
      {
        store: this.store, llm: this.options.llm, model: DEFAULT_SETTINGS.maintenanceModel,
        source: sourceMetadata(source), sourceTitle: source.title, projectHint, signal: options.signal,
        secrets: [options.apiKey], reviewIds: options.reviewIds,
        reuseReview: (incoming, neighbors) => {
          const targets = new Map<string, ReviewedTarget>(neighbors.map(({ record, fromDraft }) => [record.id, {
            id: record.id, kind: fromDraft ? 'draft' : 'bank',
            version: fromDraft ? hashText(JSON.stringify(getTeamRecordContent(record))) : recordVersion(record)
          }]))
          const key = hashText(JSON.stringify([getTeamRecordContent(incoming), [...targets.values()]]))
          contexts.set(incoming.id, { key, targets })
          const previous = options.prior?.get(incoming.id)
          return previous?.reviewKey === key ? previous.review : undefined
        },
        findProjectArchitecture: (project, incoming, excludeIds) => this.findProjectArchitecture(project, incoming, excludeIds)
      }
    )
    const drafts = new Map<string, ReviewedDraftRecord>()
    const vectorsById = new Map<string, EmbeddingVector>()
    let index = 0
    for (const [offset, record] of safeRecords.entries()) {
      if (options.reviewIds && !options.reviewIds.has(record.id)) continue
      const review = reviews[index++]!
      const context = contexts.get(record.id)!
      const targetIds = [review.relatedRecordId, ...review.additionalRelatedRecordIds ?? []]
      const targetVersions = targetIds.flatMap(id => {
        const target = id && context.targets.get(id)
        return target ? [target] : []
      })
      // Drafts have one ephemeral ID and citation, independent of the next publication revision.
      const { teamSource, ...draft } = record
      drafts.set(record.id, { ...draft, review, reviewKey: context.key, targetVersions })
      vectorsById.set(record.id, vectors[offset]!)
    }
    return { drafts, vectorsById, tokenUsage }
  }

  private async findProjectArchitecture(
    project: string, incoming: MemoryRecord, excludeIds: ReadonlySet<string>
  ): Promise<NeighborCandidate[]> {
    const rows = this.db.query<{ id: string }, [string]>(`
      SELECT id FROM memories WHERE project = ? AND scope = 'project' AND deprecated = 0
      ORDER BY timestamp DESC, id
    `).all(project)
    const ids = rows.map(row => row.id).filter(id => id !== incoming.id && !excludeIds.has(id))
    const candidates = (await this.store.getByIds(ids)).filter(record =>
      !record.deprecated && isTeamArchitectureRecord(record)
        && record.teamSource?.sourceStatus !== 'historical' && record.teamSource?.sourceStatus !== 'superseded')
    const records = await this.store.getByIds(candidates.map(record => record.id), { includeEmbeddings: true })
    const ranked = records
      .map(({ embedding, ...record }) => ({
        record, similarity: incoming.embedding && embedding ? cosineSimilarity(incoming.embedding, embedding) : 0
      }))
      .sort((a, b) => Number(b.record.teamSource?.sourceStatus === 'current') - Number(a.record.teamSource?.sourceStatus === 'current')
        || b.similarity - a.similarity)
    // Keep a single source's often-repetitive claims from crowding out independent evidence.
    const perSource = new Map<string, number>()
    return ranked.filter(({ record }) => {
      const key = record.teamSource?.id ?? record.id
      const count = perSource.get(key) ?? 0
      if (count >= ARCHITECTURE_NEIGHBORS_PER_SOURCE) return false
      perSource.set(key, count + 1)
      return true
    }).slice(0, TEAM_ARCHITECTURE_NEIGHBOR_LIMIT)
  }

  private insertRows(rows: PreparedMemoryInsertRow[], now: number): void {
    insertPreparedMemoryBatch(this.db, rows, { embeddingDim: this.store.embeddingDim, nowMs: now })
    this.invalidate()
  }

  async createRecord(input: unknown, apiKey?: string): Promise<MemoryRecord> {
    const now = this.clock.now()
    const record = this.prepareRecord(input, now, { apiKey })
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
    const record = this.prepareRecord(publishablePersonalFields(original), now, { apiKey })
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

  publishSource(id: string, records: readonly unknown[], options: PublishSourceOptions = {}) {
    const source = this.sourceRow(id)
    if (!source) throw new TeamKnowledgeError(404, 'Source not found')
    const version = {
      expectedUpdatedAt: options.expectedUpdatedAt ?? source.updated_at,
      expectedRevision: options.expectedRevision ?? source.revision
    }
    // Serialize the read/prepare/commit sequence so two source publishes cannot miss each other.
    const result = this.publishing.then(() => this.publishSourceRevision(id, records, { ...options, ...version }))
    this.publishing = result.then(() => {}, () => {})
    return result
  }

  private assertSourceVersion(source: SourceRow | null, version: DraftVersion): asserts source is SourceRow {
    if (!source || (version.expectedUpdatedAt !== undefined && source.updated_at !== version.expectedUpdatedAt)
      || (version.expectedRevision !== undefined && source.revision !== version.expectedRevision)) {
      throw new TeamKnowledgeError(409, DRAFT_CONFLICT)
    }
  }

  private async planPublication(
    source: SourceRow, records: readonly unknown[], options: PublishSourceOptions
  ): Promise<PublicationPlan> {
    const { actions = [], apiKey, signal } = options
    if (hasTeamKnowledgeInjection([source.title, source.source_url, source.draft_project_hint])) {
      throw new TeamKnowledgeError(400, 'Invalid or unsafe document source metadata')
    }
    if (!records.length && !actions.length) {
      throw new TeamKnowledgeError(400, 'No records or actions approved. Use discard to publish nothing.')
    }
    const now = this.clock.now()
    const previous = readDraft(source)
    const prior = new Map(previous.map(draft => [draft.id, draft]))
    const byContent = new Map(previous.map(draft => [reviewedContentKey(draft), draft]))
    const selections = new Map<string, { record: DraftContent; action?: TeamPublishAction['action'] }>()
    let chunks: ReturnType<typeof chunkDocumentForExtraction> | undefined

    const submissions = [
      ...records.map(input => ({ input, action: undefined })),
      ...actions.map(({ draftRecordId, action }) => ({ input: prior.get(draftRecordId), action }))
    ]
    for (const { input, action } of submissions) {
      if (!input && action) throw new TeamKnowledgeError(409, 'Publish action does not match the reviewed draft')
      if (!isPlainObject(input) || input.type === 'command') throw new TeamKnowledgeError(400, 'Invalid document record')
      if ((input.section != null && typeof input.section !== 'string')
        || (input.sourceExcerpt != null && typeof input.sourceExcerpt !== 'string')) {
        throw new TeamKnowledgeError(400, 'Document section and excerpt must be strings')
      }
      const record = this.prepareRecord(input, now, { sourceUpdatedAt: source.source_updated_at ?? undefined, apiKey })
      if (record.type === 'command') throw new TeamKnowledgeError(400, 'Document records cannot be commands')
      const matched = typeof input.id === 'string' ? prior.get(input.id) : undefined
      const draft = matched ?? byContent.get(reviewedContentKey(record))
      if (draft) record.id = draft.id
      if (selections.has(record.id)) throw new TeamKnowledgeError(409, 'Draft record was approved more than once')

      const sameContent = draft && reviewedContentKey(draft) === reviewedContentKey(record)
      const section = typeof input.section === 'string'
        ? redactSecrets(input.section.trim(), [apiKey]) : sameContent ? draft.section : undefined
      if (sameContent) {
        if (input.sourceExcerpt === undefined) record.sourceExcerpt = draft.sourceExcerpt
        if (input.historyPreview === undefined) record.historyPreview = draft.historyPreview
      }
      if (!record.sourceExcerpt?.trim()) delete record.sourceExcerpt
      else {
        chunks ??= chunkDocumentForExtraction(prepareTeamDocumentText(source.cleaned_text, [apiKey]))
        if (!chunks.some(chunk => chunk.sections.some(part => (!section || part.section === section)
          && chunk.text.slice(part.start, part.end).includes(record.sourceExcerpt!)))) {
          throw new TeamKnowledgeError(400, 'Source excerpt must be a verbatim quote from its document section')
        }
      }
      selections.set(record.id, { record: { ...record, section }, action })
    }

    // Keep the draft's rank and compare edited records and explicit overrides in the same batch.
    const context = [
      ...previous.map(({ review, reviewKey, targetVersions, targetVersion, ...draft }) => selections.get(draft.id)?.record ?? draft),
      ...[...selections.values()].filter(({ record }) => !prior.has(record.id)).map(({ record }) => record)
    ]
    const { drafts, vectorsById } = await this.reviewRecords(context, source, {
      apiKey, signal, prior, reviewIds: new Set(selections.keys())
    })
    const operations: SourcePublication[] = []
    const claimedTargets = new Set<string>()
    let issue: string | undefined
    let refresh = false

    for (const [id, updated] of drafts) {
      const { record, action } = selections.get(id)!
      const before = prior.get(id)
      const { review, targetVersions = [] } = updated
      const status = review!.status
      const changed = !before || reviewSignature(before) !== reviewSignature(updated)
      const edited = !before || JSON.stringify(getTeamRecordContent(record)) !== JSON.stringify(getTeamRecordContent(before))
      let kind: SourcePublication['kind']
      if (action) {
        if (before?.review?.status !== APPROVAL_STATUS[action] || status !== APPROVAL_STATUS[action]
          || changed || (action === 'link' && review?.relatedKind !== 'bank')) {
          refresh ||= changed || edited
          issue ??= 'Publish action does not match the reviewed draft'
          continue
        }
        kind = action
      } else if (status === 'recommended') {
        kind = 'add'
      } else if (status === 'duplicate' && review?.relatedKind === 'bank' && !changed) {
        kind = 'link'
      } else if (status === 'duplicate' && review?.relatedKind === 'draft' && !changed) {
        continue
      } else {
        refresh ||= changed || edited
        issue ??= `Record requires review before publication (${status}): ${review!.reason}`
        continue
      }

      if (kind !== 'add' && (!targetVersions.length || targetVersions.some(target => target.kind !== 'bank')
        || (kind === 'update' && !review?.suggestedRecord))) {
        throw new TeamKnowledgeError(409, 'Publish action requires reviewed canonical team records')
      }
      if (targetVersions.some(target => target.kind === 'bank' && claimedTargets.has(target.id))) {
        throw new TeamKnowledgeError(409, 'Multiple actions were approved for the same canonical record')
      }
      for (const target of targetVersions) {
        if (target.kind === 'bank') claimedTargets.add(target.id)
      }
      operations.push({ kind, record, targets: targetVersions, vector: vectorsById.get(id),
        suggestedRecord: review?.suggestedRecord })
    }
    return {
      operations,
      ...(refresh ? { refreshedDraft: context.map(record => drafts.get(record.id) ?? prior.get(record.id)!) } : {}),
      issue
    }
  }

  private bankVersion(): number {
    return this.db.query<{ generation: number }, []>('SELECT generation FROM team_bank_version').get()!.generation
  }

  private async publishSourceRevision(id: string, records: readonly unknown[], options: PublishSourceOptions) {
    for (let attempt = 0; attempt < 2; attempt++) {
      options.signal?.throwIfAborted()
      const source = this.sourceRow(id)
      this.assertSourceVersion(source, options)
      if (source.status !== 'draft' && source.status !== 'published') {
        throw new TeamKnowledgeError(409, 'Source must have a completed draft before publishing')
      }
      const bankVersion = this.bankVersion()
      const plan = await this.planPublication(source, records, options)
      options.signal?.throwIfAborted()
      this.assertSourceVersion(this.sourceRow(id), options)
      if (bankVersion !== this.bankVersion()) continue

      if (plan.issue) {
        if (plan.refreshedDraft) {
          const refreshed = this.db.transaction(() => {
            this.assertSourceVersion(this.sourceRow(id), options)
            if (bankVersion !== this.bankVersion()) return false
            this.db.run(`
              UPDATE team_sources SET status = 'draft', draft_records_json = ?, published_snapshot_json = ?,
                updated_at = MAX(updated_at + 1, ?) WHERE id = ?
            `, JSON.stringify(plan.refreshedDraft), publishedSourceSnapshot(source), this.clock.now(), id)
            return true
          }).immediate()
          if (!refreshed) continue
          throw new TeamKnowledgeError(409, REVIEW_REFRESHED, { reviewRefreshed: true })
        }
        throw new TeamKnowledgeError(409, plan.issue)
      }
      if (!plan.operations.length) throw new TeamKnowledgeError(409, 'No publishable records or actions approved')
      const updates = plan.operations.filter(operation => operation.kind === 'update')
      const vectors = await this.embedRecords(
        updates.map(operation => requireSafeTeamRecord(operation.suggestedRecord!, options.apiKey)), options.apiKey, options.signal
      )
      updates.forEach((operation, index) => { operation.vector = vectors[index] })
      options.signal?.throwIfAborted()

      const result = this.db.transaction(() => {
        this.assertSourceVersion(this.sourceRow(id), options)
        if (bankVersion !== this.bankVersion()) return null
        return this.commitPublication(source, plan.operations, options)
      }).immediate()
      if (result) {
        this.invalidate()
        return { source: this.getSource(id)!, ...result }
      }
    }
    throw new TeamKnowledgeError(409, BANK_BUSY)
  }

  private commitPublication(source: SourceRow, operations: SourcePublication[], options: PublishSourceOptions) {
    const db = this.db
    const { id } = source
    const revision = source.revision + (source.published_at === null ? 0 : 1)
    const now = this.clock.now()
    const title = sanitizeTeamSourceTitle(source.title) ?? UNTITLED_DOCUMENT
    const metadata = sourceMetadata(source)
    const approvedTargets = operations.flatMap(operation => operation.targets).filter(target => target.kind === 'bank')
    const targets = new Map(loadMemoryRecordsByIds(db, approvedTargets.map(target => target.id), now).map(record => [record.id, record]))
    const currentDraft = new Map(readDraft(source).map(draft => [draft.id, draft]))
    for (const operation of operations) {
      for (const expected of operation.targets) {
        const target = expected.kind === 'bank' ? targets.get(expected.id) : currentDraft.get(expected.id)
        const safe = target && sanitizeTeamRecord(target, [options.apiKey])
        const version = safe && (expected.kind === 'bank' ? recordVersion(safe) : hashText(JSON.stringify(getTeamRecordContent(safe))))
        if (!safe || safe.deprecated || version !== expected.version
          || (operation.kind !== 'add' && !isSameScopeAndProject(operation.record, safe))) {
          throw new TeamKnowledgeError(409, BANK_BUSY)
        }
      }
    }

    const rows: PreparedMemoryInsertRow[] = []
    const keep = new Set<string>()
    const link = db.prepare(`
      INSERT INTO team_source_records(source_id, memory_id, revision, section, source_excerpt, provenance_json)
      VALUES (?, ?, ?, ?, ?, ?)
      ON CONFLICT(source_id, memory_id) DO UPDATE SET revision = excluded.revision,
        section = excluded.section, source_excerpt = excluded.source_excerpt, provenance_json = excluded.provenance_json
    `)
    let deprecatedCount = 0
    let publishedCount = 0
    let linkedCount = 0
    let updatedCount = 0
    for (const operation of operations) {
      const { kind } = operation
      const { section, ...record } = operation.record
      const ref = {
        id, title, ...(source.source_url ? { url: source.source_url } : {}),
        ...(section ? { section } : {}), revision, ...metadata
      }
      const primary = targets.get(operation.targets[0]?.id ?? '')
      // Draft IDs belong to the review; canonical records get their own IDs.
      let stored: MemoryRecord = { ...record, id: TEAM_RECORD_ID_PREFIX + crypto.randomUUID(), teamSource: ref }
      if (kind === 'supersede') {
        stored.supersedes = primary!.id
        for (const target of operation.targets) {
          if (db.query(`
            UPDATE memories SET deprecated = 1, deprecated_at = ?, deprecated_reason = ?, superseding_record_id = ?
            WHERE id = ? RETURNING id
          `).get(now, 'Superseded by reviewed team knowledge', stored.id, target.id)) deprecatedCount++
        }
      } else if (kind === 'update' || kind === 'link') {
        stored = kind === 'update'
          ? mergeRecords(primary!, { ...publishablePersonalFields(operation.suggestedRecord!), timestamp: now })
          : primary!
      }

      keep.add(stored.id)
      link.run(id, stored.id, revision, section ?? null, record.sourceExcerpt ?? null, JSON.stringify(ref))
      if (kind === 'link') {
        linkedCount++
      } else {
        rows.push({ ...this.prepareEmbeddedRow(requireSafeTeamRecord(stored, options.apiKey), operation.vector!), updateExisting: kind === 'update' })
        if (kind === 'update') updatedCount++
        else publishedCount++
      }
    }
    insertPreparedMemoryBatch(db, rows, { embeddingDim: this.store.embeddingDim, nowMs: now })
    for (const memoryId of keep) this.refreshCanonicalProvenance(db, memoryId, { refreshedSourceId: id })
    if (options.replaceExisting !== false) {
      deprecatedCount += this.retireSourceRecords(db, id, `Superseded by source revision ${revision}`, now, keep)
    }
    db.run(`
      UPDATE team_sources SET status = 'published', revision = ?, draft_records_json = '[]', published_snapshot_json = NULL,
        updated_by_user_id = ?, updated_by_name = ?, published_at = ?, updated_at = MAX(updated_at + 1, ?) WHERE id = ?
    `, revision, options.actor?.userId ?? null, options.actor?.name ?? null, now, now, id)
    return { publishedCount, updatedCount, linkedCount, deprecatedCount }
  }

  discardDraft(id: string, version: DraftVersion & { expectedUpdatedAt: number }) {
    const db = this.db
    db.transaction(() => {
      const source = this.sourceRow(id)
      if (!source) throw new TeamKnowledgeError(404, 'Source not found')
      this.assertSourceVersion(source, version)
      if (source.status === 'published') throw new TeamKnowledgeError(409, 'Source has no draft to discard')
      if (source.published_at === null) {
        db.run('DELETE FROM team_sources WHERE id = ?', id)
        return
      }
      if (!source.published_snapshot_json) {
        throw new TeamKnowledgeError(409, 'Could not discard this legacy re-upload because its published source snapshot is missing')
      }
      const snapshot = JSON.parse(source.published_snapshot_json) as PublishedSourceSnapshot
      db.run(`UPDATE team_sources SET ${SNAPSHOT_COLUMNS.map(key => `${key} = ?`).join(', ')} WHERE id = ?`,
        ...SNAPSHOT_COLUMNS.map(key => snapshot[key] ?? null), id)
      db.run(`
        UPDATE team_sources SET status = 'published', error_message = NULL, draft_records_json = '[]',
          published_snapshot_json = NULL, updated_at = MAX(updated_at + 1, ?) WHERE id = ?
      `, this.clock.now(), id)
    }).immediate()
    this.jobs.delete(id)
    this.abortActiveJob(id)
    return this.getSource(id)
  }

  private setPrimarySource(db: Database, memoryId: string, source: TeamSourceRef, excerpt?: string, observedAt?: number): void {
    let json = "json_set(content_json, '$.teamSource', json(?))"
    const args: Array<string | number | null> = [JSON.stringify(source)]
    if (excerpt === undefined) json = `json_remove(${json}, '$.sourceExcerpt')`
    else {
      json = `json_set(${json}, '$.sourceExcerpt', ?)`
      args.push(excerpt)
    }
    if (observedAt === undefined) json = `json_remove(${json}, '$.observedAt')`
    else {
      json = `json_set(${json}, '$.observedAt', ?)`
      args.push(observedAt)
    }
    db.run(`UPDATE memories SET content_json = ${json}, source_excerpt = ? WHERE id = ?`,
      ...args, excerpt?.slice(0, SOURCE_EXCERPT_MAX_LENGTH) ?? null, memoryId)
  }

  /** Refresh document-owned records from the surviving published source links. */
  private refreshCanonicalProvenance(
    db: Database, memoryId: string, options: { excludeSourceId?: string; refreshedSourceId?: string } = {}
  ): boolean {
    const current = db.query<{ source_id: string | null; source_excerpt: string | null }, [string]>(`
      SELECT json_extract(content_json, '$.teamSource.id') AS source_id,
        json_extract(content_json, '$.sourceExcerpt') AS source_excerpt
      FROM memories WHERE id = ?
    `).get(memoryId)
    if (!current?.source_id) return true // Manually authored records keep their independent provenance.
    const links = db.query<{
      source_id: string; title: string; source_url: string | null; revision: number; section: string | null
      source_excerpt: string | null; provenance_json: string | null
    }, [string, string]>(`
      SELECT tsr.*, s.title, s.source_url FROM team_source_records tsr JOIN team_sources s ON s.id = tsr.source_id
      WHERE tsr.memory_id = ? AND tsr.source_id <> ?
      ORDER BY s.published_at DESC, tsr.source_id
    `).all(memoryId, options.excludeSourceId ?? '').map(link => ({
      ref: link.provenance_json ? JSON.parse(link.provenance_json) as TeamSourceRef : {
        id: link.source_id, title: sanitizeTeamSourceTitle(link.title) ?? UNTITLED_DOCUMENT,
        url: link.source_url ?? undefined, section: link.section ?? undefined, revision: link.revision,
        sourceUpdatedAt: undefined
      },
      excerpt: link.source_excerpt ?? undefined
    }))
    if (!links.length) return false
    const primary = links.find(link => link.ref.id === current.source_id) ?? links[0]!
    const observedAt = Math.max(0, ...links.map(link => link.ref.sourceUpdatedAt ?? 0)) || undefined
    const primaryChanged = primary.ref.id !== current.source_id || primary.ref.id === options.refreshedSourceId
    this.setPrimarySource(db, memoryId, primary.ref, primaryChanged ? primary.excerpt : current.source_excerpt ?? undefined, observedAt)
    return true
  }

  private retireSourceRecords(
    db: Database, id: string, reason: string, now: number, keep = new Set<string>()
  ): number {
    const active = db.query<{ memory_id: string }, [string]>(`
      SELECT tsr.memory_id FROM team_source_records tsr JOIN memories m ON m.id = tsr.memory_id
      WHERE tsr.source_id = ? AND m.deprecated = 0
    `).all(id)
    let deprecated = 0
    for (const { memory_id } of active) {
      if (keep.has(memory_id)) continue
      if (this.refreshCanonicalProvenance(db, memory_id, { excludeSourceId: id })) {
        db.run('DELETE FROM team_source_records WHERE source_id = ? AND memory_id = ?', id, memory_id)
      } else {
        if (db.query(`
          UPDATE memories SET deprecated = 1, deprecated_at = ?, deprecated_reason = ? WHERE id = ? RETURNING id
        `).get(now, reason, memory_id)) deprecated++
      }
    }
    return deprecated
  }

  deleteSource(id: string): number {
    const db = this.db
    const deprecatedCount = db.transaction(() => {
      if (!db.run('DELETE FROM team_sources WHERE id = ?', id).changes) {
        throw new TeamKnowledgeError(404, 'Source not found')
      }
      const deprecated = this.retireSourceRecords(db, id, 'Source removed by admin', this.clock.now())
      db.run('DELETE FROM team_source_records WHERE source_id = ?', id)
      return deprecated
    }).immediate()
    this.invalidate()
    this.jobs.delete(id)
    this.abortActiveJob(id)
    return deprecatedCount
  }
}
