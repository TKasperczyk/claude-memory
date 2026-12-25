import type { Database, SQLQueryBindings } from 'bun:sqlite'
import {
  CONTENT_MAX_LENGTH,
  DEFAULT_SERVER_EMBEDDING_DIM,
  EXACT_TEXT_MAX_LENGTH,
  GLOBAL_STATS_PROJECT_LABEL,
  MEMORY_ID_PREFIX_LENGTH,
  SEARCH_TEXT_MAX_LENGTH,
  SOURCE_EXCERPT_MAX_LENGTH,
  SOURCE_SESSION_ID_MAX_LENGTH,
  buildEmbeddingInput,
  buildExactText,
  buildSearchText,
  CROSS_SCOPE_RECONCILE_THRESHOLD,
  computeSmoothedUtility,
  finalizeMemoryStats,
  fuseHybridSearchCandidates,
  isPlainObject,
  mergeRecords,
  needsEmbeddingRefresh,
  normalizeMemoryFilter,
  normalizeRecord,
  normalizeScope,
  parseRecordFromRow,
  resolveHybridSearchConfig,
  resolveProject,
  serializeRecord,
  systemClock,
  truncateAndNormalizeMrl,
  type Clock,
  type DiagnosticSearchResults,
  type EmbeddingClient,
  type EmbeddingVector,
  type HybridKeywordCandidate,
  type HybridSearchFusionInput,
  type HybridSearchParams,
  type ResolvedHybridSearchConfig,
  type HybridSearchParamsBase,
  type HybridSearchParamsWithDiagnostic,
  type HybridSearchParamsWithoutDiagnostic,
  type HybridSearchResult,
  type HybridVectorCandidate,
  type MemoryCounterDelta,
  type MemoryFilterOptions,
  type MemoryRecord,
  type MemoryRecordResolution,
  type MemoryScalarPatch,
  type MemoryStatsSummary,
  type MemoryStore,
  type RecordScope,
  type RecordType,
  type UnifiedMemoryFilterInput,
  type VectorSimilarQuery
} from '@claude-memory/core'
import { validateNamespace, type NamespaceDbPool } from './db.js'
import {
  FTS_SMALL_CORPUS_THRESHOLD,
  buildFtsMatchExpression,
  buildProjectFilterSql,
  clampSafeInt,
  clampSafeNonNegativeInt,
  computeSmallCorpusLuceneBm25Scores,
  escapeSqlLike,
  getSmallCorpusCount,
  normalizeOptionalString,
  toInt64,
  tokenizeQueryTerms,
  truncateString
} from './sqlite-bm25.js'
import {
  decodeFloat32Blob,
  type VectorIndexCache,
  type VectorRecordMetadata
} from './vector-index.js'
import type { WireProvider } from './wire-types.js'

export type { MemoryRecordResolution }

const UNCHECKED_FIELD_COLUMNS = {
  lastConsolidationCheck: 'last_consolidation_check',
  lastCrossTypeConsolidationCheck: 'last_cross_type_consolidation_check',
  lastConflictCheck: 'last_conflict_check'
} as const

const CONTENT_DEPENDENT_CHECK_FIELDS = [
  'lastConsolidationCheck',
  'lastCrossTypeConsolidationCheck',
  'lastConflictCheck',
  'lastCurrentnessCheck'
] as const satisfies ReadonlyArray<keyof MemoryRecord>

const BASE_SELECT_COLUMNS = [
  'id',
  'type',
  'content_json',
  'project',
  'scope',
  'volatility',
  'ttl_days',
  'timestamp',
  'success_count',
  'failure_count',
  'retrieval_count',
  'usage_count',
  'last_retrieved_at',
  'last_used',
  'deprecated',
  'deprecated_at',
  'deprecated_reason',
  'superseding_record_id',
  'generalized',
  'last_generalization_check',
  'last_global_check',
  'last_consolidation_check',
  'last_cross_type_consolidation_check',
  'last_conflict_check',
  'last_currentness_check',
  'last_warning_synthesis_check',
  'source_session_id',
  'source_excerpt'
] as const

export const BASE_SELECT_SQL = BASE_SELECT_COLUMNS.join(', ')
const FULL_SELECT_SQL = `${BASE_SELECT_SQL}, embedding, embedding_dim`

const MUTABLE_MEMORY_COLUMNS = [
  'type',
  'content_json',
  'exact_text',
  'search_text',
  'project',
  'scope',
  'volatility',
  'ttl_days',
  'timestamp',
  'success_count',
  'failure_count',
  'retrieval_count',
  'usage_count',
  'last_retrieved_at',
  'last_used',
  'deprecated',
  'deprecated_at',
  'deprecated_reason',
  'superseding_record_id',
  'generalized',
  'last_generalization_check',
  'last_global_check',
  'last_consolidation_check',
  'last_cross_type_consolidation_check',
  'last_conflict_check',
  'last_currentness_check',
  'last_warning_synthesis_check',
  'source_session_id',
  'source_excerpt'
] as const

const INSERT_MEMORY_SQL = `INSERT INTO memories (id, ${MUTABLE_MEMORY_COLUMNS.join(', ')}, embedding, embedding_dim)
VALUES (${new Array(MUTABLE_MEMORY_COLUMNS.length + 3).fill('?').join(', ')})`

const UPDATE_MEMORY_PRESERVE_EMBEDDING_SQL = `UPDATE memories SET
  ${MUTABLE_MEMORY_COLUMNS.map(col => `${col} = ?`).join(',\n  ')}
WHERE id = ?`

const UPDATE_MEMORY_WITH_EMBEDDING_SQL = `UPDATE memories SET
  ${MUTABLE_MEMORY_COLUMNS.map(col => `${col} = ?`).join(',\n  ')},
  embedding = ?,
  embedding_dim = ?
WHERE id = ?`

function aliasedSelectColumns(alias: string, includeEmbeddings: boolean): string {
  const cols = BASE_SELECT_COLUMNS.map(c => `${alias}.${c}`)
  if (includeEmbeddings) {
    cols.push(`${alias}.embedding`, `${alias}.embedding_dim`)
  }
  return cols.join(', ')
}

export type SqliteFilterInput = UnifiedMemoryFilterInput

function buildSqlWhereClause(
  filter: SqliteFilterInput | undefined,
  tableAlias?: string
): { whereSql: string; params: SQLQueryBindings[] } {
  if (!filter) return { whereSql: '', params: [] }
  const normalized = normalizeMemoryFilter(filter)
  const prefix = tableAlias ? `${tableAlias}.` : ''
  const clauses: string[] = []
  const params: SQLQueryBindings[] = []

  if (normalized.allowedProjects.length > 0) {
    const placeholders = normalized.allowedProjects.map(() => '?').join(', ')
    const projectClause = normalized.allowedProjects.length === 1
      ? `${prefix}project = ?`
      : `${prefix}project IN (${placeholders})`
    params.push(...normalized.allowedProjects)

    if (normalized.includeGlobal && normalized.includeEnvironment) {
      clauses.push(`(${projectClause} OR ${prefix}scope = 'global' OR ${prefix}scope = 'environment')`)
    } else if (normalized.includeGlobal) {
      clauses.push(`(${projectClause} OR ${prefix}scope = 'global')`)
    } else if (normalized.includeEnvironment) {
      clauses.push(`(${projectClause} OR ${prefix}scope = 'environment')`)
    } else {
      clauses.push(projectClause)
    }
  } else if (normalized.onlySharedScopes) {
    if (normalized.includeEnvironment) {
      clauses.push(`(${prefix}scope = 'global' OR ${prefix}scope = 'environment')`)
    } else {
      clauses.push(`${prefix}scope = 'global'`)
    }
  }

  if (normalized.allowedTypes && normalized.allowedTypes.length > 0) {
    if (normalized.allowedTypes.length === 1) {
      clauses.push(`${prefix}type = ?`)
      params.push(normalized.allowedTypes[0]!)
    } else {
      clauses.push(`${prefix}type IN (${normalized.allowedTypes.map(() => '?').join(', ')})`)
      params.push(...normalized.allowedTypes)
    }
  }

  if (normalized.excludeType) {
    clauses.push(`${prefix}type <> ?`)
    params.push(normalized.excludeType)
  }

  if (normalized.excludedIds.length === 1) {
    clauses.push(`${prefix}id <> ?`)
    params.push(normalized.excludedIds[0]!)
  } else if (normalized.excludedIds.length > 1) {
    clauses.push(`${prefix}id NOT IN (${normalized.excludedIds.map(() => '?').join(', ')})`)
    params.push(...normalized.excludedIds)
  }

  if (normalized.excludeDeprecated) {
    clauses.push(`${prefix}deprecated = 0`)
  }

  if (normalized.maxTimestamp !== undefined) {
    clauses.push(`${prefix}timestamp < ?`)
    params.push(clampSafeInt(normalized.maxTimestamp, 0))
  }

  if (normalized.minFailureCount !== undefined) {
    clauses.push(`${prefix}failure_count >= ?`)
    params.push(clampSafeInt(normalized.minFailureCount, 0))
  }

  if (normalized.minRetrievalCount !== undefined) {
    clauses.push(`${prefix}retrieval_count >= ?`)
    params.push(clampSafeInt(normalized.minRetrievalCount, 0))
  }

  if (normalized.uncheckedField) {
    const colName = UNCHECKED_FIELD_COLUMNS[normalized.uncheckedField]
    if (!colName) {
      throw new Error(`Unsupported uncheckedField: ${String(normalized.uncheckedField)}`)
    }
    const qualifiedCol = `${prefix}${colName}`
    if (normalized.uncheckedBefore !== undefined) {
      clauses.push(`(${qualifiedCol} = 0 OR ${qualifiedCol} < ?)`)
      params.push(clampSafeInt(normalized.uncheckedBefore, 0))
    } else {
      clauses.push(`${qualifiedCol} = 0`)
    }
  }

  if (clauses.length === 0) return { whereSql: '', params: [] }
  return { whereSql: `WHERE ${clauses.join(' AND ')}`, params }
}

export interface ExtendedMemoryStats extends MemoryStatsSummary {
  activeCount: number
  deprecatedCount: number
  totalCount: number
}

export type ListRecordsSort = 'recent' | 'helpful' | 'retrieved'

export interface ListRecordsPageOptions {
  q?: string
  type?: RecordType
  scope?: RecordScope
  project?: string
  deprecated?: boolean
  sort?: ListRecordsSort
  limit?: number
  offset?: number
}

export interface ListRecordsPageResult {
  records: MemoryRecord[]
  total: number
  projects: string[]
}

export interface SqliteMemoryStoreOptions {
  namespace: string
  dbPool: NamespaceDbPool
  vectorCache: VectorIndexCache
  embedder?: EmbeddingClient
  openRouterApiKey?: string
  embeddingDim?: number
  clock?: Clock
}

export interface StoredMemoryRow {
  id: string
  type: string
  content_json: string
  exact_text?: string
  search_text?: string
  project: string
  scope: string
  volatility: string | null
  ttl_days: number | null
  timestamp: number
  success_count: number
  failure_count: number
  retrieval_count: number
  usage_count: number
  last_retrieved_at: number
  last_used: number
  deprecated: number
  deprecated_at: number | null
  deprecated_reason: string | null
  superseding_record_id: string | null
  generalized: number
  last_generalization_check: number
  last_global_check: number
  last_consolidation_check: number
  last_cross_type_consolidation_check: number
  last_conflict_check: number
  last_currentness_check: number
  last_warning_synthesis_check: number
  source_session_id: string | null
  source_excerpt: string | null
  embedding?: Uint8Array | null
  embedding_dim?: number
  raw_bm25?: number
}

interface PreparedRowPayload {
  normalized: MemoryRecord
  contentJson: string
  exactText: string
  searchText: string
  embeddingBlob: Uint8Array | null
  embeddingDim: number
  vectorMeta: VectorRecordMetadata
  normalizedVector: Float32Array | null
}

function buildMutableColumnValues(payload: PreparedRowPayload, now: number): SQLQueryBindings[] {
  const { normalized, contentJson, exactText, searchText } = payload
  const sourceSessionId = normalizeOptionalString(normalized.sourceSessionId)
  const sourceExcerpt = normalizeOptionalString(normalized.sourceExcerpt)
  const volatility = normalized.volatility ?? null
  const ttlDays = typeof normalized.ttlDays === 'number' && Number.isFinite(normalized.ttlDays)
    ? clampSafeInt(normalized.ttlDays, 0)
    : null
  const ts = toInt64(normalized.timestamp, now)

  return [
    normalized.type,
    contentJson,
    exactText,
    searchText,
    normalized.project ?? '',
    normalized.scope ?? 'project',
    volatility,
    ttlDays,
    ts,
    toInt64(normalized.successCount, 0),
    toInt64(normalized.failureCount, 0),
    toInt64(normalized.retrievalCount, 0),
    toInt64(normalized.usageCount, 0),
    toInt64(normalized.lastRetrievedAt, 0),
    toInt64(normalized.lastUsed, ts),
    normalized.deprecated ? 1 : 0,
    normalized.deprecatedAt !== undefined ? toInt64(normalized.deprecatedAt, 0) : null,
    normalizeOptionalString(normalized.deprecatedReason) ?? null,
    normalizeOptionalString(normalized.supersedingRecordId) ?? null,
    normalized.generalized ? 1 : 0,
    toInt64(normalized.lastGeneralizationCheck, 0),
    toInt64(normalized.lastGlobalCheck, 0),
    toInt64(normalized.lastConsolidationCheck, 0),
    toInt64(normalized.lastCrossTypeConsolidationCheck, 0),
    toInt64(normalized.lastConflictCheck, 0),
    toInt64(normalized.lastCurrentnessCheck, 0),
    toInt64(normalized.lastWarningSynthesisCheck, 0),
    sourceSessionId ? truncateString(sourceSessionId, SOURCE_SESSION_ID_MAX_LENGTH) : null,
    sourceExcerpt ? truncateString(sourceExcerpt, SOURCE_EXCERPT_MAX_LENGTH) : null
  ]
}

export interface PreparedMemoryInsertRow {
  record: MemoryRecord
  updateExisting?: boolean
  contentJson?: string
  exactText?: string
  searchText?: string
  project?: string
  scope?: RecordScope
  embeddingBlob?: Uint8Array | null
  embeddingDim?: number
}

/**
 * Atomically writes a batch of prepared memory records into `memories` using the
 * store's canonical 32-column schema mapping, avoiding duplicated INSERT SQL in
 * migration/import scripts.
 */
export function insertPreparedMemoryBatch(
  db: Database,
  rows: readonly PreparedMemoryInsertRow[],
  options: { embeddingDim?: number; nowMs?: number } = {}
): number {
  if (rows.length === 0) return 0
  const defaultDim = options.embeddingDim ?? DEFAULT_SERVER_EMBEDDING_DIM
  const now = options.nowMs ?? systemClock.now()

  const preparedRows = rows.map(row => {
    const normalized = row.contentJson !== undefined
      ? ({
          ...row.record,
          ...(row.project !== undefined ? { project: row.project } : {}),
          ...(row.scope !== undefined ? { scope: row.scope } : {})
        } as MemoryRecord)
      : normalizeRecord(
          {
            ...row.record,
            ...(row.project !== undefined ? { project: row.project } : {}),
            ...(row.scope !== undefined ? { scope: row.scope } : {})
          },
          now
        )

    const contentJson = row.contentJson ?? serializeRecord(normalized)
    if (contentJson.length > CONTENT_MAX_LENGTH) {
      throw new Error(`Record content exceeds ${CONTENT_MAX_LENGTH} chars (id: ${normalized.id})`)
    }
    const exactTextRaw = row.exactText ?? buildExactText(normalized)
    const exactText = truncateString(exactTextRaw, EXACT_TEXT_MAX_LENGTH)
    const searchTextRaw = row.searchText ?? (buildSearchText(normalized) || exactTextRaw)
    const searchText = truncateString(searchTextRaw, SEARCH_TEXT_MAX_LENGTH)

    let embeddingBlob: Uint8Array | null
    let embeddingDim: number
    if (row.embeddingBlob !== undefined) {
      embeddingBlob = row.embeddingBlob
      embeddingDim = row.embeddingDim ?? (embeddingBlob ? defaultDim : 0)
    } else if (normalized.embedding && normalized.embedding.length > 0) {
      const targetDim = row.embeddingDim ?? defaultDim
      const normalizedVec = truncateAndNormalizeMrl(normalized.embedding, targetDim)
      embeddingBlob = new Uint8Array(
        normalizedVec.buffer,
        normalizedVec.byteOffset,
        normalizedVec.byteLength
      )
      embeddingDim = targetDim
    } else {
      embeddingBlob = null
      embeddingDim = 0
    }

    const mutableValues = buildMutableColumnValues(
      {
        normalized,
        contentJson,
        exactText,
        searchText,
        embeddingBlob,
        embeddingDim,
        vectorMeta: {
          id: normalized.id,
          project: normalized.project ?? '',
          scope: normalized.scope ?? 'project',
          type: normalized.type,
          timestamp: toInt64(normalized.timestamp, now)
        },
        normalizedVector: null
      },
      now
    )

    return {
      id: normalized.id,
      updateExisting: row.updateExisting,
      mutableValues,
      embeddingBlob,
      embeddingDim
    }
  })

  const insertStmt = db.prepare(INSERT_MEMORY_SQL)
  const updateStmt = db.prepare(UPDATE_MEMORY_WITH_EMBEDDING_SQL)
  const tx = db.transaction(() => {
    for (const item of preparedRows) {
      if (item.updateExisting) {
        if (!updateStmt.run(...item.mutableValues, item.embeddingBlob, item.embeddingDim, item.id).changes) {
          throw new Error(`Prepared memory update target missing: ${item.id}`)
        }
      } else {
        insertStmt.run(item.id, ...item.mutableValues, item.embeddingBlob, item.embeddingDim)
      }
    }
  })
  tx.immediate()
  return preparedRows.length
}

function patchContentJsonForScalarPatch(
  rawContentJson: string,
  recordType: string,
  patch: MemoryScalarPatch
): string {
  let parsed: unknown
  try {
    parsed = JSON.parse(rawContentJson)
  } catch {
    return rawContentJson
  }
  if (!isPlainObject(parsed)) return rawContentJson

  if (patch.deprecated !== undefined) parsed.deprecated = patch.deprecated
  if (patch.deprecatedAt !== undefined) {
    if (patch.deprecatedAt === null) delete parsed.deprecatedAt
    else parsed.deprecatedAt = clampSafeInt(patch.deprecatedAt, 0)
  }
  if (patch.deprecatedReason !== undefined) {
    if (patch.deprecatedReason === null) delete parsed.deprecatedReason
    else parsed.deprecatedReason = patch.deprecatedReason
  }
  if (patch.supersedingRecordId !== undefined) {
    if (patch.supersedingRecordId === null) delete parsed.supersedingRecordId
    else parsed.supersedingRecordId = patch.supersedingRecordId
  }
  if (patch.scope !== undefined) parsed.scope = patch.scope
  if (patch.project !== undefined) {
    const nextProject = patch.project === null ? '' : patch.project.trim()
    if (nextProject === '') {
      delete parsed.project
      if (isPlainObject(parsed.context)) {
        const nextContext = { ...parsed.context }
        if (recordType === 'procedure') {
          delete nextContext.project
        } else {
          nextContext.project = ''
        }
        parsed.context = nextContext
      }
    } else {
      parsed.project = nextProject
      if (isPlainObject(parsed.context)) {
        parsed.context = { ...parsed.context, project: nextProject }
      }
    }
  }
  if (patch.generalized !== undefined) parsed.generalized = patch.generalized
  if (patch.volatility !== undefined) {
    if (patch.volatility === null) delete parsed.volatility
    else parsed.volatility = patch.volatility
  }
  if (patch.ttlDays !== undefined) {
    if (patch.ttlDays === null) delete parsed.ttlDays
    else parsed.ttlDays = clampSafeInt(patch.ttlDays, 0)
  }

  return JSON.stringify(parsed)
}

export function hydrateMemoryRowFromDb(
  row: StoredMemoryRow,
  nowMs: number,
  options: { includeEmbeddings?: boolean; embeddingDim?: number } = {}
): MemoryRecord | null {
  const includeEmbeddings = options.includeEmbeddings ?? false
  const embeddingView = includeEmbeddings && row.embedding
    ? decodeFloat32Blob(row.embedding, options.embeddingDim ?? DEFAULT_SERVER_EMBEDDING_DIM)
    : undefined

  // Core `parseRecordFromRow` reads top-level `volatility` and `ttl_days` directly.
  return parseRecordFromRow(
    {
      ...row,
      content: row.content_json,
      deprecated: row.deprecated !== 0,
      generalized: row.generalized !== 0,
      embedding: embeddingView ?? undefined
    },
    nowMs
  )
}

export function loadMemoryRecordsByIds(
  db: Database,
  ids: readonly string[],
  nowMs: number
): MemoryRecord[] {
  const uniqueIds = Array.from(new Set(ids.filter(id => typeof id === 'string' && id.trim().length > 0)))
  if (uniqueIds.length === 0) return []

  const byId = new Map<string, MemoryRecord>()
  const chunkSize = 500
  for (let i = 0; i < uniqueIds.length; i += chunkSize) {
    const chunk = uniqueIds.slice(i, i + chunkSize)
    const placeholders = chunk.map(() => '?').join(', ')
    const rows = db
      .query<StoredMemoryRow, SQLQueryBindings[]>(
        `SELECT ${BASE_SELECT_SQL} FROM memories WHERE id IN (${placeholders})`
      )
      .all(...chunk)
    for (const row of rows) {
      const record = hydrateMemoryRowFromDb(row, nowMs)
      if (record) byId.set(record.id, record)
    }
  }

  const ordered: MemoryRecord[] = []
  for (const id of uniqueIds) {
    const rec = byId.get(id)
    if (rec) ordered.push(rec)
  }
  return ordered
}

export function listDistinctMemoryProjects(db: Database): string[] {
  return db
    .query<{ project: string }, []>(
      `SELECT DISTINCT project
       FROM memories
       WHERE TRIM(project) != ''
       ORDER BY project ASC`
    )
    .all()
    .map(r => r.project)
}

/** Distinct `repo:*` projects that still have at least one active memory. */
export function listActiveRepoMemoryProjects(db: Database): string[] {
  return db
    .query<{ project: string }, []>(
      `SELECT DISTINCT project
       FROM memories
       WHERE deprecated = 0 AND project >= 'repo:' AND project < 'repo;'
       ORDER BY project ASC`
    )
    .all()
    .map(r => r.project)
}

export function computeMemoryStats(db: Database): ExtendedMemoryStats {
  const totals = db
    .query<{
      total_all: number
      active_count: number | null
      deprecated_count: number | null
      records_with_retrieval: number | null
      total_retrieval: number | null
      total_usage: number | null
    }, []>(
      `SELECT
        COUNT(*) AS total_all,
        SUM(CASE WHEN deprecated = 0 THEN 1 ELSE 0 END) AS active_count,
        SUM(CASE WHEN deprecated != 0 THEN 1 ELSE 0 END) AS deprecated_count,
        SUM(CASE WHEN deprecated = 0 AND retrieval_count > 0 THEN 1 ELSE 0 END) AS records_with_retrieval,
        SUM(CASE WHEN deprecated = 0 AND retrieval_count > 0 THEN retrieval_count ELSE 0 END) AS total_retrieval,
        SUM(CASE WHEN deprecated = 0 AND retrieval_count > 0 THEN usage_count ELSE 0 END) AS total_usage
       FROM memories`
    )
    .get()

  const byType: Record<string, number> = {}
  for (const row of db.query<{ key: string; cnt: number }, []>(
    `SELECT type AS key, COUNT(*) AS cnt FROM memories WHERE deprecated = 0 GROUP BY type`
  ).all()) {
    byType[row.key] = row.cnt
  }

  const byProject: Record<string, number> = {}
  for (const row of db.query<{ key: string; cnt: number }, [string]>(
    `SELECT CASE WHEN TRIM(project) = '' THEN ? ELSE project END AS key, COUNT(*) AS cnt
     FROM memories WHERE deprecated = 0 GROUP BY key`
  ).all(GLOBAL_STATS_PROJECT_LABEL)) {
    byProject[row.key] = row.cnt
  }

  const byScope: Record<string, number> = {}
  for (const row of db.query<{ key: string; cnt: number }, []>(
    `SELECT scope AS key, COUNT(*) AS cnt FROM memories WHERE deprecated = 0 GROUP BY scope`
  ).all()) {
    byScope[row.key] = row.cnt
  }

  const summary = finalizeMemoryStats({
    active: totals?.active_count ?? 0,
    deprecated: totals?.deprecated_count ?? 0,
    totalAll: totals?.total_all ?? 0,
    byType,
    byProject,
    byScope,
    totalRetrieval: totals?.total_retrieval ?? 0,
    totalUsage: totals?.total_usage ?? 0,
    recordsWithRetrieval: totals?.records_with_retrieval ?? 0
  })

  const activeCount = summary.active ?? summary.total
  const deprecatedCount = summary.deprecated
  const totalCount = summary.totalAll ?? (activeCount + deprecatedCount)

  return {
    ...summary,
    activeCount,
    deprecatedCount,
    totalCount
  }
}

function buildRecordsOrderClause(sort: ListRecordsSort | undefined, alias = 'm'): string {
  switch (sort) {
    case 'helpful':
      return `CASE WHEN ${alias}.retrieval_count > 0 THEN CAST(${alias}.usage_count AS REAL) / ${alias}.retrieval_count ELSE -1 END DESC, ${alias}.usage_count DESC, ${alias}.retrieval_count DESC, ${alias}.timestamp DESC, ${alias}.id ASC`
    case 'retrieved':
      return `${alias}.retrieval_count DESC, ${alias}.usage_count DESC, ${alias}.timestamp DESC, ${alias}.id ASC`
    case 'recent':
    default:
      return `${alias}.timestamp DESC, ${alias}.id ASC`
  }
}

function applyCounterDeltasOnDb(
  db: Database,
  deltas: readonly MemoryCounterDelta[]
): { updatedCount: number; utilityChangedIds: string[] } {
  if (deltas.length === 0) return { updatedCount: 0, utilityChangedIds: [] }

  const aggregated = new Map<string, MemoryCounterDelta>()
  for (const delta of deltas) {
    if (!delta?.id) continue
    const existing = aggregated.get(delta.id)
    if (!existing) {
      aggregated.set(delta.id, { ...delta })
      continue
    }
    if (delta.retrievalDelta) existing.retrievalDelta = (existing.retrievalDelta ?? 0) + delta.retrievalDelta
    if (delta.usageDelta) existing.usageDelta = (existing.usageDelta ?? 0) + delta.usageDelta
    if (delta.successDelta) existing.successDelta = (existing.successDelta ?? 0) + delta.successDelta
    if (delta.failureDelta) existing.failureDelta = (existing.failureDelta ?? 0) + delta.failureDelta
    if (delta.lastRetrievedAt !== undefined) {
      existing.lastRetrievedAt = Math.max(existing.lastRetrievedAt ?? 0, delta.lastRetrievedAt)
    }
    if (delta.lastUsed !== undefined) {
      existing.lastUsed = Math.max(existing.lastUsed ?? 0, delta.lastUsed)
    }
  }

  const actionable = Array.from(aggregated.values()).filter(d =>
    Boolean(d.retrievalDelta)
    || Boolean(d.usageDelta)
    || Boolean(d.successDelta)
    || Boolean(d.failureDelta)
    || d.lastRetrievedAt !== undefined
    || d.lastUsed !== undefined
  )
  if (actionable.length === 0) return { updatedCount: 0, utilityChangedIds: [] }

  let updatedCount = 0
  const utilityChangedIds: string[] = []
  const stmt = db.prepare(
    `UPDATE memories
     SET retrieval_count = MAX(0, retrieval_count + ?),
         usage_count = MAX(0, usage_count + ?),
         success_count = MAX(0, success_count + ?),
         failure_count = MAX(0, failure_count + ?),
         last_retrieved_at = CASE WHEN ? IS NOT NULL THEN MAX(last_retrieved_at, ?) ELSE last_retrieved_at END,
         last_used = CASE WHEN ? IS NOT NULL THEN MAX(last_used, ?) ELSE last_used END
     WHERE id = ?`
  )

  for (const delta of actionable) {
    const retDelta = clampSafeInt(delta.retrievalDelta ?? 0, 0)
    const useDelta = clampSafeInt(delta.usageDelta ?? 0, 0)
    const sucDelta = clampSafeInt(delta.successDelta ?? 0, 0)
    const failDelta = clampSafeInt(delta.failureDelta ?? 0, 0)
    const lastRet = delta.lastRetrievedAt !== undefined ? clampSafeInt(delta.lastRetrievedAt, 0) : null
    const lastUsed = delta.lastUsed !== undefined ? clampSafeInt(delta.lastUsed, 0) : null

    const res = stmt.run(
      retDelta,
      useDelta,
      sucDelta,
      failDelta,
      lastRet,
      lastRet,
      lastUsed,
      lastUsed,
      delta.id
    )
    if (res.changes > 0) {
      updatedCount += res.changes
      if (retDelta !== 0 || useDelta !== 0) {
        utilityChangedIds.push(delta.id)
      }
    }
  }

  return { updatedCount, utilityChangedIds }
}

export class SqliteMemoryStore implements MemoryStore {
  readonly namespace: string
  readonly embeddingDim: number
  private readonly dbPool: NamespaceDbPool
  private readonly vectorCache: VectorIndexCache
  private readonly embedder?: EmbeddingClient
  private readonly openRouterApiKey?: string
  private readonly clock: Clock

  constructor(options: SqliteMemoryStoreOptions) {
    this.namespace = validateNamespace(options.namespace)
    this.dbPool = options.dbPool
    this.vectorCache = options.vectorCache
    this.embedder = options.embedder
    this.openRouterApiKey = options.openRouterApiKey
    this.embeddingDim =
      options.embeddingDim
      ?? options.embedder?.dimensions
      ?? options.vectorCache.dim
      ?? DEFAULT_SERVER_EMBEDDING_DIM
    this.clock = options.clock ?? systemClock
  }

  private getDb(): Database {
    return this.dbPool.getDb(this.namespace)
  }

  protected hydrateRow(row: StoredMemoryRow, includeEmbeddings: boolean): MemoryRecord | null {
    return hydrateMemoryRowFromDb(row, this.clock.now(), {
      includeEmbeddings,
      embeddingDim: this.embeddingDim
    })
  }

  private buildPreparedPayloadSync(
    normalized: MemoryRecord,
    contentJson: string,
    exactTextRaw: string,
    embeddingVec: EmbeddingVector | undefined,
    now: number
  ): PreparedRowPayload {
    const exactText = truncateString(exactTextRaw, EXACT_TEXT_MAX_LENGTH)
    const searchTextRaw = buildSearchText(normalized) || exactTextRaw
    const searchText = truncateString(searchTextRaw, SEARCH_TEXT_MAX_LENGTH)

    let normalizedVector: Float32Array | null = null
    let embeddingBlob: Uint8Array | null = null
    let embeddingDim = 0
    if (embeddingVec && embeddingVec.length > 0) {
      normalizedVector = truncateAndNormalizeMrl(embeddingVec, this.embeddingDim)
      embeddingBlob = new Uint8Array(
        normalizedVector.buffer,
        normalizedVector.byteOffset,
        normalizedVector.byteLength
      )
      embeddingDim = this.embeddingDim
    }

    const vectorMeta: VectorRecordMetadata = {
      id: normalized.id,
      project: normalized.project ?? '',
      scope: normalized.scope ?? 'project',
      type: normalized.type,
      timestamp: toInt64(normalized.timestamp, now),
      utility: computeSmoothedUtility(normalized)
    }

    return {
      normalized,
      contentJson,
      exactText,
      searchText,
      embeddingBlob,
      embeddingDim,
      vectorMeta,
      normalizedVector
    }
  }

  protected prepareWriteRecord(record: MemoryRecord, _apiKey?: string): MemoryRecord {
    return record
  }

  private async prepareRowPayload(
    record: MemoryRecord,
    options: { allowEmbed: boolean }
  ): Promise<PreparedRowPayload> {
    const now = this.clock.now()
    const normalized = normalizeRecord(this.prepareWriteRecord(record), now)
    const contentJson = serializeRecord(normalized)
    if (contentJson.length > CONTENT_MAX_LENGTH) {
      throw new Error(`Record content exceeds ${CONTENT_MAX_LENGTH} chars (id: ${normalized.id})`)
    }

    const exactTextRaw = buildExactText(normalized)
    let embeddingVec: EmbeddingVector | undefined = normalized.embedding
    if ((!embeddingVec || embeddingVec.length === 0) && options.allowEmbed && this.embedder) {
      const input = buildEmbeddingInput(normalized, exactTextRaw, contentJson)
      const vectors = await this.embedder.embed([input], {
        apiKey: this.openRouterApiKey
      })
      embeddingVec = vectors[0]
    }

    return this.buildPreparedPayloadSync(normalized, contentJson, exactTextRaw, embeddingVec, now)
  }

  private writePreparedRow(
    db: Database,
    payload: PreparedRowPayload,
    mode: 'insert' | 'update',
    options: { preserveExistingEmbedding?: boolean } = {}
  ): void {
    const now = this.clock.now()
    const mutableValues = buildMutableColumnValues(payload, now)

    if (mode === 'insert') {
      db.run(
        INSERT_MEMORY_SQL,
        payload.normalized.id,
        ...mutableValues,
        payload.embeddingBlob,
        payload.embeddingDim
      )
      return
    }

    if (options.preserveExistingEmbedding) {
      db.run(UPDATE_MEMORY_PRESERVE_EMBEDDING_SQL, ...mutableValues, payload.normalized.id)
      return
    }

    db.run(
      UPDATE_MEMORY_WITH_EMBEDDING_SQL,
      ...mutableValues,
      payload.embeddingBlob,
      payload.embeddingDim,
      payload.normalized.id
    )
  }

  private syncVectorIndexAfterWrite(payload: PreparedRowPayload): void {
    if (payload.normalized.deprecated || !payload.normalizedVector) {
      this.vectorCache.remove(this.namespace, payload.normalized.id)
    } else {
      this.vectorCache.upsert(this.namespace, payload.vectorMeta, payload.normalizedVector)
    }
  }

  private syncVectorIndexAfterUpdate(
    payload: PreparedRowPayload,
    preserveExistingEmbedding: boolean,
    preservedBlob: Uint8Array | null
  ): void {
    if (payload.normalized.deprecated) {
      this.vectorCache.remove(this.namespace, payload.normalized.id)
      return
    }

    if (payload.normalizedVector) {
      this.vectorCache.upsert(this.namespace, payload.vectorMeta, payload.normalizedVector)
      return
    }

    if (preserveExistingEmbedding) {
      if (!this.vectorCache.isLoaded(this.namespace)) return
      if (this.vectorCache.updateMetadata(this.namespace, payload.vectorMeta)) return
      const decoded = preservedBlob ? decodeFloat32Blob(preservedBlob, this.embeddingDim) : null
      if (decoded) {
        this.vectorCache.upsert(this.namespace, payload.vectorMeta, decoded)
      }
      return
    }

    this.vectorCache.remove(this.namespace, payload.normalized.id)
  }

  async insert(record: MemoryRecord): Promise<void> {
    const payload = await this.prepareRowPayload(record, { allowEmbed: true })
    const db = this.getDb()
    const tx = db.transaction(() => {
      this.writePreparedRow(db, payload, 'insert')
    })
    tx.immediate()
    this.syncVectorIndexAfterWrite(payload)
  }

  async update(id: string, updates: Partial<MemoryRecord>, apiKey = this.openRouterApiKey): Promise<boolean> {
    const initial = await this.getById(id, { includeEmbedding: false })
    if (!initial) return false

    const initialMerged = this.prepareWriteRecord(mergeRecords(initial, updates), apiKey)
    initialMerged.id = id
    const initialShouldReembed = needsEmbeddingRefresh(initial, initialMerged)
    const shouldComputeEmbedding =
      initialShouldReembed && updates.embedding === undefined && Boolean(this.embedder)

    let computedEmbedding: Float32Array | undefined
    let computedEmbeddingInput: string | undefined

    if (shouldComputeEmbedding && this.embedder) {
      const normalizedForEmbed = normalizeRecord(initialMerged, this.clock.now())
      const contentForEmbed = serializeRecord(normalizedForEmbed)
      if (contentForEmbed.length > CONTENT_MAX_LENGTH) {
        throw new Error(`Record content exceeds ${CONTENT_MAX_LENGTH} chars (id: ${normalizedForEmbed.id})`)
      }
      const exactForEmbed = buildExactText(normalizedForEmbed)
      computedEmbeddingInput = buildEmbeddingInput(normalizedForEmbed, exactForEmbed, contentForEmbed)
      const [vec] = await this.embedder.embed([computedEmbeddingInput], {
        apiKey
      })
      computedEmbedding = truncateAndNormalizeMrl(vec, this.embeddingDim)
    }

    // Re-read the fresh row inside tx.immediate() to prevent TOCTOU lost updates or resurrection
    // across the async OpenRouter embedding round-trip. Retry at most once if concurrent text edits
    // changed the embedding input while we awaited OpenRouter.
    for (let attempt = 0; attempt < 2; attempt += 1) {
      const db = this.getDb()
      let updated = false
      let retryEmbeddingInput: string | null = null
      let writtenPayload: PreparedRowPayload | null = null
      let preserveExistingEmbedding = false
      let preservedBlob: Uint8Array | null = null

      const tx = db.transaction(() => {
        const freshRow = db
          .query<StoredMemoryRow, [string]>(`SELECT ${FULL_SELECT_SQL} FROM memories WHERE id = ? LIMIT 1`)
          .get(id)
        if (!freshRow) return
        const fresh = this.hydrateRow(freshRow, false)
        if (!fresh) return

        const merged = this.prepareWriteRecord(mergeRecords(fresh, updates), apiKey)
        merged.id = id

        const shouldReembedFresh = needsEmbeddingRefresh(fresh, merged)
        const now = this.clock.now()
        if (initialShouldReembed || shouldReembedFresh) {
          if (updates.timestamp === undefined) merged.timestamp = now
          // New content invalidates earlier pairwise maintenance verdicts, so the record
          // must re-enter consolidation/conflict/currentness scans as unchecked.
          for (const field of CONTENT_DEPENDENT_CHECK_FIELDS) {
            if (updates[field] === undefined) merged[field] = 0
          }
        }

        const normalized = normalizeRecord(merged, now)
        const contentJson = serializeRecord(normalized)
        if (contentJson.length > CONTENT_MAX_LENGTH) {
          throw new Error(`Record content exceeds ${CONTENT_MAX_LENGTH} chars (id: ${normalized.id})`)
        }
        const exactTextRaw = buildExactText(normalized)
        const freshEmbeddingInput = buildEmbeddingInput(normalized, exactTextRaw, contentJson)

        let nextEmbedding: EmbeddingVector | undefined
        if (updates.embedding !== undefined) {
          nextEmbedding = updates.embedding
          preserveExistingEmbedding = false
        } else if (shouldReembedFresh && this.embedder) {
          if (computedEmbedding && computedEmbeddingInput === freshEmbeddingInput) {
            nextEmbedding = computedEmbedding
            preserveExistingEmbedding = false
          } else if (attempt === 0) {
            retryEmbeddingInput = freshEmbeddingInput
            return
          } else {
            preserveExistingEmbedding = true
          }
        } else if (computedEmbedding && computedEmbeddingInput === freshEmbeddingInput) {
          nextEmbedding = computedEmbedding
          preserveExistingEmbedding = false
        } else {
          preserveExistingEmbedding = true
        }

        const payload = this.buildPreparedPayloadSync(
          normalized,
          contentJson,
          exactTextRaw,
          nextEmbedding,
          now
        )
        this.writePreparedRow(db, payload, 'update', { preserveExistingEmbedding })
        updated = true
        writtenPayload = payload
        preservedBlob = preserveExistingEmbedding ? (freshRow.embedding ?? null) : null
      })
      tx.immediate()

      if (retryEmbeddingInput && this.embedder) {
        const [vec] = await this.embedder.embed([retryEmbeddingInput], {
          apiKey
        })
        computedEmbedding = truncateAndNormalizeMrl(vec, this.embeddingDim)
        computedEmbeddingInput = retryEmbeddingInput
        continue
      }

      if (updated && writtenPayload) {
        this.syncVectorIndexAfterUpdate(writtenPayload, preserveExistingEmbedding, preservedBlob)
      }
      return updated
    }

    return false
  }

  refreshVectorCacheMetadataForActiveIds(db: Database, ids: readonly string[]): void {
    if (ids.length === 0 || !this.vectorCache.isLoaded(this.namespace)) return
    const chunkSize = 500
    for (let i = 0; i < ids.length; i += chunkSize) {
      const chunk = ids.slice(i, i + chunkSize)
      const placeholders = chunk.map(() => '?').join(', ')
      const rows = db
        .query<
          {
            id: string
            project: string
            scope: string
            type: string
            timestamp: number
            retrieval_count: number
            usage_count: number
          },
          SQLQueryBindings[]
        >(
          `SELECT id, project, scope, type, timestamp, retrieval_count, usage_count
           FROM memories
           WHERE id IN (${placeholders}) AND deprecated = 0`
        )
        .all(...chunk)
      for (const row of rows) {
        this.vectorCache.updateMetadata(this.namespace, {
          id: row.id,
          project: row.project ?? '',
          scope: row.scope === 'global' || row.scope === 'environment' ? row.scope : 'project',
          type: row.type as RecordType,
          timestamp: Number.isFinite(row.timestamp) ? row.timestamp : 0,
          utility: computeSmoothedUtility({
            retrievalCount: row.retrieval_count,
            usageCount: row.usage_count
          } as MemoryRecord)
        })
      }
    }
  }

  private restoreVectorCacheForActiveIds(db: Database, ids: readonly string[]): void {
    if (ids.length === 0 || !this.vectorCache.isLoaded(this.namespace)) return
    const toRestore: Array<{ meta: VectorRecordMetadata; embedding: EmbeddingVector }> = []
    const chunkSize = 500
    for (let i = 0; i < ids.length; i += chunkSize) {
      const chunk = ids.slice(i, i + chunkSize)
      const placeholders = chunk.map(() => '?').join(', ')
      const rows = db
        .query<
          {
            id: string
            project: string
            scope: string
            type: string
            timestamp: number
            retrieval_count: number
            usage_count: number
            embedding: Uint8Array | null
          },
          SQLQueryBindings[]
        >(
          `SELECT id, project, scope, type, timestamp, retrieval_count, usage_count, embedding
           FROM memories
           WHERE id IN (${placeholders}) AND deprecated = 0 AND embedding IS NOT NULL AND embedding_dim >= ?`
        )
        .all(...chunk, this.embeddingDim)
      for (const row of rows) {
        const decoded = decodeFloat32Blob(row.embedding, this.embeddingDim)
        if (!decoded) continue
        toRestore.push({
          meta: {
            id: row.id,
            project: row.project ?? '',
            scope: row.scope === 'global' || row.scope === 'environment' ? row.scope : 'project',
            type: row.type as RecordType,
            timestamp: Number.isFinite(row.timestamp) ? row.timestamp : 0,
            utility: computeSmoothedUtility({
              retrievalCount: row.retrieval_count,
              usageCount: row.usage_count
            } as MemoryRecord)
          },
          embedding: decoded
        })
      }
    }
    if (toRestore.length > 0) {
      this.vectorCache.batchUpsert(this.namespace, toRestore)
    }
  }

  /**
   * Atomically patches ONLY the specified scalar metadata columns for existing records
   * inside `tx.immediate()`. Never rewrites unrelated content/counter/embedding columns
   * and never resurrects deleted or concurrently deprecated rows.
   */
  async patchMany(ids: string[], patch: MemoryScalarPatch): Promise<number> {
    const uniqueIds = Array.from(new Set(ids.filter(id => typeof id === 'string' && id.length > 0)))
    if (uniqueIds.length === 0) return 0

    const setClauses: string[] = []
    const setParams: SQLQueryBindings[] = []

    if (patch.deprecated !== undefined) {
      setClauses.push('deprecated = ?')
      setParams.push(patch.deprecated ? 1 : 0)
    }
    if (patch.deprecatedAt !== undefined) {
      setClauses.push('deprecated_at = ?')
      setParams.push(patch.deprecatedAt === null ? null : clampSafeInt(patch.deprecatedAt, 0))
    }
    if (patch.deprecatedReason !== undefined) {
      setClauses.push('deprecated_reason = ?')
      setParams.push(
        patch.deprecatedReason === null ? null : (normalizeOptionalString(patch.deprecatedReason) ?? null)
      )
    }
    if (patch.supersedingRecordId !== undefined) {
      setClauses.push('superseding_record_id = ?')
      setParams.push(
        patch.supersedingRecordId === null ? null : (normalizeOptionalString(patch.supersedingRecordId) ?? null)
      )
    }
    if (patch.scope !== undefined) {
      setClauses.push('scope = ?')
      setParams.push(patch.scope)
    }
    if (patch.project !== undefined) {
      setClauses.push('project = ?')
      setParams.push(patch.project === null ? '' : patch.project.trim())
    }
    if (patch.generalized !== undefined) {
      setClauses.push('generalized = ?')
      setParams.push(patch.generalized ? 1 : 0)
    }
    if (patch.lastGeneralizationCheck !== undefined) {
      setClauses.push('last_generalization_check = ?')
      setParams.push(clampSafeInt(patch.lastGeneralizationCheck, 0))
    }
    if (patch.lastGlobalCheck !== undefined) {
      setClauses.push('last_global_check = ?')
      setParams.push(clampSafeInt(patch.lastGlobalCheck, 0))
    }
    if (patch.lastConsolidationCheck !== undefined) {
      setClauses.push('last_consolidation_check = ?')
      setParams.push(clampSafeInt(patch.lastConsolidationCheck, 0))
    }
    if (patch.lastCrossTypeConsolidationCheck !== undefined) {
      setClauses.push('last_cross_type_consolidation_check = ?')
      setParams.push(clampSafeInt(patch.lastCrossTypeConsolidationCheck, 0))
    }
    if (patch.lastConflictCheck !== undefined) {
      setClauses.push('last_conflict_check = ?')
      setParams.push(clampSafeInt(patch.lastConflictCheck, 0))
    }
    if (patch.lastCurrentnessCheck !== undefined) {
      setClauses.push('last_currentness_check = ?')
      setParams.push(clampSafeInt(patch.lastCurrentnessCheck, 0))
    }
    if (patch.lastWarningSynthesisCheck !== undefined) {
      setClauses.push('last_warning_synthesis_check = ?')
      setParams.push(clampSafeInt(patch.lastWarningSynthesisCheck, 0))
    }
    if (patch.volatility !== undefined) {
      setClauses.push('volatility = ?')
      setParams.push(patch.volatility === null ? null : patch.volatility)
    }
    if (patch.ttlDays !== undefined) {
      setClauses.push('ttl_days = ?')
      setParams.push(
        patch.ttlDays === null
          ? null
          : (typeof patch.ttlDays === 'number' && Number.isFinite(patch.ttlDays) ? clampSafeInt(patch.ttlDays, 0) : null)
      )
    }

    if (setClauses.length === 0) return 0

    // Clearing nullable fields or changing `project` must also patch those exact keys
    // inside `content_json` so `parseRecordFromRow` never falls back to stale JSON values.
    const needsContentJsonSync =
      patch.deprecatedAt === null
      || patch.deprecatedReason === null
      || patch.supersedingRecordId === null
      || patch.volatility === null
      || patch.ttlDays === null
      || patch.project !== undefined

    const db = this.getDb()
    let updatedCount = 0

    const tx = db.transaction(() => {
      const chunkSize = 500
      if (!needsContentJsonSync) {
        const setSql = setClauses.join(', ')
        for (let i = 0; i < uniqueIds.length; i += chunkSize) {
          const chunk = uniqueIds.slice(i, i + chunkSize)
          const placeholders = chunk.map(() => '?').join(', ')
          updatedCount += db.query(
            `UPDATE memories SET ${setSql} WHERE id IN (${placeholders}) RETURNING id`
          ).all(...setParams, ...chunk).length
        }
        return
      }

      const updateOneStmt = db.prepare(
        `UPDATE memories SET ${setClauses.join(', ')}, content_json = ? WHERE id = ? RETURNING id`
      )
      for (let i = 0; i < uniqueIds.length; i += chunkSize) {
        const chunk = uniqueIds.slice(i, i + chunkSize)
        const placeholders = chunk.map(() => '?').join(', ')
        const rows = db
          .query<{ id: string; type: string; content_json: string }, SQLQueryBindings[]>(
            `SELECT id, type, content_json FROM memories WHERE id IN (${placeholders})`
          )
          .all(...chunk)
        for (const row of rows) {
          const nextContentJson = patchContentJsonForScalarPatch(row.content_json, row.type, patch)
          if (updateOneStmt.get(...setParams, nextContentJson, row.id)) updatedCount++
        }
      }
    })
    tx.immediate()

    if (updatedCount > 0) {
      if (patch.deprecated === true) {
        for (const id of uniqueIds) {
          this.vectorCache.remove(this.namespace, id)
        }
      } else if (patch.deprecated === false) {
        this.restoreVectorCacheForActiveIds(db, uniqueIds)
      } else if (patch.scope !== undefined || patch.project !== undefined) {
        this.refreshVectorCacheMetadataForActiveIds(db, uniqueIds)
      }
    }

    return updatedCount
  }

  /**
   * Synchronously applies counter deltas on `db` inside an existing caller-managed
   * transaction (no nested transaction). Throws synchronously on SQLite failure so
   * the enclosing transaction rolls back cleanly. Returns IDs whose retrieval/usage
   * counters changed so the caller can invoke `refreshVectorCacheMetadataForActiveIds`
   * strictly AFTER commit.
   */
  incrementCountersInTx(db: Database, deltas: MemoryCounterDelta[]): string[] {
    return applyCounterDeltasOnDb(db, deltas).utilityChangedIds
  }

  /**
   * Atomically increments counter columns relative to current persisted values
   * inside `tx.immediate()`. Never overwrites content or resurrects deleted/deprecated rows.
   */
  async incrementCounters(deltas: MemoryCounterDelta[]): Promise<number> {
    if (deltas.length === 0) return 0

    const db = this.getDb()
    let updatedCount = 0
    let utilityChangedIds: string[] = []

    const tx = db.transaction(() => {
      const applied = applyCounterDeltasOnDb(db, deltas)
      updatedCount = applied.updatedCount
      utilityChangedIds = applied.utilityChangedIds
    })
    tx.immediate()

    if (utilityChangedIds.length > 0) {
      this.refreshVectorCacheMetadataForActiveIds(db, utilityChangedIds)
    }

    return updatedCount
  }

  async batchUpdate(
    records: MemoryRecord[],
    commonUpdates: Partial<MemoryRecord> = {}
  ): Promise<{ updated: number; failed: number; failures?: Array<{ recordIds: string[] }> }> {
    if (records.length === 0) return { updated: 0, failed: 0 }

    let updated = 0
    let failed = 0
    const failures: Array<{ recordIds: string[] }> = []

    const prepared: Array<{ id: string; payload?: PreparedRowPayload; preserveExistingEmbedding: boolean }> = []
    for (const record of records) {
      try {
        const merged = mergeRecords(record, commonUpdates)
        merged.id = record.id
        const preserveExistingEmbedding = commonUpdates.embedding === undefined && record.embedding === undefined
        const embedding = commonUpdates.embedding ?? record.embedding
        const payload = await this.prepareRowPayload({ ...merged, embedding }, { allowEmbed: false })
        prepared.push({ id: record.id, payload, preserveExistingEmbedding })
      } catch {
        failed += 1
        failures.push({ recordIds: [record.id] })
      }
    }

    const db = this.getDb()
    const toUpsertVector: Array<{ meta: VectorRecordMetadata; embedding: EmbeddingVector }> = []
    const toPatchVectorMeta: VectorRecordMetadata[] = []
    const toRemoveVector: string[] = []

    const tx = db.transaction(() => {
      const existsStmt = db.query<{ id: string }, [string]>('SELECT id FROM memories WHERE id = ?')
      for (const item of prepared) {
        if (!item.payload) continue
        const found = existsStmt.get(item.id)
        if (!found) {
          failed += 1
          failures.push({ recordIds: [item.id] })
          continue
        }
        try {
          this.writePreparedRow(db, item.payload, 'update', {
            preserveExistingEmbedding: item.preserveExistingEmbedding
          })
          updated += 1
          if (item.payload.normalized.deprecated) {
            toRemoveVector.push(item.id)
          } else if (item.payload.normalizedVector) {
            toUpsertVector.push({
              meta: item.payload.vectorMeta,
              embedding: item.payload.normalizedVector
            })
          } else if (item.preserveExistingEmbedding) {
            toPatchVectorMeta.push(item.payload.vectorMeta)
          } else {
            toRemoveVector.push(item.id)
          }
        } catch {
          failed += 1
          failures.push({ recordIds: [item.id] })
        }
      }
    })
    tx.immediate()

    if (toRemoveVector.length > 0) {
      for (const id of toRemoveVector) {
        this.vectorCache.remove(this.namespace, id)
      }
    }
    if (toUpsertVector.length > 0) {
      this.vectorCache.batchUpsert(this.namespace, toUpsertVector)
    }
    if (toPatchVectorMeta.length > 0 && this.vectorCache.isLoaded(this.namespace)) {
      const missingFromCache: VectorRecordMetadata[] = []
      for (const meta of toPatchVectorMeta) {
        if (!this.vectorCache.updateMetadata(this.namespace, meta)) {
          missingFromCache.push(meta)
        }
      }
      if (missingFromCache.length > 0) {
        const metaById = new Map(missingFromCache.map(m => [m.id, m]))
        const toRestore: Array<{ meta: VectorRecordMetadata; embedding: EmbeddingVector }> = []
        const chunkSize = 500
        for (let i = 0; i < missingFromCache.length; i += chunkSize) {
          const chunk = missingFromCache.slice(i, i + chunkSize)
          const placeholders = chunk.map(() => '?').join(', ')
          const rows = db
            .query<{ id: string; embedding: Uint8Array | null }, SQLQueryBindings[]>(
              `SELECT id, embedding FROM memories
               WHERE id IN (${placeholders}) AND deprecated = 0 AND embedding IS NOT NULL AND embedding_dim >= ?`
            )
            .all(...chunk.map(m => m.id), this.embeddingDim)
          for (const row of rows) {
            const decoded = decodeFloat32Blob(row.embedding, this.embeddingDim)
            const meta = metaById.get(row.id)
            if (decoded && meta) {
              toRestore.push({ meta, embedding: decoded })
            }
          }
        }
        if (toRestore.length > 0) {
          this.vectorCache.batchUpsert(this.namespace, toRestore)
        }
      }
    }

    return failures.length > 0 ? { updated, failed, failures } : { updated, failed }
  }

  async getById(id: string, options: { includeEmbedding?: boolean } = {}): Promise<MemoryRecord | null> {
    if (!id) return null
    const db = this.getDb()
    const includeEmb = options.includeEmbedding ?? false
    const cols = includeEmb ? FULL_SELECT_SQL : BASE_SELECT_SQL
    const row = db.query<StoredMemoryRow, [string]>(`SELECT ${cols} FROM memories WHERE id = ? LIMIT 1`).get(id)
    if (!row) return null
    return this.hydrateRow(row, includeEmb)
  }

  async getByIds(ids: string[], options: { includeEmbeddings?: boolean } = {}): Promise<MemoryRecord[]> {
    if (ids.length === 0) return []
    const uniqueIds = Array.from(new Set(ids.filter(Boolean)))
    if (uniqueIds.length === 0) return []

    const db = this.getDb()
    const includeEmb = options.includeEmbeddings ?? false
    const cols = includeEmb ? FULL_SELECT_SQL : BASE_SELECT_SQL
    const byId = new Map<string, MemoryRecord>()
    const chunkSize = 500

    for (let i = 0; i < uniqueIds.length; i += chunkSize) {
      const chunk = uniqueIds.slice(i, i + chunkSize)
      const placeholders = chunk.map(() => '?').join(', ')
      const rows = db
        .query<StoredMemoryRow, SQLQueryBindings[]>(`SELECT ${cols} FROM memories WHERE id IN (${placeholders})`)
        .all(...chunk)
      for (const row of rows) {
        const record = this.hydrateRow(row, includeEmb)
        if (record) byId.set(record.id, record)
      }
    }

    return ids
      .map(id => byId.get(id))
      .filter((record): record is MemoryRecord => Boolean(record))
  }

  listEarlierSessionRecords(sessionId: string, provider: WireProvider, limit: number): Promise<MemoryRecord[]> {
    // Dedup can attach source_session_id to a pre-existing record. Only creation IDs
    // from this provider's runs prove that the record originated in this session.
    const rows = this.getDb().query<{ id: string }, [string, WireProvider, number]>(
      `SELECT m.id
       FROM extraction_runs AS r
       JOIN json_each(r.payload_json, '$.extractedRecordIds') AS created
       JOIN memories AS m ON m.id = created.value AND m.source_session_id = r.session_id
       WHERE r.session_id = ? AND r.provider = ? AND m.deprecated = 0
       ORDER BY r.timestamp DESC, r.rowid DESC, created.key DESC
       LIMIT ?`
    ).all(sessionId, provider, limit)
    return this.getByIds(rows.map(row => row.id))
  }

  async resolveRecordByIdOrPrefix(identifier: string): Promise<MemoryRecordResolution> {
    const normalized = identifier.trim()
    if (!normalized) {
      return { status: 'prefix_too_short', identifier: '', minimumLength: MEMORY_ID_PREFIX_LENGTH }
    }

    const exact = await this.getById(normalized, { includeEmbedding: false })
    if (exact) {
      return { status: 'resolved', record: exact, matchedBy: 'exact' }
    }

    if (normalized.length < MEMORY_ID_PREFIX_LENGTH) {
      return {
        status: 'prefix_too_short',
        identifier: normalized,
        minimumLength: MEMORY_ID_PREFIX_LENGTH
      }
    }

    const db = this.getDb()
    const rows = db
      .query<StoredMemoryRow, [string]>(
        `SELECT ${BASE_SELECT_SQL} FROM memories WHERE id LIKE ? ESCAPE '\\' LIMIT 2`
      )
      .all(`${escapeSqlLike(normalized)}%`)

    const matches = rows
      .map(row => this.hydrateRow(row, false))
      .filter((record): record is MemoryRecord => Boolean(record))

    if (matches.length === 0) {
      return { status: 'not_found', identifier: normalized }
    }
    if (matches.length > 1) {
      return {
        status: 'ambiguous',
        identifier: normalized,
        matchingIds: matches.map(r => r.id)
      }
    }
    return { status: 'resolved', record: matches[0], matchedBy: 'prefix' }
  }

  async query(options: {
    filter?: MemoryFilterOptions
    limit: number
    offset: number
    includeEmbeddings?: boolean
  }): Promise<MemoryRecord[]> {
    const db = this.getDb()
    const includeEmb = options.includeEmbeddings ?? false
    const cols = includeEmb ? FULL_SELECT_SQL : BASE_SELECT_SQL
    const { whereSql, params } = buildSqlWhereClause(options.filter)
    const limit = clampSafeNonNegativeInt(options.limit, 0)
    const offset = clampSafeNonNegativeInt(options.offset, 0)
    if (limit === 0) return []

    const rows = db
      .query<StoredMemoryRow, SQLQueryBindings[]>(
        `SELECT ${cols} FROM memories ${whereSql} ORDER BY timestamp DESC, id ASC LIMIT ? OFFSET ?`
      )
      .all(...params, limit, offset)

    return rows
      .map(row => this.hydrateRow(row, includeEmb))
      .filter((record): record is MemoryRecord => Boolean(record))
  }

  async *iterate(options: {
    filter?: MemoryFilterOptions
    includeEmbeddings?: boolean
  } = {}): AsyncIterable<MemoryRecord> {
    const pageSize = 500
    const includeEmb = options.includeEmbeddings ?? false
    const cols = includeEmb ? FULL_SELECT_SQL : BASE_SELECT_SQL
    const { whereSql, params } = buildSqlWhereClause(options.filter)
    const keysetWhereSql = whereSql ? `${whereSql} AND seq > ?` : 'WHERE seq > ?'
    let lastSeq = 0

    while (true) {
      const db = this.getDb()
      const rows = db
        .query<StoredMemoryRow & { seq: number }, SQLQueryBindings[]>(
          `SELECT seq, ${cols} FROM memories ${keysetWhereSql} ORDER BY seq ASC LIMIT ?`
        )
        .all(...params, lastSeq, pageSize)

      if (rows.length === 0) break
      for (const row of rows) {
        lastSeq = row.seq
        const record = this.hydrateRow(row, includeEmb)
        if (record) {
          yield record
        }
      }
      if (rows.length < pageSize) break
    }
  }

  private runSingleBm25Needle(
    db: Database,
    needle: string,
    limit: number,
    filter: SqliteFilterInput,
    includeEmbeddings: boolean
  ): Array<{ record: MemoryRecord; bm25Score: number }> {
    const trimmed = needle.trim()
    if (!trimmed) return []
    const safeLimit = clampSafeNonNegativeInt(limit, 0)
    if (safeLimit <= 0) return []

    const tokens = tokenizeQueryTerms(trimmed)
    const ftsExpr = buildFtsMatchExpression(tokens)
    const { whereSql, params } = buildSqlWhereClause(filter, 'm')
    const selectCols = aliasedSelectColumns('m', includeEmbeddings)

    let ftsRows: StoredMemoryRow[] = []
    let ftsFailed = false

    if (ftsExpr) {
      try {
        const extraWhere = whereSql ? `${whereSql} AND memories_fts MATCH ?` : 'WHERE memories_fts MATCH ?'
        ftsRows = db
          .query<StoredMemoryRow, SQLQueryBindings[]>(
            `SELECT ${selectCols}, m.exact_text, m.search_text, bm25(memories_fts) AS raw_bm25
             FROM memories_fts
             JOIN memories m ON m.seq = memories_fts.rowid
             ${extraWhere}
             ORDER BY raw_bm25 ASC, m.timestamp DESC
             LIMIT ?`
          )
          .all(...params, ftsExpr, safeLimit)
      } catch {
        ftsFailed = true
      }
    }

    if (ftsRows.length > 0 && !ftsFailed) {
      // Strictly restrict Lucene rescoring to small corpora (< 25 rows) via O(1) bounded count.
      // Large corpora use native FTS5 bm25() directly, avoiding full-table AVG scans and DF query storms.
      const excludeDeprecated = Boolean(filter.excludeDeprecated)
      const smallCorpusCount = getSmallCorpusCount(db, excludeDeprecated)
      const luceneScores = smallCorpusCount < FTS_SMALL_CORPUS_THRESHOLD && tokens.length > 0
        ? computeSmallCorpusLuceneBm25Scores(db, ftsRows, tokens, smallCorpusCount, excludeDeprecated)
        : null

      const hits: Array<{ record: MemoryRecord; bm25Score: number }> = []
      for (const row of ftsRows) {
        const record = this.hydrateRow(row, includeEmbeddings)
        if (!record) continue
        const nativeScore = Math.max(0, -(row.raw_bm25 ?? 0))
        const rescore = luceneScores?.get(row.id)
        const bm25Score = rescore !== undefined ? Math.max(nativeScore, rescore) : nativeScore
        hits.push({ record, bm25Score })
      }
      hits.sort((a, b) => b.bm25Score - a.bm25Score)
      return hits
    }

    // Fallback to SQL LIKE on exact_text / search_text (matching lancedb-search.ts fallback = 1)
    const escaped = `%${escapeSqlLike(trimmed)}%`
    const likeClause = `(lower(m.exact_text) LIKE lower(?) ESCAPE '\\' OR lower(m.search_text) LIKE lower(?) ESCAPE '\\')`
    const fullWhere = whereSql ? `${whereSql} AND ${likeClause}` : `WHERE ${likeClause}`
    const likeRows = db
      .query<StoredMemoryRow, SQLQueryBindings[]>(
        `SELECT ${selectCols}
         FROM memories m
         ${fullWhere}
         ORDER BY m.timestamp DESC, m.id ASC
         LIMIT ?`
      )
      .all(...params, escaped, escaped, safeLimit)

    const hits: Array<{ record: MemoryRecord; bm25Score: number }> = []
    for (const row of likeRows) {
      const record = this.hydrateRow(row, includeEmbeddings)
      if (!record) continue
      hits.push({ record, bm25Score: 1 })
    }
    return hits
  }

  async bm25Search(params: HybridSearchParamsBase): Promise<HybridSearchResult[]> {
    const trimmed = params.query.trim()
    if (!trimmed) return []
    if (params.signal?.aborted) {
      throw new Error('Search aborted')
    }

    const rawLimit = params.limit ?? 20
    const limit = clampSafeNonNegativeInt(rawLimit, 0)
    if (limit === 0) return []
    const db = this.getDb()
    const filter: SqliteFilterInput = {
      project: params.project,
      ancestorProjects: params.ancestorProjects,
      linkedWorkspaces: params.linkedWorkspaces,
      includeGlobal: params.includeGlobal ?? Boolean(params.project),
      onlySharedScopes: params.onlySharedScopes,
      type: params.type,
      types: params.types,
      excludeDeprecated: params.excludeDeprecated ?? true,
      maxTimestamp: params.maxTimestamp
    }
    const includeEmbeddings = Boolean(params.includeEmbeddings)

    const hits = this.runSingleBm25Needle(db, trimmed, limit, filter, includeEmbeddings)
    return hits.map(hit => ({
      record: hit.record,
      similarity: 0,
      keywordMatch: true,
      bm25Score: hit.bm25Score,
      score: hit.bm25Score
    }))
  }

  private searchVectorInternal(
    db: Database,
    options: {
      embedding: EmbeddingVector
      limit: number
      similarityThreshold: number
      tieEpsilon?: number
      scoreMargin?: number
      maxResults?: number
      vectorWeight?: number
      usageRatioWeight?: number
      project?: string
      exactProject?: string
      ancestorProjects?: string[]
      linkedWorkspaces?: string[]
      includeGlobal?: boolean
      includeEnvironment?: boolean
      onlySharedScopes?: boolean
      scopes?: RecordScope[]
      type?: RecordType
      types?: RecordType[]
      excludeType?: RecordType
      excludeId?: string
      excludeIds?: string[]
      maxTimestamp?: number
      collectBelowThreshold: boolean
    }
  ): {
    hits: Array<{ id: string; similarity: number }>
    belowThreshold: Array<{ id: string; similarity: number }>
  } {
    const activeResult = this.vectorCache.searchDiagnostic(this.namespace, db, {
      queryVector: options.embedding,
      limit: options.limit,
      similarityThreshold: options.similarityThreshold,
      tieEpsilon: options.tieEpsilon,
      scoreMargin: options.scoreMargin,
      maxResults: options.maxResults,
      vectorWeight: options.vectorWeight,
      usageRatioWeight: options.usageRatioWeight,
      project: options.project,
      exactProject: options.exactProject,
      ancestorProjects: options.ancestorProjects,
      linkedWorkspaces: options.linkedWorkspaces,
      includeGlobal: options.includeGlobal,
      includeEnvironment: options.includeEnvironment,
      onlySharedScopes: options.onlySharedScopes,
      scopes: options.scopes,
      type: options.type,
      types: options.types,
      excludeType: options.excludeType,
      excludeId: options.excludeId,
      excludeIds: options.excludeIds,
      maxTimestamp: options.maxTimestamp
    })

    return options.collectBelowThreshold
      ? { hits: activeResult.hits, belowThreshold: activeResult.belowThreshold }
      : { hits: activeResult.hits, belowThreshold: [] }
  }

  async vectorSearchSimilar(
    query: VectorSimilarQuery
  ): Promise<Array<{ record: MemoryRecord; similarity: number }>> {
    return this.searchSimilarRecords(query, query.scope ? [query.scope] : undefined)
  }

  private async searchSimilarRecords(
    query: VectorSimilarQuery,
    scopes?: RecordScope[],
    exactProject?: string
  ): Promise<Array<{ record: MemoryRecord; similarity: number }>> {
    const limit = clampSafeNonNegativeInt(query.limit, 0)
    if (limit === 0) return []
    const db = this.getDb()

    const includeShared = query.includeSharedScopes === true
    const includeGlobal = query.includeGlobal ?? includeShared
    const onlySharedScopes = includeShared && !query.project
    const includeEnvironment = query.project ? includeGlobal : (onlySharedScopes ? undefined : includeGlobal)

    const { hits } = this.searchVectorInternal(db, {
      embedding: query.embedding,
      limit,
      similarityThreshold: query.similarityThreshold,
      project: query.project,
      exactProject,
      includeGlobal,
      includeEnvironment,
      onlySharedScopes,
      scopes,
      type: query.crossType ? undefined : query.type,
      excludeType: query.excludeType,
      excludeId: query.excludeId,
      excludeIds: query.excludeIds,
      collectBelowThreshold: false
    })

    if (hits.length === 0) return []
    const records = await this.getByIds(hits.map(h => h.id), { includeEmbeddings: false })
    const byId = new Map(records.map(r => [r.id, r]))
    const results: Array<{ record: MemoryRecord; similarity: number }> = []
    for (const hit of hits) {
      const record = byId.get(hit.id)
      if (record) {
        results.push({ record, similarity: hit.similarity })
      }
    }
    return results
  }

  async findSimilarToRecord(
    record: MemoryRecord,
    threshold: number,
    limit: number,
    options?: Parameters<MemoryStore['findSimilarToRecord']>[3]
  ): Promise<Array<{ record: MemoryRecord; similarity: number }>> {
    let embedding: EmbeddingVector | undefined = record.embedding
    if (!embedding || embedding.length === 0) {
      if (!this.embedder) return []
      const [vec] = await this.embedder.embed([buildEmbeddingInput(record)], {
        apiKey: this.openRouterApiKey
      })
      embedding = vec
    }

    const project = resolveProject(record)
    const includeSharedScopes = options?.includeSharedScopes === true && !options.sameScopeAndProject
    const query: VectorSimilarQuery = {
      embedding,
      limit,
      similarityThreshold: threshold,
      project,
      type: options?.crossType ? undefined : record.type,
      excludeId: options?.excludeId ?? record.id,
      includeGlobal: includeSharedScopes,
      includeSharedScopes,
      crossType: options?.crossType,
      excludeDeprecated: true
    }
    if (options?.sameScopeAndProject) {
      return this.searchSimilarRecords(query, [normalizeScope(record.scope)], project ?? '')
    }
    const sameScope = await this.searchSimilarRecords(query)
    // Only a project-less (environment/global) record looks across project scopes, and at a
    // stricter floor; one repo's record never pulls in another repo's neighbors.
    if (!includeSharedScopes || project) return sameScope

    const crossScope = await this.searchSimilarRecords(
      {
        ...query,
        similarityThreshold: Math.max(threshold, options?.crossScopeThreshold ?? CROSS_SCOPE_RECONCILE_THRESHOLD),
        includeGlobal: false,
        includeSharedScopes: false
      },
      ['project']
    )
    return [...sameScope, ...crossScope]
      .sort((a, b) => b.similarity - a.similarity)
      .slice(0, limit)
  }

  hybridSearch(params: HybridSearchParamsWithDiagnostic): Promise<DiagnosticSearchResults>
  hybridSearch(params: HybridSearchParamsWithoutDiagnostic): Promise<HybridSearchResult[]>
  hybridSearch(params: HybridSearchParams): Promise<HybridSearchResult[] | DiagnosticSearchResults>
  async hybridSearch(
    params: HybridSearchParams
  ): Promise<HybridSearchResult[] | DiagnosticSearchResults> {
    if (params.signal?.aborted) {
      throw new Error('Search aborted')
    }

    const searchCfg = resolveHybridSearchConfig(params)
    const limit = clampSafeNonNegativeInt(searchCfg.limit, 0)
    if (limit <= 0) {
      return searchCfg.diagnostic ? { qualified: [], nearMisses: [] } : []
    }

    const candidates = await this.collectHybridCandidates(params, searchCfg)
    return fuseHybridSearchCandidates({
      ...candidates,
      keywordLimit: searchCfg.keywordLimit,
      limit,
      vectorWeight: searchCfg.vectorWeight,
      keywordWeight: searchCfg.keywordWeight,
      minSimilarity: searchCfg.minSimilarity,
      minScore: searchCfg.minScore,
      usageRatioWeight: searchCfg.usageRatioWeight,
      diagnostic: searchCfg.diagnostic
    })
  }

  async resolveSearchEmbedding(
    params: HybridSearchParams, config: ResolvedHybridSearchConfig
  ): Promise<EmbeddingVector | undefined> {
    if (params.embedding) return params.embedding
    if (config.vectorWeight <= 0 || config.vectorLimit <= 0 || !config.trimmedQuery) return undefined
    if (!this.embedder) {
      throw new Error('EmbeddingClient is required for vector hybridSearch without params.embedding')
    }
    const [embedding] = await this.embedder.embed([config.trimmedQuery], {
      apiKey: this.openRouterApiKey,
      signal: params.signal
    })
    return embedding
  }

  async collectHybridCandidates(
    params: HybridSearchParams, searchCfg: ResolvedHybridSearchConfig
  ): Promise<Required<Pick<HybridSearchFusionInput, 'keywordBatches' | 'vectorCandidates' | 'belowThresholdVectorCandidates'>>> {
    if (params.signal?.aborted) throw new Error('Search aborted')
    const keywordLimit = clampSafeNonNegativeInt(searchCfg.keywordLimit, 0)
    const vectorLimit = clampSafeNonNegativeInt(searchCfg.vectorLimit, 0)
    const perNeedleLimit = clampSafeNonNegativeInt(searchCfg.perNeedleLimit, 0)
    const includeEmbeddings = Boolean(params.includeEmbeddings)

    const includeGlobal = params.includeGlobal ?? Boolean(params.project)
    const includeEnvironment = params.project ? includeGlobal : undefined
    const baseFilter: SqliteFilterInput = {
      project: params.project,
      ancestorProjects: params.ancestorProjects,
      linkedWorkspaces: params.linkedWorkspaces,
      includeGlobal,
      includeEnvironment,
      onlySharedScopes: params.onlySharedScopes,
      type: params.type,
      types: params.types,
      excludeDeprecated: params.excludeDeprecated ?? true,
      maxTimestamp: params.maxTimestamp
    }

    const keywordBatches: HybridKeywordCandidate[][] = []
    if (searchCfg.effectiveKeywordQueries.length > 0 && searchCfg.keywordWeight > 0 && keywordLimit > 0) {
      const keywordDb = this.getDb()
      if (searchCfg.effectiveKeywordQueries.length === 1) {
        keywordBatches.push(
          this.runSingleBm25Needle(
            keywordDb,
            searchCfg.effectiveKeywordQueries[0]!,
            keywordLimit,
            baseFilter,
            includeEmbeddings
          )
        )
      } else {
        for (const needle of searchCfg.effectiveKeywordQueries) {
          if (params.signal?.aborted) {
            throw new Error('Search aborted')
          }
          keywordBatches.push(
            this.runSingleBm25Needle(keywordDb, needle, perNeedleLimit, baseFilter, includeEmbeddings)
          )
        }
      }
    }

    const vectorCandidates: HybridVectorCandidate[] = []
    const belowThresholdVectorCandidates: HybridVectorCandidate[] = []
    if (searchCfg.vectorWeight > 0 && vectorLimit > 0 && (params.embedding || searchCfg.trimmedQuery.length > 0)) {
      if (params.signal?.aborted) {
        throw new Error('Search aborted')
      }

      const queryVec = await this.resolveSearchEmbedding(params, searchCfg)
      if (!queryVec) throw new Error('Missing search embedding')

      const tieEpsilon = 1e-6
      const activeKeywordWeight =
        searchCfg.effectiveKeywordQueries.length > 0 && searchCfg.keywordWeight > 0
          ? searchCfg.keywordWeight
          : 0
      const scoreMargin = searchCfg.vectorWeight > 0
        ? (Math.max(0, searchCfg.usageRatioWeight) + activeKeywordWeight) / searchCfg.vectorWeight
        : 0
      const maxResults = Math.max(
        vectorLimit,
        clampSafeNonNegativeInt(vectorLimit * 4, vectorLimit),
        clampSafeNonNegativeInt(vectorLimit + 200, vectorLimit)
      )

      const vectorDb = this.getDb()
      const { hits, belowThreshold } = this.searchVectorInternal(vectorDb, {
        embedding: queryVec,
        limit: vectorLimit,
        similarityThreshold: searchCfg.minSimilarity,
        tieEpsilon,
        scoreMargin,
        maxResults,
        vectorWeight: searchCfg.vectorWeight,
        usageRatioWeight: searchCfg.usageRatioWeight,
        project: params.project,
        ancestorProjects: params.ancestorProjects,
        linkedWorkspaces: params.linkedWorkspaces,
        includeGlobal,
        includeEnvironment,
        onlySharedScopes: params.onlySharedScopes,
        type: params.type,
        types: params.types,
        maxTimestamp: params.maxTimestamp,
        collectBelowThreshold: searchCfg.diagnostic
      })

      const idsToHydrate = new Set<string>(hits.map(h => h.id))
      if (searchCfg.diagnostic) {
        for (const miss of belowThreshold) {
          idsToHydrate.add(miss.id)
        }
      }

      const hydrated = idsToHydrate.size > 0
        ? await this.getByIds(Array.from(idsToHydrate), { includeEmbeddings })
        : []
      const hydratedById = new Map(hydrated.map(r => [r.id, r]))

      for (const hit of hits) {
        const record = hydratedById.get(hit.id)
        if (record) {
          vectorCandidates.push({ record, similarity: hit.similarity })
        }
      }
      if (searchCfg.diagnostic) {
        for (const miss of belowThreshold) {
          const record = hydratedById.get(miss.id)
          if (record) {
            belowThresholdVectorCandidates.push({ record, similarity: miss.similarity })
          }
        }
      }
    }

    return { keywordBatches, vectorCandidates, belowThresholdVectorCandidates }
  }

  getStats(): ExtendedMemoryStats {
    return computeMemoryStats(this.getDb())
  }

  listDistinctProjects(): string[] {
    return listDistinctMemoryProjects(this.getDb())
  }

  listActiveRepoProjects(): string[] {
    return listActiveRepoMemoryProjects(this.getDb())
  }

  hasActiveRecords(): boolean {
    const row = this.getDb()
      .query<{ hit: number }, []>('SELECT 1 AS hit FROM memories WHERE deprecated = 0 LIMIT 1')
      .get()
    return row !== null && row !== undefined
  }

  listRecordsPage(options: ListRecordsPageOptions = {}): ListRecordsPageResult {
    return this.listRecordsPageWithFilter(options)
  }

  protected listRecordsPageWithFilter(
    options: ListRecordsPageOptions,
    filter?: { clause: string; params: SQLQueryBindings[] }
  ): ListRecordsPageResult {
    const db = this.getDb()
    const limit = options.limit !== undefined ? clampSafeNonNegativeInt(options.limit, 0) : 25
    const offset = clampSafeNonNegativeInt(options.offset ?? 0, 0)
    const trimmedQ = options.q?.trim() ?? ''
    const sort: ListRecordsSort = options.sort ?? 'recent'
    const projects = listDistinctMemoryProjects(db)

    const clauses = filter ? [filter.clause] : []
    const params: SQLQueryBindings[] = filter ? [...filter.params] : []

    if (options.type) {
      clauses.push('m.type = ?')
      params.push(options.type)
    }
    if (options.scope) {
      clauses.push('m.scope = ?')
      params.push(options.scope)
    }
    const trimmedProject = options.project?.trim() ?? ''
    if (trimmedProject.length > 0) {
      const pf = buildProjectFilterSql('m.project', trimmedProject)
      clauses.push(pf.clause)
      params.push(...pf.params)
    }
    if (options.deprecated === true) {
      clauses.push('m.deprecated != 0')
    } else if (options.deprecated === false) {
      clauses.push('m.deprecated = 0')
    }

    const selectCols = aliasedSelectColumns('m', false)
    const orderSql = buildRecordsOrderClause(sort, 'm')
    const hydrateRows = (rows: StoredMemoryRow[]): MemoryRecord[] =>
      rows
        .map(row => this.hydrateRow(row, false))
        .filter((record): record is MemoryRecord => Boolean(record))

    if (trimmedQ.length > 0) {
      const tokens = tokenizeQueryTerms(trimmedQ)
      const ftsExpr = buildFtsMatchExpression(tokens)

      if (ftsExpr) {
        let ftsFailed = false
        let ftsTotal = 0
        let ftsRows: StoredMemoryRow[] = []
        const ftsClauses = ['memories_fts MATCH ?', ...clauses]
        const ftsParams: SQLQueryBindings[] = [ftsExpr, ...params]
        const ftsWhereSql = `WHERE ${ftsClauses.join(' AND ')}`
        const ftsOrderSql = sort === 'recent'
          ? 'raw_bm25 ASC, m.timestamp DESC, m.id ASC'
          : orderSql

        try {
          ftsTotal =
            db
              .query<{ cnt: number }, SQLQueryBindings[]>(
                `SELECT COUNT(*) AS cnt
                 FROM memories_fts
                 JOIN memories m ON m.seq = memories_fts.rowid
                 ${ftsWhereSql}`
              )
              .get(...ftsParams)?.cnt ?? 0

          if (ftsTotal > 0 && limit > 0) {
            ftsRows = db
              .query<StoredMemoryRow, SQLQueryBindings[]>(
                `SELECT ${selectCols}, bm25(memories_fts) AS raw_bm25
                 FROM memories_fts
                 JOIN memories m ON m.seq = memories_fts.rowid
                 ${ftsWhereSql}
                 ORDER BY ${ftsOrderSql}
                 LIMIT ? OFFSET ?`
              )
              .all(...ftsParams, limit, offset)
          }
        } catch {
          ftsFailed = true
        }

        if (!ftsFailed && ftsTotal > 0) {
          return {
            records: limit > 0 ? hydrateRows(ftsRows) : [],
            total: ftsTotal,
            projects
          }
        }
      }

      const escaped = `%${escapeSqlLike(trimmedQ)}%`
      const likeClause = `(lower(m.exact_text) LIKE lower(?) ESCAPE '\\' OR lower(m.search_text) LIKE lower(?) ESCAPE '\\')`
      const likeClauses = [...clauses, likeClause]
      const likeParams: SQLQueryBindings[] = [...params, escaped, escaped]
      const likeWhereSql = `WHERE ${likeClauses.join(' AND ')}`

      const likeTotal =
        db
          .query<{ cnt: number }, SQLQueryBindings[]>(
            `SELECT COUNT(*) AS cnt FROM memories m ${likeWhereSql}`
          )
          .get(...likeParams)?.cnt ?? 0

      if (likeTotal === 0 || limit === 0) {
        return { records: [], total: likeTotal, projects }
      }

      const likeRows = db
        .query<StoredMemoryRow, SQLQueryBindings[]>(
          `SELECT ${selectCols}
           FROM memories m
           ${likeWhereSql}
           ORDER BY ${orderSql}
           LIMIT ? OFFSET ?`
        )
        .all(...likeParams, limit, offset)

      return {
        records: hydrateRows(likeRows),
        total: likeTotal,
        projects
      }
    }

    const whereSql = clauses.length > 0 ? `WHERE ${clauses.join(' AND ')}` : ''
    const total =
      db
        .query<{ cnt: number }, SQLQueryBindings[]>(
          `SELECT COUNT(*) AS cnt FROM memories m ${whereSql}`
        )
        .get(...params)?.cnt ?? 0

    if (total === 0 || limit === 0) {
      return { records: [], total, projects }
    }

    const rows = db
      .query<StoredMemoryRow, SQLQueryBindings[]>(
        `SELECT ${selectCols} FROM memories m ${whereSql} ORDER BY ${orderSql} LIMIT ? OFFSET ?`
      )
      .all(...params, limit, offset)

    return {
      records: hydrateRows(rows),
      total,
      projects
    }
  }
}
