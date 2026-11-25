import {
  buildExactText,
  buildSearchText,
  escapeFilterValue,
  MEMORY_ID_PREFIX_LENGTH,
  mergeRecords,
  needsEmbeddingRefresh,
  parseRecordFromRow,
  type MemoryCounterDelta,
  type MemoryRecordResolution,
  type MemoryScalarPatch,
  type MemoryStats
} from '@claude-memory/core'
import fs from 'fs'
import path from 'path'
import { DEFAULT_CONFIG, type Config, type MemoryRecord } from './types.js'
import { OUTPUT_FIELDS, SEARCH_TEXT_MAX_LENGTH } from './lancedb-schema.js'
import { ensureClient, ensureFtsIndex, closeLanceDB, initLanceDB, resolveDirectory } from './lancedb-client.js'
import { escapeLikeValue } from './lancedb-search.js'
import { getCollectionKey } from './file-store.js'
import { clearCollectionMigrationState } from './migrations-state.js'
import { CLAUDE_MEMORY_ROOT } from './paths.js'
import {
  buildLanceRow,
  type LanceRow
} from './lancedb-records.js'

export type FlushMode = 'never' | 'end-of-batch' | 'always'
export interface WriteOptions {
  flush?: FlushMode
}

export type { MemoryRecordResolution }

const QUERY_PAGE_SIZE = 1000

export async function insertRecord(
  record: MemoryRecord,
  config: Config = DEFAULT_CONFIG,
  _options: WriteOptions = {}
): Promise<void> {
  try {
    const { table } = await ensureClient(config)
    const row = await buildLanceRow(record, config)
    await table.add([row])
  } catch (error) {
    console.error('[claude-memory] insertRecord failed:', error)
    throw error
  }
}

export async function updateRecord(
  id: string,
  updates: Partial<MemoryRecord>,
  config: Config = DEFAULT_CONFIG,
  _options: WriteOptions = {}
): Promise<boolean> {
  try {
    const { table } = await ensureClient(config)

    // NOTE: Read-modify-write can drop increments under concurrency; acceptable for ranking hints.
    const existing = await getRecordById(table, id, { includeEmbedding: true })
    if (!existing) return false

    const merged = mergeRecords(existing, updates)
    merged.id = id

    const shouldReembed = needsEmbeddingRefresh(existing, merged)
    if (shouldReembed && updates.timestamp === undefined) {
      merged.timestamp = Date.now()
    }

    const embedding = updates.embedding
      ?? (shouldReembed ? undefined : existing.embedding)

    const row = await buildLanceRow({ ...merged, embedding }, config)

    await table
      .mergeInsert('id')
      .whenMatchedUpdateAll()
      .whenNotMatchedInsertAll()
      .execute([row])

    return true
  } catch (error) {
    console.error('[claude-memory] updateRecord failed:', error)
    throw error
  }
}

function applyScalarPatchToRecord(existing: MemoryRecord, patch: MemoryScalarPatch): MemoryRecord {
  const next: MemoryRecord = { ...existing }
  if (patch.deprecated !== undefined) next.deprecated = patch.deprecated
  if (patch.deprecatedAt !== undefined) {
    if (patch.deprecatedAt === null) delete next.deprecatedAt
    else next.deprecatedAt = patch.deprecatedAt
  }
  if (patch.deprecatedReason !== undefined) {
    if (patch.deprecatedReason === null) delete next.deprecatedReason
    else next.deprecatedReason = patch.deprecatedReason
  }
  if (patch.supersedingRecordId !== undefined) {
    if (patch.supersedingRecordId === null) delete next.supersedingRecordId
    else next.supersedingRecordId = patch.supersedingRecordId
  }
  if (patch.scope !== undefined) next.scope = patch.scope
  if (patch.project !== undefined) {
    if (patch.project === null || patch.project === '') {
      delete next.project
      if ('context' in next && next.context && typeof next.context === 'object') {
        const nextContext = { ...(next.context as Record<string, unknown>) }
        delete nextContext.project
        ;(next as { context?: Record<string, unknown> }).context = nextContext
      }
    } else {
      next.project = patch.project
      if ('context' in next && next.context && typeof next.context === 'object') {
        ;(next as { context?: Record<string, unknown> }).context = {
          ...(next.context as Record<string, unknown>),
          project: patch.project
        }
      }
    }
  }
  if (patch.generalized !== undefined) next.generalized = patch.generalized
  if (patch.lastGeneralizationCheck !== undefined) next.lastGeneralizationCheck = patch.lastGeneralizationCheck
  if (patch.lastGlobalCheck !== undefined) next.lastGlobalCheck = patch.lastGlobalCheck
  if (patch.lastConsolidationCheck !== undefined) next.lastConsolidationCheck = patch.lastConsolidationCheck
  if (patch.lastCrossTypeConsolidationCheck !== undefined) {
    next.lastCrossTypeConsolidationCheck = patch.lastCrossTypeConsolidationCheck
  }
  if (patch.lastConflictCheck !== undefined) next.lastConflictCheck = patch.lastConflictCheck
  if (patch.lastCurrentnessCheck !== undefined) next.lastCurrentnessCheck = patch.lastCurrentnessCheck
  if (patch.lastWarningSynthesisCheck !== undefined) next.lastWarningSynthesisCheck = patch.lastWarningSynthesisCheck
  if (patch.volatility !== undefined) {
    if (patch.volatility === null) delete next.volatility
    else next.volatility = patch.volatility
  }
  if (patch.ttlDays !== undefined) {
    if (patch.ttlDays === null) delete next.ttlDays
    else next.ttlDays = patch.ttlDays
  }
  return next
}

/**
 * Atomically patch scalar metadata columns by record ID without rewriting
 * stale caller snapshots or resurrecting concurrently deleted rows.
 */
export async function patchRecordsByIds(
  ids: string[],
  patch: MemoryScalarPatch,
  config: Config = DEFAULT_CONFIG
): Promise<number> {
  const uniqueIds = Array.from(new Set(ids.filter(Boolean)))
  if (uniqueIds.length === 0) return 0
  const hasAnyPatchKey = Object.values(patch).some(value => value !== undefined)
  if (!hasAnyPatchKey) return 0

  try {
    const { table } = await ensureClient(config)
    const batchSize = 500
    let updated = 0

    for (let i = 0; i < uniqueIds.length; i += batchSize) {
      const batchIds = uniqueIds.slice(i, i + batchSize)
      const freshRecords = await fetchRecordsByIds(batchIds, config, { includeEmbeddings: true })
      if (freshRecords.length === 0) continue

      const rows: LanceRow[] = []
      for (const existing of freshRecords) {
        const patched = applyScalarPatchToRecord(existing, patch)
        patched.id = existing.id
        const row = await buildLanceRow({ ...patched, embedding: existing.embedding }, config)
        rows.push(row)
      }

      if (rows.length > 0) {
        await table
          .mergeInsert('id')
          .whenMatchedUpdateAll()
          .execute(rows)
        updated += rows.length
      }
    }

    return updated
  } catch (error) {
    console.error('[claude-memory] patchRecordsByIds failed:', error)
    throw error
  }
}

/**
 * Increment counter fields relative to freshly fetched persisted rows without
 * overwriting unrelated content fields or resurrecting deleted rows.
 */
export async function incrementRecordsCounters(
  deltas: MemoryCounterDelta[],
  config: Config = DEFAULT_CONFIG
): Promise<number> {
  if (deltas.length === 0) return 0

  const aggregated = new Map<string, MemoryCounterDelta>()
  for (const delta of deltas) {
    if (!delta.id) continue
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
  if (actionable.length === 0) return 0

  try {
    const { table } = await ensureClient(config)
    const byId = new Map(actionable.map(d => [d.id, d]))
    const ids = actionable.map(d => d.id)
    const batchSize = 500
    let updated = 0

    for (let i = 0; i < ids.length; i += batchSize) {
      const batchIds = ids.slice(i, i + batchSize)
      const freshRecords = await fetchRecordsByIds(batchIds, config, { includeEmbeddings: true })
      if (freshRecords.length === 0) continue

      const rows: LanceRow[] = []
      for (const existing of freshRecords) {
        const delta = byId.get(existing.id)
        if (!delta) continue
        const next: MemoryRecord = { ...existing }
        if (delta.retrievalDelta) {
          next.retrievalCount = Math.max(0, (existing.retrievalCount ?? 0) + delta.retrievalDelta)
        }
        if (delta.usageDelta) {
          next.usageCount = Math.max(0, (existing.usageCount ?? 0) + delta.usageDelta)
        }
        if (delta.successDelta) {
          next.successCount = Math.max(0, (existing.successCount ?? 0) + delta.successDelta)
        }
        if (delta.failureDelta) {
          next.failureCount = Math.max(0, (existing.failureCount ?? 0) + delta.failureDelta)
        }
        if (delta.lastRetrievedAt !== undefined) {
          next.lastRetrievedAt = Math.max(existing.lastRetrievedAt ?? 0, delta.lastRetrievedAt)
        }
        if (delta.lastUsed !== undefined) {
          next.lastUsed = Math.max(existing.lastUsed ?? 0, delta.lastUsed)
        }
        const row = await buildLanceRow({ ...next, embedding: existing.embedding }, config)
        rows.push(row)
      }

      if (rows.length > 0) {
        await table
          .mergeInsert('id')
          .whenMatchedUpdateAll()
          .execute(rows)
        updated += rows.length
      }
    }

    return updated
  } catch (error) {
    console.error('[claude-memory] incrementRecordsCounters failed:', error)
    throw error
  }
}

export async function incrementRecordCounters(
  id: string,
  deltas: { retrievalCount?: number; usageCount?: number },
  config: Config = DEFAULT_CONFIG
): Promise<boolean> {
  try {
    const retrievalDelta = typeof deltas.retrievalCount === 'number' && deltas.retrievalCount !== 0
      ? deltas.retrievalCount
      : undefined
    const usageDelta = typeof deltas.usageCount === 'number' && deltas.usageCount !== 0
      ? deltas.usageCount
      : undefined

    if (retrievalDelta === undefined && usageDelta === undefined) {
      const { table } = await ensureClient(config)
      const existing = await getRecordById(table, id, { includeEmbedding: false })
      return existing !== null
    }

    const now = Date.now()
    const updated = await incrementRecordsCounters([{
      id,
      ...(retrievalDelta !== undefined ? { retrievalDelta, lastRetrievedAt: now } : {}),
      ...(usageDelta !== undefined ? { usageDelta, lastUsed: now } : {})
    }], config)
    return updated > 0
  } catch (error) {
    console.error('[claude-memory] incrementRecordCounters failed:', error)
    throw error
  }
}

export async function deleteRecord(
  id: string,
  config: Config = DEFAULT_CONFIG
): Promise<void> {
  try {
    const { table } = await ensureClient(config)
    await table.delete(`id = '${escapeFilterValue(id)}'`)
  } catch (error) {
    console.error('[claude-memory] deleteRecord failed:', error)
    throw error
  }
}

export async function deleteByFilter(
  filter: string,
  config: Config = DEFAULT_CONFIG
): Promise<number> {
  try {
    const { table } = await ensureClient(config)
    const count = await table.countRows(filter)
    if (count <= 0) return 0
    await table.delete(filter)
    return count
  } catch (error) {
    console.error('[claude-memory] deleteByFilter failed:', error)
    throw error
  }
}

/** Delete records in bounded bulk statements, avoiding one table version per ID. */
export async function deleteRecordsByIds(
  ids: string[],
  config: Config = DEFAULT_CONFIG
): Promise<number> {
  const uniqueIds = Array.from(new Set(ids.filter(Boolean)))
  if (uniqueIds.length === 0) return 0

  try {
    const { table } = await ensureClient(config)
    let deleted = 0

    for (let i = 0; i < uniqueIds.length; i += QUERY_PAGE_SIZE) {
      const batch = uniqueIds.slice(i, i + QUERY_PAGE_SIZE)
      const idFilter = batch.map(id => `'${escapeFilterValue(id)}'`).join(', ')
      const filter = `id IN (${idFilter})`
      const count = await table.countRows(filter)
      if (count <= 0) continue
      await table.delete(filter)
      deleted += count
    }

    return deleted
  } catch (error) {
    console.error('[claude-memory] deleteRecordsByIds failed:', error)
    throw error
  }
}

export async function resetCollection(
  config: Config = DEFAULT_CONFIG
): Promise<void> {
  try {
    // Ensure any cached table handles are closed before dropping.
    await closeLanceDB()

    const { connect } = await import('@lancedb/lancedb')
    const directory = resolveDirectory(config.lancedb.directory)
    const tableName = config.lancedb.table
    const conn = await connect(directory)

    const names = await conn.tableNames()
    if (names.includes(tableName)) {
      await conn.dropTable(tableName)
    }

    // Recreate empty table (initLanceDB will also ensure migrations)
    await initLanceDB(config)

    // Clear filesystem storage and recorded data-migration state for this collection
    clearFilesystemStorage(tableName)
    try {
      clearCollectionMigrationState(config)
    } catch (error) {
      console.error('[claude-memory] Failed to clear migrations state:', error)
    }

    try {
      conn.close()
    } catch {
      // ignore
    }
  } catch (error) {
    console.error('[claude-memory] resetCollection failed:', error)
    throw error
  }
}

function clearFilesystemStorage(table?: string): void {
  const baseDir = CLAUDE_MEMORY_ROOT
  const collectionKey = getCollectionKey(table)
  const dirsToClean = [
    'sessions',
    'extractions',
    'reviews',
    'retrieval-events',
    'token-usage-events',
    'stats-snapshots',
    'consolidation-verdicts',
    'currentness-verdicts',
    'pre-prompt-telemetry',
    'maintenance-runs'
  ]

  for (const dir of dirsToClean) {
    const featureDir = path.resolve(baseDir, dir)
    const dirPath = path.resolve(featureDir, collectionKey)
    const relative = path.relative(featureDir, dirPath)
    if (!relative || relative.startsWith('..') || path.isAbsolute(relative)) {
      console.error(`[claude-memory] Refusing to clear unsafe path for ${dir}: ${dirPath}`)
      continue
    }
    try {
      if (fs.existsSync(dirPath)) {
        fs.rmSync(dirPath, { recursive: true })
      }
      fs.mkdirSync(dirPath, { recursive: true })
    } catch (error) {
      console.error(`[claude-memory] Failed to clear ${dir}:`, error)
    }
  }
}

export async function getRecord(
  id: string,
  config: Config = DEFAULT_CONFIG,
  options: { includeEmbedding?: boolean } = {}
): Promise<MemoryRecord | null> {
  try {
    const { table } = await ensureClient(config)
    return await getRecordById(table, id, { includeEmbedding: options.includeEmbedding ?? false })
  } catch (error) {
    console.error('[claude-memory] getRecord failed:', error)
    throw error
  }
}

/** Resolve a full memory ID first, then a unique safe prefix for write tools. */
export async function resolveMemoryRecord(
  identifier: string,
  config: Config = DEFAULT_CONFIG
): Promise<MemoryRecordResolution> {
  const normalized = identifier.trim()

  try {
    const { table } = await ensureClient(config)
    const exact = await getRecordById(table, normalized)
    if (exact) return { status: 'resolved', record: exact, matchedBy: 'exact' }

    if (normalized.length < MEMORY_ID_PREFIX_LENGTH) {
      return {
        status: 'prefix_too_short',
        identifier: normalized,
        minimumLength: MEMORY_ID_PREFIX_LENGTH
      }
    }

    const rows = await table
      .query()
      .where(`id LIKE '${escapeLikeValue(normalized)}%' ESCAPE '\\'`)
      .select(OUTPUT_FIELDS)
      .limit(2)
      .toArray()

    const matches = (rows ?? [])
      .map((row: unknown) => parseRecordFromRow(row as Record<string, unknown>))
      .filter((record: MemoryRecord | null): record is MemoryRecord => Boolean(record))

    if (matches.length === 0) {
      return { status: 'not_found', identifier: normalized }
    }
    if (matches.length > 1) {
      return {
        status: 'ambiguous',
        identifier: normalized,
        matchingIds: matches.map(record => record.id)
      }
    }
    return { status: 'resolved', record: matches[0], matchedBy: 'prefix' }
  } catch (error) {
    console.error('[claude-memory] resolveMemoryRecord failed:', error)
    throw error
  }
}

export async function getRecordStats(
  ids: string[],
  config: Config = DEFAULT_CONFIG
): Promise<Map<string, MemoryStats>> {
  if (ids.length === 0) return new Map()

  try {
    const { table } = await ensureClient(config)
    const uniqueIds = [...new Set(ids)]
    const statsMap = new Map<string, MemoryStats>()
    const batchSize = 1000

    for (let i = 0; i < uniqueIds.length; i += batchSize) {
      const batchIds = uniqueIds.slice(i, i + batchSize)
      const idFilter = batchIds.map(id => `'${escapeFilterValue(id)}'`).join(', ')

      const rows = await table
        .query()
        .where(`id IN (${idFilter})`)
        .select(['id', 'retrieval_count', 'usage_count', 'success_count', 'failure_count'])
        .toArray()

      for (const row of rows ?? []) {
        const r = row as Record<string, unknown>
        const id = r.id as string
        statsMap.set(id, {
          id,
          retrievalCount: Number(r.retrieval_count ?? 0),
          usageCount: Number(r.usage_count ?? 0),
          successCount: Number(r.success_count ?? 0),
          failureCount: Number(r.failure_count ?? 0)
        })
      }
    }

    return statsMap
  } catch (error) {
    console.error('[claude-memory] getRecordStats failed:', error)
    return new Map()
  }
}

export async function flushCollection(_config: Config = DEFAULT_CONFIG): Promise<void> {
  // LanceDB writes are immediately visible (MVCC).
}

export async function queryRecords(
  options: {
    filter?: string
    limit?: number
    offset?: number
    includeEmbeddings?: boolean
    orderBy?: 'timestamp_desc' | 'timestamp_asc'
  },
  config: Config = DEFAULT_CONFIG
): Promise<MemoryRecord[]> {
  try {
    const { table } = await ensureClient(config)

    const limit = options.limit ?? 1000
    const offset = options.offset ?? 0
    const filter = options.filter ?? "id <> ''"
    const outputFields = options.includeEmbeddings
      ? [...OUTPUT_FIELDS, 'embedding']
      : OUTPUT_FIELDS
    const orderBy = options.orderBy

    if (orderBy) {
      // Preserve prior behavior: no DB-side ordering; stream and keep only the top slice in memory (still a full scan).
      const targetCount = Math.max(0, offset + limit)
      if (targetCount === 0) return []

      const ordered: MemoryRecord[] = []
      const compare = (a: MemoryRecord, b: MemoryRecord): number => {
        const diff = (a.timestamp ?? 0) - (b.timestamp ?? 0)
        if (diff !== 0) return orderBy === 'timestamp_desc' ? -diff : diff
        return a.id.localeCompare(b.id)
      }
      const insertSorted = (record: MemoryRecord): void => {
        let low = 0
        let high = ordered.length
        while (low < high) {
          const mid = Math.floor((low + high) / 2)
          if (compare(record, ordered[mid]) < 0) {
            high = mid
          } else {
            low = mid + 1
          }
        }
        ordered.splice(low, 0, record)
        if (ordered.length > targetCount) {
          ordered.pop()
        }
      }

      for await (const record of iterateRecords({ filter, includeEmbeddings: options.includeEmbeddings }, config)) {
        insertSorted(record)
      }

      return ordered.slice(offset, offset + limit)
    }

    const rows = await table
      .query()
      .where(filter)
      .select(outputFields)
      .limit(limit)
      .offset(offset)
      .toArray()

    return (rows ?? [])
      .map(row => parseRecordFromRow(row as Record<string, unknown>))
      .filter((record): record is MemoryRecord => Boolean(record))
  } catch (error) {
    console.error('[claude-memory] queryRecords failed:', error)
    throw error
  }
}

export async function fetchRecordsByIds(
  ids: string[],
  config: Config = DEFAULT_CONFIG,
  options: { includeEmbeddings?: boolean } = {}
): Promise<MemoryRecord[]> {
  if (ids.length === 0) return []

  const records: MemoryRecord[] = []
  const batchSize = 1000

  for (let i = 0; i < ids.length; i += batchSize) {
    const batchIds = ids.slice(i, i + batchSize)
    const idFilter = batchIds.map(id => `'${escapeFilterValue(id)}'`).join(', ')
    const batch = await queryRecords({
      filter: `id IN (${idFilter})`,
      limit: batchIds.length,
      includeEmbeddings: options.includeEmbeddings
    }, config)
    records.push(...batch)
  }

  const byId = new Map(records.map(record => [record.id, record]))
  return ids
    .map(id => byId.get(id))
    .filter((record): record is MemoryRecord => Boolean(record))
}

export async function* iterateRecords(
  options: {
    filter?: string
    includeEmbeddings?: boolean
  } = {},
  config: Config = DEFAULT_CONFIG
): AsyncGenerator<MemoryRecord> {
  const { table } = await ensureClient(config)

  const filter = options.filter ?? "id <> ''"
  const outputFields = options.includeEmbeddings
    ? [...OUTPUT_FIELDS, 'embedding']
    : OUTPUT_FIELDS

  let offset = 0
  while (true) {
    const rows = await table
      .query()
      .where(filter)
      .select(outputFields)
      .limit(QUERY_PAGE_SIZE)
      .offset(offset)
      .toArray()

    if (!rows || rows.length === 0) break
    for (const row of rows) {
      const record = parseRecordFromRow(row as Record<string, unknown>)
      if (record) yield record
    }
    if (rows.length < QUERY_PAGE_SIZE) break
    offset += rows.length
  }
}

export async function countRecords(
  options: { filter?: string } = {},
  config: Config = DEFAULT_CONFIG
): Promise<number> {
  try {
    const { table } = await ensureClient(config)
    const expr = options.filter ?? "id <> ''"
    return await table.countRows(expr)
  } catch (error) {
    console.error('[claude-memory] countRecords failed:', error)
    throw error
  }
}

/**
 * Batch update multiple records with the same partial updates.
 * Much more efficient than calling updateRecord() in a loop when updating many records.
 * All records must already have embeddings (no re-embedding is done).
 */
export interface BatchUpdateFailure {
  recordIds: string[]
  stage: 'prepare' | 'execute'
  error: unknown
}

export interface BatchUpdateOptions {
  continueOnBatchError?: boolean
}

export interface BatchUpdateResult {
  updated: number
  failed: number
  failures?: BatchUpdateFailure[]
}

export async function batchUpdateRecords(
  records: MemoryRecord[],
  updates: Partial<MemoryRecord>,
  config: Config = DEFAULT_CONFIG,
  options: BatchUpdateOptions = {}
): Promise<BatchUpdateResult> {
  if (records.length === 0) return { updated: 0, failed: 0 }

  try {
    const { table } = await ensureClient(config)
    const batchSize = 500
    let updated = 0
    let failed = 0
    const failures: BatchUpdateFailure[] = []

    for (let i = 0; i < records.length; i += batchSize) {
      const batch = records.slice(i, i + batchSize)
      const rows: LanceRow[] = []
      const preparedRecordIds: string[] = []

      for (const record of batch) {
        try {
          const merged = mergeRecords(record, updates)
          merged.id = record.id
          // Keep existing embedding - no re-embedding for metadata-only updates
          const row = await buildLanceRow({ ...merged, embedding: record.embedding }, config)
          rows.push(row)
          preparedRecordIds.push(record.id)
        } catch (error) {
          failed += 1
          failures.push({ recordIds: [record.id], stage: 'prepare', error })
        }
      }

      if (rows.length > 0) {
        try {
          await table
            .mergeInsert('id')
            .whenMatchedUpdateAll()
            .whenNotMatchedInsertAll()
            .execute(rows)
          updated += rows.length
        } catch (error) {
          if (!options.continueOnBatchError) throw error
          failed += rows.length
          failures.push({ recordIds: preparedRecordIds, stage: 'execute', error })
        }
      }
    }

    return failures.length > 0 ? { updated, failed, failures } : { updated, failed }
  } catch (error) {
    console.error('[claude-memory] batchUpdateRecords failed:', error)
    throw error
  }
}

export interface BackfillSearchTextResult {
  scanned: number
  updated: number
  failed: number
  ftsRebuilt: boolean
}

const BACKFILL_SEARCH_TEXT_BATCH_SIZE = 200

/**
 * Populate expanded `search_text` (including intent, cause, resolution,
 * evidence, entities) for existing rows without re-embedding, then rebuild the
 * LanceDB native BM25 FTS index.
 *
 * Uses a two-pass scan (IDs without embeddings, then bounded chunk hydration)
 * so large tables do not buffer all 4096-dim vectors in memory at once.
 */
export async function backfillSearchText(
  config: Config = DEFAULT_CONFIG,
  options: { filter?: string; forceRebuildIndex?: boolean } = {}
): Promise<BackfillSearchTextResult> {
  const { table } = await ensureClient(config)
  const scanFields = Array.from(new Set([...OUTPUT_FIELDS, 'search_text']))
  const dirtyIds: string[] = []
  let scanned = 0
  let offset = 0

  while (true) {
    const query = table.query()
    if (options.filter) query.where(options.filter)
    const rows = await query
      .select(scanFields)
      .offset(offset)
      .limit(QUERY_PAGE_SIZE)
      .toArray()

    if (!rows || rows.length === 0) break

    for (const row of rows) {
      scanned += 1
      const rowObj = row as Record<string, unknown>
      const record = parseRecordFromRow(rowObj)
      if (!record) continue
      const desiredRaw = buildSearchText(record) || buildExactText(record)
      const desired = desiredRaw.length > SEARCH_TEXT_MAX_LENGTH
        ? desiredRaw.slice(0, SEARCH_TEXT_MAX_LENGTH)
        : desiredRaw
      const current = typeof rowObj.search_text === 'string' ? rowObj.search_text : ''
      if (current !== desired) {
        dirtyIds.push(record.id)
      }
    }

    if (rows.length < QUERY_PAGE_SIZE) break
    offset += rows.length
  }

  let updated = 0
  let failed = 0
  for (let i = 0; i < dirtyIds.length; i += BACKFILL_SEARCH_TEXT_BATCH_SIZE) {
    const chunkIds = dirtyIds.slice(i, i + BACKFILL_SEARCH_TEXT_BATCH_SIZE)
    const hydrated = await fetchRecordsByIds(chunkIds, config, { includeEmbeddings: true })
    const toPersist = hydrated.filter(
      record => Array.isArray(record.embedding) && record.embedding.length > 0
    )
    if (toPersist.length === 0) continue
    const result = await batchUpdateRecords(toPersist, {}, config)
    updated += result.updated
    failed += result.failed
  }

  const ftsRebuilt = await ensureFtsIndex(table, {
    forceRebuild: Boolean(options.forceRebuildIndex || updated > 0)
  })

  return { scanned, updated, failed, ftsRebuilt }
}

async function getRecordById(
  table: { query: () => any },
  id: string,
  options: { includeEmbedding?: boolean } = {}
): Promise<MemoryRecord | null> {
  const outputFields = options.includeEmbedding
    ? [...OUTPUT_FIELDS, 'embedding']
    : OUTPUT_FIELDS

  const rows = await table
    .query()
    .where(`id = '${escapeFilterValue(id)}'`)
    .select(outputFields)
    .limit(1)
    .toArray()

  if (!rows || rows.length === 0) return null
  return parseRecordFromRow(rows[0] as Record<string, unknown>)
}
