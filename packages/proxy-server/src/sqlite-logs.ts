import type { Database } from 'bun:sqlite'
import {
  CONSOLIDATION_VERIFIER_POLICY_VERSION,
  CURRENTNESS_VERIFIER_POLICY_VERSION,
  DAY_MS,
  HOUR_MS,
  buildConsolidationDurableContentHash,
  buildConsolidationVerdictKey,
  buildConsolidationVerdictKeyFromMemberIds,
  buildCurrentnessDurableContentHash,
  buildCurrentnessVerdictKey,
  buildCurrentnessVerdictKeyFromMemberIds,
  coerceConsolidationNoMergeVerdict,
  coerceCurrentnessNoChangeVerdict,
  isPlainObject,
  isValidConsolidationNoMergeVerdict,
  isValidCurrentnessNoChangeVerdict,
  normalizeVerdictMemberIds,
  sha256Hex,
  systemClock,
  type Clock,
  type ConsolidationNoMergeVerdict,
  type ConsolidationVerdictMode,
  type CurrentnessNoChangeVerdict,
  type DiscoveryRecord,
  type ExtractionRun,
  type MaintenanceRun,
  type MemoryRecord,
  type RecordType,
  type RetrievalEvent,
  type RetrievalEventSource,
  type TokenUsageEvent,
  type TokenUsageRecorder,
  type VerdictCache
} from '@claude-memory/core'
import {
  computeExtractionRunDenormColumns,
  normalizeNullableProvider,
  normalizeNullableText
} from './analytics/helpers.js'
import { validateNamespace, type NamespaceDbPool } from './db.js'
import { clampSafeInt, clampSafeNonNegativeInt } from './sqlite-bm25.js'
import type { WireProvider } from './wire-types.js'

export const DEFAULT_PRUNED_SESSION_RETENTION_HOURS = 24
export const DEFAULT_SESSION_INJECTION_RETENTION_DAYS = 14
export const DEFAULT_SESSION_WATERMARK_RETENTION_DAYS = 30
export const DEFAULT_RETRIEVAL_TELEMETRY_RETENTION_DAYS = 30
export const DEFAULT_RETRIEVAL_EVENTS_RETENTION_DAYS = 30
export const DEFAULT_TOKEN_USAGE_RETENTION_DAYS = 90
export const DEFAULT_MAX_RETRIEVAL_TELEMETRY_ROWS = 10_000
export const DEFAULT_SESSION_HISTORY_RETENTION_DAYS = 90
export const DEFAULT_MAX_SESSION_HISTORY_ROWS = 2_000
export const DEFAULT_SESSION_INJECTION_EVENTS_RETENTION_DAYS = 30
export const DEFAULT_MAX_SESSION_INJECTION_EVENTS_ROWS = 10_000
export const DEFAULT_DAILY_SNAPSHOTS_RETENTION_DAYS = 180
export const DEFAULT_RERANK_CAPTURES_RETENTION_DAYS = 14
export const DEFAULT_MAX_RERANK_CAPTURES_ROWS = 1_500

export interface RetentionPruneOptions {
  prunedSessionRetentionHours?: number
  sessionInjectionRetentionDays?: number
  sessionWatermarkRetentionDays?: number
  retrievalTelemetryRetentionDays?: number
  retrievalEventsRetentionDays?: number
  tokenUsageRetentionDays?: number
  maxRetrievalTelemetryRows?: number
  rerankCapturesRetentionDays?: number
  maxRerankCapturesRows?: number
}

export interface RetentionPruneResult {
  prunedSessionsDeleted: number
  sessionInjectionsDeleted: number
  sessionWatermarksDeleted: number
  retrievalTelemetryDeleted: number
  retrievalEventsDeleted: number
  tokenUsageEventsDeleted: number
  sessionHistoryDeleted: number
  sessionVerdictsDeleted: number
  sessionInjectionEventsDeleted: number
  dailySnapshotsDeleted: number
  rerankCapturesDeleted: number
}

/**
 * Prunes aged rows from `active_sessions` (pruned rows past 24h) and append-only/history
 * tables (`session_injections`, `session_extraction_watermarks`, `retrieval_telemetry`,
 * `retrieval_events`, `token_usage_events`, `session_history`, `session_memory_verdicts`,
 * `session_injection_events`, `daily_stats_snapshots`) so per-namespace SQLite files stay
 * bounded under long-running operation.
 *
 * Preserves `session_injections`, `session_extraction_watermarks`, and `session_history` rows
 * for any session still present in `active_sessions`.
 */
export function pruneRetentionData(
  db: Database,
  nowMs: number,
  options: RetentionPruneOptions = {}
): RetentionPruneResult {
  const now = clampSafeInt(nowMs, 0)
  const prunedSessionHours = Math.max(
    1,
    options.prunedSessionRetentionHours ?? DEFAULT_PRUNED_SESSION_RETENTION_HOURS
  )
  const injDays = Math.max(1, options.sessionInjectionRetentionDays ?? DEFAULT_SESSION_INJECTION_RETENTION_DAYS)
  const wmDays = Math.max(1, options.sessionWatermarkRetentionDays ?? DEFAULT_SESSION_WATERMARK_RETENTION_DAYS)
  const telDays = Math.max(1, options.retrievalTelemetryRetentionDays ?? DEFAULT_RETRIEVAL_TELEMETRY_RETENTION_DAYS)
  const evDays = Math.max(1, options.retrievalEventsRetentionDays ?? DEFAULT_RETRIEVAL_EVENTS_RETENTION_DAYS)
  const tokDays = Math.max(1, options.tokenUsageRetentionDays ?? DEFAULT_TOKEN_USAGE_RETENTION_DAYS)
  const maxTelRows = Math.max(0, Math.trunc(options.maxRetrievalTelemetryRows ?? DEFAULT_MAX_RETRIEVAL_TELEMETRY_ROWS))
  const histDays = DEFAULT_SESSION_HISTORY_RETENTION_DAYS
  const maxHistRows = DEFAULT_MAX_SESSION_HISTORY_ROWS
  const injEvDays = DEFAULT_SESSION_INJECTION_EVENTS_RETENTION_DAYS
  const maxInjEvRows = DEFAULT_MAX_SESSION_INJECTION_EVENTS_ROWS
  const snapDays = DEFAULT_DAILY_SNAPSHOTS_RETENTION_DAYS
  const capDays = Math.max(1, options.rerankCapturesRetentionDays ?? DEFAULT_RERANK_CAPTURES_RETENTION_DAYS)
  const maxCapRows = Math.max(0, Math.trunc(options.maxRerankCapturesRows ?? DEFAULT_MAX_RERANK_CAPTURES_ROWS))

  const prunedSessionCutoff = clampSafeInt(now - prunedSessionHours * HOUR_MS, 0)
  const injCutoff = clampSafeInt(now - injDays * DAY_MS, 0)
  const wmCutoff = clampSafeInt(now - wmDays * DAY_MS, 0)
  const telCutoff = clampSafeInt(now - telDays * DAY_MS, 0)
  const evCutoff = clampSafeInt(now - evDays * DAY_MS, 0)
  const tokCutoff = clampSafeInt(now - tokDays * DAY_MS, 0)
  const histCutoff = clampSafeInt(now - histDays * DAY_MS, 0)
  const injEvCutoff = clampSafeInt(now - injEvDays * DAY_MS, 0)
  const snapCutoff = clampSafeInt(now - snapDays * DAY_MS, 0)
  const capCutoff = clampSafeInt(now - capDays * DAY_MS, 0)

  const result: RetentionPruneResult = {
    prunedSessionsDeleted: 0,
    sessionInjectionsDeleted: 0,
    sessionWatermarksDeleted: 0,
    retrievalTelemetryDeleted: 0,
    retrievalEventsDeleted: 0,
    tokenUsageEventsDeleted: 0,
    sessionHistoryDeleted: 0,
    sessionVerdictsDeleted: 0,
    sessionInjectionEventsDeleted: 0,
    dailySnapshotsDeleted: 0,
    rerankCapturesDeleted: 0
  }

  const tx = db.transaction(() => {
    result.prunedSessionsDeleted = db.run(
      `DELETE FROM active_sessions
       WHERE pruned_at IS NOT NULL
         AND events_json = '[]'
         AND last_seen_at < ?`,
      prunedSessionCutoff
    ).changes

    result.sessionInjectionsDeleted = db.run(
      `DELETE FROM session_injections
       WHERE created_at < ?
         AND NOT EXISTS (
           SELECT 1 FROM active_sessions a
           WHERE a.session_id = session_injections.session_id
             AND a.provider = session_injections.provider
         )`,
      injCutoff
    ).changes

    result.sessionWatermarksDeleted = db.run(
      `DELETE FROM session_extraction_watermarks
       WHERE updated_at < ?
         AND NOT EXISTS (
           SELECT 1 FROM active_sessions a
           WHERE a.session_id = session_extraction_watermarks.session_id
             AND a.provider = session_extraction_watermarks.provider
         )`,
      wmCutoff
    ).changes

    let telDeleted = db.run('DELETE FROM retrieval_telemetry WHERE timestamp < ?', telCutoff).changes
    if (maxTelRows > 0) {
      telDeleted += db.run(
        `DELETE FROM retrieval_telemetry
         WHERE id NOT IN (
           SELECT id FROM retrieval_telemetry
           ORDER BY timestamp DESC, id DESC
           LIMIT ?
         )`,
        maxTelRows
      ).changes
    }
    result.retrievalTelemetryDeleted = telDeleted

    result.retrievalEventsDeleted = db.run(
      'DELETE FROM retrieval_events WHERE timestamp < ?',
      evCutoff
    ).changes

    result.tokenUsageEventsDeleted = db.run(
      'DELETE FROM token_usage_events WHERE timestamp < ?',
      tokCutoff
    ).changes

    let histDeleted = db.run(
      `DELETE FROM session_history
       WHERE last_activity_at < ?
         AND NOT EXISTS (
           SELECT 1 FROM active_sessions a
           WHERE a.session_id = session_history.session_id
             AND a.provider = session_history.provider
         )`,
      histCutoff
    ).changes
    if (maxHistRows > 0) {
      histDeleted += db.run(
        `DELETE FROM session_history
         WHERE rowid NOT IN (
           SELECT rowid FROM session_history
           ORDER BY last_activity_at DESC, session_id ASC
           LIMIT ?
         )
         AND NOT EXISTS (
           SELECT 1 FROM active_sessions a
           WHERE a.session_id = session_history.session_id
             AND a.provider = session_history.provider
         )`,
        maxHistRows
      ).changes
    }
    result.sessionHistoryDeleted = histDeleted

    result.sessionVerdictsDeleted = db.run(
      `DELETE FROM session_memory_verdicts
       WHERE NOT EXISTS (
         SELECT 1 FROM session_history h
         WHERE h.session_id = session_memory_verdicts.session_id
           AND h.provider = session_memory_verdicts.provider
       )`
    ).changes

    let injEvDeleted = db.run(
      'DELETE FROM session_injection_events WHERE created_at < ?',
      injEvCutoff
    ).changes
    if (maxInjEvRows > 0) {
      injEvDeleted += db.run(
        `DELETE FROM session_injection_events
         WHERE id NOT IN (
           SELECT id FROM session_injection_events
           ORDER BY created_at DESC, id DESC
           LIMIT ?
         )`,
        maxInjEvRows
      ).changes
    }
    result.sessionInjectionEventsDeleted = injEvDeleted

    result.dailySnapshotsDeleted = db.run(
      'DELETE FROM daily_stats_snapshots WHERE timestamp < ?',
      snapCutoff
    ).changes

    const hasRerankCaptures = db
      .query<{ name: string }, []>(
        `SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'rerank_captures'`
      )
      .get()
    if (hasRerankCaptures) {
      let capDeleted = db.run('DELETE FROM rerank_captures WHERE timestamp < ?', capCutoff).changes
      if (maxCapRows > 0) {
        capDeleted += db.run(
          `DELETE FROM rerank_captures
           WHERE id NOT IN (
             SELECT id FROM rerank_captures
             ORDER BY timestamp DESC, id DESC
             LIMIT ?
           )`,
          maxCapRows
        ).changes
      }
      result.rerankCapturesDeleted = capDeleted
    }
  })
  tx.immediate()

  return result
}

interface VerdictRow {
  cache_key: string
  kind: string
  mode: string | null
  policy_version: string
  durable_content_hash: string
  checked_at: number
  payload_json: string
}

export class SqliteVerdictCache implements VerdictCache {
  readonly namespace: string
  private readonly dbPool: NamespaceDbPool
  private readonly clock: Clock

  constructor(options: { namespace: string; dbPool: NamespaceDbPool; clock?: Clock }) {
    this.namespace = validateNamespace(options.namespace)
    this.dbPool = options.dbPool
    this.clock = options.clock ?? systemClock
  }

  loadConsolidationNoMerge(
    mode: ConsolidationVerdictMode,
    records: MemoryRecord[],
    options: { backoffDays: number; dryRun: boolean }
  ): { reason: string } | null {
    const memberIds = normalizeVerdictMemberIds(records)
    if (memberIds.length < 2) return null

    const db = this.dbPool.getDb(this.namespace)
    const key = buildConsolidationVerdictKey(mode, records, sha256Hex)
    const row = db
      .query<VerdictRow, [string]>(
        `SELECT cache_key, kind, mode, policy_version, durable_content_hash, checked_at, payload_json
         FROM verdict_cache
         WHERE cache_key = ? AND kind = 'consolidation'`
      )
      .get(key)
    if (!row) return null

    let parsed: unknown = null
    try {
      parsed = JSON.parse(row.payload_json)
    } catch {
      parsed = null
    }

    const verdict = coerceConsolidationNoMergeVerdict(parsed)
    if (!isValidConsolidationNoMergeVerdict(verdict, mode, records, options.backoffDays, this.clock.now(), sha256Hex)) {
      if (!options.dryRun) {
        db.run('DELETE FROM verdict_cache WHERE cache_key = ?', key)
      }
      return null
    }
    return { reason: verdict.reason }
  }

  saveConsolidationNoMerge(
    mode: ConsolidationVerdictMode,
    records: MemoryRecord[],
    reason: string,
    model: string,
    nowMs: number
  ): boolean {
    const memberIds = normalizeVerdictMemberIds(records)
    const normalizedReason = reason.trim()
    const normalizedModel = model.trim()
    if (memberIds.length < 2 || !normalizedReason || !normalizedModel) return false

    const checkedAt = clampSafeNonNegativeInt(nowMs, clampSafeNonNegativeInt(this.clock.now(), 0))
    const verdict: ConsolidationNoMergeVerdict = {
      mode,
      memberIds,
      durableContentHash: buildConsolidationDurableContentHash(records, sha256Hex),
      reason: normalizedReason,
      checkedAt,
      model: normalizedModel,
      policyVersion: CONSOLIDATION_VERIFIER_POLICY_VERSION
    }
    const key = buildConsolidationVerdictKey(mode, records, sha256Hex)
    const db = this.dbPool.getDb(this.namespace)
    db.run(
      `INSERT OR REPLACE INTO verdict_cache (
        cache_key, kind, mode, policy_version, durable_content_hash, checked_at, payload_json
      ) VALUES (?, 'consolidation', ?, ?, ?, ?, ?)`,
      key,
      mode,
      CONSOLIDATION_VERIFIER_POLICY_VERSION,
      verdict.durableContentHash,
      checkedAt,
      JSON.stringify(verdict)
    )
    return true
  }

  cleanupConsolidationNoMerge(backoffDays: number): number {
    const db = this.dbPool.getDb(this.namespace)
    const now = this.clock.now()
    const backoffMs = Math.max(1, backoffDays) * DAY_MS
    const rows = db
      .query<VerdictRow, []>(
        `SELECT cache_key, kind, mode, policy_version, durable_content_hash, checked_at, payload_json
         FROM verdict_cache WHERE kind = 'consolidation'`
      )
      .all()

    let deleted = 0
    const deleteStmt = db.query('DELETE FROM verdict_cache WHERE cache_key = ?')
    for (const row of rows) {
      let parsed: unknown = null
      try {
        parsed = JSON.parse(row.payload_json)
      } catch {
        parsed = null
      }
      const verdict = coerceConsolidationNoMergeVerdict(parsed)
      const validKey = verdict
        ? buildConsolidationVerdictKeyFromMemberIds(verdict.mode, verdict.memberIds, sha256Hex) === row.cache_key
        : false
      const shouldDelete = !verdict
        || verdict.policyVersion !== CONSOLIDATION_VERIFIER_POLICY_VERSION
        || !validKey
        || verdict.checkedAt + backoffMs <= now
      if (shouldDelete) {
        deleted += deleteStmt.run(row.cache_key).changes
      }
    }
    return deleted
  }

  loadCurrentnessNoChange(
    records: DiscoveryRecord[],
    options: { backoffDays: number; dryRun: boolean }
  ): boolean {
    const memberIds = normalizeVerdictMemberIds(records)
    if (memberIds.length < 2) return false

    const db = this.dbPool.getDb(this.namespace)
    const key = buildCurrentnessVerdictKey(records, sha256Hex)
    const row = db
      .query<VerdictRow, [string]>(
        `SELECT cache_key, kind, mode, policy_version, durable_content_hash, checked_at, payload_json
         FROM verdict_cache
         WHERE cache_key = ? AND kind = 'currentness'`
      )
      .get(key)
    if (!row) return false

    let parsed: unknown = null
    try {
      parsed = JSON.parse(row.payload_json)
    } catch {
      parsed = null
    }

    const verdict = coerceCurrentnessNoChangeVerdict(parsed)
    if (!isValidCurrentnessNoChangeVerdict(verdict, records, options.backoffDays, this.clock.now(), sha256Hex)) {
      if (!options.dryRun) {
        db.run('DELETE FROM verdict_cache WHERE cache_key = ?', key)
      }
      return false
    }
    return true
  }

  saveCurrentnessNoChange(
    records: DiscoveryRecord[],
    model: string,
    nowMs: number
  ): boolean {
    const memberIds = normalizeVerdictMemberIds(records)
    const normalizedModel = model.trim()
    if (memberIds.length < 2 || !normalizedModel) return false

    const checkedAt = clampSafeNonNegativeInt(nowMs, clampSafeNonNegativeInt(this.clock.now(), 0))
    const verdict: CurrentnessNoChangeVerdict = {
      memberIds,
      durableContentHash: buildCurrentnessDurableContentHash(records, sha256Hex),
      checkedAt,
      model: normalizedModel,
      policyVersion: CURRENTNESS_VERIFIER_POLICY_VERSION
    }
    const key = buildCurrentnessVerdictKey(records, sha256Hex)
    const db = this.dbPool.getDb(this.namespace)
    db.run(
      `INSERT OR REPLACE INTO verdict_cache (
        cache_key, kind, mode, policy_version, durable_content_hash, checked_at, payload_json
      ) VALUES (?, 'currentness', NULL, ?, ?, ?, ?)`,
      key,
      CURRENTNESS_VERIFIER_POLICY_VERSION,
      verdict.durableContentHash,
      checkedAt,
      JSON.stringify(verdict)
    )
    return true
  }

  cleanupCurrentnessNoChange(backoffDays: number): number {
    const db = this.dbPool.getDb(this.namespace)
    const now = this.clock.now()
    const backoffMs = Math.max(1, backoffDays) * DAY_MS
    const rows = db
      .query<VerdictRow, []>(
        `SELECT cache_key, kind, mode, policy_version, durable_content_hash, checked_at, payload_json
         FROM verdict_cache WHERE kind = 'currentness'`
      )
      .all()

    let deleted = 0
    const deleteStmt = db.query('DELETE FROM verdict_cache WHERE cache_key = ?')
    for (const row of rows) {
      let parsed: unknown = null
      try {
        parsed = JSON.parse(row.payload_json)
      } catch {
        parsed = null
      }
      const verdict = coerceCurrentnessNoChangeVerdict(parsed)
      const validKey = verdict
        ? buildCurrentnessVerdictKeyFromMemberIds(verdict.memberIds, sha256Hex) === row.cache_key
        : false
      const shouldDelete = !verdict
        || verdict.policyVersion !== CURRENTNESS_VERIFIER_POLICY_VERSION
        || !validKey
        || verdict.checkedAt + backoffMs <= now
      if (shouldDelete) {
        deleted += deleteStmt.run(row.cache_key).changes
      }
    }
    return deleted
  }
}

export class SqliteTokenUsageRecorder implements TokenUsageRecorder {
  readonly namespace: string
  private readonly dbPool: NamespaceDbPool

  constructor(options: { namespace: string; dbPool: NamespaceDbPool }) {
    this.namespace = validateNamespace(options.namespace)
    this.dbPool = options.dbPool
  }

  record(event: TokenUsageEvent): void {
    const db = this.dbPool.getDb(this.namespace)
    db.run(
      `INSERT INTO token_usage_events (
        timestamp, source, model, session_id, run_id,
        input_tokens, output_tokens, cache_creation_input_tokens, cache_read_input_tokens
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      clampSafeInt(event.timestamp, 0),
      event.source,
      event.model,
      event.sessionId ?? null,
      event.runId ?? null,
      clampSafeNonNegativeInt(event.inputTokens, 0),
      clampSafeNonNegativeInt(event.outputTokens, 0),
      clampSafeNonNegativeInt(event.cacheCreationInputTokens, 0),
      clampSafeNonNegativeInt(event.cacheReadInputTokens, 0)
    )
  }
}

export class SqliteRetrievalEventSource implements RetrievalEventSource {
  readonly namespace: string
  private readonly dbPool: NamespaceDbPool
  private readonly clock: Clock

  constructor(options: { namespace: string; dbPool: NamespaceDbPool; clock?: Clock }) {
    this.namespace = validateNamespace(options.namespace)
    this.dbPool = options.dbPool
    this.clock = options.clock ?? systemClock
  }

  recordEvents(events: RetrievalEvent[]): void {
    if (events.length === 0) return
    const db = this.dbPool.getDb(this.namespace)
    const tx = db.transaction(() => {
      const stmt = db.query(
        `INSERT INTO retrieval_events (id, type, timestamp, group_id, co_injected_ids_json)
         VALUES (?, ?, ?, ?, ?)`
      )
      for (const event of events) {
        stmt.run(
          event.id,
          event.type ?? null,
          clampSafeInt(event.timestamp, 0),
          event.groupId ?? null,
          event.coInjectedIds ? JSON.stringify(event.coInjectedIds) : null
        )
      }
    })
    tx.immediate()
  }

  listEvents(days: number): RetrievalEvent[] {
    const db = this.dbPool.getDb(this.namespace)
    const safeDays = Number.isFinite(days) ? Math.max(0, days) : 0
    const cutoff = clampSafeInt(this.clock.now() - safeDays * DAY_MS, 0)
    const rows = db
      .query<{
        id: string
        type: string | null
        timestamp: number
        group_id: string | null
        co_injected_ids_json: string | null
      }, [number]>(
        `SELECT id, type, timestamp, group_id, co_injected_ids_json
         FROM retrieval_events
         WHERE timestamp >= ?
         ORDER BY timestamp ASC, seq ASC`
      )
      .all(cutoff)

    return rows.map(row => {
      let coInjectedIds: string[] | undefined
      if (row.co_injected_ids_json) {
        try {
          const parsed = JSON.parse(row.co_injected_ids_json)
          if (Array.isArray(parsed)) {
            coInjectedIds = parsed.filter((v): v is string => typeof v === 'string')
          }
        } catch {
          // ignore malformed JSON
        }
      }
      return {
        id: row.id,
        ...(row.type ? { type: row.type as RecordType } : {}),
        timestamp: row.timestamp,
        ...(row.group_id ? { groupId: row.group_id } : {}),
        ...(coInjectedIds ? { coInjectedIds } : {})
      }
    })
  }
}

export class SqliteExtractionRunStore {
  readonly namespace: string
  private readonly dbPool: NamespaceDbPool
  private readonly clock: Clock

  constructor(options: { namespace: string; dbPool: NamespaceDbPool; clock?: Clock }) {
    this.namespace = validateNamespace(options.namespace)
    this.dbPool = options.dbPool
    this.clock = options.clock ?? systemClock
  }

  saveRun(
    run: ExtractionRun,
    meta?: { provider?: WireProvider; project?: string | null }
  ): void {
    const db = this.dbPool.getDb(this.namespace)
    const provider = normalizeNullableProvider(meta?.provider)
    const project = normalizeNullableText(meta?.project)
    const denorm = computeExtractionRunDenormColumns(run)
    db.run(
      `INSERT OR REPLACE INTO extraction_runs (
        run_id, session_id, timestamp, record_count, duration_ms, payload_json,
        provider, project, status, created_count, updated_count, skipped_count, total_tokens
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      run.runId,
      run.sessionId,
      clampSafeInt(run.timestamp, 0),
      clampSafeNonNegativeInt(run.recordCount, 0),
      clampSafeNonNegativeInt(run.duration, 0),
      JSON.stringify(run),
      provider,
      project,
      denorm.status,
      denorm.createdCount,
      denorm.updatedCount,
      denorm.skippedCount,
      denorm.totalTokens
    )
  }

  cleanupOldRuns(retentionDays: number): number {
    if (!Number.isFinite(retentionDays)) return 0
    const db = this.dbPool.getDb(this.namespace)
    const cutoff = clampSafeInt(this.clock.now() - Math.max(0, retentionDays) * DAY_MS, 0)
    const res = db.run('DELETE FROM extraction_runs WHERE timestamp < ?', cutoff)
    return res.changes
  }
}

export class SqliteMaintenanceRunStore {
  readonly namespace: string
  private readonly dbPool: NamespaceDbPool
  private readonly clock: Clock

  constructor(options: { namespace: string; dbPool: NamespaceDbPool; clock?: Clock }) {
    this.namespace = validateNamespace(options.namespace)
    this.dbPool = options.dbPool
    this.clock = options.clock ?? systemClock
  }

  saveRun(run: MaintenanceRun): void {
    const db = this.dbPool.getDb(this.namespace)
    db.run(
      `INSERT OR REPLACE INTO maintenance_runs (
        run_id, timestamp, dry_run, trigger, duration_ms, has_errors, payload_json
      ) VALUES (?, ?, ?, ?, ?, ?, ?)`,
      run.runId,
      clampSafeInt(run.timestamp, 0),
      run.dryRun ? 1 : 0,
      run.trigger,
      clampSafeNonNegativeInt(run.duration, 0),
      run.hasErrors ? 1 : 0,
      JSON.stringify(run)
    )
  }

  getLastRun(
    options: {
      excludeDryRun?: boolean
      fullOnly?: boolean
      minOperations?: number
      excludeAllFailed?: boolean
    } = {}
  ): MaintenanceRun | null {
    const db = this.dbPool.getDb(this.namespace)
    const minOperations = options.minOperations ?? (options.fullOnly ? 2 : 0)
    const excludeAllFailed = options.excludeAllFailed ?? Boolean(options.excludeDryRun || options.fullOnly)
    const sql = options.excludeDryRun
      ? `SELECT payload_json FROM maintenance_runs WHERE dry_run = 0 ORDER BY timestamp DESC, rowid DESC LIMIT 50`
      : `SELECT payload_json FROM maintenance_runs ORDER BY timestamp DESC, rowid DESC LIMIT 50`
    const rows = db.query<{ payload_json: string }, []>(sql).all()

    for (const row of rows) {
      try {
        const parsed = JSON.parse(row.payload_json) as unknown
        if (!isPlainObject(parsed) || typeof parsed.runId !== 'string') continue
        const run = parsed as unknown as MaintenanceRun
        if (options.excludeDryRun && run.dryRun) continue
        const opCount = Array.isArray(run.operations) ? run.operations.length : 0
        if (minOperations > 0 && opCount < minOperations) continue
        if (
          excludeAllFailed
          && opCount > 0
          && typeof run.summary?.operationsFailed === 'number'
          && run.summary.operationsFailed >= opCount
        ) {
          continue
        }
        return run
      } catch {
        // skip malformed payload
      }
    }
    return null
  }

  cleanupOldRuns(retentionDays: number): number {
    if (!Number.isFinite(retentionDays)) return 0
    const db = this.dbPool.getDb(this.namespace)
    const cutoff = clampSafeInt(this.clock.now() - Math.max(0, retentionDays) * DAY_MS, 0)
    const res = db.run('DELETE FROM maintenance_runs WHERE timestamp < ?', cutoff)
    return res.changes
  }
}

export interface RetrievalTelemetryRecord {
  id?: number
  timestamp: number
  sessionId?: string
  project?: string
  pipeline: string
  status: string
  injectedCount: number
  totalMs: number
  payload: Record<string, unknown>
}

export class SqliteRetrievalTelemetryStore {
  readonly namespace: string
  private readonly dbPool: NamespaceDbPool

  constructor(options: { namespace: string; dbPool: NamespaceDbPool }) {
    this.namespace = validateNamespace(options.namespace)
    this.dbPool = options.dbPool
  }

  record(entry: Omit<RetrievalTelemetryRecord, 'id'>): void {
    const db = this.dbPool.getDb(this.namespace)
    db.run(
      `INSERT INTO retrieval_telemetry (
        timestamp, session_id, project, pipeline, status, injected_count, total_ms, payload_json
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
      clampSafeInt(entry.timestamp, 0),
      entry.sessionId ?? null,
      entry.project ?? null,
      entry.pipeline,
      entry.status,
      clampSafeNonNegativeInt(entry.injectedCount, 0),
      clampSafeNonNegativeInt(entry.totalMs, 0),
      JSON.stringify(entry.payload ?? {})
    )
  }

  listRecent(limit: number = 100): RetrievalTelemetryRecord[] {
    const resolvedLimit = clampSafeNonNegativeInt(limit, 0)
    if (resolvedLimit <= 0) return []
    const db = this.dbPool.getDb(this.namespace)
    const rows = db
      .query<{
        id: number
        timestamp: number
        session_id: string | null
        project: string | null
        pipeline: string
        status: string
        injected_count: number
        total_ms: number
        payload_json: string
      }, [number]>(
        `SELECT id, timestamp, session_id, project, pipeline, status, injected_count, total_ms, payload_json
         FROM retrieval_telemetry
         ORDER BY timestamp DESC, id DESC
         LIMIT ?`
      )
      .all(resolvedLimit)

    return rows.map(row => {
      let payload: Record<string, unknown> = {}
      try {
        const parsed = JSON.parse(row.payload_json) as unknown
        if (isPlainObject(parsed)) {
          payload = parsed
        }
      } catch {
        // fallback empty payload
      }
      return {
        id: row.id,
        timestamp: row.timestamp,
        ...(row.session_id ? { sessionId: row.session_id } : {}),
        ...(row.project ? { project: row.project } : {}),
        pipeline: row.pipeline,
        status: row.status,
        injectedCount: row.injected_count,
        totalMs: row.total_ms,
        payload
      }
    })
  }
}

export interface RerankCaptureRecord {
  id?: number
  timestamp: number
  sessionId?: string
  provider?: WireProvider
  project?: string
  rerankOutcome?: string
  servingToken?: string
  candidateCount: number
  selectedCount: number
  durationMs: number
  remainingBudgetMs?: number
  payload: Record<string, unknown>
}

export class SqliteRerankCaptureStore {
  readonly namespace: string
  private readonly dbPool: NamespaceDbPool

  constructor(options: { namespace: string; dbPool: NamespaceDbPool }) {
    this.namespace = validateNamespace(options.namespace)
    this.dbPool = options.dbPool
  }

  record(entry: Omit<RerankCaptureRecord, 'id'>): void {
    const db = this.dbPool.getDb(this.namespace)
    db.run(
      `INSERT INTO rerank_captures (
        timestamp, session_id, provider, project, rerank_outcome, serving_token,
        candidate_count, selected_count, duration_ms, remaining_budget_ms, payload_json
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      clampSafeInt(entry.timestamp, 0),
      entry.sessionId ?? null,
      normalizeNullableProvider(entry.provider),
      normalizeNullableText(entry.project),
      normalizeNullableText(entry.rerankOutcome),
      normalizeNullableText(entry.servingToken),
      clampSafeNonNegativeInt(entry.candidateCount, 0),
      clampSafeNonNegativeInt(entry.selectedCount, 0),
      clampSafeNonNegativeInt(entry.durationMs, 0),
      typeof entry.remainingBudgetMs === 'number' && Number.isFinite(entry.remainingBudgetMs)
        ? Math.trunc(entry.remainingBudgetMs)
        : null,
      JSON.stringify(entry.payload ?? {})
    )
  }

  listRecent(limit: number = 100): RerankCaptureRecord[] {
    const resolvedLimit = clampSafeNonNegativeInt(limit, 0)
    if (resolvedLimit <= 0) return []
    const db = this.dbPool.getDb(this.namespace)
    const rows = db
      .query<{
        id: number
        timestamp: number
        session_id: string | null
        provider: string | null
        project: string | null
        rerank_outcome: string | null
        serving_token: string | null
        candidate_count: number
        selected_count: number
        duration_ms: number
        remaining_budget_ms: number | null
        payload_json: string
      }, [number]>(
        `SELECT id, timestamp, session_id, provider, project, rerank_outcome, serving_token,
                candidate_count, selected_count, duration_ms, remaining_budget_ms, payload_json
         FROM rerank_captures
         ORDER BY timestamp DESC, id DESC
         LIMIT ?`
      )
      .all(resolvedLimit)

    return rows.map(row => {
      let payload: Record<string, unknown> = {}
      try {
        const parsed = JSON.parse(row.payload_json) as unknown
        if (isPlainObject(parsed)) {
          payload = parsed
        }
      } catch {
        // fallback empty payload
      }
      return {
        id: row.id,
        timestamp: row.timestamp,
        ...(row.session_id ? { sessionId: row.session_id } : {}),
        ...(row.provider ? { provider: row.provider as WireProvider } : {}),
        ...(row.project ? { project: row.project } : {}),
        ...(row.rerank_outcome ? { rerankOutcome: row.rerank_outcome } : {}),
        ...(row.serving_token ? { servingToken: row.serving_token } : {}),
        candidateCount: row.candidate_count,
        selectedCount: row.selected_count,
        durationMs: row.duration_ms,
        ...(row.remaining_budget_ms !== null ? { remainingBudgetMs: row.remaining_budget_ms } : {}),
        payload
      }
    })
  }
}
