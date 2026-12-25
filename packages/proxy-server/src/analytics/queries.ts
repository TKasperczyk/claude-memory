import type { Database, SQLQueryBindings } from 'bun:sqlite'
import {
  DAY_MS,
  GLOBAL_STATS_PROJECT_LABEL,
  collectExtractionWarnings,
  emptyMaintenanceRunSummary,
  getRunStatus,
  isPlainObject,
  startOfDayUtc,
  systemClock,
  isTeamRecordId,
  toDateKeyUtc,
  type ExtractionRecordSummary,
  type ExtractionRun,
  type MaintenanceRun,
  type MaintenanceRunSummary,
  type MaintenanceTrigger,
  type MemoryRecord,
  type RecordScope,
  type RecordType
} from '@claude-memory/core'
import {
  buildProjectFilterSql,
  clampSafeInt,
  clampSafeNonNegativeInt,
  escapeSqlLike
} from '../sqlite-bm25.js'
import {
  BASE_SELECT_SQL,
  computeMemoryStats,
  hydrateMemoryRowFromDb,
  loadMemoryRecordsByIds,
  type ExtendedMemoryStats,
  type StoredMemoryRow
} from '../sqlite-memory-store.js'
import type { PersistedNamespaceSettings } from '../sqlite-settings.js'
import {
  clientToProvider,
  computeEffectiveVerdict,
  extractProjectDisplayName,
  finiteOrNull,
  formatMeRecordPayload,
  formatReadableMemory,
  normalizeInjectionStatus,
  normalizeNullableProvider,
  normalizeNullableScope,
  normalizeNullableText,
  normalizeNullableVerdict,
  normalizeProvider,
  normalizeRecordType,
  providerToClient,
  readStoredHumanPromptPreview,
  sanitizePreviewText,
  stripTypePrefix,
  truncateAtWord
} from './helpers.js'
import type {
  ExtractionRunDetailItem,
  ExtractionRunDetailResponse,
  ExtractionRunSummaryItem,
  ExtractionRunTokenUsageSummary,
  GetMemoryOverviewParams,
  GetSessionDetailParams,
  ListExtractionRunsOptions,
  ListExtractionRunsResponse,
  ListMaintenanceRunsOptions,
  ListMaintenanceRunsResponse,
  ListSessionsOptions,
  ListSessionsResponse,
  MaintenanceRunOperationResultItem,
  MaintenanceRunSummaryItem,
  MeRecordPayload,
  MemoryOverviewResponse,
  OverviewBreakdowns,
  OverviewHealth,
  OverviewTimeseriesPoint,
  OverviewTopHelpfulItem,
  RecentMemoryItem,
  SessionDetailResponse,
  SessionExtractedRecordItem,
  SessionInjectedMemoryItem,
  SessionInjectionEventItem,
  SessionInjectionMatchItem,
  SessionSummaryItem
} from './types.js'

const OVERVIEW_SNAPSHOT_THROTTLE_MS = 15 * 60 * 1000
const DEFAULT_OVERVIEW_DAYS = 30
const MIN_OVERVIEW_DAYS = 7
const MAX_OVERVIEW_DAYS = 90
const DEFAULT_TOP_HELPFUL_LIMIT = 6
const DEFAULT_RECENT_MEMORIES_LIMIT = 8
const DEFAULT_SESSION_EVENTS_LIMIT = 200
const DEFAULT_SESSION_RUNS_LIMIT = 50

const SIDECAR_WARNING_OPTIONS = {
  providerLabel: 'API',
  authHint: 'Check your API key in Settings.',
  internalErrorHint: '',
  includeCollectionLockFlag: false
} as const

const ACTIVE_SESSION_EXISTS_SQL = `EXISTS (
  SELECT 1 FROM active_sessions a
  WHERE a.session_id = h.session_id
    AND a.provider = h.provider
    AND NOT (a.pruned_at IS NOT NULL AND a.events_json = '[]')
)`

const SESSION_HAS_ACTIVITY_SQL =
  '(h.injection_event_count > 0 OR h.unique_injected_count > 0 OR h.extracted_count > 0)'

const SESSION_HISTORY_SELECT_SQL = `
  h.session_id, h.provider, h.project, h.cwd, h.first_prompt,
  h.created_at, h.last_activity_at,
  CASE WHEN ${ACTIVE_SESSION_EXISTS_SQL} THEN 1 ELSE 0 END AS is_active,
  h.turn_count, h.prompt_eval_count, h.injection_event_count,
  h.prompt_injection_count, h.failure_injection_count,
  h.unique_injected_count, h.helpful_count, h.unhelpful_count, h.rated_count,
  h.extracted_count, h.extraction_run_count, h.compaction_count,
  h.last_status, h.last_extracted_at
`

const EXTRACTION_RUN_WITH_HIST_SELECT_SQL = `
  e.run_id, e.session_id, e.timestamp, e.record_count, e.duration_ms,
  e.payload_json, e.provider, e.project,
  (
    SELECT h.provider FROM session_history h
    WHERE h.session_id = e.session_id
    ORDER BY h.last_activity_at DESC LIMIT 1
  ) AS hist_provider,
  (
    SELECT h.project FROM session_history h
    WHERE h.session_id = e.session_id AND h.project IS NOT NULL
    ORDER BY h.last_activity_at DESC LIMIT 1
  ) AS hist_project
`

// ---------------------------------------------------------------------------
// Daily stats snapshots
// ---------------------------------------------------------------------------

/**
 * Upserts the UTC day rollup row in `daily_stats_snapshots` reusing `storeStats`
 * (or `computeMemoryStats(db)` when omitted).
 * Returns `true` if written, `false` if skipped by `minIntervalMs` throttling.
 */
export function upsertDailyStatsSnapshot(
  db: Database,
  nowMs: number,
  options: { minIntervalMs?: number; storeStats?: ExtendedMemoryStats } = {}
): boolean {
  const now = clampSafeInt(nowMs, 0)
  const dayKey = toDateKeyUtc(now)
  const dayStart = startOfDayUtc(now)
  const minIntervalMs = options.minIntervalMs ?? 0

  if (minIntervalMs > 0) {
    const existing = db
      .query<{ updated_at: number }, [string]>(
        `SELECT updated_at FROM daily_stats_snapshots WHERE day_key = ?`
      )
      .get(dayKey)
    if (existing && now - existing.updated_at < minIntervalMs) {
      return false
    }
  }

  const stats = options.storeStats ?? computeMemoryStats(db)

  db.run(
    `INSERT INTO daily_stats_snapshots (
      day_key, timestamp, active_count, deprecated_count, total_count,
      avg_retrieval_count, avg_usage_count, avg_usage_ratio, by_type_json, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(day_key) DO UPDATE SET
      timestamp = excluded.timestamp,
      active_count = excluded.active_count,
      deprecated_count = excluded.deprecated_count,
      total_count = excluded.total_count,
      avg_retrieval_count = excluded.avg_retrieval_count,
      avg_usage_count = excluded.avg_usage_count,
      avg_usage_ratio = excluded.avg_usage_ratio,
      by_type_json = excluded.by_type_json,
      updated_at = excluded.updated_at`,
    dayKey,
    dayStart,
    stats.activeCount,
    stats.deprecatedCount,
    stats.totalCount,
    stats.avgRetrievalCount,
    stats.avgUsageCount,
    stats.avgUsageRatio,
    JSON.stringify(stats.byType),
    now
  )

  return true
}

// ---------------------------------------------------------------------------
// Extraction & Maintenance formatters / queries
// ---------------------------------------------------------------------------

interface RawExtractionRunRow {
  run_id: string
  session_id: string
  timestamp: number
  record_count: number
  duration_ms: number
  payload_json: string
  provider: string | null
  project: string | null
  hist_provider?: string | null
  hist_project?: string | null
}

function parseExtractionRunRow(
  row: RawExtractionRunRow
): { parsed: ExtractionRun; summary: ExtractionRunSummaryItem; detail: ExtractionRunDetailItem } | null {
  let rawParsed: unknown
  try {
    rawParsed = JSON.parse(row.payload_json)
  } catch {
    return null
  }
  if (!isPlainObject(rawParsed)) return null

  const run = rawParsed as unknown as ExtractionRun
  const runId = typeof run.runId === 'string' && run.runId ? run.runId : row.run_id
  const sessionId = typeof run.sessionId === 'string' && run.sessionId ? run.sessionId : row.session_id
  const timestamp = Number.isFinite(run.timestamp) ? run.timestamp : row.timestamp
  const extractedRecordIds = Array.isArray(run.extractedRecordIds)
    ? run.extractedRecordIds.filter((v): v is string => typeof v === 'string' && v.length > 0)
    : []
  const updatedRecordIds = Array.isArray(run.updatedRecordIds)
    ? run.updatedRecordIds.filter((v): v is string => typeof v === 'string' && v.length > 0)
    : []
  const extractedRecords = Array.isArray(run.extractedRecords)
    ? (run.extractedRecords as ExtractionRecordSummary[])
    : []

  const normalizedRun: ExtractionRun = {
    ...run,
    runId,
    sessionId,
    timestamp,
    recordCount: Number.isFinite(run.recordCount) ? run.recordCount : row.record_count,
    extractedRecordIds,
    ...(updatedRecordIds.length > 0 ? { updatedRecordIds } : {}),
    ...(extractedRecords.length > 0 ? { extractedRecords } : {}),
    duration: Number.isFinite(run.duration) ? run.duration : row.duration_ms
  }

  const provider = normalizeNullableProvider(row.provider ?? row.hist_provider)
  const client = providerToClient(provider)
  const project = normalizeNullableText(row.project ?? row.hist_project)
  const status = getRunStatus(normalizedRun)

  let tokenUsage: ExtractionRunTokenUsageSummary | null = null
  if (normalizedRun.tokenUsage) {
    const inputTokens = clampSafeNonNegativeInt(normalizedRun.tokenUsage.inputTokens, 0)
    const outputTokens = clampSafeNonNegativeInt(normalizedRun.tokenUsage.outputTokens, 0)
    const cacheCreationInputTokens = clampSafeNonNegativeInt(
      normalizedRun.tokenUsage.cacheCreationInputTokens,
      0
    )
    const cacheReadInputTokens = clampSafeNonNegativeInt(
      normalizedRun.tokenUsage.cacheReadInputTokens,
      0
    )
    // Strictly inputTokens + outputTokens ONLY (cache fields are subsets of inputTokens).
    tokenUsage = {
      inputTokens,
      outputTokens,
      totalTokens: inputTokens + outputTokens,
      cacheCreationInputTokens,
      cacheReadInputTokens
    }
  }

  const summary: ExtractionRunSummaryItem = {
    runId,
    sessionId,
    provider,
    client,
    project,
    timestamp,
    status,
    recordCount: clampSafeNonNegativeInt(normalizedRun.recordCount, 0),
    createdCount: extractedRecordIds.length,
    updatedCount: updatedRecordIds.length,
    skippedCount: clampSafeNonNegativeInt(normalizedRun.skippedRecordCount ?? 0, 0),
    failedCount: clampSafeNonNegativeInt(normalizedRun.failedRecordCount ?? 0, 0),
    durationMs: clampSafeNonNegativeInt(normalizedRun.duration, 0),
    isIncremental: normalizedRun.isIncremental === true,
    flushReason:
      normalizedRun.flushReason === 'compaction'
      || normalizedRun.flushReason === 'idle'
      || normalizedRun.flushReason === 'marathon'
        ? normalizedRun.flushReason
        : null,
    skipReason:
      normalizedRun.skipReason === 'too_short' || normalizedRun.skipReason === 'no_records'
        ? normalizedRun.skipReason
        : null,
    firstPrompt: readStoredHumanPromptPreview(normalizedRun.firstPrompt, 240) || null,
    error: normalizedRun.error ?? null,
    tokenUsage
  }

  const detail: ExtractionRunDetailItem = {
    ...summary,
    extractedRecordIds,
    updatedRecordIds,
    extractedRecords
  }

  return { parsed: normalizedRun, summary, detail }
}

/**
 * Lists extraction runs with SQL-level status/session/days filtering, SQL KPI aggregation,
 * and SQL pagination using denormalized `extraction_runs` columns (P1-2a).
 */
export function listExtractionRuns(
  db: Database,
  namespace: string,
  options: ListExtractionRunsOptions = {}
): ListExtractionRunsResponse {
  const now = clampSafeInt(options.nowMs ?? systemClock.now(), 0)
  const limit = Math.max(1, Math.min(100, clampSafeNonNegativeInt(options.limit ?? 25, 25)))
  const offset = clampSafeNonNegativeInt(options.offset ?? 0, 0)
  const inProgressCount = clampSafeNonNegativeInt(options.inProgressCount ?? 0, 0)

  const clauses: string[] = ['e.status IS NOT NULL']
  const params: SQLQueryBindings[] = []

  const trimmedSid = options.sessionId?.trim() ?? ''
  if (trimmedSid.length > 0) {
    clauses.push(`lower(e.session_id) LIKE lower(?) ESCAPE '\\'`)
    params.push(`%${escapeSqlLike(trimmedSid)}%`)
  }
  if (typeof options.days === 'number' && Number.isFinite(options.days) && options.days > 0) {
    const cutoff = clampSafeInt(now - options.days * DAY_MS, 0)
    clauses.push('e.timestamp >= ?')
    params.push(cutoff)
  }
  const statusFilter = options.status && options.status !== 'all' ? options.status : null
  if (statusFilter) {
    clauses.push('e.status = ?')
    params.push(statusFilter)
  }

  const whereSql = `WHERE ${clauses.join(' AND ')}`

  const aggRow = db
    .query<
      {
        total_runs: number
        completed_runs: number | null
        failed_runs: number | null
        skipped_runs: number | null
        total_created: number | null
        total_updated: number | null
        total_skipped: number | null
        total_tokens: number | null
        total_duration_ms: number | null
      },
      SQLQueryBindings[]
    >(
      `SELECT
        COUNT(*) AS total_runs,
        SUM(CASE WHEN e.status IN ('completed', 'partial') THEN 1 ELSE 0 END) AS completed_runs,
        SUM(CASE WHEN e.status = 'failed' THEN 1 ELSE 0 END) AS failed_runs,
        SUM(CASE WHEN e.status = 'skipped' THEN 1 ELSE 0 END) AS skipped_runs,
        SUM(e.created_count) AS total_created,
        SUM(e.updated_count) AS total_updated,
        SUM(e.skipped_count) AS total_skipped,
        SUM(e.total_tokens) AS total_tokens,
        SUM(e.duration_ms) AS total_duration_ms
       FROM extraction_runs e
       ${whereSql}`
    )
    .get(...params)

  const totalRuns = aggRow?.total_runs ?? 0
  const durationSum = aggRow?.total_duration_ms ?? 0

  const rows = totalRuns > 0
    ? db
        .query<RawExtractionRunRow, SQLQueryBindings[]>(
          `SELECT ${EXTRACTION_RUN_WITH_HIST_SELECT_SQL}
           FROM extraction_runs e
           ${whereSql}
           ORDER BY e.timestamp DESC, e.rowid DESC
           LIMIT ? OFFSET ?`
        )
        .all(...params, limit, offset)
    : []

  const runs: ExtractionRunSummaryItem[] = []
  for (const row of rows) {
    const parsed = parseExtractionRunRow(row)
    if (parsed) runs.push(parsed.summary)
  }

  return {
    namespace,
    total: totalRuns,
    limit,
    offset,
    inProgressCount,
    summary: {
      totalRuns,
      completedRuns: aggRow?.completed_runs ?? 0,
      failedRuns: aggRow?.failed_runs ?? 0,
      skippedRuns: aggRow?.skipped_runs ?? 0,
      totalCreated: aggRow?.total_created ?? 0,
      totalUpdated: aggRow?.total_updated ?? 0,
      totalSkipped: aggRow?.total_skipped ?? 0,
      totalTokens: aggRow?.total_tokens ?? 0,
      avgDurationMs: totalRuns > 0 ? Math.round(durationSum / totalRuns) : 0
    },
    runs
  }
}

function hydrateMeRecordsByIds(db: Database, ids: string[], nowMs: number): MeRecordPayload[] {
  return loadMemoryRecordsByIds(db, ids, nowMs).map(formatMeRecordPayload)
}

export function getExtractionRunDetail(
  db: Database,
  namespace: string,
  runId: string,
  nowMs?: number
): ExtractionRunDetailResponse | null {
  if (!runId) return null
  const row = db
    .query<RawExtractionRunRow, [string]>(
      `SELECT ${EXTRACTION_RUN_WITH_HIST_SELECT_SQL}
       FROM extraction_runs e
       WHERE e.run_id = ?
       LIMIT 1`
    )
    .get(runId)

  if (!row) return null
  const parsed = parseExtractionRunRow(row)
  if (!parsed) return null

  const allRecordIds = [...parsed.detail.extractedRecordIds, ...parsed.detail.updatedRecordIds]
  const records = hydrateMeRecordsByIds(db, allRecordIds, nowMs ?? systemClock.now())

  return {
    namespace,
    run: parsed.detail,
    records
  }
}

interface RawMaintenanceRunRow {
  run_id: string
  timestamp: number
  dry_run: number
  trigger: string
  duration_ms: number
  has_errors: number
  payload_json: string
}

function parseMaintenanceRunRow(row: RawMaintenanceRunRow): MaintenanceRunSummaryItem | null {
  let rawParsed: unknown
  try {
    rawParsed = JSON.parse(row.payload_json)
  } catch {
    return null
  }
  if (!isPlainObject(rawParsed)) return null
  const run = rawParsed as unknown as MaintenanceRun

  const trigger: MaintenanceTrigger =
    run.trigger === 'cli' || run.trigger === 'dashboard' || run.trigger === 'auto'
      ? run.trigger
      : row.trigger === 'cli' || row.trigger === 'dashboard'
        ? row.trigger
        : 'auto'

  const operations = Array.isArray(run.operations)
    ? run.operations.filter((op): op is string => typeof op === 'string')
    : []

  const results: MaintenanceRunOperationResultItem[] = Array.isArray(run.results)
    ? run.results.map(opRes => ({
        operation: typeof opRes.operation === 'string' ? opRes.operation : 'unknown',
        durationMs: clampSafeNonNegativeInt(opRes.duration, 0),
        summary: isPlainObject(opRes.summary) ? (opRes.summary as Record<string, number>) : {},
        ...(typeof opRes.error === 'string' && opRes.error ? { error: opRes.error } : {}),
        actions: Array.isArray(opRes.actions) ? opRes.actions : []
      }))
    : []

  const summary: MaintenanceRunSummary = isPlainObject(run.summary)
    ? {
        ...emptyMaintenanceRunSummary(),
        ...(run.summary as MaintenanceRunSummary)
      }
    : emptyMaintenanceRunSummary()

  return {
    runId: typeof run.runId === 'string' && run.runId ? run.runId : row.run_id,
    timestamp: Number.isFinite(run.timestamp) ? run.timestamp : row.timestamp,
    dryRun: typeof run.dryRun === 'boolean' ? run.dryRun : row.dry_run !== 0,
    trigger,
    durationMs: clampSafeNonNegativeInt(
      Number.isFinite(run.duration) ? run.duration : row.duration_ms,
      0
    ),
    hasErrors: typeof run.hasErrors === 'boolean' ? run.hasErrors : row.has_errors !== 0,
    operations,
    summary,
    results
  }
}

export function listMaintenanceRuns(
  db: Database,
  namespace: string,
  options: ListMaintenanceRunsOptions
): ListMaintenanceRunsResponse {
  const limit = Math.max(1, Math.min(50, clampSafeNonNegativeInt(options.limit ?? 20, 20)))
  const offset = clampSafeNonNegativeInt(options.offset ?? 0, 0)

  const metaRow = db
    .query<{ cnt: number; last_ts: number | null }, []>(
      `SELECT COUNT(*) AS cnt, MAX(timestamp) AS last_ts FROM maintenance_runs`
    )
    .get()

  const rows = db
    .query<RawMaintenanceRunRow, [number, number]>(
      `SELECT run_id, timestamp, dry_run, trigger, duration_ms, has_errors, payload_json
       FROM maintenance_runs
       ORDER BY timestamp DESC, rowid DESC
       LIMIT ? OFFSET ?`
    )
    .all(limit, offset)

  const runs: MaintenanceRunSummaryItem[] = []
  for (const row of rows) {
    const formatted = parseMaintenanceRunRow(row)
    if (formatted) runs.push(formatted)
  }

  return {
    namespace,
    total: metaRow?.cnt ?? 0,
    limit,
    offset,
    running: options.running,
    autoMaintenanceIntervalHours: options.autoMaintenanceIntervalHours,
    lastRunAt: metaRow?.last_ts ?? null,
    runs
  }
}

// ---------------------------------------------------------------------------
// Sessions browser & detail queries
// ---------------------------------------------------------------------------

interface RawSessionHistoryRow {
  session_id: string
  provider: string
  project: string | null
  cwd: string | null
  first_prompt: string | null
  created_at: number
  last_activity_at: number
  is_active: number
  turn_count: number
  prompt_eval_count: number
  injection_event_count: number
  prompt_injection_count: number
  failure_injection_count: number
  unique_injected_count: number
  helpful_count: number
  unhelpful_count: number
  rated_count: number
  extracted_count: number
  extraction_run_count: number
  compaction_count: number
  last_status: string | null
  last_extracted_at: number | null
}

function mapSessionHistoryRow(row: RawSessionHistoryRow): SessionSummaryItem {
  const provider = normalizeProvider(row.provider)
  const helpfulCount = clampSafeNonNegativeInt(row.helpful_count, 0)
  const unhelpfulCount = clampSafeNonNegativeInt(row.unhelpful_count, 0)
  const ratedDenom = helpfulCount + unhelpfulCount
  return {
    sessionId: row.session_id,
    provider,
    client: providerToClient(provider) ?? 'claude-code',
    project: normalizeNullableText(row.project),
    cwd: normalizeNullableText(row.cwd),
    firstPrompt: readStoredHumanPromptPreview(row.first_prompt, 240) || null,
    createdAt: row.created_at,
    lastActivityAt: row.last_activity_at,
    isActive: row.is_active !== 0,
    turnCount: clampSafeNonNegativeInt(row.turn_count, 0),
    promptEvalCount: clampSafeNonNegativeInt(row.prompt_eval_count, 0),
    injectionEventCount: clampSafeNonNegativeInt(row.injection_event_count, 0),
    promptInjectionCount: clampSafeNonNegativeInt(row.prompt_injection_count, 0),
    failureInjectionCount: clampSafeNonNegativeInt(row.failure_injection_count, 0),
    uniqueInjectedCount: clampSafeNonNegativeInt(row.unique_injected_count, 0),
    helpfulCount,
    unhelpfulCount,
    ratedCount: clampSafeNonNegativeInt(row.rated_count, 0),
    helpfulnessRate: ratedDenom > 0 ? helpfulCount / ratedDenom : null,
    extractedCount: clampSafeNonNegativeInt(row.extracted_count, 0),
    extractionRunCount: clampSafeNonNegativeInt(row.extraction_run_count, 0),
    compactionCount: clampSafeNonNegativeInt(row.compaction_count, 0),
    lastStatus: normalizeNullableText(row.last_status),
    lastExtractedAt: row.last_extracted_at ?? null
  }
}

export function listSessions(
  db: Database,
  namespace: string,
  options: ListSessionsOptions = {}
): ListSessionsResponse {
  const now = clampSafeInt(options.nowMs ?? systemClock.now(), 0)
  const limit = Math.max(1, Math.min(100, clampSafeNonNegativeInt(options.limit ?? 25, 25)))
  const offset = clampSafeNonNegativeInt(options.offset ?? 0, 0)

  const clauses: string[] = []
  const params: SQLQueryBindings[] = []

  const trimmedQ = options.q?.trim() ?? ''
  if (trimmedQ.length > 0) {
    const escaped = `%${escapeSqlLike(trimmedQ)}%`
    clauses.push(
      `(lower(h.session_id) LIKE lower(?) ESCAPE '\\' OR lower(COALESCE(h.project, '')) LIKE lower(?) ESCAPE '\\' OR lower(COALESCE(h.first_prompt, '')) LIKE lower(?) ESCAPE '\\')`
    )
    params.push(escaped, escaped, escaped)
  }

  if (options.client && options.client !== 'all') {
    const providerFilter = clientToProvider(options.client)
    if (providerFilter) {
      clauses.push('h.provider = ?')
      params.push(providerFilter)
    }
  }

  const trimmedProject = options.project?.trim() ?? ''
  if (trimmedProject.length > 0) {
    const pf = buildProjectFilterSql('h.project', trimmedProject)
    clauses.push(pf.clause)
    params.push(...pf.params)
  }

  if (typeof options.days === 'number' && Number.isFinite(options.days) && options.days > 0) {
    const cutoff = clampSafeInt(now - options.days * DAY_MS, 0)
    clauses.push('h.last_activity_at >= ?')
    params.push(cutoff)
  }

  if (options.hasActivity === true) {
    clauses.push(SESSION_HAS_ACTIVITY_SQL)
  } else if (options.hasActivity === false) {
    clauses.push(`NOT ${SESSION_HAS_ACTIVITY_SQL}`)
  }

  if (options.hasInjections === true) {
    clauses.push('h.injection_event_count > 0')
  } else if (options.hasInjections === false) {
    clauses.push('h.injection_event_count = 0')
  }

  if (options.hasExtractions === true) {
    clauses.push('h.extracted_count > 0')
  } else if (options.hasExtractions === false) {
    clauses.push('h.extracted_count = 0')
  }

  if (options.status === 'active') {
    clauses.push(ACTIVE_SESSION_EXISTS_SQL)
  } else if (options.status === 'idle') {
    clauses.push(`NOT ${ACTIVE_SESSION_EXISTS_SQL}`)
  }

  const whereSql = clauses.length > 0 ? `WHERE ${clauses.join(' AND ')}` : ''

  let orderSql: string
  switch (options.sort) {
    case 'injections':
      orderSql = 'h.injection_event_count DESC, h.unique_injected_count DESC, h.last_activity_at DESC, h.session_id ASC'
      break
    case 'helpful':
      orderSql = `CASE WHEN (h.helpful_count + h.unhelpful_count) > 0 THEN CAST(h.helpful_count AS REAL) / (h.helpful_count + h.unhelpful_count) ELSE -1 END DESC, h.helpful_count DESC, h.last_activity_at DESC, h.session_id ASC`
      break
    case 'extracted':
      orderSql = 'h.extracted_count DESC, h.extraction_run_count DESC, h.last_activity_at DESC, h.session_id ASC'
      break
    case 'turns':
      orderSql = 'h.turn_count DESC, h.last_activity_at DESC, h.session_id ASC'
      break
    case 'recent':
    default:
      orderSql = 'h.last_activity_at DESC, h.session_id ASC'
      break
  }

  const aggRow = db
    .query<
      {
        total_sessions: number
        active_sessions: number | null
        total_turns: number | null
        total_injection_events: number | null
        total_unique_injected: number | null
        total_helpful: number | null
        total_unhelpful: number | null
        total_extracted: number | null
      },
      SQLQueryBindings[]
    >(
      `SELECT
        COUNT(*) AS total_sessions,
        SUM(CASE WHEN ${ACTIVE_SESSION_EXISTS_SQL} THEN 1 ELSE 0 END) AS active_sessions,
        SUM(h.turn_count) AS total_turns,
        SUM(h.injection_event_count) AS total_injection_events,
        SUM(h.unique_injected_count) AS total_unique_injected,
        SUM(h.helpful_count) AS total_helpful,
        SUM(h.unhelpful_count) AS total_unhelpful,
        SUM(h.extracted_count) AS total_extracted
       FROM session_history h
       ${whereSql}`
    )
    .get(...params)

  const totalSessions = aggRow?.total_sessions ?? 0
  const totalHelpful = aggRow?.total_helpful ?? 0
  const totalUnhelpful = aggRow?.total_unhelpful ?? 0
  const ratedDenom = totalHelpful + totalUnhelpful

  const projects = db
    .query<{ project: string }, []>(
      `SELECT DISTINCT project
       FROM session_history
       WHERE project IS NOT NULL AND TRIM(project) != ''
       ORDER BY project ASC`
    )
    .all()
    .map(r => r.project)

  const rows = totalSessions > 0
    ? db
        .query<RawSessionHistoryRow, SQLQueryBindings[]>(
          `SELECT ${SESSION_HISTORY_SELECT_SQL}
           FROM session_history h
           ${whereSql}
           ORDER BY ${orderSql}
           LIMIT ? OFFSET ?`
        )
        .all(...params, limit, offset)
    : []

  return {
    namespace,
    total: totalSessions,
    limit,
    offset,
    projects,
    summary: {
      totalSessions,
      activeSessions: aggRow?.active_sessions ?? 0,
      totalTurns: aggRow?.total_turns ?? 0,
      totalInjectionEvents: aggRow?.total_injection_events ?? 0,
      totalUniqueInjected: aggRow?.total_unique_injected ?? 0,
      totalHelpful,
      totalUnhelpful,
      totalExtracted: aggRow?.total_extracted ?? 0,
      helpfulnessRate: ratedDenom > 0 ? totalHelpful / ratedDenom : null
    },
    sessions: rows.map(mapSessionHistoryRow)
  }
}

function parseMatchesJson(
  raw: string,
  hydratedById?: ReadonlyMap<string, MemoryRecord>
): SessionInjectionMatchItem[] {
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return []
  }
  if (!Array.isArray(parsed)) return []

  const items: SessionInjectionMatchItem[] = []
  for (const entry of parsed) {
    if (!isPlainObject(entry)) continue
    const id = typeof entry.id === 'string' ? entry.id.trim() : ''
    if (!id) continue
    const similarity = finiteOrNull(entry.similarity)
    const score = finiteOrNull(entry.score)
    const keywordMatch = typeof entry.keywordMatch === 'boolean' ? entry.keywordMatch : undefined
    const hydrated = hydratedById?.get(id)
    const rawSnippet = typeof entry.snippet === 'string' ? entry.snippet : ''
    const snippet = hydrated
      ? truncateAtWord(formatReadableMemory(hydrated).summary, 160) || id
      : truncateAtWord(stripTypePrefix(rawSnippet), 160) || id
    items.push({
      id,
      type: normalizeRecordType(typeof entry.type === 'string' ? entry.type : null),
      snippet,
      ...(similarity !== null ? { similarity } : {}),
      ...(keywordMatch !== undefined ? { keywordMatch } : {}),
      ...(score !== null ? { score } : {})
    })
  }
  return items
}

export function getSessionDetail(params: GetSessionDetailParams): SessionDetailResponse | null {
  const { db, namespace, sessionId } = params
  if (!sessionId) return null

  const nowMs = clampSafeInt(params.nowMs ?? systemClock.now(), 0)
  const maxEvents = Math.max(
    1,
    clampSafeNonNegativeInt(params.maxEvents ?? DEFAULT_SESSION_EVENTS_LIMIT, DEFAULT_SESSION_EVENTS_LIMIT)
  )
  const maxRuns = Math.max(
    1,
    clampSafeNonNegativeInt(params.maxExtractionRuns ?? DEFAULT_SESSION_RUNS_LIMIT, DEFAULT_SESSION_RUNS_LIMIT)
  )

  const sessionWhere = params.provider
    ? 'WHERE h.session_id = ? AND h.provider = ?'
    : 'WHERE h.session_id = ? ORDER BY h.last_activity_at DESC'
  const sessionParams: SQLQueryBindings[] = params.provider ? [sessionId, params.provider] : [sessionId]
  const sessionRow = db
    .query<RawSessionHistoryRow, SQLQueryBindings[]>(
      `SELECT ${SESSION_HISTORY_SELECT_SQL}
       FROM session_history h
       ${sessionWhere}
       LIMIT 1`
    )
    .get(...sessionParams)

  if (!sessionRow) return null
  const session = mapSessionHistoryRow(sessionRow)
  const provider = session.provider

  // 1. Token usage for this session (totalTokens = inputTokens + outputTokens ONLY)
  const tokRows = db
    .query<{ source: string; input_sum: number; output_sum: number }, [string]>(
      `SELECT source, SUM(input_tokens) AS input_sum, SUM(output_tokens) AS output_sum
       FROM token_usage_events
       WHERE session_id = ?
       GROUP BY source`
    )
    .all(sessionId)

  let inputTokens = 0
  let outputTokens = 0
  const bySource: Record<string, number> = {}
  for (const row of tokRows) {
    const inp = clampSafeNonNegativeInt(row.input_sum, 0)
    const out = clampSafeNonNegativeInt(row.output_sum, 0)
    inputTokens += inp
    outputTokens += out
    bySource[row.source] = inp + out
  }

  // 2. Injected memories + auto/user verdicts joined with live memories
  const verdictRows = db
    .query<
      {
        memory_id: string
        memory_type: string | null
        snippet: string
        first_injected_at: number
        last_injected_at: number
        inject_count: number
        trigger_kind: string
        similarity: number | null
        score: number | null
        keyword_match: number
        auto_verdict: string | null
        auto_rated_at: number | null
        user_verdict: string | null
        user_rated_at: number | null
        m_id: string | null
        m_type: string | null
        m_scope: string | null
        m_project: string | null
        m_exact_text: string | null
        m_deprecated: number | null
        m_retrieval_count: number | null
        m_usage_count: number | null
      },
      [string, string]
    >(
      `SELECT
        v.memory_id, v.memory_type, v.snippet, v.first_injected_at, v.last_injected_at,
        v.inject_count, v.trigger_kind, v.similarity, v.score, v.keyword_match,
        v.auto_verdict, v.auto_rated_at, v.user_verdict, v.user_rated_at,
        m.id AS m_id, m.type AS m_type, m.scope AS m_scope, m.project AS m_project,
        m.exact_text AS m_exact_text, m.deprecated AS m_deprecated,
        m.retrieval_count AS m_retrieval_count, m.usage_count AS m_usage_count
       FROM session_memory_verdicts v
       LEFT JOIN memories m ON m.id = v.memory_id
       WHERE v.session_id = ? AND v.provider = ?
       ORDER BY v.first_injected_at ASC, v.memory_id ASC`
    )
    .all(sessionId, provider)

  const teamIds = verdictRows.map(row => row.memory_id).filter(isTeamRecordId)
  const existingMemoryIds = verdictRows
    .filter(row => row.m_id !== null && !isTeamRecordId(row.memory_id))
    .map(row => row.memory_id)
  const hydratedInjectedById = new Map<string, MemoryRecord>(
    [
      ...loadMemoryRecordsByIds(db, existingMemoryIds, nowMs),
      ...(teamIds.length ? params.teamStore?.loadSessionRecords(teamIds, nowMs) ?? [] : [])
    ].map(rec => [rec.id, rec])
  )

  const injectedMemories: SessionInjectedMemoryItem[] = verdictRows.map(row => {
    const autoVerdict = normalizeNullableVerdict(row.auto_verdict)
    const userVerdict = normalizeNullableVerdict(row.user_verdict)
    const team = isTeamRecordId(row.memory_id)
    const hydratedRecord = hydratedInjectedById.get(row.memory_id)
    const exists = team ? Boolean(hydratedRecord) : row.m_id !== null
    const retrievalCount = hydratedRecord?.retrievalCount ?? row.m_retrieval_count ?? 0
    const usageCount = hydratedRecord?.usageCount ?? row.m_usage_count ?? 0
    let title: string
    let details: string | null
    let snippet: string
    if (hydratedRecord) {
      const formatted = formatReadableMemory(hydratedRecord)
      title = formatted.title
      details = formatted.details
      snippet = formatted.summary
    } else {
      const fallbackRaw = row.snippet || sanitizePreviewText(row.m_exact_text, 240) || row.memory_id
      const cleaned = stripTypePrefix(fallbackRaw) || row.memory_id
      title = cleaned
      details = null
      snippet = cleaned
    }
    return {
      memoryId: row.memory_id,
      ...(team ? { kind: 'team' as const, ...(hydratedRecord?.teamSource ? { teamSource: hydratedRecord.teamSource } : {}) } : {}),
      type: hydratedRecord?.type ?? normalizeRecordType(row.m_type ?? row.memory_type),
      scope: normalizeNullableScope(hydratedRecord?.scope ?? row.m_scope),
      project: normalizeNullableText(hydratedRecord?.project ?? row.m_project),
      title,
      details,
      snippet,
      exists,
      deprecated: hydratedRecord?.deprecated ?? (exists && (row.m_deprecated ?? 0) !== 0),
      firstInjectedAt: row.first_injected_at,
      lastInjectedAt: row.last_injected_at,
      injectCount: clampSafeNonNegativeInt(row.inject_count, 1),
      triggerKind: row.trigger_kind === 'failure' ? 'failure' : 'prompt',
      similarity: finiteOrNull(row.similarity),
      score: finiteOrNull(row.score),
      keywordMatch: row.keyword_match !== 0,
      autoVerdict,
      autoRatedAt: row.auto_rated_at ?? null,
      userVerdict,
      userRatedAt: row.user_rated_at ?? null,
      effectiveVerdict: computeEffectiveVerdict(autoVerdict, userVerdict),
      recordStats: exists
        ? {
            retrievalCount,
            usageCount,
            usageRatio: retrievalCount > 0 ? usageCount / retrievalCount : 0
          }
        : null
    }
  })

  // 3. Injection timeline events: fetch newest (maxEvents + 1) DESC, then reverse to chronological ASC
  const eventRows = db
    .query<
      {
        id: number
        compaction_epoch: number
        kind: string
        status: string
        pipeline: string
        trigger_preview: string
        abstain_reason: string | null
        stage1_candidates: number
        bm25_hits: number
        vector_hits: number
        suppressed_count: number
        reranker_called: number
        reranker_abstained: number
        injected_count: number
        context_chars: number
        total_ms: number
        matches_json: string
        created_at: number
      },
      [string, string, number]
    >(
      `SELECT
        id, compaction_epoch, kind, status, pipeline, trigger_preview, abstain_reason,
        stage1_candidates, bm25_hits, vector_hits, suppressed_count,
        reranker_called, reranker_abstained, injected_count, context_chars,
        total_ms, matches_json, created_at
       FROM session_injection_events
       WHERE session_id = ? AND provider = ?
       ORDER BY created_at DESC, id DESC
       LIMIT ?`
    )
    .all(sessionId, provider, maxEvents + 1)

  const eventsTruncated = eventRows.length > maxEvents
  const trimmedEventRows = (eventsTruncated ? eventRows.slice(0, maxEvents) : eventRows).reverse()
  const injectionEvents: SessionInjectionEventItem[] = trimmedEventRows.map(ev => {
    const kind = ev.kind === 'failure' ? 'failure' : 'prompt'
    return {
      id: ev.id,
      timestamp: ev.created_at,
      compactionEpoch: ev.compaction_epoch,
      kind,
      status: normalizeInjectionStatus(ev.status),
      pipeline: ev.pipeline,
      triggerPreview:
        kind === 'failure'
          ? ev.trigger_preview
          : readStoredHumanPromptPreview(ev.trigger_preview, 300),
      abstainReason: ev.abstain_reason ?? null,
      stage1Candidates: ev.stage1_candidates,
      bm25Hits: ev.bm25_hits,
      vectorHits: ev.vector_hits,
      suppressedCount: ev.suppressed_count,
      rerankerCalled: ev.reranker_called !== 0,
      rerankerAbstained: ev.reranker_abstained !== 0,
      injectedCount: ev.injected_count,
      contextChars: ev.context_chars,
      totalMs: ev.total_ms,
      matches: parseMatchesJson(ev.matches_json, hydratedInjectedById)
    }
  })

  // 4. Extraction runs for this session (max 50)
  const runRows = db
    .query<RawExtractionRunRow, [string, string, number]>(
      `SELECT run_id, session_id, timestamp, record_count, duration_ms, payload_json, provider, project
       FROM extraction_runs
       WHERE session_id = ? AND (provider IS NULL OR provider = ?)
       ORDER BY timestamp DESC, rowid DESC
       LIMIT ?`
    )
    .all(sessionId, provider, maxRuns)

  const extractionRuns: ExtractionRunSummaryItem[] = []
  const createdIds = new Set<string>()
  const updatedIds = new Set<string>()
  const relationOrder: string[] = []

  for (const row of runRows) {
    const parsed = parseExtractionRunRow({
      ...row,
      hist_provider: provider,
      hist_project: session.project
    })
    if (!parsed) continue
    extractionRuns.push(parsed.summary)
    for (const id of parsed.detail.extractedRecordIds) {
      if (!createdIds.has(id)) {
        createdIds.add(id)
        relationOrder.push(id)
      }
    }
    for (const id of parsed.detail.updatedRecordIds) {
      if (!createdIds.has(id) && !updatedIds.has(id)) {
        updatedIds.add(id)
        relationOrder.push(id)
      }
    }
  }

  // Include records linked via memories.source_session_id (in case extraction run aged out)
  const sourcedRows = db
    .query<{ id: string }, [string]>(
      `SELECT id FROM memories WHERE source_session_id = ? ORDER BY timestamp DESC`
    )
    .all(sessionId)
  for (const r of sourcedRows) {
    if (!createdIds.has(r.id)) {
      createdIds.add(r.id)
      if (!updatedIds.has(r.id)) {
        relationOrder.push(r.id)
      } else {
        updatedIds.delete(r.id)
      }
    }
  }

  const hydratedRecords = hydrateMeRecordsByIds(db, relationOrder, nowMs)
  const extractedRecords: SessionExtractedRecordItem[] = hydratedRecords.map(record => ({
    relation: createdIds.has(record.id) ? 'created' : 'updated',
    record
  }))

  return {
    namespace,
    session,
    tokenUsage: {
      inputTokens,
      outputTokens,
      totalTokens: inputTokens + outputTokens,
      bySource
    },
    eventsTruncated,
    injectionEvents,
    injectedMemories,
    extractionRuns,
    extractedRecords
  }
}

// ---------------------------------------------------------------------------
// Overview dashboard query (decomposed into focused SQL-aggregated helpers)
// ---------------------------------------------------------------------------

const EFFECTIVE_CREATED_AT_SQL = `COALESCE(CAST(json_extract(content_json, '$.createdAt') AS INTEGER), timestamp)`

function buildPoolOverviewMetrics(
  db: Database,
  windowStart: number,
  poolStats: ExtendedMemoryStats
): {
  activeMemories: number
  deprecatedMemories: number
  totalMemories: number
  memoriesAddedInWindow: number
  avgRetrievalCount: number
  avgUsageCount: number
  helpfulnessRate: number | null
  byType: Record<RecordType, number>
  byScope: Record<RecordScope, number>
  byProject: OverviewBreakdowns['byProject']
} {
  const addedRow = db
    .query<{ cnt: number }, [number]>(`SELECT COUNT(*) AS cnt FROM memories WHERE ${EFFECTIVE_CREATED_AT_SQL} >= ?`)
    .get(windowStart)

  const byType: Record<RecordType, number> = {
    command: poolStats.byType.command ?? 0,
    error: poolStats.byType.error ?? 0,
    discovery: poolStats.byType.discovery ?? 0,
    procedure: poolStats.byType.procedure ?? 0,
    warning: poolStats.byType.warning ?? 0
  }

  const byScope: Record<RecordScope, number> = {
    project: poolStats.byScope.project ?? 0,
    environment: poolStats.byScope.environment ?? 0,
    global: poolStats.byScope.global ?? 0
  }

  const projectMap = new Map<string, { project: string; memoryCount: number; sessionCount: number }>()
  for (const [rawKey, count] of Object.entries(poolStats.byProject)) {
    const trimmed = rawKey.trim()
    if (!trimmed || trimmed === GLOBAL_STATS_PROJECT_LABEL) continue
    const display = extractProjectDisplayName(trimmed)
    if (!display) continue
    const normKey = display.toLowerCase()
    const existing = projectMap.get(normKey)
    if (existing) {
      existing.memoryCount += count
    } else {
      projectMap.set(normKey, { project: display, memoryCount: count, sessionCount: 0 })
    }
  }
  for (const row of db
    .query<{ project: string; cnt: number }, []>(
      `SELECT project, COUNT(*) AS cnt
       FROM session_history
       WHERE project IS NOT NULL AND TRIM(project) != ''
       GROUP BY project`
    )
    .all()) {
    const display = extractProjectDisplayName(row.project)
    if (!display) continue
    const normKey = display.toLowerCase()
    const existing = projectMap.get(normKey)
    if (existing) {
      existing.sessionCount += row.cnt
    } else {
      projectMap.set(normKey, { project: display, memoryCount: 0, sessionCount: row.cnt })
    }
  }
  const byProject = Array.from(projectMap.values())
    .sort((a, b) =>
      b.memoryCount - a.memoryCount
      || b.sessionCount - a.sessionCount
      || a.project.localeCompare(b.project)
    )

  return {
    activeMemories: poolStats.activeCount,
    deprecatedMemories: poolStats.deprecatedCount,
    totalMemories: poolStats.totalCount,
    memoriesAddedInWindow: addedRow?.cnt ?? 0,
    avgRetrievalCount: poolStats.avgRetrievalCount,
    avgUsageCount: poolStats.avgUsageCount,
    helpfulnessRate: poolStats.avgRetrievalCount > 0 ? poolStats.avgUsageRatio : null,
    byType,
    byScope,
    byProject
  }
}

function queryOverviewSessionKpis(db: Database, windowStart: number) {
  const row = db
    .query<
      {
        total_sessions: number
        sessions_in_window: number | null
        helped_sessions_in_window: number | null
        active_sessions: number | null
        cc_sessions_in_window: number | null
        codex_sessions_in_window: number | null
        agy_sessions_in_window: number | null
      },
      [number, number, number, number, number]
    >(
      `SELECT
        COUNT(*) AS total_sessions,
        SUM(CASE WHEN h.last_activity_at >= ? THEN 1 ELSE 0 END) AS sessions_in_window,
        SUM(CASE WHEN h.last_activity_at >= ? AND ${SESSION_HAS_ACTIVITY_SQL} THEN 1 ELSE 0 END) AS helped_sessions_in_window,
        SUM(CASE WHEN ${ACTIVE_SESSION_EXISTS_SQL} THEN 1 ELSE 0 END) AS active_sessions,
        SUM(CASE WHEN h.last_activity_at >= ? AND h.provider = 'anthropic' THEN 1 ELSE 0 END) AS cc_sessions_in_window,
        SUM(CASE WHEN h.last_activity_at >= ? AND h.provider = 'openai' THEN 1 ELSE 0 END) AS codex_sessions_in_window,
        SUM(CASE WHEN h.last_activity_at >= ? AND h.provider = 'google' THEN 1 ELSE 0 END) AS agy_sessions_in_window
       FROM session_history h`
    )
    .get(windowStart, windowStart, windowStart, windowStart, windowStart)

  return {
    totalSessions: row?.total_sessions ?? 0,
    sessionsInWindow: row?.sessions_in_window ?? 0,
    helpedSessionsInWindow: row?.helped_sessions_in_window ?? 0,
    activeSessions: row?.active_sessions ?? 0,
    claudeCodeSessions: row?.cc_sessions_in_window ?? 0,
    codexSessions: row?.codex_sessions_in_window ?? 0,
    antigravitySessions: row?.agy_sessions_in_window ?? 0
  }
}

function queryOverviewInjectionKpis(db: Database, windowStart: number) {
  const injStats = db
    .query<
      {
        injections: number | null
        memories_injected: number | null
        cc_injections: number | null
        codex_injections: number | null
        agy_injections: number | null
        avg_ms: number | null
        eval_cnt: number
      },
      [number]
    >(
      `SELECT
        SUM(CASE WHEN status = 'injected' THEN 1 ELSE 0 END) AS injections,
        SUM(CASE WHEN status = 'injected' THEN injected_count ELSE 0 END) AS memories_injected,
        SUM(CASE WHEN status = 'injected' AND provider = 'anthropic' THEN 1 ELSE 0 END) AS cc_injections,
        SUM(CASE WHEN status = 'injected' AND provider = 'openai' THEN 1 ELSE 0 END) AS codex_injections,
        SUM(CASE WHEN status = 'injected' AND provider = 'google' THEN 1 ELSE 0 END) AS agy_injections,
        AVG(CASE WHEN kind = 'prompt' AND status NOT IN ('empty_prompt', 'trivial_prompt') THEN total_ms END) AS avg_ms,
        COUNT(*) AS eval_cnt
       FROM session_injection_events
       WHERE created_at >= ?`
    )
    .get(windowStart)

  let avgRetrievalMs = injStats?.avg_ms !== null && injStats?.avg_ms !== undefined
    ? Math.round(injStats.avg_ms)
    : 0
  if ((injStats?.eval_cnt ?? 0) === 0) {
    const telAvg = db
      .query<{ avg_ms: number | null }, [number]>(
        `SELECT AVG(total_ms) AS avg_ms
         FROM retrieval_telemetry
         WHERE timestamp >= ? AND status NOT IN ('empty_prompt', 'trivial_prompt')`
      )
      .get(windowStart)
    if (telAvg?.avg_ms !== null && telAvg?.avg_ms !== undefined) {
      avgRetrievalMs = Math.round(telAvg.avg_ms)
    }
  }

  return {
    injectionsInWindow: injStats?.injections ?? 0,
    memoriesInjectedInWindow: injStats?.memories_injected ?? 0,
    claudeCodeInjections: injStats?.cc_injections ?? 0,
    codexInjections: injStats?.codex_injections ?? 0,
    antigravityInjections: injStats?.agy_injections ?? 0,
    avgRetrievalMs
  }
}

function queryOverviewVerdictKpis(db: Database, windowStart: number) {
  const verdictCounts = db
    .query<
      { helpful: number | null; unhelpful: number | null; pending: number | null },
      [number]
    >(
      `SELECT
        SUM(CASE WHEN COALESCE(user_verdict, auto_verdict) = 'helpful' THEN 1 ELSE 0 END) AS helpful,
        SUM(CASE WHEN COALESCE(user_verdict, auto_verdict) = 'unhelpful' THEN 1 ELSE 0 END) AS unhelpful,
        SUM(CASE WHEN COALESCE(user_verdict, auto_verdict) IS NULL THEN 1 ELSE 0 END) AS pending
       FROM session_memory_verdicts
       WHERE last_injected_at >= ?`
    )
    .get(windowStart)

  const helpful = verdictCounts?.helpful ?? 0
  const unhelpful = verdictCounts?.unhelpful ?? 0
  const pending = verdictCounts?.pending ?? 0
  return {
    helpful,
    unhelpful,
    pending,
    sessionHelpfulnessRate: helpful + unhelpful > 0 ? helpful / (helpful + unhelpful) : null
  }
}

function queryOverviewTokenKpis(db: Database, windowStart: number) {
  const tokenSourceRows = db
    .query<
      {
        source: string
        input_sum: number
        output_sum: number
        cache_create_sum: number
        cache_read_sum: number
      },
      [number]
    >(
      `SELECT
        source,
        SUM(input_tokens) AS input_sum,
        SUM(output_tokens) AS output_sum,
        SUM(cache_creation_input_tokens) AS cache_create_sum,
        SUM(cache_read_input_tokens) AS cache_read_sum
       FROM token_usage_events
       WHERE timestamp >= ?
       GROUP BY source`
    )
    .all(windowStart)

  let inputTokens = 0
  let outputTokens = 0
  let cacheReadInputTokens = 0
  let cacheCreationInputTokens = 0
  const tokensBySource: OverviewBreakdowns['tokensBySource'] = {}

  for (const row of tokenSourceRows) {
    const inp = clampSafeNonNegativeInt(row.input_sum, 0)
    const out = clampSafeNonNegativeInt(row.output_sum, 0)
    inputTokens += inp
    outputTokens += out
    cacheCreationInputTokens += clampSafeNonNegativeInt(row.cache_create_sum, 0)
    cacheReadInputTokens += clampSafeNonNegativeInt(row.cache_read_sum, 0)
    tokensBySource[row.source] = {
      inputTokens: inp,
      outputTokens: out,
      totalTokens: inp + out
    }
  }

  return {
    tokensInWindow: {
      inputTokens,
      outputTokens,
      totalTokens: inputTokens + outputTokens,
      cacheReadInputTokens,
      cacheCreationInputTokens
    },
    tokensBySource
  }
}

/**
 * Builds the daily overview timeseries with SQL `GROUP BY CAST(ts / 86400000 AS INTEGER)`
 * aggregation, O(days) single-pass running counters for estimated snapshot days, and a
 * consistent per-day verdict ratio (`verdictsByDay`) for every day's `helpfulnessRate` (P1-2, P1-4).
 */
function buildOverviewTimeseries(
  db: Database,
  windowStart: number,
  days: number
): OverviewTimeseriesPoint[] {
  const windowEnd = windowStart + days * DAY_MS

  const snapshotMap = new Map<string, { active_count: number; deprecated_count: number }>()
  for (const snap of db
    .query<{ day_key: string; active_count: number; deprecated_count: number }, [number]>(
      `SELECT day_key, active_count, deprecated_count
       FROM daily_stats_snapshots
       WHERE timestamp >= ?`
    )
    .all(windowStart)) {
    snapshotMap.set(snap.day_key, snap)
  }

  const createdByDay = new Map<number, number>()
  for (const row of db
    .query<{ day_idx: number; cnt: number }, [number, number]>(
      `SELECT CAST(${EFFECTIVE_CREATED_AT_SQL} / 86400000 AS INTEGER) AS day_idx, COUNT(*) AS cnt
       FROM memories
       WHERE ${EFFECTIVE_CREATED_AT_SQL} >= ? AND ${EFFECTIVE_CREATED_AT_SQL} < ?
       GROUP BY day_idx`
    )
    .all(windowStart, windowEnd)) {
    createdByDay.set(row.day_idx, row.cnt)
  }

  let runningCreated = 0
  let runningDeprecated = 0
  const deprecatedByDay = new Map<number, number>()
  if (snapshotMap.size < days) {
    const baseRow = db
      .query<{ base_created: number; base_deprecated: number | null }, [number, number]>(
        `SELECT
          COUNT(*) AS base_created,
          SUM(CASE WHEN deprecated != 0 AND MAX(${EFFECTIVE_CREATED_AT_SQL}, COALESCE(deprecated_at, timestamp)) < ? THEN 1 ELSE 0 END) AS base_deprecated
         FROM memories
         WHERE ${EFFECTIVE_CREATED_AT_SQL} < ?`
      )
      .get(windowStart, windowStart)
    runningCreated = baseRow?.base_created ?? 0
    runningDeprecated = baseRow?.base_deprecated ?? 0

    for (const row of db
      .query<{ day_idx: number; cnt: number }, [number, number]>(
        `SELECT
          CAST(MAX(${EFFECTIVE_CREATED_AT_SQL}, COALESCE(deprecated_at, timestamp)) / 86400000 AS INTEGER) AS day_idx,
          COUNT(*) AS cnt
         FROM memories
         WHERE deprecated != 0
           AND MAX(${EFFECTIVE_CREATED_AT_SQL}, COALESCE(deprecated_at, timestamp)) >= ?
           AND MAX(${EFFECTIVE_CREATED_AT_SQL}, COALESCE(deprecated_at, timestamp)) < ?
         GROUP BY day_idx`
      )
      .all(windowStart, windowEnd)) {
      deprecatedByDay.set(row.day_idx, row.cnt)
    }
  }

  const injByDay = new Map<number, { injections: number; memoriesInjected: number; evaluated: number }>()
  for (const row of db
    .query<
      { day_idx: number; evaluated: number; injections: number | null; memories_injected: number | null },
      [number]
    >(
      `SELECT
        CAST(created_at / 86400000 AS INTEGER) AS day_idx,
        COUNT(*) AS evaluated,
        SUM(CASE WHEN status = 'injected' THEN 1 ELSE 0 END) AS injections,
        SUM(CASE WHEN status = 'injected' THEN MAX(0, injected_count) ELSE 0 END) AS memories_injected
       FROM session_injection_events
       WHERE created_at >= ?
       GROUP BY day_idx`
    )
    .all(windowStart)) {
    injByDay.set(row.day_idx, {
      evaluated: row.evaluated,
      injections: row.injections ?? 0,
      memoriesInjected: row.memories_injected ?? 0
    })
  }

  const telByDay = new Map<number, number>()
  for (const row of db
    .query<{ day_idx: number; cnt: number }, [number]>(
      `SELECT CAST(timestamp / 86400000 AS INTEGER) AS day_idx, COUNT(*) AS cnt
       FROM retrieval_telemetry
       WHERE timestamp >= ?
       GROUP BY day_idx`
    )
    .all(windowStart)) {
    telByDay.set(row.day_idx, row.cnt)
  }

  const sessionsByDay = new Map<number, number>()
  for (const row of db
    .query<{ day_idx: number; cnt: number }, [number]>(
      `SELECT CAST(last_activity_at / 86400000 AS INTEGER) AS day_idx, COUNT(*) AS cnt
       FROM session_history
       WHERE last_activity_at >= ?
       GROUP BY day_idx`
    )
    .all(windowStart)) {
    sessionsByDay.set(row.day_idx, row.cnt)
  }

  const extractionsByDay = new Map<number, number>()
  for (const row of db
    .query<{ day_idx: number; cnt: number }, [number]>(
      `SELECT CAST(timestamp / 86400000 AS INTEGER) AS day_idx, COUNT(*) AS cnt
       FROM extraction_runs
       WHERE timestamp >= ?
       GROUP BY day_idx`
    )
    .all(windowStart)) {
    extractionsByDay.set(row.day_idx, row.cnt)
  }

  const tokensByDay = new Map<number, { input: number; output: number }>()
  for (const row of db
    .query<{ day_idx: number; input_sum: number | null; output_sum: number | null }, [number]>(
      `SELECT
        CAST(timestamp / 86400000 AS INTEGER) AS day_idx,
        SUM(MAX(0, input_tokens)) AS input_sum,
        SUM(MAX(0, output_tokens)) AS output_sum
       FROM token_usage_events
       WHERE timestamp >= ?
       GROUP BY day_idx`
    )
    .all(windowStart)) {
    tokensByDay.set(row.day_idx, {
      input: clampSafeNonNegativeInt(row.input_sum ?? 0, 0),
      output: clampSafeNonNegativeInt(row.output_sum ?? 0, 0)
    })
  }

  const verdictsByDay = new Map<number, { helpful: number; unhelpful: number }>()
  for (const row of db
    .query<{ day_idx: number; helpful: number | null; unhelpful: number | null }, [number]>(
      `SELECT
        CAST(last_injected_at / 86400000 AS INTEGER) AS day_idx,
        SUM(CASE WHEN COALESCE(user_verdict, auto_verdict) = 'helpful' THEN 1 ELSE 0 END) AS helpful,
        SUM(CASE WHEN COALESCE(user_verdict, auto_verdict) = 'unhelpful' THEN 1 ELSE 0 END) AS unhelpful
       FROM session_memory_verdicts
       WHERE last_injected_at >= ? AND COALESCE(user_verdict, auto_verdict) IS NOT NULL
       GROUP BY day_idx`
    )
    .all(windowStart)) {
    verdictsByDay.set(row.day_idx, {
      helpful: row.helpful ?? 0,
      unhelpful: row.unhelpful ?? 0
    })
  }

  const timeseries: OverviewTimeseriesPoint[] = []
  for (let i = 0; i < days; i += 1) {
    const bucketStart = windowStart + i * DAY_MS
    const dayIdx = Math.floor(bucketStart / DAY_MS)
    const date = toDateKeyUtc(bucketStart)
    const snap = snapshotMap.get(date)

    const dayCreated = createdByDay.get(dayIdx) ?? 0
    runningCreated += dayCreated
    runningDeprecated += deprecatedByDay.get(dayIdx) ?? 0

    let dayActive: number
    let dayDeprecated: number
    let snapshotSource: 'snapshot' | 'estimated'

    if (snap) {
      dayActive = snap.active_count
      dayDeprecated = snap.deprecated_count
      snapshotSource = 'snapshot'
    } else {
      dayActive = Math.max(0, runningCreated - runningDeprecated)
      dayDeprecated = runningDeprecated
      snapshotSource = 'estimated'
    }

    // P1-4: Consistent per-day verdict ratio across BOTH snapshot and estimated days.
    const vDay = verdictsByDay.get(dayIdx)
    const dayHelpfulnessRate =
      vDay && vDay.helpful + vDay.unhelpful > 0
        ? vDay.helpful / (vDay.helpful + vDay.unhelpful)
        : null

    const inj = injByDay.get(dayIdx)
    const tok = tokensByDay.get(dayIdx)
    const dayInput = tok?.input ?? 0
    const dayOutput = tok?.output ?? 0
    const retrievalsEvaluated = inj && inj.evaluated > 0 ? inj.evaluated : (telByDay.get(dayIdx) ?? 0)

    timeseries.push({
      date,
      start: bucketStart,
      activeMemories: dayActive,
      deprecatedMemories: dayDeprecated,
      memoriesCreated: dayCreated,
      injections: inj?.injections ?? 0,
      memoriesInjected: inj?.memoriesInjected ?? 0,
      retrievalsEvaluated,
      sessions: sessionsByDay.get(dayIdx) ?? 0,
      extractions: extractionsByDay.get(dayIdx) ?? 0,
      inputTokens: dayInput,
      outputTokens: dayOutput,
      totalTokens: dayInput + dayOutput,
      helpfulnessRate: dayHelpfulnessRate,
      snapshotSource
    })
  }

  return timeseries
}

function queryOverviewTopHelpful(
  db: Database,
  limit: number,
  now: number
): OverviewTopHelpfulItem[] {
  const rows = db
    .query<StoredMemoryRow, [number]>(
      `SELECT ${BASE_SELECT_SQL}
       FROM memories
       WHERE deprecated = 0 AND retrieval_count > 0 AND usage_count > 0
       ORDER BY CAST(usage_count + 1 AS REAL) / (retrieval_count + 3) DESC,
                usage_count DESC,
                retrieval_count DESC,
                last_used DESC,
                id ASC
       LIMIT ?`
    )
    .all(limit)

  const topHelpful: OverviewTopHelpfulItem[] = []
  for (const row of rows) {
    const hydrated = hydrateMemoryRowFromDb(row, now)
    if (!hydrated) continue
    const formatted = formatReadableMemory(hydrated)
    const summary = truncateAtWord(formatted.title, 160) || hydrated.id
    const retrievalCount = hydrated.retrievalCount ?? row.retrieval_count
    const usageCount = hydrated.usageCount ?? row.usage_count
    topHelpful.push({
      historyPreview: hydrated.historyPreview,
      id: hydrated.id,
      type: hydrated.type,
      scope: hydrated.scope ?? 'project',
      project: normalizeNullableText(hydrated.project),
      summary,
      retrievalCount,
      usageCount,
      usageRatio: retrievalCount > 0 ? usageCount / retrievalCount : 0,
      lastUsed: hydrated.lastUsed ?? row.last_used
    })
  }
  return topHelpful
}

function queryOverviewRecentMemories(
  db: Database,
  limit: number,
  now: number
): RecentMemoryItem[] {
  const rows = db
    .query<StoredMemoryRow, [number]>(
      `SELECT ${BASE_SELECT_SQL}
       FROM memories
       WHERE deprecated = 0
       ORDER BY timestamp DESC, id ASC
       LIMIT ?`
    )
    .all(limit)

  const recentMemories: RecentMemoryItem[] = []
  for (const row of rows) {
    const hydrated = hydrateMemoryRowFromDb(row, now)
    if (!hydrated) continue
    const formatted = formatReadableMemory(hydrated)
    const retrievalCount = hydrated.retrievalCount ?? row.retrieval_count
    const usageCount = hydrated.usageCount ?? row.usage_count
    recentMemories.push({
      historyPreview: hydrated.historyPreview,
      id: hydrated.id,
      type: hydrated.type,
      scope: hydrated.scope ?? 'project',
      project: normalizeNullableText(hydrated.project),
      title: formatted.title,
      details: formatted.details,
      summary: formatted.summary,
      timestamp: hydrated.timestamp ?? row.timestamp,
      sourceSessionId: normalizeNullableText(hydrated.sourceSessionId ?? row.source_session_id),
      retrievalCount,
      usageCount,
      usageRatio: retrievalCount > 0 ? usageCount / retrievalCount : 0
    })
  }
  return recentMemories
}

function queryRecentSessions(
  db: Database,
  limit: number,
  options: { onlyWithActivity?: boolean } = {}
): SessionSummaryItem[] {
  const whereSql = options.onlyWithActivity ? `WHERE ${SESSION_HAS_ACTIVITY_SQL}` : ''
  return db
    .query<RawSessionHistoryRow, [number]>(
      `SELECT ${SESSION_HISTORY_SELECT_SQL}
       FROM session_history h
       ${whereSql}
       ORDER BY h.last_activity_at DESC, h.session_id ASC
       LIMIT ?`
    )
    .all(limit)
    .map(mapSessionHistoryRow)
}

function queryOverviewHealthAndActivity(
  db: Database,
  settings: PersistedNamespaceSettings,
  inProgressExtractions: number,
  maintenanceRunning: boolean,
  now: number
): {
  recentExtractions: ExtractionRunSummaryItem[]
  lastMaintenance: MaintenanceRunSummaryItem | null
  health: OverviewHealth
} {
  const recentExtRows = db
    .query<RawExtractionRunRow, []>(
      `SELECT ${EXTRACTION_RUN_WITH_HIST_SELECT_SQL}
       FROM extraction_runs e
       ORDER BY e.timestamp DESC, e.rowid DESC
       LIMIT 200`
    )
    .all()

  const recentExtractions: ExtractionRunSummaryItem[] = []
  const parsedRunsForWarnings: ExtractionRun[] = []
  for (const row of recentExtRows) {
    const parsed = parseExtractionRunRow(row)
    if (!parsed) continue
    parsedRunsForWarnings.push(parsed.parsed)
    if (recentExtractions.length < 5) {
      recentExtractions.push(parsed.summary)
    }
  }

  const lastExtractionAt = parsedRunsForWarnings.length > 0
    ? parsedRunsForWarnings[0]!.timestamp
    : null

  const lastMaintRow = db
    .query<RawMaintenanceRunRow, []>(
      `SELECT run_id, timestamp, dry_run, trigger, duration_ms, has_errors, payload_json
       FROM maintenance_runs
       ORDER BY timestamp DESC, rowid DESC
       LIMIT 1`
    )
    .get()
  const lastMaintenance = lastMaintRow ? parseMaintenanceRunRow(lastMaintRow) : null

  const safeInProgress = clampSafeNonNegativeInt(inProgressExtractions, 0)
  const warnings = collectExtractionWarnings(
    parsedRunsForWarnings,
    safeInProgress,
    now,
    SIDECAR_WARNING_OPTIONS
  )

  return {
    recentExtractions,
    lastMaintenance,
    health: {
      autoInject: settings.autoInject,
      autoExtract: settings.autoExtract,
      inProgressExtractions: safeInProgress,
      maintenanceRunning,
      lastExtractionAt,
      lastMaintenanceAt: lastMaintenance?.timestamp ?? null,
      warnings
    }
  }
}

export function getMemoryOverview(params: GetMemoryOverviewParams): MemoryOverviewResponse {
  const { db, namespace, settings, inProgressExtractions, maintenanceRunning } = params
  const now = clampSafeInt(params.nowMs ?? systemClock.now(), 0)
  const rawDays = params.days ?? DEFAULT_OVERVIEW_DAYS
  const days = Math.max(
    MIN_OVERVIEW_DAYS,
    Math.min(MAX_OVERVIEW_DAYS, Number.isFinite(rawDays) ? Math.trunc(rawDays) : DEFAULT_OVERVIEW_DAYS)
  )
  const topHelpfulLimit = Math.max(
    1,
    Math.min(
      20,
      clampSafeNonNegativeInt(params.topHelpfulLimit ?? DEFAULT_TOP_HELPFUL_LIMIT, DEFAULT_TOP_HELPFUL_LIMIT)
    )
  )

  const poolStats = params.storeStats ?? computeMemoryStats(db)

  // Opportunistic lazy snapshot upsert for today (throttled to at most once per 15m),
  // reusing `poolStats` to avoid scanning `memories` twice.
  try {
    upsertDailyStatsSnapshot(db, now, {
      minIntervalMs: OVERVIEW_SNAPSHOT_THROTTLE_MS,
      storeStats: poolStats
    })
  } catch {
    // non-fatal snapshot refresh
  }

  const todayStart = startOfDayUtc(now)
  const windowStart = todayStart - (days - 1) * DAY_MS

  const pool = buildPoolOverviewMetrics(db, windowStart, poolStats)
  const sessions = queryOverviewSessionKpis(db, windowStart)
  const injections = queryOverviewInjectionKpis(db, windowStart)
  const verdicts = queryOverviewVerdictKpis(db, windowStart)
  const tokens = queryOverviewTokenKpis(db, windowStart)
  const timeseries = buildOverviewTimeseries(db, windowStart, days)
  const topHelpful = queryOverviewTopHelpful(db, topHelpfulLimit, now)
  const recentMemories = queryOverviewRecentMemories(db, DEFAULT_RECENT_MEMORIES_LIMIT, now)
  const recentSessions = queryRecentSessions(db, 5)
  const recentActiveSessions = queryRecentSessions(db, 5, { onlyWithActivity: true })
  const { recentExtractions, lastMaintenance, health } = queryOverviewHealthAndActivity(
    db,
    settings,
    inProgressExtractions,
    maintenanceRunning,
    now
  )

  return {
    namespace,
    generatedAt: now,
    days,
    kpis: {
      activeMemories: pool.activeMemories,
      deprecatedMemories: pool.deprecatedMemories,
      totalMemories: pool.totalMemories,
      memoriesAddedInWindow: pool.memoriesAddedInWindow,
      totalSessions: sessions.totalSessions,
      sessionsInWindow: sessions.sessionsInWindow,
      helpedSessionsInWindow: sessions.helpedSessionsInWindow,
      activeSessions: sessions.activeSessions,
      injectionsInWindow: injections.injectionsInWindow,
      memoriesInjectedInWindow: injections.memoriesInjectedInWindow,
      avgRetrievalCount: pool.avgRetrievalCount,
      avgUsageCount: pool.avgUsageCount,
      helpfulnessRate: pool.helpfulnessRate,
      sessionHelpfulnessRate: verdicts.sessionHelpfulnessRate,
      ratedVerdictsInWindow: {
        helpful: verdicts.helpful,
        unhelpful: verdicts.unhelpful,
        pending: verdicts.pending
      },
      avgRetrievalMs: injections.avgRetrievalMs,
      tokensInWindow: tokens.tokensInWindow
    },
    breakdowns: {
      byType: pool.byType,
      byScope: pool.byScope,
      byProject: pool.byProject,
      byClient: {
        claudeCode: {
          sessions: sessions.claudeCodeSessions,
          injections: injections.claudeCodeInjections
        },
        codex: {
          sessions: sessions.codexSessions,
          injections: injections.codexInjections
        },
        antigravity: {
          sessions: sessions.antigravitySessions,
          injections: injections.antigravityInjections
        }
      },
      tokensBySource: tokens.tokensBySource
    },
    timeseries,
    topHelpful,
    recentMemories,
    recentSessions,
    recentActiveSessions,
    recentExtractions,
    lastMaintenance,
    health
  }
}
