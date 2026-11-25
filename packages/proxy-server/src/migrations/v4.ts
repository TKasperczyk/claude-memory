import type { Database } from 'bun:sqlite'
import { isPlainObject, type ExtractionRun } from '@claude-memory/core'
import {
  computeExtractionRunDenormColumns,
  extractHumanPromptPreview,
  normalizeProvider,
  sanitizePreviewText,
  stripTypePrefix,
  truncateAtWord
} from '../analytics/helpers.js'
import {
  prepareUpsertSessionMemoryVerdict,
  upsertSessionHistory
} from '../analytics/writes.js'
import { parseStringIdsArraySafe } from '../sqlite-bm25.js'

const EXTRACTION_RUNS_V4_COLUMNS: ReadonlyArray<readonly [name: string, ddl: string]> = [
  ['provider', 'ALTER TABLE extraction_runs ADD COLUMN provider TEXT;'],
  ['project', 'ALTER TABLE extraction_runs ADD COLUMN project TEXT;'],
  ['status', 'ALTER TABLE extraction_runs ADD COLUMN status TEXT;'],
  ['created_count', 'ALTER TABLE extraction_runs ADD COLUMN created_count INTEGER NOT NULL DEFAULT 0;'],
  ['updated_count', 'ALTER TABLE extraction_runs ADD COLUMN updated_count INTEGER NOT NULL DEFAULT 0;'],
  ['skipped_count', 'ALTER TABLE extraction_runs ADD COLUMN skipped_count INTEGER NOT NULL DEFAULT 0;'],
  ['total_tokens', 'ALTER TABLE extraction_runs ADD COLUMN total_tokens INTEGER NOT NULL DEFAULT 0;']
]

/**
 * Ensures all v4 columns exist on `extraction_runs` (safe on both v3->v4 migrations
 * and pre-existing databases whose `schema_meta.schema_version` row is missing).
 */
export function ensureExtractionRunsV4Columns(db: Database): void {
  const existingCols = new Set(
    db
      .query<{ name: string }, []>('PRAGMA table_info(extraction_runs)')
      .all()
      .map(c => c.name)
  )
  for (const [colName, ddl] of EXTRACTION_RUNS_V4_COLUMNS) {
    if (!existingCols.has(colName)) {
      db.exec(ddl)
    }
  }
}

/**
 * Backfills v4 analytics tables (`session_history`, `session_memory_verdicts`) and
 * denormalized `extraction_runs` columns from v3 tables inside the caller's `tx.immediate()`.
 *
 * Key invariants (P1-5 & P1-2a):
 * - Skips already-rated memory IDs (`rated_memory_ids_json`) so previously counted memories
 *   are never seeded as unrated `pending` verdicts that could be double-counted.
 * - Stamps `extraction_runs.provider` ONLY when an existing session is known from
 *   `active_sessions` or `session_injections` (never guesses `'anthropic'` or creates a
 *   phantom `session_history` row for orphaned runs).
 * - Populates `extraction_runs.{status, created_count, updated_count, skipped_count, total_tokens}`
 *   from each row's `payload_json` so SQL filtering/aggregation works immediately post-migration.
 * - Sanitizes all backfilled `first_prompt` and snippet previews via `sanitizePreviewText`.
 */
export function backfillV4FromV3(db: Database): void {
  const upsertVerdict = prepareUpsertSessionMemoryVerdict(db, 'backfill')
  const ratedBySessionKey = new Map<string, Set<string>>()

  // 1. Backfill from active_sessions (including pruned rows still within 24h)
  const activeRows = db
    .query<{
      session_id: string
      provider: string
      project: string | null
      cwd: string | null
      created_at: number
      last_seen_at: number
      compaction_epoch: number
      events_json: string
      injected_memories_json: string
      rated_memory_ids_json: string
    }, []>(
      `SELECT session_id, provider, project, cwd, created_at, last_seen_at,
              compaction_epoch, events_json, injected_memories_json, rated_memory_ids_json
       FROM active_sessions`
    )
    .all()

  for (const row of activeRows) {
    const provider = normalizeProvider(row.provider)
    const createdAt = row.created_at > 0 ? row.created_at : row.last_seen_at
    const lastActivityAt = Math.max(createdAt, row.last_seen_at)
    let firstPrompt: string | null = null
    let userTurnCount = 0

    const ratedIds = new Set<string>(parseStringIdsArraySafe(row.rated_memory_ids_json))
    if (ratedIds.size > 0) {
      ratedBySessionKey.set(`${row.session_id}\0${provider}`, ratedIds)
    }

    let parsedEvents: unknown[] = []
    try {
      const parsed = JSON.parse(row.events_json) as unknown
      if (Array.isArray(parsed)) parsedEvents = parsed
    } catch {
      parsedEvents = []
    }
    for (const ev of parsedEvents) {
      if (!ev || typeof ev !== 'object' || Array.isArray(ev)) continue
      const obj = ev as Record<string, unknown>
      if (obj.type === 'user' && typeof obj.text === 'string' && obj.text.trim()) {
        userTurnCount += 1
        if (!firstPrompt) {
          firstPrompt = extractHumanPromptPreview(obj.text, 240) || null
        }
      }
    }

    let parsedMemories: unknown[] = []
    try {
      const parsed = JSON.parse(row.injected_memories_json) as unknown
      if (Array.isArray(parsed)) parsedMemories = parsed
    } catch {
      parsedMemories = []
    }

    for (const item of parsedMemories) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) continue
      const entry = item as Record<string, unknown>
      const memId = typeof entry.id === 'string' ? entry.id.trim() : ''
      if (!memId) continue
      const promptCandidate = extractHumanPromptPreview(
        typeof entry.prompt === 'string' ? entry.prompt : null,
        240
      ) || null
      if (!firstPrompt && promptCandidate) firstPrompt = promptCandidate

      // P1-5: Skip already-rated IDs so previously counted memories don't sit pending
      // and risk a duplicate +1 on manual click.
      if (ratedIds.has(memId)) continue

      const snippet = truncateAtWord(
        stripTypePrefix(
          sanitizePreviewText(typeof entry.snippet === 'string' ? entry.snippet : '', 1000)
        ),
        240
      )
      const memType = typeof entry.type === 'string' && entry.type.trim() ? entry.type.trim() : null
      const injAt = typeof entry.injectedAt === 'number' && Number.isFinite(entry.injectedAt)
        ? Math.trunc(entry.injectedAt)
        : lastActivityAt
      const similarity = typeof entry.similarity === 'number' && Number.isFinite(entry.similarity)
        ? entry.similarity
        : null
      const score = typeof entry.score === 'number' && Number.isFinite(entry.score)
        ? entry.score
        : null
      const kw = entry.keywordMatch === true ? 1 : 0
      upsertVerdict({
        sessionId: row.session_id,
        provider,
        memoryId: memId,
        memoryType: memType,
        snippet,
        firstInjectedAt: injAt,
        lastInjectedAt: injAt,
        triggerKind: 'prompt',
        similarity,
        score,
        keywordMatch: kw
      })
    }

    upsertSessionHistory(
      db,
      { sessionId: row.session_id, provider },
      {
        project: row.project,
        cwd: row.cwd,
        firstPrompt,
        createdAt,
        activityAt: lastActivityAt,
        bumpLastActivity: true
      },
      {
        minTurnCount: userTurnCount,
        minCompactionCount: Math.max(0, row.compaction_epoch ?? 0)
      }
    )
  }

  // 2. Backfill from session_injections (durable 14d replay anchors)
  const injGroups = db
    .query<{
      session_id: string
      provider: string
      min_ts: number
      max_ts: number
      total_cnt: number
      prompt_cnt: number
      failure_cnt: number
      max_epoch: number
    }, []>(
      `SELECT session_id, provider,
              MIN(created_at) AS min_ts,
              MAX(created_at) AS max_ts,
              COUNT(*) AS total_cnt,
              SUM(CASE WHEN anchor_kind = 'prompt' THEN 1 ELSE 0 END) AS prompt_cnt,
              SUM(CASE WHEN anchor_kind = 'failure' THEN 1 ELSE 0 END) AS failure_cnt,
              MAX(compaction_epoch) AS max_epoch
       FROM session_injections
       GROUP BY session_id, provider`
    )
    .all()

  for (const grp of injGroups) {
    const provider = normalizeProvider(grp.provider)
    upsertSessionHistory(
      db,
      { sessionId: grp.session_id, provider },
      {
        createdAt: grp.min_ts,
        activityAt: grp.max_ts,
        bumpLastActivity: true,
        lastStatus: 'injected',
        overwriteLastStatus: false
      },
      {
        minInjectionEventCount: grp.total_cnt,
        minPromptInjectionCount: grp.prompt_cnt,
        minFailureInjectionCount: grp.failure_cnt,
        minCompactionCount: Math.max(0, grp.max_epoch ?? 0)
      }
    )
  }

  // Ensure verdict rows exist for unrated memory IDs referenced by session_injections
  const memMetaLookup = db.prepare<{ type: string; exact_text: string }, [string]>(
    `SELECT type, exact_text FROM memories WHERE id = ? LIMIT 1`
  )
  const rawInjections = db
    .query<{
      session_id: string
      provider: string
      anchor_kind: string
      memory_ids_json: string
      created_at: number
    }, []>(
      `SELECT session_id, provider, anchor_kind, memory_ids_json, created_at
       FROM session_injections`
    )
    .all()

  for (const row of rawInjections) {
    const provider = normalizeProvider(row.provider)
    const triggerKind = row.anchor_kind === 'failure' ? 'failure' : 'prompt'
    const ratedIds = ratedBySessionKey.get(`${row.session_id}\0${provider}`)
    let ids: string[] = []
    try {
      const parsed = JSON.parse(row.memory_ids_json) as unknown
      if (Array.isArray(parsed)) {
        ids = parsed.filter((v): v is string => typeof v === 'string' && v.trim().length > 0)
      }
    } catch {
      ids = []
    }
    for (const memId of ids) {
      const cleanMemId = memId.trim()
      if (!cleanMemId || ratedIds?.has(cleanMemId)) continue
      const meta = memMetaLookup.get(cleanMemId)
      const snippet = truncateAtWord(
        stripTypePrefix(sanitizePreviewText(meta?.exact_text ?? '', 1000)),
        240
      )
      upsertVerdict({
        sessionId: row.session_id,
        provider,
        memoryId: cleanMemId,
        memoryType: meta?.type ?? null,
        snippet,
        firstInjectedAt: row.created_at,
        lastInjectedAt: row.created_at,
        triggerKind,
        similarity: null,
        score: null,
        keywordMatch: triggerKind === 'failure' ? 1 : 0
      })
    }
  }

  // 3. Backfill denormalized columns & session rollups from extraction_runs
  const runRows = db
    .query<{
      run_id: string
      session_id: string
      timestamp: number
      record_count: number
      payload_json: string
    }, []>(
      `SELECT run_id, session_id, timestamp, record_count, payload_json
       FROM extraction_runs
       ORDER BY timestamp ASC`
    )
    .all()

  const updateRunDenormStmt = db.prepare(
    `UPDATE extraction_runs
     SET status = ?,
         created_count = ?,
         updated_count = ?,
         skipped_count = ?,
         total_tokens = ?
     WHERE run_id = ?`
  )

  const extAgg = new Map<string, {
    minTs: number
    maxTs: number
    runCount: number
    extractedCount: number
    firstPrompt: string | null
  }>()

  for (const row of runRows) {
    let fp: string | null = null
    try {
      const parsed = JSON.parse(row.payload_json) as unknown
      if (isPlainObject(parsed)) {
        const runObj = parsed as Partial<ExtractionRun>
        fp = extractHumanPromptPreview(
          typeof runObj.firstPrompt === 'string' ? runObj.firstPrompt : null,
          240
        ) || null
        const denorm = computeExtractionRunDenormColumns(runObj, {
          recordCount: row.record_count
        })
        updateRunDenormStmt.run(
          denorm.status,
          denorm.createdCount,
          denorm.updatedCount,
          denorm.skippedCount,
          denorm.totalTokens,
          row.run_id
        )
      }
    } catch {
      // ignore malformed payload; status remains NULL
    }

    const existing = extAgg.get(row.session_id)
    if (!existing) {
      extAgg.set(row.session_id, {
        minTs: row.timestamp,
        maxTs: row.timestamp,
        runCount: 1,
        extractedCount: Math.max(0, row.record_count ?? 0),
        firstPrompt: fp
      })
    } else {
      existing.minTs = Math.min(existing.minTs, row.timestamp)
      existing.maxTs = Math.max(existing.maxTs, row.timestamp)
      existing.runCount += 1
      existing.extractedCount += Math.max(0, row.record_count ?? 0)
      if (!existing.firstPrompt && fp) existing.firstPrompt = fp
    }
  }

  const findExistingSessionStmt = db.prepare<{ provider: string; project: string | null }, [string]>(
    `SELECT provider, project FROM session_history WHERE session_id = ? ORDER BY last_activity_at DESC LIMIT 1`
  )
  const findMemoryProjectStmt = db.prepare<{ project: string }, [string]>(
    `SELECT project FROM memories WHERE source_session_id = ? AND TRIM(project) != '' ORDER BY timestamp DESC LIMIT 1`
  )
  const updateExtCountsStmt = db.prepare(
    `UPDATE session_history
     SET extraction_run_count = MAX(extraction_run_count, ?),
         extracted_count = MAX(extracted_count, ?),
         last_extracted_at = MAX(COALESCE(last_extracted_at, 0), ?),
         first_prompt = COALESCE(NULLIF(first_prompt, ''), ?),
         project = COALESCE(project, ?)
     WHERE session_id = ? AND provider = ?`
  )
  const backfillExtRunMetaStmt = db.prepare(
    `UPDATE extraction_runs
     SET provider = COALESCE(provider, ?),
         project = COALESCE(project, ?)
     WHERE session_id = ?`
  )

  for (const [sessionId, agg] of extAgg.entries()) {
    const existingSession = findExistingSessionStmt.get(sessionId)
    const inferredProject =
      existingSession?.project
      ?? findMemoryProjectStmt.get(sessionId)?.project?.trim()
      ?? null

    if (existingSession) {
      const provider = normalizeProvider(existingSession.provider)
      updateExtCountsStmt.run(
        agg.runCount,
        agg.extractedCount,
        agg.maxTs,
        agg.firstPrompt,
        inferredProject,
        sessionId,
        provider
      )
      backfillExtRunMetaStmt.run(provider, inferredProject, sessionId)
    } else {
      // P1-5: Do NOT guess 'anthropic' or create a phantom session_history row when
      // the session is no longer in active_sessions or session_injections.
      backfillExtRunMetaStmt.run(null, inferredProject, sessionId)
    }
  }

  // 4. Sync unique_injected_count from backfilled session_memory_verdicts
  db.run(
    `UPDATE session_history
     SET unique_injected_count = (
       SELECT COUNT(*)
       FROM session_memory_verdicts v
       WHERE v.session_id = session_history.session_id
         AND v.provider = session_history.provider
     )`
  )
}
