import type { Database } from 'bun:sqlite'
import { clampSafeInt, clampSafeNonNegativeInt } from '../sqlite-bm25.js'
import type { WireProvider } from '../wire-types.js'
import {
  extractHumanPromptPreview,
  finiteOrNull,
  normalizeInjectionStatus,
  normalizeNullableText,
  normalizeRecordType,
  sanitizePreviewText,
  stripTypePrefix,
  truncateAtWord
} from './helpers.js'
import type {
  RecordCompactionSessionHistoryParams,
  RecordExtractionSessionHistoryParams,
  RecordObservedSessionActivityParams,
  RecordSessionInjectionEventParams,
  SessionHistoryDeltas,
  SessionHistoryKey,
  SessionHistoryMeta,
  SessionInjectionMatchItem
} from './types.js'

const UPSERT_SESSION_HISTORY_SQL = `
INSERT INTO session_history (
  session_id, provider, project, cwd, first_prompt,
  created_at, last_activity_at,
  turn_count, prompt_eval_count, injection_event_count,
  prompt_injection_count, failure_injection_count,
  extracted_count, extraction_run_count, compaction_count,
  last_status, last_extracted_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(session_id, provider) DO UPDATE SET
  project = COALESCE(excluded.project, session_history.project),
  cwd = COALESCE(excluded.cwd, session_history.cwd),
  first_prompt = COALESCE(NULLIF(session_history.first_prompt, ''), excluded.first_prompt),
  created_at = CASE
    WHEN session_history.created_at > 0 AND excluded.created_at > 0
      THEN MIN(session_history.created_at, excluded.created_at)
    ELSE MAX(session_history.created_at, excluded.created_at)
  END,
  last_activity_at = CASE
    WHEN ? = 1 THEN MAX(session_history.last_activity_at, excluded.last_activity_at)
    ELSE session_history.last_activity_at
  END,
  turn_count = MAX(session_history.turn_count + ?, ?),
  prompt_eval_count = session_history.prompt_eval_count + excluded.prompt_eval_count,
  injection_event_count = MAX(session_history.injection_event_count + ?, ?),
  prompt_injection_count = MAX(session_history.prompt_injection_count + ?, ?),
  failure_injection_count = MAX(session_history.failure_injection_count + ?, ?),
  extracted_count = session_history.extracted_count + excluded.extracted_count,
  extraction_run_count = session_history.extraction_run_count + excluded.extraction_run_count,
  compaction_count = CASE
    WHEN ? = 1 THEN MAX(session_history.compaction_count + 1, excluded.compaction_count)
    ELSE MAX(session_history.compaction_count, excluded.compaction_count)
  END,
  last_status = CASE
    WHEN ? = 1 THEN COALESCE(excluded.last_status, session_history.last_status)
    ELSE COALESCE(session_history.last_status, excluded.last_status)
  END,
  last_extracted_at = CASE
    WHEN excluded.last_extracted_at IS NOT NULL
      THEN MAX(COALESCE(session_history.last_extracted_at, 0), excluded.last_extracted_at)
    ELSE session_history.last_extracted_at
  END
`

/**
 * Unified `session_history` upsert shared across runtime write paths and v3->v4 backfill.
 */
export function upsertSessionHistory(
  db: Database,
  key: SessionHistoryKey,
  meta: SessionHistoryMeta,
  deltas: SessionHistoryDeltas = {}
): void {
  if (!key.sessionId) return
  const activityAt = clampSafeInt(meta.activityAt, 0)
  const createdAt = clampSafeInt(meta.createdAt ?? activityAt, 0)
  const bumpLastActivity = meta.bumpLastActivity === false ? 0 : 1
  const overwriteLastStatus = meta.overwriteLastStatus === true ? 1 : 0
  const cleanProject = normalizeNullableText(meta.project)
  const cleanCwd = normalizeNullableText(meta.cwd)
  const cleanFirstPrompt = normalizeNullableText(meta.firstPrompt)
  const cleanLastStatus = normalizeNullableText(meta.lastStatus)
  const lastExtractedAt = meta.lastExtractedAt !== undefined && meta.lastExtractedAt !== null
    ? clampSafeInt(meta.lastExtractedAt, 0)
    : null

  const turnDelta = clampSafeNonNegativeInt(deltas.turnCountDelta ?? 0, 0)
  const minTurn = clampSafeNonNegativeInt(deltas.minTurnCount ?? 0, 0)
  const promptEvalDelta = clampSafeNonNegativeInt(deltas.promptEvalCountDelta ?? 0, 0)
  const injEventDelta = clampSafeNonNegativeInt(deltas.injectionEventCountDelta ?? 0, 0)
  const minInjEvent = clampSafeNonNegativeInt(deltas.minInjectionEventCount ?? 0, 0)
  const promptInjDelta = clampSafeNonNegativeInt(deltas.promptInjectionCountDelta ?? 0, 0)
  const minPromptInj = clampSafeNonNegativeInt(deltas.minPromptInjectionCount ?? 0, 0)
  const failureInjDelta = clampSafeNonNegativeInt(deltas.failureInjectionCountDelta ?? 0, 0)
  const minFailureInj = clampSafeNonNegativeInt(deltas.minFailureInjectionCount ?? 0, 0)
  const extractedDelta = clampSafeNonNegativeInt(deltas.extractedCountDelta ?? 0, 0)
  const extractionRunDelta = clampSafeNonNegativeInt(deltas.extractionRunCountDelta ?? 0, 0)
  const minCompaction = clampSafeNonNegativeInt(deltas.minCompactionCount ?? 0, 0)
  const incrementCompaction = deltas.incrementCompaction === true ? 1 : 0

  db.run(
    UPSERT_SESSION_HISTORY_SQL,
    key.sessionId,
    key.provider,
    cleanProject,
    cleanCwd,
    cleanFirstPrompt,
    createdAt,
    activityAt,
    Math.max(turnDelta, minTurn),
    promptEvalDelta,
    Math.max(injEventDelta, minInjEvent),
    Math.max(promptInjDelta, minPromptInj),
    Math.max(failureInjDelta, minFailureInj),
    extractedDelta,
    extractionRunDelta,
    minCompaction,
    cleanLastStatus,
    lastExtractedAt,
    bumpLastActivity,
    turnDelta,
    minTurn,
    injEventDelta,
    minInjEvent,
    promptInjDelta,
    minPromptInj,
    failureInjDelta,
    minFailureInj,
    incrementCompaction,
    overwriteLastStatus
  )
}

export interface UpsertSessionMemoryVerdictRow {
  sessionId: string
  provider: WireProvider
  memoryId: string
  memoryType: string | null
  snippet: string
  firstInjectedAt: number
  lastInjectedAt: number
  triggerKind: 'prompt' | 'failure'
  similarity: number | null
  score: number | null
  keywordMatch: number
}

/**
 * Prepares a unified `session_memory_verdicts` upsert statement for runtime injection
 * recording (`mode: 'runtime'`) or idempotent v3->v4 backfill (`mode: 'backfill'`).
 */
export function prepareUpsertSessionMemoryVerdict(
  db: Database,
  mode: 'runtime' | 'backfill'
): (row: UpsertSessionMemoryVerdictRow) => void {
  const isRuntime = mode === 'runtime'
  const stmt = db.prepare(
    `INSERT INTO session_memory_verdicts (
      session_id, provider, memory_id, memory_type, snippet,
      first_injected_at, last_injected_at, inject_count, trigger_kind,
      similarity, score, keyword_match
    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
    ON CONFLICT(session_id, provider, memory_id) DO UPDATE SET
      memory_type = ${
        isRuntime
          ? 'COALESCE(excluded.memory_type, session_memory_verdicts.memory_type)'
          : 'COALESCE(session_memory_verdicts.memory_type, excluded.memory_type)'
      },
      snippet = CASE
        WHEN ${isRuntime ? "excluded.snippet != ''" : "session_memory_verdicts.snippet = ''"}
          THEN excluded.snippet
        ELSE session_memory_verdicts.snippet
      END,
      first_injected_at = CASE
        WHEN session_memory_verdicts.first_injected_at > 0 AND excluded.first_injected_at > 0
          THEN MIN(session_memory_verdicts.first_injected_at, excluded.first_injected_at)
        ELSE MAX(session_memory_verdicts.first_injected_at, excluded.first_injected_at)
      END,
      last_injected_at = MAX(session_memory_verdicts.last_injected_at, excluded.last_injected_at)${
        isRuntime
          ? `,
      inject_count = session_memory_verdicts.inject_count + 1,
      similarity = COALESCE(excluded.similarity, session_memory_verdicts.similarity),
      score = COALESCE(excluded.score, session_memory_verdicts.score),
      keyword_match = MAX(session_memory_verdicts.keyword_match, excluded.keyword_match)`
          : ''
      }`
  )

  return (row: UpsertSessionMemoryVerdictRow) => {
    stmt.run(
      row.sessionId,
      row.provider,
      row.memoryId,
      row.memoryType,
      row.snippet,
      row.firstInjectedAt,
      row.lastInjectedAt,
      row.triggerKind,
      row.similarity,
      row.score,
      row.keywordMatch
    )
  }
}

export function syncSessionHistoryVerdictCounts(
  db: Database,
  sessionId: string,
  provider: WireProvider
): {
  helpfulCount: number
  unhelpfulCount: number
  ratedCount: number
  uniqueInjectedCount: number
} {
  const counts = db
    .query<
      {
        unique_cnt: number
        helpful_cnt: number | null
        unhelpful_cnt: number | null
        rated_cnt: number | null
      },
      [string, string]
    >(
      `SELECT
        COUNT(*) AS unique_cnt,
        SUM(CASE WHEN COALESCE(user_verdict, auto_verdict) = 'helpful' THEN 1 ELSE 0 END) AS helpful_cnt,
        SUM(CASE WHEN COALESCE(user_verdict, auto_verdict) = 'unhelpful' THEN 1 ELSE 0 END) AS unhelpful_cnt,
        SUM(CASE WHEN COALESCE(user_verdict, auto_verdict) IS NOT NULL THEN 1 ELSE 0 END) AS rated_cnt
       FROM session_memory_verdicts
       WHERE session_id = ? AND provider = ?`
    )
    .get(sessionId, provider)

  const uniqueInjectedCount = counts?.unique_cnt ?? 0
  const helpfulCount = counts?.helpful_cnt ?? 0
  const unhelpfulCount = counts?.unhelpful_cnt ?? 0
  const ratedCount = counts?.rated_cnt ?? 0

  db.run(
    `UPDATE session_history
     SET unique_injected_count = ?,
         helpful_count = ?,
         unhelpful_count = ?,
         rated_count = ?
     WHERE session_id = ? AND provider = ?`,
    uniqueInjectedCount,
    helpfulCount,
    unhelpfulCount,
    ratedCount,
    sessionId,
    provider
  )

  return {
    helpfulCount,
    unhelpfulCount,
    ratedCount,
    uniqueInjectedCount
  }
}

/**
 * Upserts `session_history` when observed transcript events are appended.
 * Designed to run inside an existing `tx.immediate()` (e.g. `appendEvents`).
 */
export function recordObservedSessionActivity(
  db: Database,
  params: RecordObservedSessionActivityParams
): void {
  if (!params.sessionId) return
  const firstPrompt = params.firstPrompt !== undefined
    ? normalizeNullableText(params.firstPrompt)
    : (extractHumanPromptPreview(params.firstPromptCandidate, 240) || null)
  upsertSessionHistory(
    db,
    { sessionId: params.sessionId, provider: params.provider },
    {
      project: params.project,
      cwd: params.cwd,
      firstPrompt,
      activityAt: params.nowMs,
      bumpLastActivity: true
    },
    {
      turnCountDelta: clampSafeNonNegativeInt(params.userTurnDelta, 0)
    }
  )
}

/**
 * Increments `session_history.compaction_count` when compaction epoch advances.
 * Designed to run inside `advanceCompactionEpochTx`.
 */
export function recordCompactionInSessionHistory(
  db: Database,
  params: RecordCompactionSessionHistoryParams
): void {
  if (!params.sessionId) return
  const minEpoch = Math.max(1, clampSafeNonNegativeInt(params.newEpoch ?? 1, 1))
  upsertSessionHistory(
    db,
    { sessionId: params.sessionId, provider: params.provider },
    {
      project: params.project,
      cwd: params.cwd,
      activityAt: params.nowMs,
      bumpLastActivity: true
    },
    {
      minCompactionCount: minEpoch,
      incrementCompaction: true
    }
  )
}

/**
 * Records a per-turn retrieval/injection audit event in `session_injection_events`,
 * upserts injected memories into `session_memory_verdicts`, and updates `session_history`
 * rollups atomically inside a single `tx.immediate()`.
 *
 * NEVER call this on `replay`, `noop`, or `compaction` turns.
 */
export function recordSessionInjectionEvent(
  db: Database,
  params: RecordSessionInjectionEventParams
): void {
  if (!params.sessionId) return
  const now = clampSafeInt(params.nowMs, 0)
  const kind = params.kind === 'failure' ? 'failure' : 'prompt'
  const status = normalizeInjectionStatus(params.status)
  const pipeline = (params.pipeline && params.pipeline.trim()) || 'short-circuit'
  let triggerPreview: string
  let firstPrompt: string | null = null
  if (kind === 'prompt') {
    const rawTrigger = params.triggerPreview
    const rawFirst = params.firstPromptCandidate
    if (rawFirst === undefined || rawFirst === rawTrigger) {
      triggerPreview = extractHumanPromptPreview(rawFirst ?? rawTrigger, 300)
      firstPrompt = truncateAtWord(triggerPreview, 240) || null
    } else {
      triggerPreview = extractHumanPromptPreview(rawTrigger, 300)
      firstPrompt = extractHumanPromptPreview(rawFirst, 240) || null
    }
  } else {
    triggerPreview = sanitizePreviewText(params.triggerPreview, 300)
  }
  const abstainReason = normalizeNullableText(params.abstainReason ?? params.telemetry?.abstainReason)
  const tel = params.telemetry
  const stage1Candidates = clampSafeNonNegativeInt(params.stage1Candidates ?? tel?.stage1CandidateCount ?? 0, 0)
  const bm25Hits = clampSafeNonNegativeInt(params.bm25Hits ?? tel?.bm25HitCount ?? 0, 0)
  const vectorHits = clampSafeNonNegativeInt(params.vectorHits ?? tel?.vectorHitCount ?? 0, 0)
  const suppressedCount = clampSafeNonNegativeInt(params.suppressedCount ?? tel?.suppressedCount ?? 0, 0)
  const rerankerCalled = (params.rerankerCalled ?? tel?.rerankerCalled ?? false) ? 1 : 0
  const rerankerAbstained = (params.rerankerAbstained ?? tel?.rerankerAbstained ?? false) ? 1 : 0
  const injectedCount = clampSafeNonNegativeInt(params.injectedCount, 0)
  const contextChars = clampSafeNonNegativeInt(params.contextChars, 0)
  const totalMs = clampSafeNonNegativeInt(params.totalMs, 0)
  const safeEpoch = clampSafeNonNegativeInt(params.compactionEpoch, 0)

  const matchItems: SessionInjectionMatchItem[] = []
  const verdictInputs: Array<{
    id: string
    type: ReturnType<typeof normalizeRecordType>
    snippet: string
    similarity: number | null
    score: number | null
    keywordMatch: number
  }> = []

  if (status === 'injected' && params.matches && params.matches.length > 0) {
    const seenIds = new Set<string>()
    for (const m of params.matches) {
      const id = typeof m.id === 'string' ? m.id.trim() : ''
      if (!id || seenIds.has(id)) continue
      seenIds.add(id)
      const type = normalizeRecordType(m.type)
      const matchSnippet = truncateAtWord(
        stripTypePrefix(sanitizePreviewText(m.snippet ?? m.verdictSnippet, 1000)),
        160
      ) || id
      const verdictSnippet = truncateAtWord(
        stripTypePrefix(sanitizePreviewText(m.verdictSnippet ?? m.snippet, 1000)),
        240
      ) || matchSnippet
      const similarity = finiteOrNull(m.similarity)
      const score = finiteOrNull(m.score)
      const keywordMatch = m.keywordMatch === true

      matchItems.push({
        id,
        type,
        snippet: matchSnippet,
        ...(similarity !== null ? { similarity } : {}),
        ...(keywordMatch ? { keywordMatch: true } : {}),
        ...(score !== null ? { score } : {})
      })
      verdictInputs.push({
        id,
        type,
        snippet: verdictSnippet,
        similarity,
        score,
        keywordMatch: keywordMatch ? 1 : 0
      })
    }
  }

  const isInjected = status === 'injected' ? 1 : 0
  const promptEvalDelta = kind === 'prompt' ? 1 : 0
  const promptInjDelta = kind === 'prompt' && status === 'injected' ? 1 : 0
  const failureInjDelta = kind === 'failure' && status === 'injected' ? 1 : 0

  const tx = db.transaction(() => {
    db.run(
      `INSERT INTO session_injection_events (
        session_id, provider, compaction_epoch, kind, status, pipeline,
        trigger_preview, abstain_reason, stage1_candidates, bm25_hits, vector_hits,
        suppressed_count, reranker_called, reranker_abstained, injected_count,
        context_chars, total_ms, matches_json, created_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      params.sessionId,
      params.provider,
      safeEpoch,
      kind,
      status,
      pipeline,
      triggerPreview,
      abstainReason,
      stage1Candidates,
      bm25Hits,
      vectorHits,
      suppressedCount,
      rerankerCalled,
      rerankerAbstained,
      injectedCount,
      contextChars,
      totalMs,
      JSON.stringify(matchItems),
      now
    )

    if (verdictInputs.length > 0) {
      const upsertVerdict = prepareUpsertSessionMemoryVerdict(db, 'runtime')
      for (const v of verdictInputs) {
        upsertVerdict({
          sessionId: params.sessionId,
          provider: params.provider,
          memoryId: v.id,
          memoryType: v.type,
          snippet: v.snippet,
          firstInjectedAt: now,
          lastInjectedAt: now,
          triggerKind: kind,
          similarity: v.similarity,
          score: v.score,
          keywordMatch: v.keywordMatch
        })
      }
    }

    upsertSessionHistory(
      db,
      { sessionId: params.sessionId, provider: params.provider },
      {
        project: params.project,
        cwd: params.cwd,
        firstPrompt,
        activityAt: now,
        bumpLastActivity: true,
        lastStatus: status,
        overwriteLastStatus: true
      },
      {
        promptEvalCountDelta: promptEvalDelta,
        injectionEventCountDelta: isInjected,
        promptInjectionCountDelta: promptInjDelta,
        failureInjectionCountDelta: failureInjDelta
      }
    )

    if (verdictInputs.length > 0) {
      syncSessionHistoryVerdictCounts(db, params.sessionId, params.provider)
    }
  })
  tx.immediate()
}

/**
 * Updates `session_history` extraction counters after a background extraction run finishes.
 * Intentionally does NOT bump `last_activity_at` on existing sessions so background extraction
 * never skews "recent" sorting, per-day session counts, or retention windows.
 */
export function recordExtractionInSessionHistory(
  db: Database,
  params: RecordExtractionSessionHistoryParams
): void {
  if (!params.sessionId) return
  const ts = clampSafeInt(params.timestamp, 0)
  const delta = clampSafeNonNegativeInt(params.extractedCountDelta, 0)
  const lastExtractedAt = params.succeeded ? ts : null

  const tx = db.transaction(() => {
    upsertSessionHistory(
      db,
      { sessionId: params.sessionId, provider: params.provider },
      {
        project: params.project,
        cwd: params.cwd,
        firstPrompt: extractHumanPromptPreview(params.firstPrompt, 240) || null,
        activityAt: ts,
        bumpLastActivity: false,
        lastExtractedAt
      },
      {
        extractedCountDelta: delta,
        extractionRunCountDelta: 1
      }
    )
  })
  tx.immediate()
}
