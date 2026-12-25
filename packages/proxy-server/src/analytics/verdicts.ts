import {
  systemClock,
  isTeamRecordId,
  type InjectedMemoryEntry,
  type MemoryCounterDelta
} from '@claude-memory/core'
import { clampSafeInt } from '../sqlite-bm25.js'
import { retireHelpfulNoticesForMemory } from '../sqlite-helpful-notices.js'
import type { WireProvider } from '../wire-types.js'
import {
  computeEffectiveVerdict,
  finiteOrNull,
  normalizeNullableVerdict,
  normalizeProvider,
  normalizeRecordType,
  sanitizePreviewText
} from './helpers.js'
import type {
  ApplyAutoSessionVerdictsParams,
  ApplyAutoSessionVerdictsResult,
  MemoryVerdict,
  SetManualSessionVerdictParams,
  SetManualSessionVerdictResult
} from './types.js'
import { syncSessionHistoryVerdictCounts, upsertSessionHistory } from './writes.js'

/**
 * Synchronously persists automated LLM usefulness verdicts into `session_memory_verdicts`,
 * honors any existing manual `user_verdict` and `usage_counted` flag so counters
 * are never double-incremented or clobbered, updates `session_history` verdict rollups
 * (without bumping `last_activity_at`), and applies exact `usageDelta` adjustments via
 * `store.incrementCountersInTx` inside the same `tx.immediate()`.
 *
 * Refreshes vector cache metadata strictly AFTER `tx.immediate()` commits.
 */
export function applyAutoSessionVerdicts(
  params: ApplyAutoSessionVerdictsParams
): ApplyAutoSessionVerdictsResult {
  const { db, store, sessionId, provider, helpfulIds } = params
  const ratedAt = clampSafeInt(params.ratedAt, 0)

  const uniqueMemories = new Map<string, InjectedMemoryEntry>()
  for (const mem of params.memories) {
    const id = typeof mem?.id === 'string' ? mem.id.trim() : ''
    if (!id || uniqueMemories.has(id)) continue
    uniqueMemories.set(id, mem)
  }

  if (uniqueMemories.size === 0) {
    return {
      updatedCount: 0,
      usageDeltasApplied: 0,
      sessionCounts: {
        helpfulCount: 0,
        unhelpfulCount: 0,
        ratedCount: 0,
        uniqueInjectedCount: 0
      }
    }
  }

  let updatedCount = 0
  let counterDeltas: MemoryCounterDelta[] = []
  let utilityChangedIds: string[] = []
  let sessionCounts = {
    helpfulCount: 0,
    unhelpfulCount: 0,
    ratedCount: 0,
    uniqueInjectedCount: 0
  }

  const tx = db.transaction(() => {
    upsertSessionHistory(
      db,
      { sessionId, provider },
      {
        project: params.project,
        cwd: params.cwd,
        activityAt: ratedAt,
        bumpLastActivity: false
      }
    )

    const selectExistingStmt = db.prepare<
      { user_verdict: string | null; usage_counted: number },
      [string, string, string]
    >(
      `SELECT user_verdict, usage_counted
       FROM session_memory_verdicts
       WHERE session_id = ? AND provider = ? AND memory_id = ?`
    )
    const updateExistingStmt = db.prepare(
      `UPDATE session_memory_verdicts
       SET auto_verdict = ?,
           auto_rated_at = ?,
           usage_counted = ?
       WHERE session_id = ? AND provider = ? AND memory_id = ?`
    )
    const insertNewStmt = db.prepare(
      `INSERT INTO session_memory_verdicts (
        session_id, provider, memory_id, memory_type, snippet,
        first_injected_at, last_injected_at, inject_count, trigger_kind,
        similarity, score, keyword_match,
        auto_verdict, auto_rated_at, user_verdict, user_rated_at, usage_counted
      ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, 'prompt', ?, ?, ?, ?, ?, NULL, NULL, ?)`
    )

    const deltas: MemoryCounterDelta[] = []

    for (const [memoryId, mem] of uniqueMemories.entries()) {
      const autoVerdict: MemoryVerdict = helpfulIds.has(memoryId) ? 'helpful' : 'unhelpful'
      const existing = selectExistingStmt.get(sessionId, provider, memoryId)

      if (existing) {
        const prevCounted = existing.usage_counted ? 1 : 0
        const userVerdict = normalizeNullableVerdict(existing.user_verdict)
        const effective = computeEffectiveVerdict(autoVerdict, userVerdict)
        const nextCounted = effective === 'helpful' ? 1 : 0
        const usageDelta = nextCounted - prevCounted

        updateExistingStmt.run(
          autoVerdict,
          ratedAt,
          nextCounted,
          sessionId,
          provider,
          memoryId
        )
        updatedCount += 1

        if (usageDelta !== 0) {
          deltas.push({
            id: memoryId,
            usageDelta,
            ...(usageDelta > 0 ? { lastUsed: ratedAt } : {})
          })
        }
      } else {
        const nextCounted = autoVerdict === 'helpful' ? 1 : 0
        const injAt = clampSafeInt(mem.injectedAt, ratedAt)
        const snippet = sanitizePreviewText(mem.snippet, 240) || memoryId
        const memType = mem.type ? normalizeRecordType(mem.type) : null
        const similarity = finiteOrNull(mem.similarity)
        const score = finiteOrNull(mem.score)
        const kw = mem.keywordMatch === true ? 1 : 0

        insertNewStmt.run(
          sessionId,
          provider,
          memoryId,
          memType,
          snippet,
          injAt,
          injAt,
          similarity,
          score,
          kw,
          autoVerdict,
          ratedAt,
          nextCounted
        )
        updatedCount += 1

        if (nextCounted > 0) {
          deltas.push({
            id: memoryId,
            usageDelta: 1,
            lastUsed: ratedAt
          })
        }
      }
    }

    sessionCounts = syncSessionHistoryVerdictCounts(db, sessionId, provider)
    counterDeltas = deltas

    const personalDeltas = counterDeltas.filter(delta => !isTeamRecordId(delta.id))
    if (personalDeltas.length > 0) {
      utilityChangedIds = store.incrementCountersInTx(db, personalDeltas)
    }
  })
  tx.immediate()

  if (utilityChangedIds.length > 0) {
    store.refreshVectorCacheMetadataForActiveIds?.(db, utilityChangedIds)
  }

  const teamUsageDeltas = counterDeltas.filter(delta => isTeamRecordId(delta.id))
  return {
    updatedCount,
    usageDeltasApplied: counterDeltas.length - teamUsageDeltas.length,
    ...(teamUsageDeltas.length ? { teamUsageDeltas } : {}),
    sessionCounts
  }
}

/**
 * Synchronously and atomically updates a manual user helpfulness verdict
 * (`'helpful' | 'unhelpful' | null`), adjusts `memories.usage_count` via
 * `store.incrementCountersInTx`, and syncs `session_history.{helpful_count,
 * unhelpful_count, rated_count}` inside a single `tx.immediate()`.
 *
 * Refreshes vector cache metadata strictly AFTER `tx.immediate()` commits.
 */
export function setManualSessionVerdict(
  params: SetManualSessionVerdictParams
): SetManualSessionVerdictResult {
  const { db, store, sessionId, memoryId, verdict } = params
  const nowMs = clampSafeInt(params.nowMs ?? systemClock.now(), 0)

  let failure: { ok: false; code: 'not_found' | 'ambiguous_provider'; message: string } | null = null
  let resolvedProvider: WireProvider = 'anthropic'
  let autoVerdict: MemoryVerdict | null = null
  let nextUserVerdict: MemoryVerdict | null = verdict
  let effectiveVerdict: MemoryVerdict | null = null
  let usageDelta: -1 | 0 | 1 = 0
  let utilityChangedIds: string[] = []
  let sessionCounts = {
    helpfulCount: 0,
    unhelpfulCount: 0,
    ratedCount: 0
  }

  const tx = db.transaction(() => {
    let row: {
      provider: string
      auto_verdict: string | null
      user_verdict: string | null
      usage_counted: number
    } | null = null

    if (params.provider) {
      row = db
        .query<
          {
            provider: string
            auto_verdict: string | null
            user_verdict: string | null
            usage_counted: number
          },
          [string, string, string]
        >(
          `SELECT provider, auto_verdict, user_verdict, usage_counted
           FROM session_memory_verdicts
           WHERE session_id = ? AND provider = ? AND memory_id = ?`
        )
        .get(sessionId, params.provider, memoryId)
      if (!row) {
        failure = {
          ok: false,
          code: 'not_found',
          message: 'Injected memory verdict not found for this session'
        }
        return
      }
    } else {
      const matches = db
        .query<
          {
            provider: string
            auto_verdict: string | null
            user_verdict: string | null
            usage_counted: number
          },
          [string, string]
        >(
          `SELECT provider, auto_verdict, user_verdict, usage_counted
           FROM session_memory_verdicts
           WHERE session_id = ? AND memory_id = ?`
        )
        .all(sessionId, memoryId)
      if (matches.length === 0) {
        failure = {
          ok: false,
          code: 'not_found',
          message: 'Injected memory verdict not found for this session'
        }
        return
      }
      if (matches.length > 1) {
        failure = {
          ok: false,
          code: 'ambiguous_provider',
          message: 'Provider is required when session has verdicts for multiple clients'
        }
        return
      }
      row = matches[0]!
    }

    resolvedProvider = normalizeProvider(row.provider)
    autoVerdict = normalizeNullableVerdict(row.auto_verdict)
    nextUserVerdict = verdict
    effectiveVerdict = computeEffectiveVerdict(autoVerdict, nextUserVerdict)

    const prevCounted = row.usage_counted ? 1 : 0
    const nextCounted = effectiveVerdict === 'helpful' ? 1 : 0
    usageDelta = (nextCounted - prevCounted) as -1 | 0 | 1
    const nextUserRatedAt = nextUserVerdict !== null ? nowMs : null

    db.run(
      `UPDATE session_memory_verdicts
       SET user_verdict = ?,
           user_rated_at = ?,
           usage_counted = ?
       WHERE session_id = ? AND provider = ? AND memory_id = ?`,
      nextUserVerdict,
      nextUserRatedAt,
      nextCounted,
      sessionId,
      resolvedProvider,
      memoryId
    )

    if (effectiveVerdict !== 'helpful') {
      retireHelpfulNoticesForMemory(db, sessionId, resolvedProvider, memoryId)
    }

    const synced = syncSessionHistoryVerdictCounts(db, sessionId, resolvedProvider)
    sessionCounts = {
      helpfulCount: synced.helpfulCount,
      unhelpfulCount: synced.unhelpfulCount,
      ratedCount: synced.ratedCount
    }

    if (usageDelta !== 0 && !isTeamRecordId(memoryId)) {
      utilityChangedIds = store.incrementCountersInTx(db, [
        {
          id: memoryId,
          usageDelta,
          ...(usageDelta > 0 ? { lastUsed: nowMs } : {})
        }
      ])
    }
  })
  tx.immediate()

  if (failure) {
    return failure
  }

  if (utilityChangedIds.length > 0) {
    store.refreshVectorCacheMetadataForActiveIds?.(db, utilityChangedIds)
  }

  const memRow = db
    .query<{ retrieval_count: number; usage_count: number }, [string]>(
      `SELECT retrieval_count, usage_count FROM memories WHERE id = ? LIMIT 1`
    )
    .get(memoryId)

  const recordStats = memRow
    ? {
        retrievalCount: memRow.retrieval_count,
        usageCount: memRow.usage_count,
        usageRatio: memRow.retrieval_count > 0 ? memRow.usage_count / memRow.retrieval_count : 0
      }
    : null

  return {
    ok: true,
    sessionId,
    provider: resolvedProvider,
    memoryId,
    autoVerdict,
    userVerdict: nextUserVerdict,
    effectiveVerdict,
    usageDelta,
    sessionCounts,
    recordStats
  }
}
