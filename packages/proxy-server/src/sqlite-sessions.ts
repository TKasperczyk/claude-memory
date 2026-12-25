import type { Database, SQLQueryBindings } from 'bun:sqlite'
import {
  DAY_MS,
  DEFAULT_SERVER_EMBEDDING_DIM,
  DEFAULT_SETTINGS,
  HOUR_MS,
  appendRecentlyInjectedIds,
  coerceMemoryEntries,
  coerceSessionRecord,
  computeIncrementalStartIndex,
  dedupeInjectedMemories,
  isCatchAllDirectory,
  isEphemeralWorktreePath,
  isPlainObject,
  isStandaloneVardePeerMessage,
  normalizePortableProject,
  redactSecretValues,
  redactSecrets,
  stripStandaloneWrappersForView,
  systemClock,
  type Clock,
  type CoreTranscriptEvent,
  type InjectedMemoryEntry,
  type InjectionSessionRecord,
  type SessionSuppressionStore
} from '@claude-memory/core'
import { encodeClaudeProjectSlug } from './anthropic-parser.js'
import { validateNamespace, type NamespaceDbPool } from './db.js'
import {
  extractHumanPromptPreview,
  normalizeProvider,
  recordCompactionInSessionHistory,
  recordObservedSessionActivity
} from './sqlite-analytics.js'
import {
  clampSafeInt,
  clampSafeNonNegativeInt,
  parseJsonArraySafe,
  parseStringIdsArraySafe
} from './sqlite-bm25.js'
import {
  CONFLICTED_NOTICE_USER_ID,
  mergeSessionNoticeUserId,
  retireSessionHelpfulNotices
} from './sqlite-helpful-notices.js'
import { decodeFloat32Blob, encodeFloat32Blob } from './vector-index.js'
import type { WireProvider } from './wire-types.js'

export const DEFAULT_MAX_RETAINED_EXTRACTED_EVENTS = 200
export const DEFAULT_EXTRACTION_BACKOFF_BASE_MS = 60_000
export const DEFAULT_EXTRACTION_BACKOFF_MAX_MS = HOUR_MS
export const DEFAULT_FAILED_SESSION_RETENTION_MS = DAY_MS

export interface StoredInjectionRow {
  anchorKey: string
  anchorKind: 'prompt' | 'failure'
  occurrenceIdx: number
  injectedText: string
  memoryIds: string[]
  createdAt: number
  previousResponseId?: string | null
}

export interface SessionEpochState {
  maxEpoch: number
  lastProgressBytes: number | null
}

export interface SessionAnchorRef {
  anchorKey: string
  occurrenceIdx: number
}

export interface SessionInjectionRepo {
  readSessionEpochState(db: Database, sessionId: string, provider: string): SessionEpochState
  loadEpochInjections(db: Database, sessionId: string, provider: string, epoch: number): StoredInjectionRow[]
  pruneInjectionsByKeys(db: Database, sessionId: string, provider: string, epoch: number, anchorKeys: string[]): number
  pruneInjectionsByAnchors(
    db: Database,
    sessionId: string,
    provider: string,
    epoch: number,
    anchors: SessionAnchorRef[]
  ): number
  advanceCompactionEpochTx(db: Database, params: {
    sessionId: string
    provider: string
    nowMs: number
    expectedEpoch?: number
    cwd?: string
    project?: string
    progressBytes?: number
  }): { previousEpoch: number; newEpoch: number }
  commitInjectionTx(db: Database, params: {
    sessionId: string
    provider: string
    userId?: string
    epoch: number
    anchorKey: string
    anchorKind: 'prompt' | 'failure'
    occurrenceIdx: number
    injectedText: string
    memoryIds: string[]
    injectedMemories?: Array<{
      id: string
      type: string
      snippet: string
      injectedAt: number
      prompt?: string
      similarity?: number
      keywordMatch?: boolean
      score?: number
    }>
    cwd?: string
    project?: string
    progressBytes?: number
    previousResponseId?: string | null
    suppression?: { enabled: boolean; windowSize: number; expectedRetrievalStateVersion?: number }
    nowMs: number
  }):
    | { inserted: true; injectedCount: number }
    | { inserted: false; injectedCount: 0; existing: Pick<StoredInjectionRow, 'injectedText' | 'memoryIds'> | null }
  touchActiveSessionProgress(db: Database, params: {
    sessionId: string
    provider: string
    cwd?: string
    project?: string
    progressBytes?: number
    epoch?: number
    nowMs: number
  }): void
}

interface DbStoredInjectionRow {
  anchor_key: string
  anchor_kind: string
  occurrence_idx: number
  injected_text: string
  memory_ids_json: string
  previous_response_id: string | null
  created_at: number
}

function upsertSessionEpochRow(
  db: Database,
  sessionId: string,
  provider: string,
  compactionEpoch: number,
  updatedAt: number
): void {
  db.run(
    `INSERT INTO session_epochs (session_id, provider, compaction_epoch, updated_at)
     VALUES (?, ?, ?, ?)
     ON CONFLICT(session_id, provider) DO UPDATE SET
       compaction_epoch = MAX(session_epochs.compaction_epoch, excluded.compaction_epoch),
       updated_at = excluded.updated_at`,
    sessionId,
    provider,
    clampSafeNonNegativeInt(compactionEpoch, 0),
    clampSafeInt(updatedAt, 0)
  )
}

function readWatermarkHighWater(db: Database, sessionId: string, provider: string): number {
  const row = db
    .query<{ extracted_high_water: number }, [string, string]>(
      `SELECT extracted_high_water
       FROM session_extraction_watermarks
       WHERE session_id = ? AND provider = ?`
    )
    .get(sessionId, provider)
  return Math.max(0, row?.extracted_high_water ?? 0)
}

export function createSqliteSessionInjectionRepo(): SessionInjectionRepo {
  const readSessionEpochState = (
    db: Database,
    sessionId: string,
    provider: string
  ): SessionEpochState => {
    const activeRow = db
      .query<{ compaction_epoch: number; last_progress_bytes: number }, [string, string]>(
        `SELECT compaction_epoch, last_progress_bytes
         FROM active_sessions
         WHERE session_id = ? AND provider = ?`
      )
      .get(sessionId, provider)
    const epochRow = db
      .query<{ compaction_epoch: number }, [string, string]>(
        `SELECT compaction_epoch
         FROM session_epochs
         WHERE session_id = ? AND provider = ?`
      )
      .get(sessionId, provider)
    const injMaxRow = db
      .query<{ max_epoch: number | null }, [string, string]>(
        `SELECT MAX(compaction_epoch) AS max_epoch
         FROM session_injections
         WHERE session_id = ? AND provider = ?`
      )
      .get(sessionId, provider)

    return {
      maxEpoch: Math.max(
        activeRow?.compaction_epoch ?? 0,
        epochRow?.compaction_epoch ?? 0,
        injMaxRow?.max_epoch ?? 0
      ),
      lastProgressBytes: activeRow ? activeRow.last_progress_bytes : null
    }
  }

  return {
    readSessionEpochState,

    loadEpochInjections(
      db: Database,
      sessionId: string,
      provider: string,
      epoch: number
    ): StoredInjectionRow[] {
      const rows = db
        .query<DbStoredInjectionRow, [string, string, number]>(
          `SELECT anchor_key, anchor_kind, occurrence_idx,
                  injected_text, memory_ids_json, previous_response_id, created_at
           FROM session_injections
           WHERE session_id = ? AND provider = ? AND compaction_epoch = ?
           ORDER BY created_at ASC, id ASC`
        )
        .all(sessionId, provider, clampSafeNonNegativeInt(epoch, 0))

      return rows.map(row => ({
        anchorKey: row.anchor_key,
        anchorKind: row.anchor_kind === 'failure' ? 'failure' : 'prompt',
        occurrenceIdx: row.occurrence_idx,
        injectedText: redactSecrets(row.injected_text),
        memoryIds: parseStringIdsArraySafe(row.memory_ids_json),
        createdAt: row.created_at,
        previousResponseId: row.previous_response_id ?? null
      }))
    },

    pruneInjectionsByKeys(
      db: Database,
      sessionId: string,
      provider: string,
      epoch: number,
      anchorKeys: string[]
    ): number {
      const uniqueKeys = Array.from(new Set(anchorKeys.filter(k => typeof k === 'string' && k.length > 0)))
      if (uniqueKeys.length === 0) return 0
      const safeEpoch = clampSafeNonNegativeInt(epoch, 0)
      let deleted = 0

      const tx = db.transaction(() => {
        const deleteExactKeyStmt = db.query(
          `DELETE FROM session_injections
           WHERE session_id = ? AND provider = ? AND compaction_epoch = ? AND anchor_key = ?`
        )
        const deleteCompositeStmt = db.query(
          `DELETE FROM session_injections
           WHERE session_id = ? AND provider = ? AND compaction_epoch = ?
             AND ((anchor_key = ? AND occurrence_idx = ?) OR anchor_key = ?)`
        )

        for (const key of uniqueKeys) {
          const match = /^(.+)#(\d+)$/.exec(key)
          if (match) {
            const baseKey = match[1]!
            const occIdx = clampSafeNonNegativeInt(Number(match[2]!), 0)
            deleted += deleteCompositeStmt.run(sessionId, provider, safeEpoch, baseKey, occIdx, key).changes
          } else {
            deleted += deleteExactKeyStmt.run(sessionId, provider, safeEpoch, key).changes
          }
        }
      })
      tx.immediate()
      return deleted
    },

    pruneInjectionsByAnchors(
      db: Database,
      sessionId: string,
      provider: string,
      epoch: number,
      anchors: SessionAnchorRef[]
    ): number {
      if (anchors.length === 0) return 0
      const safeEpoch = clampSafeNonNegativeInt(epoch, 0)
      const seen = new Set<string>()
      let deleted = 0

      const tx = db.transaction(() => {
        const stmt = db.query(
          `DELETE FROM session_injections
           WHERE session_id = ? AND provider = ? AND compaction_epoch = ?
             AND anchor_key = ? AND occurrence_idx = ?`
        )
        for (const anchor of anchors) {
          if (!anchor || typeof anchor.anchorKey !== 'string' || anchor.anchorKey.length === 0) continue
          const occ = clampSafeNonNegativeInt(anchor.occurrenceIdx, 0)
          const dedupeKey = `${anchor.anchorKey}#${occ}`
          if (seen.has(dedupeKey)) continue
          seen.add(dedupeKey)
          deleted += stmt.run(sessionId, provider, safeEpoch, anchor.anchorKey, occ).changes
        }
      })
      tx.immediate()
      return deleted
    },

    advanceCompactionEpochTx(db, params) {
      const nowMs = clampSafeInt(params.nowMs, 0)
      const progressBytes = clampSafeNonNegativeInt(params.progressBytes ?? 0, 0)
      const cleanProject = params.project && params.project.trim() ? params.project.trim() : null
      const cleanCwd = params.cwd && params.cwd.trim() ? params.cwd.trim() : null
      let previousEpoch = 0
      let newEpoch = 1

      const tx = db.transaction(() => {
        previousEpoch = readSessionEpochState(db, params.sessionId, params.provider).maxEpoch
        if (params.expectedEpoch !== undefined && params.expectedEpoch !== previousEpoch) {
          newEpoch = previousEpoch
          return
        }
        const targetEpoch = previousEpoch + 1
        const wmHighWater = readWatermarkHighWater(db, params.sessionId, params.provider)

        const row = db
          .query<
            { compaction_epoch: number },
            [string, string, string | null, string | null, number, number, number, number, number]
          >(
            `INSERT INTO active_sessions (
              session_id, provider, project, cwd, created_at, last_seen_at,
              last_progress_bytes, extracted_high_water, compaction_epoch, retrieval_state_version,
              recently_injected_ids_json, previous_prompt_embedding, last_prompt_at, pruned_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, '[]', NULL, NULL, NULL)
            ON CONFLICT(session_id, provider) DO UPDATE SET
              project = COALESCE(excluded.project, active_sessions.project),
              cwd = COALESCE(excluded.cwd, active_sessions.cwd),
              last_seen_at = excluded.last_seen_at,
              last_progress_bytes = excluded.last_progress_bytes,
              extracted_high_water = MAX(active_sessions.extracted_high_water, excluded.extracted_high_water),
              compaction_epoch = MAX(active_sessions.compaction_epoch + 1, excluded.compaction_epoch),
              retrieval_state_version = active_sessions.retrieval_state_version + 1,
              recently_injected_ids_json = '[]',
              previous_prompt_embedding = NULL,
              last_prompt_at = NULL,
              pruned_at = NULL
            RETURNING compaction_epoch`
          )
          .get(
            params.sessionId,
            params.provider,
            cleanProject,
            cleanCwd,
            nowMs,
            nowMs,
            progressBytes,
            wmHighWater,
            targetEpoch
          )

        newEpoch = row?.compaction_epoch ?? targetEpoch
        upsertSessionEpochRow(db, params.sessionId, params.provider, newEpoch, nowMs)
        recordCompactionInSessionHistory(db, {
          sessionId: params.sessionId,
          provider: normalizeProvider(params.provider),
          project: cleanProject,
          cwd: cleanCwd,
          nowMs,
          newEpoch
        })
      })
      tx.immediate()

      return { previousEpoch, newEpoch }
    },

    commitInjectionTx(db, params) {
      const now = clampSafeInt(params.nowMs, 0)
      const safeEpoch = clampSafeNonNegativeInt(params.epoch, 0)
      const safeOcc = clampSafeNonNegativeInt(params.occurrenceIdx, 0)
      const injectedText = redactSecrets(params.injectedText)
      const cleanProject = params.project && params.project.trim() ? params.project.trim() : null
      const cleanCwd = params.cwd && params.cwd.trim() ? params.cwd.trim() : null
      const hasProgressBytes = params.progressBytes !== undefined
      const safeProgressBytes = hasProgressBytes ? clampSafeNonNegativeInt(params.progressBytes, 0) : 0
      const newEntries: InjectedMemoryEntry[] =
        params.injectedMemories && params.injectedMemories.length > 0
          ? params.injectedMemories.map(entry => ({
              id: entry.id,
              ...(entry.type ? { type: entry.type as InjectedMemoryEntry['type'] } : {}),
              snippet: entry.snippet,
              injectedAt: clampSafeInt(entry.injectedAt, now),
              ...(entry.prompt !== undefined ? { prompt: entry.prompt } : {}),
              ...(typeof entry.similarity === 'number' && Number.isFinite(entry.similarity)
                ? { similarity: entry.similarity }
                : {}),
              ...(typeof entry.keywordMatch === 'boolean' ? { keywordMatch: entry.keywordMatch } : {}),
              ...(typeof entry.score === 'number' && Number.isFinite(entry.score)
                ? { score: entry.score }
                : {})
            }))
          : params.memoryIds.map(id => ({
              id,
              snippet: injectedText,
              injectedAt: now
            }))

      const tx = db.transaction(() => {
        const insertRes = db.run(
          `INSERT OR IGNORE INTO session_injections (
            session_id, provider, anchor_key, anchor_kind, occurrence_idx,
            injected_text, memory_ids_json, compaction_epoch, previous_response_id, created_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
          params.sessionId,
          params.provider,
          params.anchorKey,
          params.anchorKind === 'failure' ? 'failure' : 'prompt',
          safeOcc,
          injectedText,
          JSON.stringify(params.memoryIds),
          safeEpoch,
          params.previousResponseId ?? null,
          now
        )
        if (insertRes.changes === 0) {
          const winner = db.query<
            Pick<DbStoredInjectionRow, 'injected_text' | 'memory_ids_json'>,
            [string, string, number, string, number]
          >(
            `SELECT injected_text, memory_ids_json FROM session_injections
             WHERE session_id = ? AND provider = ? AND compaction_epoch = ? AND anchor_key = ? AND occurrence_idx = ?`
          ).get(params.sessionId, params.provider, safeEpoch, params.anchorKey, safeOcc)
          return {
            inserted: false,
            injectedCount: 0,
            existing: winner && {
              injectedText: redactSecrets(winner.injected_text),
              memoryIds: parseStringIdsArraySafe(winner.memory_ids_json)
            }
          } as const
        }

        const existing = db
          .query<{
            user_id: string | null
            injected_memories_json: string
            recently_injected_ids_json: string
            retrieval_state_version: number
          }, [string, string]>(
            `SELECT user_id, injected_memories_json, recently_injected_ids_json, retrieval_state_version
             FROM active_sessions
             WHERE session_id = ? AND provider = ?`
          )
          .get(params.sessionId, params.provider)

        const wmHighWater = existing ? 0 : readWatermarkHighWater(db, params.sessionId, params.provider)
        const userId = mergeSessionNoticeUserId(existing?.user_id, params.userId)
        const existingMemories = coerceMemoryEntries(parseJsonArraySafe(existing?.injected_memories_json))
        const mergedMemories = dedupeInjectedMemories([...existingMemories, ...newEntries])

        const currentVersion = existing?.retrieval_state_version ?? 0
        const existingRecentIds = parseStringIdsArraySafe(existing?.recently_injected_ids_json)
        const shouldUpdateSuppression =
          Boolean(params.suppression?.enabled)
          && (params.suppression?.windowSize ?? 0) > 0
          && (
            params.suppression?.expectedRetrievalStateVersion === undefined
            || currentVersion === params.suppression.expectedRetrievalStateVersion
          )
        const nextRecentIdsJson = shouldUpdateSuppression
          ? JSON.stringify(
              appendRecentlyInjectedIds(existingRecentIds, params.memoryIds, params.suppression!.windowSize)
            )
          : (existing?.recently_injected_ids_json ?? '[]')
        const nextRetrievalVersion = shouldUpdateSuppression ? currentVersion + 1 : currentVersion
        const updateProgressInt = hasProgressBytes ? 1 : 0

        db.run(
          `INSERT INTO active_sessions (
            session_id, provider, user_id, project, cwd, created_at, last_seen_at,
            last_progress_bytes, extracted_high_water, compaction_epoch, retrieval_state_version,
            recently_injected_ids_json, injected_memories_json, pruned_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
          ON CONFLICT(session_id, provider) DO UPDATE SET
            user_id = excluded.user_id,
            project = COALESCE(excluded.project, active_sessions.project),
            cwd = COALESCE(excluded.cwd, active_sessions.cwd),
            last_seen_at = excluded.last_seen_at,
            last_progress_bytes = CASE
              WHEN ? = 1 THEN excluded.last_progress_bytes
              ELSE active_sessions.last_progress_bytes
            END,
            extracted_high_water = MAX(active_sessions.extracted_high_water, excluded.extracted_high_water),
            compaction_epoch = MAX(active_sessions.compaction_epoch, excluded.compaction_epoch),
            retrieval_state_version = excluded.retrieval_state_version,
            recently_injected_ids_json = excluded.recently_injected_ids_json,
            injected_memories_json = excluded.injected_memories_json,
            pruned_at = NULL`,
          params.sessionId,
          params.provider,
          userId,
          cleanProject,
          cleanCwd,
          now,
          now,
          safeProgressBytes,
          wmHighWater,
          safeEpoch,
          nextRetrievalVersion,
          nextRecentIdsJson,
          JSON.stringify(redactSecretValues(mergedMemories)),
          updateProgressInt
        )

        if (userId === CONFLICTED_NOTICE_USER_ID) {
          retireSessionHelpfulNotices(db, params.sessionId, params.provider)
        }
        if (safeEpoch > 0) {
          upsertSessionEpochRow(db, params.sessionId, params.provider, safeEpoch, now)
        }
        return { inserted: true, injectedCount: params.memoryIds.length } as const
      })
      return tx.immediate()
    },

    touchActiveSessionProgress(db, params) {
      const now = clampSafeInt(params.nowMs, 0)
      const cleanProject = params.project && params.project.trim() ? params.project.trim() : null
      const cleanCwd = params.cwd && params.cwd.trim() ? params.cwd.trim() : null
      const hasProgressBytes = params.progressBytes !== undefined
      const safeProgressBytes = hasProgressBytes ? clampSafeNonNegativeInt(params.progressBytes, 0) : 0
      const updateProgressInt = hasProgressBytes ? 1 : 0
      const safeEpoch = params.epoch !== undefined ? clampSafeNonNegativeInt(params.epoch, 0) : 0

      const tx = db.transaction(() => {
        const wmHighWater = readWatermarkHighWater(db, params.sessionId, params.provider)
        db.run(
          `INSERT INTO active_sessions (
            session_id, provider, project, cwd, created_at, last_seen_at,
            last_progress_bytes, extracted_high_water, compaction_epoch, pruned_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
          ON CONFLICT(session_id, provider) DO UPDATE SET
            project = COALESCE(excluded.project, active_sessions.project),
            cwd = COALESCE(excluded.cwd, active_sessions.cwd),
            last_seen_at = excluded.last_seen_at,
            last_progress_bytes = CASE
              WHEN ? = 1 THEN excluded.last_progress_bytes
              ELSE active_sessions.last_progress_bytes
            END,
            extracted_high_water = MAX(active_sessions.extracted_high_water, excluded.extracted_high_water),
            compaction_epoch = MAX(active_sessions.compaction_epoch, excluded.compaction_epoch),
            pruned_at = NULL`,
          params.sessionId,
          params.provider,
          cleanProject,
          cleanCwd,
          now,
          now,
          safeProgressBytes,
          wmHighWater,
          safeEpoch,
          updateProgressInt
        )

        if (safeEpoch > 0) {
          upsertSessionEpochRow(db, params.sessionId, params.provider, safeEpoch, now)
        }
      })
      tx.immediate()
    }
  }
}

export interface ActiveSessionProjectMeta {
  project: string | null
  cwd: string | null
}

function queryActiveSessionProject(
  db: Database,
  sessionId: string,
  provider: WireProvider = 'anthropic'
): ActiveSessionProjectMeta | null {
  if (!sessionId) return null
  const row = db
    .query<{ project: string | null; cwd: string | null }, [string, string]>(
      `SELECT project, cwd
       FROM active_sessions
       WHERE session_id = ? AND provider = ?
       LIMIT 1`
    )
    .get(sessionId, provider)
  if (!row) return null
  return {
    project: row.project ?? null,
    cwd: row.cwd ?? null
  }
}

interface ActiveSessionRow {
  session_id: string
  provider: string
  project: string | null
  cwd: string | null
  created_at: number
  last_seen_at: number
  retrieval_state_version: number
  recently_injected_ids_json: string
  previous_prompt_embedding: Uint8Array | null
  last_prompt_at: string | null
  injected_memories_json: string
  rated_memory_ids_json: string
  counted_memory_count: number
  rated_memory_count: number
}

const ACTIVE_SESSION_SELECT_COLS = `session_id, provider, project, cwd, created_at, last_seen_at,
  retrieval_state_version, recently_injected_ids_json,
  previous_prompt_embedding, last_prompt_at,
  injected_memories_json, rated_memory_ids_json,
  counted_memory_count, rated_memory_count`

export class SqliteSessionSuppressionStore implements SessionSuppressionStore {
  readonly namespace: string
  readonly provider: WireProvider
  readonly embeddingDim: number
  private readonly dbPool: NamespaceDbPool
  private readonly clock: Clock

  constructor(options: {
    namespace: string
    dbPool: NamespaceDbPool
    provider?: WireProvider
    embeddingDim?: number
    clock?: Clock
  }) {
    this.namespace = validateNamespace(options.namespace)
    this.dbPool = options.dbPool
    this.provider = options.provider ?? 'anthropic'
    this.embeddingDim = options.embeddingDim ?? DEFAULT_SERVER_EMBEDDING_DIM
    this.clock = options.clock ?? systemClock
  }

  private rowToSessionRecord(row: ActiveSessionRow): InjectionSessionRecord | null {
    const prevVec = row.previous_prompt_embedding
      ? decodeFloat32Blob(row.previous_prompt_embedding, this.embeddingDim)
      : null

    return coerceSessionRecord(
      {
        sessionId: row.session_id,
        createdAt: row.created_at,
        lastActivity: row.last_seen_at,
        cwd: row.cwd ?? undefined,
        memories: parseJsonArraySafe(row.injected_memories_json),
        recentlyInjectedIds: parseJsonArraySafe(row.recently_injected_ids_json),
        previousPromptEmbedding: prevVec ? Array.from(prevVec) : null,
        lastPromptAt: row.last_prompt_at ?? undefined,
        retrievalStateVersion: row.retrieval_state_version,
        ratedMemoryIds: parseJsonArraySafe(row.rated_memory_ids_json),
        countedMemoryCount: row.counted_memory_count,
        ratedMemoryCount: row.rated_memory_count
      },
      row.session_id,
      { embeddingDim: this.embeddingDim, nowMs: this.clock.now() }
    )
  }

  getActiveSessionProject(
    sessionId: string,
    provider: WireProvider = this.provider
  ): ActiveSessionProjectMeta | null {
    if (!sessionId) return null
    const db = this.dbPool.getDb(this.namespace)
    return queryActiveSessionProject(db, sessionId, provider)
  }

  load(sessionId: string, provider: WireProvider = this.provider): InjectionSessionRecord | null {
    if (!sessionId) return null
    const db = this.dbPool.getDb(this.namespace)
    const row = db
      .query<ActiveSessionRow, [string, string]>(
        `SELECT ${ACTIVE_SESSION_SELECT_COLS}
         FROM active_sessions
         WHERE session_id = ? AND provider = ?
         LIMIT 1`
      )
      .get(sessionId, provider)
    if (!row) return null
    return this.rowToSessionRecord(row)
  }

  updatePromptStateIfVersion(
    sessionId: string,
    update: {
      previousPromptEmbedding: number[]
      lastPromptAt: string
      expectedRetrievalStateVersion: number
    },
    provider: WireProvider = this.provider
  ): InjectionSessionRecord | null {
    if (!sessionId) return null
    const db = this.dbPool.getDb(this.namespace)
    const now = this.clock.now()
    const blob = encodeFloat32Blob(update.previousPromptEmbedding, this.embeddingDim)
    let updatedRecord: InjectionSessionRecord | null = null

    const tx = db.transaction(() => {
      const existing = db
        .query<{ retrieval_state_version: number }, [string, string]>(
          'SELECT retrieval_state_version FROM active_sessions WHERE session_id = ? AND provider = ?'
        )
        .get(sessionId, provider)

      if (!existing) {
        if (update.expectedRetrievalStateVersion !== 0) {
          return
        }
        db.run(
          `INSERT INTO active_sessions (
            session_id, provider, created_at, last_seen_at, retrieval_state_version,
            previous_prompt_embedding, last_prompt_at
          ) VALUES (?, ?, ?, ?, 1, ?, ?)`,
          sessionId,
          provider,
          now,
          now,
          blob,
          update.lastPromptAt
        )
      } else {
        if (existing.retrieval_state_version !== update.expectedRetrievalStateVersion) {
          return
        }
        const res = db.run(
          `UPDATE active_sessions
           SET previous_prompt_embedding = ?,
               last_prompt_at = ?,
               last_seen_at = ?,
               retrieval_state_version = retrieval_state_version + 1
           WHERE session_id = ? AND provider = ? AND retrieval_state_version = ?`,
          blob,
          update.lastPromptAt,
          now,
          sessionId,
          provider,
          update.expectedRetrievalStateVersion
        )
        if (res.changes === 0) return
      }

      const row = db
        .query<ActiveSessionRow, [string, string]>(
          `SELECT ${ACTIVE_SESSION_SELECT_COLS}
           FROM active_sessions WHERE session_id = ? AND provider = ?`
        )
        .get(sessionId, provider)
      if (row) {
        updatedRecord = this.rowToSessionRecord(row)
      }
    })
    tx.immediate()
    return updatedRecord
  }

  updateRetrievalState(
    sessionId: string,
    update: {
      recentlyInjectedIds?: string[]
      previousPromptEmbedding?: number[] | null
      lastPromptAt?: string
    },
    provider: WireProvider = this.provider
  ): InjectionSessionRecord | null {
    if (!sessionId) return null
    const db = this.dbPool.getDb(this.namespace)
    const now = this.clock.now()
    let updatedRecord: InjectionSessionRecord | null = null

    const tx = db.transaction(() => {
      const existing = db
        .query<ActiveSessionRow, [string, string]>(
          `SELECT ${ACTIVE_SESSION_SELECT_COLS}
           FROM active_sessions WHERE session_id = ? AND provider = ?`
        )
        .get(sessionId, provider)

      const nextRecentlyInjected = update.recentlyInjectedIds !== undefined
        ? JSON.stringify(update.recentlyInjectedIds)
        : (existing?.recently_injected_ids_json ?? '[]')

      let nextEmbeddingBlob: Uint8Array | null
      if (update.previousPromptEmbedding === null) {
        nextEmbeddingBlob = null
      } else if (update.previousPromptEmbedding !== undefined) {
        nextEmbeddingBlob = encodeFloat32Blob(update.previousPromptEmbedding, this.embeddingDim)
      } else {
        nextEmbeddingBlob = existing?.previous_prompt_embedding ?? null
      }

      const nextLastPromptAt = update.lastPromptAt !== undefined
        ? update.lastPromptAt
        : (existing?.last_prompt_at ?? null)

      if (!existing) {
        db.run(
          `INSERT INTO active_sessions (
            session_id, provider, created_at, last_seen_at, retrieval_state_version,
            recently_injected_ids_json, previous_prompt_embedding, last_prompt_at
          ) VALUES (?, ?, ?, ?, 1, ?, ?, ?)`,
          sessionId,
          provider,
          now,
          now,
          nextRecentlyInjected,
          nextEmbeddingBlob,
          nextLastPromptAt
        )
      } else {
        db.run(
          `UPDATE active_sessions
           SET recently_injected_ids_json = ?,
               previous_prompt_embedding = ?,
               last_prompt_at = ?,
               last_seen_at = ?,
               retrieval_state_version = retrieval_state_version + 1
           WHERE session_id = ? AND provider = ?`,
          nextRecentlyInjected,
          nextEmbeddingBlob,
          nextLastPromptAt,
          now,
          sessionId,
          provider
        )
      }

      const row = db
        .query<ActiveSessionRow, [string, string]>(
          `SELECT ${ACTIVE_SESSION_SELECT_COLS}
           FROM active_sessions WHERE session_id = ? AND provider = ?`
        )
        .get(sessionId, provider)
      if (row) {
        updatedRecord = this.rowToSessionRecord(row)
      }
    })
    tx.immediate()
    return updatedRecord
  }
}

export interface ObservedSessionState {
  sessionId: string
  provider: WireProvider
  userId: string | null
  project: string | null
  cwd: string | null
  createdAt: number
  lastSeenAt: number
  lastExtractedEventIdx: number
  extractedHighWater: number
  lastIngestedMsgCount: number
  lastIngestedTailHash: string
  lastEventWasResponse: boolean
  events: CoreTranscriptEvent[]
  compactionEpoch: number
  retrievalStateVersion: number
  injectedMemories: InjectedMemoryEntry[]
  ratedMemoryIds: string[]
  countedMemoryCount: number
  ratedMemoryCount: number
  helpfulRatedThrough: number
  nextRetryAt: number | null
  retryCount: number
  firstFailureAt: number | null
  prunedAt: number | null
}

export interface SessionWatermark {
  sessionId: string
  provider: WireProvider
  extractedHighWater: number
  lastExtractedAt: number
  prunedAt: number | null
  updatedAt: number
}

export interface RecordExtractionFailureOptions {
  nowMs?: number
  baseBackoffMs?: number
  maxBackoffMs?: number
  maxRetentionMs?: number
}

export interface RecordExtractionFailureResult {
  retryCount: number
  firstFailureAt: number
  nextRetryAt: number
  retentionExpired: boolean
}

interface ObservedSessionRow {
  session_id: string
  provider: string
  user_id: string | null
  project: string | null
  cwd: string | null
  created_at: number
  last_seen_at: number
  last_extracted_event_idx: number
  extracted_high_water: number
  last_ingested_msg_count: number
  last_ingested_tail_hash: string
  last_event_was_response: number
  events_json: string
  compaction_epoch: number
  retrieval_state_version: number
  injected_memories_json: string
  rated_memory_ids_json: string
  counted_memory_count: number
  rated_memory_count: number
  helpful_rated_through: number
  next_retry_at: number | null
  retry_count: number
  first_failure_at: number | null
  pruned_at: number | null
}

const OBSERVED_SESSION_SELECT_COLS = `session_id, provider, user_id, project, cwd, created_at, last_seen_at,
  last_extracted_event_idx, extracted_high_water, last_ingested_msg_count, last_ingested_tail_hash,
  last_event_was_response, events_json, compaction_epoch, retrieval_state_version,
  injected_memories_json, rated_memory_ids_json, counted_memory_count, rated_memory_count, helpful_rated_through,
  next_retry_at, retry_count, first_failure_at, pruned_at`

function parseTranscriptEventsArraySafe(raw: string | null | undefined): CoreTranscriptEvent[] {
  const arr = parseJsonArraySafe(raw)
  const out: CoreTranscriptEvent[] = []
  for (const item of arr) {
    if (!isPlainObject(item)) continue
    if ((item.type === 'user' || item.type === 'assistant') && typeof item.text === 'string') {
      out.push(item as CoreTranscriptEvent)
    } else if (item.type === 'tool_call' && typeof item.name === 'string') {
      out.push(item as CoreTranscriptEvent)
    } else if (item.type === 'tool_result') {
      out.push(item as CoreTranscriptEvent)
    }
  }
  return out
}

export interface AdvanceExtractedEventIdxOptions {
  overlapTurns?: number
  maxRetainedExtractedEvents?: number
}

export interface AdvanceExtractedEventIdxResult {
  lastExtractedEventIdx: number
  trimmedCount: number
}

export class SqliteSessionObserverStore {
  readonly namespace: string
  private readonly dbPool: NamespaceDbPool
  private readonly clock: Clock

  constructor(options: { namespace: string; dbPool: NamespaceDbPool; clock?: Clock }) {
    this.namespace = validateNamespace(options.namespace)
    this.dbPool = options.dbPool
    this.clock = options.clock ?? systemClock
  }

  private rowToObservedState(
    row: ObservedSessionRow,
    overrideEvents?: CoreTranscriptEvent[]
  ): ObservedSessionState {
    return {
      sessionId: row.session_id,
      provider: normalizeProvider(row.provider),
      userId: row.user_id,
      project: row.project ?? null,
      cwd: row.cwd ?? null,
      createdAt: row.created_at,
      lastSeenAt: row.last_seen_at,
      lastExtractedEventIdx: Math.max(0, row.last_extracted_event_idx ?? 0),
      extractedHighWater: Math.max(0, row.extracted_high_water ?? 0),
      lastIngestedMsgCount: Math.max(0, row.last_ingested_msg_count ?? 0),
      lastIngestedTailHash: typeof row.last_ingested_tail_hash === 'string' ? row.last_ingested_tail_hash : '',
      lastEventWasResponse: Boolean(row.last_event_was_response),
      events: overrideEvents ?? parseTranscriptEventsArraySafe(row.events_json),
      compactionEpoch: Math.max(0, row.compaction_epoch ?? 0),
      retrievalStateVersion: Math.max(0, row.retrieval_state_version ?? 0),
      injectedMemories: coerceMemoryEntries(parseJsonArraySafe(row.injected_memories_json)),
      ratedMemoryIds: parseStringIdsArraySafe(row.rated_memory_ids_json),
      countedMemoryCount: Math.max(0, row.counted_memory_count ?? 0),
      ratedMemoryCount: Math.max(0, row.rated_memory_count ?? 0),
      helpfulRatedThrough: row.helpful_rated_through,
      nextRetryAt: row.next_retry_at ?? null,
      retryCount: Math.max(0, row.retry_count ?? 0),
      firstFailureAt: row.first_failure_at ?? null,
      prunedAt: row.pruned_at ?? null
    }
  }

  getActiveSessionProject(
    sessionId: string,
    provider: WireProvider = 'anthropic'
  ): ActiveSessionProjectMeta | null {
    if (!sessionId) return null
    const db = this.dbPool.getDb(this.namespace)
    return queryActiveSessionProject(db, sessionId, provider)
  }

  /**
   * Resolves a trusted Claude Code `.claude/projects/<slug>/memory/` slug to a project
   * ONLY when previously verified `(cwd, project)` records in this namespace uniquely
   * map to a single project. Ambiguous collisions (e.g. `ai-proxy` vs `ai_proxy`) or
   * unseen slugs return `undefined` so callers stay on shared scope.
   */
  resolveVerifiedProjectBySlug(slug: string): string | undefined {
    const trimmedSlug = slug.trim()
    if (!trimmedSlug) return undefined
    const worktreeMarkerIdx = trimmedSlug.indexOf('--claude-worktrees-')
    const baseSlug = worktreeMarkerIdx > 0 ? trimmedSlug.slice(0, worktreeMarkerIdx) : undefined

    const db = this.dbPool.getDb(this.namespace)
    const rows = db
      .query<{ cwd: string; project: string }, []>(
        `SELECT DISTINCT cwd, project
         FROM (
           SELECT cwd, project FROM active_sessions
           WHERE cwd IS NOT NULL AND cwd != '' AND project IS NOT NULL AND project != ''
           UNION
           SELECT cwd, project FROM session_history
           WHERE cwd IS NOT NULL AND cwd != '' AND project IS NOT NULL AND project != ''
         )`
      )
      .all()

    const matchedProjects = new Set<string>()
    for (const row of rows) {
      const cwd = row.cwd.trim()
      if (!cwd || isEphemeralWorktreePath(cwd)) continue
      const normalizedFromCwd = normalizePortableProject(cwd)
      if (normalizedFromCwd.scope !== 'project' || !normalizedFromCwd.project) continue

      const rowSlug = encodeClaudeProjectSlug(cwd)
      if (rowSlug === trimmedSlug || (baseSlug !== undefined && rowSlug === baseSlug)) {
        const canonicalProject =
          normalizePortableProject(row.project).project || normalizedFromCwd.project
        if (canonicalProject) {
          matchedProjects.add(canonicalProject)
          if (matchedProjects.size > 1) return undefined
        }
      }
    }

    return matchedProjects.size === 1 ? matchedProjects.values().next().value : undefined
  }

  loadSession(sessionId: string, provider: WireProvider = 'anthropic'): ObservedSessionState | null {
    if (!sessionId) return null
    const db = this.dbPool.getDb(this.namespace)
    const row = db
      .query<ObservedSessionRow, [string, string]>(
        `SELECT ${OBSERVED_SESSION_SELECT_COLS}
         FROM active_sessions
         WHERE session_id = ? AND provider = ?
           AND NOT (pruned_at IS NOT NULL AND events_json = '[]')
         LIMIT 1`
      )
      .get(sessionId, provider)
    return row ? this.rowToObservedState(row) : null
  }

  listSessionProviders(sessionId: string): WireProvider[] {
    if (!sessionId) return []
    const db = this.dbPool.getDb(this.namespace)
    const rows = db
      .query<{ provider: string }, [string]>(
        `SELECT provider
         FROM active_sessions
         WHERE session_id = ?
           AND NOT (pruned_at IS NOT NULL AND events_json = '[]')
         ORDER BY last_seen_at DESC`
      )
      .all(sessionId)
    return rows.map(row => normalizeProvider(row.provider))
  }

  appendEvents(params: {
    sessionId: string
    provider: WireProvider
    userId?: string
    project?: string | null
    cwd?: string | null
    events: CoreTranscriptEvent[]
    ingestCursor?: { msgCount: number; tailHash: string }
    lastEventWasResponse?: boolean
    nowMs?: number
  }): ObservedSessionState {
    if (!params.sessionId) {
      throw new Error('sessionId is required for appendEvents')
    }
    const db = this.dbPool.getDb(this.namespace)
    const now = clampSafeInt(params.nowMs ?? this.clock.now(), clampSafeInt(this.clock.now(), 0))
    const cleanProject = params.project && params.project.trim() ? params.project.trim() : null
    const cleanCwd = params.cwd && params.cwd.trim() ? params.cwd.trim() : null
    const clearStaleProject = cleanProject === null && cleanCwd !== null && isCatchAllDirectory(cleanCwd)
    const newEvents = redactSecretValues(params.events) as CoreTranscriptEvent[]
    let result: ObservedSessionState | null = null

    const tx = db.transaction(() => {
      // Single read of existing row avoids re-reading and re-parsing events_json after upsert
      const existing = db
        .query<ObservedSessionRow, [string, string]>(
          `SELECT ${OBSERVED_SESSION_SELECT_COLS}
           FROM active_sessions
           WHERE session_id = ? AND provider = ?`
        )
        .get(params.sessionId, params.provider)

      const mergedEvents = [
        ...parseTranscriptEventsArraySafe(existing?.events_json),
        ...newEvents
      ]
      const wmHighWater = existing ? existing.extracted_high_water : readWatermarkHighWater(db, params.sessionId, params.provider)
      const nextIngestedMsgCount = params.ingestCursor
        ? clampSafeNonNegativeInt(params.ingestCursor.msgCount, 0)
        : (existing ? Math.max(0, existing.last_ingested_msg_count ?? 0) : 0)
      const nextIngestedTailHash = params.ingestCursor
        ? (typeof params.ingestCursor.tailHash === 'string' ? params.ingestCursor.tailHash : '')
        : (existing && typeof existing.last_ingested_tail_hash === 'string' ? existing.last_ingested_tail_hash : '')
      const lastAddedEvent = params.events.length > 0 ? params.events[params.events.length - 1] : undefined
      const nextLastEventWasResponse =
        params.lastEventWasResponse !== undefined
          ? (params.lastEventWasResponse ? 1 : 0)
          : lastAddedEvent
            ? (lastAddedEvent.type === 'assistant' || lastAddedEvent.type === 'tool_call' ? 1 : 0)
            : (existing?.last_event_was_response ? 1 : 0)
      const nextProject = clearStaleProject ? null : (cleanProject ?? existing?.project ?? null)
      const userId = mergeSessionNoticeUserId(existing?.user_id, params.userId)

      // Never reset extraction failure backoff columns (next_retry_at, retry_count, first_failure_at)
      // when appending turns — only clearExtractionFailure / advanceExtractedEventIdx / idle prune clear them.
      db.run(
        `INSERT INTO active_sessions (
          session_id, provider, user_id, project, cwd, created_at, last_seen_at,
          extracted_high_water, last_ingested_msg_count, last_ingested_tail_hash,
          last_event_was_response, events_json, pruned_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
        ON CONFLICT(session_id, provider) DO UPDATE SET
          user_id = excluded.user_id,
          project = CASE WHEN ? = 1 THEN NULL ELSE COALESCE(excluded.project, active_sessions.project) END,
          cwd = COALESCE(excluded.cwd, active_sessions.cwd),
          last_seen_at = excluded.last_seen_at,
          extracted_high_water = MAX(active_sessions.extracted_high_water, excluded.extracted_high_water),
          last_ingested_msg_count = excluded.last_ingested_msg_count,
          last_ingested_tail_hash = excluded.last_ingested_tail_hash,
          last_event_was_response = excluded.last_event_was_response,
          events_json = excluded.events_json,
          pruned_at = NULL`,
        params.sessionId,
        params.provider,
        userId,
        cleanProject,
        cleanCwd,
        now,
        now,
        wmHighWater,
        nextIngestedMsgCount,
        nextIngestedTailHash,
        nextLastEventWasResponse,
        JSON.stringify(mergedEvents),
        clearStaleProject ? 1 : 0
      )

      if (userId === CONFLICTED_NOTICE_USER_ID) {
        retireSessionHelpfulNotices(db, params.sessionId, params.provider)
      }

      let userTurnDelta = 0
      let firstPrompt: string | null = null
      for (const ev of params.events) {
        if (ev.type === 'user' && ev.text.trim().length > 0) {
          if (!isStandaloneVardePeerMessage(ev.text) && stripStandaloneWrappersForView(ev.text).length > 0) {
            userTurnDelta += 1
          }
          if (firstPrompt === null) {
            const cleanCandidate = extractHumanPromptPreview(ev.text, 240)
            if (cleanCandidate) {
              firstPrompt = cleanCandidate
            }
          }
        }
      }
      recordObservedSessionActivity(db, {
        sessionId: params.sessionId,
        provider: params.provider,
        project: cleanProject,
        cwd: cleanCwd,
        userTurnDelta,
        firstPrompt,
        nowMs: now
      })

      if (existing) {
        result = this.rowToObservedState(
          {
            ...existing,
            user_id: userId,
            project: nextProject,
            cwd: cleanCwd ?? existing.cwd,
            last_seen_at: now,
            extracted_high_water: Math.max(existing.extracted_high_water ?? 0, wmHighWater),
            last_ingested_msg_count: nextIngestedMsgCount,
            last_ingested_tail_hash: nextIngestedTailHash,
            last_event_was_response: nextLastEventWasResponse,
            pruned_at: null
          },
          mergedEvents
        )
      } else {
        result = {
          sessionId: params.sessionId,
          provider: params.provider,
          userId,
          project: nextProject,
          cwd: cleanCwd,
          createdAt: now,
          lastSeenAt: now,
          lastExtractedEventIdx: 0,
          extractedHighWater: wmHighWater,
          lastIngestedMsgCount: nextIngestedMsgCount,
          lastIngestedTailHash: nextIngestedTailHash,
          lastEventWasResponse: Boolean(nextLastEventWasResponse),
          events: mergedEvents,
          compactionEpoch: 0,
          retrievalStateVersion: 0,
          injectedMemories: [],
          ratedMemoryIds: [],
          countedMemoryCount: 0,
          ratedMemoryCount: 0,
          helpfulRatedThrough: 0,
          nextRetryAt: null,
          retryCount: 0,
          firstFailureAt: null,
          prunedAt: null
        }
      }
    })
    tx.immediate()

    if (!result) {
      throw new Error(`Failed to persist observed events for session ${params.sessionId}`)
    }
    return result
  }

  /**
   * Advances `last_extracted_event_idx` monotonically and compacts `events_json`
   * by trimming already-extracted events older than the incremental overlap window
   * (plus a hard cap on retained extracted events so long tool-heavy sessions stay bounded).
   */
  advanceExtractedEventIdx(
    sessionId: string,
    nextIdx: number,
    provider: WireProvider = 'anthropic',
    options: AdvanceExtractedEventIdxOptions = {}
  ): AdvanceExtractedEventIdxResult {
    if (!sessionId) {
      return { lastExtractedEventIdx: 0, trimmedCount: 0 }
    }
    const db = this.dbPool.getDb(this.namespace)
    const normalizedIdx = clampSafeNonNegativeInt(nextIdx, 0)
    const overlapTurns = clampSafeNonNegativeInt(
      options.overlapTurns ?? DEFAULT_SETTINGS.extractionContextOverlapTurns,
      DEFAULT_SETTINGS.extractionContextOverlapTurns
    )
    const maxRetained = clampSafeNonNegativeInt(
      options.maxRetainedExtractedEvents ?? DEFAULT_MAX_RETAINED_EXTRACTED_EVENTS,
      DEFAULT_MAX_RETAINED_EXTRACTED_EVENTS
    )

    let lastExtractedEventIdx = normalizedIdx
    let totalTrimmed = 0

    const now = clampSafeInt(this.clock.now(), 0)
    const tx = db.transaction(() => {
      const row = db
        .query<
          { provider: string; last_extracted_event_idx: number; extracted_high_water: number; events_json: string },
          [string, string]
        >(
          `SELECT provider, last_extracted_event_idx, extracted_high_water, events_json
           FROM active_sessions
           WHERE session_id = ? AND provider = ?`
        )
        .get(sessionId, provider)
      if (!row) return

      const events = parseTranscriptEventsArraySafe(row.events_json)
      const currentIdx = Math.max(0, row.last_extracted_event_idx ?? 0)
      const targetIdx = Math.max(currentIdx, normalizedIdx)
      const deltaExtracted = Math.max(0, targetIdx - currentIdx)
      const prevHighWater = Math.max(0, row.extracted_high_water ?? 0)
      const nextHighWater = Math.max(prevHighWater + deltaExtracted, targetIdx)
      const boundedBoundary = Math.min(targetIdx, events.length)

      let keepFrom = computeIncrementalStartIndex(events, boundedBoundary, overlapTurns)
      if (maxRetained > 0 && boundedBoundary - keepFrom > maxRetained) {
        keepFrom = boundedBoundary - maxRetained
      }
      keepFrom = Math.max(0, Math.min(keepFrom, boundedBoundary))

      if (keepFrom > 0) {
        const trimmedEvents = events.slice(keepFrom)
        const rebasedIdx = Math.max(0, targetIdx - keepFrom)
        db.run(
          `UPDATE active_sessions
           SET last_extracted_event_idx = ?,
               extracted_high_water = MAX(extracted_high_water, ?),
               events_json = ?,
               next_retry_at = NULL,
               retry_count = 0,
               first_failure_at = NULL
           WHERE session_id = ? AND provider = ?`,
          rebasedIdx,
          nextHighWater,
          JSON.stringify(trimmedEvents),
          sessionId,
          row.provider
        )
        lastExtractedEventIdx = rebasedIdx
        totalTrimmed += keepFrom
      } else {
        db.run(
          `UPDATE active_sessions
           SET last_extracted_event_idx = MAX(last_extracted_event_idx, ?),
               extracted_high_water = MAX(extracted_high_water, ?),
               next_retry_at = NULL,
               retry_count = 0,
               first_failure_at = NULL
           WHERE session_id = ? AND provider = ?`,
          targetIdx,
          nextHighWater,
          sessionId,
          row.provider
        )
        lastExtractedEventIdx = targetIdx
      }

      if (nextHighWater > 0) {
        db.run(
          `INSERT INTO session_extraction_watermarks (
            session_id, provider, extracted_high_water, last_extracted_at, pruned_at, updated_at
          ) VALUES (?, ?, ?, ?, 0, ?)
          ON CONFLICT(session_id, provider) DO UPDATE SET
            extracted_high_water = MAX(session_extraction_watermarks.extracted_high_water, excluded.extracted_high_water),
            last_extracted_at = MAX(session_extraction_watermarks.last_extracted_at, excluded.last_extracted_at),
            updated_at = excluded.updated_at`,
          sessionId,
          row.provider,
          nextHighWater,
          now,
          now
        )
      }
    })
    tx.immediate()

    return {
      lastExtractedEventIdx,
      trimmedCount: totalTrimmed
    }
  }

  markRetrievalCounted(
    sessionId: string,
    countedMemoryCount: number,
    provider: WireProvider = 'anthropic'
  ): void {
    if (!sessionId) return
    const db = this.dbPool.getDb(this.namespace)
    const normalizedCount = clampSafeNonNegativeInt(countedMemoryCount, 0)
    db.run(
      `UPDATE active_sessions
       SET counted_memory_count = MAX(counted_memory_count, ?)
       WHERE session_id = ? AND provider = ?`,
      normalizedCount,
      sessionId,
      provider
    )
  }

  markMemoriesRated(
    sessionId: string,
    newlyRatedIds: string[],
    counts?: { countedMemoryCount?: number; ratedMemoryCount?: number },
    provider: WireProvider = 'anthropic'
  ): void {
    if (!sessionId) return
    const db = this.dbPool.getDb(this.namespace)
    const nextCounted = clampSafeNonNegativeInt(counts?.countedMemoryCount, 0)
    const nextRated = clampSafeNonNegativeInt(counts?.ratedMemoryCount, 0)

    const tx = db.transaction(() => {
      const existing = db
        .query<{ rated_memory_ids_json: string }, [string, string]>(
          'SELECT rated_memory_ids_json FROM active_sessions WHERE session_id = ? AND provider = ?'
        )
        .get(sessionId, provider)
      if (!existing) return

      const merged = new Set<string>(parseStringIdsArraySafe(existing.rated_memory_ids_json))
      for (const id of newlyRatedIds) {
        const trimmed = typeof id === 'string' ? id.trim() : ''
        if (trimmed) merged.add(trimmed)
      }

      db.run(
        `UPDATE active_sessions
         SET rated_memory_ids_json = ?,
             counted_memory_count = MAX(counted_memory_count, ?),
             rated_memory_count = MAX(rated_memory_count, ?)
         WHERE session_id = ? AND provider = ?`,
        JSON.stringify(Array.from(merged)),
        nextCounted,
        nextRated,
        sessionId,
        provider
      )
    })
    tx.immediate()
  }

  advanceHelpfulRatedThrough(sessionId: string, provider: WireProvider, timestampMs: number): void {
    this.dbPool.getDb(this.namespace).run(
      `UPDATE active_sessions SET helpful_rated_through = MAX(helpful_rated_through, ?)
       WHERE session_id = ? AND provider = ?`,
      clampSafeNonNegativeInt(timestampMs, 0), sessionId, provider
    )
  }

  markRefusalExcludedInjectedMemories(
    sessionId: string,
    excludedIds: string[],
    snapshotMemoryCount: number,
    provider: WireProvider = 'anthropic',
    options: { advanceRatedCursor?: boolean } = {}
  ): void {
    if (!sessionId) return
    const excludedSet = new Set(excludedIds.map(id => id.trim()).filter(Boolean))
    if (excludedSet.size === 0) return

    const db = this.dbPool.getDb(this.namespace)
    const tx = db.transaction(() => {
      const existing = db
        .query<{
          injected_memories_json: string
          rated_memory_ids_json: string
          rated_memory_count: number
        }, [string, string]>(
          `SELECT injected_memories_json, rated_memory_ids_json, rated_memory_count
           FROM active_sessions
           WHERE session_id = ? AND provider = ?`
        )
        .get(sessionId, provider)
      if (!existing) return

      const currentEntries = coerceMemoryEntries(parseJsonArraySafe(existing.injected_memories_json))
      const boundedSnapshot = Math.min(clampSafeNonNegativeInt(snapshotMemoryCount, 0), currentEntries.length)
      const updatedEntries = currentEntries.map(entry =>
        excludedSet.has(entry.id)
          ? { ...entry, refusalExcluded: true }
          : entry
      )

      const mergedRated = new Set<string>(parseStringIdsArraySafe(existing.rated_memory_ids_json))
      for (const id of excludedSet) mergedRated.add(id)

      const nextRatedCount = options.advanceRatedCursor
        ? Math.max(existing.rated_memory_count, boundedSnapshot)
        : existing.rated_memory_count

      db.run(
        `UPDATE active_sessions
         SET injected_memories_json = ?,
             rated_memory_ids_json = ?,
             rated_memory_count = ?
         WHERE session_id = ? AND provider = ?`,
        JSON.stringify(redactSecretValues(updatedEntries)),
        JSON.stringify(Array.from(mergedRated)),
        nextRatedCount,
        sessionId,
        provider
      )
    })
    tx.immediate()
  }

  getSessionWatermark(sessionId: string, provider: WireProvider = 'anthropic'): SessionWatermark | null {
    if (!sessionId) return null
    const db = this.dbPool.getDb(this.namespace)
    const activeRow = db
      .query<{ extracted_high_water: number; last_seen_at: number; pruned_at: number | null }, [string, string]>(
        `SELECT extracted_high_water, last_seen_at, pruned_at
         FROM active_sessions
         WHERE session_id = ? AND provider = ?
         LIMIT 1`
      )
      .get(sessionId, provider)
    const wmRow = db
      .query<
        { extracted_high_water: number; last_extracted_at: number; pruned_at: number; updated_at: number },
        [string, string]
      >(
        `SELECT extracted_high_water, last_extracted_at, pruned_at, updated_at
         FROM session_extraction_watermarks
         WHERE session_id = ? AND provider = ?
         LIMIT 1`
      )
      .get(sessionId, provider)

    if (!activeRow && !wmRow) return null
    const prunedAt = activeRow
      ? activeRow.pruned_at
      : (wmRow && wmRow.pruned_at > 0 ? wmRow.pruned_at : null)

    return {
      sessionId,
      provider,
      extractedHighWater: Math.max(activeRow?.extracted_high_water ?? 0, wmRow?.extracted_high_water ?? 0),
      lastExtractedAt: wmRow?.last_extracted_at ?? 0,
      prunedAt,
      updatedAt: Math.max(activeRow?.last_seen_at ?? 0, wmRow?.updated_at ?? 0)
    }
  }

  recordExtractionFailureWithBackoff(
    sessionId: string,
    provider: WireProvider,
    options: RecordExtractionFailureOptions = {}
  ): RecordExtractionFailureResult | null {
    if (!sessionId) return null
    const db = this.dbPool.getDb(this.namespace)
    const now = clampSafeInt(options.nowMs ?? this.clock.now(), clampSafeInt(this.clock.now(), 0))
    const baseMs = Math.max(
      1,
      clampSafeInt(options.baseBackoffMs ?? DEFAULT_EXTRACTION_BACKOFF_BASE_MS, DEFAULT_EXTRACTION_BACKOFF_BASE_MS)
    )
    const maxMs = Math.max(
      baseMs,
      clampSafeInt(options.maxBackoffMs ?? DEFAULT_EXTRACTION_BACKOFF_MAX_MS, DEFAULT_EXTRACTION_BACKOFF_MAX_MS)
    )
    const maxRetentionMs = Math.max(
      1,
      clampSafeInt(options.maxRetentionMs ?? DEFAULT_FAILED_SESSION_RETENTION_MS, DEFAULT_FAILED_SESSION_RETENTION_MS)
    )

    let result: RecordExtractionFailureResult | null = null
    const tx = db.transaction(() => {
      const existing = db
        .query<{ retry_count: number; first_failure_at: number | null }, [string, string]>(
          `SELECT retry_count, first_failure_at
           FROM active_sessions
           WHERE session_id = ? AND provider = ?`
        )
        .get(sessionId, provider)
      if (!existing) return

      const retryCount = Math.max(0, existing.retry_count ?? 0) + 1
      const firstFailureAt =
        existing.first_failure_at !== null && existing.first_failure_at > 0
          ? existing.first_failure_at
          : now
      const exponent = Math.min(20, retryCount - 1)
      const delayMs = Math.min(maxMs, baseMs * Math.pow(2, exponent))
      const nextRetryAt = clampSafeInt(now + delayMs, now)
      const retentionExpired = now - firstFailureAt >= maxRetentionMs

      db.run(
        `UPDATE active_sessions
         SET retry_count = ?,
             first_failure_at = ?,
             next_retry_at = ?
         WHERE session_id = ? AND provider = ?`,
        retryCount,
        firstFailureAt,
        nextRetryAt,
        sessionId,
        provider
      )

      result = {
        retryCount,
        firstFailureAt,
        nextRetryAt,
        retentionExpired
      }
    })
    tx.immediate()
    return result
  }

  clearExtractionFailure(sessionId: string, provider: WireProvider = 'anthropic'): void {
    if (!sessionId) return
    const db = this.dbPool.getDb(this.namespace)
    db.run(
      `UPDATE active_sessions
       SET retry_count = 0,
           first_failure_at = NULL,
           next_retry_at = NULL
       WHERE session_id = ? AND provider = ?`,
      sessionId,
      provider
    )
  }

  listIdleSessions(
    idleBeforeMs: number,
    options?: { nowMs?: number; maxFailedRetentionMs?: number; peekOnly?: boolean }
  ): Array<{ sessionId: string; provider: WireProvider; lastSeenAt: number }> {
    if (!Number.isFinite(idleBeforeMs)) return []
    const db = options?.peekOnly
      ? this.dbPool.peekOpenDb(this.namespace)
      : this.dbPool.getDb(this.namespace)
    if (!db) return []
    const clauses = [
      "NOT (pruned_at IS NOT NULL AND events_json = '[]')",
      'last_seen_at > 0',
      'last_seen_at <= ?'
    ]
    const params: SQLQueryBindings[] = [clampSafeInt(idleBeforeMs, 0)]

    if (options?.nowMs !== undefined && Number.isFinite(options.nowMs)) {
      const now = clampSafeInt(options.nowMs, 0)
      if (
        options.maxFailedRetentionMs !== undefined
        && Number.isFinite(options.maxFailedRetentionMs)
        && options.maxFailedRetentionMs > 0
      ) {
        const failureCutoff = clampSafeInt(now - Math.trunc(options.maxFailedRetentionMs), 0)
        clauses.push('(next_retry_at IS NULL OR next_retry_at <= ? OR (first_failure_at IS NOT NULL AND first_failure_at <= ?))')
        params.push(now, failureCutoff)
      } else {
        clauses.push('(next_retry_at IS NULL OR next_retry_at <= ?)')
        params.push(now)
      }
    }

    const rows = db
      .query<{ session_id: string; provider: string; last_seen_at: number }, SQLQueryBindings[]>(
        `SELECT session_id, provider, last_seen_at
         FROM active_sessions
         WHERE ${clauses.join(' AND ')}
         ORDER BY last_seen_at ASC`
      )
      .all(...params)

    return rows.map(row => ({
      sessionId: row.session_id,
      provider: normalizeProvider(row.provider),
      lastSeenAt: row.last_seen_at
    }))
  }

  pruneIdleSessionRetainingWatermark(
    sessionId: string,
    expectedLastSeenAtMax: number,
    provider: WireProvider = 'anthropic'
  ): boolean {
    if (!sessionId || !Number.isFinite(expectedLastSeenAtMax)) return false
    const db = this.dbPool.getDb(this.namespace)
    const maxTs = clampSafeInt(expectedLastSeenAtMax, 0)
    const now = clampSafeInt(this.clock.now(), 0)
    let changed = false

    const tx = db.transaction(() => {
      const row = db
        .query<
          {
            session_id: string
            provider: string
            compaction_epoch: number
            last_extracted_event_idx: number
            extracted_high_water: number
          },
          [string, string, number]
        >(
          `SELECT session_id, provider, compaction_epoch, last_extracted_event_idx, extracted_high_water
           FROM active_sessions
           WHERE session_id = ? AND provider = ? AND last_seen_at <= ?
             AND NOT (pruned_at IS NOT NULL AND events_json = '[]')`
        )
        .get(sessionId, provider, maxTs)

      if (!row) return

      if (row.compaction_epoch > 0) {
        upsertSessionEpochRow(db, row.session_id, row.provider, row.compaction_epoch, now)
      }
      const highWater = Math.max(0, row.extracted_high_water ?? 0, row.last_extracted_event_idx ?? 0)
      db.run(
        `INSERT INTO session_extraction_watermarks (
          session_id, provider, extracted_high_water, last_extracted_at, pruned_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(session_id, provider) DO UPDATE SET
          extracted_high_water = MAX(session_extraction_watermarks.extracted_high_water, excluded.extracted_high_water),
          last_extracted_at = MAX(session_extraction_watermarks.last_extracted_at, excluded.last_extracted_at),
          pruned_at = excluded.pruned_at,
          updated_at = excluded.updated_at`,
        row.session_id,
        row.provider,
        highWater,
        highWater > 0 ? now : 0,
        now,
        now
      )

      // Preserve the active_sessions row so retrieval suppression state (recently_injected_ids_json,
      // previous_prompt_embedding, retrieval_state_version, last_prompt_at), compaction_epoch,
      // cwd, and project survive 15-minute idle pauses. Aged pruned rows are purged after 24h
      // by pruneRetentionData().
      const res = db.run(
        `UPDATE active_sessions
         SET events_json = '[]',
             last_extracted_event_idx = 0,
             last_ingested_msg_count = 0,
             last_ingested_tail_hash = '',
             last_event_was_response = 0,
             extracted_high_water = MAX(extracted_high_water, last_extracted_event_idx),
             next_retry_at = NULL,
             retry_count = 0,
             first_failure_at = NULL,
             pruned_at = ?
         WHERE session_id = ? AND provider = ? AND last_seen_at <= ?
           AND NOT (pruned_at IS NOT NULL AND events_json = '[]')`,
        now,
        sessionId,
        provider,
        maxTs
      )
      changed = res.changes > 0
    })
    tx.immediate()
    return changed
  }
}
