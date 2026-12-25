import type { TeamKnowledgeStore } from './team-store.js'
import {
  MAX_EARLIER_SESSION_RECORDS,
  addTokenUsage,
  buildExtractionRecordSummaries,
  clampModelMaxTokens,
  coerceCompactionEpoch,
  computeIncrementalStartIndex,
  dedupeInjectedMemories,
  emptyTokenUsage,
  extractRecordsCore,
  extractRepoProjectCandidates,
  getEarlierSessionRecords,
  hasTokenUsage,
  ingestExtractedRecords,
  isCatchAllDirectory,
  isEphemeralWorktreePath,
  isExtractionRunFailure,
  normalizePortableProject,
  rateInjectedMemoriesCore,
  redactSecretValues,
  sanitizeExtractionFailure,
  stripStandaloneWrappersForView,
  type Clock,
  type CoreTranscriptEvent,
  type EmbeddingClient,
  type ExtractionFailure,
  type ExtractionFlushReason,
  type ExtractionRun,
  type HelpfulSummaryStyle,
  type IdGenerator,
  type LlmTransport,
  type MemoryRecord,
  isTeamRecordId
} from '@claude-memory/core'
import { DatabasePoolClosedError, type NamespaceDbPool } from './db.js'
import {
  buildCoreTranscript,
  countSubstantiveEvents,
  measureEventsChars
} from './session-wire-mapper.js'
import {
  applyAutoSessionVerdicts,
  extractHumanPromptPreview,
  recordExtractionInSessionHistory,
  upsertDailyStatsSnapshot,
  type ApplyAutoSessionVerdictsParams
} from './sqlite-analytics.js'
import {
  enqueueHelpfulNotice,
  helpfulSummaryStyleForUser,
  normalizeNoticeUserId,
  readSessionNoticeUserId
} from './sqlite-helpful-notices.js'
import type {
  ObservedSessionState,
  RecordExtractionFailureOptions,
  RecordExtractionFailureResult
} from './sqlite-sessions.js'
import {
  SqliteExtractionRunStore,
  SqliteSessionObserverStore,
  SqliteSettingsStore,
  createNamespaceAdapters
} from './store-adapter.js'
import type { VectorIndexCache } from './vector-index.js'
import type { WireProvider } from './wire-types.js'

export const DEFAULT_EXTRACTION_MAX_TOKENS = 128_000
export const DEFAULT_EXTRACTION_CHUNK_MAX_CHARS = 480_000
export const MAX_INCREMENTAL_OVERLAP_CHARS = 12_000
export const MAX_EXTRACTION_ALLOWED_PROJECTS = 48
const MAX_TOKEN_SPLIT_RETRIES = 2
const MAX_TOOL_INPUT_STRING_DEPTH = 6
const ACKNOWLEDGMENT = /^(?:thanks|thank you|thx|ty|cheers|ok|okay|k|kk|got it|understood|sounds good|looks good(?: to me)?|makes sense|cool|good|great|nice|awesome|perfect|sweet|lgtm|you'?re welcome|welcome|no problem|np|happy to help|anytime|sure thing)$/i

export type FlushReason = ExtractionFlushReason

export interface SessionExtractorLogger {
  info(msg: string): void
  warn(msg: string): void
  error(msg: string, meta?: unknown): void
}

export interface ExtractionDeltaOutcome {
  ok: boolean
  skipped?: boolean
  failed?: boolean
  refused?: boolean
  hasMore?: boolean
  retrievalCountsPending?: true
  errorKind?: ExtractionFailure['kind']
  backoff?: RecordExtractionFailureResult | null
}

export interface ExtractSessionDeltaParams {
  teamStore?: TeamKnowledgeStore
  namespace: string
  sessionId: string
  reason: FlushReason
  provider?: WireProvider
  apiKey?: string
  nowMs?: number
  /** Compaction epoch of the extracted turns (falls back to `session.compactionEpoch`). */
  sourceCompactionEpoch?: number
  maxChunkChars?: number
  failureBackoff?: Omit<RecordExtractionFailureOptions, 'nowMs'>
  dbPool: NamespaceDbPool
  vectorCache: VectorIndexCache
  embedder: EmbeddingClient
  llm: LlmTransport
  clock: Clock
  ids: IdGenerator
  isAborted: () => boolean
  onNamespaceDirty?: (namespace: string) => void
  logger: SessionExtractorLogger
}

export async function writeSessionUsefulness(params: Pick<
  ApplyAutoSessionVerdictsParams, 'db' | 'store' | 'helpfulIds' | 'ratedAt'
> & {
  observerStore: SqliteSessionObserverStore
  teamStore?: TeamKnowledgeStore
  session: Pick<ObservedSessionState, 'sessionId' | 'provider' | 'userId' | 'project' | 'cwd'>
  candidates: ApplyAutoSessionVerdictsParams['memories']
  helpfulSummary?: string
  allowNegatives?: boolean
  snapshotMemoryCount?: number
  logger: SessionExtractorLogger
}): Promise<void> {
  const { db, store, observerStore, session, candidates, helpfulIds, helpfulSummary, ratedAt } = params
  const { sessionId, provider, project, cwd } = session
  const memories = params.allowNegatives ? candidates : candidates.filter(m => helpfulIds.has(m.id))
  if (memories.length === 0) return

  const { teamUsageDeltas } = applyAutoSessionVerdicts({
    db, store, sessionId, provider, project, cwd, memories, helpfulIds, ratedAt
  })
  if (teamUsageDeltas?.length) {
    await params.teamStore?.incrementCounters(teamUsageDeltas).catch(error => {
      params.logger.warn(`Failed to update team usefulness counters: ${error instanceof Error ? error.message : String(error)}`)
    })
  }
  const personalHelpfulIds = new Set([...helpfulIds].filter(id => !isTeamRecordId(id)))
  const userId = normalizeNoticeUserId(session.userId)
  if (personalHelpfulIds.size > 0 && personalHelpfulIds.size === helpfulIds.size && helpfulSummary && userId) {
    try {
      const idList = [...personalHelpfulIds]
      const placeholders = idList.map(() => '?').join(', ')
      const effectiveRows = db.query<{ memory_id: string }, (string | number)[]>(
        `SELECT memory_id FROM session_memory_verdicts
         WHERE session_id = ? AND provider = ? AND memory_id IN (${placeholders})
           AND COALESCE(user_verdict, auto_verdict) = 'helpful'`
      ).all(sessionId, provider, ...idList)
      if (effectiveRows.length === idList.length
        && normalizeNoticeUserId(readSessionNoticeUserId(db, sessionId, provider)) === userId) {
        enqueueHelpfulNotice(db, { userId, sessionId, provider, summary: helpfulSummary, helpfulIds: personalHelpfulIds, nowMs: ratedAt })
      }
    } catch (error) {
      params.logger.warn(`Failed to enqueue helpful memory notice: ${error instanceof Error ? error.message : String(error)}`)
    }
  }

  // Retrieval counts are reconciled by extraction. Mid-session ratings only merge positive IDs.
  const ratedMemoryCount = memories.length === candidates.length ? params.snapshotMemoryCount : undefined
  observerStore.markMemoriesRated(
    sessionId,
    memories.map(m => m.id),
    ratedMemoryCount === undefined ? undefined : { ratedMemoryCount },
    provider
  )
}

function selectChunkEndIndex(
  events: readonly Parameters<typeof measureEventsChars>[0][number][],
  lastExtractedIdx: number,
  snapshotEventsLength: number,
  chunkCharLimit: number
): number {
  let accChars = 0
  let substantiveInChunk = 0
  let endIdx = lastExtractedIdx
  for (let i = lastExtractedIdx; i < snapshotEventsLength; i += 1) {
    const ev = events[i]!
    const evChars = measureEventsChars([ev])
    if (endIdx > lastExtractedIdx && substantiveInChunk > 0 && accChars + evChars > chunkCharLimit) {
      break
    }
    accChars += evChars
    if (countSubstantiveEvents([ev]) > 0) {
      substantiveInChunk += 1
    }
    endIdx = i + 1
  }
  return endIdx > lastExtractedIdx ? endIdx : snapshotEventsLength
}

function trimOverlapStartIndexByChars(
  events: readonly CoreTranscriptEvent[],
  startIdx: number,
  lastExtractedIdx: number,
  maxOverlapChars: number
): number {
  if (startIdx >= lastExtractedIdx || maxOverlapChars <= 0) return lastExtractedIdx
  let accChars = 0
  let chosenStart = lastExtractedIdx
  for (let i = lastExtractedIdx - 1; i >= startIdx; i -= 1) {
    const evChars = measureEventsChars([events[i]!])
    if (accChars + evChars > maxOverlapChars) {
      break
    }
    accChars += evChars
    chosenStart = i
  }
  return chosenStart
}

function collectStringLeaves(value: unknown, out: string[], depth = 0): void {
  if (typeof value === 'string') {
    out.push(value)
  } else if (depth < MAX_TOOL_INPUT_STRING_DEPTH && value && typeof value === 'object') {
    for (const child of Object.values(value)) collectStringLeaves(child, out, depth + 1)
  }
}

/**
 * Repos referenced by workspace paths in tool-call INPUTS only. Tool results are excluded
 * on purpose: listings such as `ls /mnt/Programming` would otherwise allowlist every repo.
 */
export function collectToolInputRepoProjects(events: readonly CoreTranscriptEvent[]): string[] {
  const strings: string[] = []
  for (const event of events) {
    if (event.type === 'tool_call') collectStringLeaves(event.input, strings)
  }
  return extractRepoProjectCandidates(strings.join('\n'))
}

/** Projects a session window worked in: its open repo plus repos its tool calls touched. */
export function collectObservedProjects(
  sessionProject: string,
  events: readonly CoreTranscriptEvent[]
): string[] {
  return [...new Set([sessionProject, ...collectToolInputRepoProjects(events)].filter(Boolean))]
}

/**
 * Closed list of projects an extracted record may be explicitly attributed to: the projects the
 * session worked in first, then other repos already known in the namespace.
 */
export function buildExtractionAllowedProjects(
  observedProjects: readonly string[],
  knownProjects: readonly string[]
): string[] {
  return [...new Set([...observedProjects, ...knownProjects].filter(Boolean))]
    .slice(0, MAX_EXTRACTION_ALLOWED_PROJECTS)
}

/**
 * Extract durable memories, run write reconciliation, rate injected memories,
 * and apply atomic retrieval/usage counter increments for a single session delta.
 */
export async function extractSessionDelta(
  params: ExtractSessionDeltaParams
): Promise<ExtractionDeltaOutcome> {
  const {
    namespace,
    teamStore,
    sessionId,
    reason,
    provider,
    apiKey,
    nowMs,
    maxChunkChars,
    failureBackoff,
    dbPool,
    vectorCache,
    embedder,
    llm,
    clock,
    ids,
    isAborted,
    onNamespaceDirty,
    logger
  } = params

  if (isAborted() || dbPool.isClosed()) {
    return { ok: false, failed: true }
  }

  const observerStore = new SqliteSessionObserverStore({
    namespace,
    dbPool,
    clock
  })
  const session = observerStore.loadSession(sessionId, provider)
  if (!session) return { ok: true, skipped: true }
  const effectiveProvider = provider ?? session.provider

  const snapshotEventsLength = session.events.length
  const lastExtractedIdx = Math.min(session.lastExtractedEventIdx, snapshotEventsLength)
  const newEvents = session.events.slice(lastExtractedIdx)
  const substantiveNewCount = countSubstantiveEvents(newEvents)

  const snapshotMemories = session.injectedMemories
  const snapshotMemoryCount = snapshotMemories.length
  const countedMemoryCount = Math.min(session.countedMemoryCount, snapshotMemoryCount)
  const ratedMemoryCount = Math.min(session.ratedMemoryCount, snapshotMemoryCount)
  const uncountedMemories = snapshotMemories.slice(countedMemoryCount)
  const ratedSet = new Set(session.ratedMemoryIds)
  const dedupedSnapshotMemories = dedupeInjectedMemories(snapshotMemories)
  const refusalExcludedSet = new Set(
    dedupedSnapshotMemories.filter(entry => entry.refusalExcluded).map(entry => entry.id)
  )
  const allInjectedMemories = dedupedSnapshotMemories.filter(entry => !refusalExcludedSet.has(entry.id))
  const unratedMemories = dedupeInjectedMemories(snapshotMemories.slice(ratedMemoryCount)).filter(
    entry => !ratedSet.has(entry.id) && !refusalExcludedSet.has(entry.id)
  )

  const adapters = createNamespaceAdapters({
    namespace,
    dbPool,
    vectorCache,
    embedder,
    openRouterApiKey: apiKey,
    provider: effectiveProvider,
    embeddingDim: embedder.dimensions,
    clock
  })

  const reconcileRetrievalCount = async (): Promise<void> => {
    if (uncountedMemories.length === 0 || dbPool.isClosed()) return
    const deltas = new Map<string, number>()
    for (const entry of uncountedMemories) {
      if (!entry.id) continue
      deltas.set(entry.id, (deltas.get(entry.id) ?? 0) + 1)
    }
    if (deltas.size > 0) {
      const now = clock.now()
      const updates = Array.from(deltas.entries()).map(([id, retrievalDelta]) => ({
        id, retrievalDelta, lastRetrievedAt: now
      }))
      const teamUpdates = updates.filter(delta => isTeamRecordId(delta.id))
      // Count team retrievals first so their failure leaves the personal deltas pending too.
      if (teamUpdates.length) await teamStore?.incrementCounters(teamUpdates)
      await adapters.store.incrementCounters(updates.filter(delta => !isTeamRecordId(delta.id)))
    }
    observerStore.markRetrievalCounted(sessionId, snapshotMemoryCount, effectiveProvider)
  }

  const reconcileRetrievalCountSafely = async (): Promise<Pick<ExtractionDeltaOutcome, 'retrievalCountsPending'>> => {
    try {
      await reconcileRetrievalCount()
      return {}
    } catch (error) {
      logger.warn(`Failed to update retrieval count: ${error instanceof Error ? error.message : String(error)}`)
      return { retrievalCountsPending: true }
    }
  }

  const persisted = new SqliteSettingsStore({
    namespace,
    dbPool,
    clock
  }).loadSettings()

  const extractionMaxTokens = clampModelMaxTokens(
    persisted.settings.extractionModel,
    DEFAULT_EXTRACTION_MAX_TOKENS
  )

  const isTerminalReason = reason === 'idle' || reason === 'compaction'

  if (newEvents.length === 0 || substantiveNewCount === 0) {
    return { ok: true, skipped: true, ...await reconcileRetrievalCountSafely() }
  }

  if (!persisted.autoExtract) {
    return { ok: true, skipped: true, ...await reconcileRetrievalCountSafely() }
  }

  const configuredMaxTranscript =
    persisted.settings.maxTranscriptChars > 0
      ? persisted.settings.maxTranscriptChars
      : DEFAULT_EXTRACTION_CHUNK_MAX_CHARS
  const maxNewEventsForTranscript = Math.max(
    4_000,
    Math.floor(configuredMaxTranscript * 0.85) - MAX_INCREMENTAL_OVERLAP_CHARS
  )
  const chunkCharLimit = Math.max(
    4_000,
    Math.min(maxNewEventsForTranscript, maxChunkChars ?? DEFAULT_EXTRACTION_CHUNK_MAX_CHARS)
  )
  let windowEndIdx = selectChunkEndIndex(
    session.events,
    lastExtractedIdx,
    snapshotEventsLength,
    chunkCharLimit
  )

  let startIdx = lastExtractedIdx > 0
    ? computeIncrementalStartIndex(
        session.events.slice(0, windowEndIdx),
        lastExtractedIdx,
        persisted.settings.extractionContextOverlapTurns
      )
    : 0
  if (startIdx < lastExtractedIdx) {
    startIdx = trimOverlapStartIndexByChars(
      session.events,
      startIdx,
      lastExtractedIdx,
      MAX_INCREMENTAL_OVERLAP_CHARS
    )
  }

  let transcriptEvents = session.events.slice(startIdx, windowEndIdx)
  const isIncremental = lastExtractedIdx > 0 || session.extractedHighWater > 0
  const earlierSessionRecords = isIncremental
    ? await adapters.store.listEarlierSessionRecords(sessionId, effectiveProvider, MAX_EARLIER_SESSION_RECORDS)
    : []
  const windowNewEvents = session.events.slice(lastExtractedIdx, windowEndIdx)
  const isShortContinuation = isTerminalReason
    && earlierSessionRecords.length > 0
    && countSubstantiveEvents(windowNewEvents) > 0
  const minChars = Math.max(0, persisted.settings.extractionMinTokens) * 4
  const isAcknowledgmentText = (text: string): boolean => {
    const phrases = text.split(/[,.!]+/).map(part => part.trim().replace(/\s+/g, ' ')).filter(Boolean)
    return phrases.length > 0 && phrases.every(phrase => ACKNOWLEDGMENT.test(phrase))
  }
  const shortWindowTextEvents = isShortContinuation && measureEventsChars(windowNewEvents) < minChars
    && !windowNewEvents.some(event => event.type === 'tool_call' || event.type === 'tool_result')
    ? windowNewEvents.flatMap(event =>
        event.type === 'user' || event.type === 'assistant'
          ? [{
              role: event.type,
              text: (event.type === 'user' ? stripStandaloneWrappersForView(event.text) : event.text).trim()
            }]
          : []
      ).filter(event => event.text.length > 0)
    : []
  const acknowledgmentOnly = shortWindowTextEvents.length > 0
    && shortWindowTextEvents.some(event => event.role === 'user')
    && shortWindowTextEvents.every(event => isAcknowledgmentText(event.text))
  if (acknowledgmentOnly || (minChars > 0 && measureEventsChars(transcriptEvents) < minChars && !isShortContinuation)) {
    const retrieval = await reconcileRetrievalCountSafely()
    if (windowEndIdx < snapshotEventsLength) {
      // Advance past a short intermediate window (e.g. a tiny turn ahead of a large chunk)
      // so idle sweeping does not prune later unextracted chunks unseen.
      observerStore.advanceExtractedEventIdx(sessionId, windowEndIdx, effectiveProvider, {
        overlapTurns: persisted.settings.extractionContextOverlapTurns
      })
      return { ok: true, skipped: true, hasMore: true, ...retrieval }
    }
    return { ok: true, skipped: true, ...retrieval }
  }

  let transcript = buildCoreTranscript(transcriptEvents)
  const runId = ids.nextId()
  const runStartedAt = clock.now()
  const normalizedSessionProject =
    session.cwd && isCatchAllDirectory(session.cwd)
      ? ''
      : session.cwd && !isEphemeralWorktreePath(session.cwd)
        ? normalizePortableProject(session.cwd).project
        : session.project
          ? normalizePortableProject(session.project).project
          : ''

  const knownRepoProjects = adapters.store.listActiveRepoProjects()
  let observedProjects: string[] = []

  let extractResult!: Awaited<ReturnType<typeof extractRecordsCore>>
  let accumulatedExtractUsage = emptyTokenUsage()
  let ingestResult: Awaited<ReturnType<typeof ingestExtractedRecords>> | null = null
  let augmented: MemoryRecord[] = []
  const visibleEarlierRecords = getEarlierSessionRecords({ earlierSessionRecords, injectedMemories: allInjectedMemories })
  let memoryContext = { injectedMemories: allInjectedMemories, earlierSessionRecords: visibleEarlierRecords }
  let retriedWithoutMemoryContext = false
  let skippedPoisonedInjectedMemories = false
  const helpfulSummaryStyle: HelpfulSummaryStyle = unratedMemories.length > 0
    ? helpfulSummaryStyleForUser(dbPool.getDb(namespace), session.userId)
    : 'terse'

  try {
    let tokenSplitRetries = 0
    for (;;) {
      const overlapEventCount = Math.max(0, lastExtractedIdx - startIdx)
      observedProjects = collectObservedProjects(normalizedSessionProject, session.events.slice(0, windowEndIdx))
      extractResult = await extractRecordsCore(
        transcript,
        {
          sessionId,
          runId,
          cwd: session.cwd ?? '',
          project: normalizedSessionProject || undefined,
          ...memoryContext,
          rateableMemoryIds: retriedWithoutMemoryContext ? [] : unratedMemories.map(m => m.id),
          rateUsefulness: !retriedWithoutMemoryContext && unratedMemories.length > 0,
          isIncremental,
          overlapEventCount,
          maxTranscriptChars: persisted.settings.maxTranscriptChars,
          allowedProjects: buildExtractionAllowedProjects(observedProjects, knownRepoProjects),
          observedProjects
        },
        {
          llm,
          model: persisted.settings.extractionModel,
          maxTokens: extractionMaxTokens,
          clock,
          ids,
          tokenUsage: adapters.tokenUsage,
          helpfulSummaryStyle,
          isCatchAllProject: isCatchAllDirectory,
          includeHistoryPreview: true,
          includeStaticDocsGuidance: false,
          includeWriteHintsGuidance: false
        }
      )

      if (isAborted() || dbPool.isClosed()) {
        return { ok: false, failed: true }
      }

      accumulatedExtractUsage = addTokenUsage(accumulatedExtractUsage, extractResult.tokenUsage)

      if (
        extractResult.error?.kind === 'api_error'
        && extractResult.error.code === 'refusal'
        && (memoryContext.injectedMemories.length > 0 || memoryContext.earlierSessionRecords.length > 0)
      ) {
        logger.warn(
          `Extraction refused with memory context on ${namespace}/${sessionId}; retrying once without it`
        )
        memoryContext = { injectedMemories: [], earlierSessionRecords: [] }
        retriedWithoutMemoryContext = true
        continue
      }

      if (
        extractResult.error?.kind === 'max_tokens'
        && extractResult.records.length === 0
        && tokenSplitRetries < MAX_TOKEN_SPLIT_RETRIES
      ) {
        tokenSplitRetries += 1
        const span = windowEndIdx - lastExtractedIdx
        let narrowed = false
        if (span > 1) {
          let splitEnd = lastExtractedIdx + Math.max(1, Math.floor(span / 2))
          while (
            splitEnd < windowEndIdx
            && countSubstantiveEvents(session.events.slice(lastExtractedIdx, splitEnd)) === 0
          ) {
            splitEnd += 1
          }
          if (splitEnd < windowEndIdx) {
            logger.warn(
              `Extraction hit max_tokens (${extractionMaxTokens}) with 0 records on ${namespace}/${sessionId}; splitting window ${span} -> ${splitEnd - lastExtractedIdx} events`
            )
            windowEndIdx = splitEnd
            narrowed = true
          }
        }
        if (!narrowed && startIdx < lastExtractedIdx) {
          logger.warn(
            `Extraction hit max_tokens (${extractionMaxTokens}) with 0 records on ${namespace}/${sessionId}; dropping ${lastExtractedIdx - startIdx} overlap events`
          )
          startIdx = lastExtractedIdx
          narrowed = true
        }
        if (narrowed) {
          transcriptEvents = session.events.slice(startIdx, windowEndIdx)
          transcript = buildCoreTranscript(transcriptEvents)
          continue
        }
      }
      break
    }

    if (retriedWithoutMemoryContext && visibleEarlierRecords.length === 0 && !extractResult.error) {
      skippedPoisonedInjectedMemories = true
    }

    const now = clock.now()
    const resolvedSourceEpoch = coerceCompactionEpoch(params.sourceCompactionEpoch) ?? session.compactionEpoch
    const redactionSecrets = [apiKey]
    augmented = extractResult.records.map(record => ({
      ...redactSecretValues(record, redactionSecrets) as MemoryRecord,
      sourceSessionId: sessionId,
      sourceCompactionEpoch: resolvedSourceEpoch,
      timestamp: record.timestamp ?? now
    }))

    const injectedIds = new Set(allInjectedMemories.map(entry => entry.id))
    const visibleEarlierSessionRecordIds = retriedWithoutMemoryContext
      ? []
      : [
          ...memoryContext.earlierSessionRecords.map(record => record.id),
          ...earlierSessionRecords
            .filter(record => !record.deprecated && injectedIds.has(record.id))
            .map(record => record.id)
        ]

    ingestResult = augmented.length > 0
      ? await ingestExtractedRecords(
          {
            records: augmented,
            sessionId,
            runId,
            observedProjects,
            earlierSessionRecordIds: visibleEarlierSessionRecordIds,
            settings: {
              enableWriteReconciliation: persisted.settings.enableWriteReconciliation,
              writeReconciliationThreshold: persisted.settings.writeReconciliationThreshold,
              extractionDedupThreshold: persisted.settings.extractionDedupThreshold,
              maintenanceModel: persisted.settings.maintenanceModel
            },
            initialTokenUsage: accumulatedExtractUsage
          },
          {
            store: adapters.store,
            embedder,
            llm,
            clock,
            tokenUsage: adapters.tokenUsage
          }
        )
      : null
  } catch (error) {
    if (isAborted() || error instanceof DatabasePoolClosedError) {
      return { ok: false, failed: true }
    }
    logger.warn(`Extraction failed (${reason}): ${error instanceof Error ? error.message : String(error)}`)
    const backoff = !dbPool.isClosed()
      ? observerStore.recordExtractionFailureWithBackoff(sessionId, effectiveProvider, {
          nowMs: nowMs ?? clock.now(),
          ...(failureBackoff ?? {})
        })
      : null
    return { ok: false, failed: true, backoff }
  }

  if (isAborted() || dbPool.isClosed()) {
    return { ok: false, failed: true }
  }

  let totalTokenUsage = ingestResult ? ingestResult.tokenUsage : accumulatedExtractUsage

  const retrieval = await reconcileRetrievalCountSafely()

  // Negative (`unhelpful`) verdicts require a complete single-chunk terminal view of the
  // session (`idle` or `compaction`) with no earlier turns trimmed/pruned away. Partial,
  // marathon, split, and post-trim chunks record verified positive `helpful` hits immediately
  // (before overlap trimming can drop earlier turns) and leave non-selected memories unset.
  const canRecordNegatives =
    isTerminalReason
    && lastExtractedIdx === 0
    && startIdx === 0
    && windowEndIdx >= snapshotEventsLength
    && session.extractedHighWater === 0

  if (skippedPoisonedInjectedMemories && !dbPool.isClosed()) {
    // Only exclude the newly-injected unrated subset when present so already-rated healthy
    // memories stay visible for dedup/anti-amplification on future chunks. If no unrated
    // memories were in this attempt, exclude the full attempted set.
    const offendingMemories = unratedMemories.length > 0 ? unratedMemories : allInjectedMemories
    observerStore.markRefusalExcludedInjectedMemories(
      sessionId,
      offendingMemories.map(m => m.id),
      snapshotMemoryCount,
      effectiveProvider,
      { advanceRatedCursor: unratedMemories.length > 0 }
    )
  }

  if (unratedMemories.length > 0 && !retriedWithoutMemoryContext && !isAborted()) {
    try {
      const allowedIds = new Set(unratedMemories.map(m => m.id))
      let rawHelpfulIds: string[] = []
      let helpfulSummary: string | undefined
      let ratedSucceeded = false
      let hadUnknownIds = false

      if (extractResult.usefulnessRated === true) {
        rawHelpfulIds = extractResult.helpfulMemoryIds ?? []
        helpfulSummary = extractResult.helpfulSummary
        ratedSucceeded = true
        hadUnknownIds = extractResult.usefulnessHadUnknownIds === true
      } else if (
        isTerminalReason
        && extractResult.error
        && extractResult.error.kind !== 'api_error'
        && extractResult.error.kind !== 'no_auth'
      ) {
        // Only fall back to a dedicated rating call when emit_records itself failed to parse
        // or hit max_tokens on a terminal flush. If emit_records succeeded without a valid
        // helpfulMemoryIds array, leave verdicts unset rather than guessing `unhelpful`.
        const rating = await rateInjectedMemoriesCore(transcript, unratedMemories, {
          llm,
          model: persisted.settings.extractionModel,
          maxTokens: extractionMaxTokens,
          helpfulSummaryStyle,
          clock,
          tokenUsage: adapters.tokenUsage,
          sessionId,
          runId
        })
        totalTokenUsage = addTokenUsage(totalTokenUsage, rating.tokenUsage)
        if (rating.rated && !rating.truncated) {
          rawHelpfulIds = rating.helpfulIds
          helpfulSummary = rating.helpfulSummary
          ratedSucceeded = true
          hadUnknownIds = rating.hadUnknownIds === true
        }
      }

      if (ratedSucceeded && !isAborted() && !dbPool.isClosed()) {
        const helpfulIds = new Set(
          rawHelpfulIds.filter(id => typeof id === 'string' && allowedIds.has(id))
        )
        await writeSessionUsefulness({
          teamStore,
          db: dbPool.getDb(namespace),
          store: adapters.store,
          observerStore,
          session,
          candidates: unratedMemories,
          helpfulIds,
          ...(helpfulSummary ? { helpfulSummary } : {}),
          ratedAt: clock.now(),
          allowNegatives: canRecordNegatives && !hadUnknownIds,
          snapshotMemoryCount,
          logger
        })
      }
    } catch (error) {
      if (!isAborted()) {
        logger.warn(`Usefulness rating error (${reason}): ${error instanceof Error ? error.message : String(error)}`)
      }
    }
  }

  if (dbPool.isClosed()) {
    return { ok: false, failed: true }
  }

  const insertedIds = Array.from(new Set(ingestResult?.insertedIds ?? []))
  const updatedIds = Array.from(new Set(ingestResult?.updatedIds ?? []))
  const uniquePersistedIds = Array.from(new Set([...insertedIds, ...updatedIds]))
  const recordOutcomes = ingestResult?.recordOutcomes ?? []
  const skippedRecordCount = recordOutcomes.filter(o => o.outcome === 'skipped').length
  const failedRecordCount = recordOutcomes.filter(o => o.outcome === 'failed').length
  const sanitizedError = sanitizeExtractionFailure(extractResult.error)
  const isRefusal = sanitizedError?.kind === 'api_error' && sanitizedError.code === 'refusal'

  const runFailure = isExtractionRunFailure({
    error: sanitizedError,
    recordCount: uniquePersistedIds.length,
    failedRecordCount
  })

  let backoff: RecordExtractionFailureResult | null = null
  if (!runFailure) {
    observerStore.advanceExtractedEventIdx(sessionId, windowEndIdx, effectiveProvider, {
      overlapTurns: persisted.settings.extractionContextOverlapTurns
    })
    observerStore.clearExtractionFailure(sessionId, effectiveProvider)
  } else if (isRefusal) {
    // Provider safety refusals are deterministic for a fixed transcript chunk:
    // advance past the refused window with zero overlap so refused turns are dropped
    // instead of burning retries or poisoning subsequent chunks.
    logger.warn(
      `Extraction refused on ${namespace}/${sessionId} (${reason}); advancing watermark past ${windowEndIdx - lastExtractedIdx} events without retry`
    )
    observerStore.advanceExtractedEventIdx(sessionId, windowEndIdx, effectiveProvider, {
      overlapTurns: 0
    })
    observerStore.clearExtractionFailure(sessionId, effectiveProvider)
  } else {
    backoff = observerStore.recordExtractionFailureWithBackoff(sessionId, effectiveProvider, {
      nowMs: nowMs ?? clock.now(),
      ...(failureBackoff ?? {})
    })
  }

  let firstPrompt: string | undefined
  for (const m of transcript.messages) {
    if (m.role !== 'user' || !m.text.trim()) continue
    const clean = extractHumanPromptPreview(m.text, 240)
    if (clean) {
      firstPrompt = clean
      break
    }
  }
  const extractedRecords = buildExtractionRecordSummaries(augmented, recordOutcomes)

  const runRecord: ExtractionRun = {
    runId,
    sessionId,
    transcriptPath: '',
    timestamp: clock.now(),
    recordCount: uniquePersistedIds.length,
    parseErrorCount: 0,
    skippedRecordCount,
    failedRecordCount,
    extractedRecordIds: insertedIds,
    ...(updatedIds.length > 0 ? { updatedRecordIds: updatedIds } : {}),
    ...(extractedRecords.length > 0 ? { extractedRecords } : {}),
    duration: Math.max(0, clock.now() - runStartedAt),
    ...(firstPrompt ? { firstPrompt } : {}),
    ...(hasTokenUsage(totalTokenUsage) ? { tokenUsage: totalTokenUsage } : {}),
    extractedEventCount: runFailure && !isRefusal ? undefined : windowEndIdx,
    ...(isIncremental ? { isIncremental: true } : {}),
    flushReason: reason,
    ...(ingestResult?.supersedesMissing ? { supersedesMissing: ingestResult.supersedesMissing } : {}),
    ...(!sanitizedError && uniquePersistedIds.length === 0 ? { skipReason: 'no_records' as const } : {}),
    ...(sanitizedError ? { error: sanitizedError } : {})
  }

  new SqliteExtractionRunStore({
    namespace,
    dbPool,
    clock
  }).saveRun(runRecord, {
    provider: effectiveProvider,
    project: session.project
  })

  try {
    const db = dbPool.getDb(namespace)
    recordExtractionInSessionHistory(db, {
      sessionId,
      provider: effectiveProvider,
      project: session.project,
      cwd: session.cwd,
      extractedCountDelta: uniquePersistedIds.length,
      timestamp: runRecord.timestamp,
      succeeded: !runFailure,
      firstPrompt
    })
    upsertDailyStatsSnapshot(db, runRecord.timestamp)
  } catch {
    // Non-fatal analytics rollup failure
  }

  if ((ingestResult ? ingestResult.inserted + ingestResult.updated : 0) > 0) {
    onNamespaceDirty?.(namespace)
  }

  if (runFailure && !isRefusal) {
    return {
      ok: false,
      failed: true,
      ...(sanitizedError ? { errorKind: sanitizedError.kind } : {}),
      backoff
    }
  }
  return {
    ok: true,
    ...retrieval,
    ...(isRefusal ? { refused: true, errorKind: sanitizedError.kind } : {}),
    ...(windowEndIdx < snapshotEventsLength ? { hasMore: true } : {})
  }
}
