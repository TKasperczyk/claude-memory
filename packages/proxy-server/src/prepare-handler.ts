import {
  formatRecordSnippet,
  isPlainObject,
  isStandaloneVardePeerMessage,
  redactSecrets,
  stripStandaloneWrappersForView,
  type Clock,
  type EmbeddingClient,
  type LlmTransport,
  type MemoryRecord,
  type RetrievalTelemetry,
  type ScoredRecord
} from '@claude-memory/core'
import type { NamespaceDbPool } from './db.js'
import { CompositeRetrievalStore } from './composite-store.js'
import type { TeamKnowledgeStore } from './team-store.js'
import { runFailedBashLookup } from './failure-lookup.js'
import { BodyTooLargeError, errorJson, readUtf8WithLimit } from './http-utils.js'
import { recordCommittedRetrievalEvents, runPromptRetrieval } from './retrieval-service.js'
import type { SessionObserver } from './session-observer.js'
import {
  formatFailureTriggerPreview,
  formatReadableMemory,
  recordSessionInjectionEvent,
  truncateAtWord,
  type RecordSessionInjectionMatchInput
} from './sqlite-analytics.js'
import {
  normalizeNoticeUserId,
  peekPendingHelpfulNotice,
  type PendingHelpfulNotice
} from './sqlite-helpful-notices.js'
import {
  SqliteSessionObserverStore,
  createNamespaceAdapters,
  type PersistedNamespaceSettings
} from './store-adapter.js'
import type { PrepareContext, PrepareResult, SessionInjectionStore } from './turn-injector.js'
import type { VectorIndexCache } from './vector-index.js'
import { DEFAULT_WIRE_PATHS, isWireProvider, type PrepareMode, type WireProvider } from './wire-types.js'
import {
  ALL_COMPACTION_HEADER_NAMES,
  extractCompactObserveSnapshot,
  normalizeHeaders
} from './wire-utils.js'

export const PREPARE_MAX_BODY_BYTES = 32 * 1024 * 1024

const NOOP_PREPARE_RESULT: PrepareResult = Object.freeze({
  modified: false,
  injectedCount: 0,
  injectedIds: [],
  kind: 'noop'
})

export interface HandlePrepareRouteContext {
  req: Request
  namespace: string
  /** Authenticated proxy user ID (`X-Memory-User-Id`). */
  userId?: string
  /** Pre-resolved call-time OpenRouter API key supplied by the dispatcher. */
  openRouterApiKey?: string
  /** User-owned personal OpenRouter API key (if any) for compaction flush. */
  userOpenRouterApiKey?: string
  /** Explicit presence signal for user personal OpenRouter key (`false` evicts). */
  hasOpenRouterKey?: boolean
  dbPool: NamespaceDbPool
  vectorCache: VectorIndexCache
  baseEmbedder: EmbeddingClient
  teamStore?: TeamKnowledgeStore
  llm?: LlmTransport
  injectionStore: SessionInjectionStore
  observer: SessionObserver
  clock: Clock
}

export function normalizeHeaderRecord(
  rawHeaders: unknown,
  outerHeaders: Headers
): Record<string, string> {
  const out = isPlainObject(rawHeaders)
    ? normalizeHeaders(rawHeaders as Record<string, string>)
    : {}
  for (const h of ALL_COMPACTION_HEADER_NAMES) {
    if (out[h] === undefined) {
      const outerVal = outerHeaders.get(h)
      if (outerVal !== null) {
        out[h] = outerVal
      }
    }
  }
  return out
}

export function resolveWireProvider(
  bodyProvider: unknown,
  headerProvider: string | null
): WireProvider | null {
  const candidate =
    typeof bodyProvider === 'string' ? bodyProvider.trim() : headerProvider?.trim()
  return isWireProvider(candidate) ? candidate : null
}

function parsePrepareModeHeader(raw: string | null): PrepareMode | null {
  if (raw === null) return 'full'
  const trimmed = raw.trim().toLowerCase()
  if (trimmed.length === 0) return 'full'
  if (trimmed === 'full' || trimmed === 'replay_only' || trimmed === 'compaction') {
    return trimmed
  }
  return null
}

function parsePositiveIntHeader(raw: string | null): number | undefined {
  if (raw === null) return undefined
  const trimmed = raw.trim()
  if (!trimmed) return undefined
  const parsed = Number(trimmed)
  if (!Number.isFinite(parsed) || parsed <= 0) return undefined
  return Math.trunc(parsed)
}

function parseNonNegativeIntHeader(raw: string | null): number | undefined {
  if (raw === null) return undefined
  const trimmed = raw.trim()
  if (!trimmed) return undefined
  const parsed = Number(trimmed)
  if (!Number.isFinite(parsed)) return undefined
  if (parsed <= 0) return 0
  return Math.trunc(parsed)
}

function formatRawPrepareResponse(
  result: PrepareResult,
  snapshotId?: string,
  pendingNotice?: PendingHelpfulNotice | null
): Response {
  const hasModifiedBody = result.modified && typeof result.body === 'string'
  const rawHeaders: Record<string, string> = {
    'Cache-Control': 'no-store',
    'X-Memory-Wire-Format': 'raw',
    'X-Memory-Modified': hasModifiedBody ? '1' : '0',
    'X-Memory-Kind': result.kind,
    'X-Memory-Injected-Count': String(result.injectedCount),
    'X-Memory-Injected-Ids': JSON.stringify(result.injectedIds)
  }
  if (snapshotId) {
    rawHeaders['X-Memory-Snapshot-Id'] = snapshotId
  }
  if (pendingNotice) {
    rawHeaders['X-Memory-Helpful-Notice-Id'] = String(pendingNotice.id)
    rawHeaders['X-Memory-Helpful-Notice-Text'] = Buffer.from(pendingNotice.summary, 'utf8').toString('base64url')
  }
  if (!hasModifiedBody) {
    return new Response(null, { status: 204, headers: rawHeaders })
  }
  return new Response(result.body, {
    status: 200,
    headers: {
      ...rawHeaders,
      'content-type': 'application/json'
    }
  })
}

function resolveEffectiveProjectContext(params: {
  namespace: string
  provider: WireProvider
  sessionId: string
  cwd: string | undefined
  projectSlug: string | undefined
  portableProject: { scope: 'project' | 'environment'; project: string }
  dbPool: NamespaceDbPool
  clock: Clock
}): {
  effectiveCwd: string | undefined
  effectiveProject: string | undefined
  onlySharedScopes: boolean
} {
  let effectiveCwd = params.cwd
  let effectiveProject = params.portableProject.project || undefined
  let onlySharedScopes = params.portableProject.scope === 'environment'

  if (!effectiveProject && !effectiveCwd && (params.sessionId || params.projectSlug)) {
    const sessionObserver = new SqliteSessionObserverStore({
      namespace: params.namespace,
      dbPool: params.dbPool,
      clock: params.clock
    })
    if (params.sessionId) {
      const sessionMeta = sessionObserver.getActiveSessionProject(
        params.sessionId,
        params.provider
      )
      if (sessionMeta?.project) {
        effectiveProject = sessionMeta.project
        onlySharedScopes = false
      }
      if (!effectiveCwd && sessionMeta?.cwd) {
        effectiveCwd = sessionMeta.cwd
      }
    }
    if (!effectiveProject && params.projectSlug) {
      const verifiedProject = sessionObserver.resolveVerifiedProjectBySlug(params.projectSlug)
      if (verifiedProject) {
        effectiveProject = verifiedProject
        onlySharedScopes = false
      }
    }
  }

  return { effectiveCwd, effectiveProject, onlySharedScopes }
}

function commitFreshInjection(params: {
  ctx: PrepareContext
  kind: 'prompt' | 'failure'
  injectedText: string
  memoryIds: string[]
  records: MemoryRecord[]
  scoredResults?: ScoredRecord[]
  settings?: PersistedNamespaceSettings
  expectedRetrievalStateVersion?: number
  promptText?: string
  effectiveProject?: string
  effectiveCwd?: string
  pipeline?: string
  triggerPreview?: string
  telemetry?: RetrievalTelemetry
  durationMs?: number
  namespace: string
  userId?: string
  dbPool: NamespaceDbPool
  vectorCache: VectorIndexCache
  injectionStore: SessionInjectionStore
  clock: Clock
  signal: AbortSignal
}): PrepareResult {
  const {
    ctx,
    kind,
    injectedText,
    memoryIds,
    records,
    scoredResults,
    settings,
    expectedRetrievalStateVersion,
    promptText,
    effectiveProject,
    effectiveCwd,
    pipeline,
    triggerPreview,
    telemetry,
    durationMs,
    namespace,
    userId,
    dbPool,
    vectorCache,
    injectionStore,
    clock,
    signal
  } = params

  const scoredById = new Map<string, ScoredRecord>()
  if (scoredResults) {
    for (const item of scoredResults) {
      if (item?.record?.id && !scoredById.has(item.record.id)) {
        scoredById.set(item.record.id, item)
      }
    }
  }

  const enrichedMatches = records.map(r => {
    const scored = scoredById.get(r.id)
    const rawSnippet = formatRecordSnippet(r) ?? r.id
    const readableSummary = formatReadableMemory(r).summary
    const keywordMatch = kind === 'failure' ? true : scored?.keywordMatch
    const similarity = scored && Number.isFinite(scored.similarity) ? scored.similarity : undefined
    const score = scored && Number.isFinite(scored.score) ? scored.score : undefined
    return {
      id: r.id,
      type: r.type,
      rawSnippet,
      matchSnippet: truncateAtWord(readableSummary, 160) || r.id,
      verdictSnippet: truncateAtWord(readableSummary, 240) || r.id,
      similarity,
      score,
      keywordMatch
    }
  })

  const injectedMemories = enrichedMatches.map(m => ({
    id: m.id,
    type: m.type,
    snippet: m.rawSnippet,
    injectedAt: ctx.nowMs,
    ...(promptText !== undefined ? { prompt: promptText } : {}),
    ...(m.similarity !== undefined ? { similarity: m.similarity } : {}),
    ...(typeof m.keywordMatch === 'boolean' ? { keywordMatch: m.keywordMatch } : {}),
    ...(m.score !== undefined ? { score: m.score } : {})
  }))

  const suppression = settings
    ? {
        enabled: settings.settings.enableTopicSuppression,
        windowSize: settings.settings.recentlyInjectedWindow,
        ...(expectedRetrievalStateVersion !== undefined
          ? { expectedRetrievalStateVersion }
          : {})
      }
    : undefined

  const db = dbPool.getDb(namespace)
  const commitRes = injectionStore.commitInjection({
    db,
    ctx,
    ...(userId ? { userId } : {}),
    injectedText,
    memoryIds,
    kind,
    ...(injectedMemories.length > 0 ? { injectedMemories } : {}),
    ...(suppression ? { suppression } : {}),
    signal
  })

  const freshlyInjected = commitRes.kind === kind && commitRes.injectedCount > 0 && !signal.aborted
  if (freshlyInjected) {
    try {
      const matchInputs: RecordSessionInjectionMatchInput[] = enrichedMatches.map(m => ({
        id: m.id,
        type: m.type,
        snippet: m.matchSnippet,
        verdictSnippet: m.verdictSnippet,
        ...(m.similarity !== undefined ? { similarity: m.similarity } : {}),
        keywordMatch: Boolean(m.keywordMatch),
        ...(m.score !== undefined ? { score: m.score } : {})
      }))

      recordSessionInjectionEvent(db, {
        sessionId: ctx.sessionId,
        provider: ctx.provider,
        compactionEpoch: ctx.compactionEpoch,
        project: effectiveProject ?? (ctx.portableProject.project || null),
        cwd: effectiveCwd ?? ctx.cwd ?? null,
        kind,
        status: 'injected',
        pipeline: pipeline ?? telemetry?.pipeline ?? (kind === 'failure' ? 'failure-bm25' : 'stage2-rerank'),
        triggerPreview: triggerPreview ?? promptText ?? '',
        ...(kind === 'prompt' && promptText !== undefined
          ? { firstPromptCandidate: promptText }
          : {}),
        ...(kind === 'failure'
          ? { stage1Candidates: records.length, bm25Hits: records.length }
          : {}),
        telemetry,
        injectedCount: commitRes.injectedCount,
        contextChars: injectedText.length,
        totalMs: durationMs ?? 0,
        matches: matchInputs,
        nowMs: clock.now()
      })
    } catch {
      // Non-fatal analytics writeback failure
    }
  }

  if (kind === 'prompt' && freshlyInjected) {
    try {
      recordCommittedRetrievalEvents({
        namespace,
        dbPool,
        vectorCache,
        records,
        clock
      })
    } catch {
      // Non-fatal co-injection event writeback failure
    }
  }

  return commitRes
}

export async function handlePrepareRoute(
  routeCtx: HandlePrepareRouteContext
): Promise<Response> {
  const {
    req,
    namespace,
    userId,
    openRouterApiKey,
    userOpenRouterApiKey,
    hasOpenRouterKey,
    dbPool,
    vectorCache,
    baseEmbedder,
    teamStore,
    llm,
    injectionStore,
    observer,
    clock
  } = routeCtx

  if (req.method !== 'POST') {
    return errorJson(405, 'Method not allowed', { Allow: 'POST' })
  }
  const promptArrivalMs = clock.now()

  if (req.headers.get('x-memory-wire-format')?.trim().toLowerCase() !== 'raw') {
    return errorJson(400, 'X-Memory-Wire-Format: raw is required')
  }

  const provider = resolveWireProvider(undefined, req.headers.get('x-memory-provider'))
  if (!provider) {
    return errorJson(400, 'Invalid or missing X-Memory-Provider')
  }

  const mode = parsePrepareModeHeader(req.headers.get('x-memory-mode'))
  if (!mode) {
    return errorJson(400, 'Invalid X-Memory-Mode')
  }

  const rawPathHeader = req.headers.get('x-memory-path')?.trim()
  const reqPath = rawPathHeader || DEFAULT_WIRE_PATHS[provider]

  let parsedWireHeaders: unknown
  const rawWireHeadersHeader = req.headers.get('x-memory-headers')
  if (rawWireHeadersHeader !== null && rawWireHeadersHeader.trim().length > 0) {
    try {
      parsedWireHeaders = JSON.parse(rawWireHeadersHeader)
    } catch {
      return errorJson(400, 'Invalid X-Memory-Headers JSON')
    }
    if (!isPlainObject(parsedWireHeaders)) {
      return errorJson(400, 'X-Memory-Headers must be a JSON object')
    }
  }
  const headers = normalizeHeaderRecord(parsedWireHeaders, req.headers)

  const headerSessionId = req.headers.get('x-memory-session-id')?.trim()
  const sessionId = headerSessionId && headerSessionId.length > 0 ? headerSessionId : undefined

  const requestStartMs = parsePositiveIntHeader(req.headers.get('x-memory-request-start-ms'))
  const retrievalBudgetMs = parseNonNegativeIntHeader(
    req.headers.get('x-memory-retrieval-budget-ms')
  )

  let rawBody: string
  try {
    rawBody = await readUtf8WithLimit(req, PREPARE_MAX_BODY_BYTES)
  } catch (error) {
    if (error instanceof BodyTooLargeError) {
      return errorJson(413, error.message)
    }
    return errorJson(400, 'Failed to read request body')
  }

  if (req.signal.aborted) {
    return formatRawPrepareResponse(NOOP_PREPARE_RESULT)
  }

  const ctx = await injectionStore.prepareTurn({
    db: dbPool.getDb(namespace),
    provider,
    path: reqPath,
    headers,
    sessionId,
    rawBody,
    mode
  })

  if (ctx.compactionEvent) {
    const compactionSessionId = ctx.compactionEvent.sessionId
    void observer
      .flushSession(namespace, compactionSessionId, 'compaction', {
        ...(userOpenRouterApiKey ? { openRouterApiKey: userOpenRouterApiKey } : {}),
        ...(hasOpenRouterKey === false ? { hasOpenRouterKey: false } : {}),
        ...(userId ? { userId } : {}),
        provider: ctx.compactionEvent.provider,
        sourceCompactionEpoch: ctx.compactionEvent.previousEpoch
      })
      .catch(error => {
        console.error(
          `[proxy-server:prepare] Compaction flush failed for ${namespace}/${compactionSessionId}: ${redactSecrets(error instanceof Error ? error.message : String(error))}`
        )
      })
  }

  const isHeadCompaction =
    provider === 'anthropic'
    && mode === 'full'
    && ctx.mode === 'compaction'
    && ctx.wire?.compactionKind === 'head'
  const compactionAckSnapshot =
    ctx.mode === 'compaction'
    && !isHeadCompaction
    && (provider === 'google' || (provider === 'anthropic' && mode === 'full'))
  const skipObserveSnapshot =
    isHeadCompaction
    || (mode === 'full' && ctx.mode === 'replay_only' && ctx.wire?.skipObserve === true)
  let snapshotId: string | undefined
  if (
    ((mode === 'full' && ctx.mode === 'full') || compactionAckSnapshot || skipObserveSnapshot)
    && !ctx.invalidJson
    && ctx.wire
  ) {
    const metadataOnly = compactionAckSnapshot || skipObserveSnapshot
    const snapshot = extractCompactObserveSnapshot(
      ctx.wire,
      metadataOnly ? null : ctx.parsedBody,
      reqPath
    )
    if (snapshot) {
      if (compactionAckSnapshot) snapshot.compactionEpoch = ctx.compactionEpoch
      if (skipObserveSnapshot) snapshot.skipObserve = true
      const cachedId = observer.putPreparedSnapshot(namespace, snapshot)
      if (cachedId) {
        snapshotId = cachedId
      }
    }
  }

  if (ctx.invalidJson || req.signal.aborted) {
    return formatRawPrepareResponse(NOOP_PREPARE_RESULT, snapshotId)
  }

  const canPeekNotice =
    mode === 'full'
    && ctx.mode === 'full'
    && ctx.eligible
    && ctx.kind !== 'compaction'
    && ctx.wire?.skipObserve !== true
  const noticeUserId = normalizeNoticeUserId(userId)
  const respond = (result: PrepareResult): Response => {
    let pendingNotice: PendingHelpfulNotice | null = null
    if (canPeekNotice && noticeUserId && !req.signal.aborted) {
      const noticeScope = { userId: noticeUserId, sessionId: ctx.sessionId, provider: ctx.provider }
      try {
        pendingNotice = peekPendingHelpfulNotice(dbPool.getDb(namespace), noticeScope, clock.now())
      } catch {
        // Notice lookup is best-effort.
      }

      const incomingPromptText = ctx.prompt?.viewText?.trim()
      if (ctx.kind === 'prompt' && ctx.prompt && incomingPromptText
        && !(ctx.prompt.isPeerMessage ?? isStandaloneVardePeerMessage(ctx.prompt.cleanText))) {
        void observer.scheduleHelpfulRating({ ...noticeScope, namespace, incomingPromptText, promptArrivalMs })
      }
    }
    return formatRawPrepareResponse(result, snapshotId, pendingNotice)
  }

  const respondNoopOrReplay = (): Response =>
    respond(
      injectionStore.recordNoopOrReplay({
        db: dbPool.getDb(namespace),
        ctx
      })
    )

  if (
    !ctx.eligible
    || ctx.kind === 'noop'
    || ctx.kind === 'compaction'
    || ctx.kind === 'replay'
  ) {
    return respondNoopOrReplay()
  }

  if (ctx.kind === 'failure' && ctx.failure) {
    const adapters = createNamespaceAdapters({
      namespace,
      dbPool,
      vectorCache,
      provider,
      embeddingDim: baseEmbedder.dimensions,
      clock
    })

    const { effectiveCwd, effectiveProject } = resolveEffectiveProjectContext({
      namespace,
      provider,
      sessionId: ctx.sessionId,
      cwd: ctx.cwd,
      projectSlug: ctx.wire?.projectSlug,
      portableProject: ctx.portableProject,
      dbPool,
      clock
    })

    const failRes = await runFailedBashLookup({
      store: teamStore ? new CompositeRetrievalStore(adapters.store, teamStore.store) : adapters.store,
      settingsStore: adapters.settingsStore,
      toolName: ctx.failure.toolName,
      command: ctx.failure.command,
      errorText: ctx.failure.errorText,
      cwd: effectiveCwd,
      project: effectiveProject,
      sessionId: ctx.sessionId,
      provider,
      sessionStore: adapters.sessionStore,
      alreadyInjectedIds: ctx.epochInjectedIds,
      signal: req.signal,
      ...(requestStartMs !== undefined ? { requestStartMs } : {}),
      ...(retrievalBudgetMs !== undefined ? { retrievalBudgetMs } : {}),
      clock
    })

    if (req.signal.aborted) {
      return respond(NOOP_PREPARE_RESULT)
    }

    const failureTriggerPreview = formatFailureTriggerPreview(
      ctx.failure.toolName,
      ctx.failure.command,
      ctx.failure.errorText
    )

    if (!failRes.aborted && failRes.context && failRes.matchedIds.length > 0) {
      return respond(commitFreshInjection({
        ctx,
        kind: 'failure',
        injectedText: failRes.context,
        memoryIds: failRes.matchedIds,
        records: failRes.records,
        settings: failRes.settings,
        effectiveProject,
        effectiveCwd,
        pipeline: 'failure-bm25',
        triggerPreview: failureTriggerPreview,
        durationMs: failRes.durationMs,
        namespace,
        ...(userId ? { userId } : {}),
        dbPool,
        vectorCache,
        injectionStore,
        clock,
        signal: req.signal
      }))
    }

    if (!failRes.aborted && failRes.settings?.autoInject !== false) {
      try {
        recordSessionInjectionEvent(dbPool.getDb(namespace), {
          sessionId: ctx.sessionId,
          provider,
          compactionEpoch: ctx.compactionEpoch,
          project: effectiveProject ?? (ctx.portableProject.project || null),
          cwd: effectiveCwd ?? ctx.cwd ?? null,
          kind: 'failure',
          status: 'no_matches',
          pipeline: 'failure-bm25',
          triggerPreview: failureTriggerPreview,
          injectedCount: 0,
          contextChars: 0,
          totalMs: failRes.durationMs,
          matches: [],
          nowMs: clock.now()
        })
      } catch {
        // Non-fatal analytics writeback failure
      }
    }

    // Bug #1 replay-first guarantee: even on budget exhaustion or empty failure lookup,
    // preserve and return any already-replayed historical anchors while the socket is open.
    return respondNoopOrReplay()
  }

  if (ctx.kind === 'prompt' && ctx.prompt) {
    const { effectiveCwd, effectiveProject, onlySharedScopes } =
      resolveEffectiveProjectContext({
        namespace,
        provider,
        sessionId: ctx.sessionId,
        cwd: ctx.cwd,
        projectSlug: ctx.wire?.projectSlug,
        portableProject: ctx.portableProject,
        dbPool,
        clock
      })

    // Skip fresh prompt retrieval and prompt-eval analytics on standalone Varde peer
    // messages and pure wrapper/skill-expansion turns whose derived view is empty,
    // while still replaying any existing historical anchors.
    const isPeerMessage = ctx.prompt.isPeerMessage ?? isStandaloneVardePeerMessage(ctx.prompt.cleanText)
    const retrievalPrompt = ctx.prompt.viewText ?? stripStandaloneWrappersForView(ctx.prompt.cleanText)
    if (isPeerMessage || retrievalPrompt.trim().length === 0) {
      return respondNoopOrReplay()
    }

    const retrievalTurns = ctx.prompt.turns

    const ret = await runPromptRetrieval({
      teamStore,
      namespace,
      dbPool,
      vectorCache,
      baseEmbedder,
      openRouterApiKey,
      llm,
      sessionId: ctx.sessionId,
      compactionEpoch: ctx.compactionEpoch,
      provider,
      prompt: retrievalPrompt,
      turns: retrievalTurns,
      cwd: effectiveCwd,
      project: effectiveProject,
      onlySharedScopes,
      signal: req.signal,
      ...(requestStartMs !== undefined ? { requestStartMs } : {}),
      ...(retrievalBudgetMs !== undefined ? { retrievalBudgetMs } : {}),
      clock
    })

    if (req.signal.aborted) {
      return respond(NOOP_PREPARE_RESULT)
    }

    if (ret.status === 'injected' && ret.context && ret.injectedIds.length > 0) {
      return respond(commitFreshInjection({
        ctx,
        kind: 'prompt',
        injectedText: ret.context,
        memoryIds: ret.injectedIds,
        records: ret.injectedRecords,
        scoredResults: ret.results,
        settings: ret.settings,
        expectedRetrievalStateVersion: ret.suppressionWritebackVersion,
        promptText: retrievalPrompt,
        effectiveProject,
        effectiveCwd,
        pipeline: ret.pipeline ?? ret.telemetry?.pipeline,
        triggerPreview: retrievalPrompt,
        telemetry: ret.telemetry,
        durationMs: ret.durationMs,
        namespace,
        ...(userId ? { userId } : {}),
        dbPool,
        vectorCache,
        injectionStore,
        clock,
        signal: req.signal
      }))
    }

    if (ret.status !== 'disabled' && ret.status !== 'aborted') {
      try {
        recordSessionInjectionEvent(dbPool.getDb(namespace), {
          sessionId: ctx.sessionId,
          provider,
          compactionEpoch: ctx.compactionEpoch,
          project: effectiveProject ?? (ctx.portableProject.project || null),
          cwd: effectiveCwd ?? ctx.cwd ?? null,
          kind: 'prompt',
          status: ret.status,
          pipeline: ret.pipeline ?? ret.telemetry?.pipeline ?? 'short-circuit',
          triggerPreview: retrievalPrompt,
          firstPromptCandidate: retrievalPrompt,
          abstainReason: ret.abstainReason ?? ret.telemetry?.abstainReason ?? null,
          telemetry: ret.telemetry,
          injectedCount: 0,
          contextChars: 0,
          totalMs: ret.durationMs,
          matches: [],
          nowMs: clock.now()
        })
      } catch {
        // Non-fatal analytics writeback failure
      }
    }

    // Bug #1 replay-first guarantee: even if arrival retrieval budget expired (`status: 'aborted'`),
    // preserve and return any replayed historical anchors while the socket is open.
    return respondNoopOrReplay()
  }

  return respondNoopOrReplay()
}
