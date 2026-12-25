import { CompositeRetrievalStore } from './composite-store.js'
import type { TeamKnowledgeStore } from './team-store.js'
import {
  SERVER_CONTEXT_PREAMBLE,
  extractRepoProjectCandidates,
  extractSignalsFromPrompt,
  formatPortableProjectLabel,
  isTrivialPrompt,
  normalizePortableProject,
  retrieveContextCore,
  systemClock,
  type Clock,
  type CoreRetrievalDeps,
  type EmbeddingClient,
  type EmbeddingVector,
  type InjectionStatus,
  type LlmTransport,
  type MemoryRecord,
  type MemoryRetrievalStore,
  type RerankCaptureData,
  type RetrievalSettings,
  type RetrievalTelemetry,
  type ScoredRecord,
  type SessionSuppressionStore,
  type TokenUsageRecorder,
  type TranscriptContextTurn
} from '@claude-memory/core'
import { validateNamespace, type NamespaceDbPool } from './db.js'
import { redactSecretsInText, sanitizeClientErrorMessage } from './http-utils.js'
import {
  SqliteRerankCaptureStore,
  SqliteRetrievalTelemetryStore,
  createNamespaceAdapters,
  type PersistedNamespaceSettings
} from './store-adapter.js'
import type { VectorIndexCache } from './vector-index.js'
import type { WireProvider } from './wire-types.js'
import { resolveArrivalDeadlineMs } from './wire-utils.js'

export { SERVER_CONTEXT_PREAMBLE }

export const INTERACTIVE_EMBED_MAX_MS = 1_900
export const INTERACTIVE_EMBED_RESERVE_MS = 200
export const INTERACTIVE_STAGE2_FINISH_RESERVE_MS = 100
export const INTERACTIVE_RERANK_MIN_CALL_MS = 1_200
export const INTERACTIVE_RERANK_MAX_CALL_MS = 2_200

const EMBED_RESERVE_MS = INTERACTIVE_EMBED_RESERVE_MS
const MAX_REASON_CHARS = 200

function sanitizeRerankCapturePayload(
  capture: RerankCaptureData,
  secrets: Array<string | undefined>
): RerankCaptureData {
  let redacted = Boolean(capture.redacted)
  const clean = (value: string): string => {
    const res = redactSecretsInText(value, secrets)
    if (res.redacted) redacted = true
    return res.text
  }
  const cleanOptional = (value: string | undefined, maxChars?: number): string | undefined => {
    if (!value) return undefined
    const cleaned = clean(value)
    return maxChars !== undefined ? cleaned.slice(0, maxChars) : cleaned
  }
  const cleanBriefCheck = cleanOptional(capture.briefCheck, MAX_REASON_CHARS)
  const cleanAbstainReason = cleanOptional(capture.abstainReason, MAX_REASON_CHARS)
  const cleanProject = cleanOptional(capture.project)
  const cleanProjectLabel = cleanOptional(capture.projectLabel)
  return {
    ...capture,
    prompt: clean(capture.prompt),
    ...(cleanProject ? { project: cleanProject } : {}),
    ...(cleanProjectLabel ? { projectLabel: cleanProjectLabel } : {}),
    turns: capture.turns.map(turn => ({
      user: clean(turn.user),
      ...(turn.assistant ? { assistant: clean(turn.assistant) } : {})
    })),
    candidates: capture.candidates.map(candidate => ({
      ...candidate,
      provenance: clean(candidate.provenance),
      summary: clean(candidate.summary)
    })),
    ...(cleanBriefCheck ? { briefCheck: cleanBriefCheck } : {}),
    ...(cleanAbstainReason ? { abstainReason: cleanAbstainReason } : {}),
    ...(redacted ? { redacted: true } : {})
  }
}

function wireProviderToHarnessLabel(provider?: WireProvider): string | undefined {
  if (provider === 'anthropic') return 'Claude Code'
  if (provider === 'google') return 'Antigravity'
  if (provider === 'openai') return 'Codex'
  return undefined
}

export function createScopedEmbedder(
  baseEmbedder: EmbeddingClient,
  openRouterApiKey?: string,
  options?: { deadlineMs?: number; clock?: Clock }
): EmbeddingClient {
  const boundApiKey = openRouterApiKey?.trim() || undefined
  const deadlineMs = options?.deadlineMs
  const clock = options?.clock ?? systemClock

  return {
    dimensions: baseEmbedder.dimensions,
    embed(
      texts: string[],
      callOptions?: { apiKey?: string; signal?: AbortSignal; timeoutMs?: number }
    ): Promise<EmbeddingVector[]> {
      const effectiveKey = callOptions?.apiKey?.trim() || boundApiKey
      let effectiveTimeoutMs = callOptions?.timeoutMs
      if (deadlineMs !== undefined) {
        const rawRemaining = deadlineMs - clock.now()
        if (rawRemaining <= 0) {
          return Promise.reject(new Error('Retrieval deadline exceeded'))
        }
        const remainingMs = Math.min(rawRemaining, Math.max(50, rawRemaining - EMBED_RESERVE_MS))
        effectiveTimeoutMs =
          effectiveTimeoutMs !== undefined
            ? Math.min(effectiveTimeoutMs, remainingMs)
            : remainingMs
      }

      if (!effectiveKey && effectiveTimeoutMs === callOptions?.timeoutMs) {
        return baseEmbedder.embed(texts, callOptions)
      }
      return baseEmbedder.embed(texts, {
        ...(callOptions ?? {}),
        ...(effectiveKey ? { apiKey: effectiveKey } : {}),
        ...(effectiveTimeoutMs !== undefined ? { timeoutMs: effectiveTimeoutMs } : {})
      })
    }
  }
}

export interface RunPromptRetrievalParams {
  teamStore?: TeamKnowledgeStore
  namespace: string
  dbPool: NamespaceDbPool
  vectorCache: VectorIndexCache
  baseEmbedder: EmbeddingClient
  openRouterApiKey?: string
  llm?: LlmTransport
  sessionId: string
  /** Current compaction epoch; uncompacted turns (epoch 0) exclude self-session extractions. */
  compactionEpoch?: number
  provider?: WireProvider
  prompt: string
  turns: TranscriptContextTurn[]
  cwd?: string
  project?: string
  onlySharedScopes?: boolean
  signal?: AbortSignal
  /** Proxy arrival timestamp in epoch ms (`X-Memory-Request-Start-Ms`). */
  requestStartMs?: number
  /** Retrieval budget in ms measured from `requestStartMs` (`X-Memory-Retrieval-Budget-Ms`). */
  retrievalBudgetMs?: number
  clock?: Clock
}

export interface RunPromptRetrievalResult {
  context: string
  injectedIds: string[]
  injectedRecords: MemoryRecord[]
  results?: ScoredRecord[]
  status: InjectionStatus | 'disabled' | 'aborted'
  pipeline?: string
  abstainReason?: string
  settings?: PersistedNamespaceSettings
  suppressionWritebackVersion?: number
  telemetry?: RetrievalTelemetry
  durationMs: number
}

export interface RecordCommittedRetrievalEventsParams {
  namespace: string
  dbPool: NamespaceDbPool
  vectorCache: VectorIndexCache
  records: MemoryRecord[]
  clock?: Clock
}

/**
 * Persist retrieval co-injection events strictly AFTER `commitInjection` succeeds
 * on the request body (never before commit or on aborted requests).
 */
export function recordCommittedRetrievalEvents(
  params: RecordCommittedRetrievalEventsParams
): void {
  if (params.records.length === 0) return
  const clock = params.clock ?? systemClock
  const namespace = validateNamespace(params.namespace)
  const adapters = createNamespaceAdapters({
    namespace,
    dbPool: params.dbPool,
    vectorCache: params.vectorCache,
    clock
  })
  const now = clock.now()
  const groupId = crypto.randomUUID()
  const injectedIds = params.records.map(r => r.id)
  adapters.retrievalEvents.recordEvents(
    params.records.map(record => ({
      id: record.id,
      type: record.type,
      timestamp: now,
      groupId,
      coInjectedIds: injectedIds
    }))
  )
}

export interface CapSettingsForDeadlineOptions {
  rerankReserveMs?: number
  minRerankBudgetMs?: number
}

export function capSettingsForDeadline(
  settings: RetrievalSettings,
  effectiveDeadlineMs: number | undefined,
  nowMs: number,
  options?: CapSettingsForDeadlineOptions
): RetrievalSettings {
  if (effectiveDeadlineMs === undefined) return settings
  const remainingMs = Math.max(1, effectiveDeadlineMs - nowMs)
  const cappedPrePrompt = Math.min(settings.prePromptTimeoutMs, remainingMs)
  let rerankBudget: number
  if (options?.rerankReserveMs !== undefined || options?.minRerankBudgetMs !== undefined) {
    const reserve = Math.max(0, options.rerankReserveMs ?? 300)
    const minBudget = Math.max(1, options.minRerankBudgetMs ?? 1)
    rerankBudget = Math.max(minBudget, remainingMs - reserve)
  } else {
    rerankBudget =
      remainingMs > INTERACTIVE_STAGE2_FINISH_RESERVE_MS + 50
        ? remainingMs - INTERACTIVE_STAGE2_FINISH_RESERVE_MS
        : Math.max(1, Math.floor(remainingMs * 0.5))
  }
  const cappedRerank = Math.min(settings.rerankTimeoutMs, rerankBudget)
  if (
    cappedPrePrompt === settings.prePromptTimeoutMs
    && cappedRerank === settings.rerankTimeoutMs
  ) {
    return settings
  }
  return {
    ...settings,
    prePromptTimeoutMs: cappedPrePrompt,
    rerankTimeoutMs: cappedRerank
  }
}

export interface BuildRetrievalCoreDepsParams {
  store: MemoryRetrievalStore
  embedder: EmbeddingClient
  llm?: LlmTransport
  clock: Clock
  /** Omit for read-only simulation so no suppression state is written. */
  sessionStore?: SessionSuppressionStore
  /** Omit for read-only simulation so no token usage events are persisted. */
  tokenUsage?: TokenUsageRecorder
}

export function buildRetrievalCoreDeps(params: BuildRetrievalCoreDepsParams): CoreRetrievalDeps {
  return {
    store: params.store,
    embedder: params.embedder,
    llm: params.llm,
    clock: params.clock,
    ...(params.sessionStore ? { sessionStore: params.sessionStore } : {}),
    ...(params.tokenUsage ? { tokenUsage: params.tokenUsage } : {}),
    contextPreamble: SERVER_CONTEXT_PREAMBLE,
    formatProjectLabel: formatPortableProjectLabel
  }
}

/**
 * Pure read/compute prompt retrieval service.
 *
 * Does NOT write topic suppression (`recently_injected_ids_json`) or `retrieval_events`
 * before the caller commits the mutation to the request body. Returns `settings`,
 * `suppressionWritebackVersion`, `injectedRecords`, and `injectedIds` so the caller
 * (`server.ts`) can persist post-commit effects atomically once `!signal?.aborted`
 * and `commitInjection` succeeds.
 */
export async function runPromptRetrieval(
  params: RunPromptRetrievalParams
): Promise<RunPromptRetrievalResult> {
  const clock = params.clock ?? systemClock
  const startedAt = clock.now()
  const namespace = validateNamespace(params.namespace)

  if (params.signal?.aborted) {
    return {
      context: '',
      injectedIds: [],
      injectedRecords: [],
      status: 'aborted',
      durationMs: Math.max(0, clock.now() - startedAt)
    }
  }

  const projectInput =
    params.project && params.project.trim().length > 0 ? params.project : params.cwd
  const normalized = normalizePortableProject(projectInput)
  let project = normalized.scope === 'project' && normalized.project ? normalized.project : undefined
  let linkedWorkspaces: string[] = []
  let onlySharedScopes = params.onlySharedScopes ?? (normalized.scope === 'environment')

  const telemetryStore = new SqliteRetrievalTelemetryStore({
    namespace,
    dbPool: params.dbPool
  })
  const rerankCaptureStore = new SqliteRerankCaptureStore({
    namespace,
    dbPool: params.dbPool
  })

  const recordTelemetrySafe = (
    status: InjectionStatus,
    extra: {
      pipeline?: string
      injectedIds?: string[]
      contextChars?: number
      abstainReason?: string
      errorSignalCount?: number
      commandSignalCount?: number
      telemetry?: RetrievalTelemetry
    } = {}
  ): number => {
    const totalMs = Math.max(0, clock.now() - startedAt)
    if (params.signal?.aborted) return totalMs
    const tel = extra.telemetry
    try {
      telemetryStore.record({
        timestamp: clock.now(),
        ...(params.sessionId ? { sessionId: params.sessionId } : {}),
        ...(tel?.project ?? project ? { project: tel?.project ?? project } : {}),
        pipeline: extra.pipeline ?? tel?.pipeline ?? 'short-circuit',
        status,
        injectedCount: extra.injectedIds?.length ?? 0,
        totalMs,
        payload: {
          timestamp: clock.now(),
          ...(params.sessionId ? { sessionId: params.sessionId } : {}),
          cwd: params.cwd ?? '',
          ...(tel?.project ?? project ? { project: tel?.project ?? project } : {}),
          status,
          pipeline: extra.pipeline ?? tel?.pipeline ?? 'short-circuit',
          promptLength: params.prompt.length,
          errorSignalCount: extra.errorSignalCount ?? 0,
          commandSignalCount: extra.commandSignalCount ?? 0,
          stage1CandidateCount: tel?.stage1CandidateCount ?? 0,
          bm25HitCount: tel?.bm25HitCount ?? 0,
          vectorHitCount: tel?.vectorHitCount ?? 0,
          suppressedCount: tel?.suppressedCount ?? 0,
          rerankerCalled: tel?.rerankerCalled ?? false,
          rerankerAbstained: tel?.rerankerAbstained ?? false,
          rerankerFallback: tel?.rerankerFallback ?? false,
          ...(extra.abstainReason ?? tel?.abstainReason
            ? { abstainReason: extra.abstainReason ?? tel?.abstainReason }
            : {}),
          ...(tel?.embedOutcome ? { embedOutcome: tel.embedOutcome } : {}),
          ...(tel?.rerankBudgetMs !== undefined ? { rerankBudgetMs: tel.rerankBudgetMs } : {}),
          ...(tel?.remainingBudgetMs !== undefined ? { remainingBudgetMs: tel.remainingBudgetMs } : {}),
          ...(tel?.rerankOutcome ? { rerankOutcome: tel.rerankOutcome } : {}),
          ...(tel?.servingToken ? { servingToken: tel.servingToken } : {}),
          injectedCount: extra.injectedIds?.length ?? 0,
          injectedIds: extra.injectedIds ?? [],
          contextChars: extra.contextChars ?? 0,
          timings: {
            totalMs,
            ...(tel?.stage1EmbedMs !== undefined ? { stage1EmbedMs: tel.stage1EmbedMs } : {}),
            ...(tel?.stage1SearchMs !== undefined ? { stage1SearchMs: tel.stage1SearchMs } : {}),
            ...(tel?.stage2RerankMs !== undefined ? { stage2RerankMs: tel.stage2RerankMs } : {})
          }
        }
      })
    } catch {
      // telemetry persistence must never fail retrieval
    }
    return totalMs
  }

  const deadline = resolveArrivalDeadlineMs(
    startedAt,
    params.requestStartMs,
    params.retrievalBudgetMs
  )
  if (deadline.exhausted) {
    const durationMs = recordTelemetrySafe('timeout', {
      pipeline: 'short-circuit',
      abstainReason: 'budget_exhausted'
    })
    return {
      context: '',
      injectedIds: [],
      injectedRecords: [],
      status: 'aborted',
      pipeline: 'short-circuit',
      abstainReason: 'budget_exhausted',
      durationMs
    }
  }
  const effectiveDeadlineMs = deadline.deadlineMs

  const scopedEmbedder = createScopedEmbedder(
    params.baseEmbedder,
    params.openRouterApiKey,
    effectiveDeadlineMs !== undefined ? { deadlineMs: effectiveDeadlineMs, clock } : undefined
  )
  const adapters = createNamespaceAdapters({
    namespace,
    dbPool: params.dbPool,
    vectorCache: params.vectorCache,
    embedder: scopedEmbedder,
    openRouterApiKey: params.openRouterApiKey,
    provider: params.provider,
    embeddingDim: params.baseEmbedder.dimensions,
    clock
  })

  const persisted = adapters.settingsStore.loadSettings()
  if (!persisted.autoInject) {
    return {
      context: '',
      injectedIds: [],
      injectedRecords: [],
      status: 'disabled',
      settings: persisted,
      durationMs: Math.max(0, clock.now() - startedAt)
    }
  }

  if (!params.prompt || !params.prompt.trim()) {
    const durationMs = recordTelemetrySafe('empty_prompt', {
      pipeline: 'short-circuit',
      abstainReason: 'empty_prompt'
    })
    return {
      context: '',
      injectedIds: [],
      injectedRecords: [],
      status: 'empty_prompt',
      pipeline: 'short-circuit',
      abstainReason: 'empty_prompt',
      settings: persisted,
      durationMs
    }
  }

  if (isTrivialPrompt(params.prompt)) {
    const durationMs = recordTelemetrySafe('trivial_prompt', {
      pipeline: 'short-circuit',
      abstainReason: 'trivial_prompt'
    })
    return {
      context: '',
      injectedIds: [],
      injectedRecords: [],
      status: 'trivial_prompt',
      pipeline: 'short-circuit',
      abstainReason: 'trivial_prompt',
      settings: persisted,
      durationMs
    }
  }

  const store = params.teamStore ? new CompositeRetrievalStore(adapters.store, params.teamStore.store) : adapters.store
  if (!store.hasActiveRecords()) {
    const durationMs = recordTelemetrySafe('no_matches', {
      pipeline: 'short-circuit',
      abstainReason: 'empty_store'
    })
    return {
      context: '',
      injectedIds: [],
      injectedRecords: [],
      status: 'no_matches',
      pipeline: 'short-circuit',
      abstainReason: 'empty_store',
      settings: persisted,
      durationMs
    }
  }

  const defaultPipeline = 'stage2-rerank'

  const nowBeforeSearch = clock.now()
  if (effectiveDeadlineMs !== undefined && nowBeforeSearch >= effectiveDeadlineMs) {
    const durationMs = recordTelemetrySafe('timeout', {
      pipeline: 'short-circuit',
      abstainReason: 'budget_exhausted'
    })
    return {
      context: '',
      injectedIds: [],
      injectedRecords: [],
      status: 'aborted',
      pipeline: 'short-circuit',
      abstainReason: 'budget_exhausted',
      settings: persisted,
      durationMs
    }
  }

  // No project and shared-only scopes means a catch-all cwd (e.g. `~`), whether the caller
  // derived `onlySharedScopes` itself (prepare-handler) or left it to the default. Scope to known
  // repos the prompt explicitly names so their project memories are reachable.
  if (!project && onlySharedScopes) {
    const mentioned = extractRepoProjectCandidates(params.prompt, {
      knownProjects: store.listActiveRepoProjects()
    })
    if (mentioned.length > 0) {
      project = mentioned[0]
      linkedWorkspaces = mentioned.slice(1)
      onlySharedScopes = false
    }
  }

  const effectiveSettings = capSettingsForDeadline(
    persisted.settings,
    effectiveDeadlineMs,
    nowBeforeSearch
  )
  const compactionEpoch = Math.max(0, Math.trunc(params.compactionEpoch ?? 0))
  const harness = wireProviderToHarnessLabel(params.provider)
  const signals = extractSignalsFromPrompt(params.prompt)
  let result
  try {
    result = await retrieveContextCore(
      {
        prompt: params.prompt,
        cwd: params.cwd ?? '',
        signals,
        settings: effectiveSettings,
        injectionConfig: {
          maxRecords: persisted.settings.maxRecords,
          maxTokens: persisted.settings.maxTokens
        },
        project,
        ancestorProjects: [],
        linkedWorkspaces,
        onlySharedScopes,
        sessionId: params.sessionId,
        ...(params.sessionId
          ? {
              excludeSourceSessionId: params.sessionId,
              ...(compactionEpoch > 0 ? { excludeSourceSessionMinEpoch: compactionEpoch } : {})
            }
          : {}),
        ...(harness ? { harness } : {}),
        turns: params.turns,
        ...(persisted.autoExtract ? { captureRerank: true } : {}),
        ...(params.signal ? { signal: params.signal } : {}),
        ...(effectiveDeadlineMs !== undefined
          ? {
              deadlineMs: effectiveDeadlineMs,
              stageBudgets: {
                embedMaxMs: INTERACTIVE_EMBED_MAX_MS,
                embedReserveMs: INTERACTIVE_EMBED_RESERVE_MS,
                rerankFinishReserveMs: INTERACTIVE_STAGE2_FINISH_RESERVE_MS,
                rerankMinCallMs: INTERACTIVE_RERANK_MIN_CALL_MS,
                rerankMaxCallMs: INTERACTIVE_RERANK_MAX_CALL_MS
              }
            }
          : {})
      },
      buildRetrievalCoreDeps({
        store,
        embedder: scopedEmbedder,
        llm: params.llm,
        clock,
        sessionStore: adapters.sessionStore,
        tokenUsage: adapters.tokenUsage
      })
    )
  } catch (error) {
    if (
      params.signal?.aborted
      || (effectiveDeadlineMs !== undefined && clock.now() >= effectiveDeadlineMs)
    ) {
      const durationMs = !params.signal?.aborted
        ? recordTelemetrySafe('timeout', {
            pipeline: defaultPipeline,
            errorSignalCount: signals.errors.length,
            commandSignalCount: signals.commands.length,
            abstainReason: 'budget_exhausted'
          })
        : Math.max(0, clock.now() - startedAt)
      return {
        context: '',
        injectedIds: [],
        injectedRecords: [],
        status: 'aborted',
        settings: persisted,
        durationMs
      }
    }
    const errorReason = sanitizeClientErrorMessage(
      error,
      [params.openRouterApiKey],
      'retrieval_error'
    ).slice(0, MAX_REASON_CHARS)
    const durationMs = recordTelemetrySafe('error', {
      pipeline: defaultPipeline,
      errorSignalCount: signals.errors.length,
      commandSignalCount: signals.commands.length,
      abstainReason: errorReason
    })
    return {
      context: '',
      injectedIds: [],
      injectedRecords: [],
      status: 'error',
      pipeline: defaultPipeline,
      abstainReason: errorReason,
      settings: persisted,
      durationMs
    }
  }

  const recordRerankCaptureSafe = (): void => {
    const capture = result.rerankCapture
    if (!persisted.autoExtract || !capture || params.signal?.aborted) return
    try {
      const secrets = [params.openRouterApiKey]
      const cleanPayload = sanitizeRerankCapturePayload(capture, secrets)
      const cleanColumnProject = cleanPayload.project
        ?? (project ? redactSecretsInText(project, secrets).text : undefined)
      rerankCaptureStore.record({
        timestamp: clock.now(),
        ...(params.sessionId ? { sessionId: params.sessionId } : {}),
        ...(params.provider ? { provider: params.provider } : {}),
        ...(cleanColumnProject ? { project: cleanColumnProject } : {}),
        ...(cleanPayload.rerankOutcome ? { rerankOutcome: cleanPayload.rerankOutcome } : {}),
        ...(cleanPayload.servingToken ? { servingToken: cleanPayload.servingToken } : {}),
        candidateCount: cleanPayload.candidates.length,
        selectedCount: cleanPayload.selectedIds.length,
        durationMs: cleanPayload.stage2RerankMs ?? 0,
        ...(cleanPayload.remainingBudgetMs !== undefined ? { remainingBudgetMs: cleanPayload.remainingBudgetMs } : {}),
        payload: { ...cleanPayload }
      })
    } catch {
      // capture persistence must never fail retrieval
    }
  }

  if (
    params.signal?.aborted
    || (effectiveDeadlineMs !== undefined && clock.now() >= effectiveDeadlineMs)
  ) {
    recordRerankCaptureSafe()
    const durationMs = !params.signal?.aborted
      ? recordTelemetrySafe('timeout', {
          pipeline: result.telemetry?.pipeline ?? defaultPipeline,
          errorSignalCount: signals.errors.length,
          commandSignalCount: signals.commands.length,
          abstainReason: 'budget_exhausted',
          telemetry: result.telemetry
        })
      : Math.max(0, clock.now() - startedAt)
    return {
      context: '',
      injectedIds: [],
      injectedRecords: [],
      status: 'aborted',
      pipeline: result.telemetry?.pipeline ?? defaultPipeline,
      abstainReason: 'budget_exhausted',
      settings: persisted,
      durationMs
    }
  }

  const status: InjectionStatus = result.timedOut
    ? 'timeout'
    : result.results.length === 0 || !result.context
      ? 'no_matches'
      : 'injected'

  const suppressionWritebackVersion = result.suppressionWritebackVersion
  const injectedRecords = status === 'injected' ? result.injectedRecords : []
  const injectedIds = injectedRecords.map(r => r.id)
  const resolvedPipeline = result.telemetry?.pipeline ?? defaultPipeline
  const rawAbstainReason =
    status === 'timeout'
      ? 'timeout'
      : status === 'no_matches' && result.results.length > 0 && !result.context
        ? 'empty_context'
        : result.telemetry?.abstainReason
  const resolvedAbstainReason = rawAbstainReason
    ? sanitizeClientErrorMessage(rawAbstainReason, [params.openRouterApiKey], 'retrieval_error').slice(0, MAX_REASON_CHARS)
    : undefined

  recordRerankCaptureSafe()

  const durationMs = recordTelemetrySafe(status, {
    pipeline: resolvedPipeline,
    errorSignalCount: signals.errors.length,
    commandSignalCount: signals.commands.length,
    injectedIds,
    contextChars: status === 'injected' ? (result.context?.length ?? 0) : 0,
    ...(resolvedAbstainReason ? { abstainReason: resolvedAbstainReason } : {}),
    telemetry: result.telemetry
  })

  return {
    context: status === 'injected' ? (result.context ?? '') : '',
    injectedIds,
    injectedRecords,
    ...(status === 'injected' ? { results: result.results } : {}),
    status,
    pipeline: resolvedPipeline,
    ...(resolvedAbstainReason ? { abstainReason: resolvedAbstainReason } : {}),
    settings: persisted,
    ...(suppressionWritebackVersion !== undefined ? { suppressionWritebackVersion } : {}),
    ...(result.telemetry ? { telemetry: result.telemetry } : {}),
    durationMs
  }
}
