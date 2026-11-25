import {
  SERVER_CONTEXT_PREAMBLE,
  extractSignalsFromPrompt,
  formatPortableProjectLabel,
  isTrivialPrompt,
  normalizePortableProject,
  retrieveContextCore,
  systemClock,
  type Clock,
  type EmbeddingClient,
  type EmbeddingVector,
  type InjectionStatus,
  type LlmTransport,
  type MemoryRecord,
  type RetrievalSettings,
  type RetrievalTelemetry,
  type TranscriptContextTurn
} from '@claude-memory/core'
import { validateNamespace, type NamespaceDbPool } from './db.js'
import {
  SqliteRetrievalTelemetryStore,
  createNamespaceAdapters,
  type PersistedNamespaceSettings
} from './store-adapter.js'
import type { VectorIndexCache } from './vector-index.js'
import type { WireProvider } from './wire-types.js'
import { resolveArrivalDeadlineMs } from './wire-utils.js'

export { SERVER_CONTEXT_PREAMBLE }

const EMBED_RESERVE_MS = 200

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
  namespace: string
  dbPool: NamespaceDbPool
  vectorCache: VectorIndexCache
  baseEmbedder: EmbeddingClient
  openRouterApiKey?: string
  llm?: LlmTransport
  sessionId: string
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
  status: InjectionStatus | 'disabled' | 'aborted'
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

function capSettingsForDeadline(
  settings: RetrievalSettings,
  effectiveDeadlineMs: number | undefined,
  nowMs: number
): RetrievalSettings {
  if (effectiveDeadlineMs === undefined) return settings
  const remainingMs = Math.max(1, effectiveDeadlineMs - nowMs)
  const cappedPrePrompt = Math.min(settings.prePromptTimeoutMs, remainingMs)
  const rerankBudget =
    remainingMs > 350 ? remainingMs - 300 : Math.max(1, Math.floor(remainingMs * 0.5))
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
  const project = normalized.scope === 'project' && normalized.project ? normalized.project : undefined
  const onlySharedScopes = params.onlySharedScopes ?? (normalized.scope === 'environment')

  const telemetryStore = new SqliteRetrievalTelemetryStore({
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
      settings: persisted,
      durationMs
    }
  }

  const defaultPipeline = persisted.settings.enablePostRetrievalRerank ? 'stage2-rerank' : 'legacy'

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
      settings: persisted,
      durationMs
    }
  }

  const effectiveSettings = capSettingsForDeadline(
    persisted.settings,
    effectiveDeadlineMs,
    nowBeforeSearch
  )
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
        linkedWorkspaces: [],
        onlySharedScopes,
        sessionId: params.sessionId,
        turns: params.turns,
        ...(params.signal ? { signal: params.signal } : {}),
        ...(effectiveDeadlineMs !== undefined ? { deadlineMs: effectiveDeadlineMs } : {})
      },
      {
        store: adapters.store,
        embedder: scopedEmbedder,
        llm: params.llm,
        clock,
        sessionStore: adapters.sessionStore,
        tokenUsage: adapters.tokenUsage,
        normalizeProject: (p: string) => normalizePortableProject(p).project || p,
        contextPreamble: SERVER_CONTEXT_PREAMBLE,
        formatProjectLabel: formatPortableProjectLabel
      }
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
    const durationMs = recordTelemetrySafe('error', {
      pipeline: defaultPipeline,
      errorSignalCount: signals.errors.length,
      commandSignalCount: signals.commands.length,
      abstainReason: error instanceof Error ? error.message.slice(0, 200) : 'retrieval_error'
    })
    return {
      context: '',
      injectedIds: [],
      injectedRecords: [],
      status: 'error',
      settings: persisted,
      durationMs
    }
  }

  if (
    params.signal?.aborted
    || (effectiveDeadlineMs !== undefined && clock.now() >= effectiveDeadlineMs)
  ) {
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

  const durationMs = recordTelemetrySafe(status, {
    pipeline: result.telemetry?.pipeline ?? defaultPipeline,
    errorSignalCount: signals.errors.length,
    commandSignalCount: signals.commands.length,
    injectedIds,
    contextChars: status === 'injected' ? (result.context?.length ?? 0) : 0,
    ...(status === 'timeout' ? { abstainReason: 'timeout' } : {}),
    ...(status === 'no_matches' && result.results.length > 0 && !result.context
      ? { abstainReason: 'empty_context' }
      : {}),
    telemetry: result.telemetry
  })

  return {
    context: status === 'injected' ? (result.context ?? '') : '',
    injectedIds,
    injectedRecords,
    status,
    settings: persisted,
    ...(suppressionWritebackVersion !== undefined ? { suppressionWritebackVersion } : {}),
    ...(result.telemetry ? { telemetry: result.telemetry } : {}),
    durationMs
  }
}
