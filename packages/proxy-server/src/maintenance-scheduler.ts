import {
  DEFAULT_SERVER_EMBEDDING_DIM,
  HOUR_MS,
  aggregateResults,
  hasMaintenanceRunErrors,
  runConflictResolutionCore,
  runConsolidationCore,
  runCrossTypeConsolidationCore,
  runCurrentnessCheckCore,
  runGlobalPromotionCore,
  runLowUsageDeprecationCore,
  runQualityDeprecationCore,
  runStaleCheckCore,
  runWarningSynthesisRunnerCore,
  systemClock,
  type Clock,
  type DiagnosticSearchResults,
  type EmbeddingClient,
  type EmbeddingVector,
  type HybridSearchParamsBase,
  type HybridSearchResult,
  type IdGenerator,
  type LlmCompletionRequest,
  type LlmCompletionResponse,
  type LlmTransport,
  type MaintenanceAction,
  type MaintenanceRun,
  type MaintenanceTrigger,
  type MemoryCounterDelta,
  type MemoryFilterOptions,
  type MemoryRecord,
  type MemoryScalarPatch,
  type MemoryStore,
  type OperationResult,
  type VectorSimilarQuery
} from '@claude-memory/core'
import { discoverNamespaces, validateNamespace, type NamespaceDbPool } from './db.js'
import { sanitizeClientErrorMessage, type NamespaceApiKeyRegistry } from './http-utils.js'
import { createScopedEmbedder } from './retrieval-service.js'
import { upsertDailyStatsSnapshot } from './sqlite-analytics.js'
import {
  SqliteExtractionRunStore,
  SqliteMaintenanceRunStore,
  SqliteSettingsStore,
  createNamespaceAdapters,
  pruneRetentionData
} from './store-adapter.js'
import type { VectorIndexCache } from './vector-index.js'

export const DEFAULT_MAINTENANCE_INITIAL_DELAY_MS = 60_000
export const DEFAULT_MAINTENANCE_INTERVAL_MS = HOUR_MS
export const DEFAULT_MAINTENANCE_MAX_TOKENS = 4096
export const DEFAULT_MAINTENANCE_YIELD_SLICE_MS = 8
const DEFAULT_STAGGER_DELAY_MS = 2_000
const RETENTION_PRUNE_INTERVAL_MS = 24 * HOUR_MS

export const SERVER_MAINTENANCE_OPERATIONS = [
  'quality-deprecation',
  'stale-check',
  'low-usage-deprecation',
  'consolidation',
  'cross-type-consolidation',
  'conflict-resolution',
  'currentness-check',
  'warning-synthesis',
  'global-promotion'
] as const

export type ServerMaintenanceOperation = typeof SERVER_MAINTENANCE_OPERATIONS[number]

export interface MaintenanceSchedulerLogger {
  info(msg: string): void
  warn(msg: string): void
  error(msg: string, meta?: unknown): void
}

export interface MaintenanceSchedulerOptions {
  dbPool: NamespaceDbPool
  vectorCache: VectorIndexCache
  baseEmbedder: EmbeddingClient
  llm: LlmTransport
  defaultOpenRouterApiKey?: string
  resolveOpenRouterApiKey?: (namespace: string) => string | undefined
  apiKeyRegistry?: NamespaceApiKeyRegistry
  initialDelayMs?: number
  intervalMs?: number
  hasExplicitIntervalOverride?: boolean
  staggerDelayMs?: number
  yieldSliceMs?: number
  maxTokens?: number
  embeddingDim?: number
  clock?: Clock
  ids?: IdGenerator
  logger?: MaintenanceSchedulerLogger
}

const defaultIds: IdGenerator = {
  nextId: () => crypto.randomUUID()
}

const defaultLogger: MaintenanceSchedulerLogger = {
  info: () => {},
  warn: (msg) => console.warn(`[proxy-server:maintenance] ${msg}`),
  error: (msg, meta) => console.error(`[proxy-server:maintenance] ${msg}`, meta ?? '')
}

function combineSignals(shutdownSignal: AbortSignal, requestSignal?: AbortSignal): AbortSignal {
  if (!requestSignal) return shutdownSignal
  if (typeof AbortSignal.any === 'function') {
    return AbortSignal.any([shutdownSignal, requestSignal])
  }
  const merged = new AbortController()
  const onAbort = (): void => merged.abort()
  if (shutdownSignal.aborted || requestSignal.aborted) {
    merged.abort()
    return merged.signal
  }
  shutdownSignal.addEventListener('abort', onAbort, { once: true })
  requestSignal.addEventListener('abort', onAbort, { once: true })
  return merged.signal
}

function wrapLlmWithSignal(llm: LlmTransport, shutdownSignal: AbortSignal): LlmTransport {
  return {
    complete(request: LlmCompletionRequest): Promise<LlmCompletionResponse> {
      return llm.complete({
        ...request,
        signal: combineSignals(shutdownSignal, request.signal)
      })
    }
  }
}

function wrapEmbedderWithSignal(embedder: EmbeddingClient, shutdownSignal: AbortSignal): EmbeddingClient {
  return {
    dimensions: embedder.dimensions,
    embed(
      texts: string[],
      options?: { apiKey?: string; signal?: AbortSignal; timeoutMs?: number }
    ): Promise<EmbeddingVector[]> {
      return embedder.embed(texts, {
        ...(options ?? {}),
        signal: combineSignals(shutdownSignal, options?.signal)
      })
    }
  }
}

function sleepAbortable(ms: number, signal: AbortSignal): Promise<void> {
  if (ms <= 0 || signal.aborted) return Promise.resolve()
  return new Promise(resolve => {
    let settled = false
    const finish = (): void => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      signal.removeEventListener('abort', finish)
      resolve()
    }
    const timer = setTimeout(finish, ms)
    timer.unref?.()
    signal.addEventListener('abort', finish, { once: true })
  })
}

function yieldToMacrotask(): Promise<void> {
  return new Promise<void>(resolve => setTimeout(resolve, 0))
}

/**
 * Wraps a namespace `MemoryStore` so synchronous SQLite / brute-force vector scans
 * during background maintenance yield to the macrotask queue whenever `sliceMs`
 * of synchronous work elapses, preventing `/prepare` stalls (Bug #2).
 */
class YieldingMaintenanceStore implements MemoryStore {
  private sliceStart = performance.now()

  constructor(
    private readonly inner: MemoryStore,
    private readonly sliceMs: number = DEFAULT_MAINTENANCE_YIELD_SLICE_MS
  ) {}

  private async maybeYield(): Promise<void> {
    if (performance.now() - this.sliceStart >= this.sliceMs) {
      await yieldToMacrotask()
      this.sliceStart = performance.now()
    }
  }

  hybridSearch(params: HybridSearchParamsBase & { diagnostic: true }): Promise<DiagnosticSearchResults>
  hybridSearch(params: HybridSearchParamsBase & { diagnostic?: false | undefined }): Promise<HybridSearchResult[]>
  hybridSearch(params: HybridSearchParamsBase & { diagnostic?: boolean }): Promise<HybridSearchResult[] | DiagnosticSearchResults>
  async hybridSearch(
    params: HybridSearchParamsBase & { diagnostic?: boolean }
  ): Promise<HybridSearchResult[] | DiagnosticSearchResults> {
    await this.maybeYield()
    const result = await this.inner.hybridSearch(params)
    await this.maybeYield()
    return result
  }

  async bm25Search(params: HybridSearchParamsBase): Promise<HybridSearchResult[]> {
    await this.maybeYield()
    const result = await this.inner.bm25Search(params)
    await this.maybeYield()
    return result
  }

  async vectorSearchSimilar(
    query: VectorSimilarQuery
  ): Promise<Array<{ record: MemoryRecord; similarity: number }>> {
    await this.maybeYield()
    const result = await this.inner.vectorSearchSimilar(query)
    await this.maybeYield()
    return result
  }

  async findSimilarToRecord(
    record: MemoryRecord,
    threshold: number,
    limit: number,
    options?: {
      excludeId?: string
      crossType?: boolean
      includeSharedScopes?: boolean
    }
  ): Promise<Array<{ record: MemoryRecord; similarity: number }>> {
    await this.maybeYield()
    const result = await this.inner.findSimilarToRecord(record, threshold, limit, options)
    await this.maybeYield()
    return result
  }

  async getById(id: string, options?: { includeEmbedding?: boolean }): Promise<MemoryRecord | null> {
    await this.maybeYield()
    const result = await this.inner.getById(id, options)
    await this.maybeYield()
    return result
  }

  async getByIds(ids: string[], options?: { includeEmbeddings?: boolean }): Promise<MemoryRecord[]> {
    await this.maybeYield()
    const result = await this.inner.getByIds(ids, options)
    await this.maybeYield()
    return result
  }

  async query(options: {
    filter?: MemoryFilterOptions
    limit: number
    offset: number
    includeEmbeddings?: boolean
  }): Promise<MemoryRecord[]> {
    await this.maybeYield()
    const result = await this.inner.query(options)
    await this.maybeYield()
    return result
  }

  async *iterate(options: {
    filter?: MemoryFilterOptions
    includeEmbeddings?: boolean
  }): AsyncIterable<MemoryRecord> {
    await this.maybeYield()
    for await (const record of this.inner.iterate(options)) {
      await this.maybeYield()
      yield record
    }
  }

  async insert(record: MemoryRecord): Promise<void> {
    await this.maybeYield()
    await this.inner.insert(record)
    await this.maybeYield()
  }

  async update(id: string, updates: Partial<MemoryRecord>): Promise<boolean> {
    await this.maybeYield()
    const result = await this.inner.update(id, updates)
    await this.maybeYield()
    return result
  }

  async patchMany(ids: string[], patch: MemoryScalarPatch): Promise<number> {
    await this.maybeYield()
    const result = await this.inner.patchMany(ids, patch)
    await this.maybeYield()
    return result
  }

  async incrementCounters(deltas: MemoryCounterDelta[]): Promise<number> {
    await this.maybeYield()
    const result = await this.inner.incrementCounters(deltas)
    await this.maybeYield()
    return result
  }

  async batchUpdate(
    records: MemoryRecord[],
    commonUpdates?: Partial<MemoryRecord>
  ): Promise<{ updated: number; failed: number; failures?: Array<{ recordIds: string[] }> }> {
    await this.maybeYield()
    const result = await this.inner.batchUpdate(records, commonUpdates)
    await this.maybeYield()
    return result
  }
}

export class MaintenanceScheduler {
  private readonly dbPool: NamespaceDbPool
  private readonly vectorCache: VectorIndexCache
  private readonly baseEmbedder: EmbeddingClient
  private readonly llm: LlmTransport
  private readonly defaultOpenRouterApiKey?: string
  private readonly resolveOpenRouterApiKey?: (namespace: string) => string | undefined
  private readonly apiKeyRegistry?: NamespaceApiKeyRegistry
  private readonly initialDelayMs: number
  private readonly intervalMs: number
  private readonly hasExplicitIntervalOverride: boolean
  private readonly staggerDelayMs: number
  private readonly yieldSliceMs: number
  private readonly maxTokens: number
  private readonly embeddingDim: number
  private readonly clock: Clock
  private readonly ids: IdGenerator
  private readonly logger: MaintenanceSchedulerLogger

  private readonly dirtyNamespaces = new Set<string>()
  private readonly namespaceApiKeys = new Map<string, string>()
  private readonly lastRetentionPruneAt = new Map<string, number>()
  private readonly runningNamespaces = new Map<string, Promise<MaintenanceRun | null>>()
  private readonly shutdownController = new AbortController()

  private initialTimer: ReturnType<typeof setTimeout> | null = null
  private intervalTimer: ReturnType<typeof setInterval> | null = null
  private tickPromise: Promise<void> | null = null
  private stopped = false

  constructor(options: MaintenanceSchedulerOptions) {
    this.dbPool = options.dbPool
    this.vectorCache = options.vectorCache
    this.baseEmbedder = options.baseEmbedder
    this.llm = options.llm
    this.defaultOpenRouterApiKey = options.defaultOpenRouterApiKey?.trim() || undefined
    this.resolveOpenRouterApiKey = options.resolveOpenRouterApiKey
    this.apiKeyRegistry = options.apiKeyRegistry
    const rawInitialDelay = options.initialDelayMs ?? DEFAULT_MAINTENANCE_INITIAL_DELAY_MS
    this.initialDelayMs = Number.isFinite(rawInitialDelay)
      ? Math.max(0, Math.trunc(rawInitialDelay))
      : DEFAULT_MAINTENANCE_INITIAL_DELAY_MS
    const rawInterval = options.intervalMs ?? DEFAULT_MAINTENANCE_INTERVAL_MS
    this.intervalMs = Number.isFinite(rawInterval)
      ? Math.max(10, Math.trunc(rawInterval))
      : DEFAULT_MAINTENANCE_INTERVAL_MS
    this.hasExplicitIntervalOverride = options.hasExplicitIntervalOverride ?? false
    this.staggerDelayMs =
      options.staggerDelayMs !== undefined && Number.isFinite(options.staggerDelayMs)
        ? Math.max(0, Math.trunc(options.staggerDelayMs))
        : this.intervalMs < 5_000
          ? 0
          : DEFAULT_STAGGER_DELAY_MS
    const rawYieldSlice = options.yieldSliceMs ?? DEFAULT_MAINTENANCE_YIELD_SLICE_MS
    this.yieldSliceMs = Number.isFinite(rawYieldSlice) && rawYieldSlice >= 0
      ? rawYieldSlice
      : DEFAULT_MAINTENANCE_YIELD_SLICE_MS
    const rawMaxTokens = options.maxTokens ?? DEFAULT_MAINTENANCE_MAX_TOKENS
    this.maxTokens = Number.isFinite(rawMaxTokens)
      ? Math.max(256, Math.trunc(rawMaxTokens))
      : DEFAULT_MAINTENANCE_MAX_TOKENS
    this.embeddingDim = options.embeddingDim ?? options.baseEmbedder.dimensions ?? DEFAULT_SERVER_EMBEDDING_DIM
    this.clock = options.clock ?? systemClock
    this.ids = options.ids ?? defaultIds
    this.logger = options.logger ?? defaultLogger
  }

  markDirty(namespace: string, openRouterApiKey?: string): void {
    const validNs = validateNamespace(namespace)
    this.dirtyNamespaces.add(validNs)
    if (this.apiKeyRegistry) {
      return
    }
    const trimmedKey = openRouterApiKey?.trim()
    // Never cache the server-level fallback key inside per-namespace overrides
    if (trimmedKey && trimmedKey !== this.defaultOpenRouterApiKey) {
      this.namespaceApiKeys.set(validNs, trimmedKey)
    }
  }

  setNamespaceApiKey(namespace: string, openRouterApiKey?: string): void {
    const validNs = validateNamespace(namespace)
    const trimmedKey = openRouterApiKey?.trim()
    if (trimmedKey && trimmedKey !== this.defaultOpenRouterApiKey) {
      this.namespaceApiKeys.set(validNs, trimmedKey)
      this.apiKeyRegistry?.setUserKey(validNs, 'anonymous', trimmedKey)
    } else {
      this.namespaceApiKeys.delete(validNs)
      this.apiKeyRegistry?.clearUserKey(validNs, 'anonymous')
    }
  }

  clearNamespaceApiKey(namespace: string): void {
    const validNs = validateNamespace(namespace)
    this.namespaceApiKeys.delete(validNs)
    this.apiKeyRegistry?.clearNamespace(validNs)
  }

  isRunning(namespace: string): boolean {
    try {
      return this.runningNamespaces.has(validateNamespace(namespace))
    } catch {
      return false
    }
  }

  start(): void {
    if (this.stopped || this.initialTimer || this.intervalTimer) return

    this.initialTimer = setTimeout(() => {
      this.initialTimer = null
      if (this.stopped) return
      this.intervalTimer = setInterval(() => {
        void this.runScheduledTick()
      }, this.intervalMs)
      this.intervalTimer.unref?.()
      void this.runScheduledTick()
    }, this.initialDelayMs)
    this.initialTimer.unref?.()
  }

  async stop(): Promise<void> {
    this.stopped = true
    if (!this.shutdownController.signal.aborted) {
      this.shutdownController.abort(new Error('Maintenance scheduler stopped'))
    }
    if (this.initialTimer) {
      clearTimeout(this.initialTimer)
      this.initialTimer = null
    }
    if (this.intervalTimer) {
      clearInterval(this.intervalTimer)
      this.intervalTimer = null
    }
    while (this.tickPromise || this.runningNamespaces.size > 0) {
      const pending: Array<Promise<unknown>> = []
      if (this.tickPromise) {
        pending.push(this.tickPromise)
      }
      for (const runPromise of this.runningNamespaces.values()) {
        pending.push(runPromise)
      }
      if (pending.length === 0) break
      await Promise.allSettled(pending)
    }
    this.namespaceApiKeys.clear()
  }

  private runScheduledTick(): Promise<void> {
    if (this.stopped) return Promise.resolve()
    if (this.tickPromise) return this.tickPromise

    this.tickPromise = this.executeScheduledTick()
      .catch(error => {
        this.logger.warn(`Maintenance tick error: ${error instanceof Error ? error.message : String(error)}`)
      })
      .finally(() => {
        this.tickPromise = null
      })

    return this.tickPromise
  }

  private maybePruneRetention(
    namespace: string,
    settings: { extractionLogRetentionDays: number; maintenanceRunRetentionDays: number },
    force = false
  ): void {
    const now = this.clock.now()
    const lastPruned = this.lastRetentionPruneAt.get(namespace)
    if (!force && lastPruned !== undefined && now - lastPruned < RETENTION_PRUNE_INTERVAL_MS) {
      return
    }
    try {
      new SqliteExtractionRunStore({
        namespace,
        dbPool: this.dbPool,
        clock: this.clock
      }).cleanupOldRuns(Math.max(1, settings.extractionLogRetentionDays))
      new SqliteMaintenanceRunStore({
        namespace,
        dbPool: this.dbPool,
        clock: this.clock
      }).cleanupOldRuns(Math.max(1, settings.maintenanceRunRetentionDays))
      pruneRetentionData(this.dbPool.getDb(namespace), now)
      this.lastRetentionPruneAt.set(namespace, now)
    } catch {
      // non-fatal cleanup error
    }
  }

  private async executeScheduledTick(): Promise<void> {
    const namespaces = discoverNamespaces(this.dbPool.dataDir, [
      ...this.dirtyNamespaces,
      ...this.dbPool.listOpenNamespaces()
    ])
    for (let i = 0; i < namespaces.length; i += 1) {
      if (this.stopped) break
      const ns = namespaces[i]

      if (i > 0 && this.staggerDelayMs > 0) {
        await sleepAbortable(this.staggerDelayMs, this.shutdownController.signal)
        if (this.stopped) break
      }

      try {
        const persisted = new SqliteSettingsStore({
          namespace: ns,
          dbPool: this.dbPool,
          clock: this.clock
        }).loadSettings()

        if (persisted.settings.autoMaintenanceIntervalHours <= 0) {
          this.maybePruneRetention(ns, persisted.settings)
          continue
        }

        const runStore = new SqliteMaintenanceRunStore({
          namespace: ns,
          dbPool: this.dbPool,
          clock: this.clock
        })
        const lastRun = runStore.getLastRun({ excludeDryRun: true, fullOnly: true })
        const cadenceMs = this.hasExplicitIntervalOverride
          ? this.intervalMs
          : persisted.settings.autoMaintenanceIntervalHours * HOUR_MS

        // Always enforce configured cadence when a previous full run exists —
        // dirtyNamespaces never bypasses autoMaintenanceIntervalHours.
        if (lastRun && this.clock.now() - lastRun.timestamp < cadenceMs) {
          this.maybePruneRetention(ns, persisted.settings)
          continue
        }

        // For non-override scheduled runs after a prior run, skip clean namespaces
        // unless dirty in memory or new records appeared since the last run (restart-safe).
        if (lastRun && !this.hasExplicitIntervalOverride && !this.dirtyNamespaces.has(ns)) {
          const db = this.dbPool.getDb(ns)
          const latestRow = db
            .query<{ max_ts: number | null }, []>('SELECT MAX(timestamp) AS max_ts FROM memories')
            .get()
          if ((latestRow?.max_ts ?? 0) <= lastRun.timestamp) {
            this.maybePruneRetention(ns, persisted.settings)
            continue
          }
        }

        await this.runOnceForNamespace(ns, 'auto')
      } catch (error) {
        this.logger.warn(
          `Scheduled maintenance failed for namespace ${ns}: ${error instanceof Error ? error.message : String(error)}`
        )
      }
    }
  }

  async runOnceForNamespace(
    namespace: string,
    trigger: MaintenanceTrigger = 'auto',
    options: { dryRun?: boolean; openRouterApiKey?: string } = {}
  ): Promise<MaintenanceRun | null> {
    const validNs = validateNamespace(namespace)
    if (this.stopped || this.runningNamespaces.has(validNs)) {
      return null
    }
    const runPromise = this.executeRunOnceForNamespace(validNs, trigger, options)
      .finally(() => {
        this.runningNamespaces.delete(validNs)
      })
    this.runningNamespaces.set(validNs, runPromise)
    return runPromise
  }

  private async executeRunOnceForNamespace(
    validNs: string,
    trigger: MaintenanceTrigger,
    options: { dryRun?: boolean; openRouterApiKey?: string }
  ): Promise<MaintenanceRun | null> {
    if (this.stopped) {
      return null
    }

    const dryRun = options.dryRun === true
    const persisted = new SqliteSettingsStore({
      namespace: validNs,
      dbPool: this.dbPool,
      clock: this.clock
    }).loadSettings()

    const maintenance = persisted.settings
    if (trigger === 'auto' && maintenance.autoMaintenanceIntervalHours <= 0) {
      return null
    }

    if (this.stopped) {
      return null
    }

    const db = this.dbPool.getDb(validNs)
    const activeCountRow = db
      .query<{ c: number }, []>('SELECT COUNT(*) AS c FROM memories WHERE deprecated = 0')
      .get()
    if ((activeCountRow?.c ?? 0) === 0) {
      this.dirtyNamespaces.delete(validNs)
      if (!dryRun) {
        this.maybePruneRetention(validNs, maintenance, true)
      }
      return null
    }

    const apiKey =
      options.openRouterApiKey?.trim()
      || this.resolveOpenRouterApiKey?.(validNs)?.trim()
      || (this.apiKeyRegistry
        ? this.apiKeyRegistry.resolveForNamespace(validNs, this.defaultOpenRouterApiKey)
        : (this.namespaceApiKeys.get(validNs) || this.defaultOpenRouterApiKey))
      || undefined

    const abortAwareLlm = wrapLlmWithSignal(this.llm, this.shutdownController.signal)
    const scopedEmbedder = wrapEmbedderWithSignal(
      createScopedEmbedder(this.baseEmbedder, apiKey),
      this.shutdownController.signal
    )
    const adapters = createNamespaceAdapters({
      namespace: validNs,
      dbPool: this.dbPool,
      vectorCache: this.vectorCache,
      embedder: scopedEmbedder,
      openRouterApiKey: apiKey,
      embeddingDim: this.embeddingDim,
      clock: this.clock
    })
    const yieldingStore = new YieldingMaintenanceStore(adapters.store, this.yieldSliceMs)
    const model = maintenance.maintenanceModel
    const results: OperationResult[] = []

    for (const op of SERVER_MAINTENANCE_OPERATIONS) {
      if (this.stopped) break
      const opStart = this.clock.now()
      try {
        let opResult: {
          actions: MaintenanceAction[]
          summary: Record<string, number>
          candidates: OperationResult['candidates']
          error?: string
        }

        switch (op) {
          case 'quality-deprecation':
            opResult = await runQualityDeprecationCore(dryRun, {
              store: yieldingStore,
              clock: this.clock
            })
            break
          case 'stale-check':
            opResult = await runStaleCheckCore(dryRun, maintenance, {
              store: yieldingStore,
              clock: this.clock
            })
            break
          case 'low-usage-deprecation':
            opResult = persisted.autoExtract
              ? await runLowUsageDeprecationCore(dryRun, maintenance, {
                  store: yieldingStore,
                  clock: this.clock
                })
              : {
                  actions: [],
                  summary: { candidates: 0, deprecated: 0, errors: 0, skippedAutoExtractDisabled: 1 },
                  candidates: []
                }
            break
          case 'consolidation':
            opResult = await runConsolidationCore(dryRun, maintenance, {
              store: yieldingStore,
              embedder: scopedEmbedder,
              llm: abortAwareLlm,
              model,
              maxTokens: this.maxTokens,
              clock: this.clock,
              tokenUsage: adapters.tokenUsage,
              verdictCache: adapters.verdictCache
            })
            break
          case 'cross-type-consolidation':
            opResult = await runCrossTypeConsolidationCore(dryRun, maintenance, {
              store: yieldingStore,
              embedder: scopedEmbedder,
              llm: abortAwareLlm,
              model,
              maxTokens: this.maxTokens,
              clock: this.clock,
              tokenUsage: adapters.tokenUsage,
              verdictCache: adapters.verdictCache
            })
            break
          case 'conflict-resolution':
            opResult = await runConflictResolutionCore(dryRun, maintenance, {
              store: yieldingStore,
              llm: abortAwareLlm,
              model,
              maxTokens: this.maxTokens,
              clock: this.clock,
              tokenUsage: adapters.tokenUsage
            })
            break
          case 'currentness-check':
            opResult = await runCurrentnessCheckCore(dryRun, maintenance, {
              store: yieldingStore,
              embedder: scopedEmbedder,
              llm: abortAwareLlm,
              model,
              maxTokens: this.maxTokens,
              clock: this.clock,
              tokenUsage: adapters.tokenUsage,
              verdictCache: adapters.verdictCache
            })
            break
          case 'warning-synthesis':
            opResult = await runWarningSynthesisRunnerCore(dryRun, maintenance, {
              store: yieldingStore,
              embedder: scopedEmbedder,
              llm: abortAwareLlm,
              ids: this.ids,
              model,
              maxTokens: this.maxTokens,
              clock: this.clock,
              tokenUsage: adapters.tokenUsage
            })
            break
          case 'global-promotion':
            opResult = await runGlobalPromotionCore(dryRun, maintenance, {
              store: yieldingStore,
              llm: abortAwareLlm,
              model,
              maxTokens: this.maxTokens,
              clock: this.clock,
              tokenUsage: adapters.tokenUsage
            })
            break
        }

        results.push({
          operation: op,
          dryRun,
          actions: opResult.actions,
          summary: opResult.summary,
          candidates: opResult.candidates,
          duration: Math.max(0, this.clock.now() - opStart),
          ...(opResult.error
            ? {
                error: sanitizeClientErrorMessage(
                  opResult.error,
                  [apiKey],
                  'Maintenance operation failed'
                )
              }
            : {})
        })
      } catch (error) {
        results.push({
          operation: op,
          dryRun,
          actions: [],
          summary: {},
          candidates: [],
          duration: Math.max(0, this.clock.now() - opStart),
          error: sanitizeClientErrorMessage(error, [apiKey], 'Maintenance operation failed')
        })
      }
    }

    if (this.stopped) {
      return null
    }

    const summary = aggregateResults(results)
    const totalDuration = results.reduce((sum, item) => sum + item.duration, 0)
    const allOperationsFailed = results.length === 0 || summary.operationsFailed >= results.length
    const run: MaintenanceRun = {
      runId: this.ids.nextId(),
      timestamp: this.clock.now(),
      dryRun,
      trigger,
      operations: results.map(r => r.operation),
      results,
      summary,
      duration: totalDuration,
      hasErrors: hasMaintenanceRunErrors(results, summary)
    }

    const maintenanceRunStore = new SqliteMaintenanceRunStore({
      namespace: validNs,
      dbPool: this.dbPool,
      clock: this.clock
    })
    if (!allOperationsFailed || dryRun) {
      maintenanceRunStore.saveRun(run)
    }

    if (!dryRun) {
      if (!allOperationsFailed) {
        this.dirtyNamespaces.delete(validNs)
        this.maybePruneRetention(validNs, maintenance, true)
        try {
          upsertDailyStatsSnapshot(this.dbPool.getDb(validNs), run.timestamp)
        } catch {
          // Non-fatal daily stats snapshot refresh
        }
      } else {
        this.maybePruneRetention(validNs, maintenance)
      }
    }

    return run
  }
}
