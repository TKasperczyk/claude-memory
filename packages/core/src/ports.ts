import type { EmbeddingClient, EmbeddingVector } from './embeddings.js'
import type { EphemeralCacheControl } from './prompt-cache.js'
import type {
  DiagnosticSearchResults,
  DiscoveryRecord,
  HybridSearchParamsBase,
  HybridSearchResult,
  InjectionSessionRecord,
  MemoryRecord,
  RecordScope,
  RecordType,
  RecordVolatility,
  RetrievalEvent,
  TokenUsage,
  TokenUsageEvent
} from './types.js'

export type { EmbeddingClient, EmbeddingVector }

export interface Clock {
  now(): number
}

export const systemClock: Clock = {
  now: () => Date.now()
}

export interface IdGenerator {
  nextId(): string
}

export interface CoreToolDefinition {
  name: string
  description: string
  input_schema: Record<string, unknown>
}

export interface LlmSystemBlock {
  text: string
  cacheControl?: EphemeralCacheControl
}

export interface LlmResponseMeta {
  /** Optional serving-token label reported by an internal proxy transport (e.g. `X-Proxy-Serving-Token`). */
  servingToken?: string
}

export interface LlmCompletionRequest {
  model: string
  system: string | LlmSystemBlock[]
  messages: Array<{ role: 'user' | 'assistant'; content: string }>
  tools?: CoreToolDefinition[]
  toolChoice?: { type: 'tool'; name: string } | { type: 'auto' } | { type: 'any' }
  maxTokens: number
  signal?: AbortSignal
  timeoutMs?: number
  stream?: boolean
  /** Optional callback invoked as soon as response headers arrive (before body parsing). */
  onResponseMeta?: (meta: LlmResponseMeta) => void
}

export interface LlmCompletionResponse {
  toolUse?: { name: string; input: unknown }
  text?: string
  usage: TokenUsage
  stopReason?: string
  /** Optional serving-token label reported by an internal proxy transport (e.g. `X-Proxy-Serving-Token`). */
  servingToken?: string
}

export interface LlmTransport {
  complete(request: LlmCompletionRequest): Promise<LlmCompletionResponse>
}

export interface MemoryFilterOptions {
  project?: string
  ancestorProjects?: string[]
  linkedWorkspaces?: string[]
  includeGlobal?: boolean
  includeEnvironment?: boolean
  onlySharedScopes?: boolean
  type?: RecordType
  types?: RecordType[]
  excludeType?: RecordType
  excludeId?: string
  excludeIds?: string[]
  excludeDeprecated?: boolean
  maxTimestamp?: number
  minFailureCount?: number
  minRetrievalCount?: number
  uncheckedField?:
    | 'lastConsolidationCheck'
    | 'lastCrossTypeConsolidationCheck'
    | 'lastConflictCheck'
  uncheckedBefore?: number
}

export interface VectorSimilarQuery {
  embedding: EmbeddingVector
  limit: number
  similarityThreshold: number
  scope?: RecordScope
  project?: string
  type?: RecordType
  excludeType?: RecordType
  excludeId?: string
  excludeIds?: string[]
  includeGlobal?: boolean
  includeSharedScopes?: boolean
  crossType?: boolean
  excludeDeprecated?: boolean
}

/**
 * Scalar metadata patch applied atomically to existing records by ID without
 * rewriting unrelated content fields or resurrecting concurrently edited rows.
 * Passing `null` for nullable fields explicitly clears them.
 */
export interface MemoryScalarPatch {
  deprecated?: boolean
  deprecatedAt?: number | null
  deprecatedReason?: string | null
  supersedingRecordId?: string | null
  scope?: RecordScope
  project?: string | null
  generalized?: boolean
  lastGeneralizationCheck?: number
  lastGlobalCheck?: number
  lastConsolidationCheck?: number
  lastCrossTypeConsolidationCheck?: number
  lastConflictCheck?: number
  lastCurrentnessCheck?: number
  lastWarningSynthesisCheck?: number
  volatility?: RecordVolatility | null
  ttlDays?: number | null
}

/**
 * Atomic per-record counter increment delta. Stores must apply increments
 * relative to current persisted counter values rather than caller snapshots.
 */
export interface MemoryCounterDelta {
  id: string
  retrievalDelta?: number
  usageDelta?: number
  successDelta?: number
  failureDelta?: number
  lastRetrievedAt?: number
  lastUsed?: number
}

export interface MemoryStore {
  hybridSearch(
    params: HybridSearchParamsBase & { diagnostic: true }
  ): Promise<DiagnosticSearchResults>
  hybridSearch(
    params: HybridSearchParamsBase & { diagnostic?: false | undefined }
  ): Promise<HybridSearchResult[]>
  hybridSearch(
    params: HybridSearchParamsBase & { diagnostic?: boolean }
  ): Promise<HybridSearchResult[] | DiagnosticSearchResults>

  bm25Search(params: HybridSearchParamsBase): Promise<HybridSearchResult[]>

  vectorSearchSimilar(
    query: VectorSimilarQuery
  ): Promise<Array<{ record: MemoryRecord; similarity: number }>>

  findSimilarToRecord(
    record: MemoryRecord,
    threshold: number,
    limit: number,
    options?: {
      excludeId?: string
      crossType?: boolean
      /**
       * Write-time reconciliation: also return environment/global neighbors. For an incoming
       * record without a project, additionally returns project-scoped neighbors from any
       * project at `crossScopeThreshold` (default `CROSS_SCOPE_RECONCILE_THRESHOLD`).
       */
      includeSharedScopes?: boolean
      crossScopeThreshold?: number
      /** Apply exact scope and project matching before limiting conflict candidates. */
      sameScopeAndProject?: boolean
    }
  ): Promise<Array<{ record: MemoryRecord; similarity: number }>>

  getById(id: string, options?: { includeEmbedding?: boolean }): Promise<MemoryRecord | null>
  getByIds(ids: string[], options?: { includeEmbeddings?: boolean }): Promise<MemoryRecord[]>
  query(options: {
    filter?: MemoryFilterOptions
    limit: number
    offset: number
    includeEmbeddings?: boolean
  }): Promise<MemoryRecord[]>
  iterate(options: {
    filter?: MemoryFilterOptions
    includeEmbeddings?: boolean
  }): AsyncIterable<MemoryRecord>

  insert(record: MemoryRecord): Promise<void>
  update(id: string, updates: Partial<MemoryRecord>): Promise<boolean>
  patchMany(ids: string[], patch: MemoryScalarPatch): Promise<number>
  incrementCounters(deltas: MemoryCounterDelta[]): Promise<number>
  batchUpdate(
    records: MemoryRecord[],
    commonUpdates?: Partial<MemoryRecord>
  ): Promise<{ updated: number; failed: number; failures?: Array<{ recordIds: string[] }> }>
}

export type MemorySearchStore = Pick<MemoryStore, 'hybridSearch'>
export type MemoryBm25Store = Pick<MemoryStore, 'bm25Search'>
export type MemoryLookupStore = Pick<MemoryStore, 'getById' | 'getByIds'>
export type MemoryQueryStore = Pick<MemoryStore, 'query'>
export type MemoryIterateStore = Pick<MemoryStore, 'iterate'>
export type MemoryVectorStore = Pick<MemoryStore, 'vectorSearchSimilar'>
export type MemoryWriteStore = Pick<
  MemoryStore,
  'insert' | 'update' | 'patchMany' | 'incrementCounters' | 'batchUpdate'
>
export type MemoryRetrievalStore = MemorySearchStore
export type MemoryDeprecationStore = Pick<MemoryStore, 'getById' | 'patchMany' | 'update'>
export type MemoryIngestStore = Pick<
  MemoryStore,
  'findSimilarToRecord' | 'getById' | 'insert' | 'update' | 'patchMany'
>

export interface SessionSuppressionStore {
  load(sessionId: string): Promise<InjectionSessionRecord | null> | InjectionSessionRecord | null
  updatePromptStateIfVersion(
    sessionId: string,
    update: {
      previousPromptEmbedding: number[]
      lastPromptAt: string
      expectedRetrievalStateVersion: number
    }
  ): Promise<InjectionSessionRecord | null> | InjectionSessionRecord | null
  updateRetrievalState(
    sessionId: string,
    update: {
      recentlyInjectedIds?: string[]
      previousPromptEmbedding?: number[] | null
      lastPromptAt?: string
    }
  ): Promise<InjectionSessionRecord | null> | InjectionSessionRecord | null
}

export interface TokenUsageRecorder {
  record(event: TokenUsageEvent): void
}

export interface TranscriptContextTurn {
  user: string
  assistant?: string
}

export interface TranscriptContextProvider {
  getRecentTurns(maxTurns: number, signal?: AbortSignal): Promise<TranscriptContextTurn[]>
}

export interface ConsolidationVerdictCache {
  loadConsolidationNoMerge(
    mode: 'same-type' | 'cross-type',
    records: MemoryRecord[],
    options: { backoffDays: number; dryRun: boolean }
  ): Promise<{ reason: string } | null> | { reason: string } | null
  saveConsolidationNoMerge(
    mode: 'same-type' | 'cross-type',
    records: MemoryRecord[],
    reason: string,
    model: string,
    nowMs: number
  ): Promise<boolean> | boolean
  cleanupConsolidationNoMerge(backoffDays: number): Promise<number> | number
}

export interface CurrentnessVerdictCache {
  loadCurrentnessNoChange(
    records: DiscoveryRecord[],
    options: { backoffDays: number; dryRun: boolean }
  ): Promise<boolean> | boolean
  saveCurrentnessNoChange(
    records: DiscoveryRecord[],
    model: string,
    nowMs: number
  ): Promise<boolean> | boolean
  cleanupCurrentnessNoChange(backoffDays: number): Promise<number> | number
}

export interface VerdictCache extends ConsolidationVerdictCache, CurrentnessVerdictCache {}

export interface CommandValidityChecker {
  checkCommandValidity(record: MemoryRecord): Promise<{ valid: boolean; reason?: string }> | { valid: boolean; reason?: string }
}

export interface RetrievalEventSource {
  listEvents(days: number): Promise<RetrievalEvent[]> | RetrievalEvent[]
}
