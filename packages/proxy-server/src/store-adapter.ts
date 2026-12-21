import type { Clock, EmbeddingClient } from '@claude-memory/core'
import { validateNamespace, type NamespaceDbPool } from './db.js'
import {
  DEFAULT_MAX_RERANK_CAPTURES_ROWS,
  DEFAULT_MAX_RETRIEVAL_TELEMETRY_ROWS,
  DEFAULT_PRUNED_SESSION_RETENTION_HOURS,
  DEFAULT_RERANK_CAPTURES_RETENTION_DAYS,
  DEFAULT_RETRIEVAL_EVENTS_RETENTION_DAYS,
  DEFAULT_RETRIEVAL_TELEMETRY_RETENTION_DAYS,
  DEFAULT_SESSION_INJECTION_RETENTION_DAYS,
  DEFAULT_SESSION_WATERMARK_RETENTION_DAYS,
  DEFAULT_TOKEN_USAGE_RETENTION_DAYS,
  SqliteExtractionRunStore,
  SqliteMaintenanceRunStore,
  SqliteRerankCaptureStore,
  SqliteRetrievalEventSource,
  SqliteRetrievalTelemetryStore,
  SqliteTokenUsageRecorder,
  SqliteVerdictCache,
  pruneRetentionData,
  type RerankCaptureRecord,
  type RetrievalTelemetryRecord,
  type RetentionPruneOptions,
  type RetentionPruneResult
} from './sqlite-logs.js'
import {
  SqliteMemoryStore,
  insertPreparedMemoryBatch,
  type ExtendedMemoryStats,
  type ListRecordsPageOptions,
  type ListRecordsPageResult,
  type MemoryRecordResolution,
  type PreparedMemoryInsertRow,
  type SqliteFilterInput,
  type SqliteMemoryStoreOptions
} from './sqlite-memory-store.js'
import {
  DEFAULT_EXTRACTION_BACKOFF_BASE_MS,
  DEFAULT_EXTRACTION_BACKOFF_MAX_MS,
  DEFAULT_FAILED_SESSION_RETENTION_MS,
  DEFAULT_MAX_RETAINED_EXTRACTED_EVENTS,
  SqliteSessionObserverStore,
  SqliteSessionSuppressionStore,
  createSqliteSessionInjectionRepo,
  type ActiveSessionProjectMeta,
  type AdvanceExtractedEventIdxOptions,
  type AdvanceExtractedEventIdxResult,
  type ObservedSessionState,
  type RecordExtractionFailureOptions,
  type RecordExtractionFailureResult,
  type SessionAnchorRef,
  type SessionEpochState,
  type SessionInjectionRepo,
  type SessionWatermark,
  type StoredInjectionRow
} from './sqlite-sessions.js'
import {
  SettingsValidationError,
  SqliteSettingsStore,
  type PersistedNamespaceSettings,
  type SaveSettingsOptions
} from './sqlite-settings.js'
import type { VectorIndexCache } from './vector-index.js'
import type { WireProvider } from './wire-types.js'

export {
  DEFAULT_EXTRACTION_BACKOFF_BASE_MS,
  DEFAULT_EXTRACTION_BACKOFF_MAX_MS,
  DEFAULT_FAILED_SESSION_RETENTION_MS,
  DEFAULT_MAX_RETAINED_EXTRACTED_EVENTS,
  DEFAULT_MAX_RERANK_CAPTURES_ROWS,
  DEFAULT_MAX_RETRIEVAL_TELEMETRY_ROWS,
  DEFAULT_PRUNED_SESSION_RETENTION_HOURS,
  DEFAULT_RERANK_CAPTURES_RETENTION_DAYS,
  DEFAULT_RETRIEVAL_EVENTS_RETENTION_DAYS,
  DEFAULT_RETRIEVAL_TELEMETRY_RETENTION_DAYS,
  DEFAULT_SESSION_INJECTION_RETENTION_DAYS,
  DEFAULT_SESSION_WATERMARK_RETENTION_DAYS,
  DEFAULT_TOKEN_USAGE_RETENTION_DAYS,
  SettingsValidationError,
  SqliteExtractionRunStore,
  SqliteMaintenanceRunStore,
  SqliteMemoryStore,
  SqliteRerankCaptureStore,
  SqliteRetrievalEventSource,
  SqliteRetrievalTelemetryStore,
  SqliteSessionObserverStore,
  SqliteSessionSuppressionStore,
  SqliteSettingsStore,
  SqliteTokenUsageRecorder,
  SqliteVerdictCache,
  createSqliteSessionInjectionRepo,
  insertPreparedMemoryBatch,
  pruneRetentionData,
  type ActiveSessionProjectMeta,
  type AdvanceExtractedEventIdxOptions,
  type AdvanceExtractedEventIdxResult,
  type ExtendedMemoryStats,
  type ListRecordsPageOptions,
  type ListRecordsPageResult,
  type MemoryRecordResolution,
  type ObservedSessionState,
  type PersistedNamespaceSettings,
  type PreparedMemoryInsertRow,
  type RecordExtractionFailureOptions,
  type RecordExtractionFailureResult,
  type RerankCaptureRecord,
  type RetentionPruneOptions,
  type RetentionPruneResult,
  type RetrievalTelemetryRecord,
  type SaveSettingsOptions,
  type SessionAnchorRef,
  type SessionEpochState,
  type SessionInjectionRepo,
  type SessionWatermark,
  type SqliteFilterInput,
  type SqliteMemoryStoreOptions,
  type StoredInjectionRow
}

export interface NamespaceAdapters {
  namespace: string
  store: SqliteMemoryStore
  sessionStore: SqliteSessionSuppressionStore
  verdictCache: SqliteVerdictCache
  tokenUsage: SqliteTokenUsageRecorder
  retrievalEvents: SqliteRetrievalEventSource
  settingsStore: SqliteSettingsStore
}

export function createNamespaceAdapters(options: {
  namespace: string
  dbPool: NamespaceDbPool
  vectorCache: VectorIndexCache
  embedder?: EmbeddingClient
  openRouterApiKey?: string
  provider?: WireProvider
  embeddingDim?: number
  clock?: Clock
}): NamespaceAdapters {
  const namespace = validateNamespace(options.namespace)
  const resolvedDim = options.embeddingDim ?? options.embedder?.dimensions ?? options.vectorCache.dim
  const store = new SqliteMemoryStore({
    namespace,
    dbPool: options.dbPool,
    vectorCache: options.vectorCache,
    embedder: options.embedder,
    openRouterApiKey: options.openRouterApiKey,
    embeddingDim: resolvedDim,
    clock: options.clock
  })
  const sessionStore = new SqliteSessionSuppressionStore({
    namespace,
    dbPool: options.dbPool,
    provider: options.provider,
    embeddingDim: resolvedDim,
    clock: options.clock
  })
  const verdictCache = new SqliteVerdictCache({
    namespace,
    dbPool: options.dbPool,
    clock: options.clock
  })
  const tokenUsage = new SqliteTokenUsageRecorder({
    namespace,
    dbPool: options.dbPool
  })
  const retrievalEvents = new SqliteRetrievalEventSource({
    namespace,
    dbPool: options.dbPool,
    clock: options.clock
  })
  const settingsStore = new SqliteSettingsStore({
    namespace,
    dbPool: options.dbPool,
    clock: options.clock
  })

  return {
    namespace,
    store,
    sessionStore,
    verdictCache,
    tokenUsage,
    retrievalEvents,
    settingsStore
  }
}
