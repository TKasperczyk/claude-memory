import type { TeamKnowledgeStore } from '../team-store.js'
import type { TeamSourceRef } from '@claude-memory/core'
import type { Database } from 'bun:sqlite'
import type {
  ExtractionFailure,
  ExtractionFlushReason,
  ExtractionRecordSummary,
  ExtractionRunStatus,
  ExtractionWarning,
  ExtractionWarningKind,
  ExtractionWarningSeverity,
  ExtractionWarningsPayload,
  InjectedMemoryEntry,
  InjectionStatus,
  MaintenanceAction,
  MaintenanceRunSummary,
  MaintenanceTrigger,
  MemoryCounterDelta,
  MemoryRecord,
  RecordScope,
  RecordType,
  RetrievalTelemetry
} from '@claude-memory/core'
import type { ExtendedMemoryStats } from '../sqlite-memory-store.js'
import type { PersistedNamespaceSettings } from '../sqlite-settings.js'
import type { WireProvider } from '../wire-types.js'

export type {
  ExtractionWarning,
  ExtractionWarningKind,
  ExtractionWarningSeverity,
  ExtractionWarningsPayload
}

export type MemoryVerdict = 'helpful' | 'unhelpful'
export type ClientKind = 'claude-code' | 'codex' | 'antigravity'

export interface SessionInjectionMatchItem {
  id: string
  type: RecordType
  snippet: string
  similarity?: number
  keywordMatch?: boolean
  score?: number
}

export interface SessionInjectionEventItem {
  id: number
  timestamp: number
  compactionEpoch: number
  kind: 'prompt' | 'failure'
  status: InjectionStatus
  pipeline: string
  triggerPreview: string
  abstainReason: string | null
  stage1Candidates: number
  bm25Hits: number
  vectorHits: number
  suppressedCount: number
  rerankerCalled: boolean
  rerankerAbstained: boolean
  injectedCount: number
  contextChars: number
  totalMs: number
  matches: SessionInjectionMatchItem[]
}

export interface SessionInjectedMemoryItem {
  kind?: 'team'
  teamSource?: TeamSourceRef
  memoryId: string
  type: RecordType
  scope: RecordScope | null
  project: string | null
  title: string
  details: string | null
  snippet: string
  exists: boolean
  deprecated: boolean
  firstInjectedAt: number
  lastInjectedAt: number
  injectCount: number
  triggerKind: 'prompt' | 'failure'
  similarity: number | null
  score: number | null
  keywordMatch: boolean
  autoVerdict: MemoryVerdict | null
  autoRatedAt: number | null
  userVerdict: MemoryVerdict | null
  userRatedAt: number | null
  effectiveVerdict: MemoryVerdict | null
  recordStats: {
    retrievalCount: number
    usageCount: number
    usageRatio: number
  } | null
}

export interface SessionSummaryItem {
  sessionId: string
  provider: WireProvider
  client: ClientKind
  project: string | null
  cwd: string | null
  firstPrompt: string | null
  createdAt: number
  lastActivityAt: number
  isActive: boolean
  turnCount: number
  promptEvalCount: number
  injectionEventCount: number
  promptInjectionCount: number
  failureInjectionCount: number
  uniqueInjectedCount: number
  helpfulCount: number
  unhelpfulCount: number
  ratedCount: number
  helpfulnessRate: number | null
  extractedCount: number
  extractionRunCount: number
  compactionCount: number
  lastStatus: string | null
  lastExtractedAt: number | null
}

export interface SessionListSummary {
  totalSessions: number
  activeSessions: number
  totalTurns: number
  totalInjectionEvents: number
  totalUniqueInjected: number
  totalHelpful: number
  totalUnhelpful: number
  totalExtracted: number
  helpfulnessRate: number | null
}

export interface ListSessionsOptions {
  q?: string
  client?: 'all' | ClientKind
  project?: string
  days?: 'all' | number
  hasActivity?: boolean
  hasInjections?: boolean
  hasExtractions?: boolean
  status?: 'all' | 'active' | 'idle'
  sort?: 'recent' | 'injections' | 'helpful' | 'extracted' | 'turns'
  limit?: number
  offset?: number
  nowMs?: number
}

export interface ListSessionsResponse {
  namespace: string
  total: number
  limit: number
  offset: number
  projects: string[]
  summary: SessionListSummary
  sessions: SessionSummaryItem[]
}

export interface SessionTokenUsageSummary {
  inputTokens: number
  outputTokens: number
  totalTokens: number
  bySource: Record<string, number>
}

export type MeRecordPayload = Record<string, unknown> & {
  id: string
  type: RecordType
  title: string
  details: string | null
  createdAt: number
  updatedAt: number
}

export interface SessionExtractedRecordItem {
  relation: 'created' | 'updated'
  record: MeRecordPayload
}

export interface GetSessionDetailParams {
  teamStore?: Pick<TeamKnowledgeStore, 'loadSessionRecords'>
  db: Database
  namespace: string
  sessionId: string
  provider?: WireProvider
  maxEvents?: number
  maxExtractionRuns?: number
  nowMs?: number
}

export interface SessionDetailResponse {
  namespace: string
  session: SessionSummaryItem
  tokenUsage: SessionTokenUsageSummary
  eventsTruncated: boolean
  injectionEvents: SessionInjectionEventItem[]
  injectedMemories: SessionInjectedMemoryItem[]
  extractionRuns: ExtractionRunSummaryItem[]
  extractedRecords: SessionExtractedRecordItem[]
}

export interface CounterIncrementStore {
  incrementCountersInTx(db: Database, deltas: MemoryCounterDelta[]): string[]
  refreshVectorCacheMetadataForActiveIds?(db: Database, ids: readonly string[]): void
}

export interface SetManualSessionVerdictParams {
  db: Database
  store: CounterIncrementStore
  sessionId: string
  memoryId: string
  provider?: WireProvider
  verdict: MemoryVerdict | null
  nowMs?: number
}

export type SetManualSessionVerdictResult =
  | {
      ok: true
      sessionId: string
      provider: WireProvider
      memoryId: string
      autoVerdict: MemoryVerdict | null
      userVerdict: MemoryVerdict | null
      effectiveVerdict: MemoryVerdict | null
      usageDelta: -1 | 0 | 1
      sessionCounts: {
        helpfulCount: number
        unhelpfulCount: number
        ratedCount: number
      }
      recordStats: {
        retrievalCount: number
        usageCount: number
        usageRatio: number
      } | null
    }
  | {
      ok: false
      code: 'not_found' | 'ambiguous_provider'
      message: string
    }

export interface ApplyAutoSessionVerdictsParams {
  db: Database
  store: CounterIncrementStore
  sessionId: string
  provider: WireProvider
  project?: string | null
  cwd?: string | null
  memories: InjectedMemoryEntry[]
  helpfulIds: ReadonlySet<string>
  ratedAt: number
}

export interface ApplyAutoSessionVerdictsResult {
  teamUsageDeltas?: MemoryCounterDelta[]
  updatedCount: number
  usageDeltasApplied: number
  sessionCounts: {
    helpfulCount: number
    unhelpfulCount: number
    ratedCount: number
    uniqueInjectedCount: number
  }
}

export interface ExtractionRunTokenUsageSummary {
  inputTokens: number
  outputTokens: number
  totalTokens: number
  cacheCreationInputTokens: number
  cacheReadInputTokens: number
}

export interface ExtractionRunSummaryItem {
  runId: string
  sessionId: string
  provider: WireProvider | null
  client: ClientKind | null
  project: string | null
  timestamp: number
  status: ExtractionRunStatus
  recordCount: number
  createdCount: number
  updatedCount: number
  skippedCount: number
  failedCount: number
  durationMs: number
  isIncremental: boolean
  flushReason: ExtractionFlushReason | null
  skipReason: 'too_short' | 'no_records' | null
  firstPrompt: string | null
  error: ExtractionFailure | null
  tokenUsage: ExtractionRunTokenUsageSummary | null
}

export interface ExtractionRunDetailItem extends ExtractionRunSummaryItem {
  extractedRecordIds: string[]
  updatedRecordIds: string[]
  extractedRecords: ExtractionRecordSummary[]
}

export interface ListExtractionRunsOptions {
  sessionId?: string
  status?: 'all' | ExtractionRunStatus
  days?: 'all' | number
  limit?: number
  offset?: number
  inProgressCount?: number
  nowMs?: number
}

export interface ListExtractionRunsResponse {
  namespace: string
  total: number
  limit: number
  offset: number
  inProgressCount: number
  summary: {
    totalRuns: number
    completedRuns: number
    failedRuns: number
    skippedRuns: number
    totalCreated: number
    totalUpdated: number
    totalSkipped: number
    totalTokens: number
    avgDurationMs: number
  }
  runs: ExtractionRunSummaryItem[]
}

export interface ExtractionRunDetailResponse {
  namespace: string
  run: ExtractionRunDetailItem
  records: MeRecordPayload[]
}

export interface MaintenanceRunOperationResultItem {
  operation: string
  durationMs: number
  summary: Record<string, number>
  error?: string
  actions: MaintenanceAction[]
}

export interface MaintenanceRunSummaryItem {
  runId: string
  timestamp: number
  dryRun: boolean
  trigger: MaintenanceTrigger
  durationMs: number
  hasErrors: boolean
  operations: string[]
  summary: MaintenanceRunSummary
  results: MaintenanceRunOperationResultItem[]
}

export interface ListMaintenanceRunsOptions {
  limit?: number
  offset?: number
  running: boolean
  autoMaintenanceIntervalHours: number
}

export interface ListMaintenanceRunsResponse {
  namespace: string
  total: number
  limit: number
  offset: number
  running: boolean
  autoMaintenanceIntervalHours: number
  lastRunAt: number | null
  runs: MaintenanceRunSummaryItem[]
}

export interface OverviewKpis {
  activeMemories: number
  deprecatedMemories: number
  totalMemories: number
  memoriesAddedInWindow: number
  totalSessions: number
  sessionsInWindow: number
  helpedSessionsInWindow: number
  activeSessions: number
  injectionsInWindow: number
  memoriesInjectedInWindow: number
  avgRetrievalCount: number
  avgUsageCount: number
  helpfulnessRate: number | null
  sessionHelpfulnessRate: number | null
  ratedVerdictsInWindow: {
    helpful: number
    unhelpful: number
    pending: number
  }
  avgRetrievalMs: number
  tokensInWindow: {
    inputTokens: number
    outputTokens: number
    totalTokens: number
    cacheReadInputTokens: number
    cacheCreationInputTokens: number
  }
}

export interface OverviewBreakdowns {
  byType: Record<RecordType, number>
  byScope: Record<RecordScope, number>
  byProject: Array<{
    project: string
    memoryCount: number
    sessionCount: number
  }>
  byClient: {
    claudeCode: { sessions: number; injections: number }
    codex: { sessions: number; injections: number }
    antigravity: { sessions: number; injections: number }
  }
  tokensBySource: Record<
    string,
    {
      inputTokens: number
      outputTokens: number
      totalTokens: number
    }
  >
}

export interface OverviewTimeseriesPoint {
  date: string
  start: number
  activeMemories: number
  deprecatedMemories: number
  memoriesCreated: number
  injections: number
  memoriesInjected: number
  retrievalsEvaluated: number
  sessions: number
  extractions: number
  inputTokens: number
  outputTokens: number
  totalTokens: number
  helpfulnessRate: number | null
  snapshotSource: 'snapshot' | 'estimated'
}

export interface OverviewTopHelpfulItem {
  historyPreview?: MemoryRecord['historyPreview']
  id: string
  type: RecordType
  scope: RecordScope
  project: string | null
  summary: string
  retrievalCount: number
  usageCount: number
  usageRatio: number
  lastUsed: number
}

export interface RecentMemoryItem {
  historyPreview?: MemoryRecord['historyPreview']
  id: string
  type: RecordType
  scope: RecordScope
  project: string | null
  title: string
  details: string | null
  summary: string
  timestamp: number
  sourceSessionId: string | null
  retrievalCount: number
  usageCount: number
  usageRatio: number
}

export interface OverviewHealth {
  autoInject: boolean
  autoExtract: boolean
  inProgressExtractions: number
  maintenanceRunning: boolean
  lastExtractionAt: number | null
  lastMaintenanceAt: number | null
  warnings: ExtractionWarning[]
}

export interface GetMemoryOverviewParams {
  db: Database
  namespace: string
  settings: PersistedNamespaceSettings
  inProgressExtractions: number
  maintenanceRunning: boolean
  storeStats?: ExtendedMemoryStats
  days?: number
  topHelpfulLimit?: number
  nowMs?: number
}

export interface MemoryOverviewResponse {
  namespace: string
  generatedAt: number
  days: number
  kpis: OverviewKpis
  breakdowns: OverviewBreakdowns
  timeseries: OverviewTimeseriesPoint[]
  topHelpful: OverviewTopHelpfulItem[]
  recentMemories: RecentMemoryItem[]
  recentSessions: SessionSummaryItem[]
  recentActiveSessions: SessionSummaryItem[]
  recentExtractions: ExtractionRunSummaryItem[]
  lastMaintenance: MaintenanceRunSummaryItem | null
  health: OverviewHealth
}

export interface RecordObservedSessionActivityParams {
  sessionId: string
  provider: WireProvider
  project?: string | null
  cwd?: string | null
  userTurnDelta: number
  /** Raw prompt candidate cleaned once inside `recordObservedSessionActivity`. */
  firstPromptCandidate?: string | null
  /** Pre-cleaned human prompt preview (skips redundant re-cleaning when already extracted). */
  firstPrompt?: string | null
  nowMs: number
}

export interface RecordCompactionSessionHistoryParams {
  sessionId: string
  provider: WireProvider
  project?: string | null
  cwd?: string | null
  nowMs: number
  newEpoch?: number
}

export interface RecordSessionInjectionMatchInput {
  id: string
  type?: RecordType | string | null
  snippet?: string | null
  verdictSnippet?: string | null
  similarity?: number | null
  keywordMatch?: boolean
  score?: number | null
}

export interface RecordSessionInjectionEventParams {
  sessionId: string
  provider: WireProvider
  compactionEpoch: number
  project?: string | null
  cwd?: string | null
  kind: 'prompt' | 'failure'
  status: InjectionStatus
  pipeline: string
  triggerPreview?: string | null
  firstPromptCandidate?: string | null
  abstainReason?: string | null
  stage1Candidates?: number
  bm25Hits?: number
  vectorHits?: number
  suppressedCount?: number
  rerankerCalled?: boolean
  rerankerAbstained?: boolean
  telemetry?: RetrievalTelemetry
  injectedCount: number
  contextChars: number
  totalMs: number
  matches?: RecordSessionInjectionMatchInput[]
  nowMs: number
}

export interface RecordExtractionSessionHistoryParams {
  sessionId: string
  provider: WireProvider
  project?: string | null
  cwd?: string | null
  extractedCountDelta: number
  timestamp: number
  succeeded: boolean
  firstPrompt?: string | null
}

export interface SessionHistoryKey {
  sessionId: string
  provider: WireProvider
}

export interface SessionHistoryMeta {
  project?: string | null
  cwd?: string | null
  firstPrompt?: string | null
  createdAt?: number
  activityAt: number
  bumpLastActivity?: boolean
  lastStatus?: string | null
  overwriteLastStatus?: boolean
  lastExtractedAt?: number | null
}

export interface SessionHistoryDeltas {
  turnCountDelta?: number
  minTurnCount?: number
  promptEvalCountDelta?: number
  injectionEventCountDelta?: number
  promptInjectionCountDelta?: number
  failureInjectionCountDelta?: number
  minInjectionEventCount?: number
  minPromptInjectionCount?: number
  minFailureInjectionCount?: number
  extractedCountDelta?: number
  extractionRunCountDelta?: number
  minCompactionCount?: number
  incrementCompaction?: boolean
}
