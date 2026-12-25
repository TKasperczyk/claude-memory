export type RecordType = 'command' | 'error' | 'discovery' | 'procedure' | 'warning'
export type RecordKind = 'personal' | 'team'

export const TEAM_SOURCE_KINDS = ['guide', 'reference', 'design', 'chat', 'notes'] as const
export const TEAM_SOURCE_STATUSES = ['current', 'historical', 'superseded'] as const
export interface TeamSourceMetadata {
  sourceUpdatedAt?: number
  sourceKind?: typeof TEAM_SOURCE_KINDS[number]
  sourceStatus?: typeof TEAM_SOURCE_STATUSES[number]
}

export interface TeamSourceRef extends TeamSourceMetadata {
  id: string
  title: string
  url?: string
  section?: string
  revision?: number
}

export type RecordScope = 'global' | 'environment' | 'project'
export type RecordVolatility = 'stable' | 'evolving' | 'ephemeral'
export type RelationKind = 'relates_to' | 'supersedes' | 'shares_entity'

export interface Relation {
  targetId: string
  kind: RelationKind
  weight: number
  createdAt: string
  lastReinforcedAt: string
  reinforcementCount: number
}

export interface BaseRecord {
  id: string
  type: RecordType
  kind?: RecordKind
  teamSource?: TeamSourceRef
  scope?: RecordScope
  timestamp?: number
  /** Initial persistence timestamp (ms). Never advances on edits, reconciliation, or synthesis. */
  createdAt?: number
  /** Latest independent grounded observation/reconfirmation timestamp (ms). Preserved on manual edits and consolidation synthesis. */
  observedAt?: number
  sourceSessionId?: string
  /** Compaction epoch in `sourceSessionId` when this record was extracted/updated. */
  sourceCompactionEpoch?: number
  sourceExcerpt?: string
  /** Display copy only. Never replaces the source fields used by retrieval. */
  historyPreview?: { topic: string; detail: string }
  project?: string
  successCount?: number
  failureCount?: number
  retrievalCount?: number
  usageCount?: number
  lastRetrievedAt?: number
  lastUsed?: number
  deprecated?: boolean
  deprecatedAt?: number
  deprecatedReason?: string
  supersedingRecordId?: string
  generalized?: boolean
  lastGeneralizationCheck?: number
  lastGlobalCheck?: number
  lastConsolidationCheck?: number
  lastCrossTypeConsolidationCheck?: number
  lastConflictCheck?: number
  lastCurrentnessCheck?: number
  lastWarningSynthesisCheck?: number
  embedding?: number[]
  /** UUID of a prior memory that this record supersedes/invalidates */
  supersedes?: string
  relations?: Relation[]
  /** Normalized entity anchors (file paths, hostnames, services, tools, projects) extracted from record content */
  entities?: string[]
  /** Durability class: stable invariants, evolving workflow/config, or ephemeral workarounds */
  volatility?: RecordVolatility
  /** Optional expiry horizon in days (primarily for ephemeral/time-bounded records) */
  ttlDays?: number
}

export interface CommandRecord extends BaseRecord {
  type: 'command'
  command: string
  exitCode: number
  truncatedOutput?: string
  context: {
    project: string
    cwd: string
    intent: string
  }
  outcome: 'success' | 'failure' | 'partial'
  resolution?: string
}

export interface ErrorRecord extends BaseRecord {
  type: 'error'
  errorText: string
  errorType: string
  cause?: string
  resolution: string
  context: {
    project: string
    file?: string
    tool?: string
  }
}

export interface DiscoveryRecord extends BaseRecord {
  type: 'discovery'
  what: string
  where: string
  evidence: string
  confidence: 'verified' | 'inferred' | 'tentative'
}

export interface ProcedureRecord extends BaseRecord {
  type: 'procedure'
  name: string
  steps: string[]
  context: {
    project?: string
  }
  prerequisites?: string[]
  verification?: string
}

export type WarningSeverity = 'caution' | 'warning' | 'critical'

export interface WarningRecord extends BaseRecord {
  type: 'warning'
  avoid: string
  useInstead: string
  reason: string
  severity: WarningSeverity
  sourceRecordIds?: string[]
  synthesizedAt?: number
}

export type MemoryRecord = CommandRecord | ErrorRecord | DiscoveryRecord | ProcedureRecord | WarningRecord

export interface MemoryStats {
  id: string
  retrievalCount: number
  usageCount: number
  successCount: number
  failureCount: number
}

export interface MemoryStatsSummary {
  total: number
  active?: number
  totalAll?: number
  byType: Record<string, number>
  byProject: Record<string, number>
  byScope: Record<string, number>
  avgRetrievalCount: number
  avgUsageCount: number
  avgUsageRatio: number
  deprecated: number
}

export interface StatsSnapshot extends MemoryStatsSummary {
  timestamp: number
}

export interface RetrievalEvent {
  id: string
  type?: RecordType
  timestamp: number
  groupId?: string
  coInjectedIds?: string[]
}

export type RetrievalActivityPeriod = 'day' | 'week'

export interface RetrievalActivityBucket {
  start: number
  end: number
  count: number
}

export interface RetrievalActivity {
  period: RetrievalActivityPeriod
  buckets: RetrievalActivityBucket[]
}

export type TokenUsageSource =
  | 'extraction'
  | 'haiku-query'
  | 'rerank'
  | 'reconcile'
  | 'usefulness-rating'
  | 'maintenance'
  | 'review'
  | 'chat'

export interface TokenUsageEvent {
  timestamp: number
  source: TokenUsageSource
  model: string
  sessionId?: string
  runId?: string
  inputTokens: number
  outputTokens: number
  cacheCreationInputTokens: number
  cacheReadInputTokens: number
}

export interface TokenUsageBucket {
  start: number
  end: number
  totalTokens: number
  inputTokens: number
  outputTokens: number
  cacheCreationInputTokens: number
  cacheReadInputTokens: number
}

export interface TokenUsageActivity {
  period: RetrievalActivityPeriod
  source: TokenUsageSource | 'all'
  buckets: TokenUsageBucket[]
}

export interface InjectedMemoryEntry {
  id: string
  snippet: string
  type?: RecordType
  injectedAt: number
  prompt?: string
  stats?: MemoryStats | null
  similarity?: number
  keywordMatch?: boolean
  score?: number
  /** Sticky per-session exclusion set when this injected snippet triggered a provider refusal. */
  refusalExcluded?: boolean
}

export type InjectionStatus = 'injected' | 'no_matches' | 'empty_prompt' | 'trivial_prompt' | 'timeout' | 'error'

export interface InjectionPromptEntry {
  text: string
  timestamp: number
  status: InjectionStatus
  memoryCount: number
}

export interface InjectionSessionRecord {
  sessionId: string
  createdAt: number
  lastActivity: number
  cwd?: string
  memories: InjectedMemoryEntry[]
  memoriesRaw?: InjectedMemoryEntry[]
  prompts?: InjectionPromptEntry[]
  promptCount?: number
  injectionCount?: number
  lastStatus?: InjectionStatus
  hasReview?: boolean
  recentlyInjectedIds?: string[]
  previousPromptEmbedding?: number[] | null
  lastPromptAt?: string
  retrievalStateVersion?: number
  retrievalCounted?: boolean
  countedMemoryCount?: number
  ratedMemoryCount?: number
  ratedMemoryIds?: string[]
}

export interface MemoryWriteHintEvent {
  sessionId: string
  timestamp: number
  name: string
  description?: string
  nativeMemoryType?: string
  toolUseId?: string
  content?: string
  contentTruncated?: boolean
}

export type SuppressionMode = 'hard' | 'soft'

export interface SuppressionDiagnostic {
  suppressed: true
  mode: SuppressionMode
  originalScore: number
}

export interface SearchResult {
  record: MemoryRecord
  score: number
  similarity: number
  keywordMatch: boolean
  bm25Score?: number
  /** Zero-based dense rank within the keyword index that produced this hit. */
  bm25Rank?: number
  suppression?: SuppressionDiagnostic
  via?: {
    parentId: string
    kind: RelationKind
    hop: number
  }
}

export type HybridSearchResult = SearchResult
export type ScoredRecord = SearchResult

export interface ExclusionReason {
  reason:
    | 'score_below_threshold'
    | 'similarity_below_threshold'
    | 'semantic_only_score_below_threshold'
    | 'mmr_diversity_penalty'
    | 'exceeded_max_records'
    | 'exceeded_token_budget'
    | 'recently_injected_suppression'
    | 'rerank_abstained'
  threshold: number
  actual: number
  gap: number
  similarTo?: string
  similarityScore?: number
  rank?: number
  projectedTokens?: number
}

export interface NearMissRecord {
  record: ScoredRecord
  exclusionReasons: ExclusionReason[]
}

export interface RetrievalSettings {
  minSemanticSimilarity: number
  minScore: number
  minSemanticOnlyScore: number
  maxRecords: number
  maxTokens: number
  mmrLambda: number
  usageRatioWeight: number
  keywordBonus: number
  enableTopicSuppression: boolean
  topicChangeThreshold: number
  recentlyInjectedWindow: number
  suppressionMode: SuppressionMode
  suppressionPenalty: number
  stage1MinSimilarity: number
  rerankCandidateLimit: number
  rerankMaxRecords: number
  rerankTimeoutMs: number
  enableWarmDaemon: boolean
  maxRelationsPerRecord: number
  maxKeywordQueries: number
  maxKeywordErrors: number
  maxKeywordCommands: number
  prePromptTimeoutMs: number
  maxSemanticQueryChars: number
  projectMatchBonus: number
}

export interface MaintenanceSettings {
  staleDays: number
  lowUsageMinRetrievals: number
  lowUsageRatioThreshold: number
  lowUsageHighRetrievalMin: number
  staleUnusedDays: number
  consolidationSearchLimit: number
  consolidationMaxClusterSize: number
  consolidationThreshold: number
  consolidationRecheckDays: number
  consolidationNoMergeBackoffDays: number
  currentnessRecheckDays: number
  currentnessNoChangeBackoffDays: number
  crossTypeConsolidationThreshold: number
  enableConsolidationLlmVerification: boolean
  conflictSimilarityThreshold: number
  conflictCheckBatchSize: number
  globalPromotionBatchSize: number
  globalPromotionRecheckDays: number
  globalPromotionMinSuccessCount: number
  globalPromotionMinUsageRatio: number
  globalPromotionMinRetrievalsForUsageRatio: number
  warningClusterSimilarityThreshold: number
  warningClusterLimit: number
  warningSynthesisMinFailures: number
  warningSynthesisBatchSize: number
  warningSynthesisRecheckDays: number
  procedureStepCheckCount: number
  enableMemoryWriteHints: boolean
  extractionMinTokens: number
  maxTranscriptChars: number
  extractionDedupThreshold: number
  enableWriteReconciliation: boolean
  writeReconciliationThreshold: number
  reviewSimilarThreshold: number
  reviewDuplicateWarningThreshold: number
  extractionLogRetentionDays: number
  maintenanceRunRetentionDays: number
  autoMaintenanceIntervalHours: number
  autoUpdateIntervalHours: number
  autoRebuildEnabled: boolean
  extractionContextOverlapTurns: number
  idleSessionSweepHours: number
}

export interface ModelSettings {
  extractionModel: string
  maintenanceModel: string
  reviewModel: string
  chatModel: string
}

export type Settings = RetrievalSettings & MaintenanceSettings & ModelSettings

export type ExtractionRecordOutcome = 'inserted' | 'updated' | 'skipped' | 'failed'

export interface ExtractionRecordSummary {
  id: string
  type: RecordType
  summary: string
  timestamp?: number
  outcome?: ExtractionRecordOutcome
  storedRecordId?: string
  dedupSimilarity?: number
  storeError?: string
}

export interface TokenUsage {
  inputTokens: number
  outputTokens: number
  cacheCreationInputTokens: number
  cacheReadInputTokens: number
}

export type ExtractionFailure =
  | { kind: 'api_error'; status?: number; code?: string; message: string; requestId?: string }
  | { kind: 'parse_error'; message: string }
  | { kind: 'max_tokens'; maxTokens: number }
  | { kind: 'no_auth'; message: string }
  | { kind: 'internal_error'; message: string }

export type ExtractionFlushReason = 'compaction' | 'idle' | 'marathon'

export interface ExtractionRun {
  runId: string
  sessionId: string
  transcriptPath: string
  timestamp: number
  recordCount: number
  parseErrorCount: number
  skippedRecordCount?: number
  failedRecordCount?: number
  extractedRecordIds: string[]
  updatedRecordIds?: string[]
  extractedRecords?: ExtractionRecordSummary[]
  duration: number
  firstPrompt?: string
  tokenUsage?: TokenUsage
  extractedEventCount?: number
  isIncremental?: boolean
  isReExtract?: boolean
  flushReason?: ExtractionFlushReason
  hasRememberMarker?: boolean
  memoryWriteHints?: MemoryWriteHintEvent[]
  supersedesMissing?: number
  skipReason?: 'too_short' | 'no_records'
  error?: ExtractionFailure
}

export interface ExtractionReviewIssue {
  recordId?: string
  type: 'inaccurate' | 'partial' | 'hallucinated' | 'missed' | 'duplicate'
  severity: 'critical' | 'major' | 'minor'
  description: string
  evidence: string
  suggestedFix?: string
}

export type ReviewRating = 'good' | 'mixed' | 'poor'

export interface ExtractionReview {
  runId: string
  reviewedAt: number
  overallRating: ReviewRating
  accuracyScore: number
  issues: ExtractionReviewIssue[]
  summary: string
  model: string
  durationMs: number
}

export interface InjectedMemoryVerdict {
  id: string
  snippet: string
  verdict: 'relevant' | 'partially_relevant' | 'irrelevant' | 'unknown'
  reason: string
}

export interface MissedMemory {
  id: string
  snippet: string
  reason: string
}

export interface InjectionReview {
  sessionId: string
  prompt: string
  reviewedAt: number
  overallRating: ReviewRating
  relevanceScore: number
  injectedVerdicts: InjectedMemoryVerdict[]
  missedMemories: MissedMemory[]
  summary: string
  model: string
  durationMs: number
}

export type MaintenanceAssessment = ReviewRating
export type MaintenanceActionVerdict = 'correct' | 'questionable' | 'incorrect'
export type SettingsRecommendation = 'too_aggressive' | 'too_lenient' | 'appropriate'

export interface MaintenanceActionReviewItem {
  recordId?: string
  action: MaintenanceActionType
  snippet: string
  verdict: MaintenanceActionVerdict
  reason: string
}

export interface MaintenanceSettingsRecommendation {
  setting: string
  currentValue: string | number
  recommendation: SettingsRecommendation
  suggestedValue?: string | number
  reason: string
}

export interface MaintenanceReview {
  resultId: string
  operation: string
  dryRun: boolean
  reviewedAt: number
  overallRating: ReviewRating
  assessmentScore: number
  actionVerdicts: MaintenanceActionReviewItem[]
  settingsRecommendations: MaintenanceSettingsRecommendation[]
  summary: string
  model: string
  durationMs: number
}

export type MaintenanceActionType = 'deprecate' | 'update' | 'merge' | 'promote' | 'suggestion'
export type ConflictVerdict = 'deprecate_existing' | 'deprecate_candidate' | 'keep_both'

export interface MaintenanceMergeRecord {
  id: string
  snippet: string | null
}

export interface MaintenanceActionDetails {
  keptId?: string
  deprecatedIds?: string[]
  deprecatedRecords?: MaintenanceMergeRecord[]
  before?: string
  after?: string
  newerId?: string
  verdict?: ConflictVerdict
  candidateId?: string
  existingId?: string
  similarity?: number
  action?: 'new' | 'edit'
  targetFile?: string
  diff?: string
  decisionReason?: string
  [key: string]: unknown
}

export interface MaintenanceAction {
  type: MaintenanceActionType
  recordId?: string
  snippet: string
  reason: string
  details?: MaintenanceActionDetails
}

export interface MaintenanceCandidateRecord {
  id: string
  type: RecordType
  snippet: string
  reason: string
  details?: Record<string, number | string | boolean>
}

export interface MaintenanceCandidateGroup {
  id: string
  label: string
  reason?: string
  records: MaintenanceCandidateRecord[]
}

export interface MaintenanceOperationInfo {
  key: string
  label: string
  description: string
  allowExecute: boolean
}

export interface MaintenanceProgress {
  current: number
  total: number
  message?: string
}

export interface OperationResult {
  operation: string
  dryRun: boolean
  actions: MaintenanceAction[]
  summary: Record<string, number>
  candidates: MaintenanceCandidateGroup[]
  duration: number
  error?: string
}

export type MaintenanceTrigger = 'cli' | 'dashboard' | 'auto'

export interface MaintenanceRunSummary {
  totalActions: number
  totalDeprecated: number
  totalUpdated: number
  totalMerged: number
  totalPromoted: number
  totalSuggestions: number
  operationsRun: number
  operationsFailed: number
}

export interface MaintenanceRun {
  runId: string
  timestamp: number
  dryRun: boolean
  trigger: MaintenanceTrigger
  operations: string[]
  results: OperationResult[]
  summary: MaintenanceRunSummary
  duration: number
  hasErrors: boolean
}

export interface InjectionBudgetConfig {
  maxRecords: number
  maxTokens: number
}

export interface InjectionConfig {
  injection: InjectionBudgetConfig
}

export interface HybridSearchParamsBase {
  query: string
  /** Keyword needles used instead of `query` for keyword matching. */
  keywordQueries?: string[]
  limit?: number
  project?: string
  ancestorProjects?: string[]
  linkedWorkspaces?: string[]
  /** When true and project is absent (catch-all cwd), restrict to global + environment scopes only. */
  onlySharedScopes?: boolean
  includeGlobal?: boolean
  type?: RecordType
  types?: RecordType[]
  excludeDeprecated?: boolean
  /** Strict causal upper bound: only match records with timestamp < maxTimestamp. */
  maxTimestamp?: number
  embedding?: number[] | Float32Array
  vectorWeight?: number
  keywordWeight?: number
  minSimilarity?: number
  minScore?: number
  usageRatioWeight?: number
  vectorLimit?: number
  keywordLimit?: number
  includeEmbeddings?: boolean
  signal?: AbortSignal
}

export type HybridSearchParamsWithDiagnostic = HybridSearchParamsBase & {
  diagnostic: true
}

export type HybridSearchParamsWithoutDiagnostic = HybridSearchParamsBase & {
  diagnostic?: false | undefined
}

export type HybridSearchParams =
  | HybridSearchParamsWithDiagnostic
  | HybridSearchParamsWithoutDiagnostic

export interface DiagnosticQueryInfo {
  semanticQuery: string
  keywordQueries: string[]
  effectivePrompt: string
  haikuUsed: boolean
}

export interface DiagnosticSearchResults {
  qualified: ScoredRecord[]
  nearMisses: NearMissRecord[]
  queryInfo?: DiagnosticQueryInfo
}

export interface DiagnosticContextResult {
  context: string
  injectedRecords: ScoredRecord[]
  exclusions: NearMissRecord[]
}
