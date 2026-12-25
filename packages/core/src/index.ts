export type {
  BaseRecord,
  CommandRecord,
  ConflictVerdict,
  DiagnosticContextResult,
  DiagnosticQueryInfo,
  DiagnosticSearchResults,
  DiscoveryRecord,
  ErrorRecord,
  ExclusionReason,
  ExtractionFailure,
  ExtractionFlushReason,
  ExtractionRecordOutcome,
  ExtractionRecordSummary,
  ExtractionReview,
  ExtractionReviewIssue,
  ExtractionRun,
  HybridSearchParams,
  HybridSearchParamsBase,
  HybridSearchParamsWithDiagnostic,
  HybridSearchParamsWithoutDiagnostic,
  HybridSearchResult,
  InjectedMemoryEntry,
  InjectedMemoryVerdict,
  InjectionBudgetConfig,
  InjectionConfig,
  InjectionPromptEntry,
  InjectionReview,
  InjectionSessionRecord,
  InjectionStatus,
  MaintenanceAction,
  MaintenanceActionDetails,
  MaintenanceActionReviewItem,
  MaintenanceActionType,
  MaintenanceActionVerdict,
  MaintenanceAssessment,
  MaintenanceCandidateGroup,
  MaintenanceCandidateRecord,
  MaintenanceMergeRecord,
  MaintenanceOperationInfo,
  MaintenanceProgress,
  MaintenanceReview,
  MaintenanceRun,
  MaintenanceRunSummary,
  MaintenanceSettings,
  MaintenanceSettingsRecommendation,
  MaintenanceTrigger,
  MemoryRecord,
  MemoryStats,
  MemoryStatsSummary,
  MemoryWriteHintEvent,
  MissedMemory,
  ModelSettings,
  NearMissRecord,
  OperationResult,
  ProcedureRecord,
  RecordKind,
  RecordScope,
  TeamSourceRef,
  RecordType,
  RecordVolatility,
  Relation,
  RelationKind,
  RetrievalActivity,
  RetrievalActivityBucket,
  RetrievalActivityPeriod,
  RetrievalEvent,
  RetrievalSettings,
  ReviewRating,
  ScoredRecord,
  SearchResult,
  Settings,
  SettingsRecommendation,
  StatsSnapshot,
  SuppressionDiagnostic,
  SuppressionMode,
  TokenUsage,
  TokenUsageActivity,
  TokenUsageBucket,
  TokenUsageEvent,
  TokenUsageSource,
  WarningRecord,
  WarningSeverity
} from './types.js'

export {
  DEFAULT_LOCAL_EMBEDDING_DIM,
  DEFAULT_SERVER_EMBEDDING_DIM,
  EMBEDDING_DIM,
  ensureEmbeddingDim,
  truncateAndNormalizeMrl,
  type EmbeddingClient,
  type EmbeddingVector
} from './embeddings.js'

export {
  systemClock,
  type Clock,
  type CommandValidityChecker,
  type ConsolidationVerdictCache,
  type CoreToolDefinition,
  type CurrentnessVerdictCache,
  type IdGenerator,
  type LlmCompletionRequest,
  type LlmCompletionResponse,
  type LlmResponseMeta,
  type LlmSystemBlock,
  type LlmTransport,
  type MemoryBm25Store,
  type MemoryCounterDelta,
  type MemoryDeprecationStore,
  type MemoryFilterOptions,
  type MemoryIngestStore,
  type MemoryIterateStore,
  type MemoryLookupStore,
  type MemoryQueryStore,
  type MemoryRetrievalStore,
  type MemoryScalarPatch,
  type MemorySearchStore,
  type MemoryStore,
  type MemoryVectorStore,
  type MemoryWriteStore,
  type RetrievalEventSource,
  type SessionSuppressionStore,
  type TokenUsageRecorder,
  type TranscriptContextProvider,
  type TranscriptContextTurn,
  type VectorSimilarQuery,
  type VerdictCache
} from './ports.js'

export {
  completeWithTool,
  recordLlmUsage,
  type CompleteWithToolRequest,
  type CompleteWithToolResponse,
  type RecordLlmUsageParams
} from './llm-helpers.js'

export {
  fuseHybridSearchCandidates,
  interleaveKeywordBatches,
  matchesMemoryFilter,
  normalizeMemoryFilter,
  resolveHybridSearchConfig,
  type HybridKeywordCandidate,
  type HybridSearchFusionInput,
  type HybridSearchFusionOptions,
  type HybridVectorCandidate,
  type NormalizedMemoryFilter,
  type ResolvedHybridSearchConfig,
  type UnifiedMemoryFilterInput
} from './hybrid-search.js'

export {
  applyMemoryUpdateCore,
  deprecateMemoryCore,
  restoreMemoryCore,
  type ApplyMemoryUpdateDeps,
  type ApplyMemoryUpdateInput,
  type ApplyMemoryUpdateResult,
  type DeprecateMemoryDeps,
  type DeprecateMemoryInput,
  type DeprecateMemoryResult,
  type MemoryMutationErrorCode,
  type MemoryMutationFailure,
  type MemoryRecordResolution,
  type MemoryRecordResolver,
  type RestoreMemoryDeps,
  type RestoreMemoryInput,
  type RestoreMemoryResult
} from './record-mutations.js'

export {
  computeIncrementalStartIndex,
  type CoreToolCall,
  type CoreToolResult,
  type CoreTranscript,
  type CoreTranscriptEvent,
  type CoreTranscriptMessage,
  type CoreTranscriptTurn
} from './transcript-types.js'

export {
  CONTENT_MAX_LENGTH,
  EXACT_TEXT_MAX_LENGTH,
  SEARCH_TEXT_MAX_LENGTH,
  SIMILARITY_THRESHOLDS,
  SOURCE_EXCERPT_MAX_LENGTH,
  SOURCE_SESSION_ID_MAX_LENGTH
} from './constants.js'

export { buildExclusionReason, mergeNearMisses } from './diagnostics.js'

export {
  computeEntityIdf,
  normalizeEntities,
  normalizeEntity
} from './entities.js'

export {
  normalizeRelations,
  relationsSignature,
  upsertRelation,
  type RelationInput
} from './relations.js'

export {
  asBoolean,
  asConfidence,
  asInjectionStatus,
  asInteger,
  asNumber,
  asOutcome,
  asRecordType,
  asScope,
  asSeverity,
  asString,
  asStringArray,
  asTrimmedString,
  asVolatility,
  isPlainObject,
  isToolUseBlock,
  normalizeScope,
  unwrapSingleKeyPayload,
  type StringArrayOptions,
  type ToolUseBlock
} from './parsing.js'

export {
  buildToolCallParams,
  clampModelMaxTokens,
  computeMaxTokensWithThinkingHeadroom,
  getModelCapabilities,
  getModelMaxOutputTokens,
  supportsEffort,
  type ModelCapabilities,
  type ThinkingStyle,
  type ToolCallParams
} from './model-capabilities.js'

export {
  getPrimaryRecordText,
  getRecordFieldView,
  getRecordReviewFields,
  getRecordSearchableTextParts
} from './record-fields.js'

export {
  buildExtractionRecordSummaries,
  getRecordSummary,
  type ExtractionRecordOutcomeMetadata,
  type RecordSummaryOptions,
  type RecordSummarySource
} from './record-summary.js'

export { getRecordSchemaOneOf, getSchemaDescription, type ToolInputSchema } from './record-schema.js'

export {
  sanitizeRecordUpdates,
  type SanitizeRecordUpdatesOptions,
  type SanitizeRecordUpdatesResult
} from './record-updates.js'

export {
  ALL_SETTINGS_FIELDS,
  CURRENT_SETTINGS_VERSION,
  DEFAULT_MAINTENANCE_SETTINGS,
  DEFAULT_MODEL_SETTINGS,
  DEFAULT_RETRIEVAL_SETTINGS,
  DEFAULT_SETTINGS,
  HISTORICAL_DEFAULT_SETTINGS,
  KNOWN_SETTING_KEYS,
  MAINTENANCE_FIELDS,
  MAINTENANCE_GROUPS,
  MODEL_FIELDS,
  MODEL_OPTIONS,
  OPENAI_TEXT_EMBEDDING_3_THRESHOLD_DEFAULTS,
  RETRIEVAL_FIELDS,
  SECTION_SETTING_KEYS,
  SERVER_USER_EDITABLE_SETTING_KEYS,
  SETTING_RULES,
  buildSparseSettingsFile,
  coerceMaintenanceSettings,
  coerceModelSettings,
  coerceRetrievalSettings,
  coerceSettings,
  coerceSettingsByFields,
  diffSettingsOverrides,
  filterServerUserEditableSettings,
  isServerUserEditableSettingKey,
  normalizeSettingValue,
  offsetSimilarityThreshold,
  parseSettingNumber,
  resolveEmbeddingThresholdDefaults,
  validateNumericSetting,
  validateSettingValue,
  type BooleanSettingRule,
  type HistoricalDefaultSettings,
  type NumericSettingRule,
  type PersistedSettingsFile,
  type SettingKind,
  type SettingRule,
  type SettingValidationResult,
  type SettingsFieldDefinition,
  type SettingsGroupDefinition,
  type SettingsGroupMeta,
  type SettingsSection,
  type TextOption,
  type TextSettingRule
} from './settings-schema.js'

export {
  addTokenUsage,
  emptyTokenUsage,
  extractTokenUsage,
  hasTokenUsage
} from './token-usage.js'

export {
  applyToolUseDelta,
  finalizeToolUses,
  type ToolUseAccumulator
} from './anthropic-stream.js'

export {
  mutateToolUseNames,
  reverseToolNameForRequest,
  reverseToolNameTransform,
  transformOutboundOAuthToolsBody,
  transformSseEventToolNames,
  transformToolNameForOAuth
} from './oauth-tools.js'

export {
  buildCacheControl,
  type EphemeralCacheControl,
  type PromptCacheTtl
} from './prompt-cache.js'

export {
  BaseLogger,
  LOG_LEVELS,
  formatTimestamp,
  type LogLevel,
  type LogLineFormatter
} from './logger-base.js'

export {
  formatExtractionFailureSummary,
  getRunStatus,
  isExtractionRunFailure,
  isTrueExtractionFailure,
  type ExtractionRunStatus,
  type ExtractionRunStatusInput
} from './extraction-status.js'

export {
  formatStageTimings,
  type ExtractionTimingStage
} from './extraction-timings.js'

export {
  EXTRACTION_WARNING_THRESHOLDS,
  buildExtractionWarnings,
  collectExtractionWarnings,
  type ExtractionWarning,
  type ExtractionWarningKind,
  type ExtractionWarningOptions,
  type ExtractionWarningSeverity,
  type ExtractionWarningsPayload
} from './extraction-warnings.js'

export {
  DAY_MS,
  HOUR_MS,
  buildTimeBuckets,
  parseDateKeyUtc,
  startOfDayUtc,
  startOfWeekUtc,
  toDateKeyUtc,
  type TimeBucket,
  type TimeBucketPeriod
} from './time-buckets.js'

export {
  MEMORY_ID_PREFIX_LENGTH,
  buildCandidateRecord,
  buildExactText,
  buildRecordSnippet,
  buildSearchText,
  escapeFilterValue,
  getMemoryIdPrefix,
  isValidTableName,
  looksLikeCommand,
  normalizeExactText,
  normalizeStep,
  sanitizeRunId,
  sanitizeSessionId,
  stripRecordEmbedding,
  stripSearchResultEmbedding,
  truncateSnippet,
  truncateText,
  truncateTextWithMarker,
  truncateWithTail,
  withTimeout,
  type TimeoutResult
} from './shared.js'
export { redactSecrets, redactSecretValues } from './secret-redaction.js'

export {
  buildEmbeddingInput,
  coerceCompactionEpoch,
  getRecordCreatedTimestamp,
  getRecordEvidenceTimestamp,
  isSameScopeAndProject,
  isValidRecord,
  mergeRecords,
  needsEmbeddingRefresh,
  normalizeRecord,
  parseRecordFromRow,
  resolveProject,
  serializeRecord
} from './records.js'

export {
  MAX_REPO_PROJECT_CANDIDATES,
  extractGitRemoteSlug,
  extractRepoProjectCandidates,
  formatPortableProjectLabel,
  isCatchAllDirectory,
  isEphemeralWorktreePath,
  normalizePortableProject,
  resolveRepoProjectFromPath,
  type PortableProject,
  type RepoProjectCandidateOptions
} from './project-id.js'

export {
  GLOBAL_STATS_PROJECT_LABEL,
  createMemoryStatsAccumulator,
  emptyMemoryStatsSummary,
  finalizeMemoryStats,
  resolveStatsProjectKey,
  summarizeMemoryStats,
  type MemoryStatsAccumulator,
  type MemoryStatsFinalizeInput
} from './memory-stats.js'

export {
  appendRecentlyInjectedIds,
  coerceMemoryEntries,
  coerceSessionRecord,
  countPromptInjections,
  dedupeInjectedMemories
} from './session-ledger.js'

export {
  TASK_NOTIFICATION_PREFIX,
  isProvenTaskNotificationQueuedAttachment,
  isProvenTaskNotificationUserEntry,
  isTrailingBookkeepingEntry,
  isTrivialPrompt,
  type TaskNotificationTranscriptEntry
} from './stage0.js'

export {
  CONTEXT_PREAMBLE,
  LEGACY_CONTEXT_PREAMBLES,
  MAX_PROCEDURE_STEPS,
  SERVER_CONTEXT_PREAMBLE,
  buildContext,
  buildContextPreamble,
  dedupeAndTrim,
  defaultProjectLabel,
  estimateTokens,
  extractCommandSignals,
  extractErrorSignals,
  extractSignalsFromPrompt,
  formatProvenanceLabel,
  formatRecordForTool,
  formatRecordSnippet,
  formatRelativeAge,
  formatSearchResultForTool,
  stripNoiseWords,
  type BuildContextBaseOptions,
  type BuildContextOptions,
  type ContextBuildResult,
  type ContextSignals,
  type DiagnosticBuildContextOptions,
  type PromptSignals,
  type StandardBuildContextOptions
} from './context.js'

export {
  MIN_EXACT_RECURRENCE_CHARS,
  extractFailureSignature,
  extractRecordFailureNeedle,
  lookupFailureMemoriesCore,
  normalizeFailureText,
  type FailureEventPayload,
  type FailureLookupResult,
  type FailureSignature,
  type LookupFailureMemoriesInput
} from './failure-lookup.js'

export {
  UNIFIED_SEMANTIC_WEIGHT,
  computeSmoothedUtility,
  computeUnifiedScore,
  cosineSimilarity,
  maxCosineSimilarity,
  searchRankedCandidates,
  sortByScore,
  type RankedCandidateSearchOptions,
  type RankedCandidateSearchResult,
  type UnifiedScoreBreakdown,
  type UnifiedScoreInputs
} from './ranked-search.js'

export {
  MAX_RERANK_CONTEXT_TURNS,
  MAX_RERANK_PROMPT_CHARS,
  MAX_RERANK_TOOL_CANDIDATE_INDEX,
  MAX_RERANK_TURN_CHARS,
  RERANK_SYSTEM_PROMPT,
  buildRerankInputSnapshot,
  buildRerankTool,
  formatRerankUserPrompt,
  formatCandidateProvenance,
  rerankRetrievedCandidatesCore,
  type RerankCandidatesRequest,
  type RerankCandidatesResult,
  type RerankFailureMeta,
  type RerankInputSnapshot
} from './retrieval-reranker.js'

export {
  SHARED_SCOPE_MIN_SIMILARITY,
  assignTieAwareDenseRanks,
  applyMMR,
  applyRecentlyInjectedSuppression,
  computeEmbeddingTimeoutMs,
  extractFallbackKeywords,
  retrieveContextCore,
  type CoreRetrievalDeps,
  type CoreRetrievalInput,
  type MMRDiagnosticResult,
  type RerankCaptureCandidate,
  type RerankCaptureData,
  type RetrievalDiagnostics,
  type RetrievalEmbedOutcome,
  type RetrievalRequest,
  type RetrievalRerankOutcome,
  type RetrievalResult,
  type RetrievalStageBudgets,
  type RetrievalTelemetry,
  type SuppressionResult
} from './retrieval.js'

export {
  MAX_EARLIER_SESSION_RECORDS,
  MAX_ERROR_TOOL_RESULT_CHARS,
  MAX_TOOL_INPUT_CHARS,
  MAX_TOOL_RESULT_CHARS,
  NEW_EVENTS_BOUNDARY_MARKER,
  buildExtractionSystemPrompt,
  buildMemoryWriteHintSection,
  coerceExtractionResult,
  compactToolResultForExtraction,
  extractRecordsCore,
  getEarlierSessionRecords,
  formatTranscript,
  deriveUserPartsView,
  isStandaloneVardePeerMessage,
  peelClaudeSkillExpansion,
  parsePromptTooLong,
  rateInjectedMemoriesCore,
  sanitizeExtractionFailure,
  stripStandaloneWrappersForView,
  stripVardeWrappersForPreview,
  validateHelpfulIdsInput,
  type CoerceExtractionOptions,
  type ExtractRecordsDeps,
  type ExtractRecordsResult,
  type ExtractionContext,
  type ExtractionSystemPromptOptions,
  type HelpfulIdsValidation,
  type HelpfulSummaryStyle,
  type RateInjectedMemoriesDeps
} from './extract.js'

export {
  CROSS_SCOPE_RECONCILE_THRESHOLD,
  TEAM_ARCHITECTURE_NEIGHBOR_LIMIT,
  RECONCILE_SYSTEM_PROMPT,
  analyzeTeamRecordReconciliation,
  isTeamArchitectureRecord,
  describeRecordForReconcile,
  reconcileIncomingRecordCore,
  sanitizeMergedUpdates,
  selectReconcileTarget,
  type NeighborCandidate,
  type TeamRecordReview,
  type ReconcileIncomingRecordDeps,
  type SanitizeMergedUpdatesOptions,
  type WriteReconciliationAction,
  type WriteReconciliationResult
} from './write-reconciliation.js'

export {
  applyUsageCounters,
  buildUpdates,
  deriveUsageDelta,
  ingestExtractedRecords,
  type IngestExtractedRecordsDeps,
  type IngestExtractedRecordsInput,
  type IngestExtractedRecordsResult,
  type IngestExtractedRecordsSettings,
  type PostSessionRecordOutcome
} from './ingest.js'

export {
  CONFLICT_ADJUDICATION_MAX_TOKENS,
  CONFLICT_ADJUDICATION_PROMPT,
  CONFLICT_ADJUDICATION_TOOL,
  CONFLICT_ADJUDICATION_TOOL_NAME,
  CONSOLIDATION_VERIFICATION_MAX_TOKENS,
  CONSOLIDATION_VERIFICATION_PROMPT,
  CONSOLIDATION_VERIFICATION_TOOL,
  CONSOLIDATION_VERIFICATION_TOOL_NAME,
  CURRENTNESS_MAX_TOKENS,
  CURRENTNESS_PROMPT,
  CURRENTNESS_TOOL,
  CURRENTNESS_TOOL_NAME,
  GLOBAL_PROMOTION_MAX_TOKENS,
  GLOBAL_PROMOTION_PROMPT,
  WARNING_SYNTHESIS_MAX_TOKENS,
  WARNING_SYNTHESIS_PROMPT,
  WARNING_SYNTHESIS_TOOL,
  WARNING_SYNTHESIS_TOOL_NAME,
  buildGeneralizationInput,
  coerceBoolean,
  extractJsonObject,
  extractResponseText
} from './maintenance/prompts.js'

export {
  CONSOLIDATION_VERIFIER_POLICY_VERSION,
  CURRENTNESS_VERIFIER_POLICY_VERSION,
  buildConsolidationDurableContentHash,
  buildConsolidationVerdictKey,
  buildConsolidationVerdictKeyFromMemberIds,
  buildCurrentnessDurableContentHash,
  buildCurrentnessVerdictKey,
  buildCurrentnessVerdictKeyFromMemberIds,
  coerceConsolidationNoMergeVerdict,
  coerceCurrentnessNoChangeVerdict,
  isValidConsolidationNoMergeVerdict,
  isValidCurrentnessNoChangeVerdict,
  normalizeVerdictMemberIds,
  sha256Hex,
  type ConsolidationNoMergeVerdict,
  type ConsolidationVerdictMode,
  type CurrentnessNoChangeVerdict
} from './maintenance/verdicts.js'

export {
  QUERY_PAGE_SIZE,
  findGlobalCandidatesCore,
  findLowUsageHighRetrievalCore,
  findLowUsageRecordsCore,
  findStaleRecordsCore,
  findStaleUnusedRecordsCore,
  isRecordTtlExpired,
  isValidEmbedding,
  resolveEffectiveTtlDays,
  type ValidityResult
} from './maintenance/scans.js'

export {
  GLOBAL_PROMOTION_MIN_CONFIDENCE,
  WARNING_SYNTHESIS_DEDUP_THRESHOLD,
  checkGlobalPromotionCore,
  findWarningCandidatesCore,
  isConfidenceSufficient,
  markDeprecatedCore,
  promoteToGlobalCore,
  runWarningSynthesisCore,
  synthesizeWarningCore,
  type GlobalPromotionResult,
  type RunWarningSynthesisDeps,
  type WarningCandidate,
  type WarningSynthesisAction,
  type WarningSynthesisResult
} from './maintenance/operations.js'

export {
  CROSS_TYPE_PRIORITY,
  consolidateClusterCore,
  findCrossTypeClustersCore,
  findSimilarClustersCore,
  llmVerifyConsolidationCore,
  pickConsolidationFallback,
  resolveMergeGroups,
  type ConsolidationCluster,
  type ConsolidationClusterMember,
  type ConsolidationMergeGroup,
  type ConsolidationResult,
  type ConsolidationVerificationResult
} from './maintenance/consolidation.js'

export {
  findNewConflictsCore,
  resolveConflictWithLLMCore,
  runConflictResolutionCore,
  type ConflictAdjudicationVerdict,
  type ConflictMaintenanceAction,
  type ConflictPair,
  type RunConflictResolutionDeps
} from './maintenance/conflicts.js'

export type {
  MaintenanceRunResult,
  ProgressCallback
} from './maintenance/runners/types.js'

export {
  aggregateResults,
  hasMaintenanceRunErrors,
  hasOperationErrors,
  applyActionWithDryRun,
  buildAction,
  buildActionFromRecord,
  buildDeprecatedRecordsById,
  buildErrorResult,
  buildResult,
  emptyMaintenanceRunSummary,
  normalizeOperations,
  sumOperationDurations,
  toErrorMessage
} from './maintenance/runners/shared.js'

export {
  runConsolidationCore,
  runCrossTypeConsolidationCore,
  type RunConsolidationDeps
} from './maintenance/runners/consolidation-runners.js'

export {
  runCurrentnessCheckCore,
  type RunCurrentnessCheckDeps
} from './maintenance/runners/currentness-runner.js'

export {
  runLowUsageCheckCore,
  runLowUsageDeprecationCore,
  runStaleCheckCore,
  runStaleUnusedDeprecationCore,
  type DeprecationRunnerDeps
} from './maintenance/runners/deprecation-runners.js'

export {
  runEntityOverlapDiscoveryCore,
  type RunEntityOverlapDeps
} from './maintenance/runners/entities.js'

export {
  runGlobalPromotionCore,
  type RunGlobalPromotionDeps
} from './maintenance/runners/promotion-runner.js'

export {
  classifyQualityDeprecationCandidate,
  runQualityDeprecationCore,
  type QualityMatch,
  type RunQualityDeprecationDeps
} from './maintenance/runners/quality-deprecation-runner.js'

export {
  runRelationDiscoveryCore,
  type RunRelationDiscoveryDeps
} from './maintenance/runners/relations.js'

export { runWarningSynthesisRunnerCore } from './maintenance/runners/warning-synthesis-runner.js'

export {
  TEAM_RECORD_ID_PREFIX, getTeamRecordContent, hasTeamKnowledgeInjection, isTeamRecord, isTeamRecordId,
  prepareTeamDocumentText, sanitizeTeamRecord, sanitizeTeamSourceTitle
} from './team-record.js'

export {
  analyzeDocumentForExtraction,
  chunkDocumentForExtraction,
  extractDocumentRecordsCore,
  normalizeTeamRecordInput,
  type DocumentExtractionChunk,
  type DocumentSection,
  type ExtractDocumentRecordsInput,
  type TeamDraftRecord
} from './document-extract.js'

export { TEAM_SOURCE_KINDS, TEAM_SOURCE_STATUSES, type TeamSourceMetadata } from './types.js'
