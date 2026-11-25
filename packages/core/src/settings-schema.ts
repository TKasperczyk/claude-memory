import type { MaintenanceSettings, ModelSettings, RetrievalSettings, Settings } from './types.js'
import { SIMILARITY_THRESHOLDS } from './constants.js'
import { isPlainObject } from './parsing.js'

export type SettingKind = 'int' | 'float' | 'bool' | 'text'
export type SettingsSection = 'retrieval' | 'maintenance' | 'models'

export type SettingsGroupMeta = {
  id: string
  label: string
  description?: string
  section: SettingsSection
}

export type TextOption = { value: string; label: string }

export type SettingsFieldDefinition<K extends keyof Settings = keyof Settings> = {
  key: K
  label: string
  description: string
  step?: number
  min?: number
  max?: number
  kind: SettingKind
  default: Settings[K]
  group: SettingsGroupMeta
  options?: TextOption[]
  allowCustom?: boolean
}

export type SettingsGroupDefinition = SettingsGroupMeta & {
  fields: SettingsFieldDefinition[]
}

export type NumericSettingRule = { kind: 'int' | 'float'; min?: number; max?: number }
export type BooleanSettingRule = { kind: 'bool' }
export type TextSettingRule = { kind: 'text'; options?: string[]; allowCustom?: boolean }
export type SettingRule = NumericSettingRule | BooleanSettingRule | TextSettingRule

const RETRIEVAL_GROUPS = {
  similarity: {
    id: 'similarity',
    label: 'Similarity thresholds',
    description: 'Drop low-scoring matches before ranking.',
    section: 'retrieval'
  },
  context: {
    id: 'context',
    label: 'Context limits',
    description: 'Cap the injected context size.',
    section: 'retrieval'
  },
  ranking: {
    id: 'ranking',
    label: 'Ranking weights',
    description: 'Balance relevance, diversity, and usage boosts.',
    section: 'retrieval'
  },
  suppression: {
    id: 'suppression',
    label: 'Topic suppression',
    description: 'Reduce repeated memories within a session until the topic changes.',
    section: 'retrieval'
  },
  relations: {
    id: 'relations',
    label: 'Relation expansion',
    description: 'Cascade retrieval through lightweight memory links.',
    section: 'retrieval'
  },
  haiku: {
    id: 'haiku',
    label: 'Haiku query generation',
    description: 'Use Haiku to resolve context-dependent queries.',
    section: 'retrieval'
  },
  query: {
    id: 'query',
    label: 'Query limits',
    description: 'Limit keyword and semantic query construction.',
    section: 'retrieval'
  },
  timeouts: {
    id: 'timeouts',
    label: 'Timeouts',
    description: 'Abort slow pre-prompt steps.',
    section: 'retrieval'
  }
} as const satisfies Record<string, SettingsGroupMeta>

const MAINTENANCE_GROUPS_META = {
  staleAge: {
    id: 'stale-age',
    label: 'Stale & age',
    description: 'Invalidate outdated records and verify procedures.',
    section: 'maintenance'
  },
  lowUsage: {
    id: 'low-usage',
    label: 'Low usage deprecation',
    description: 'Deprecate memories that are rarely helpful.',
    section: 'maintenance'
  },
  consolidation: {
    id: 'consolidation',
    label: 'Consolidation',
    description: 'Merge near-duplicate memories into a single record.',
    section: 'maintenance'
  },
  conflictResolution: {
    id: 'conflict-resolution',
    label: 'Conflict resolution',
    description: 'Compare new memories against existing knowledge.',
    section: 'maintenance'
  },
  currentness: {
    id: 'currentness',
    label: 'Currentness',
    description: 'Review evolving project-state discovery clusters.',
    section: 'maintenance'
  },
  globalPromotion: {
    id: 'global-promotion',
    label: 'Global promotion',
    description: 'Promote project memories to global scope.',
    section: 'maintenance'
  },
  warningSynthesis: {
    id: 'warning-synthesis',
    label: 'Warning synthesis',
    description: 'Generate warnings from repeated failure patterns.',
    section: 'maintenance'
  },
  extraction: {
    id: 'extraction',
    label: 'Extraction',
    description: 'Control when and how memories are extracted from sessions.',
    section: 'maintenance'
  },
  similarityThresholds: {
    id: 'similarity-thresholds',
    label: 'Similarity thresholds',
    description: 'Tune matching sensitivity across the system.',
    section: 'maintenance'
  },
  selfUpdate: {
    id: 'self-update',
    label: 'Self-update',
    description: 'Keep the compiled hooks current and optionally fast-forward this checkout.',
    section: 'maintenance'
  }
} as const satisfies Record<string, SettingsGroupMeta>

export const RETRIEVAL_FIELDS: SettingsFieldDefinition<keyof RetrievalSettings>[] = [
  {
    key: 'minSemanticSimilarity',
    label: 'Min semantic similarity',
    description: 'Drop semantic matches below this cosine similarity.',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: 0.65,
    group: RETRIEVAL_GROUPS.similarity
  },
  {
    key: 'minScore',
    label: 'Min hybrid score',
    description: 'Score threshold for all matches in hybrid retrieval (keyword and semantic). Only bypassed for keyword matches when embedding generation fails.',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: 0.45,
    group: RETRIEVAL_GROUPS.similarity
  },
  {
    key: 'minExpandedScore',
    label: 'Min expanded score',
    description: 'Score floor for memories added through relation expansion.',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: 0.45,
    group: RETRIEVAL_GROUPS.similarity
  },
  {
    key: 'minSemanticOnlyScore',
    label: 'Min semantic-only score',
    description: 'Score cutoff when only semantic search is used.',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: 0.65,
    group: RETRIEVAL_GROUPS.similarity
  },
  {
    key: 'semanticAnchorThreshold',
    label: 'Semantic anchor threshold',
    description: 'Require at least one candidate to reach this cosine similarity against the cleaned raw prompt before planned semantic matches are injected. If the raw anchor fails, only qualified raw-keyword matches survive. Set to 0 to disable.',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: 0.65,
    group: RETRIEVAL_GROUPS.similarity
  },
  {
    key: 'maxRecords',
    label: 'Max records',
    description: 'Maximum memories injected per prompt.',
    step: 1,
    min: 1,
    max: 20,
    kind: 'int',
    default: 8,
    group: RETRIEVAL_GROUPS.context
  },
  {
    key: 'maxTokens',
    label: 'Max tokens',
    description: 'Token budget for the injected context block.',
    step: 50,
    min: 1,
    max: 10000,
    kind: 'int',
    default: 4000,
    group: RETRIEVAL_GROUPS.context
  },
  {
    key: 'mmrLambda',
    label: 'MMR lambda',
    description: 'Balance relevance vs. diversity (1.0 = relevance).',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: 0.7,
    group: RETRIEVAL_GROUPS.ranking
  },
  {
    key: 'usageRatioWeight',
    label: 'Usage ratio weight',
    description: 'Post-gate rerank nudge for memories with strong Empirical-Bayes smoothed usefulness.',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: 0.05,
    group: RETRIEVAL_GROUPS.ranking
  },
  {
    key: 'keywordBonus',
    label: 'Keyword match bonus',
    description: 'Score boost for keyword matches, scaled by semantic similarity up to the minimum semantic threshold.',
    step: 0.01,
    min: 0,
    max: 0.5,
    kind: 'float',
    default: 0.08,
    group: RETRIEVAL_GROUPS.ranking
  },
  {
    key: 'projectMatchBonus',
    label: 'Project match bonus',
    description: 'Flat score boost for memories from the active project. Global memories are unaffected.',
    step: 0.01,
    min: 0,
    max: 0.3,
    kind: 'float',
    default: 0.05,
    group: RETRIEVAL_GROUPS.ranking
  },
  {
    key: 'enableTopicSuppression',
    label: 'Enable topic suppression',
    description: 'Track recently injected memories per session and suppress repeats until the prompt embedding indicates a topic change.',
    kind: 'bool',
    default: true,
    group: RETRIEVAL_GROUPS.suppression
  },
  {
    key: 'topicChangeThreshold',
    label: 'Topic change threshold',
    description: 'Cosine similarity below this value clears the session injection ledger. Default 0 keeps hard suppression active for the entire compaction epoch until PreCompact resets it.',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: 0,
    group: RETRIEVAL_GROUPS.suppression
  },
  {
    key: 'recentlyInjectedWindow',
    label: 'Recently injected window',
    description: 'Maximum number of injected memory IDs retained in the per-session ledger between compactions. Set to 0 to disable suppression.',
    step: 1,
    min: 0,
    max: 500,
    kind: 'int',
    default: 200,
    group: RETRIEVAL_GROUPS.suppression
  },
  {
    key: 'suppressionMode',
    label: 'Suppression mode',
    description: 'Hard excludes already-injected memories for the compaction epoch; soft keeps them but reduces their score.',
    kind: 'text',
    default: 'hard',
    options: [
      { value: 'soft', label: 'Soft' },
      { value: 'hard', label: 'Hard' }
    ],
    group: RETRIEVAL_GROUPS.suppression
  },
  {
    key: 'suppressionPenalty',
    label: 'Suppression penalty',
    description: 'Score multiplier penalty for soft suppression. A value of 0.5 halves the score.',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: 0.5,
    group: RETRIEVAL_GROUPS.suppression
  },
  {
    key: 'enableRelationExpansion',
    label: 'Enable relation expansion',
    description: 'Expand initial retrieval hits through stored memory relations before MMR ranking.',
    kind: 'bool',
    default: true,
    group: RETRIEVAL_GROUPS.relations
  },
  {
    key: 'maxRelationHops',
    label: 'Max relation hops',
    description: 'Maximum relation hops followed from direct retrieval hits.',
    step: 1,
    min: 0,
    max: 2,
    kind: 'int',
    default: 1,
    group: RETRIEVAL_GROUPS.relations
  },
  {
    key: 'maxRelationExpansions',
    label: 'Max relation expansions',
    description: 'Maximum related memories added before MMR ranking.',
    step: 1,
    min: 0,
    max: 20,
    kind: 'int',
    default: 5,
    group: RETRIEVAL_GROUPS.relations
  },
  {
    key: 'relationHopDecay',
    label: 'Relation hop decay',
    description: 'Score multiplier applied per relation hop.',
    step: 0.05,
    min: 0.1,
    max: 1,
    kind: 'float',
    default: 0.6,
    group: RETRIEVAL_GROUPS.relations
  },
  {
    key: 'maxRelationsPerRecord',
    label: 'Max relations per record',
    description: 'Maximum relates_to edges retained per memory; supersedes provenance edges are not capped.',
    step: 1,
    min: 0,
    max: 500,
    kind: 'int',
    default: 50,
    group: RETRIEVAL_GROUPS.relations
  },
  {
    key: 'enableEntityEdges',
    label: 'Enable entity edges',
    description: 'Follow shares_entity relations during relation expansion. When off, entity-overlap edges are ignored even if present.',
    kind: 'bool',
    default: false,
    group: RETRIEVAL_GROUPS.relations
  },
  {
    key: 'enableEntityKeywords',
    label: 'Enable entity keywords',
    description: 'Append entity-shaped needles extracted from the prompt (paths, hostnames, proper nouns) to keyword queries.',
    kind: 'bool',
    default: false,
    group: RETRIEVAL_GROUPS.relations
  },
  {
    key: 'fallbackKeywordSemanticFloor',
    label: 'Semantic floor for fallback keywords',
    description: 'Require non-signal candidates to meet minSemanticSimilarity. Only candidates that directly matched an error/command signal keep an exact-recall bypass.',
    kind: 'bool',
    default: true,
    group: RETRIEVAL_GROUPS.similarity
  },
  {
    key: 'enableHaikuRetrieval',
    label: 'Enable Haiku retrieval',
    description: 'Use Haiku to analyze conversation context and generate better queries.',
    kind: 'bool',
    default: false,
    group: RETRIEVAL_GROUPS.haiku
  },
  {
    key: 'haikuExpansionCount',
    label: 'Haiku expansion count',
    description: 'Number of distinct semantic query reformulations Haiku generates per retrieval. Set to 1 for the legacy single-query path.',
    step: 1,
    min: 1,
    max: 8,
    kind: 'int',
    default: 3,
    group: RETRIEVAL_GROUPS.haiku
  },
  {
    key: 'enablePostRetrievalRerank',
    label: 'Post-retrieval listwise reranker',
    description: 'Flip retrieval to Stage-1 fast local high-recall (BM25 FTS + single raw embedding) followed by a Stage-2 Haiku listwise reranker and abstention gate returning 0–3 high-confidence memories.',
    kind: 'bool',
    default: true,
    group: RETRIEVAL_GROUPS.haiku
  },
  {
    key: 'stage1MinSimilarity',
    label: 'Stage-1 recall similarity floor',
    description: 'Relaxed semantic similarity floor used by Stage-1 high-recall search before Stage-2 listwise reranking.',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: 0.45,
    group: RETRIEVAL_GROUPS.haiku
  },
  {
    key: 'rerankCandidateLimit',
    label: 'Reranker candidate pool size',
    description: 'Maximum deduplicated Stage-1 candidates sent to the Stage-2 listwise reranker.',
    step: 1,
    min: 3,
    max: 40,
    kind: 'int',
    default: 18,
    group: RETRIEVAL_GROUPS.haiku
  },
  {
    key: 'rerankMaxRecords',
    label: 'Reranker max injected records',
    description: 'Maximum high-confidence records the Stage-2 reranker may select (0–N, allowing clean abstention).',
    step: 1,
    min: 1,
    max: 10,
    kind: 'int',
    default: 3,
    group: RETRIEVAL_GROUPS.haiku
  },
  {
    key: 'rerankTimeoutMs',
    label: 'Reranker timeout (ms)',
    description: 'Timeout budget for the Stage-2 listwise reranker LLM call before falling back to strict local gating.',
    step: 100,
    min: 500,
    max: 15000,
    kind: 'int',
    default: 4000,
    group: RETRIEVAL_GROUPS.timeouts
  },
  {
    key: 'enableWarmDaemon',
    label: 'Use warm local daemon',
    description: 'Route hook lookups through a warm local Unix-socket daemon when running, with immediate direct fallback.',
    kind: 'bool',
    default: true,
    group: RETRIEVAL_GROUPS.timeouts
  },
  {
    key: 'maxKeywordQueries',
    label: 'Max keyword queries',
    description: 'Maximum keyword queries generated per retrieval.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 6,
    group: RETRIEVAL_GROUPS.query
  },
  {
    key: 'maxKeywordErrors',
    label: 'Max keyword errors',
    description: 'Max error patterns included as keyword queries.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 3,
    group: RETRIEVAL_GROUPS.query
  },
  {
    key: 'maxKeywordCommands',
    label: 'Max keyword commands',
    description: 'Max commands included as keyword queries.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 3,
    group: RETRIEVAL_GROUPS.query
  },
  {
    key: 'maxSemanticQueryChars',
    label: 'Max semantic query chars',
    description: 'Max characters allowed in the semantic query. Default 1200 prevents long pasted prompts from stalling local embedding models past the hook timeout.',
    step: 50,
    min: 1,
    kind: 'int',
    default: 1200,
    group: RETRIEVAL_GROUPS.query
  },
  {
    key: 'prePromptTimeoutMs',
    label: 'Pre-prompt timeout (ms)',
    description: 'Timeout for the entire pre-prompt hook. Must exceed haikuQueryTimeoutMs with enough headroom for embedding, LanceDB search, and MMR ranking (measured ~3-4s combined with per-needle keyword scans). The Claude Code hook ceiling is 15s.',
    step: 100,
    min: 1,
    kind: 'int',
    default: 10000,
    group: RETRIEVAL_GROUPS.timeouts
  },
  {
    key: 'haikuQueryTimeoutMs',
    label: 'Haiku query timeout (ms)',
    description: 'Timeout for Haiku query generation. Raised from 2500 to 5000 because Haiku can take 2-3s even without transcript context, and silent timeouts fall back to the raw prompt.',
    step: 100,
    min: 1,
    kind: 'int',
    default: 5000,
    group: RETRIEVAL_GROUPS.timeouts
  }
]

export const MAINTENANCE_FIELDS: SettingsFieldDefinition<keyof MaintenanceSettings>[] = [
  {
    key: 'staleDays',
    label: 'Stale days',
    description: 'Records unused for this many days are considered stale.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 90,
    group: MAINTENANCE_GROUPS_META.staleAge
  },
  {
    key: 'procedureStepCheckCount',
    label: 'Procedure step checks',
    description: 'Number of steps sampled for command validation in procedures.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 3,
    group: MAINTENANCE_GROUPS_META.staleAge
  },
  {
    key: 'extractionLogRetentionDays',
    label: 'Extraction log retention (days)',
    description: 'How long to keep extraction logs for review.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 14,
    group: MAINTENANCE_GROUPS_META.staleAge
  },
  {
    key: 'maintenanceRunRetentionDays',
    label: 'Maintenance run retention (days)',
    description: 'How long to keep maintenance run logs.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 30,
    group: MAINTENANCE_GROUPS_META.staleAge
  },
  {
    key: 'autoMaintenanceIntervalHours',
    label: 'Auto-maintenance interval (hours)',
    description: 'Hours between automatic maintenance runs after extraction. Set to 0 to disable.',
    step: 1,
    min: 0,
    max: 720,
    kind: 'int',
    default: 24,
    group: MAINTENANCE_GROUPS_META.extraction
  },
  {
    key: 'autoUpdateIntervalHours',
    label: 'Auto-update interval (hours)',
    description: 'Hours between git fetch attempts. Set to 0 to disable automatic pulls.',
    step: 1,
    min: 0,
    max: 720,
    kind: 'int',
    default: 24,
    group: MAINTENANCE_GROUPS_META.selfUpdate
  },
  {
    key: 'autoRebuildEnabled',
    label: 'Auto-rebuild compiled hooks',
    description: 'Rebuild dist when source or dependency inputs differ from the last successful build. Pulling is refused while this is disabled.',
    kind: 'bool',
    default: true,
    group: MAINTENANCE_GROUPS_META.selfUpdate
  },
  {
    key: 'lowUsageMinRetrievals',
    label: 'Min retrievals for ratio',
    description: 'Min retrievals before evaluating usage ratio.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 5,
    group: MAINTENANCE_GROUPS_META.lowUsage
  },
  {
    key: 'lowUsageRatioThreshold',
    label: 'Usage ratio threshold',
    description: 'Usage ratio below this triggers deprecation.',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: 0.1,
    group: MAINTENANCE_GROUPS_META.lowUsage
  },
  {
    key: 'lowUsageHighRetrievalMin',
    label: 'Zero-usage high retrievals',
    description: 'High retrieval threshold for zero-usage check.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 10,
    group: MAINTENANCE_GROUPS_META.lowUsage
  },
  {
    key: 'staleUnusedDays',
    label: 'Stale unused days',
    description: 'Deprecate memories older than this with zero usage.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 30,
    group: MAINTENANCE_GROUPS_META.lowUsage
  },
  {
    key: 'consolidationSearchLimit',
    label: 'Search limit',
    description: 'Max similar records to fetch per seed.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 12,
    group: MAINTENANCE_GROUPS_META.consolidation
  },
  {
    key: 'consolidationMaxClusterSize',
    label: 'Max cluster size',
    description: 'Max records allowed in a single cluster.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 8,
    group: MAINTENANCE_GROUPS_META.consolidation
  },
  {
    key: 'consolidationThreshold',
    label: 'Consolidation threshold',
    description: 'Similarity threshold for merging (0-1).',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: SIMILARITY_THRESHOLDS.CONSOLIDATION,
    group: MAINTENANCE_GROUPS_META.consolidation
  },
  {
    key: 'consolidationRecheckDays',
    label: 'Recheck cadence (days)',
    description: 'Days before re-evaluating a consolidation cluster.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 7,
    group: MAINTENANCE_GROUPS_META.consolidation
  },
  {
    key: 'consolidationNoMergeBackoffDays',
    label: 'No-merge backoff (days)',
    description: 'Days before re-verifying an unchanged consolidation cluster that the LLM rejected.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 90,
    group: MAINTENANCE_GROUPS_META.consolidation
  },
  {
    key: 'currentnessRecheckDays',
    label: 'Currentness recheck cadence (days)',
    description: 'Days before re-evaluating a discovery record for currentness.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 7,
    group: MAINTENANCE_GROUPS_META.currentness
  },
  {
    key: 'currentnessNoChangeBackoffDays',
    label: 'Currentness no-change backoff (days)',
    description: 'Days before re-verifying an unchanged discovery cluster whose previous currentness check made no deprecations.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 90,
    group: MAINTENANCE_GROUPS_META.currentness
  },
  {
    key: 'crossTypeConsolidationThreshold',
    label: 'Cross-type consolidation threshold',
    description: 'Higher similarity threshold for cross-type merges (0-1).',
    step: 0.01,
    min: 0.6,
    max: 1,
    kind: 'float',
    default: 0.80,
    group: MAINTENANCE_GROUPS_META.consolidation
  },
  {
    key: 'enableConsolidationLlmVerification',
    label: 'LLM consolidation verification',
    description: 'Use LLM to verify clusters are true duplicates before merging.',
    kind: 'bool',
    default: true,
    group: MAINTENANCE_GROUPS_META.consolidation
  },
  {
    key: 'conflictSimilarityThreshold',
    label: 'Conflict similarity threshold',
    description: 'Similarity to trigger conflict check.',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: 0.85,
    group: MAINTENANCE_GROUPS_META.conflictResolution
  },
  {
    key: 'conflictCheckBatchSize',
    label: 'Conflict batch size',
    description: 'Pairs processed per batch.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 10,
    group: MAINTENANCE_GROUPS_META.conflictResolution
  },
  {
    key: 'globalPromotionBatchSize',
    label: 'Promotion batch size',
    description: 'Candidates checked per maintenance run.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 20,
    group: MAINTENANCE_GROUPS_META.globalPromotion
  },
  {
    key: 'globalPromotionRecheckDays',
    label: 'Recheck cadence (days)',
    description: 'Days before re-evaluating a candidate.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 30,
    group: MAINTENANCE_GROUPS_META.globalPromotion
  },
  {
    key: 'globalPromotionMinSuccessCount',
    label: 'Min success count',
    description: 'Min successes required for eligibility.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 2,
    group: MAINTENANCE_GROUPS_META.globalPromotion
  },
  {
    key: 'globalPromotionMinUsageRatio',
    label: 'Min usage ratio',
    description: 'Min usage ratio (e.g., 0.3 = 30%).',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: 0.3,
    group: MAINTENANCE_GROUPS_META.globalPromotion
  },
  {
    key: 'globalPromotionMinRetrievalsForUsageRatio',
    label: 'Min retrievals for ratio',
    description: 'Retrieval count before usage ratio is enforced.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 3,
    group: MAINTENANCE_GROUPS_META.globalPromotion
  },
  {
    key: 'warningClusterSimilarityThreshold',
    label: 'Warning similarity threshold',
    description: 'Similarity cutoff for grouping failures.',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: 0.8,
    group: MAINTENANCE_GROUPS_META.warningSynthesis
  },
  {
    key: 'warningClusterLimit',
    label: 'Warning cluster limit',
    description: 'Max similar records per warning group.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 5,
    group: MAINTENANCE_GROUPS_META.warningSynthesis
  },
  {
    key: 'warningSynthesisMinFailures',
    label: 'Min failures',
    description: 'Min failures before synthesizing warning.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 2,
    group: MAINTENANCE_GROUPS_META.warningSynthesis
  },
  {
    key: 'warningSynthesisBatchSize',
    label: 'Warning batch size',
    description: 'Failure groups processed per batch.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 10,
    group: MAINTENANCE_GROUPS_META.warningSynthesis
  },
  {
    key: 'warningSynthesisRecheckDays',
    label: 'Recheck cadence (days)',
    description: 'Days before re-evaluating warning synthesis candidates.',
    step: 1,
    min: 1,
    kind: 'int',
    default: 30,
    group: MAINTENANCE_GROUPS_META.warningSynthesis
  },
  {
    key: 'enableMemoryWriteHints',
    label: 'Native memory_write hints',
    description: 'Use captured native memory_write calls as priority anchors during session extraction.',
    kind: 'bool',
    default: true,
    group: MAINTENANCE_GROUPS_META.extraction
  },
  {
    key: 'extractionMinTokens',
    label: 'Min conversation tokens',
    description: 'Skip extraction for conversations shorter than this (estimated tokens).',
    step: 10,
    min: 0,
    max: 1000,
    kind: 'int',
    default: 100,
    group: MAINTENANCE_GROUPS_META.extraction
  },
  {
    key: 'maxTranscriptChars',
    label: 'Max transcript chars',
    description: 'Maximum transcript characters sent to the extraction LLM. ~4 chars per token -- size this to fit your model context window.',
    step: 100000,
    min: 50000,
    max: 10000000,
    kind: 'int',
    default: 3200000,
    group: MAINTENANCE_GROUPS_META.extraction
  },
  {
    key: 'extractionContextOverlapTurns',
    label: 'Incremental overlap turns',
    description: 'When incrementally extracting a resumed session, overlap this many user turns from the previous extraction for context continuity.',
    step: 1,
    min: 0,
    max: 20,
    kind: 'int',
    default: 5,
    group: MAINTENANCE_GROUPS_META.extraction
  },
  {
    key: 'idleSessionSweepHours',
    label: 'Idle session sweep (hours)',
    description: 'Sweep abandoned sessions inactive for at least this many hours during auto-maintenance. Set to 0 to disable.',
    step: 1,
    min: 0,
    max: 168,
    kind: 'int',
    default: 6,
    group: MAINTENANCE_GROUPS_META.extraction
  },
  {
    key: 'extractionDedupThreshold',
    label: 'Extraction dedup threshold',
    description: 'Similarity for dedup during extraction (used when write reconciliation is disabled or unavailable).',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: SIMILARITY_THRESHOLDS.EXTRACTION_DEDUP,
    group: MAINTENANCE_GROUPS_META.similarityThresholds
  },
  {
    key: 'enableWriteReconciliation',
    label: 'Write-time reconciliation',
    description: 'Reconcile extracted memories against top semantic neighbors (ADD / UPDATE / SUPERSEDE / NOOP) at write time.',
    kind: 'bool',
    default: true,
    group: MAINTENANCE_GROUPS_META.extraction
  },
  {
    key: 'writeReconciliationThreshold',
    label: 'Reconciliation neighbor threshold',
    description: 'Minimum cosine similarity to pull existing neighbors for write-time ADD/UPDATE/SUPERSEDE/NOOP reconciliation.',
    step: 0.01,
    min: 0.5,
    max: 0.99,
    kind: 'float',
    default: 0.7,
    group: MAINTENANCE_GROUPS_META.similarityThresholds
  },
  {
    key: 'reviewSimilarThreshold',
    label: 'Review similar threshold',
    description: 'Threshold for finding similar in review.',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: SIMILARITY_THRESHOLDS.REVIEW_SIMILAR,
    group: MAINTENANCE_GROUPS_META.similarityThresholds
  },
  {
    key: 'reviewDuplicateWarningThreshold',
    label: 'Review duplicate threshold',
    description: 'Flag as potential duplicate above this.',
    step: 0.01,
    min: 0,
    max: 1,
    kind: 'float',
    default: SIMILARITY_THRESHOLDS.REVIEW_DUPLICATE_WARNING,
    group: MAINTENANCE_GROUPS_META.similarityThresholds
  }
]

const MAINTENANCE_GROUP_ORDER = [
  MAINTENANCE_GROUPS_META.extraction,
  MAINTENANCE_GROUPS_META.selfUpdate,
  MAINTENANCE_GROUPS_META.staleAge,
  MAINTENANCE_GROUPS_META.lowUsage,
  MAINTENANCE_GROUPS_META.consolidation,
  MAINTENANCE_GROUPS_META.conflictResolution,
  MAINTENANCE_GROUPS_META.currentness,
  MAINTENANCE_GROUPS_META.globalPromotion,
  MAINTENANCE_GROUPS_META.warningSynthesis,
  MAINTENANCE_GROUPS_META.similarityThresholds
] as const

export const MAINTENANCE_GROUPS: SettingsGroupDefinition[] = MAINTENANCE_GROUP_ORDER.map(group => ({
  ...group,
  fields: MAINTENANCE_FIELDS.filter(field => field.group === group)
}))

const MODEL_GROUPS_META = {
  models: {
    id: 'models',
    label: '',
    section: 'models'
  }
} as const satisfies Record<string, SettingsGroupMeta>

export const MODEL_OPTIONS: TextOption[] = [
  { value: 'claude-opus-5-5', label: 'Opus 5.5' },
  { value: 'claude-sonnet-5-5', label: 'Sonnet 5.5' },
  { value: 'claude-opus-5', label: 'Opus 5' },
  { value: 'claude-sonnet-5', label: 'Sonnet 5' },
  { value: 'claude-fable-5-2', label: 'Fable 5.2' },
  { value: 'claude-fable-5', label: 'Fable 5' },
  { value: 'claude-opus-4-8', label: 'Opus 4.8' },
  { value: 'claude-opus-4-7', label: 'Opus 4.7' },
  { value: 'claude-opus-4-6', label: 'Opus 4.6' },
  { value: 'claude-sonnet-4-6', label: 'Sonnet 4.6' },
  { value: 'claude-haiku-5-5', label: 'Haiku 5.5' },
  { value: 'claude-haiku-4-5-20251001', label: 'Haiku 4.5' },
  { value: 'claude-sonnet-4-5-20250929', label: 'Sonnet 4.5 (legacy)' },
  { value: 'claude-opus-4-5-20251101', label: 'Opus 4.5 (legacy)' }
]

export const MODEL_FIELDS: SettingsFieldDefinition<keyof ModelSettings>[] = [
  {
    key: 'extractionModel',
    label: 'Extraction model',
    description: 'Model used for transcript extraction and usefulness rating.',
    kind: 'text',
    default: 'claude-sonnet-5-5',
    group: MODEL_GROUPS_META.models,
    options: MODEL_OPTIONS,
    allowCustom: true
  },
  {
    key: 'maintenanceModel',
    label: 'Maintenance model',
    description: 'Model used for maintenance operations (consolidation, conflicts, currentness, global promotion, warning synthesis).',
    kind: 'text',
    default: 'claude-sonnet-5-5',
    group: MODEL_GROUPS_META.models,
    options: MODEL_OPTIONS,
    allowCustom: true
  },
  {
    key: 'reviewModel',
    label: 'Review model',
    description: 'Model used for injection, extraction, and maintenance reviews.',
    kind: 'text',
    default: 'claude-opus-5-5',
    group: MODEL_GROUPS_META.models,
    options: MODEL_OPTIONS,
    allowCustom: true
  },
  {
    key: 'chatModel',
    label: 'Chat model',
    description: 'Model used for the dashboard chat assistant.',
    kind: 'text',
    default: 'claude-opus-5-5',
    group: MODEL_GROUPS_META.models,
    options: MODEL_OPTIONS,
    allowCustom: true
  }
]

export const DEFAULT_MODEL_SETTINGS = MODEL_FIELDS.reduce<Record<string, string>>(
  (acc, field) => {
    acc[field.key] = field.default
    return acc
  },
  {}
) as unknown as ModelSettings

export const ALL_SETTINGS_FIELDS = [...RETRIEVAL_FIELDS, ...MAINTENANCE_FIELDS, ...MODEL_FIELDS] as const

export const DEFAULT_RETRIEVAL_SETTINGS = RETRIEVAL_FIELDS.reduce<Record<string, number | boolean | string>>(
  (acc, field) => {
    acc[field.key] = field.default
    return acc
  },
  {}
) as unknown as RetrievalSettings

export const DEFAULT_MAINTENANCE_SETTINGS = MAINTENANCE_FIELDS.reduce<Record<string, number | boolean>>(
  (acc, field) => {
    acc[field.key] = field.default
    return acc
  },
  {}
) as unknown as MaintenanceSettings

export const DEFAULT_SETTINGS: Settings = {
  ...DEFAULT_RETRIEVAL_SETTINGS,
  ...DEFAULT_MAINTENANCE_SETTINGS,
  ...DEFAULT_MODEL_SETTINGS
}

export const CURRENT_SETTINGS_VERSION = 2 as const

export type HistoricalDefaultSettings = Partial<{
  [K in keyof Settings]: readonly Settings[K][]
}>

/**
 * Known historical defaults for settings whose shipped defaults changed across
 * releases (verified from git history of settings-schema.ts and constants.ts).
 *
 * Used ONLY during the one-time legacy settings migration (settingsVersion < 2 -> 2)
 * and when interpreting an unmigrated pre-v2 settings.json, so upgrading users do
 * not stay pinned to superseded defaults that were previously written in full.
 *
 * Intentionally excluded:
 * - `autoUpdateIntervalHours: 0` (Jul 30 -> Aug 11, 2026): 0 explicitly disables
 *   automatic git pulls; dropping it could silently re-enable pulls for opt-out users.
 * - `enableHaikuRetrieval: true`: never a shipped default (always defaulted to false).
 * - Pre-schema Feb 2026 limits (`maxRecords: 5`, `maxTokens: 2000`, etc.): common
 *   intentional user customizations.
 */
export const HISTORICAL_DEFAULT_SETTINGS: HistoricalDefaultSettings = {
  // Retrieval defaults changed in 8f8468bb (Jul 2026) and a7652e9a (v0.3.0)
  minSemanticSimilarity: [0.7],
  semanticAnchorThreshold: [0.7],
  usageRatioWeight: [0.2],
  topicChangeThreshold: [0.3],
  recentlyInjectedWindow: [20],
  suppressionMode: ['soft'],
  fallbackKeywordSemanticFloor: [false],
  maxSemanticQueryChars: [3000],
  prePromptTimeoutMs: [5000, 8000],
  haikuQueryTimeoutMs: [2500],
  // Maintenance defaults changed in 4fa15b10 (Feb 2026) and 81e05d19 (Mar 2026)
  consolidationThreshold: [0.85],
  crossTypeConsolidationThreshold: [0.93],
  maxTranscriptChars: [500000],
  // Model defaults changed in f004bec8 (Jun 2026), 581f46f0 (Aug 2026), 79d93d85 (Nov 2026)
  extractionModel: ['claude-sonnet-4-5-20250929', 'claude-sonnet-4-6', 'claude-sonnet-5'],
  reviewModel: ['claude-opus-4-5-20251101', 'claude-opus-4-8', 'claude-opus-5'],
  chatModel: ['claude-opus-4-5-20251101', 'claude-opus-4-8', 'claude-opus-5']
}

export const SETTING_RULES = ALL_SETTINGS_FIELDS.reduce((acc, field) => {
  if (field.kind === 'bool') {
    acc[field.key] = { kind: 'bool' }
  } else if (field.kind === 'text') {
    acc[field.key] = {
      kind: 'text',
      options: field.allowCustom ? undefined : field.options?.map(option => option.value),
      allowCustom: field.allowCustom
    }
  } else {
    acc[field.key] = { kind: field.kind, min: field.min, max: field.max }
  }
  return acc
}, {} as Record<keyof Settings, SettingRule>)

export type PersistedSettingsFile = {
  settingsVersion: number
} & Partial<Settings>

export type SettingValidationResult =
  | { ok: true; normalized: number | boolean | string }
  | { ok: false; error: string }

export const KNOWN_SETTING_KEYS: ReadonlySet<string> = new Set<string>(
  ALL_SETTINGS_FIELDS.map(field => field.key)
)

export const SECTION_SETTING_KEYS: Readonly<Record<SettingsSection, ReadonlySet<string>>> = {
  retrieval: new Set<string>(RETRIEVAL_FIELDS.map(field => field.key)),
  maintenance: new Set<string>(MAINTENANCE_FIELDS.map(field => field.key)),
  models: new Set<string>(MODEL_FIELDS.map(field => field.key))
}

/**
 * Strict allowlist of bounded, safe retrieval settings that non-admin users may
 * customize via server APIs (e.g. `PUT /v1/memory/me/settings`).
 *
 * Excludes all model overrides, maintenance cadences/batch sizes, transcript limits,
 * extra-LLM query-expansion flags, unbounded timeout/limit fields, `enableEntityKeywords`
 * (which scans the full namespace on every `/prepare`), and relation-expansion/entity-edge
 * settings (relation discovery is not wired on the server) so shared server OAuth quota
 * and memory budgets stay operator-controlled.
 */
export const SERVER_USER_EDITABLE_SETTING_KEYS: ReadonlySet<keyof Settings> = new Set<keyof Settings>([
  'minSemanticSimilarity',
  'minScore',
  'minSemanticOnlyScore',
  'semanticAnchorThreshold',
  'maxRecords',
  'maxTokens',
  'mmrLambda',
  'usageRatioWeight',
  'keywordBonus',
  'projectMatchBonus',
  'enableTopicSuppression',
  'topicChangeThreshold',
  'recentlyInjectedWindow',
  'suppressionMode',
  'suppressionPenalty',
  'fallbackKeywordSemanticFloor',
  'enablePostRetrievalRerank',
  'stage1MinSimilarity',
  'rerankCandidateLimit',
  'rerankMaxRecords'
])

export function isServerUserEditableSettingKey(key: string): key is keyof Settings {
  return SERVER_USER_EDITABLE_SETTING_KEYS.has(key as keyof Settings)
}

export function normalizeSettingValue<T extends number | boolean | string>(value: T): T {
  if (typeof value === 'number' && value === 0) {
    return 0 as T
  }
  return value
}

export function parseSettingNumber(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value)) return value
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value)
    if (Number.isFinite(parsed)) return parsed
  }
  return null
}

export function validateNumericSetting(
  rule: NumericSettingRule,
  value: unknown
): SettingValidationResult {
  const parsed = parseSettingNumber(value)
  if (parsed === null) {
    return { ok: false, error: 'value must be a number' }
  }

  if (rule.kind === 'int' && !Number.isInteger(parsed)) {
    return { ok: false, error: 'value must be a whole number' }
  }

  if (rule.min !== undefined && rule.max !== undefined) {
    if (parsed < rule.min || parsed > rule.max) {
      return { ok: false, error: `value must be between ${rule.min} and ${rule.max}` }
    }
  } else if (rule.min !== undefined && parsed < rule.min) {
    return { ok: false, error: `value must be >= ${rule.min}` }
  } else if (rule.max !== undefined && parsed > rule.max) {
    return { ok: false, error: `value must be <= ${rule.max}` }
  }

  const normalized = normalizeSettingValue(rule.kind === 'int' ? Math.trunc(parsed) : parsed)
  return { ok: true, normalized }
}

export function validateSettingValue(
  setting: keyof Settings,
  value: unknown
): SettingValidationResult {
  const rule = SETTING_RULES[setting]
  if (!rule) {
    return { ok: false, error: `unknown setting: ${String(setting)}` }
  }
  if (rule.kind === 'text') {
    const str = typeof value === 'string' ? value.trim() : ''
    if (!str) return { ok: false, error: 'value must be a non-empty string' }
    if (!rule.allowCustom && rule.options && !rule.options.includes(str)) {
      return { ok: false, error: `value must be one of: ${rule.options.join(', ')}` }
    }
    return { ok: true, normalized: str }
  }
  if (rule.kind === 'bool') {
    if (typeof value === 'boolean') return { ok: true, normalized: value }
    if (value === 'true') return { ok: true, normalized: true }
    if (value === 'false') return { ok: true, normalized: false }
    return { ok: false, error: 'value must be a boolean' }
  }
  return validateNumericSetting(rule, value)
}

function coerceBooleanSetting(value: unknown, fallback: boolean): boolean {
  if (typeof value === 'boolean') return value
  if (value === 'true') return true
  if (value === 'false') return false
  return fallback
}

export function coerceSettingsByFields<T extends Partial<Settings>>(
  fields: readonly SettingsFieldDefinition[],
  value: Record<string, unknown>,
  fallback: Settings
): T {
  const output: Record<string, number | boolean | string> = {}
  for (const field of fields) {
    const fallbackValue = fallback[field.key]
    const rule = SETTING_RULES[field.key]
    if (rule.kind === 'text') {
      const raw = value[field.key]
      const str = typeof raw === 'string' ? raw.trim() : ''
      const validation = validateSettingValue(field.key, str)
      output[field.key] = validation.ok ? (validation.normalized as string) : (fallbackValue as string)
      continue
    }
    if (rule.kind === 'bool') {
      output[field.key] = coerceBooleanSetting(value[field.key], fallbackValue as boolean)
      continue
    }
    const validation = validateNumericSetting(rule, value[field.key])
    output[field.key] = validation.ok
      ? normalizeSettingValue(validation.normalized as number)
      : (fallbackValue as number)
  }
  return output as T
}

export function coerceRetrievalSettings(
  value: Record<string, unknown>,
  fallback: RetrievalSettings
): RetrievalSettings {
  return coerceSettingsByFields<RetrievalSettings>(RETRIEVAL_FIELDS, value, fallback as Settings)
}

export function coerceMaintenanceSettings(
  value: Record<string, unknown>,
  fallback: MaintenanceSettings
): MaintenanceSettings {
  return coerceSettingsByFields<MaintenanceSettings>(MAINTENANCE_FIELDS, value, fallback as Settings)
}

export function coerceModelSettings(
  value: Record<string, unknown>,
  fallback: ModelSettings
): ModelSettings {
  return coerceSettingsByFields<ModelSettings>(MODEL_FIELDS, value, fallback as Settings)
}

export function coerceSettings(value: unknown, fallback: Settings = DEFAULT_SETTINGS): Settings {
  const raw = isPlainObject(value) ? value : {}
  const retrievalSource = isPlainObject(raw.retrieval) ? raw.retrieval : raw
  const maintenanceSource = isPlainObject(raw.maintenance) ? raw.maintenance : raw
  const modelSource = isPlainObject(raw.models) ? raw.models : raw
  return {
    ...coerceRetrievalSettings(retrievalSource, fallback),
    ...coerceMaintenanceSettings(maintenanceSource, fallback),
    ...coerceModelSettings(modelSource, fallback)
  }
}

export function diffSettingsOverrides(settings: Settings): Partial<Settings> {
  const overrides: Record<string, number | boolean | string> = {}
  for (const field of ALL_SETTINGS_FIELDS) {
    const value = normalizeSettingValue(settings[field.key])
    const defaultValue = normalizeSettingValue(DEFAULT_SETTINGS[field.key])
    if (value !== defaultValue) {
      overrides[field.key] = value
    }
  }
  return overrides as Partial<Settings>
}

export function buildSparseSettingsFile(settings: Settings): PersistedSettingsFile {
  return {
    settingsVersion: CURRENT_SETTINGS_VERSION,
    ...diffSettingsOverrides(settings)
  }
}

export function filterServerUserEditableSettings(input: Record<string, unknown>): {
  allowed: Partial<Settings>
  rejectedKeys: string[]
  errors: Record<string, string>
} {
  const allowed: Record<string, number | boolean | string> = {}
  const rejectedKeys: string[] = []
  const errors: Record<string, string> = {}

  for (const [key, rawValue] of Object.entries(input)) {
    if (rawValue === undefined) continue
    if (!isServerUserEditableSettingKey(key)) {
      rejectedKeys.push(key)
      continue
    }
    const validation = validateSettingValue(key, rawValue)
    if (!validation.ok) {
      errors[key] = validation.error
      continue
    }
    allowed[key] = normalizeSettingValue(validation.normalized)
  }

  return {
    allowed: allowed as Partial<Settings>,
    rejectedKeys,
    errors
  }
}
