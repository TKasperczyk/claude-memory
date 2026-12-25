import { buildExclusionReason } from './diagnostics.js'
import type { MemoryFilterOptions } from './ports.js'
import { computeSmoothedUtility } from './ranked-search.js'
import type {
  DiagnosticSearchResults,
  ExclusionReason,
  HybridSearchParamsBase,
  HybridSearchResult,
  MemoryRecord,
  NearMissRecord,
  RecordType
} from './types.js'

export interface UnifiedMemoryFilterInput extends MemoryFilterOptions {}

export interface NormalizedMemoryFilter {
  allowedProjects: string[]
  includeGlobal: boolean
  includeEnvironment: boolean
  onlySharedScopes: boolean
  allowedTypes?: RecordType[]
  excludeType?: RecordType
  excludedIds: string[]
  excludeDeprecated: boolean
  maxTimestamp?: number
  minFailureCount?: number
  minRetrievalCount?: number
  uncheckedField?: MemoryFilterOptions['uncheckedField']
  uncheckedBefore?: number
}

function clampNonNegativeInt(value: number, fallback: number): number {
  if (!Number.isFinite(value)) return fallback
  return Math.max(0, Math.trunc(value))
}

export function normalizeMemoryFilter(filter?: UnifiedMemoryFilterInput): NormalizedMemoryFilter {
  if (!filter) {
    return {
      allowedProjects: [],
      includeGlobal: false,
      includeEnvironment: false,
      onlySharedScopes: false,
      excludedIds: [],
      excludeDeprecated: false
    }
  }

  const allowedProjects = filter.project
    ? Array.from(new Set([
        filter.project,
        ...(filter.ancestorProjects ?? []),
        ...(filter.linkedWorkspaces ?? [])
      ].filter((value): value is string => typeof value === 'string' && value.length > 0)))
    : []

  const includeGlobal = Boolean(filter.includeGlobal)
  const includeEnvironment = filter.includeEnvironment !== undefined
    ? Boolean(filter.includeEnvironment)
    : allowedProjects.length > 0
      ? includeGlobal
      : Boolean(filter.onlySharedScopes)

  const allowedTypes = filter.type
    ? [filter.type]
    : filter.types && filter.types.length > 0
      ? Array.from(new Set(filter.types))
      : undefined

  const excludedIds = Array.from(new Set([
    ...(filter.excludeId ? [filter.excludeId] : []),
    ...(filter.excludeIds ?? [])
  ].filter((value): value is string => typeof value === 'string' && value.length > 0)))

  return {
    allowedProjects,
    includeGlobal,
    includeEnvironment,
    onlySharedScopes: allowedProjects.length === 0 && Boolean(filter.onlySharedScopes),
    ...(allowedTypes ? { allowedTypes } : {}),
    ...(filter.excludeType ? { excludeType: filter.excludeType } : {}),
    excludedIds,
    excludeDeprecated: Boolean(filter.excludeDeprecated),
    ...(typeof filter.maxTimestamp === 'number' && Number.isFinite(filter.maxTimestamp)
      ? { maxTimestamp: Math.trunc(filter.maxTimestamp) }
      : {}),
    ...(typeof filter.minFailureCount === 'number' && Number.isFinite(filter.minFailureCount)
      ? { minFailureCount: Math.trunc(filter.minFailureCount) }
      : {}),
    ...(typeof filter.minRetrievalCount === 'number' && Number.isFinite(filter.minRetrievalCount)
      ? { minRetrievalCount: Math.trunc(filter.minRetrievalCount) }
      : {}),
    ...(filter.uncheckedField ? { uncheckedField: filter.uncheckedField } : {}),
    ...(typeof filter.uncheckedBefore === 'number' && Number.isFinite(filter.uncheckedBefore)
      ? { uncheckedBefore: Math.trunc(filter.uncheckedBefore) }
      : {})
  }
}

function isNormalizedFilter(
  filter: UnifiedMemoryFilterInput | NormalizedMemoryFilter
): filter is NormalizedMemoryFilter {
  return 'allowedProjects' in filter && Array.isArray(filter.allowedProjects)
}

export function matchesMemoryFilter(
  record: MemoryRecord,
  filter?: UnifiedMemoryFilterInput | NormalizedMemoryFilter
): boolean {
  if (!filter) return true
  const normalized = isNormalizedFilter(filter) ? filter : normalizeMemoryFilter(filter)

  if (normalized.allowedProjects.length > 0) {
    const projectMatches = Boolean(record.project && normalized.allowedProjects.includes(record.project))
    const globalMatches = normalized.includeGlobal && record.scope === 'global'
    const envMatches = normalized.includeEnvironment && record.scope === 'environment'
    if (!projectMatches && !globalMatches && !envMatches) {
      return false
    }
  } else if (normalized.onlySharedScopes) {
    const isGlobal = record.scope === 'global'
    const isEnv = normalized.includeEnvironment && record.scope === 'environment'
    if (!isGlobal && !isEnv) {
      return false
    }
  }

  if (normalized.allowedTypes && !normalized.allowedTypes.includes(record.type)) {
    return false
  }
  if (normalized.excludeType && record.type === normalized.excludeType) {
    return false
  }
  if (normalized.excludedIds.length > 0 && normalized.excludedIds.includes(record.id)) {
    return false
  }
  if (normalized.excludeDeprecated && Boolean(record.deprecated)) {
    return false
  }
  if (normalized.maxTimestamp !== undefined && (record.timestamp ?? 0) >= normalized.maxTimestamp) {
    return false
  }
  if (normalized.minFailureCount !== undefined && (record.failureCount ?? 0) < normalized.minFailureCount) {
    return false
  }
  if (normalized.minRetrievalCount !== undefined && (record.retrievalCount ?? 0) < normalized.minRetrievalCount) {
    return false
  }
  if (normalized.uncheckedField) {
    const lastCheck = record[normalized.uncheckedField] ?? 0
    if (normalized.uncheckedBefore !== undefined) {
      if (lastCheck !== 0 && lastCheck >= normalized.uncheckedBefore) return false
    } else if (lastCheck !== 0) {
      return false
    }
  }

  return true
}

export interface ResolvedHybridSearchConfig {
  trimmedQuery: string
  limit: number
  vectorWeight: number
  keywordWeight: number
  minSimilarity: number
  minScore: number
  usageRatioWeight: number
  diagnostic: boolean
  diagnosticLimit: number
  vectorLimit: number
  keywordLimit: number
  shouldApplyMinScore: boolean
  effectiveKeywordQueries: string[]
  perNeedleLimit: number
}

export function resolveHybridSearchConfig(
  params: HybridSearchParamsBase & { diagnostic?: boolean }
): ResolvedHybridSearchConfig {
  const diagnostic = Boolean(params.diagnostic)
  const trimmedQuery = params.query.trim()
  const limit = clampNonNegativeInt(params.limit ?? 10, 0)
  const vectorWeight = params.vectorWeight ?? 0.7
  const keywordWeight = params.keywordWeight ?? 0.3
  const minSimilarity = params.minSimilarity ?? 0
  const minScore = params.minScore ?? 0.45
  const usageRatioWeight = params.usageRatioWeight ?? 0.2
  const diagnosticLimit = diagnostic
    ? Math.max(limit, clampNonNegativeInt(limit * 3, limit), clampNonNegativeInt(limit + 20, limit))
    : limit
  const vectorLimitBase = clampNonNegativeInt(params.vectorLimit ?? limit, 0)
  const keywordLimitBase = clampNonNegativeInt(params.keywordLimit ?? limit, 0)
  const vectorLimit = diagnostic ? Math.max(vectorLimitBase, diagnosticLimit) : vectorLimitBase
  const keywordLimit = diagnostic ? Math.max(keywordLimitBase, diagnosticLimit) : keywordLimitBase
  const shouldApplyMinScore = vectorWeight > 0
  const effectiveKeywordQueries = (params.keywordQueries ?? (trimmedQuery.length > 0 ? [trimmedQuery] : []))
    .filter(q => q.trim().length > 0)
  const perNeedleLimit = effectiveKeywordQueries.length > 1
    ? Math.max(1, Math.ceil(keywordLimit / effectiveKeywordQueries.length))
    : keywordLimit

  return {
    trimmedQuery,
    limit,
    vectorWeight,
    keywordWeight,
    minSimilarity,
    minScore,
    usageRatioWeight,
    diagnostic,
    diagnosticLimit,
    vectorLimit,
    keywordLimit,
    shouldApplyMinScore,
    effectiveKeywordQueries,
    perNeedleLimit
  }
}

export interface HybridKeywordCandidate {
  record: MemoryRecord
  bm25Score?: number
  bm25Rank?: number
}

export interface HybridVectorCandidate {
  record: MemoryRecord
  similarity: number
}

export interface HybridSearchFusionOptions {
  limit?: number
  vectorWeight?: number
  keywordWeight?: number
  minSimilarity?: number
  minScore?: number
  usageRatioWeight?: number
  diagnostic?: boolean
}

export interface HybridSearchFusionInput extends HybridSearchFusionOptions {
  keywordCandidates?: ReadonlyArray<HybridKeywordCandidate>
  keywordBatches?: ReadonlyArray<ReadonlyArray<HybridKeywordCandidate>>
  keywordLimit?: number
  vectorCandidates?: ReadonlyArray<HybridVectorCandidate>
  belowThresholdVectorCandidates?: ReadonlyArray<HybridVectorCandidate>
}

export function interleaveKeywordBatches<T extends HybridKeywordCandidate>(
  batches: ReadonlyArray<ReadonlyArray<T>>,
  aggregateLimit: number
): HybridKeywordCandidate[] {
  if (batches.length === 0 || aggregateLimit <= 0) return []

  const seen = new Map<string, HybridKeywordCandidate>()
  const ordered: HybridKeywordCandidate[] = []
  const maxBatchLength = Math.max(...batches.map(batch => batch.length), 0)

  for (let rowIndex = 0; rowIndex < maxBatchLength; rowIndex += 1) {
    for (const batch of batches) {
      const hit = batch[rowIndex]
      if (!hit) continue
      const existing = seen.get(hit.record.id)
      if (existing) {
        if (hit.bm25Score !== undefined) {
          existing.bm25Score = Math.max(existing.bm25Score ?? 0, hit.bm25Score)
        }
        continue
      }
      if (ordered.length >= aggregateLimit) continue
      const entry: HybridKeywordCandidate = {
        record: hit.record,
        ...(hit.bm25Score !== undefined ? { bm25Score: hit.bm25Score } : {})
      }
      seen.set(hit.record.id, entry)
      ordered.push(entry)
    }
  }

  return ordered
}

export function fuseHybridSearchCandidates(
  input: HybridSearchFusionInput & { diagnostic: true }
): DiagnosticSearchResults
export function fuseHybridSearchCandidates(
  input: HybridSearchFusionInput & { diagnostic?: false | undefined }
): HybridSearchResult[]
export function fuseHybridSearchCandidates(
  input: HybridSearchFusionInput
): HybridSearchResult[] | DiagnosticSearchResults
export function fuseHybridSearchCandidates(
  input: HybridSearchFusionInput
): HybridSearchResult[] | DiagnosticSearchResults {
  const diagnostic = Boolean(input.diagnostic)
  const limit = clampNonNegativeInt(input.limit ?? 10, 0)
  if (limit <= 0) {
    return diagnostic ? { qualified: [], nearMisses: [] } : []
  }

  const vectorWeight = input.vectorWeight ?? 0.7
  const keywordWeight = input.keywordWeight ?? 0.3
  const minSimilarity = input.minSimilarity ?? 0
  const minScore = input.minScore ?? 0.45
  const usageRatioWeight = input.usageRatioWeight ?? 0.2
  const shouldApplyMinScore = vectorWeight > 0

  type CombinedEntry = {
    record: MemoryRecord
    similarity: number
    keywordMatch: boolean
    bm25Score?: number
    bm25Rank?: number
  }

  const combined = new Map<string, CombinedEntry>()
  const nearMisses = diagnostic ? new Map<string, NearMissRecord>() : null

  const buildScoredRecord = (
    entry: CombinedEntry
  ): { scored: HybridSearchResult; relevance: number; utility: number } => {
    const baseScore = (entry.keywordMatch ? keywordWeight : 0) + (entry.similarity * vectorWeight)
    const usageRatio = computeSmoothedUtility(entry.record)
    const score = baseScore + (usageRatio * usageRatioWeight)
    return {
      relevance: baseScore,
      utility: usageRatio,
      scored: {
        record: entry.record,
        similarity: entry.similarity,
        keywordMatch: entry.keywordMatch,
        ...(entry.bm25Score !== undefined ? { bm25Score: entry.bm25Score } : {}),
        ...(entry.bm25Rank !== undefined ? { bm25Rank: entry.bm25Rank } : {}),
        score
      }
    }
  }

  const addNearMiss = (record: HybridSearchResult, reason: ExclusionReason): void => {
    if (!nearMisses) return
    const existing = nearMisses.get(record.record.id)
    if (existing) {
      existing.exclusionReasons.push(reason)
      return
    }
    nearMisses.set(record.record.id, { record, exclusionReasons: [reason] })
  }

  const addKeywordCandidate = (hit: HybridKeywordCandidate): void => {
    const existing = combined.get(hit.record.id)
    if (existing) {
      existing.keywordMatch = true
      if (hit.bm25Score !== undefined) {
        existing.bm25Score = Math.max(existing.bm25Score ?? 0, hit.bm25Score)
      }
      return
    }
    combined.set(hit.record.id, {
      record: hit.record,
      similarity: 0,
      keywordMatch: true,
      ...(hit.bm25Score !== undefined ? { bm25Score: hit.bm25Score } : {}),
      ...(hit.bm25Rank !== undefined ? { bm25Rank: hit.bm25Rank } : {})
    })
  }

  if (input.keywordBatches && input.keywordBatches.length > 0) {
    const keywordLimit = clampNonNegativeInt(
      input.keywordLimit ?? (diagnostic ? Math.max(limit * 3, limit + 20) : limit),
      0
    )
    const interleaved = input.keywordBatches.length === 1
      ? input.keywordBatches[0]
      : interleaveKeywordBatches(input.keywordBatches, keywordLimit)
    for (const hit of interleaved) {
      addKeywordCandidate(hit)
    }
  }
  if (input.keywordCandidates) {
    for (const hit of input.keywordCandidates) {
      addKeywordCandidate(hit)
    }
  }

  if (diagnostic && input.belowThresholdVectorCandidates) {
    for (const miss of input.belowThresholdVectorCandidates) {
      if (combined.has(miss.record.id)) continue
      const { scored } = buildScoredRecord({
        record: miss.record,
        similarity: miss.similarity,
        keywordMatch: false
      })
      addNearMiss(scored, buildExclusionReason('similarity_below_threshold', minSimilarity, miss.similarity))
    }
  }

  if (input.vectorCandidates) {
    for (const hit of input.vectorCandidates) {
      if (hit.similarity < minSimilarity) {
        if (diagnostic && !combined.has(hit.record.id)) {
          const { scored } = buildScoredRecord({
            record: hit.record,
            similarity: hit.similarity,
            keywordMatch: false
          })
          addNearMiss(scored, buildExclusionReason('similarity_below_threshold', minSimilarity, hit.similarity))
        }
        continue
      }

      const existing = combined.get(hit.record.id)
      if (existing) {
        existing.similarity = Math.max(existing.similarity, hit.similarity)
      } else {
        combined.set(hit.record.id, {
          record: hit.record,
          similarity: hit.similarity,
          keywordMatch: false
        })
      }
    }
  }

  const scoredEntries = Array.from(combined.values()).map(buildScoredRecord)
  scoredEntries.sort((a, b) => {
    if (b.scored.score !== a.scored.score) return b.scored.score - a.scored.score
    if (b.scored.similarity !== a.scored.similarity) return b.scored.similarity - a.scored.similarity
    if (b.utility !== a.utility) return b.utility - a.utility
    return (a.scored.bm25Rank ?? Number.MAX_SAFE_INTEGER) - (b.scored.bm25Rank ?? Number.MAX_SAFE_INTEGER)
  })

  if (diagnostic && shouldApplyMinScore) {
    for (const entry of scoredEntries) {
      if (entry.relevance < minScore) {
        addNearMiss(entry.scored, buildExclusionReason('score_below_threshold', minScore, entry.relevance))
      }
    }
  }

  // Gate strictly on query-document relevance; smoothed utility only nudges ordering among survivors.
  const qualified = scoredEntries
    .filter(entry => !shouldApplyMinScore || entry.relevance >= minScore)
    .slice(0, limit)
    .map(entry => entry.scored)

  if (diagnostic) {
    for (const result of qualified) {
      nearMisses?.delete(result.record.id)
    }
    return {
      qualified,
      nearMisses: Array.from(nearMisses?.values() ?? [])
    }
  }

  return qualified
}
