import {
  UNIFIED_SEMANTIC_WEIGHT,
  computeSmoothedUtility,
  computeUnifiedScore,
  cosineSimilarity,
  maxCosineSimilarity,
  searchRankedCandidates as searchRankedCandidatesCore,
  sortByScore,
  type RankedCandidateSearchOptions as CoreRankedCandidateSearchOptions,
  type RankedCandidateSearchResult,
  type UnifiedScoreBreakdown,
  type UnifiedScoreInputs
} from '@claude-memory/core'
import { createLanceDbMemoryStore } from './core-adapters.js'
import type { Config } from './types.js'

export {
  UNIFIED_SEMANTIC_WEIGHT,
  computeSmoothedUtility,
  computeUnifiedScore,
  cosineSimilarity,
  maxCosineSimilarity,
  sortByScore,
  type RankedCandidateSearchResult,
  type UnifiedScoreBreakdown,
  type UnifiedScoreInputs
}

export interface RankedCandidateSearchOptions extends CoreRankedCandidateSearchOptions {
  config: Config
}

/**
 * Fetch keyword and semantic candidates independently, recompute real cosine
 * similarity for keyword-only hits, and rank every candidate on one scale.
 */
export async function searchRankedCandidates(
  options: RankedCandidateSearchOptions
): Promise<RankedCandidateSearchResult> {
  const { config, ...coreOptions } = options
  return searchRankedCandidatesCore(coreOptions, createLanceDbMemoryStore(config))
}
