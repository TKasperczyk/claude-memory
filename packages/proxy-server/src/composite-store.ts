import {
  assignTieAwareDenseRanks,
  fuseHybridSearchCandidates,
  interleaveKeywordBatches,
  resolveHybridSearchConfig,
  type DiagnosticSearchResults,
  type HybridKeywordCandidate,
  type HybridSearchParams,
  type HybridSearchParamsBase,
  type HybridSearchParamsWithDiagnostic,
  type HybridSearchParamsWithoutDiagnostic,
  type HybridSearchResult,
  type MemoryBm25Store,
  type MemoryRetrievalStore
} from '@claude-memory/core'
import { sanitizeClientErrorMessage } from './http-utils.js'
import type { SqliteMemoryStore } from './sqlite-memory-store.js'

function mergeKeywordHits<T extends HybridKeywordCandidate>(personal: readonly T[], team: readonly T[], limit: number) {
  const localLists = [personal, team].map(hits => {
    const ranks = assignTieAwareDenseRanks(hits, hit => hit.bm25Score ?? 0)
    return hits.map((hit, index) => ({ hit: { ...hit, bm25Rank: ranks[index]! }, index }))
  })
  return localLists.flat()
    .sort((a, b) => a.hit.bm25Rank - b.hit.bm25Rank || a.index - b.index)
    .slice(0, limit)
    .map(({ hit }) => hit)
}

export class CompositeRetrievalStore implements MemoryRetrievalStore, MemoryBm25Store {
  constructor(
    private readonly personalStore: SqliteMemoryStore,
    private readonly teamStore: SqliteMemoryStore | null
  ) {}

  private teamRead<T>(read: (store: SqliteMemoryStore) => T): T | undefined {
    if (!this.teamStore) return undefined
    try {
      return read(this.teamStore)
    } catch (error) {
      this.warn(error)
      return undefined
    }
  }

  private warn(error: unknown): void {
    console.warn(`[proxy-server:team] Retrieval failed: ${sanitizeClientErrorMessage(error)}`)
  }

  hasActiveRecords(): boolean {
    return this.personalStore.hasActiveRecords() || (this.teamRead(store => store.hasActiveRecords()) ?? false)
  }

  listActiveRepoProjects(): string[] {
    return [...new Set([
      ...this.personalStore.listActiveRepoProjects(),
      ...(this.teamRead(store => store.listActiveRepoProjects()) ?? [])
    ])]
  }

  async bm25Search(params: HybridSearchParamsBase): Promise<HybridSearchResult[]> {
    const personal = await this.personalStore.bm25Search(params)
    if (!this.teamStore) return personal
    try {
      const team = await this.teamStore.bm25Search(params)
      return mergeKeywordHits(personal, team, params.limit ?? 20)
    } catch (error) {
      this.warn(error)
      return personal
    }
  }

  hybridSearch(params: HybridSearchParamsWithDiagnostic): Promise<DiagnosticSearchResults>
  hybridSearch(params: HybridSearchParamsWithoutDiagnostic): Promise<HybridSearchResult[]>
  hybridSearch(params: HybridSearchParams): Promise<HybridSearchResult[] | DiagnosticSearchResults>
  async hybridSearch(params: HybridSearchParams): Promise<HybridSearchResult[] | DiagnosticSearchResults> {
    const config = resolveHybridSearchConfig(params)
    if (!this.teamStore || !config.limit) return this.personalStore.hybridSearch(params)
    const embedding = await this.personalStore.resolveSearchEmbedding(params, config)
    const query = { ...params, embedding }
    const personal = await this.personalStore.collectHybridCandidates(query, config)
    let team
    try {
      team = await this.teamStore.collectHybridCandidates(query, config)
    } catch (error) {
      this.warn(error)
      return fuseHybridSearchCandidates({ ...config, ...personal })
    }

    const localKeywordHits = (batches: typeof personal.keywordBatches) =>
      batches.length === 1 ? batches[0]! : interleaveKeywordBatches(batches, config.keywordLimit)
    const personalKeywords = localKeywordHits(personal.keywordBatches)
    const teamKeywords = localKeywordHits(team.keywordBatches)
    const keywordCandidates = mergeKeywordHits(personalKeywords, teamKeywords, config.keywordLimit)
    if (!config.vectorWeight && config.keywordWeight > 0) {
      const qualified = keywordCandidates.slice(0, config.limit).map(hit => ({
        ...hit, similarity: 0, keywordMatch: true, score: hit.bm25Score ?? 0
      }))
      return config.diagnostic ? { qualified, nearMisses: [] } : qualified
    }

    const vectorOnly = config.vectorWeight > 0 && config.keywordWeight === 0
    const fused = fuseHybridSearchCandidates({
      ...config,
      limit: vectorOnly ? Math.max(config.limit, personal.vectorCandidates.length + team.vectorCandidates.length) : config.limit,
      keywordCandidates,
      vectorCandidates: [...personal.vectorCandidates, ...team.vectorCandidates],
      belowThresholdVectorCandidates: [...personal.belowThresholdVectorCandidates, ...team.belowThresholdVectorCandidates]
    })
    if (!vectorOnly) return fused
    const bySimilarity = (results: HybridSearchResult[]) =>
      results.sort((a, b) => b.similarity - a.similarity).slice(0, config.limit)
    return Array.isArray(fused) ? bySimilarity(fused) : { ...fused, qualified: bySimilarity(fused.qualified) }
  }
}
