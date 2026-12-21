import {
  buildEmbeddingInput,
  escapeFilterValue,
  fuseHybridSearchCandidates,
  normalizeMemoryFilter,
  normalizeScope,
  parseRecordFromRow,
  resolveHybridSearchConfig,
  resolveProject,
  type HybridKeywordCandidate,
  type HybridVectorCandidate,
  type MemoryStore,
  type UnifiedMemoryFilterInput
} from '@claude-memory/core'
import { embed, ensureEmbeddingDim } from './embed.js'
import { createLogger } from './logger.js'
import {
  DEFAULT_CONFIG,
  EMBEDDING_DIM,
  SIMILARITY_THRESHOLDS,
  type Config,
  type DiagnosticSearchResults,
  type HybridSearchParams,
  type HybridSearchParamsWithDiagnostic,
  type HybridSearchParamsWithoutDiagnostic,
  type HybridSearchResult,
  type MemoryRecord,
  type RecordType
} from './types.js'
import { OUTPUT_FIELDS } from './lancedb-schema.js'
import { ensureClient, FTS_INDEX_COLUMN } from './lancedb-client.js'

const logger = createLogger('lancedb-search')

export async function hybridSearch(
  params: HybridSearchParamsWithDiagnostic,
  config?: Config
): Promise<DiagnosticSearchResults>
export async function hybridSearch(
  params: HybridSearchParamsWithoutDiagnostic,
  config?: Config
): Promise<HybridSearchResult[]>
export async function hybridSearch(
  params: HybridSearchParams,
  config?: Config
): Promise<HybridSearchResult[] | DiagnosticSearchResults>
export async function hybridSearch(
  params: HybridSearchParams,
  config: Config = DEFAULT_CONFIG
): Promise<HybridSearchResult[] | DiagnosticSearchResults> {
  try {
    const { table } = await ensureClient(config)

    const abortSignal = params.signal
    if (abortSignal?.aborted) {
      throw new Error('Search aborted')
    }

    const searchCfg = resolveHybridSearchConfig(params)

    const baseFilter = buildFilter({
      project: params.project,
      ancestorProjects: params.ancestorProjects,
      linkedWorkspaces: params.linkedWorkspaces,
      includeGlobal: Boolean(params.project),
      onlySharedScopes: params.onlySharedScopes,
      type: params.type,
      excludeDeprecated: params.excludeDeprecated,
      maxTimestamp: params.maxTimestamp
    })

    const outputFields = params.includeEmbeddings
      ? [...OUTPUT_FIELDS, 'embedding']
      : OUTPUT_FIELDS

    const keywordBatches: HybridKeywordCandidate[][] = []
    if (searchCfg.effectiveKeywordQueries.length > 0 && searchCfg.keywordWeight > 0) {
      if (abortSignal?.aborted) {
        throw new Error('Search aborted')
      }
      const extractBm25Score = (row: unknown): number | undefined => {
        const rawScore = (row as { _score?: unknown })?._score
        return typeof rawScore === 'number' && Number.isFinite(rawScore) ? rawScore : undefined
      }

      const parseKeywordBatch = (rows: unknown[] | undefined): HybridKeywordCandidate[] => {
        const parsed: HybridKeywordCandidate[] = []
        for (const row of rows ?? []) {
          const record = parseRecordFromRow(row as Record<string, unknown>)
          if (!record) continue
          const bm25Score = extractBm25Score(row)
          parsed.push({
            record,
            ...(bm25Score !== undefined ? { bm25Score } : {})
          })
        }
        return parsed
      }

      const runKeywordQuery = async (needle: string, rowLimit: number): Promise<unknown[]> => {
        const query = table.query()
        const ftsCapable = query as typeof query & {
          fullTextSearch?: (q: string, options?: { columns?: string | string[] }) => typeof query
        }
        if (typeof ftsCapable.fullTextSearch === 'function') {
          try {
            let builder = ftsCapable.fullTextSearch(needle, { columns: [FTS_INDEX_COLUMN] })
            if (baseFilter) builder = builder.where(baseFilter)
            const rows = await builder
              .select([...outputFields, '_score'])
              .limit(rowLimit)
              .toArray()
            return rows ?? []
          } catch (ftsError) {
            logger.debug(`LanceDB BM25 FTS failed for "${needle.slice(0, 60)}", falling back to SQL LIKE:`, ftsError)
            const fallbackFilter = buildKeywordFilter(needle, baseFilter)
            const fallbackRows = await table
              .query()
              .where(fallbackFilter)
              .select(outputFields)
              .limit(rowLimit)
              .toArray()
            return fallbackRows ?? []
          }
        }
        const keywordFilter = buildKeywordFilter(needle, baseFilter)
        const keywordRows = await query
          .where(keywordFilter)
          .select(outputFields)
          .limit(rowLimit)
          .toArray()
        return keywordRows ?? []
      }

      if (searchCfg.effectiveKeywordQueries.length === 1) {
        const keywordRows = await runKeywordQuery(searchCfg.effectiveKeywordQueries[0], searchCfg.keywordLimit)
        keywordBatches.push(parseKeywordBatch(keywordRows))
      } else {
        // Fetch a per-needle window, then spend the aggregate keywordLimit by
        // interleaving unique rows so broad needles cannot starve rare ones.
        for (const keywordQuery of searchCfg.effectiveKeywordQueries) {
          if (abortSignal?.aborted) {
            throw new Error('Search aborted')
          }
          const keywordRows = await runKeywordQuery(keywordQuery, searchCfg.perNeedleLimit)
          keywordBatches.push(parseKeywordBatch(keywordRows))
        }
      }
    }

    const vectorCandidates: HybridVectorCandidate[] = []
    if (searchCfg.vectorWeight > 0 && (params.embedding || searchCfg.trimmedQuery.length > 0)) {
      if (abortSignal?.aborted) {
        throw new Error('Search aborted')
      }
      const rawVector = params.embedding ?? await embed(searchCfg.trimmedQuery, config, { signal: abortSignal })
      const vector = Array.isArray(rawVector) ? rawVector : Array.from(rawVector)
      ensureEmbeddingDim(vector, config.embeddings.dimensions ?? EMBEDDING_DIM)

      const vq = table
        .vectorSearch(vector)
        .distanceType('cosine')
      if (baseFilter) vq.where(baseFilter)
      vq.select([...outputFields, '_distance'])
      vq.limit(searchCfg.vectorLimit)
      const vectorRows = await vq.toArray()

      for (const row of vectorRows ?? []) {
        const rawDistance = (row as { _distance?: unknown })._distance
        if (typeof rawDistance !== 'number' || !Number.isFinite(rawDistance)) {
          logger.debug(`Skipping vector search row with missing/invalid _distance: ${String(rawDistance)}`)
          continue
        }
        const similarity = 1 - rawDistance
        if (!searchCfg.diagnostic && similarity < searchCfg.minSimilarity) {
          continue
        }
        const record = parseRecordFromRow(row as Record<string, unknown>)
        if (!record) continue
        vectorCandidates.push({ record, similarity })
      }
    }

    return fuseHybridSearchCandidates({
      keywordBatches,
      keywordLimit: searchCfg.keywordLimit,
      vectorCandidates,
      limit: searchCfg.limit,
      vectorWeight: searchCfg.vectorWeight,
      keywordWeight: searchCfg.keywordWeight,
      minSimilarity: searchCfg.minSimilarity,
      minScore: searchCfg.minScore,
      usageRatioWeight: searchCfg.usageRatioWeight,
      diagnostic: searchCfg.diagnostic
    })
  } catch (error) {
    console.error('[claude-memory] hybridSearch failed:', error)
    throw error
  }
}

export async function findSimilar(
  record: MemoryRecord,
  similarityThreshold: number = SIMILARITY_THRESHOLDS.EXTRACTION_DEDUP,
  limit: number = 5,
  config: Config = DEFAULT_CONFIG,
  extraFilter?: string,
  options?: Parameters<MemoryStore['findSimilarToRecord']>[3]
): Promise<Array<{ record: MemoryRecord; similarity: number }>> {
  try {
    const { table } = await ensureClient(config)

    const vector = record.embedding ?? await embed(buildEmbeddingInput(record), config)
    ensureEmbeddingDim(vector, config.embeddings.dimensions ?? EMBEDDING_DIM)

    const project = resolveProject(record)
    const includeSharedScopes = options?.includeSharedScopes === true && !options.sameScopeAndProject
    const baseFilter = buildFilter({
      project,
      includeGlobal: includeSharedScopes,
      onlySharedScopes: includeSharedScopes && !project,
      type: options?.crossType === true ? undefined : record.type,
      excludeId: record.id,
      excludeDeprecated: true
    })
    const scope = normalizeScope(record.scope)
    const exactScope = scope === 'project' ? "(scope = 'project' OR scope IS NULL)" : `scope = '${scope}'`
    const exactProject = project ? `project = '${escapeFilterValue(project)}'` : "(project = '' OR project IS NULL)"
    const filterParts = [baseFilter, extraFilter, ...(options?.sameScopeAndProject ? [exactScope, exactProject] : [])]
      .filter((part): part is string => Boolean(part && part.trim()))
    const filter = filterParts.length > 0 ? filterParts.join(' AND ') : undefined

    const vq = table.vectorSearch(vector).distanceType('cosine')
    if (filter) vq.where(filter)
    vq.select([...OUTPUT_FIELDS, '_distance'])
    vq.limit(limit)

	    const rows = await vq.toArray()

	    const matches: Array<{ record: MemoryRecord; similarity: number }> = []
	    for (const row of rows ?? []) {
	      const rawDistance = (row as any)._distance
	      if (typeof rawDistance !== 'number' || !Number.isFinite(rawDistance)) {
	        logger.debug(`Skipping findSimilar row with missing/invalid _distance: ${String(rawDistance)}`)
	        continue
	      }
	      const similarity = 1 - rawDistance
	      if (similarity < similarityThreshold) continue
	      const record = parseRecordFromRow(row as Record<string, unknown>)
	      if (!record) continue
	      matches.push({ record, similarity })
	    }

	    matches.sort((a, b) => b.similarity - a.similarity)
	    return matches
	  } catch (error) {
    console.error('[claude-memory] findSimilar failed:', error)
    throw error
  }
}

export async function vectorSearchSimilar(
  embedding: number[],
  options: {
    filter?: string
    limit?: number
    similarityThreshold?: number
  },
  config: Config = DEFAULT_CONFIG
): Promise<Array<{ record: MemoryRecord; similarity: number }>> {
  try {
    const { table } = await ensureClient(config)
    ensureEmbeddingDim(embedding, config.embeddings.dimensions ?? EMBEDDING_DIM)

    const limit = options.limit ?? 10
    const similarityThreshold = options.similarityThreshold ?? 0

    const vq = table.vectorSearch(embedding).distanceType('cosine')
    if (options.filter) vq.where(options.filter)
    vq.select([...OUTPUT_FIELDS, '_distance'])
    vq.limit(limit)

	    const rows = await vq.toArray()

	    const matches: Array<{ record: MemoryRecord; similarity: number }> = []
	    for (const row of rows ?? []) {
	      const rawDistance = (row as any)._distance
	      if (typeof rawDistance !== 'number' || !Number.isFinite(rawDistance)) {
	        logger.debug(`Skipping vectorSearchSimilar row with missing/invalid _distance: ${String(rawDistance)}`)
	        continue
	      }
	      const similarity = 1 - rawDistance
	      if (similarity < similarityThreshold) continue
	      const record = parseRecordFromRow(row as Record<string, unknown>)
	      if (!record) continue
	      matches.push({ record, similarity })
	    }

	    matches.sort((a, b) => b.similarity - a.similarity)
	    return matches
	  } catch (error) {
    console.error('[claude-memory] vectorSearchSimilar failed:', error)
    throw error
  }
}

export async function bm25Search(
  params: {
    query: string
    limit?: number
    project?: string
    ancestorProjects?: string[]
    linkedWorkspaces?: string[]
    includeGlobal?: boolean
    onlySharedScopes?: boolean
    type?: RecordType
    types?: RecordType[]
    excludeDeprecated?: boolean
    maxTimestamp?: number
    includeEmbeddings?: boolean
    signal?: AbortSignal
  },
  config: Config = DEFAULT_CONFIG
): Promise<HybridSearchResult[]> {
  const trimmed = params.query.trim()
  if (!trimmed) return []
  if (params.signal?.aborted) {
    throw new Error('Search aborted')
  }

  const { table } = await ensureClient(config)
  const limit = Math.max(1, params.limit ?? 20)
  const baseFilter = buildFilter({
    project: params.project,
    ancestorProjects: params.ancestorProjects,
    linkedWorkspaces: params.linkedWorkspaces,
    includeGlobal: params.includeGlobal ?? Boolean(params.project),
    onlySharedScopes: params.onlySharedScopes,
    type: params.type,
    types: params.types,
    excludeDeprecated: params.excludeDeprecated ?? true,
    maxTimestamp: params.maxTimestamp
  })
  const outputFields = params.includeEmbeddings
    ? [...OUTPUT_FIELDS, 'embedding']
    : OUTPUT_FIELDS

  const query = table.query()
  const ftsCapable = query as typeof query & {
    fullTextSearch?: (q: string, options?: { columns?: string | string[] }) => typeof query
  }

  let rows: unknown[] = []
  if (typeof ftsCapable.fullTextSearch === 'function') {
    try {
      let builder = ftsCapable.fullTextSearch(trimmed, { columns: [FTS_INDEX_COLUMN] })
      if (baseFilter) builder = builder.where(baseFilter)
      rows = (await builder
        .select([...outputFields, '_score'])
        .limit(limit)
        .toArray()) ?? []
    } catch (error) {
      logger.debug(`bm25Search FTS failed for "${trimmed.slice(0, 60)}", falling back to SQL LIKE:`, error)
      const fallbackFilter = buildKeywordFilter(trimmed, baseFilter)
      rows = (await table
        .query()
        .where(fallbackFilter)
        .select(outputFields)
        .limit(limit)
        .toArray()) ?? []
    }
  } else {
    const keywordFilter = buildKeywordFilter(trimmed, baseFilter)
    rows = (await query
      .where(keywordFilter)
      .select(outputFields)
      .limit(limit)
      .toArray()) ?? []
  }

  const results: HybridSearchResult[] = []
  for (const row of rows) {
    const record = parseRecordFromRow(row as Record<string, unknown>)
    if (!record) continue
    const rawScore = (row as { _score?: unknown })?._score
    const bm25Score = typeof rawScore === 'number' && Number.isFinite(rawScore) ? rawScore : 1
    results.push({
      record,
      similarity: 0,
      keywordMatch: true,
      bm25Score,
      score: bm25Score
    })
  }
  return results
}

export function escapeLikeValue(value: string): string {
  // Escape SQL LIKE wildcards. We also escape backslashes since we use backslash as the escape char.
  const escapedSlashes = value.replace(/\\/g, '\\\\')
  const escapedWildcards = escapedSlashes.replace(/[%_]/g, '\\$&')
  return escapeFilterValue(escapedWildcards)
}

export function buildFilter(filters?: UnifiedMemoryFilterInput): string | undefined {
  if (!filters) return undefined
  const normalized = normalizeMemoryFilter(filters)
  const parts: string[] = []

  if (normalized.allowedProjects.length > 0) {
    const projectClause = normalized.allowedProjects.length === 1
      ? `project = '${escapeFilterValue(normalized.allowedProjects[0])}'`
      : `project IN (${normalized.allowedProjects.map(p => `'${escapeFilterValue(p)}'`).join(', ')})`
    if (normalized.includeGlobal && normalized.includeEnvironment) {
      parts.push(`(${projectClause} OR scope = 'global' OR scope = 'environment')`)
    } else if (normalized.includeGlobal) {
      parts.push(`(${projectClause} OR scope = 'global')`)
    } else if (normalized.includeEnvironment) {
      parts.push(`(${projectClause} OR scope = 'environment')`)
    } else {
      parts.push(projectClause)
    }
  } else if (normalized.onlySharedScopes) {
    parts.push(normalized.includeEnvironment ? `(scope = 'global' OR scope = 'environment')` : `scope = 'global'`)
  }

  if (normalized.allowedTypes && normalized.allowedTypes.length > 0) {
    parts.push(
      normalized.allowedTypes.length === 1
        ? `type = '${escapeFilterValue(normalized.allowedTypes[0])}'`
        : `type IN (${normalized.allowedTypes.map(t => `'${escapeFilterValue(t)}'`).join(', ')})`
    )
  }

  if (normalized.excludeType) {
    parts.push(`type <> '${escapeFilterValue(normalized.excludeType)}'`)
  }

  if (normalized.excludedIds.length === 1 && !filters.excludeIds?.length) {
    parts.push(`id <> '${escapeFilterValue(normalized.excludedIds[0])}'`)
  } else if (normalized.excludedIds.length > 0) {
    const escaped = normalized.excludedIds.map(id => `'${escapeFilterValue(id)}'`).join(', ')
    parts.push(`id NOT IN (${escaped})`)
  }

  if (normalized.excludeDeprecated) {
    parts.push('deprecated = false')
  }

  if (normalized.maxTimestamp !== undefined) {
    parts.push(`timestamp < ${normalized.maxTimestamp}`)
  }

  if (normalized.minFailureCount !== undefined) {
    parts.push(`failure_count >= ${normalized.minFailureCount}`)
  }

  if (normalized.minRetrievalCount !== undefined) {
    parts.push(`retrieval_count >= ${normalized.minRetrievalCount}`)
  }

  if (normalized.uncheckedField) {
    const columnMap = {
      lastConsolidationCheck: 'last_consolidation_check',
      lastCrossTypeConsolidationCheck: 'last_cross_type_consolidation_check',
      lastConflictCheck: 'last_conflict_check'
    } as const
    const col = columnMap[normalized.uncheckedField]
    if (normalized.uncheckedBefore !== undefined) {
      parts.push(`(${col} = 0 OR ${col} < ${normalized.uncheckedBefore})`)
    } else {
      parts.push(`${col} = 0`)
    }
  }

  if (parts.length === 0) return undefined
  return parts.join(' AND ')
}

export function buildKeywordFilter(query: string | string[], baseFilter?: string): string {
  const queries = Array.isArray(query) ? query : [query]
  const likeClauses = queries
    .filter(q => q.trim().length > 0)
    .map(q => {
      const escaped = escapeLikeValue(q)
      return `lower(exact_text) LIKE lower('%${escaped}%') ESCAPE '\\'`
    })
  if (likeClauses.length === 0) {
    return baseFilter ?? '1=1'
  }
  const keywordClause = likeClauses.length === 1 ? likeClauses[0] : `(${likeClauses.join(' OR ')})`
  if (!baseFilter) return keywordClause
  return `${baseFilter} AND ${keywordClause}`
}

export function computeUsageRatio(record: MemoryRecord): number {
  const retrievalCount = record.retrievalCount ?? 0
  const usageCount = record.usageCount ?? 0
  if (usageCount <= 0) return 0
  return Math.min(usageCount / Math.max(retrievalCount, 1), 1)
}
