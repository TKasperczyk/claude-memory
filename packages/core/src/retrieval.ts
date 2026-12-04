import {
  buildContext,
  stripNoiseWords,
  type ContextSignals
} from './context.js'
import { buildExclusionReason, mergeNearMisses } from './diagnostics.js'
import type { EmbeddingClient, EmbeddingVector } from './embeddings.js'
import { ENTITY_TOKEN_PATTERN, extractEntityNeedles } from './entities.js'
import { recordLlmUsage } from './llm-helpers.js'
import {
  systemClock,
  type Clock,
  type LlmTransport,
  type MemoryRetrievalStore,
  type MemoryStore,
  type SessionSuppressionStore,
  type TokenUsageRecorder,
  type TranscriptContextProvider,
  type TranscriptContextTurn
} from './ports.js'
import {
  computeSmoothedUtility,
  computeUnifiedScore,
  cosineSimilarity,
  searchRankedCandidates,
  sortByScore
} from './ranked-search.js'
import {
  generateRetrievalQueryPlanCore,
  type RetrievalQueryPlanGenerationResult
} from './retrieval-query-generator.js'
import {
  rerankRetrievedCandidatesCore,
  type RerankCandidatesResult
} from './retrieval-reranker.js'
import { truncateText, withTimeout } from './shared.js'
import type {
  DiagnosticContextResult,
  DiagnosticQueryInfo,
  DiagnosticSearchResults,
  ExclusionReason,
  HybridSearchResult,
  InjectionBudgetConfig,
  InjectionConfig,
  InjectionSessionRecord,
  MemoryRecord,
  NearMissRecord,
  RelationKind,
  RetrievalSettings,
  SuppressionMode
} from './types.js'

const FALLBACK_KEYWORD_STOPWORDS = new Set([
  'a', 'about', 'advice', 'an', 'and', 'anything', 'are', 'as', 'at', 'be',
  'but', 'by', 'can', 'check', 'code', 'command', 'config', 'continue',
  'could', 'data', 'did', 'do', 'does', 'e.g', 'error', 'explain', 'file',
  'find', 'for', 'from', 'get', 'got', 'had', 'has', 'have', 'help', 'how',
  'i', 'i.e', 'if', 'in', 'into', 'is', 'it', 'issue', 'know', 'make', 'me',
  'my', 'need', 'needs', 'no', 'of', 'ok', 'okay', 'on', 'or', 'our',
  'output', 'please', 'problem', 'project', 'remember', 'run', 'save',
  'should', 'skill', 'status', 'stuff', 'tell', 'that', 'the', 'their',
  'them', 'then', 'there', 'these', 'they', 'thing', 'things', 'this',
  'those', 'to', 'use', 'used', 'using', 'was', 'we', 'were', 'what',
  'whats', 'when', 'where', 'which', 'who', 'why', 'with', 'without',
  'would', 'yes', 'you', 'your'
])

const FALLBACK_SHORT_TECH_KEYWORDS = new Set([
  'api', 'dns', 'ip', 'jq', 'k8s', 'sql', 'ssh', 'tcp', 'udp'
])

const FALLBACK_TOKEN_PATTERN = ENTITY_TOKEN_PATTERN
const ENTITY_NEEDLE_CAP = 3
const HOOK_EMBEDDING_TIMEOUT_MS = 4500
const MAX_SCALED_EMBEDDING_TIMEOUT_MS = 15000
const RETRIEVAL_POST_HAIKU_HEADROOM_MS = 2500
const RETRIEVAL_SEARCH_HEADROOM_MS = 1000
const STAGE1_POOL_LIMIT = 25
const RRF_K = 60
const RRF_TIE_EPSILON = 1e-6
const UTILITY_NUDGE_WEIGHT = 0.005
export const SHARED_SCOPE_MIN_SIMILARITY = 0.55

function assignTieAwareDenseRanks<T>(
  items: readonly T[],
  getScore: (item: T) => number
): number[] {
  if (items.length === 0) return []
  const indexed = items.map((item, idx) => {
    const raw = getScore(item)
    return { item, idx, score: Number.isFinite(raw) ? raw : 0 }
  })
  indexed.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.idx - b.idx))

  const ranks = new Array<number>(items.length)
  let currentRank = 0
  let groupAnchorScore = indexed[0]!.score
  ranks[indexed[0]!.idx] = 0

  for (let i = 1; i < indexed.length; i += 1) {
    const entry = indexed[i]!
    if (groupAnchorScore - entry.score > RRF_TIE_EPSILON) {
      currentRank += 1
      groupAnchorScore = entry.score
    }
    ranks[entry.idx] = currentRank
  }
  return ranks
}

export function computeEmbeddingTimeoutMs(prePromptTimeoutMs: number): number {
  if (!Number.isFinite(prePromptTimeoutMs) || prePromptTimeoutMs <= 10_000) {
    return HOOK_EMBEDDING_TIMEOUT_MS
  }
  return Math.min(MAX_SCALED_EMBEDDING_TIMEOUT_MS, Math.max(HOOK_EMBEDDING_TIMEOUT_MS, prePromptTimeoutMs - 5_500))
}

export interface RetrievalRequest {
  prompt: string
  cwd: string
  transcriptPath?: string
  sessionId?: string
  skipSuppressionWriteback?: boolean
  maxTimestamp?: number
}

export interface RetrievalTelemetry {
  pipeline: 'stage2-rerank' | 'legacy'
  project?: string
  stage1CandidateCount: number
  bm25HitCount: number
  vectorHitCount: number
  suppressedCount: number
  rerankerCalled: boolean
  rerankerAbstained: boolean
  rerankerFallback: boolean
  abstainReason?: string
  stage1EmbedMs?: number
  stage1SearchMs?: number
  stage2RerankMs?: number
}

export interface RetrievalDiagnostics {
  search: DiagnosticSearchResults
  context: DiagnosticContextResult
}

export interface RetrievalResult {
  context: string | null
  signals: ContextSignals
  results: HybridSearchResult[]
  injectedRecords: MemoryRecord[]
  timedOut: boolean
  diagnostics?: RetrievalDiagnostics
  suppressionWritebackVersion?: number
  telemetry?: RetrievalTelemetry
  stage1Candidates?: HybridSearchResult[]
}

export interface CoreRetrievalInput {
  prompt: string
  cwd: string
  signals: ContextSignals
  settings: RetrievalSettings
  injectionConfig: InjectionBudgetConfig
  project?: string
  ancestorProjects?: string[]
  linkedWorkspaces?: string[]
  onlySharedScopes?: boolean
  sessionId?: string
  skipSuppressionWriteback?: boolean
  maxTimestamp?: number
  diagnostic?: boolean
  turns?: TranscriptContextTurn[]
  /** Optional explicit semanticProject for searchMemories/rankedSearch */
  semanticProject?: string
  semanticAncestorProjects?: string[]
  /** Optional caller abort signal (e.g., HTTP request cancellation). */
  signal?: AbortSignal
  /** Optional absolute epoch-ms deadline capping retrieval and Stage-2 rerank budgets. */
  deadlineMs?: number
}

export interface CoreRetrievalDeps {
  store: MemoryRetrievalStore
  embedder: EmbeddingClient
  llm?: LlmTransport
  clock?: Clock
  sessionStore?: SessionSuppressionStore
  tokenUsage?: TokenUsageRecorder
  transcriptProvider?: TranscriptContextProvider
  loadEntityVocabulary?: () => Promise<ReadonlySet<string>>
  normalizeProject?: (projectPath: string) => string
  initStore?: () => Promise<void>
  closeStore?: () => void | Promise<void>
  closeOnTimeout?: boolean
  contextPreamble?: string
  formatProjectLabel?: (project: string) => string
}

type SearchMemoriesDiagnostics = {
  search: DiagnosticSearchResults
  mmrExclusions: NearMissRecord[]
}

type SearchMemoriesResult = {
  results: HybridSearchResult[]
  promptEmbedding?: number[]
  suppressionStateVersion: number
  diagnostics?: SearchMemoriesDiagnostics
  telemetry?: RetrievalTelemetry
  stage1Candidates?: HybridSearchResult[]
}

function toNumberArray(vec: EmbeddingVector | undefined): number[] | undefined {
  if (!vec) return undefined
  return Array.isArray(vec) ? vec : Array.from(vec)
}

export async function retrieveContextCore(
  input: CoreRetrievalInput,
  deps: CoreRetrievalDeps
): Promise<RetrievalResult> {
  if (!input.prompt || !input.prompt.trim()) {
    return {
      context: null,
      signals: { errors: [], commands: [] },
      results: [],
      injectedRecords: [],
      timedOut: false
    }
  }

  if (input.signal?.aborted) {
    return {
      context: null,
      signals: input.signals,
      results: [],
      injectedRecords: [],
      timedOut: false
    }
  }

  const clock = deps.clock ?? systemClock
  const diagnostic = input.diagnostic === true
  const closeOnTimeout = deps.closeOnTimeout === true
  const now = clock.now()
  const settingsDeadlineMs = now + input.settings.prePromptTimeoutMs
  const deadlineMs = input.deadlineMs !== undefined
    ? Math.min(settingsDeadlineMs, input.deadlineMs)
    : settingsDeadlineMs
  const effectiveTimeoutMs = Math.max(0, deadlineMs - now)
  if (input.deadlineMs !== undefined && effectiveTimeoutMs <= 0) {
    return {
      context: null,
      signals: input.signals,
      results: [],
      injectedRecords: [],
      timedOut: true
    }
  }
  const runtimeConfig: InjectionConfig = { injection: input.injectionConfig }

  const result = await withTimeout(async (signal) => {
    const unregister = closeOnTimeout && deps.closeStore
      ? registerAbortCleanup(signal, () => {
          void deps.closeStore?.()
        })
      : () => {}
    try {
      if (deps.initStore) {
        await deps.initStore()
      }
      if (signal.aborted) {
        throw new Error('Retrieval aborted')
      }
      const searchResult = await searchMemoriesCore(input, deps, signal, deadlineMs)
      if (signal.aborted) {
        throw new Error('Retrieval aborted')
      }
      const results = searchResult.results

      if (diagnostic) {
        const contextResult = buildContext(results, runtimeConfig, {
          diagnostic: true,
          mmrExclusions: searchResult.diagnostics?.mmrExclusions,
          nowMs: clock.now(),
          formatProjectLabel: deps.formatProjectLabel,
          preamble: deps.contextPreamble
        })
        const injectedRecords = contextResult.injectedRecords.map(item => item.record)
        const suppressionWritebackVersion = signal.aborted
          ? undefined
          : await updateRetrievalPromptState(
              input.sessionId,
              searchResult,
              input.settings,
              deps.sessionStore,
              clock,
              input.skipSuppressionWriteback
            )
        return {
          context: contextResult.context || null,
          results,
          injectedRecords,
          suppressionWritebackVersion,
          telemetry: searchResult.telemetry,
          stage1Candidates: searchResult.stage1Candidates,
          diagnostics: searchResult.diagnostics
            ? { search: searchResult.diagnostics.search, context: contextResult }
            : undefined
        }
      }

      if (results.length === 0) {
        const suppressionWritebackVersion = signal.aborted
          ? undefined
          : await updateRetrievalPromptState(
              input.sessionId,
              searchResult,
              input.settings,
              deps.sessionStore,
              clock,
              input.skipSuppressionWriteback
            )
        return {
          context: null,
          results,
          injectedRecords: [],
          suppressionWritebackVersion,
          telemetry: searchResult.telemetry,
          stage1Candidates: searchResult.stage1Candidates
        }
      }

      const { context, records: injectedRecords } = buildContext(results, runtimeConfig, {
        nowMs: clock.now(),
        formatProjectLabel: deps.formatProjectLabel,
        preamble: deps.contextPreamble
      })
      const suppressionWritebackVersion = signal.aborted
        ? undefined
        : await updateRetrievalPromptState(
            input.sessionId,
            searchResult,
            input.settings,
            deps.sessionStore,
            clock,
            input.skipSuppressionWriteback
          )
      return {
        context: context || null,
        results,
        injectedRecords,
        suppressionWritebackVersion,
        telemetry: searchResult.telemetry,
        stage1Candidates: searchResult.stage1Candidates
      }
    } finally {
      unregister()
    }
  }, {
    timeoutMs: effectiveTimeoutMs,
    signal: input.signal,
    ...(closeOnTimeout && deps.closeStore ? {
      onTimeout: () => {
        void deps.closeStore?.()
      }
    } : {})
  })

  if (!result.completed) {
    return {
      context: null,
      signals: input.signals,
      results: [],
      injectedRecords: [],
      timedOut: result.timedOut
    }
  }

  return {
    context: result.value?.context ?? null,
    signals: input.signals,
    results: result.value?.results ?? [],
    injectedRecords: result.value?.injectedRecords ?? [],
    timedOut: false,
    diagnostics: result.value?.diagnostics,
    suppressionWritebackVersion: result.value?.suppressionWritebackVersion,
    telemetry: result.value?.telemetry,
    stage1Candidates: result.value?.stage1Candidates
  }
}

export async function runStage1Stage2Retrieval(args: {
  input: CoreRetrievalInput
  cleanPrompt: string
  session: InjectionSessionRecord | null
  suppressionStateVersion: number
  deps: CoreRetrievalDeps
  signal?: AbortSignal
  deadlineMs?: number
}): Promise<SearchMemoriesResult> {
  const { input, cleanPrompt, session, deps, signal, deadlineMs } = args
  const clock = deps.clock ?? systemClock
  const settings = input.settings
  const project = input.project
  const ancestorProjects = input.ancestorProjects ?? []
  const linkedWorkspaces = input.linkedWorkspaces ?? []
  const onlySharedScopes = input.onlySharedScopes ?? false
  const diagnostic = input.diagnostic === true
  let suppressionStateVersion = args.suppressionStateVersion

  const stage1MinSimilarity = settings.stage1MinSimilarity ?? 0.45
  const rerankCandidateLimit = settings.rerankCandidateLimit ?? 18
  const rerankMaxRecords = Math.min(
    settings.rerankMaxRecords ?? 3,
    Math.max(1, input.injectionConfig.maxRecords)
  )
  const rerankTimeoutMs = settings.rerankTimeoutMs ?? 4000

  const rawSemanticQuery = buildSemanticQuery(cleanPrompt, input.signals, settings)
  const signalNeedles = [
    ...input.signals.errors.slice(0, settings.maxKeywordErrors),
    ...input.signals.commands.slice(0, settings.maxKeywordCommands)
  ].slice(0, settings.maxKeywordQueries)
  const broadBm25Query = truncateText(cleanPrompt, 400).trim()
  const bm25QueryLabels: string[] = [
    ...signalNeedles,
    ...(broadBm25Query ? [broadBm25Query] : [])
  ]

  const baseEmbeddingTimeoutMs = computeEmbeddingTimeoutMs(settings.prePromptTimeoutMs)
  const embeddingTimeoutMs = deadlineMs !== undefined
    ? Math.max(100, Math.min(baseEmbeddingTimeoutMs, Math.max(100, deadlineMs - clock.now() - 250)))
    : baseEmbeddingTimeoutMs
  const embedStartMs = clock.now()
  let stage1EmbedMs = 0
  const rawEmbedPromise: Promise<{ embedding?: number[]; error?: unknown; aborted?: boolean }> = rawSemanticQuery
    ? deps.embedder.embed([rawSemanticQuery], { signal, timeoutMs: embeddingTimeoutMs })
        .then(vectors => {
          stage1EmbedMs = clock.now() - embedStartMs
          return { embedding: toNumberArray(vectors[0]) }
        })
        .catch(error => {
          stage1EmbedMs = clock.now() - embedStartMs
          return { error, aborted: Boolean(signal?.aborted) }
        })
    : Promise.resolve({})

  const searchStartMs = clock.now()
  const signalBm25Promise: Promise<HybridSearchResult[]> = signalNeedles.length > 0
    ? deps.store.hybridSearch({
        query: signalNeedles[0],
        keywordQueries: signalNeedles,
        limit: 20,
        keywordLimit: 20,
        project,
        ancestorProjects,
        linkedWorkspaces,
        onlySharedScopes,
        excludeDeprecated: true,
        maxTimestamp: input.maxTimestamp,
        vectorWeight: 0,
        keywordWeight: 1,
        usageRatioWeight: 0,
        includeEmbeddings: true,
        signal
      }).catch(error => {
        if (signal?.aborted) throw error
        console.error('[claude-memory] Stage-1 signal BM25 search failed:', error)
        return []
      })
    : Promise.resolve([])

  const broadBm25Promise: Promise<HybridSearchResult[]> = broadBm25Query
    ? deps.store.hybridSearch({
        query: broadBm25Query,
        keywordQueries: [broadBm25Query],
        limit: STAGE1_POOL_LIMIT,
        keywordLimit: STAGE1_POOL_LIMIT,
        project,
        ancestorProjects,
        linkedWorkspaces,
        onlySharedScopes,
        excludeDeprecated: true,
        maxTimestamp: input.maxTimestamp,
        vectorWeight: 0,
        keywordWeight: 1,
        usageRatioWeight: 0,
        includeEmbeddings: true,
        signal
      }).catch(error => {
        if (signal?.aborted) throw error
        console.error('[claude-memory] Stage-1 prompt BM25 search failed:', error)
        return []
      })
    : Promise.resolve([])

  const [embedOutcome, signalBm25Results, broadBm25Results] = await Promise.all([
    rawEmbedPromise,
    signalBm25Promise,
    broadBm25Promise
  ])
  if (embedOutcome.aborted || (signal?.aborted && embedOutcome.error)) {
    throw embedOutcome.error ?? new Error('Retrieval aborted')
  }
  const rawPromptEmbedding = embedOutcome.embedding
  if (embedOutcome.error) {
    console.error('[claude-memory] Stage-1 embedding failed; continuing with BM25 candidates:', embedOutcome.error)
  }

  let vectorResults: HybridSearchResult[] = []
  if (rawPromptEmbedding) {
    try {
      vectorResults = await deps.store.hybridSearch({
        query: '',
        embedding: rawPromptEmbedding,
        limit: STAGE1_POOL_LIMIT,
        project,
        ancestorProjects,
        linkedWorkspaces,
        onlySharedScopes,
        excludeDeprecated: true,
        maxTimestamp: input.maxTimestamp,
        vectorWeight: 1,
        keywordWeight: 0,
        minSimilarity: stage1MinSimilarity,
        minScore: 0,
        usageRatioWeight: 0,
        includeEmbeddings: true,
        signal
      })
    } catch (error) {
      if (signal?.aborted) throw error
      console.error('[claude-memory] Stage-1 vector search failed:', error)
    }
  }
  const stage1SearchMs = clock.now() - searchStartMs

  const suppressionResolution = await resolveSuppressedIds({
    sessionId: input.sessionId,
    session,
    embedding: rawPromptEmbedding,
    settings,
    sessionStore: deps.sessionStore,
    skipWriteback: input.skipSuppressionWriteback === true || Boolean(signal?.aborted),
    stateVersion: suppressionStateVersion
  })
  const suppressedIds = suppressionResolution.ids
  suppressionStateVersion = suppressionResolution.stateVersion

  type Stage1Entry = {
    item: HybridSearchResult
    vecRank?: number
    bm25Rank?: number
    signalMatch: boolean
    smoothedUtility: number
    fusionScore: number
    relevance: number
  }
  const merged = new Map<string, Stage1Entry>()
  const signalBm25Ids = new Set<string>()
  const bm25HitIds = new Set<string>()
  const vectorHitIds = new Set<string>()

  const upsertBm25 = (list: HybridSearchResult[], isSignal: boolean): void => {
    const bm25Ranks = assignTieAwareDenseRanks(list, hit => hit.bm25Score ?? hit.score)
    list.forEach((hit, idx) => {
      const rank = bm25Ranks[idx]!
      const id = hit.record.id
      bm25HitIds.add(id)
      if (isSignal) signalBm25Ids.add(id)
      const existing = merged.get(id)
      if (existing) {
        existing.item.keywordMatch = true
        if (hit.bm25Score !== undefined) {
          existing.item.bm25Score = Math.max(existing.item.bm25Score ?? 0, hit.bm25Score)
        }
        existing.bm25Rank = existing.bm25Rank === undefined ? rank : Math.min(existing.bm25Rank, rank)
        existing.signalMatch = existing.signalMatch || isSignal
      } else {
        merged.set(id, {
          item: { ...hit, keywordMatch: true },
          bm25Rank: rank,
          signalMatch: isSignal,
          smoothedUtility: 0,
          fusionScore: 0,
          relevance: 0
        })
      }
    })
  }

  upsertBm25(signalBm25Results, true)
  // Fail closed when prompt embedding is unavailable: never admit broad-BM25-only
  // candidates to Stage-1/Stage-2, keeping only exact error/command signal hits.
  if (rawPromptEmbedding) {
    upsertBm25(broadBm25Results, false)
  }

  const vecRanks = assignTieAwareDenseRanks(vectorResults, hit => hit.similarity)
  vectorResults.forEach((hit, idx) => {
    const rank = vecRanks[idx]!
    const id = hit.record.id
    vectorHitIds.add(id)
    const existing = merged.get(id)
    if (existing) {
      existing.item.similarity = Math.max(existing.item.similarity, hit.similarity)
      existing.vecRank = existing.vecRank === undefined ? rank : Math.min(existing.vecRank, rank)
    } else {
      merged.set(id, {
        item: { ...hit },
        vecRank: rank,
        signalMatch: false,
        smoothedUtility: 0,
        fusionScore: 0,
        relevance: 0
      })
    }
  })

  for (const entry of merged.values()) {
    const rec = entry.item.record
    if (entry.item.similarity === 0 && rawPromptEmbedding && rec.embedding && rec.embedding.length > 0) {
      entry.item.similarity = cosineSimilarity(rawPromptEmbedding, rec.embedding)
    }
    const smoothedUtility = computeSmoothedUtility(rec)
    entry.smoothedUtility = smoothedUtility
    const isProjectMatch = Boolean(project && rec.project === project)
    const isLinkedMatch = Boolean(!isProjectMatch && rec.project && linkedWorkspaces.includes(rec.project))
    const unified = computeUnifiedScore({
      similarity: entry.item.similarity,
      keywordMatch: entry.item.keywordMatch,
      usageRatio: smoothedUtility,
      projectMatch: isProjectMatch || isLinkedMatch,
      settings
    })
    entry.item.score = unified.total
    entry.relevance = unified.relevance

    const vecRrf = entry.vecRank !== undefined ? 1 / (RRF_K + entry.vecRank + 1) : 0
    const bm25Rrf = entry.bm25Rank !== undefined ? 1 / (RRF_K + entry.bm25Rank + 1) : 0
    const signalBoost = entry.signalMatch ? 0.015 : 0
    const projectNudge = isProjectMatch ? 0.006 : isLinkedMatch ? 0.003 : 0
    const utilityNudge = smoothedUtility * UTILITY_NUDGE_WEIGHT
    entry.fusionScore = vecRrf + bm25Rrf + signalBoost + projectNudge + utilityNudge
  }

  const searchNearMisses = diagnostic ? new Map<string, NearMissRecord>() : null
  const sharedScopeMinSimilarity = Math.max(SHARED_SCOPE_MIN_SIMILARITY, stage1MinSimilarity)
  const stage1Eligible: Stage1Entry[] = []
  let sharedScopeFilteredCount = 0

  for (const entry of merged.values()) {
    const rec = entry.item.record
    const isSharedScope = rec.scope === 'global' || rec.scope === 'environment'
    if (isSharedScope && !entry.signalMatch && entry.item.similarity < sharedScopeMinSimilarity) {
      sharedScopeFilteredCount += 1
      if (diagnostic && searchNearMisses) {
        searchNearMisses.set(rec.id, {
          record: entry.item,
          exclusionReasons: [buildExclusionReason('similarity_below_threshold', sharedScopeMinSimilarity, entry.item.similarity)]
        })
      }
      continue
    }
    stage1Eligible.push(entry)
  }

  const stage1Sorted = stage1Eligible
    .sort((a, b) => {
      if (b.fusionScore !== a.fusionScore) return b.fusionScore - a.fusionScore
      if (b.smoothedUtility !== a.smoothedUtility) return b.smoothedUtility - a.smoothedUtility
      if (b.item.similarity !== a.item.similarity) return b.item.similarity - a.item.similarity
      return (b.item.bm25Score ?? 0) - (a.item.bm25Score ?? 0)
    })
  const stage1Candidates = stage1Sorted.map(entry => entry.item)

  let remaining = stage1Candidates
  let suppressedCount = 0
  if (suppressedIds.size > 0 && remaining.length > 0) {
    const suppressionResult = applyRecentlyInjectedSuppression(remaining, suppressedIds, settings)
    remaining = suppressionResult.results
    suppressedCount = suppressionResult.exclusions.length
    if (diagnostic && searchNearMisses) {
      mergeNearMisses(searchNearMisses, suppressionResult.exclusions)
    }
  }

  let finalResults: HybridSearchResult[] = []
  let rerankerCalled = false
  let rerankerAbstained = false
  let rerankerFallback = false
  let abstainReason: string | undefined
  let stage2RerankMs: number | undefined

  if (remaining.length === 0) {
    rerankerAbstained = true
    abstainReason = stage1Candidates.length > 0
      ? 'all_candidates_suppressed'
      : sharedScopeFilteredCount > 0
        ? 'below_stage1_floor'
        : !rawPromptEmbedding && rawSemanticQuery
          ? 'embedding_unavailable'
          : 'no_stage1_candidates'
  } else {
    const maxSimilarity = remaining.reduce((max, c) => Math.max(max, c.similarity), 0)
    const maxBm25 = remaining.reduce((max, c) => Math.max(max, c.bm25Score ?? 0), 0)
    const hasSignalHit = remaining.some(c => signalBm25Ids.has(c.record.id))

    if (rawPromptEmbedding && !hasSignalHit && maxSimilarity < stage1MinSimilarity && maxBm25 < 2.5) {
      rerankerAbstained = true
      abstainReason = 'below_stage1_floor'
      if (diagnostic && searchNearMisses) {
        for (const item of remaining) {
          searchNearMisses.set(item.record.id, {
            record: item,
            exclusionReasons: [buildExclusionReason('similarity_below_threshold', stage1MinSimilarity, item.similarity)]
          })
        }
      }
    } else {
      const rerankPool = remaining.slice(0, rerankCandidateLimit)
      const remainingBudgetMs = deadlineMs !== undefined
        ? deadlineMs - clock.now()
        : rerankTimeoutMs + 500
      const MIN_STAGE2_RERANK_BUDGET_MS = 850

      let rerankOutcome: RerankCandidatesResult | null = null
      if (remainingBudgetMs >= MIN_STAGE2_RERANK_BUDGET_MS && deps.llm) {
        const effectiveRerankTimeoutMs = Math.min(rerankTimeoutMs, remainingBudgetMs - 300)
        rerankerCalled = true
        rerankOutcome = await rerankRetrievedCandidatesCore({
          prompt: input.prompt,
          cwd: input.cwd,
          project,
          turns: input.turns,
          transcriptProvider: deps.transcriptProvider,
          candidates: rerankPool,
          maxRecords: rerankMaxRecords,
          timeoutMs: effectiveRerankTimeoutMs,
          signal
        }, deps.llm, clock)
      }

      if (rerankOutcome) {
        stage2RerankMs = rerankOutcome.durationMs
        recordLlmUsage({
          recorder: deps.tokenUsage,
          clock,
          source: 'rerank',
          model: rerankOutcome.model,
          usage: rerankOutcome.tokenUsage,
          sessionId: input.sessionId
        })
        finalResults = rerankOutcome.selected.slice(0, Math.max(0, rerankMaxRecords))
        rerankerAbstained = rerankOutcome.abstained || finalResults.length === 0
        abstainReason = rerankOutcome.abstainReason
        if (diagnostic && searchNearMisses) {
          const selectedSet = new Set(finalResults.map(item => item.record.id))
          for (const candidate of rerankPool) {
            if (!selectedSet.has(candidate.record.id)) {
              searchNearMisses.set(candidate.record.id, {
                record: candidate,
                exclusionReasons: [buildExclusionReason('rerank_abstained', 1, 0)]
              })
            }
          }
        }
      } else {
        rerankerFallback = true
        const fallbackCandidates = rawPromptEmbedding
          ? remaining.filter(candidate => {
              if (signalBm25Ids.has(candidate.record.id)) return true
              const entry = merged.get(candidate.record.id)
              const relevance = entry?.relevance ?? candidate.score
              return candidate.similarity >= settings.minSemanticSimilarity && relevance >= settings.minScore
            })
          : []
        finalResults = fallbackCandidates.length > 1
          ? applyMMR(fallbackCandidates, settings.mmrLambda, rerankMaxRecords)
          : fallbackCandidates.slice(0, rerankMaxRecords)
        if (finalResults.length === 0) {
          rerankerAbstained = true
          abstainReason = !rawPromptEmbedding ? 'embedding_unavailable' : 'reranker_fallback_empty'
        }
      }
    }
  }

  const telemetry: RetrievalTelemetry = {
    pipeline: 'stage2-rerank',
    project,
    stage1CandidateCount: stage1Candidates.length,
    bm25HitCount: bm25HitIds.size,
    vectorHitCount: vectorHitIds.size,
    suppressedCount,
    rerankerCalled,
    rerankerAbstained,
    rerankerFallback,
    ...(abstainReason ? { abstainReason } : {}),
    stage1EmbedMs,
    stage1SearchMs,
    ...(stage2RerankMs !== undefined ? { stage2RerankMs } : {})
  }

  const queryInfo: DiagnosticQueryInfo | undefined = diagnostic
    ? {
        semanticQuery: rawSemanticQuery || '',
        keywordQueries: bm25QueryLabels,
        effectivePrompt: cleanPrompt,
        haikuUsed: rerankerCalled
      }
    : undefined

  return {
    results: finalResults,
    promptEmbedding: rawPromptEmbedding,
    suppressionStateVersion,
    telemetry,
    stage1Candidates,
    diagnostics: diagnostic
      ? {
          search: {
            qualified: finalResults,
            nearMisses: Array.from(searchNearMisses?.values() ?? [])
              .sort((a, b) => b.record.similarity - a.record.similarity),
            queryInfo
          },
          mmrExclusions: []
        }
      : undefined
  }
}

async function searchMemoriesCore(
  input: CoreRetrievalInput,
  deps: CoreRetrievalDeps,
  signal?: AbortSignal,
  deadlineMs?: number
): Promise<SearchMemoriesResult> {
  const clock = deps.clock ?? systemClock
  const cleanPrompt = stripNoiseWords(input.prompt)
  const settings = input.settings
  const diagnostic = input.diagnostic === true
  const session = input.sessionId && settings.enableTopicSuppression && deps.sessionStore
    ? await deps.sessionStore.load(input.sessionId)
    : null
  let suppressionStateVersion = session?.retrievalStateVersion ?? 0

  const project = input.project
  const ancestorProjects = input.ancestorProjects ?? []
  const linkedWorkspaces = input.linkedWorkspaces ?? []
  const onlySharedScopes = input.onlySharedScopes ?? false

  if (settings.enablePostRetrievalRerank === true) {
    return runStage1Stage2Retrieval({
      input,
      cleanPrompt,
      session,
      suppressionStateVersion,
      deps,
      signal,
      deadlineMs
    })
  }

  const rawSemanticQuery = buildSemanticQuery(cleanPrompt, input.signals, settings)
  const baseHaikuTimeoutMs = settings.prePromptTimeoutMs > RETRIEVAL_POST_HAIKU_HEADROOM_MS + 500
    ? Math.min(settings.haikuQueryTimeoutMs, settings.prePromptTimeoutMs - RETRIEVAL_POST_HAIKU_HEADROOM_MS)
    : settings.haikuQueryTimeoutMs
  const effectiveHaikuTimeoutMs = deadlineMs !== undefined
    ? Math.max(100, Math.min(baseHaikuTimeoutMs, Math.max(100, deadlineMs - clock.now() - RETRIEVAL_POST_HAIKU_HEADROOM_MS)))
    : baseHaikuTimeoutMs

  const baseEmbeddingTimeoutMs = computeEmbeddingTimeoutMs(settings.prePromptTimeoutMs)
  const embeddingTimeoutMs = deadlineMs !== undefined
    ? Math.max(100, Math.min(baseEmbeddingTimeoutMs, Math.max(100, deadlineMs - clock.now() - 250)))
    : baseEmbeddingTimeoutMs
  const rawEmbedPromise: Promise<{ query: string; embedding?: number[]; error?: unknown; aborted?: boolean } | null> = rawSemanticQuery
    ? deps.embedder.embed([rawSemanticQuery], { signal, timeoutMs: embeddingTimeoutMs })
        .then(vectors => ({ query: rawSemanticQuery, embedding: toNumberArray(vectors[0]) }))
        .catch(error => ({ query: rawSemanticQuery, error, aborted: Boolean(signal?.aborted) }))
    : Promise.resolve(null)

  let queryPlanResult: RetrievalQueryPlanGenerationResult | null = null
  if (settings.enableHaikuRetrieval && deps.llm) {
    queryPlanResult = await generateRetrievalQueryPlanCore(input.prompt, deps.llm, {
      signal,
      timeoutMs: effectiveHaikuTimeoutMs,
      expansionCount: settings.haikuExpansionCount,
      turns: input.turns,
      transcriptProvider: deps.transcriptProvider
    })
  }

  if (queryPlanResult) {
    recordLlmUsage({
      recorder: deps.tokenUsage,
      clock,
      source: 'haiku-query',
      model: queryPlanResult.model,
      usage: queryPlanResult.tokenUsage,
      sessionId: input.sessionId
    })
  }

  const queryPlan = queryPlanResult?.plan ?? null
  if (settings.enableHaikuRetrieval && !queryPlan) {
    console.warn('[claude-memory] Haiku retrieval enabled but query plan generation failed; falling back to raw prompt')
  }
  const resolvedPrompt = queryPlan?.resolvedQuery
    ? stripNoiseWords(queryPlan.resolvedQuery)
    : cleanPrompt
  const effectivePrompt = resolvedPrompt || cleanPrompt
  const entityVocabulary = settings.enableEntityKeywords
    ? await loadEntityVocabularyFromStore(deps)
    : undefined
  const signalKeywordQueries = [
    ...input.signals.errors.slice(0, settings.maxKeywordErrors),
    ...input.signals.commands.slice(0, settings.maxKeywordCommands)
  ].slice(0, settings.maxKeywordQueries)
  const rawKeywordQueries = buildKeywordQueries(input.signals, cleanPrompt, settings, entityVocabulary)
  const plannedKeywordQueries = queryPlan
    ? normalizeKeywordQueries(queryPlan.keywordQueries, effectivePrompt, settings, queryPlan.resolvedQuery)
      .filter(query => !rawKeywordQueries.some(rawQuery => rawQuery.toLowerCase() === query.toLowerCase()))
    : []
  const keywordQueries = [...rawKeywordQueries, ...plannedKeywordQueries]

  const semanticQueries = queryPlan
    ? normalizeSemanticQueries(queryPlan.semanticQueries, input.signals, settings)
    : normalizeSemanticQueries([buildSemanticQuery(cleanPrompt, input.signals, settings)], input.signals, settings)
  const semanticQuery = semanticQueries.join('\n')

  const embeddingQueries = Array.from(new Set([
    ...(rawSemanticQuery ? [rawSemanticQuery] : []),
    ...semanticQueries
  ]))
  const extraQueries = embeddingQueries.filter(query => query !== rawSemanticQuery)
  const remainingMs = deadlineMs !== undefined
    ? deadlineMs - clock.now()
    : embeddingTimeoutMs + RETRIEVAL_SEARCH_HEADROOM_MS
  const extraEmbedBudgetMs = Math.min(
    embeddingTimeoutMs,
    Math.max(0, remainingMs - RETRIEVAL_SEARCH_HEADROOM_MS)
  )

  const extraEmbedPromise = extraQueries.length > 0 && extraEmbedBudgetMs >= 300
    ? Promise.all(extraQueries.map(async query => {
        try {
          const vectors = await deps.embedder.embed([query], { signal, timeoutMs: extraEmbedBudgetMs })
          return { query, embedding: toNumberArray(vectors[0]) }
        } catch (error) {
          if (signal?.aborted) throw error
          return { query, error }
        }
      }))
    : Promise.resolve([])

  const [rawEmbedResult, extraEmbedResults] = await Promise.all([rawEmbedPromise, extraEmbedPromise])
  if (rawEmbedResult?.aborted || (signal?.aborted && rawEmbedResult?.error)) {
    throw rawEmbedResult?.error ?? new Error('Retrieval aborted')
  }
  const embeddingResults = [
    ...(rawEmbedResult ? [rawEmbedResult] : []),
    ...extraEmbedResults
  ]
  const embeddingsByQuery = new Map<string, number[]>()
  const embeddingErrors: unknown[] = []
  for (const result of embeddingResults) {
    if ('embedding' in result && result.embedding) {
      embeddingsByQuery.set(result.query, result.embedding)
    } else if ('error' in result) {
      embeddingErrors.push(result.error)
    }
  }
  if (embeddingErrors.length > 0) {
    const outcome = embeddingsByQuery.size > 0 ? 'continuing with successful embeddings' : 'failing closed (embedding_unavailable)'
    console.error(`[claude-memory] ${embeddingErrors.length}/${embeddingQueries.length} embedding request(s) failed; ${outcome}:`, embeddingErrors[0])
  }
  const rawPromptEmbedding = rawSemanticQuery ? embeddingsByQuery.get(rawSemanticQuery) : undefined
  const embeddings = semanticQueries
    .map(query => embeddingsByQuery.get(query))
    .filter((embedding): embedding is number[] => Boolean(embedding))
  const suppressionEmbedding = embeddings[0] ?? rawPromptEmbedding

  const suppressionResolution = await resolveSuppressedIds({
    sessionId: input.sessionId,
    session,
    embedding: suppressionEmbedding,
    settings,
    sessionStore: deps.sessionStore,
    skipWriteback: input.skipSuppressionWriteback === true || Boolean(signal?.aborted),
    stateVersion: suppressionStateVersion
  })
  const suppressedIds = suppressionResolution.ids
  suppressionStateVersion = suppressionResolution.stateVersion

  const candidateLimit = Math.max(input.injectionConfig.maxRecords * 3, input.injectionConfig.maxRecords)
  const searchQualifiedResult = await searchRankedCandidates({
    rawKeywordQueries,
    signalKeywordQueries,
    plannedKeywordQueries,
    settings,
    project,
    ancestorProjects,
    linkedWorkspaces,
    onlySharedScopes,
    semanticProject: input.semanticProject,
    semanticAncestorProjects: input.semanticAncestorProjects,
    embeddings,
    rawPromptEmbedding,
    maxTimestamp: input.maxTimestamp,
    sourceLimit: candidateLimit,
    resultLimit: candidateLimit,
    signal,
    diagnostic
  }, deps.store)
  let results = searchQualifiedResult.results
  const signalKeywordMatchIds = searchQualifiedResult.signalKeywordMatchIds ?? new Set<string>()
  const searchNearMisses = diagnostic ? new Map<string, NearMissRecord>() : null
  if (diagnostic && searchNearMisses) {
    mergeNearMisses(searchNearMisses, searchQualifiedResult.nearMisses)
  }

  const hasAnyEmbedding = Boolean(rawPromptEmbedding || embeddings.length > 0)
  const embeddingUnavailable =
    settings.fallbackKeywordSemanticFloor !== false && embeddingQueries.length > 0 && !hasAnyEmbedding
  if (embeddingUnavailable) {
    if (diagnostic && searchNearMisses) {
      for (const result of results) {
        searchNearMisses.set(result.record.id, {
          record: result,
          exclusionReasons: [buildExclusionReason('similarity_below_threshold', settings.minSemanticSimilarity, 0)]
        })
      }
    }
    results = []
  } else if (settings.fallbackKeywordSemanticFloor && hasAnyEmbedding && settings.minSemanticSimilarity > 0) {
    const floored = results.filter(result =>
      result.similarity >= settings.minSemanticSimilarity
      || signalKeywordMatchIds.has(result.record.id)
    )
    if (diagnostic && searchNearMisses) {
      for (const result of results) {
        if (!floored.includes(result)) {
          searchNearMisses.set(result.record.id, {
            record: result,
            exclusionReasons: [buildExclusionReason('similarity_below_threshold', settings.minSemanticSimilarity, result.similarity)]
          })
        }
      }
    }
    results = floored
  }

  if (diagnostic && searchNearMisses) {
    for (const result of results) {
      searchNearMisses.delete(result.record.id)
    }
  }

  if ((rawPromptEmbedding || embeddings.length > 0) && results.length > 0 && settings.semanticAnchorThreshold > 0) {
    const rawSimilarities = new Map<string, number>()
    let maxRawSimilarity = 0
    if (rawPromptEmbedding) {
      for (const result of results) {
        const candidateEmbedding = result.record.embedding
        const similarity = candidateEmbedding && candidateEmbedding.length > 0
          ? cosineSimilarity(rawPromptEmbedding, candidateEmbedding)
          : 0
        rawSimilarities.set(result.record.id, similarity)
        maxRawSimilarity = Math.max(maxRawSimilarity, similarity)
      }
    }

    if (!rawPromptEmbedding || maxRawSimilarity < settings.semanticAnchorThreshold) {
      const rawKeywordMatchIds = searchQualifiedResult.rawKeywordMatchIds ?? new Set<string>()
      const rawKeywordQualificationScores = searchQualifiedResult.rawKeywordQualificationScores ?? new Map<string, number>()
      const survivors = results.filter(result =>
        (
          signalKeywordMatchIds.has(result.record.id)
          || (
            rawKeywordMatchIds.has(result.record.id)
            && (rawKeywordQualificationScores.get(result.record.id) ?? 0) >= settings.minScore
            && (!settings.fallbackKeywordSemanticFloor || (rawSimilarities.get(result.record.id) ?? 0) >= settings.minSemanticSimilarity)
          )
        )
        && (
          (Boolean(project) && result.record.project === project)
          || (result.record.project ? ancestorProjects.includes(result.record.project) : false)
          || (result.record.project ? linkedWorkspaces.includes(result.record.project) : false)
          || result.record.scope === 'global'
          || result.record.scope === 'environment'
        )
      )
      const suppressed = results.filter(result => !survivors.includes(result))
      const suppressedCount = suppressed.length
      const survivorCount = survivors.length
      const outcome = survivorCount > 0
        ? `keeping ${survivorCount} keyword survivor${survivorCount === 1 ? '' : 's'}; ${suppressedCount} candidate${suppressedCount === 1 ? '' : 's'} suppressed`
        : `injecting nothing (${suppressedCount} candidate${suppressedCount === 1 ? '' : 's'} suppressed)`
      const anchorDetail = rawPromptEmbedding
        ? `max raw-prompt similarity ${maxRawSimilarity.toFixed(3)} < threshold ${settings.semanticAnchorThreshold.toFixed(3)}`
        : 'raw-prompt embedding unavailable while expanded embeddings succeeded'
      console.error(`[claude-memory] Semantic anchor gate: ${anchorDetail}; ${outcome}`)
      if (diagnostic && searchNearMisses) {
        for (const result of suppressed) {
          searchNearMisses.set(result.record.id, {
            record: result,
            exclusionReasons: [buildExclusionReason(
              'semantic_anchor_gate',
              settings.semanticAnchorThreshold,
              rawSimilarities.get(result.record.id) ?? 0
            )]
          })
        }
      }
      results = survivors
    }
  }

  if (results.length > 0 && settings.enableRelationExpansion) {
    results = await expandViaRelationsCore(results, deps.store, settings, {
      project,
      ancestorProjects,
      linkedWorkspaces,
      onlySharedScopes,
      maxTimestamp: input.maxTimestamp,
      normalizeProject: deps.normalizeProject
    })
    if (settings.minExpandedScore > 0) {
      if (diagnostic && searchNearMisses) {
        for (const result of results) {
          if (result.via && result.score < settings.minExpandedScore) {
            searchNearMisses.set(result.record.id, {
              record: result,
              exclusionReasons: [buildExclusionReason('score_below_threshold', settings.minExpandedScore, result.score)]
            })
          }
        }
      }
      results = results.filter(result => !result.via || result.score >= settings.minExpandedScore)
    }
  }

  let suppressionExclusions: NearMissRecord[] = []
  if (suppressedIds.size > 0) {
    const suppressionResult = applyRecentlyInjectedSuppression(results, suppressedIds, settings)
    results = suppressionResult.results
    suppressionExclusions = suppressionResult.exclusions
    if (diagnostic && searchNearMisses) {
      mergeNearMisses(searchNearMisses, suppressionExclusions)
    }
  }

  const queryInfo: DiagnosticQueryInfo | undefined = diagnostic
    ? {
        semanticQuery: semanticQuery || '',
        keywordQueries,
        effectivePrompt,
        haikuUsed: queryPlan !== null
      }
    : undefined

  const searchDiagnostics = diagnostic
    ? {
        qualified: results,
        nearMisses: Array.from(searchNearMisses?.values() ?? [])
          .sort((a, b) => b.record.similarity - a.record.similarity),
        queryInfo
      }
    : undefined

  let mmrExclusions: NearMissRecord[] = []
  let finalResults = results
  if (results.length > 1) {
    if (diagnostic) {
      const mmrResult = applyMMR(results, settings.mmrLambda, input.injectionConfig.maxRecords, { diagnostic: true })
      if (mmrResult.selected.length !== results.length) {
        console.error(`[claude-memory] MMR reranked ${results.length} -> ${mmrResult.selected.length} results`)
      }
      finalResults = mmrResult.selected
      mmrExclusions = mmrResult.exclusions
    } else {
      const diverseResults = applyMMR(results, settings.mmrLambda, input.injectionConfig.maxRecords)
      if (diverseResults.length !== results.length) {
        console.error(`[claude-memory] MMR reranked ${results.length} -> ${diverseResults.length} results`)
      }
      finalResults = diverseResults
    }
  }

  return {
    results: finalResults,
    promptEmbedding: suppressionEmbedding,
    suppressionStateVersion,
    stage1Candidates: searchQualifiedResult.results,
    telemetry: {
      pipeline: 'legacy',
      project,
      stage1CandidateCount: searchQualifiedResult.results.length,
      bm25HitCount: searchQualifiedResult.results.filter(r => r.keywordMatch).length,
      vectorHitCount: searchQualifiedResult.results.filter(r => r.similarity > 0).length,
      suppressedCount: suppressionExclusions.length,
      rerankerCalled: false,
      rerankerAbstained: finalResults.length === 0,
      rerankerFallback: false,
      ...(embeddingUnavailable ? { abstainReason: 'embedding_unavailable' } : {})
    },
    diagnostics: diagnostic
      ? {
          search: searchDiagnostics ?? { qualified: [], nearMisses: [] },
          mmrExclusions
        }
      : undefined
  }
}

async function loadEntityVocabularyFromStore(deps: CoreRetrievalDeps): Promise<ReadonlySet<string>> {
  if (deps.loadEntityVocabulary) {
    return deps.loadEntityVocabulary()
  }
  const vocabulary = new Set<string>()
  try {
    for await (const record of deps.store.iterate({ filter: { excludeDeprecated: true } })) {
      for (const entity of record.entities ?? []) vocabulary.add(entity)
    }
  } catch (error) {
    console.error('[claude-memory] Entity vocabulary load failed; needles fall back to shape heuristics:', error)
  }
  return vocabulary
}

async function updateRetrievalPromptState(
  sessionId: string | undefined,
  searchResult: Pick<SearchMemoriesResult, 'promptEmbedding' | 'suppressionStateVersion'>,
  settings: RetrievalSettings,
  sessionStore: SessionSuppressionStore | undefined,
  clock: Clock,
  skipWriteback?: boolean
): Promise<number | undefined> {
  if (skipWriteback || !sessionId || !settings.enableTopicSuppression) return undefined
  if (settings.topicChangeThreshold <= 0) {
    return searchResult.suppressionStateVersion
  }
  const embedding = searchResult.promptEmbedding
  if (!embedding || !sessionStore) return undefined

  try {
    const record = await sessionStore.updatePromptStateIfVersion(sessionId, {
      previousPromptEmbedding: embedding,
      lastPromptAt: new Date(clock.now()).toISOString(),
      expectedRetrievalStateVersion: searchResult.suppressionStateVersion
    })
    return record?.retrievalStateVersion
  } catch (error) {
    console.error('[claude-memory] Failed to update prompt suppression state:', error)
    return undefined
  }
}

async function resolveSuppressedIds(args: {
  sessionId?: string
  session: InjectionSessionRecord | null
  embedding?: number[]
  settings: RetrievalSettings
  sessionStore?: SessionSuppressionStore
  skipWriteback?: boolean
  stateVersion: number
}): Promise<{ ids: Set<string>; stateVersion: number }> {
  const { sessionId, session, embedding, settings, sessionStore, skipWriteback } = args
  if (!sessionId || !settings.enableTopicSuppression || settings.recentlyInjectedWindow <= 0) {
    return { ids: new Set(), stateVersion: args.stateVersion }
  }

  if (settings.topicChangeThreshold <= 0) {
    return {
      ids: new Set((session?.recentlyInjectedIds ?? []).slice(-settings.recentlyInjectedWindow)),
      stateVersion: args.stateVersion
    }
  }

  if (!embedding) {
    return { ids: new Set(), stateVersion: args.stateVersion }
  }

  const previousEmbedding = session?.previousPromptEmbedding
  if (!previousEmbedding || previousEmbedding.length === 0) {
    return { ids: new Set(), stateVersion: args.stateVersion }
  }

  const topicSimilarity = cosineSimilarity(embedding, previousEmbedding)
  if (topicSimilarity < settings.topicChangeThreshold) {
    const cleared = session?.recentlyInjectedIds?.length ?? 0
    console.error(
      `[claude-memory] Topic shift detected: prompt similarity ${topicSimilarity.toFixed(3)} < threshold ${settings.topicChangeThreshold.toFixed(3)}; clearing ${cleared} recently injected memor${cleared === 1 ? 'y' : 'ies'}`
    )
    let stateVersion = args.stateVersion
    if (!skipWriteback && sessionStore) {
      try {
        const record = await sessionStore.updateRetrievalState(sessionId, { recentlyInjectedIds: [] })
        stateVersion = record?.retrievalStateVersion ?? stateVersion
      } catch (error) {
        console.error('[claude-memory] Failed to clear recently injected memories after topic shift:', error)
      }
    }
    return { ids: new Set(), stateVersion }
  }

  return {
    ids: new Set((session?.recentlyInjectedIds ?? []).slice(-settings.recentlyInjectedWindow)),
    stateVersion: args.stateVersion
  }
}

export type SuppressionResult = {
  results: HybridSearchResult[]
  exclusions: NearMissRecord[]
}

export function applyRecentlyInjectedSuppression(
  candidates: HybridSearchResult[],
  suppressedIds: Set<string>,
  settings: Pick<RetrievalSettings, 'suppressionMode' | 'suppressionPenalty'>
): SuppressionResult {
  if (candidates.length === 0 || suppressedIds.size === 0) {
    return { results: candidates, exclusions: [] }
  }

  const mode: SuppressionMode = settings.suppressionMode === 'hard' ? 'hard' : 'soft'
  const penalty = Math.min(1, Math.max(0, settings.suppressionPenalty))
  const results: HybridSearchResult[] = []
  const exclusions: NearMissRecord[] = []

  for (const candidate of candidates) {
    if (!suppressedIds.has(candidate.record.id)) {
      results.push(candidate)
      continue
    }

    const originalScore = candidate.score
    const suppression = { suppressed: true as const, mode, originalScore }

    if (mode === 'hard') {
      const suppressedCandidate = { ...candidate, suppression }
      exclusions.push({
        record: suppressedCandidate,
        exclusionReasons: [
          buildExclusionReason('recently_injected_suppression', originalScore, 0)
        ]
      })
      continue
    }

    results.push({
      ...candidate,
      score: originalScore * (1 - penalty),
      suppression
    })
  }

  return {
    results: mode === 'soft' ? sortByScore(results) : results,
    exclusions
  }
}

type RelationExpansionCandidate = {
  targetId: string
  parent: HybridSearchResult
  kind: RelationKind
  hop: number
  rootScore: number
  rootSimilarity: number
  cumulativeWeight: number
  score: number
  similarity: number
}

type RelationExpansionFrontierEntry = {
  result: HybridSearchResult
  rootScore: number
  rootSimilarity: number
  cumulativeWeight: number
}

export async function expandViaRelationsCore(
  initialResults: HybridSearchResult[],
  store: Pick<MemoryStore, 'getByIds'>,
  settings: Pick<RetrievalSettings, 'maxRelationHops' | 'maxRelationExpansions' | 'relationHopDecay' | 'enableEntityEdges'>,
  scope?: {
    project?: string
    ancestorProjects?: string[]
    linkedWorkspaces?: string[]
    onlySharedScopes?: boolean
    maxTimestamp?: number
    normalizeProject?: (projectPath: string) => string
  }
): Promise<HybridSearchResult[]> {
  const maxHops = Math.max(0, Math.trunc(settings.maxRelationHops))
  const maxExpansions = Math.max(0, Math.trunc(settings.maxRelationExpansions))
  const hopDecay = Math.min(1, Math.max(0.1, settings.relationHopDecay))
  if (initialResults.length === 0 || maxHops <= 0 || maxExpansions <= 0) return initialResults

  const normalizeProject = scope?.normalizeProject ?? ((p: string) => p)

  const byId = new Map<string, HybridSearchResult>()
  for (const result of initialResults) {
    byId.set(result.record.id, result)
  }

  let frontier: RelationExpansionFrontierEntry[] = initialResults.map(result => ({
    result,
    rootScore: result.score,
    rootSimilarity: result.similarity,
    cumulativeWeight: 1
  }))
  const expanded: HybridSearchResult[] = []

  const canonicalScopeProject = scope?.project ? normalizeProject(scope.project) : undefined
  const canonicalAncestorProjects = scope?.ancestorProjects
    ? new Set(scope.ancestorProjects.map(ancestor => normalizeProject(ancestor)))
    : undefined
  const canonicalLinkedWorkspaces = scope?.linkedWorkspaces
    ? new Set(scope.linkedWorkspaces.map(workspace => normalizeProject(workspace)))
    : undefined

  for (let hop = 1; hop <= maxHops && expanded.length < maxExpansions; hop += 1) {
    const candidatesById = new Map<string, RelationExpansionCandidate>()

    for (const parent of frontier) {
      for (const relation of parent.result.record.relations ?? []) {
        if (!relation.targetId || relation.weight <= 0) continue
        if (relation.kind === 'shares_entity' && !settings.enableEntityEdges) continue
        if (byId.has(relation.targetId)) continue

        const decay = Math.pow(hopDecay, hop)
        const cumulativeWeight = parent.cumulativeWeight * relation.weight
        const score = parent.rootScore * cumulativeWeight * decay
        if (score <= 0) continue

        const candidate: RelationExpansionCandidate = {
          targetId: relation.targetId,
          parent: parent.result,
          kind: relation.kind,
          hop,
          rootScore: parent.rootScore,
          rootSimilarity: parent.rootSimilarity,
          cumulativeWeight,
          score,
          similarity: Math.max(0, Math.min(1, parent.rootSimilarity * cumulativeWeight * decay))
        }
        const existing = candidatesById.get(relation.targetId)
        if (!existing || candidate.score > existing.score) {
          candidatesById.set(relation.targetId, candidate)
        }
      }
    }

    if (candidatesById.size === 0) break

    let fetchedRecords: MemoryRecord[]
    try {
      fetchedRecords = await store.getByIds([...candidatesById.keys()], { includeEmbeddings: true })
    } catch (error) {
      console.error('[claude-memory] Relation expansion lookup failed:', error)
      break
    }

    const recordsById = new Map(fetchedRecords.map(record => [record.id, record]))
    const nextFrontier: RelationExpansionFrontierEntry[] = []
    const candidates = Array.from(candidatesById.values())
      .sort((a, b) => {
        if (b.score !== a.score) return b.score - a.score
        return a.targetId.localeCompare(b.targetId)
      })

    for (const candidate of candidates) {
      if (expanded.length >= maxExpansions) break
      if (byId.has(candidate.targetId)) continue

      const record = recordsById.get(candidate.targetId)
      if (!record || record.deprecated) continue
      if (
        typeof scope?.maxTimestamp === 'number'
        && Number.isFinite(scope.maxTimestamp)
        && typeof record.timestamp === 'number'
        && record.timestamp >= scope.maxTimestamp
      ) {
        continue
      }
      if (canonicalScopeProject) {
        if (record.scope !== 'global' && record.scope !== 'environment' && record.project) {
          const canonicalRecordProject = normalizeProject(record.project)
          const canonicalParentProject = candidate.parent.record.scope !== 'global'
            && candidate.parent.record.scope !== 'environment'
            && candidate.parent.record.project
            ? normalizeProject(candidate.parent.record.project)
            : undefined
          if (
            canonicalRecordProject !== canonicalScopeProject
            && !(canonicalAncestorProjects?.has(canonicalRecordProject))
            && !(canonicalLinkedWorkspaces?.has(canonicalRecordProject))
            && canonicalParentProject !== canonicalRecordProject
          ) {
            continue
          }
        }
      } else if (scope?.onlySharedScopes) {
        if (record.scope !== 'global' && record.scope !== 'environment') {
          continue
        }
      }

      const result: HybridSearchResult = {
        record,
        score: candidate.score,
        similarity: candidate.similarity,
        keywordMatch: false,
        via: {
          parentId: candidate.parent.record.id,
          kind: candidate.kind,
          hop: candidate.hop
        }
      }
      byId.set(record.id, result)
      expanded.push(result)
      nextFrontier.push({
        result,
        rootScore: candidate.rootScore,
        rootSimilarity: candidate.rootSimilarity,
        cumulativeWeight: candidate.cumulativeWeight
      })
    }

    frontier = nextFrontier
    if (frontier.length === 0) break
  }

  return [...initialResults, ...expanded]
}

export type MMRDiagnosticResult = {
  selected: HybridSearchResult[]
  ordered: HybridSearchResult[]
  exclusions: NearMissRecord[]
}

type MMRSelection = {
  selected: HybridSearchResult[]
  remaining: HybridSearchResult[]
  lastSelectedMmr: number
}

function hasEmbedding(candidate: HybridSearchResult): boolean {
  return Boolean(candidate.record.embedding && candidate.record.embedding.length > 0)
}

function selectWithMMR(
  candidates: HybridSearchResult[],
  lambda: number,
  limit: number
): MMRSelection {
  const selected: HybridSearchResult[] = []
  const remaining = sortByScore(candidates)
  let lastSelectedMmr = 0

  const first = remaining.shift()
  if (!first) return { selected, remaining, lastSelectedMmr }
  selected.push(first)
  lastSelectedMmr = lambda * first.score

  while (remaining.length > 0 && selected.length < limit) {
    let bestIdx = 0
    let bestMMR = -Infinity

    for (let i = 0; i < remaining.length; i += 1) {
      const relevance = remaining[i].score

      let maxSim = -Infinity
      for (const chosen of selected) {
        const sim = cosineSimilarity(chosen.record.embedding!, remaining[i].record.embedding!)
        maxSim = Math.max(maxSim, sim)
      }

      const mmr = lambda * relevance - (1 - lambda) * maxSim

      if (mmr > bestMMR) {
        bestMMR = mmr
        bestIdx = i
      }
    }

    selected.push(remaining.splice(bestIdx, 1)[0])
    lastSelectedMmr = bestMMR
  }

  return { selected, remaining, lastSelectedMmr }
}

function buildMmrExclusions(
  remaining: HybridSearchResult[],
  selected: HybridSearchResult[],
  allCandidates: HybridSearchResult[],
  lambda: number,
  lastSelectedMmr: number,
  limit: number
): NearMissRecord[] {
  if (remaining.length === 0 || selected.length === 0 || limit <= 0) return []

  const baselineIds = new Set(
    sortByScore(allCandidates)
      .slice(0, limit)
      .map(candidate => candidate.record.id)
  )

  const exclusions: NearMissRecord[] = []
  for (const candidate of remaining) {
    if (!baselineIds.has(candidate.record.id)) {
      continue
    }
    let maxSim = -Infinity
    let similarTo: string | undefined
    for (const chosen of selected) {
      const sim = cosineSimilarity(chosen.record.embedding!, candidate.record.embedding!)
      if (sim > maxSim) {
        maxSim = sim
        similarTo = chosen.record.id
      }
    }
    const mmr = lambda * candidate.score - (1 - lambda) * maxSim
    const reason: ExclusionReason = {
      reason: 'mmr_diversity_penalty',
      threshold: lastSelectedMmr,
      actual: mmr,
      gap: lastSelectedMmr - mmr,
      similarTo,
      similarityScore: maxSim
    }
    exclusions.push({ record: candidate, exclusionReasons: [reason] })
  }

  return exclusions
}

export function applyMMR(
  candidates: HybridSearchResult[],
  lambda: number,
  limit: number,
  options: { diagnostic: true }
): MMRDiagnosticResult
export function applyMMR(
  candidates: HybridSearchResult[],
  lambda: number,
  limit: number,
  options?: { diagnostic?: false | undefined }
): HybridSearchResult[]
export function applyMMR(
  candidates: HybridSearchResult[],
  lambda: number,
  limit: number,
  options: { diagnostic?: boolean } = {}
): HybridSearchResult[] | MMRDiagnosticResult {
  const diagnostic = options.diagnostic === true
  if (!Number.isFinite(limit) || limit <= 0) {
    return diagnostic ? { selected: [], ordered: candidates, exclusions: [] } : []
  }
  const safeLimit = Math.floor(limit)
  if (safeLimit <= 0) {
    return diagnostic ? { selected: [], ordered: candidates, exclusions: [] } : []
  }
  if (candidates.length <= 1) {
    return diagnostic ? { selected: candidates, ordered: candidates, exclusions: [] } : candidates
  }

  const withEmbeddings = candidates.filter(hasEmbedding)
  const withoutEmbeddings = candidates.filter(candidate => !hasEmbedding(candidate))

  if (withEmbeddings.length === 0) {
    const ordered = sortByScore(candidates)
    const selected = ordered.slice(0, safeLimit)
    return diagnostic ? { selected, ordered, exclusions: [] } : selected
  }

  const selection = selectWithMMR(withEmbeddings, lambda, safeLimit)
  const selected: HybridSearchResult[] = [...selection.selected]
  const remainingWithEmbeddings = selection.remaining
  const lastSelectedMmr = selection.lastSelectedMmr

  const remainingWithoutEmbeddings: HybridSearchResult[] = []
  for (const item of withoutEmbeddings) {
    if (selected.length < safeLimit) {
      selected.push(item)
    } else {
      remainingWithoutEmbeddings.push(item)
    }
  }

  const finalSelected = selected.slice(0, safeLimit)

  if (!diagnostic) {
    return finalSelected
  }

  const exclusions = buildMmrExclusions(
    remainingWithEmbeddings,
    selection.selected,
    candidates,
    lambda,
    lastSelectedMmr,
    safeLimit
  )

  return {
    selected: finalSelected,
    ordered: [...finalSelected, ...remainingWithEmbeddings, ...remainingWithoutEmbeddings],
    exclusions
  }
}

export function extractFallbackKeywords(cleanPrompt: string, maxKeywords = Number.POSITIVE_INFINITY): string[] {
  if (Number.isNaN(maxKeywords) || maxKeywords <= 0) return []
  const effectiveMax = maxKeywords === Number.POSITIVE_INFINITY
    ? Number.POSITIVE_INFINITY
    : Math.floor(maxKeywords)
  if (effectiveMax <= 0) return []

  const normalizedPrompt = stripNoiseWords(cleanPrompt).normalize('NFC')
  const tokens = normalizedPrompt.match(FALLBACK_TOKEN_PATTERN) ?? []
  const seenLower = new Set<string>()
  const keywords: string[] = []

  for (const token of tokens) {
    const lower = token.toLowerCase()
    if (seenLower.has(lower) || FALLBACK_KEYWORD_STOPWORDS.has(lower)) continue

    const tokenLength = Array.from(token).length
    const isShortTechKeyword = FALLBACK_SHORT_TECH_KEYWORDS.has(lower)
    const isAcronym = tokenLength >= 3 && /^\p{Lu}[\p{Lu}\p{N}_+-]+$/u.test(token)
    const isProperNoun = tokenLength >= 3 && /^\p{Lu}/u.test(token)
    const isVersionish = /^v?\d+(?:\.\d+)+(?:[-+][A-Za-z0-9.]+)?$/i.test(token)
    const isPathish = /[/:\\]/.test(token) || /\.[A-Za-z0-9]+/.test(token)
    const hasDigit = /\d/.test(token)
    const isPlainLowercase = /^[\p{Ll}\p{M}]+$/u.test(token)
    const keep = (
      isShortTechKeyword
      || isProperNoun
      || isAcronym
      || hasDigit
      || isVersionish
      || isPathish
      || (isPlainLowercase && tokenLength >= 4)
    )
    if (!keep) continue

    keywords.push(lower)
    seenLower.add(lower)
    if (keywords.length >= effectiveMax) break
  }

  return keywords
}

export function normalizeKeywordQueries(
  queries: string[],
  fallback: string,
  settings: Pick<RetrievalSettings, 'maxKeywordQueries'>,
  resolvedQuery?: string
): string[] {
  const rawMax = settings.maxKeywordQueries
  if (Number.isNaN(rawMax) || rawMax <= 0) return []
  const maxQueries = rawMax === Number.POSITIVE_INFINITY
    ? Number.POSITIVE_INFINITY
    : Math.floor(rawMax)
  if (maxQueries <= 0) return []

  const trimmed = queries.map(query => query.trim()).filter(query => query.length > 0)
  const seenLower = new Set<string>()
  const deduped: string[] = []

  for (const entry of trimmed) {
    const key = entry.toLowerCase()
    if (seenLower.has(key)) continue
    deduped.push(entry)
    seenLower.add(key)
  }

  const resolvedTokens = (resolvedQuery || '').split(/\s+/).map(w => w.replace(/[^\w]/g, ''))
  const properNouns = new Set(
    resolvedTokens.filter(w => w.length >= 2 && /^[A-Z]/.test(w)).map(w => w.toLowerCase())
  )
  const result: string[] = []
  for (const query of deduped) {
    result.push(query)
    const words = query.split(/\s+/)
    if (words.length < 2) continue
    for (const word of words) {
      const lower = word.toLowerCase()
      if (lower.length >= 2 && properNouns.has(lower) && !seenLower.has(lower)) {
        result.push(lower)
        seenLower.add(lower)
      }
    }
  }

  if (result.length === 0 && fallback.trim()) {
    result.push(...extractFallbackKeywords(fallback, maxQueries))
  }

  if (result.length <= maxQueries) return result
  return result.slice(0, maxQueries)
}

export function normalizeSemanticQuery(
  semanticQuery: string,
  _signals: ContextSignals,
  settings: Pick<RetrievalSettings, 'maxSemanticQueryChars'>
): string {
  const trimmed = semanticQuery.trim()
  if (!trimmed) return ''
  return truncateText(trimmed, settings.maxSemanticQueryChars)
}

export function normalizeSemanticQueries(
  semanticQueries: string[],
  signals: ContextSignals,
  settings: Pick<RetrievalSettings, 'maxSemanticQueryChars'>
): string[] {
  const seen = new Set<string>()
  const normalized: string[] = []
  for (const query of semanticQueries) {
    const entry = normalizeSemanticQuery(query, signals, settings)
    if (!entry) continue
    const key = entry.toLowerCase()
    if (seen.has(key)) continue
    seen.add(key)
    normalized.push(entry)
  }
  return normalized
}

export function buildKeywordQueries(
  signals: ContextSignals,
  cleanPrompt: string,
  settings: Pick<RetrievalSettings, 'maxKeywordErrors' | 'maxKeywordCommands' | 'maxKeywordQueries' | 'enableEntityKeywords'>,
  entityVocabulary?: ReadonlySet<string>
): string[] {
  const maxQueries = Number.isFinite(settings.maxKeywordQueries) && settings.maxKeywordQueries > 0
    ? Math.floor(settings.maxKeywordQueries)
    : 0
  if (maxQueries === 0) return []

  const maxErrors = Number.isFinite(settings.maxKeywordErrors) && settings.maxKeywordErrors > 0
    ? Math.floor(settings.maxKeywordErrors)
    : 0
  const maxCommands = Number.isFinite(settings.maxKeywordCommands) && settings.maxKeywordCommands > 0
    ? Math.floor(settings.maxKeywordCommands)
    : 0
  const errorQueries = signals.errors.slice(0, maxErrors)
  const commandQueries = signals.commands.slice(0, maxCommands)
  const queries = [...errorQueries, ...commandQueries]

  if (queries.length === 0 && cleanPrompt.trim()) {
    queries.push(...extractFallbackKeywords(cleanPrompt, maxQueries))
  }

  const base = queries.length <= maxQueries
    ? queries
    : queries.slice(0, maxQueries)
  if (!settings.enableEntityKeywords) return base

  const seen = new Set(base.map(query => query.toLowerCase()))
  for (const needle of extractEntityNeedles(cleanPrompt, ENTITY_NEEDLE_CAP, entityVocabulary)) {
    if (seen.has(needle)) continue
    seen.add(needle)
    base.push(needle)
  }
  return base
}

export function buildSemanticQuery(
  prompt: string,
  _signals: ContextSignals,
  settings: Pick<RetrievalSettings, 'maxSemanticQueryChars'>
): string {
  const trimmed = prompt.trim()
  if (!trimmed) return ''
  return truncateText(trimmed, settings.maxSemanticQueryChars)
}

function registerAbortCleanup(signal: AbortSignal, cleanup: () => void): () => void {
  const onAbort = (): void => {
    cleanup()
  }
  if (signal.aborted) {
    onAbort()
    return () => {}
  }
  signal.addEventListener('abort', onAbort, { once: true })
  return () => signal.removeEventListener('abort', onAbort)
}
