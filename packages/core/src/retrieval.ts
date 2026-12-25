import {
  buildContext,
  stripNoiseWords,
  type ContextSignals
} from './context.js'
import { buildExclusionReason, mergeNearMisses } from './diagnostics.js'
import type { EmbeddingClient, EmbeddingVector } from './embeddings.js'
import { ENTITY_TOKEN_PATTERN } from './entities.js'
import { recordLlmUsage } from './llm-helpers.js'
import {
  systemClock,
  type Clock,
  type LlmTransport,
  type MemoryRetrievalStore,
  type SessionSuppressionStore,
  type TokenUsageRecorder,
  type TranscriptContextProvider,
  type TranscriptContextTurn
} from './ports.js'
import {
  computeSmoothedUtility,
  computeUnifiedScore,
  cosineSimilarity,
  sortByScore
} from './ranked-search.js'
import { coerceCompactionEpoch } from './records.js'
import {
  buildRerankInputSnapshot,
  rerankRetrievedCandidatesCore,
  type RerankCaptureCandidate,
  type RerankCandidatesResult,
  type RerankFailureMeta,
  type RerankFailureReason,
  type RerankInputSnapshot
} from './retrieval-reranker.js'
import { redactSecrets } from './secret-redaction.js'
import { offsetSimilarityThreshold } from './settings-schema.js'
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
  RetrievalSettings,
  SuppressionMode,
  TokenUsage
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
const HOOK_EMBEDDING_TIMEOUT_MS = 4500
const MAX_SCALED_EMBEDDING_TIMEOUT_MS = 15000
const STAGE1_POOL_LIMIT = 25
const RRF_K = 60
const RRF_TIE_EPSILON = 1e-6
const UTILITY_NUDGE_WEIGHT = 0.005
const SHARED_SCOPE_SIMILARITY_MARGIN = 0.10
export const SHARED_SCOPE_MIN_SIMILARITY = 0.55

export function assignTieAwareDenseRanks<T>(
  items: readonly T[],
  getScore: (item: T) => number,
  tieEpsilon = RRF_TIE_EPSILON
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
    if (groupAnchorScore - entry.score > tieEpsilon) {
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
  /** Optional session ID whose newly extracted records should be excluded (avoids uncompacted self-injection). */
  excludeSourceSessionId?: string
  skipSuppressionWriteback?: boolean
  maxTimestamp?: number
}

export interface RetrievalStageBudgets {
  embedMaxMs?: number
  embedReserveMs?: number
  rerankFinishReserveMs?: number
  rerankMinCallMs?: number
  rerankMaxCallMs?: number
}

export type RetrievalEmbedOutcome = 'ok' | 'timeout' | 'error' | 'skipped'
export type RetrievalRerankOutcome =
  | 'ok'
  | 'abstained'
  | 'timeout'
  | 'error'
  | 'invalid_output'
  | 'aborted'
  | 'skipped_budget'
  | 'skipped_no_llm'

export type { RerankCaptureCandidate }

export interface RerankCaptureData {
  prompt: string
  project?: string
  /** Exact PROJECT header line passed to the Stage-2 reranker (includes catch-all cwd when project is absent). */
  projectLabel?: string
  harness?: string
  turns: TranscriptContextTurn[]
  candidates: RerankCaptureCandidate[]
  maxRecords: number
  rerankOutcome?: RetrievalRerankOutcome
  selectedIndices: number[]
  selectedIds: string[]
  briefCheck?: string
  abstainReason?: string
  stopReason?: string
  model?: string
  servingToken?: string
  tokenUsage?: TokenUsage
  redacted?: boolean
  stage1EmbedMs: number
  stage1SearchMs: number
  stage2RerankMs?: number
  rerankBudgetMs?: number
  remainingBudgetMs?: number
}

export interface RetrievalTelemetry {
  pipeline: 'stage2-rerank'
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
  embedOutcome?: RetrievalEmbedOutcome
  rerankBudgetMs?: number
  remainingBudgetMs?: number
  rerankOutcome?: RetrievalRerankOutcome
  servingToken?: string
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
  rerankCapture?: RerankCaptureData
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
  /** Optional session ID whose same-epoch records should be excluded (avoids self-injection echoes). */
  excludeSourceSessionId?: string
  /**
   * When set alongside `excludeSourceSessionId`, only exclude self-session records whose
   * `sourceCompactionEpoch >= excludeSourceSessionMinEpoch` (preserving cross-compaction recall
   * of earlier-epoch memories while suppressing same-epoch mid-session echoes).
   * When omitted, all records from `excludeSourceSessionId` are excluded (epoch 0).
   */
  excludeSourceSessionMinEpoch?: number
  /** Optional client harness label forwarded to the Stage-2 reranker. */
  harness?: string
  skipSuppressionWriteback?: boolean
  maxTimestamp?: number
  diagnostic?: boolean
  turns?: TranscriptContextTurn[]
  /** Optional caller abort signal (e.g., HTTP request cancellation). */
  signal?: AbortSignal
  /** Optional absolute epoch-ms deadline capping retrieval and Stage-2 rerank budgets. */
  deadlineMs?: number
  /** Optional interactive stage-level budget policy (used by proxy-server prompt retrieval). */
  stageBudgets?: RetrievalStageBudgets
  /** Opt-in flag to attach a contemporaneous Stage-2 rerank capture snapshot to the result. */
  captureRerank?: boolean
  /** Caller credentials that may also appear in memory text. */
  redactionSecrets?: readonly (string | undefined)[]
}

export interface CoreRetrievalDeps {
  store: MemoryRetrievalStore
  embedder: EmbeddingClient
  llm?: LlmTransport
  clock?: Clock
  sessionStore?: SessionSuppressionStore
  tokenUsage?: TokenUsageRecorder
  transcriptProvider?: TranscriptContextProvider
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
  rerankCapture?: RerankCaptureData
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
          stage1Candidates: searchResult.stage1Candidates,
          rerankCapture: searchResult.rerankCapture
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
        stage1Candidates: searchResult.stage1Candidates,
        rerankCapture: searchResult.rerankCapture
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
    stage1Candidates: result.value?.stage1Candidates,
    rerankCapture: result.value?.rerankCapture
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

  const prompt = redactSecrets(input.prompt, input.redactionSecrets)
  const semanticPrompt = prompt === input.prompt ? cleanPrompt : stripNoiseWords(prompt)
  const rawSemanticQuery = buildSemanticQuery(semanticPrompt, input.signals, settings)
  const signalNeedles = [
    ...input.signals.errors.slice(0, settings.maxKeywordErrors),
    ...input.signals.commands.slice(0, settings.maxKeywordCommands)
  ].slice(0, settings.maxKeywordQueries)
  const broadBm25Query = truncateText(semanticPrompt, 400).trim()
  const bm25QueryLabels: string[] = [
    ...signalNeedles,
    ...(broadBm25Query ? [broadBm25Query] : [])
  ]

  const baseEmbeddingTimeoutMs = computeEmbeddingTimeoutMs(settings.prePromptTimeoutMs)
  const embedReserveMs = Math.max(0, input.stageBudgets?.embedReserveMs ?? 250)
  const embedCeilingMs = input.stageBudgets?.embedMaxMs !== undefined
    ? Math.min(baseEmbeddingTimeoutMs, Math.max(100, input.stageBudgets.embedMaxMs))
    : baseEmbeddingTimeoutMs
  const embeddingTimeoutMs = deadlineMs !== undefined
    ? Math.max(100, Math.min(embedCeilingMs, Math.max(100, deadlineMs - clock.now() - embedReserveMs)))
    : embedCeilingMs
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
  let embedStatus: RetrievalEmbedOutcome
  if (!rawSemanticQuery) {
    embedStatus = 'skipped'
  } else if (rawPromptEmbedding) {
    embedStatus = 'ok'
  } else {
    const errObj = embedOutcome.error as { code?: unknown; name?: unknown } | undefined
    embedStatus = errObj?.code === 'EMBEDDING_TIMEOUT' || errObj?.name === 'TimeoutError'
      ? 'timeout'
      : 'error'
  }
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
    const sourceRanks = list.map(({ bm25Rank }) =>
      bm25Rank !== undefined && Number.isFinite(bm25Rank) && bm25Rank >= 0 ? bm25Rank : undefined
    )
    const fallbackRanks = sourceRanks.some(rank => rank === undefined)
      ? assignTieAwareDenseRanks(list, hit => hit.bm25Score ?? hit.score, 0)
      : []
    list.forEach((hit, idx) => {
      const { bm25Rank, ...result } = hit
      const sourceRank = sourceRanks[idx]
      const rank = sourceRank ?? fallbackRanks[idx]!
      const id = hit.record.id
      bm25HitIds.add(id)
      if (isSignal) signalBm25Ids.add(id)
      const existing = merged.get(id)
      if (existing) {
        existing.item.keywordMatch = true
        if (sourceRank !== undefined) {
          existing.item.bm25Rank = Math.min(existing.item.bm25Rank ?? sourceRank, sourceRank)
        }
        if (hit.bm25Score !== undefined) {
          existing.item.bm25Score = Math.max(existing.item.bm25Score ?? 0, hit.bm25Score)
        }
        existing.bm25Rank = existing.bm25Rank === undefined ? rank : Math.min(existing.bm25Rank, rank)
        existing.signalMatch = existing.signalMatch || isSignal
      } else {
        merged.set(id, {
          item: { ...result, keywordMatch: true, ...(sourceRank !== undefined ? { bm25Rank: sourceRank } : {}) },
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
  const sharedScopeMinSimilarity = offsetSimilarityThreshold(
    stage1MinSimilarity,
    SHARED_SCOPE_SIMILARITY_MARGIN
  )
  const stage1Eligible: Stage1Entry[] = []
  let sharedScopeFilteredCount = 0

  const excludeSourceSessionId = input.excludeSourceSessionId?.trim() || undefined
  const excludeSourceSessionMinEpoch = coerceCompactionEpoch(input.excludeSourceSessionMinEpoch)
  for (const entry of merged.values()) {
    const rec = entry.item.record
    if (excludeSourceSessionId && rec.sourceSessionId === excludeSourceSessionId) {
      const shouldExcludeSelf =
        excludeSourceSessionMinEpoch === undefined
          ? true
          : typeof rec.sourceCompactionEpoch === 'number'
            && rec.sourceCompactionEpoch >= excludeSourceSessionMinEpoch
      if (shouldExcludeSelf) {
        if (diagnostic && searchNearMisses) {
          searchNearMisses.set(rec.id, {
            record: entry.item,
            exclusionReasons: [buildExclusionReason('recently_injected_suppression', entry.item.score, 0)]
          })
        }
        continue
      }
    }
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
      if (a.item.bm25Rank !== undefined || b.item.bm25Rank !== undefined) return 0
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
  let mmrExclusions: NearMissRecord[] = []
  let rerankerCalled = false
  let rerankerAbstained = false
  let rerankerFallback = false
  let abstainReason: string | undefined
  let stage2RerankMs: number | undefined
  let rerankBudgetMs: number | undefined
  let remainingBudgetMs: number | undefined
  let rerankStatus: RetrievalRerankOutcome | undefined
  let servingToken: string | undefined
  let rerankCapture: RerankCaptureData | undefined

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
      let rerankOutcome: RerankCandidatesResult | null = null
      let rerankFailureReason: RerankFailureReason | undefined
      let rerankFailureMeta: RerankFailureMeta | undefined
      let preparedRerankInput: RerankInputSnapshot | undefined
      if (!deps.llm) {
        rerankStatus = 'skipped_no_llm'
      } else {
        let shouldAdmit = false
        let effectiveRerankTimeoutMs = 0
        if (deadlineMs !== undefined && input.stageBudgets) {
          const finishReserveMs = Math.max(0, input.stageBudgets.rerankFinishReserveMs ?? 100)
          const configuredMinCallMs = Math.max(1, input.stageBudgets.rerankMinCallMs ?? 1200)
          const maxCallMs = input.stageBudgets.rerankMaxCallMs !== undefined
            ? Math.min(rerankTimeoutMs, Math.max(1, input.stageBudgets.rerankMaxCallMs))
            : rerankTimeoutMs
          const effectiveMinCallMs = Math.min(configuredMinCallMs, maxCallMs)
          const availableMs = deadlineMs - clock.now() - finishReserveMs
          effectiveRerankTimeoutMs = Math.min(maxCallMs, availableMs)
          shouldAdmit = effectiveRerankTimeoutMs >= effectiveMinCallMs
        } else {
          const remainingBeforeRerankMs = deadlineMs !== undefined
            ? deadlineMs - clock.now()
            : rerankTimeoutMs + 500
          const MIN_STAGE2_RERANK_BUDGET_MS = 850
          effectiveRerankTimeoutMs = Math.min(rerankTimeoutMs, remainingBeforeRerankMs - 300)
          shouldAdmit = remainingBeforeRerankMs >= MIN_STAGE2_RERANK_BUDGET_MS
        }
        rerankBudgetMs = Math.max(0, Math.floor(effectiveRerankTimeoutMs))
        if (shouldAdmit) {
          rerankerCalled = true
          const rerankStartMs = clock.now()
          rerankOutcome = await rerankRetrievedCandidatesCore({
            prompt,
            cwd: input.cwd,
            project,
            ...(input.harness ? { harness: input.harness } : {}),
            turns: input.turns,
            transcriptProvider: deps.transcriptProvider,
            candidates: rerankPool,
            maxRecords: rerankMaxRecords,
            timeoutMs: effectiveRerankTimeoutMs,
            signal,
            redactionSecrets: input.redactionSecrets,
            ...(input.captureRerank && !diagnostic
              ? {
                  onInputPrepared: (snapshot) => {
                    preparedRerankInput = snapshot
                  }
                }
              : {}),
            onFailure: (reason, meta) => {
              rerankFailureReason = reason
              rerankFailureMeta = meta
              if (meta?.servingToken) servingToken = meta.servingToken
            }
          }, deps.llm, clock)
          stage2RerankMs = rerankOutcome?.durationMs ?? Math.max(0, clock.now() - rerankStartMs)
          if (rerankOutcome?.servingToken) {
            servingToken = rerankOutcome.servingToken
          }
        } else {
          rerankStatus = 'skipped_budget'
        }
      }

      if (deadlineMs !== undefined) {
        remainingBudgetMs = Math.trunc(deadlineMs - clock.now())
      }

      if (rerankOutcome) {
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
        rerankStatus = rerankerAbstained ? 'abstained' : 'ok'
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
        if (rerankerCalled) {
          rerankStatus = rerankFailureReason ?? 'error'
        }
        if (!deps.llm) {
          rerankerFallback = true
          const fallbackCandidates = rawPromptEmbedding
            ? remaining.filter(candidate => {
                if (signalBm25Ids.has(candidate.record.id)) return true
                const entry = merged.get(candidate.record.id)
                const relevance = entry?.relevance ?? candidate.score
                return candidate.similarity >= settings.minSemanticSimilarity && relevance >= settings.minScore
              })
            : []
          if (diagnostic && fallbackCandidates.length > 1) {
            const mmrOutcome = applyMMR(fallbackCandidates, settings.mmrLambda, rerankMaxRecords, { diagnostic: true })
            finalResults = mmrOutcome.selected
            mmrExclusions = mmrOutcome.exclusions
          } else {
            finalResults = fallbackCandidates.length > 1
              ? applyMMR(fallbackCandidates, settings.mmrLambda, rerankMaxRecords)
              : fallbackCandidates.slice(0, rerankMaxRecords)
          }
          if (finalResults.length === 0) {
            rerankerAbstained = true
            abstainReason = !rawPromptEmbedding ? 'embedding_unavailable' : 'reranker_fallback_empty'
          }
        } else {
          // Fail closed whenever Stage-2 reranking is configured but did not produce a valid
          // selection (skipped_budget, timeout, error, invalid_output, aborted) rather than
          // injecting un-reranked Stage-1 candidates.
          rerankerFallback = false
          finalResults = []
          rerankerAbstained = true
          abstainReason = !rawPromptEmbedding
            ? 'embedding_unavailable'
            : (rerankStatus ?? 'reranker_unavailable')
        }
      }

      if (input.captureRerank && !diagnostic && !signal?.aborted && rerankPool.length > 0 && deps.llm) {
        const snapshot = preparedRerankInput ?? buildRerankInputSnapshot({
          prompt,
          cwd: input.cwd,
          project,
          harness: input.harness,
          turns: input.turns ?? [],
          candidates: rerankPool,
          maxRecords: rerankMaxRecords,
          nowMs: clock.now(),
          redactionSecrets: input.redactionSecrets
        })
        const captureModel = rerankOutcome?.model ?? rerankFailureMeta?.model
        const captureUsage = rerankOutcome?.tokenUsage ?? rerankFailureMeta?.tokenUsage
        const captureStopReason = rerankOutcome?.stopReason ?? rerankFailureMeta?.stopReason
        rerankCapture = {
          prompt: snapshot.prompt,
          ...(snapshot.project ? { project: snapshot.project } : {}),
          projectLabel: snapshot.projectLabel,
          ...(snapshot.harness ? { harness: snapshot.harness } : {}),
          turns: snapshot.turns,
          candidates: snapshot.candidates,
          maxRecords: snapshot.maxRecords,
          ...(snapshot.redacted || prompt !== input.prompt ? { redacted: true } : {}),
          ...(rerankStatus ? { rerankOutcome: rerankStatus } : {}),
          selectedIndices: rerankOutcome?.selectedIndices ?? [],
          selectedIds: finalResults.map(item => item.record.id),
          ...(rerankOutcome?.briefCheck ? { briefCheck: rerankOutcome.briefCheck } : {}),
          ...(abstainReason ? { abstainReason } : {}),
          ...(captureStopReason ? { stopReason: captureStopReason } : {}),
          ...(captureModel ? { model: captureModel } : {}),
          ...(servingToken ? { servingToken } : {}),
          ...(captureUsage ? { tokenUsage: captureUsage } : {}),
          stage1EmbedMs,
          stage1SearchMs,
          ...(stage2RerankMs !== undefined ? { stage2RerankMs } : {}),
          ...(rerankBudgetMs !== undefined ? { rerankBudgetMs } : {}),
          ...(remainingBudgetMs !== undefined ? { remainingBudgetMs } : {})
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
    ...(stage2RerankMs !== undefined ? { stage2RerankMs } : {}),
    embedOutcome: embedStatus,
    ...(rerankBudgetMs !== undefined ? { rerankBudgetMs } : {}),
    ...(remainingBudgetMs !== undefined ? { remainingBudgetMs } : {}),
    ...(rerankStatus !== undefined ? { rerankOutcome: rerankStatus } : {}),
    ...(servingToken ? { servingToken } : {})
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
    ...(rerankCapture ? { rerankCapture } : {}),
    diagnostics: diagnostic
      ? {
          search: {
            qualified: finalResults,
            nearMisses: Array.from(searchNearMisses?.values() ?? [])
              .sort((a, b) => b.record.similarity - a.record.similarity),
            queryInfo
          },
          mmrExclusions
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
  const cleanPrompt = stripNoiseWords(input.prompt)
  const settings = input.settings
  const session = input.sessionId && settings.enableTopicSuppression && deps.sessionStore
    ? await deps.sessionStore.load(input.sessionId)
    : null
  const suppressionStateVersion = session?.retrievalStateVersion ?? 0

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
