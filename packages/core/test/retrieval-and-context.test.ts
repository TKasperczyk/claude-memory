import { describe, expect, it, vi } from 'vitest'
import {
  CONTEXT_PREAMBLE,
  DEFAULT_RETRIEVAL_SETTINGS,
  LEGACY_CONTEXT_PREAMBLES,
  MAX_RERANK_TOOL_CANDIDATE_INDEX,
  SERVER_CONTEXT_PREAMBLE,
  applyMMR,
  applyMemoryUpdateCore,
  applyRecentlyInjectedSuppression,
  buildContext,
  buildRerankTool,
  computeSmoothedUtility,
  computeUnifiedScore,
  cosineSimilarity,
  extractFallbackKeywords,
  extractRecordsCore,
  formatRecordForTool,
  getRecordEvidenceTimestamp,
  retrieveContextCore,
  type DiscoveryRecord,
  type EmbeddingClient,
  type HybridSearchResult,
  type LlmTransport,
  type MemoryRecord,
  type MemoryStore,
  type ProcedureRecord,
  type RetrievalSettings,
  type WarningRecord
} from '../src/index.js'
import { buildPriorKnowledgeSection } from '../src/extract.js'
import { buildRerankUserPrompt, summarizeCandidateForRerank } from '../src/retrieval-reranker.js'

function makeDiscovery(id: string, what: string, embedding: number[], overrides: Partial<DiscoveryRecord> = {}): DiscoveryRecord {
  return {
    id,
    type: 'discovery',
    what,
    confidence: 'verified',
    project: '/workspace/repo',
    scope: 'project',
    timestamp: 1_700_000_000_000,
    embedding,
    ...overrides
  }
}

describe('retrieval scoring, MMR, suppression & context', () => {
  it('computes unified scores, smoothed utility, and cosine similarity', () => {
    const rec = makeDiscovery('r1', 'Use WAL mode', [1, 0], { retrievalCount: 10, usageCount: 5 })
    const utility = computeSmoothedUtility(rec)
    expect(utility).toBeGreaterThan(0.3)
    expect(cosineSimilarity([1, 0], [1, 0])).toBeCloseTo(1, 6)
    expect(cosineSimilarity([1, 0], [0, 1])).toBeCloseTo(0, 6)

    const breakdown = computeUnifiedScore({
      similarity: 0.8,
      keywordMatch: true,
      usageRatio: utility,
      projectMatch: true,
      settings: DEFAULT_RETRIEVAL_SETTINGS
    })
    expect(breakdown.total).toBeGreaterThan(breakdown.semantic)
    expect(breakdown.projectBoost).toBe(DEFAULT_RETRIEVAL_SETTINGS.projectMatchBonus)
  })

  it('applies MMR diversity and soft/hard topic suppression', () => {
    const a = makeDiscovery('a', 'First fact', [1, 0, 0])
    const b = makeDiscovery('b', 'Near duplicate of first', [0.99, 0.14, 0])
    const c = makeDiscovery('c', 'Distinct orthogonal fact', [0, 0, 1])

    const candidates: HybridSearchResult[] = [
      { record: a, score: 0.9, similarity: 0.9, keywordMatch: false },
      { record: b, score: 0.88, similarity: 0.88, keywordMatch: false },
      { record: c, score: 0.8, similarity: 0.8, keywordMatch: false }
    ]

    const mmr = applyMMR(candidates, 0.5, 2)
    expect(mmr.map(x => x.record.id)).toEqual(['a', 'c'])

    const hard = applyRecentlyInjectedSuppression(candidates, new Set(['a']), {
      suppressionMode: 'hard',
      suppressionPenalty: 0.5
    })
    expect(hard.results.map(x => x.record.id)).toEqual(['b', 'c'])
    expect(hard.exclusions).toHaveLength(1)

    const soft = applyRecentlyInjectedSuppression(candidates, new Set(['a']), {
      suppressionMode: 'soft',
      suppressionPenalty: 0.5
    })
    expect(soft.results[0].record.id).toBe('b')
    expect(soft.results.find(x => x.record.id === 'a')?.score).toBeCloseTo(0.45, 5)
  })

  it('runs Stage-1 -> Stage-2 rerank pipeline with mock Store, Embedder, and LlmTransport', async () => {
    const r1 = makeDiscovery('11111111-1111-1111-1111-111111111111', 'LanceDB uses Arrow IPC buffers', [1, 0])
    const r2 = makeDiscovery('22222222-2222-2222-2222-222222222222', 'Vite proxy forwards /api to port 3001', [0, 1])

    const store = {
      hybridSearch: async (params: { keywordWeight: number }) => {
        if (params.keywordWeight > 0) {
          return [{ record: r1, score: 2.2, similarity: 0, keywordMatch: true, bm25Score: 2.2 }]
        }
        return [{ record: r2, score: 0.85, similarity: 0.85, keywordMatch: false }]
      },
      getByIds: async () => [],
      iterate: async function* () {}
    } as unknown as MemoryStore

    const embedder: EmbeddingClient = {
      dimensions: 2,
      embed: async texts => texts.map(() => [0, 1])
    }

    const llm: LlmTransport = {
      complete: async () => ({
        toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [0] } },
        usage: { inputTokens: 100, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
      })
    }

    const settings: RetrievalSettings = {
      ...DEFAULT_RETRIEVAL_SETTINGS,
      enableTopicSuppression: false
    }

    const result = await retrieveContextCore(
      {
        prompt: 'Why does the Vite proxy fail on /api requests?',
        cwd: '/workspace/repo',
        project: '/workspace/repo',
        signals: { errors: [], commands: [] },
        settings,
        injectionConfig: { maxRecords: 5, maxTokens: 2000 }
      },
      {
        store,
        embedder,
        llm,
        clock: { now: () => 1_700_000_060_000 },
        formatProjectLabel: () => 'custom-repo-label'
      }
    )

    expect(result.timedOut).toBe(false)
    expect(result.telemetry?.pipeline).toBe('stage2-rerank')
    expect(result.telemetry?.rerankerCalled).toBe(true)
    expect(result.injectedRecords).toHaveLength(1)
    expect(result.context).toContain('[custom-repo-label | just now]')
  })

  it('formats context with custom preamble, nowMs, and formatProjectLabel', () => {
    const rec = makeDiscovery('abc12345-0000-0000-0000-000000000000', 'Store snapshots in JSONL', [1, 0], {
      timestamp: 1_000_000
    })
    const built = buildContext([rec], { injection: { maxRecords: 5, maxTokens: 1000 } }, {
      nowMs: 1_000_000 + 2 * 60 * 60 * 1000,
      formatProjectLabel: () => 'repo-x',
      preamble: 'CUSTOM_PREAMBLE'
    })
    expect(built.context).toContain('CUSTOM_PREAMBLE')
    expect(built.context).toContain('[repo-x | 2h ago]')
  })

  it('orders Stage-1 double-tied candidates by Empirical-Bayes utility (u-0 vs h-2)', async () => {
    const u0 = makeDiscovery('u-0', 'Unused candidate at index 0', [1, 0], { retrievalCount: 0, usageCount: 0 })
    const h2 = makeDiscovery('h-2', 'Helpful candidate at index 1', [1, 0], { retrievalCount: 2, usageCount: 2 })

    const store = {
      hybridSearch: async (params: { keywordWeight: number }) => {
        if (params.keywordWeight > 0) {
          return [
            { record: u0, score: 1.5, similarity: 0, keywordMatch: true, bm25Score: 1.5 },
            { record: h2, score: 1.5, similarity: 0, keywordMatch: true, bm25Score: 1.5 }
          ]
        }
        return [
          { record: u0, score: 1.0, similarity: 1.0, keywordMatch: false },
          { record: h2, score: 1.0, similarity: 1.0, keywordMatch: false }
        ]
      },
      getByIds: async () => [],
      iterate: async function* () {}
    } as unknown as MemoryStore

    const embedder: EmbeddingClient = {
      dimensions: 2,
      embed: async texts => texts.map(() => [1, 0])
    }

    const llm: LlmTransport = {
      complete: async () => ({
        toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [0] } },
        usage: { inputTokens: 50, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
      })
    }

    const settings: RetrievalSettings = {
      ...DEFAULT_RETRIEVAL_SETTINGS,
      enableTopicSuppression: false
    }

    const result = await retrieveContextCore(
      {
        prompt: 'Check database pool configuration details',
        cwd: '/workspace/repo',
        project: '/workspace/repo',
        signals: { errors: [], commands: [] },
        settings,
        injectionConfig: { maxRecords: 5, maxTokens: 2000 }
      },
      { store, embedder, llm, clock: { now: () => 1_700_000_060_000 } }
    )

    expect(result.stage1Candidates?.map(c => c.record.id)).toEqual(['h-2', 'u-0'])
  })

  it('orders 12-way vector ties with 1e-6 Float32 jitter by Empirical-Bayes utility (unused-0..10 vs high-10)', async () => {
    const unused = Array.from({ length: 11 }, (_, i) =>
      makeDiscovery(`unused-${i}`, `Unused record ${i}`, [1, 0], { retrievalCount: 0, usageCount: 0 })
    )
    const high10 = makeDiscovery('high-10', 'High utility record', [1, 0], { retrievalCount: 10, usageCount: 10 })

    const store = {
      hybridSearch: async (params: { keywordWeight: number }) => {
        if (params.keywordWeight > 0) return []
        return [
          ...unused.map(record => ({ record, score: 1.0, similarity: 1.0, keywordMatch: false })),
          { record: high10, score: 1.0 - 5e-7, similarity: 1.0 - 5e-7, keywordMatch: false }
        ]
      },
      getByIds: async () => [],
      iterate: async function* () {}
    } as unknown as MemoryStore

    const embedder: EmbeddingClient = {
      dimensions: 2,
      embed: async texts => texts.map(() => [1, 0])
    }

    const llm: LlmTransport = {
      complete: async () => ({
        toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [0] } },
        usage: { inputTokens: 50, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
      })
    }

    const settings: RetrievalSettings = {
      ...DEFAULT_RETRIEVAL_SETTINGS,
      enableTopicSuppression: false
    }

    const result = await retrieveContextCore(
      {
        prompt: 'Check database pool configuration details',
        cwd: '/workspace/repo',
        project: '/workspace/repo',
        signals: { errors: [], commands: [] },
        settings,
        injectionConfig: { maxRecords: 5, maxTokens: 2000 }
      },
      { store, embedder, llm, clock: { now: () => 1_700_000_060_000 } }
    )

    expect(result.stage1Candidates?.[0]?.record.id).toBe('high-10')
  })

  it('resists near-tie BM25 docLen noise while keeping signal/project matches above non-signal/non-project', async () => {
    const unused = makeDiscovery('unused', 'Unused global record', [1, 0], {
      scope: 'global',
      project: undefined,
      retrievalCount: 0,
      usageCount: 0
    })
    const used1 = makeDiscovery('used-1', 'Used global record', [1, 0], {
      scope: 'global',
      project: undefined,
      retrievalCount: 1,
      usageCount: 1
    })

    const storeNoise = {
      hybridSearch: async (params: { keywordWeight: number }) => {
        if (params.keywordWeight > 0) {
          return [
            { record: unused, score: 0.405, similarity: 0, keywordMatch: true, bm25Score: 0.405 },
            { record: used1, score: 0.397, similarity: 0, keywordMatch: true, bm25Score: 0.397 }
          ]
        }
        return [
          { record: unused, score: 1.0, similarity: 1.0, keywordMatch: false },
          { record: used1, score: 1.0, similarity: 1.0, keywordMatch: false }
        ]
      },
      getByIds: async () => [],
      iterate: async function* () {}
    } as unknown as MemoryStore

    const embedder: EmbeddingClient = {
      dimensions: 2,
      embed: async texts => texts.map(() => [1, 0])
    }

    const llm: LlmTransport = {
      complete: async () => ({
        toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [0] } },
        usage: { inputTokens: 50, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
      })
    }

    const settings: RetrievalSettings = {
      ...DEFAULT_RETRIEVAL_SETTINGS,
      enableTopicSuppression: false
    }

    const resNoise = await retrieveContextCore(
      {
        prompt: 'Check eb-app settings',
        cwd: '/workspace/repo',
        project: '/workspace/repo',
        signals: { errors: [], commands: [] },
        settings,
        injectionConfig: { maxRecords: 5, maxTokens: 2000 }
      },
      { store: storeNoise, embedder, llm, clock: { now: () => 1_700_000_060_000 } }
    )
    expect(resNoise.stage1Candidates?.map(c => c.record.id)).toEqual(['used-1', 'unused'])

    // Verify project match and signal match still outrank high-utility non-project/non-signal candidate
    const highGlobal = makeDiscovery('high-global', 'High utility global record', [1, 0], {
      scope: 'global',
      project: undefined,
      retrievalCount: 10,
      usageCount: 10
    })
    const unusedProject = makeDiscovery('unused-proj', 'Unused project record', [1, 0], {
      scope: 'project',
      project: '/workspace/repo',
      retrievalCount: 0,
      usageCount: 0
    })
    const unusedSignal = makeDiscovery('unused-signal', 'Unused signal record', [1, 0], {
      scope: 'global',
      project: undefined,
      retrievalCount: 0,
      usageCount: 0
    })

    const storeHierarchy = {
      hybridSearch: async (params: { keywordWeight: number; keywordQueries?: string[] }) => {
        if (params.keywordWeight > 0) {
          if (params.keywordQueries?.some(q => q.includes('ECONNREFUSED'))) {
            return [{ record: unusedSignal, score: 1.0, similarity: 0, keywordMatch: true, bm25Score: 1.0 }]
          }
          return [
            { record: highGlobal, score: 1.0, similarity: 0, keywordMatch: true, bm25Score: 1.0 },
            { record: unusedProject, score: 1.0, similarity: 0, keywordMatch: true, bm25Score: 1.0 },
            { record: unusedSignal, score: 1.0, similarity: 0, keywordMatch: true, bm25Score: 1.0 }
          ]
        }
        return [
          { record: highGlobal, score: 1.0, similarity: 1.0, keywordMatch: false },
          { record: unusedProject, score: 1.0, similarity: 1.0, keywordMatch: false },
          { record: unusedSignal, score: 1.0, similarity: 1.0, keywordMatch: false }
        ]
      },
      getByIds: async () => [],
      iterate: async function* () {}
    } as unknown as MemoryStore

    const resHierarchy = await retrieveContextCore(
      {
        prompt: 'Why did ECONNREFUSED happen?',
        cwd: '/workspace/repo',
        project: '/workspace/repo',
        signals: { errors: ['ECONNREFUSED'], commands: [] },
        settings,
        injectionConfig: { maxRecords: 5, maxTokens: 2000 }
      },
      { store: storeHierarchy, embedder, llm, clock: { now: () => 1_700_000_060_000 } }
    )
    expect(resHierarchy.stage1Candidates?.map(c => c.record.id)).toEqual([
      'unused-signal',
      'unused-proj',
      'high-global'
    ])
  })

  it('caps Stage-2 reranker selections to settings.rerankMaxRecords even when the LLM returns more indices', async () => {
    const records = Array.from({ length: 5 }, (_, i) =>
      makeDiscovery(`rec-${i}`, `Fact number ${i}`, [1, 0])
    )
    const hybridItems: HybridSearchResult[] = records.map(record => ({
      record,
      score: 0.9,
      similarity: 0.9,
      keywordMatch: false
    }))

    const store = {
      hybridSearch: async (params: { keywordWeight: number }) =>
        params.keywordWeight > 0 ? [] : hybridItems,
      getByIds: async () => [],
      iterate: async function* () {}
    } as unknown as MemoryStore

    const embedder: EmbeddingClient = {
      dimensions: 2,
      embed: async texts => texts.map(() => [1, 0])
    }

    const llm: LlmTransport = {
      complete: async () => ({
        toolUse: {
          name: 'emit_reranked_memories',
          input: { selectedIndices: [0, 1, 2, 3, 4] }
        },
        usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
      })
    }

    const settings: RetrievalSettings = {
      ...DEFAULT_RETRIEVAL_SETTINGS,
      enableTopicSuppression: false,
      rerankMaxRecords: 2
    }

    const result = await retrieveContextCore(
      {
        prompt: 'Explain configuration facts',
        cwd: '/workspace/repo',
        project: '/workspace/repo',
        signals: { errors: [], commands: [] },
        settings,
        injectionConfig: { maxRecords: 5, maxTokens: 2000 }
      },
      {
        store,
        embedder,
        llm,
        clock: { now: () => 1_700_000_060_000 }
      }
    )

    expect(result.results).toHaveLength(2)
    expect(result.injectedRecords).toHaveLength(2)
  })

  it('guards applyMMR and extractFallbackKeywords against NaN and <= 0 bounds', () => {
    const rec = makeDiscovery('mmr-b-1', 'Alpha fact', [1, 0])
    const candidates: HybridSearchResult[] = [
      { record: rec, similarity: 0.9, keywordMatch: false, score: 0.9 }
    ]

    for (const badLimit of [Number.NaN, Number.POSITIVE_INFINITY, 0, -2, 0.5]) {
      expect(applyMMR(candidates, 0.7, badLimit)).toEqual([])
      expect(applyMMR(candidates, 0.7, badLimit, { diagnostic: true })).toEqual({
        selected: [],
        ordered: candidates,
        exclusions: []
      })
    }

    for (const badMax of [Number.NaN, 0, -1, 0.5]) {
      expect(extractFallbackKeywords('alpha beta gamma', badMax)).toEqual([])
    }
    expect(extractFallbackKeywords('alpha beta gamma').length).toBeGreaterThan(0)
  })

  it('fails closed when prompt embedding is unavailable and enforces >= 0.55 similarity floor on shared scopes', async () => {
    const sharedEnvLow = makeDiscovery('env-low', 'Low sim env fact', [0.5, Math.sqrt(1 - 0.25)], {
      scope: 'environment',
      project: ''
    })
    const sharedGlobalLow = makeDiscovery('global-low', 'Low sim global fact', [0.54, Math.sqrt(1 - 0.54 * 0.54)], {
      scope: 'global',
      project: ''
    })
    const sharedEnvHigh = makeDiscovery('env-high', 'High sim env fact', [0.6, 0.8], {
      scope: 'environment',
      project: ''
    })
    const projMedium = makeDiscovery('proj-med', 'Medium sim project fact', [0.5, Math.sqrt(1 - 0.25)], {
      scope: 'project',
      project: '/workspace/repo'
    })
    const signalRec = makeDiscovery('sig-env', 'Exact error match env fact', [0, 1], {
      scope: 'environment',
      project: ''
    })

    const settings: RetrievalSettings = {
      ...DEFAULT_RETRIEVAL_SETTINGS,
      stage1MinSimilarity: 0.45,
      enableTopicSuppression: false
    }

    // 1. Shared-scope similarity floor (>= 0.55) filters env-low (0.50) and global-low (0.54)
    //    while keeping env-high (0.60), proj-med (0.50, project scope), and exact signal hits
    let rerankCandidatesSeen: string[] = []
    const storeFloor = {
      hybridSearch: async (params: { keywordWeight: number; keywordQueries?: string[] }) => {
        if (params.keywordWeight > 0) {
          if (params.keywordQueries?.some(q => q.includes('EADDRINUSE'))) {
            return [{ record: signalRec, score: 4.0, similarity: 0, keywordMatch: true, bm25Score: 4.0 }]
          }
          return [
            { record: sharedEnvLow, score: 3.0, similarity: 0, keywordMatch: true, bm25Score: 3.0 },
            { record: sharedGlobalLow, score: 3.0, similarity: 0, keywordMatch: true, bm25Score: 3.0 }
          ]
        }
        return [
          { record: sharedEnvLow, score: 0.5, similarity: 0.5, keywordMatch: false },
          { record: sharedGlobalLow, score: 0.54, similarity: 0.54, keywordMatch: false },
          { record: sharedEnvHigh, score: 0.6, similarity: 0.6, keywordMatch: false },
          { record: projMedium, score: 0.5, similarity: 0.5, keywordMatch: false }
        ]
      },
      getByIds: async () => [],
      iterate: async function* () {}
    } as unknown as MemoryStore

    const resFloor = await retrieveContextCore(
      {
        prompt: 'Why did EADDRINUSE fail?',
        cwd: '/workspace/repo',
        project: '/workspace/repo',
        signals: { errors: ['EADDRINUSE'], commands: [] },
        settings,
        injectionConfig: { maxRecords: 5, maxTokens: 2000 },
        diagnostic: true
      },
      {
        store: storeFloor,
        embedder: { dimensions: 2, embed: async texts => texts.map(() => [1, 0]) },
        llm: {
          complete: async req => {
            rerankCandidatesSeen = (req.messages[0]?.content ?? '').match(/\[(?:0|1|2|3|4)\]/g) ?? []
            return {
              toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [0] } },
              usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
            }
          }
        }
      }
    )

    const survivingIds = (resFloor.stage1Candidates ?? []).map(c => c.record.id)
    expect(survivingIds).toContain('env-high')
    expect(survivingIds).toContain('proj-med')
    expect(survivingIds).toContain('sig-env')
    expect(survivingIds).not.toContain('env-low')
    expect(survivingIds).not.toContain('global-low')
    expect(rerankCandidatesSeen.length).toBeGreaterThan(0)
    expect(
      resFloor.diagnostics?.search.nearMisses.some(
        nm => nm.record.record.id === 'env-low' && nm.exclusionReasons.some(e => e.threshold === 0.55)
      )
    ).toBe(true)

    // 1b. Shared-scope floor tracks stage1MinSimilarity + 0.10 (e.g. 0.30 -> 0.40 for text-embedding-3-large)
    const resScaled = await retrieveContextCore(
      {
        prompt: 'Why did EADDRINUSE fail?',
        cwd: '/workspace/repo',
        project: '/workspace/repo',
        signals: { errors: [], commands: [] },
        settings: { ...settings, stage1MinSimilarity: 0.30 },
        injectionConfig: { maxRecords: 5, maxTokens: 2000 },
        diagnostic: true
      },
      {
        store: storeFloor,
        embedder: { dimensions: 2, embed: async texts => texts.map(() => [1, 0]) },
        llm: {
          complete: async () => ({
            toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [0] } },
            usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
          })
        }
      }
    )
    const scaledIds = (resScaled.stage1Candidates ?? []).map(c => c.record.id)
    expect(scaledIds).toContain('env-low')
    expect(scaledIds).toContain('global-low')

    // 2. Fail-closed when embedder throws: broad BM25 hits never reach reranker or fallback
    let rerankerInvoked = false
    const failingEmbedder: EmbeddingClient = {
      dimensions: 2,
      embed: async () => {
        throw new Error('embedding timeout')
      }
    }
    const resNoEmbed = await retrieveContextCore(
      {
        prompt: 'How is caching configured here?',
        cwd: '/workspace/repo',
        project: '/workspace/repo',
        signals: { errors: [], commands: [] },
        settings,
        injectionConfig: { maxRecords: 5, maxTokens: 2000 }
      },
      {
        store: storeFloor,
        embedder: failingEmbedder,
        llm: {
          complete: async () => {
            rerankerInvoked = true
            return {
              toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [0] } },
              usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
            }
          }
        }
      }
    )
    expect(rerankerInvoked).toBe(false)
    expect(resNoEmbed.injectedRecords).toEqual([])
    expect(resNoEmbed.telemetry?.rerankerAbstained).toBe(true)
    expect(resNoEmbed.telemetry?.abstainReason).toBe('embedding_unavailable')
  })

  it('reports mmr_diversity_penalty exclusions during diagnostic Stage-2 fallback', async () => {
    const a = makeDiscovery('a', 'First fact', [1, 0, 0])
    const b = makeDiscovery('b', 'Near duplicate of first', [0.99, 0.14, 0])
    const c = makeDiscovery('c', 'Distinct orthogonal fact', [0, 0, 1])

    const store: MemoryStore = {
      hybridSearch: async (params: { keywordWeight: number; diagnostic?: boolean }) => {
        if (params.keywordWeight > 0) {
          return params.diagnostic ? { qualified: [], nearMisses: [] } : []
        }
        const hits: HybridSearchResult[] = [
          { record: a, score: 0.9, similarity: 0.9, keywordMatch: false },
          { record: b, score: 0.88, similarity: 0.88, keywordMatch: false },
          { record: c, score: 0.8, similarity: 0.8, keywordMatch: false }
        ]
        return params.diagnostic ? { qualified: hits, nearMisses: [] } : hits
      }
    } as unknown as MemoryStore

    const res = await retrieveContextCore(
      {
        prompt: 'Explain the database concurrency design',
        cwd: '/workspace/repo',
        project: '/workspace/repo',
        signals: { errors: [], commands: [] },
        settings: {
          ...DEFAULT_RETRIEVAL_SETTINGS,
          enableTopicSuppression: false,
          mmrLambda: 0.5,
          rerankMaxRecords: 2,
          minSemanticSimilarity: 0.65,
          minScore: 0.45
        },
        injectionConfig: { maxRecords: 5, maxTokens: 2000 },
        diagnostic: true
      },
      {
        store,
        embedder: { dimensions: 3, embed: async texts => texts.map(() => [1, 0, 0]) }
      }
    )

    expect(res.telemetry?.rerankerCalled).toBe(false)
    expect(res.telemetry?.rerankerFallback).toBe(true)
    expect(res.results.map(r => r.record.id)).toEqual(['a', 'c'])
    expect(
      res.diagnostics?.context.exclusions.some(
        nm => nm.record.record.id === 'b'
          && nm.exclusionReasons.some(r => r.reason === 'mmr_diversity_penalty')
      )
    ).toBe(true)
  })

  it('exposes consequential warning/procedure overrides past 320 chars to reranker and uses observedAt for displayed age', async () => {
    const DAY = 24 * 60 * 60 * 1000
    const NOW = 1_800_000_000_000
    const observed18dAgo = NOW - 18 * DAY
    const edited2hAgo = NOW - 2 * 60 * 60 * 1000

    const longWarning: WarningRecord = {
      id: '37ad7f1d-0000-0000-0000-000000000001',
      type: 'warning',
      scope: 'environment',
      project: '',
      severity: 'critical',
      avoid: 'Starting any Codex session in labs, tests, or anything the assistant starts on Fast or Ultrafast speed tiers without permission',
      useInstead: 'Run labs and assistant-started sessions on default speed (Neither); use Fast/Ultrafast ONLY when explicitly requested. Builders spawned through codex-swarm should pass config service_tier: "default" unless explicitly requested.',
      reason: 'Prevents unexpected quota drain on background runs.',
      synthesizedAt: observed18dAgo,
      createdAt: observed18dAgo,
      observedAt: observed18dAgo,
      timestamp: edited2hAgo
    }

    const longProc: ProcedureRecord = {
      id: 'fc279729-0000-0000-0000-000000000002',
      type: 'procedure',
      scope: 'environment',
      project: '',
      name: 'Spawn sol builders via codex-swarm',
      prerequisites: ['Clean git worktree'],
      steps: [
        'sol builders means Codex builder tasks running gpt-6.2-sol via codex-swarm MCP.',
        'Call codex_async and codex_wait in the same turn with cwd set to the repo and model gpt-6.2-sol.',
        'With no tier named, force service_tier: "default" to override config.toml.',
        'Resume follow-ups with threadId.',
        'List off-limits peer files in the prompt.'
      ],
      context: { project: '' },
      createdAt: observed18dAgo,
      observedAt: observed18dAgo,
      timestamp: edited2hAgo
    }

    // Reranker previews must expose overrides past 320 chars and procedure prerequisites
    const warnPreview = summarizeCandidateForRerank(longWarning)
    expect(warnPreview).toContain('service_tier: "default"')
    const procPreview = summarizeCandidateForRerank(longProc)
    expect(procPreview).toContain('With no tier named, force service_tier: "default"')
    expect(procPreview).toContain('Clean git worktree')

    // Reranker prompt & injected context must display observedAt age (18d / 2w ago), NOT edited timestamp (2h)
    const rerankPrompt = buildRerankUserPrompt(
      'Use gpt-6.2-sol builder for this fix',
      '/workspace/repo',
      'repo:app',
      [],
      [
        { record: longWarning, score: 0.9, similarity: 0.85, keywordMatch: true },
        { record: longProc, score: 0.85, similarity: 0.8, keywordMatch: false }
      ],
      3,
      NOW
    )
    expect(rerankPrompt).toContain('[warning | env | 18d]')
    expect(rerankPrompt).not.toContain('| 2h]')

    const ctx = buildContext(
      [longWarning, longProc],
      { injection: { maxRecords: 5, maxTokens: 2000 } },
      { nowMs: NOW }
    )
    expect(ctx.context).toContain('inherit effective defaults')
    expect(ctx.context).toContain('[env | 2w ago]')
    expect(ctx.context).not.toContain('2h ago')
    expect(CONTEXT_PREAMBLE).not.toBe(LEGACY_CONTEXT_PREAMBLES[1])
    expect(SERVER_CONTEXT_PREAMBLE).not.toBe(LEGACY_CONTEXT_PREAMBLES[0])

    // Tool projection exposes distinct createdAt, observedAt, and timestamp
    const toolView = formatRecordForTool(longWarning)
    expect(toolView.createdAt).toBe(new Date(observed18dAgo).toISOString())
    expect(toolView.observedAt).toBe(new Date(observed18dAgo).toISOString())
    expect(toolView.timestamp).toBe(new Date(edited2hAgo).toISOString())

    // Manual update preserves legacy createdAt/observedAt from synthesizedAt/timestamp without polluting updatedFields
    const legacyWarning: WarningRecord = {
      ...longWarning,
      createdAt: undefined,
      observedAt: undefined,
      timestamp: observed18dAgo + DAY
    }
    // Before AND after a manual edit, legacy warning evidence age uses synthesizedAt consistently
    expect(getRecordEvidenceTimestamp(legacyWarning)).toBe(observed18dAgo)

    let writtenUpdates: Partial<MemoryRecord> | null = null
    const store = {
      getById: async () => legacyWarning,
      update: async (_id: string, u: Partial<MemoryRecord>) => {
        writtenUpdates = u
        return true
      },
      patchMany: async () => 1
    } as unknown as Pick<MemoryStore, 'getById' | 'update' | 'patchMany'>

    const mut = await applyMemoryUpdateCore(
      { id: legacyWarning.id, fields: { severity: 'caution' } },
      { store, clock: { now: () => NOW } }
    )
    expect(mut.ok).toBe(true)
    if (mut.ok) {
      expect(mut.updatedFields).toEqual(['severity'])
    }
    expect(writtenUpdates).toMatchObject({
      severity: 'caution',
      timestamp: NOW,
      createdAt: observed18dAgo,
      observedAt: observed18dAgo
    })

    // Reranker procedure preview shares injection structure (per-step caps + verification + 1500 budget)
    const procWithVerify: ProcedureRecord = {
      id: 'proc-verify-override',
      type: 'procedure',
      scope: 'environment',
      name: 'Run Codex worker',
      steps: [
        `Step 1 ${'x'.repeat(500)}`,
        'Step 2 pass --model gpt-6.2-sol',
        'Step 3 verify output'
      ],
      prerequisites: ['codex CLI installed'],
      verification: 'Confirm service_tier=default in rollout',
      timestamp: NOW
    }
    const verifyPreview = summarizeCandidateForRerank(procWithVerify)
    expect(verifyPreview).toContain('Step 2 pass --model gpt-6.2-sol')
    expect(verifyPreview).toContain('verify: Confirm service_tier=default in rollout')
    expect(verifyPreview).toContain('prereqs: codex CLI installed')
  })

  it('keeps already-rated injected memories in dedup context while restricting helpfulMemoryIds to rateableMemoryIds', async () => {
    const priorSection = buildPriorKnowledgeSection(
      [
        { id: 'mem-rated', snippet: 'Already rated rule', injectedAt: 1000 },
        { id: 'mem-unrated', snippet: 'Freshly injected tip', injectedAt: 2000 }
      ],
      { rateUsefulness: true, rateableMemoryIds: ['mem-unrated'] }
    )
    expect(priorSection).toContain('[mem-rated] (already rated - dedup/change-detection only)')
    expect(priorSection).toContain('[mem-unrated] Freshly injected tip')
    expect(priorSection).toContain('dependent evidence')
    expect(priorSection).toContain('materially helped achieve a correct outcome')

    // Attempting to rate an already-rated ID is rejected as unknown relative to rateableMemoryIds
    const llm: LlmTransport = {
      complete: async () => ({
        toolUse: {
          name: 'emit_records',
          input: { records: [], helpfulMemoryIds: ['mem-rated', 'mem-unrated'] }
        },
        usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
      })
    }
    const extracted = await extractRecordsCore(
      {
        messages: [],
        events: [{ type: 'user', text: 'Run checks' }, { type: 'assistant', text: 'Done' }],
        toolCalls: [],
        toolResults: [],
        parseErrors: 0
      },
      {
        sessionId: 's1',
        cwd: '/repo',
        project: 'repo:app',
        injectedMemories: [
          { id: 'mem-rated', snippet: 'Already rated rule', injectedAt: 1000 },
          { id: 'mem-unrated', snippet: 'Freshly injected tip', injectedAt: 2000 }
        ],
        rateableMemoryIds: ['mem-unrated'],
        rateUsefulness: true
      },
      { llm, model: 'm', maxTokens: 1000 }
    )
    expect(extracted.usefulnessRated).toBe(true)
    expect(extracted.helpfulMemoryIds).toEqual(['mem-unrated'])
    expect(extracted.usefulnessHadUnknownIds).toBe(true)
  })

  it('keeps buildRerankTool schema stable across pool sizes, omits abstainReason, and captures contemporaneous rerank inputs + telemetry', async () => {
    const tool1 = buildRerankTool(0, 3)
    const tool5 = buildRerankTool(4, 3)
    const tool18 = buildRerankTool(17, 3)
    expect(tool1).toEqual(tool5)
    expect(tool5).toEqual(tool18)
    const props = (tool18.input_schema.properties as Record<string, any>)
    expect(Object.keys(props)).toEqual(['briefCheck', 'selectedIndices'])
    expect(props.briefCheck.description).toBe(
      'Terse check (<=12 words): USER_PROMPT target + new-value/already-in-prompt/mismatch/bare-followup/runtime-setting reason.'
    )
    expect(props.abstainReason).toBeUndefined()
    expect(props.selectedIndices.items.maximum).toBe(MAX_RERANK_TOOL_CANDIDATE_INDEX)
    expect(buildRerankTool(150, 3).input_schema.properties).toMatchObject({
      selectedIndices: { items: { maximum: 150 } }
    })

    const rec0 = makeDiscovery('r0', 'Use bun test for proxy-server', [1, 0, 0])
    const rec1 = makeDiscovery('r1', 'Restart caddy after vhost edit', [0.8, 0.6, 0])
    const store = {
      hybridSearch: async (params: any) => {
        if (params.keywordWeight > 0) return []
        return [
          { record: rec0, score: 0.9, similarity: 0.9, keywordMatch: false },
          { record: rec1, score: 0.8, similarity: 0.8, keywordMatch: false }
        ]
      }
    } as unknown as MemoryStore

    const llm = {
      complete: vi.fn<LlmTransport['complete']>(async () => ({
        toolUse: {
          name: 'emit_reranked_memories',
          // Index 50 is within tool schema maximum (99) but out of pool bounds -> locally ignored
          input: { briefCheck: 'r0 matches bun test question', selectedIndices: [0, 50] }
        },
        servingToken: 'fallback-pool',
        usage: { inputTokens: 120, outputTokens: 28, cacheCreationInputTokens: 0, cacheReadInputTokens: 90 }
      }))
    }

    const res = await retrieveContextCore(
      {
        prompt: 'How do I run proxy-server tests?',
        cwd: '/workspace/repo',
        project: '/workspace/repo',
        harness: 'Codex',
        turns: [{ user: 'Earlier turn', assistant: 'Earlier reply' }],
        signals: { errors: [], commands: [] },
        settings: { ...DEFAULT_RETRIEVAL_SETTINGS, enableTopicSuppression: false },
        injectionConfig: { maxRecords: 3, maxTokens: 2000 },
        deadlineMs: 2_000_000_003_500,
        captureRerank: true
      },
      {
        store,
        embedder: { dimensions: 3, embed: async texts => texts.map(() => [1, 0, 0]) },
        llm,
        clock: { now: () => 2_000_000_001_000 }
      }
    )

    expect(llm.complete).toHaveBeenCalledTimes(1)
    const [[request]] = llm.complete.mock.calls
    const prompt = Array.isArray(request.system) ? request.system[0].text : request.system
    expect(request.maxTokens).toBe(256)
    const rule4 = prompt.slice(prompt.indexOf('4. Strict entity'), prompt.indexOf('5. Hard rule'))
    expect(rule4).toContain('information ALREADY stated in USER_PROMPT')
    expect(rule4).toContain('a selected memory must add concrete NEW information not already in the prompt')
    expect(rule4).toContain('keep applicable operational/safety warnings even if the prompt names the action')
    expect(prompt).not.toMatch(/Incremental value:|Conditional warnings:/)
    expect(prompt).toContain('6. Never pad results')
    expect(prompt).toContain('7. Output ONLY via the tool')
    expect(res.results.map(r => r.record.id)).toEqual(['r0'])
    expect(res.telemetry?.servingToken).toBe('fallback-pool')
    expect(res.telemetry?.remainingBudgetMs).toBe(2500)
    expect(res.rerankCapture).toBeDefined()
    expect(res.rerankCapture?.candidates.map(c => c.id)).toEqual(['r0', 'r1'])
    expect(res.rerankCapture?.candidates[0]?.summary).toContain('Use bun test for proxy-server')
    expect(res.rerankCapture?.selectedIds).toEqual(['r0'])
    expect(res.rerankCapture?.briefCheck).toBe('r0 matches bun test question')
    expect(res.rerankCapture?.servingToken).toBe('fallback-pool')
    expect(res.rerankCapture?.remainingBudgetMs).toBe(2500)

    // Local callers (captureRerank omitted) and diagnostic (/simulate) mode do not emit rerankCapture
    const defaultCaller = await retrieveContextCore(
      {
        prompt: 'How do I run proxy-server tests?',
        cwd: '/workspace/repo',
        project: '/workspace/repo',
        signals: { errors: [], commands: [] },
        settings: { ...DEFAULT_RETRIEVAL_SETTINGS, enableTopicSuppression: false },
        injectionConfig: { maxRecords: 3, maxTokens: 2000 }
      },
      {
        store,
        embedder: { dimensions: 3, embed: async texts => texts.map(() => [1, 0, 0]) },
        llm
      }
    )
    expect(defaultCaller.rerankCapture).toBeUndefined()

    const sim = await retrieveContextCore(
      {
        prompt: 'How do I run proxy-server tests?',
        cwd: '/workspace/repo',
        project: '/workspace/repo',
        signals: { errors: [], commands: [] },
        settings: { ...DEFAULT_RETRIEVAL_SETTINGS, enableTopicSuppression: false },
        injectionConfig: { maxRecords: 3, maxTokens: 2000 },
        diagnostic: true,
        captureRerank: true
      },
      {
        store,
        embedder: { dimensions: 3, embed: async texts => texts.map(() => [1, 0, 0]) },
        llm
      }
    )
    expect(sim.rerankCapture).toBeUndefined()
  })

  it('captures exact pre-dispatch snapshot (cwd, transcriptProvider turns, age boundary), truncation diagnostics, and mid-body timeout servingToken', async () => {
    const HOUR_MS = 60 * 60 * 1000
    const recordTs = 2_000_000_000_000
    let nowMs = recordTs + 23 * HOUR_MS + 59 * 60 * 1000 // 23h59m -> formats as "23h" before LLM call
    const rec: DiscoveryRecord = {
      id: 'r-age',
      type: 'discovery',
      scope: 'global',
      what: 'Proxy server lives under /opt/ai-proxy',
      confidence: 'verified',
      timestamp: recordTs,
      observedAt: recordTs,
      embedding: [1, 0, 0]
    }
    const store = {
      hybridSearch: async (params: any) => (
        params.keywordWeight > 0
          ? []
          : [{ record: rec, score: 0.9, similarity: 0.9, keywordMatch: false }]
      )
    } as unknown as MemoryStore

    let seenPrompt = ''
    const truncatedLlm: LlmTransport = {
      complete: async (req) => {
        seenPrompt = req.messages[0]?.content ?? ''
        req.onResponseMeta?.({ servingToken: '6:Tom' })
        // Cross 24h boundary while waiting for LLM response
        nowMs = recordTs + 24 * HOUR_MS + 5 * 60 * 1000
        return {
          stopReason: 'max_tokens',
          servingToken: '6:Tom',
          usage: { inputTokens: 300, outputTokens: 160, cacheCreationInputTokens: 0, cacheReadInputTokens: 250 }
        }
      }
    }

    const res = await retrieveContextCore(
      {
        prompt: 'Where does the proxy server live?',
        cwd: '/home/luthriel/scratch',
        signals: { errors: [], commands: [] },
        settings: { ...DEFAULT_RETRIEVAL_SETTINGS, enableTopicSuppression: false },
        injectionConfig: { maxRecords: 3, maxTokens: 2000 },
        captureRerank: true
      },
      {
        store,
        embedder: { dimensions: 3, embed: async texts => texts.map(() => [1, 0, 0]) },
        llm: truncatedLlm,
        clock: { now: () => nowMs },
        transcriptProvider: {
          getRecentTurns: async () => [{ user: 'From transcript provider', assistant: 'Provider reply' }]
        }
      }
    )

    expect(seenPrompt).toContain('PROJECT: /home/luthriel/scratch')
    expect(seenPrompt).toContain('User: From transcript provider')
    expect(seenPrompt).toContain('[discovery | global | 23h]')
    expect(res.rerankCapture?.projectLabel).toBe('/home/luthriel/scratch')
    expect(res.rerankCapture?.turns).toEqual([{ user: 'From transcript provider', assistant: 'Provider reply' }])
    // Provenance must match the 23h snapshot sent to the LLM, not post-call 1d
    expect(res.rerankCapture?.candidates[0]?.provenance).toBe('global | 23h')
    // Truncated invalid_output retains stopReason, model, usage, and servingToken
    expect(res.rerankCapture?.rerankOutcome).toBe('invalid_output')
    expect(res.rerankCapture?.stopReason).toBe('max_tokens')
    expect(res.rerankCapture?.model).toBe('claude-haiku-5-5')
    expect(res.rerankCapture?.tokenUsage?.outputTokens).toBe(160)
    expect(res.rerankCapture?.servingToken).toBe('6:Tom')

    // Mid-body timeout after headers arrive retains servingToken via onResponseMeta
    const stallingLlm: LlmTransport = {
      complete: async (req) => {
        req.onResponseMeta?.({ servingToken: '6:Tom' })
        return await new Promise((_, reject) => {
          req.signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true })
        })
      }
    }
    const timeoutRes = await retrieveContextCore(
      {
        prompt: 'Where does the proxy server live?',
        cwd: '/home/luthriel/scratch',
        signals: { errors: [], commands: [] },
        settings: { ...DEFAULT_RETRIEVAL_SETTINGS, enableTopicSuppression: false, rerankTimeoutMs: 40 },
        injectionConfig: { maxRecords: 3, maxTokens: 2000 },
        captureRerank: true
      },
      {
        store,
        embedder: { dimensions: 3, embed: async texts => texts.map(() => [1, 0, 0]) },
        llm: stallingLlm
      }
    )
    expect(timeoutRes.telemetry?.rerankOutcome).toBe('timeout')
    expect(timeoutRes.telemetry?.servingToken).toBe('6:Tom')
    expect(timeoutRes.rerankCapture?.rerankOutcome).toBe('timeout')
    expect(timeoutRes.rerankCapture?.servingToken).toBe('6:Tom')
  })
})
