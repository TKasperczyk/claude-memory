import { describe, expect, it } from 'vitest'
import {
  DEFAULT_RETRIEVAL_SETTINGS,
  applyMMR,
  applyRecentlyInjectedSuppression,
  buildContext,
  computeSmoothedUtility,
  computeUnifiedScore,
  cosineSimilarity,
  expandViaRelationsCore,
  extractFallbackKeywords,
  normalizeKeywordQueries,
  buildKeywordQueries,
  retrieveContextCore,
  type DiscoveryRecord,
  type EmbeddingClient,
  type HybridSearchResult,
  type LlmTransport,
  type MemoryStore,
  type RetrievalSettings
} from '../src/index.js'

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

describe('retrieval scoring, MMR, suppression, relation expansion & context', () => {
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

  it('expands relations across hops respecting decay and max expansions', async () => {
    const root = makeDiscovery('root', 'Root fact', [1, 0], {
      relations: [{ targetId: 'child', kind: 'relates_to', weight: 0.8, updatedAt: '2026-01-01T00:00:00Z' }]
    })
    const child = makeDiscovery('child', 'Related fact', [0, 1])

    const store = {
      getByIds: async (ids: string[]) => (ids.includes('child') ? [child] : [])
    } as unknown as MemoryStore

    const expanded = await expandViaRelationsCore(
      [{ record: root, score: 1.0, similarity: 0.9, keywordMatch: false }],
      store,
      { maxRelationHops: 1, maxRelationExpansions: 3, relationHopDecay: 0.5, enableEntityEdges: true },
      { project: '/workspace/repo' }
    )
    expect(expanded.map(r => r.record.id)).toEqual(['root', 'child'])
    expect(expanded[1].score).toBeCloseTo(0.4, 5)
    expect(expanded[1].via?.parentId).toBe('root')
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
      enablePostRetrievalRerank: true,
      enableRelationExpansion: false,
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
      enablePostRetrievalRerank: true,
      enableRelationExpansion: false,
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
      enablePostRetrievalRerank: true,
      enableRelationExpansion: false,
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
      enablePostRetrievalRerank: true,
      enableRelationExpansion: false,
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
      enablePostRetrievalRerank: true,
      enableRelationExpansion: false,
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

  it('blocks project-scoped targets and env -> project -> global multi-hop leaks when onlySharedScopes is true', async () => {
    const envSeed = makeDiscovery('env-seed', 'Shared environment fact', [1, 0], {
      scope: 'environment',
      project: '',
      relations: [
        { targetId: 'proj-secret', kind: 'relates_to', weight: 0.95, updatedAt: '2026-01-01T00:00:00Z' },
        { targetId: 'global-direct', kind: 'relates_to', weight: 0.9, updatedAt: '2026-01-01T00:00:00Z' },
        { targetId: 'env-direct', kind: 'relates_to', weight: 0.85, updatedAt: '2026-01-01T00:00:00Z' }
      ]
    })
    const projSecret = makeDiscovery('proj-secret', 'SECRET_PROJECT_FACT', [0, 1], {
      scope: 'project',
      project: 'repo:secret-app',
      relations: [
        { targetId: 'global-via-proj', kind: 'relates_to', weight: 0.99, updatedAt: '2026-01-01T00:00:00Z' }
      ]
    })
    const globalDirect = makeDiscovery('global-direct', 'Direct global fact', [0, 1], {
      scope: 'global',
      project: ''
    })
    const envDirect = makeDiscovery('env-direct', 'Direct environment fact', [0, 1], {
      scope: 'environment',
      project: ''
    })
    const globalViaProj = makeDiscovery('global-via-proj', 'Global reachable only through project', [0, 1], {
      scope: 'global',
      project: ''
    })

    const allById = new Map<string, DiscoveryRecord>([
      [envSeed.id, envSeed],
      [projSecret.id, projSecret],
      [globalDirect.id, globalDirect],
      [envDirect.id, envDirect],
      [globalViaProj.id, globalViaProj]
    ])

    const store = {
      hybridSearch: async (params: { keywordWeight: number }) =>
        params.keywordWeight > 0
          ? []
          : [{ record: envSeed, score: 0.95, similarity: 0.95, keywordMatch: false }],
      getByIds: async (ids: string[]) =>
        ids.map(id => allById.get(id)).filter((r): r is DiscoveryRecord => Boolean(r)),
      iterate: async function* () {}
    } as unknown as MemoryStore

    // Direct expandViaRelationsCore check (2 hops so env -> project -> global would leak without filtering)
    const expanded = await expandViaRelationsCore(
      [{ record: envSeed, score: 0.95, similarity: 0.95, keywordMatch: false }],
      store,
      { maxRelationHops: 2, maxRelationExpansions: 10, relationHopDecay: 0.8, enableEntityEdges: true },
      { project: undefined, onlySharedScopes: true }
    )
    expect(expanded.map(r => r.record.id)).toEqual(['env-seed', 'global-direct', 'env-direct'])

    // End-to-end legacy retrieveContextCore with onlySharedScopes: true, project: undefined
    const embedder: EmbeddingClient = {
      dimensions: 2,
      embed: async texts => texts.map(() => [1, 0])
    }
    const settings: RetrievalSettings = {
      ...DEFAULT_RETRIEVAL_SETTINGS,
      enablePostRetrievalRerank: false,
      enableRelationExpansion: true,
      enableTopicSuppression: false,
      maxRelationHops: 2,
      maxRelationExpansions: 10,
      relationHopDecay: 0.8
    }

    const res = await retrieveContextCore(
      {
        prompt: 'Check environment tooling configuration in /var/tmp/work',
        cwd: '/var/tmp/work',
        project: undefined,
        onlySharedScopes: true,
        signals: { errors: [], commands: [] },
        settings,
        injectionConfig: { maxRecords: 10, maxTokens: 4000 }
      },
      { store, embedder, clock: { now: () => 1_700_000_060_000 } }
    )

    const injectedIds = res.injectedRecords.map(r => r.id)
    expect(injectedIds).toContain('env-seed')
    expect(injectedIds).toContain('global-direct')
    expect(injectedIds).toContain('env-direct')
    expect(injectedIds).not.toContain('proj-secret')
    expect(injectedIds).not.toContain('global-via-proj')
    expect(res.context).not.toContain('SECRET_PROJECT_FACT')
  })

  it('guards applyMMR, extractFallbackKeywords, normalizeKeywordQueries, and buildKeywordQueries against NaN and <= 0 bounds', () => {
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
      expect(normalizeKeywordQueries(['alpha', 'beta', 'gamma'], 'fallback', { maxKeywordQueries: badMax })).toEqual([])
    }
    expect(extractFallbackKeywords('alpha beta gamma').length).toBeGreaterThan(0)

    expect(
      buildKeywordQueries(
        { errors: ['ENOENT'], commands: ['bun test'] },
        'fallback query',
        { maxKeywordErrors: -1, maxKeywordCommands: Number.NaN, maxKeywordQueries: 3, enableEntityKeywords: false }
      )
    ).toEqual(['fallback', 'query'])

    for (const badMax of [-1, 0, Number.NaN, Number.POSITIVE_INFINITY, 0.5]) {
      for (const enableEntityKeywords of [false, true]) {
        expect(
          buildKeywordQueries(
            { errors: ['ENOENT', 'EACCES'], commands: ['bun test'] },
            'debug failing foo_bar in src/retrieval.ts',
            {
              maxKeywordErrors: 2,
              maxKeywordCommands: 2,
              maxKeywordQueries: badMax,
              enableEntityKeywords
            }
          )
        ).toEqual([])
      }
    }

    const boundedWithEntity = buildKeywordQueries(
      { errors: ['ENOENT', 'EACCES'], commands: ['bun test'] },
      'debug failing foo_bar in src/retrieval.ts',
      {
        maxKeywordErrors: 2,
        maxKeywordCommands: 2,
        maxKeywordQueries: 2,
        enableEntityKeywords: true
      }
    )
    expect(boundedWithEntity.slice(0, 2)).toEqual(['ENOENT', 'EACCES'])
    expect(boundedWithEntity).toContain('src/retrieval.ts')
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
      enablePostRetrievalRerank: true,
      stage1MinSimilarity: 0.45,
      enableRelationExpansion: false,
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
})
