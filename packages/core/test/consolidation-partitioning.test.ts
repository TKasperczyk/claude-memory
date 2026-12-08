import { describe, expect, it } from 'vitest'
import {
  CONSOLIDATION_VERIFICATION_TOOL_NAME,
  DEFAULT_MAINTENANCE_SETTINGS,
  findCrossTypeClustersCore,
  findSimilarClustersCore,
  runConsolidationCore,
  validateSettingValue,
  type ConsolidationCluster,
  type DiscoveryRecord,
  type LlmTransport,
  type MaintenanceSettings,
  type MemoryRecord,
  type MemoryScalarPatch,
  type MemoryStore,
  type RecordType,
  type VectorSimilarQuery
} from '../src/index.js'
import {
  UnionFind,
  partitionConsolidationEdges,
  type ConsolidationEdge
} from '../src/maintenance/consolidation.js'

const DIM = 3
const NOW = 1_800_000_000_000
const THRESHOLD = 0.85
const clock = { now: () => NOW }
const embedder = { dimensions: DIM }

function rec(id: string, type: RecordType = 'discovery', extra: Partial<MemoryRecord> = {}): MemoryRecord {
  const base = { id, embedding: [1, 0, 0], scope: 'project', project: 'repo:app', ...extra }
  switch (type) {
    case 'warning':
      return { ...base, type, avoid: `avoid ${id}`, useInstead: 'x', reason: 'y', severity: 'warning' } as MemoryRecord
    case 'command':
      return { ...base, type, command: `cmd ${id}`, exitCode: 0, outcome: 'success', context: { project: 'repo:app', intent: 'i' } } as MemoryRecord
    default:
      return { ...base, type: 'discovery', what: `fact ${id}`, where: 'w', evidence: 'e', confidence: 'verified' } as MemoryRecord
  }
}

function settings(overrides: Partial<MaintenanceSettings> = {}): MaintenanceSettings {
  return {
    ...DEFAULT_MAINTENANCE_SETTINGS,
    consolidationThreshold: THRESHOLD,
    crossTypeConsolidationThreshold: THRESHOLD,
    consolidationMaxClusterSize: 3,
    consolidationSearchLimit: 10,
    ...overrides
  }
}

type Neighbors = Record<string, Array<[string, number]>>

/** Seeds are returned by query(); vectorSearchSimilar answers from a per-seed neighbor table. */
function createScanStore(seeds: MemoryRecord[], neighbors: Neighbors, extraRecords: MemoryRecord[] = []) {
  const byId = new Map([...seeds, ...extraRecords].map(r => [r.id, r]))
  const queries: VectorSimilarQuery[] = []
  const store: Pick<MemoryStore, 'query' | 'vectorSearchSimilar'> = {
    query: async ({ offset }) => (offset === 0 ? seeds : []),
    vectorSearchSimilar: async query => {
      queries.push(query)
      return (neighbors[query.excludeId ?? ''] ?? []).map(([id, similarity]) => ({ record: byId.get(id)!, similarity }))
    }
  }
  return { store, queries }
}

function memberIds(clusters: ConsolidationCluster[]): string[][] {
  return clusters.map(cluster => cluster.members.map(member => member.record.id))
}

describe('UnionFind bounded union', () => {
  it('tracks component sizes and refuses unions that would exceed the cap', () => {
    const uf = new UnionFind()
    expect(uf.union('a', 'b', 3)).toBe(true)
    expect(uf.union('b', 'c', 3)).toBe(true)
    expect(uf.size('a')).toBe(3)
    expect(uf.union('c', 'd', 3)).toBe(false)
    expect(uf.size('d')).toBe(1)
    expect(uf.union('a', 'c', 3)).toBe(true)
    expect(uf.union('d', 'e')).toBe(true)
    expect(uf.size('e')).toBe(2)
  })
})

describe('consolidationMaxClusterSize setting', () => {
  it('rejects caps below 2, which would strand every edge and rescan forever', () => {
    expect(validateSettingValue('consolidationMaxClusterSize', 1).ok).toBe(false)
    expect(validateSettingValue('consolidationMaxClusterSize', 2)).toEqual({ ok: true, normalized: 2 })
  })
})

describe('partitionConsolidationEdges', () => {
  const records = new Map(['h', 'a', 'b', 'c', 'd', 'e', 'f'].map(id => [id, rec(id)]))

  it('keeps the strongest edges of a hub instead of one oversized transitive component', () => {
    const edges: ConsolidationEdge[] = [
      { a: 'a', b: 'h', similarity: 0.99 },
      { a: 'b', b: 'h', similarity: 0.97 },
      { a: 'c', b: 'h', similarity: 0.95 },
      { a: 'd', b: 'h', similarity: 0.93 },
      { a: 'd', b: 'e', similarity: 0.9 }
    ]
    const clusters = partitionConsolidationEdges(edges, records, 3)
    expect(memberIds(clusters)).toEqual([['a', 'h', 'b'], ['d', 'e']])
    expect(clusters[0].seedId).toBe('a')
    expect(clusters[0].members.map(m => m.similarity)).toEqual([0.99, 0.99, 0.97])
  })

  it('splits a transitive chain into cap-sized clusters greedily by similarity', () => {
    const chain: ConsolidationEdge[] = [
      { a: 'a', b: 'b', similarity: 0.95 },
      { a: 'b', b: 'c', similarity: 0.94 },
      { a: 'c', b: 'd', similarity: 0.96 },
      { a: 'd', b: 'e', similarity: 0.92 }
    ]
    expect(memberIds(partitionConsolidationEdges(chain, records, 2))).toEqual([['c', 'd'], ['a', 'b']])
  })

  it('is deterministic regardless of edge input order and breaks ties by IDs', () => {
    const edges: ConsolidationEdge[] = [
      { a: 'a', b: 'b', similarity: 0.9 },
      { a: 'a', b: 'c', similarity: 0.9 },
      { a: 'b', b: 'c', similarity: 0.9 },
      { a: 'd', b: 'e', similarity: 0.9 },
      { a: 'e', b: 'f', similarity: 0.9 }
    ]
    const expected = memberIds(partitionConsolidationEdges(edges, records, 2))
    expect(expected).toEqual([['a', 'b'], ['d', 'e']])
    for (const shuffled of [[...edges].reverse(), [edges[3], edges[1], edges[4], edges[0], edges[2]]]) {
      expect(memberIds(partitionConsolidationEdges(shuffled, records, 2))).toEqual(expected)
    }
  })
})

describe('findSimilarClustersCore edge scan', () => {
  it('keeps the max similarity per undirected edge and respects the cluster cap', async () => {
    const seeds = ['a', 'b', 'c', 'd'].map(id => rec(id))
    const { store, queries } = createScanStore(seeds, {
      a: [['b', 0.9], ['c', 0.88], ['d', 0.86]],
      b: [['a', 0.93]],
      c: [['d', 0.87]]
    })
    const clusters = await findSimilarClustersCore(store, settings(), { embedder, clock, similarityThreshold: THRESHOLD })
    expect(memberIds(clusters)).toEqual([['a', 'b', 'c']])
    expect(clusters[0].members.map(m => m.similarity)).toEqual([0.93, 0.93, 0.88])
    expect(queries.every(q => q.type === 'discovery' && q.similarityThreshold === THRESHOLD)).toBe(true)
  })

  it('reports only seeds without any qualifying edge as checked singletons', async () => {
    const seeds = ['a', 'b', 'c', 'd', 'e', 'f'].map(id => rec(id))
    const deprecated = rec('z', 'discovery', { deprecated: true })
    const { store } = createScanStore(
      seeds,
      {
        // b's own search is empty (asymmetric top-k) but it is a's neighbor.
        a: [['b', 0.95], ['c', 0.9]],
        // c only ever links to a, whose 2-cap cluster is full: c is stranded, not checked.
        c: [['a', 0.9]],
        // d's only match is below threshold, e's only match is deprecated: both are true singletons.
        d: [['f', 0.5]],
        e: [['z', 0.99]]
      },
      [deprecated]
    )
    let singletons: MemoryRecord[] = []
    const clusters = await findSimilarClustersCore(store, settings({ consolidationMaxClusterSize: 2 }), {
      embedder,
      clock,
      similarityThreshold: THRESHOLD,
      onScannedSingletons: found => { singletons = found }
    })
    expect(memberIds(clusters)).toEqual([['a', 'b']])
    expect(singletons.map(s => s.id)).toEqual(['d', 'e', 'f'])
  })

  it('skips recently checked seeds and seeds without a valid embedding', async () => {
    const seeds = [
      rec('fresh', 'discovery', { lastConsolidationCheck: NOW - 1000 }),
      rec('noembed', 'discovery', { embedding: [1, 0] }),
      rec('due')
    ]
    const { store, queries } = createScanStore(seeds, {})
    let singletons: MemoryRecord[] = []
    await findSimilarClustersCore(store, settings(), {
      embedder,
      clock,
      onScannedSingletons: found => { singletons = found }
    })
    expect(queries.map(q => q.excludeId)).toEqual(['due'])
    expect(singletons.map(s => s.id)).toEqual(['due'])
  })
})

describe('findCrossTypeClustersCore edge scan', () => {
  it('ignores same-type matches and builds capped multi-type clusters', async () => {
    const seeds = [rec('d1'), rec('w1', 'warning'), rec('c1', 'command'), rec('d2')]
    const { store, queries } = createScanStore(seeds, {
      d1: [['d2', 0.99], ['w1', 0.95], ['c1', 0.9]],
      w1: [['c1', 0.92]]
    })
    let singletons: MemoryRecord[] = []
    const clusters = await findCrossTypeClustersCore(store, settings({ consolidationMaxClusterSize: 2 }), {
      embedder,
      clock,
      similarityThreshold: THRESHOLD,
      onScannedSingletons: found => { singletons = found }
    })
    expect(memberIds(clusters)).toEqual([['d1', 'w1']])
    for (const cluster of clusters) {
      expect(new Set(cluster.map(r => r.type)).size).toBeGreaterThan(1)
    }
    expect(queries[0]).toMatchObject({ excludeType: 'discovery', crossType: true })
    expect(singletons.map(s => s.id)).toEqual(['d2'])
  })
})

describe('runConsolidationCore check stamping after synthesis', () => {
  function createRunnerStore(records: MemoryRecord[], synthesisApplies = true) {
    const byId = new Map(records.map(r => [r.id, { ...r }]))
    const checkStamps: string[][] = []
    const updates: Array<{ id: string; updates: Partial<MemoryRecord> }> = []
    const store = {
      query: async ({ offset }: { offset: number }) => (offset === 0 ? records : []),
      vectorSearchSimilar: async (query: VectorSimilarQuery) =>
        query.excludeId === 'keeper' ? [{ record: byId.get('dup')!, similarity: 0.95 }] : [],
      getById: async (id: string) => byId.get(id) ?? null,
      update: async (id: string, patch: Partial<MemoryRecord>) => {
        updates.push({ id, updates: patch })
        return 'what' in patch ? synthesisApplies : true
      },
      patchMany: async (ids: string[], patch: MemoryScalarPatch) => {
        if (patch.lastConsolidationCheck !== undefined) checkStamps.push([...ids])
        return ids.length
      },
      incrementCounters: async () => 1
    }
    return { store: store as unknown as MemoryStore, checkStamps, updates }
  }

  const verifyLlm: LlmTransport = {
    complete: async () => ({
      toolUse: {
        name: CONSOLIDATION_VERIFICATION_TOOL_NAME,
        input: {
          mergeGroups: [{
            keptId: 'keeper',
            mergedIds: ['dup'],
            reason: 'duplicates',
            synthesizedFields: { what: 'Synthesized fact' }
          }],
          reason: 'duplicates'
        }
      },
      usage: { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
    })
  }
  const runnerSettings = settings({ enableConsolidationLlmVerification: true })
  const keeper: DiscoveryRecord = rec('keeper') as DiscoveryRecord
  const records = [keeper, rec('dup'), rec('lonely')]

  it('leaves a synthesized keeper unchecked while stamping deprecated members and singletons', async () => {
    const { store, checkStamps, updates } = createRunnerStore(records)
    const result = await runConsolidationCore(false, runnerSettings, {
      store, embedder, llm: verifyLlm, model: 'm', maxTokens: 1000, clock
    })
    expect(result.summary).toMatchObject({ merged: 1, deprecated: 1, errors: 0 })
    expect(updates).toContainEqual({ id: 'keeper', updates: { what: 'Synthesized fact' } })
    expect(checkStamps).toEqual([['dup'], ['lonely']])
  })

  it('stamps the keeper normally when synthesis did not apply', async () => {
    const { store, checkStamps } = createRunnerStore(records, false)
    await runConsolidationCore(false, runnerSettings, {
      store, embedder, llm: verifyLlm, model: 'm', maxTokens: 1000, clock
    })
    expect(checkStamps).toEqual([['dup', 'keeper'], ['lonely']])
  })
})
