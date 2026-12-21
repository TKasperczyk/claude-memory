import { describe, expect, it } from 'vitest'
import {
  CONSOLIDATION_VERIFICATION_TOOL_NAME,
  DEFAULT_MAINTENANCE_SETTINGS,
  aggregateResults,
  findCrossTypeClustersCore,
  findSimilarClustersCore,
  findWarningCandidatesCore,
  runConsolidationCore,
  runCrossTypeConsolidationCore,
  validateSettingValue,
  type CommandRecord,
  type ConsolidationCluster,
  type DiscoveryRecord,
  type ErrorRecord,
  type LlmTransport,
  type MaintenanceSettings,
  type MemoryRecord,
  type MemoryScalarPatch,
  type MemoryStore,
  type ProcedureRecord,
  type RecordType,
  type VectorSimilarQuery
} from '../src/index.js'
import { normalizeSynthesizedFields } from '../src/maintenance/runners/consolidation-runners.js'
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
    const ops: string[] = []
    const store = {
      query: async ({ offset }: { offset: number }) => (offset === 0 ? records : []),
      vectorSearchSimilar: async (query: VectorSimilarQuery) =>
        query.excludeId === 'keeper' ? [{ record: byId.get('dup')!, similarity: 0.95 }] : [],
      getById: async (id: string) => byId.get(id) ?? null,
      update: async (id: string, patch: Partial<MemoryRecord>) => {
        updates.push({ id, updates: patch })
        if ('what' in patch || 'steps' in patch) ops.push(`synth:${id}`)
        if (patch.deprecated === true) ops.push(`dep:${id}`)
        return 'what' in patch ? synthesisApplies : true
      },
      patchMany: async (ids: string[], patch: MemoryScalarPatch) => {
        if (patch.lastConsolidationCheck !== undefined) checkStamps.push([...ids])
        if (patch.deprecated === true) ops.push(`dep:${ids.join(',')}`)
        return ids.length
      },
      incrementCounters: async () => 1
    }
    return { store: store as unknown as MemoryStore, checkStamps, updates, ops }
  }

  const synthesizedDiscovery = { what: 'Synthesized fact', evidence: 'Both independent observations', confidence: 'verified' }
  const verificationWithSynthesis = (synthesizedFields: Record<string, string>): LlmTransport => ({
    complete: async () => ({
      toolUse: {
        name: CONSOLIDATION_VERIFICATION_TOOL_NAME,
        input: {
          mergeGroups: [{
            keptId: 'keeper',
            mergedIds: ['dup'],
            reason: 'duplicates',
            synthesizedFields
          }],
          reason: 'duplicates'
        }
      },
      usage: { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
    })
  })
  const verifyLlm = verificationWithSynthesis(synthesizedDiscovery)
  const runnerSettings = settings({ enableConsolidationLlmVerification: true })
  const keeper: DiscoveryRecord = rec('keeper') as DiscoveryRecord
  const records = [keeper, rec('dup'), rec('lonely')]

  it('leaves a synthesized keeper unchecked while stamping deprecated members and singletons', async () => {
    const { store, checkStamps, updates, ops } = createRunnerStore(records)
    const result = await runConsolidationCore(false, runnerSettings, {
      store, embedder, llm: verifyLlm, model: 'm', maxTokens: 1000, clock
    })
    expect(result.summary).toMatchObject({ merged: 1, deprecated: 1, errors: 0 })
    expect(updates).toContainEqual({ id: 'keeper', updates: synthesizedDiscovery })
    const synthIdx = ops.indexOf('synth:keeper')
    const depIdx = ops.indexOf('dep:dup')
    expect(synthIdx).toBeGreaterThanOrEqual(0)
    expect(depIdx).toBeGreaterThan(synthIdx)
    expect(checkStamps).toEqual([['dup'], ['lonely']])
  })

  it.each([
    { what: synthesizedDiscovery.what },
    { what: synthesizedDiscovery.what, evidence: synthesizedDiscovery.evidence },
    { confidence: synthesizedDiscovery.confidence, evidence: keeper.evidence! }
  ])('keeps both sources when discovery synthesis would leave stale or incomplete evidence (%j)', async fields => {
    for (const dryRun of [false, true]) {
      const { store, checkStamps, ops } = createRunnerStore([{ ...keeper, confidence: 'inferred' }, ...records.slice(1)])
      const result = await runConsolidationCore(dryRun, runnerSettings, {
        store, embedder, llm: verificationWithSynthesis(fields as Record<string, string>), model: 'm', maxTokens: 1000, clock
      })
      expect(result.summary).toMatchObject({ merged: 0, deprecated: 0, errors: 1 })
      expect(ops).toEqual([])
      expect(checkStamps.flat()).not.toContain('dup')
    }
  })

  it('stamps both keeper and duplicate normally when no synthesis is requested (pure duplicate)', async () => {
    const { store, checkStamps, ops } = createRunnerStore(records)
    const pureDupLlm: LlmTransport = {
      complete: async () => ({
        toolUse: {
          name: CONSOLIDATION_VERIFICATION_TOOL_NAME,
          input: {
            mergeGroups: [{ keptId: 'keeper', mergedIds: ['dup'], reason: 'exact duplicate' }],
            reason: 'exact duplicate'
          }
        },
        usage: { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
      })
    }
    const result = await runConsolidationCore(false, runnerSettings, {
      store, embedder, llm: pureDupLlm, model: 'm', maxTokens: 1000, clock
    })
    expect(result.summary).toMatchObject({ merged: 1, deprecated: 1, errors: 0 })
    expect(ops).toContain('dep:dup')
    expect(checkStamps).toEqual([['dup', 'keeper'], ['lonely']])
  })

  it('aborts deprecation and leaves records unchecked when requested synthesis fails or yields no valid keeper fields', async () => {
    const { store, checkStamps, ops } = createRunnerStore(records, false)
    const result = await runConsolidationCore(false, runnerSettings, {
      store, embedder, llm: verifyLlm, model: 'm', maxTokens: 1000, clock
    })
    expect(result.summary).toMatchObject({ merged: 0, deprecated: 0, errors: 1 })
    expect(ops).not.toContain('dep:dup')
    expect(checkStamps).toEqual([['lonely']])

    // Procedure keeper with invalid context-only synthesis must also refuse to deprecate source
    const procKeeper: ProcedureRecord = {
      id: 'keeper',
      type: 'procedure',
      name: 'Launch ComfyUI',
      steps: ['Run run.sh'],
      context: { project: 'repo:comfy' },
      scope: 'project',
      project: 'repo:comfy',
      timestamp: 1000,
      embedding: [1, 0, 0]
    }
    const procDup: ProcedureRecord = {
      id: 'dup',
      type: 'procedure',
      name: 'Launch ComfyUI alt',
      steps: ['Stop Docker first because it lacks workflows', 'Run run.sh'],
      context: { project: 'repo:comfy' },
      scope: 'project',
      project: 'repo:comfy',
      timestamp: 900,
      embedding: [1, 0, 0]
    }
    const invalidContextLlm: LlmTransport = {
      complete: async () => ({
        toolUse: {
          name: CONSOLIDATION_VERIFICATION_TOOL_NAME,
          input: {
            mergeGroups: [{
              keptId: 'keeper',
              mergedIds: ['dup'],
              reason: 'fold rationale into context',
              synthesizedFields: { context: 'Docker lacks user workflows' }
            }],
            reason: 'duplicate'
          }
        },
        usage: { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
      })
    }
    const procStore = createRunnerStore([procKeeper, procDup])
    const procRes = await runConsolidationCore(false, runnerSettings, {
      store: procStore.store, embedder, llm: invalidContextLlm, model: 'm', maxTokens: 1000, clock
    })
    expect(procRes.summary).toMatchObject({ merged: 0, deprecated: 0, errors: 1 })
    expect(procStore.updates).toEqual([])
    expect(procStore.ops).not.toContain('dep:dup')

    // Partial invalid synthesis (valid steps + dropped context string) must also abort deprecation in live and dryRun
    const partialInvalidLlm: LlmTransport = {
      complete: async () => ({
        toolUse: {
          name: CONSOLIDATION_VERIFICATION_TOOL_NAME,
          input: {
            mergeGroups: [{
              keptId: 'keeper',
              mergedIds: ['dup'],
              reason: 'keep steps and fold rationale into context',
              synthesizedFields: {
                steps: ['Run run.sh'],
                context: 'Docker lacks user workflows'
              }
            }],
            reason: 'duplicate'
          }
        },
        usage: { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
      })
    }
    const partialLiveStore = createRunnerStore([procKeeper, procDup])
    const partialLiveRes = await runConsolidationCore(false, runnerSettings, {
      store: partialLiveStore.store, embedder, llm: partialInvalidLlm, model: 'm', maxTokens: 1000, clock
    })
    expect(partialLiveRes.summary).toMatchObject({ merged: 0, deprecated: 0, errors: 1 })
    expect(partialLiveStore.updates).toEqual([])
    expect(partialLiveStore.ops).not.toContain('dep:dup')

    const partialDryStore = createRunnerStore([procKeeper, procDup])
    const partialDryRes = await runConsolidationCore(true, runnerSettings, {
      store: partialDryStore.store, embedder, llm: partialInvalidLlm, model: 'm', maxTokens: 1000, clock
    })
    expect(partialDryRes.summary).toMatchObject({ merged: 0, deprecated: 0, errors: 1 })
    expect(partialDryRes.actions.filter(a => a.type === 'merge')).toEqual([])

    // Empty serialized list ("[]") must not silently wipe existing prerequisites
    const emptyListLlm: LlmTransport = {
      complete: async () => ({
        toolUse: {
          name: CONSOLIDATION_VERIFICATION_TOOL_NAME,
          input: {
            mergeGroups: [{
              keptId: 'keeper',
              mergedIds: ['dup'],
              reason: 'clear prerequisites',
              synthesizedFields: { prerequisites: '[]' }
            }],
            reason: 'duplicate'
          }
        },
        usage: { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
      })
    }
    const emptyListStore = createRunnerStore([{ ...procKeeper, prerequisites: ['venv active'] }, procDup])
    const emptyListRes = await runConsolidationCore(false, runnerSettings, {
      store: emptyListStore.store, embedder, llm: emptyListLlm, model: 'm', maxTokens: 1000, clock
    })
    expect(emptyListRes.summary).toMatchObject({ merged: 0, deprecated: 0, errors: 1 })
    expect(emptyListStore.updates).toEqual([])
    expect(emptyListStore.ops).not.toContain('dep:dup')
  })

  it('supports string[] steps and prerequisites during procedure synthesis', async () => {
    const procKeeper: ProcedureRecord = {
      id: 'keeper',
      type: 'procedure',
      name: 'Run Cortex tests',
      steps: ['Run pytest'],
      context: { project: 'repo:cortex' },
      scope: 'project',
      project: 'repo:cortex',
      timestamp: 1000,
      embedding: [1, 0, 0]
    }
    expect(
      normalizeSynthesizedFields(procKeeper, {
        steps: ['Run CORTEX_TEST_ALLOW_NO_DB=1 pytest -o addopts=""', 'Run ruff check'],
        prerequisites: ['Use main checkout venv']
      })
    ).toEqual({
      steps: ['Run CORTEX_TEST_ALLOW_NO_DB=1 pytest -o addopts=""', 'Run ruff check'],
      prerequisites: ['Use main checkout venv']
    })

    // Duplicate is newer (9000) than keeper (1000): synthesis must preserve the keeper's own
    // createdAt/observedAt (1000) rather than advancing the keeper's apparent evidence age.
    const procDup: ProcedureRecord = { ...procKeeper, id: 'dup', timestamp: 9000, observedAt: 9000 }
    const arrayStepsLlm: LlmTransport = {
      complete: async () => ({
        toolUse: {
          name: CONSOLIDATION_VERIFICATION_TOOL_NAME,
          input: {
            mergeGroups: [{
              keptId: 'keeper',
              mergedIds: ['dup'],
              reason: 'merge unit suite flag',
              synthesizedFields: {
                steps: ['Run CORTEX_TEST_ALLOW_NO_DB=1 pytest -o addopts=""', 'Run ruff check']
              }
            }],
            reason: 'merge'
          }
        },
        usage: { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
      })
    }
    const procStore = createRunnerStore([procKeeper, procDup])
    const res = await runConsolidationCore(false, runnerSettings, {
      store: procStore.store, embedder, llm: arrayStepsLlm, model: 'm', maxTokens: 1000, clock
    })
    expect(res.summary).toMatchObject({ merged: 1, deprecated: 1, errors: 0 })
    expect(procStore.updates).toContainEqual({
      id: 'keeper',
      updates: {
        steps: ['Run CORTEX_TEST_ALLOW_NO_DB=1 pytest -o addopts=""', 'Run ruff check'],
        createdAt: 1000,
        observedAt: 1000
      }
    })
  })
})

describe('findWarningCandidatesCore single-record resolution guard', () => {
  it('skips single resolved active errors while keeping unresolved commands and multi-record clusters', async () => {
    const resolvedSolo: ErrorRecord = {
      id: 'err-solo',
      type: 'error',
      errorText: 'DbnValidationError',
      errorType: 'runtime',
      resolution: 'Pin databento version',
      context: { project: 'repo:quant' },
      failureCount: 3,
      scope: 'project',
      project: 'repo:quant',
      timestamp: 1000,
      embedding: [1, 0, 0]
    }
    const unresolvedCmd: CommandRecord = {
      id: 'cmd-solo',
      type: 'command',
      command: 'rm -rf dist/cache',
      exitCode: 1,
      outcome: 'failure',
      context: { project: 'repo:app', cwd: '/app', intent: 'clean' },
      failureCount: 3,
      scope: 'project',
      project: 'repo:app',
      timestamp: 1000,
      embedding: [0, 1, 0]
    }
    const pairA: ErrorRecord = {
      id: 'err-pair-a',
      type: 'error',
      errorText: 'Read-only sqlite fail A',
      errorType: 'runtime',
      resolution: 'Copy file locally',
      context: { project: 'repo:varde' },
      failureCount: 2,
      scope: 'project',
      project: 'repo:varde',
      timestamp: 1000,
      embedding: [0.7, 0.7, 0]
    }
    const pairB: ErrorRecord = {
      id: 'err-pair-b',
      type: 'error',
      errorText: 'Read-only sqlite fail B',
      errorType: 'runtime',
      resolution: 'Avoid GROUP BY on ro URI',
      context: { project: 'repo:varde' },
      failureCount: 2,
      scope: 'project',
      project: 'repo:varde',
      timestamp: 1001,
      embedding: [0.7, 0.7, 0]
    }
    const all = [resolvedSolo, unresolvedCmd, pairA, pairB]
    const store = {
      query: async ({ offset }: { offset: number }) => (offset === 0 ? all : []),
      vectorSearchSimilar: async (q: VectorSimilarQuery) =>
        q.excludeId === 'err-pair-a' ? [{ record: pairB, similarity: 0.9 }] : []
    } as unknown as MemoryStore

    const candidates = await findWarningCandidatesCore(store, settings(), { embedder, clock })
    const candidateIds = candidates.map(c => c.records.map(r => r.id))
    expect(candidateIds).toEqual([
      ['err-pair-a', 'err-pair-b'],
      ['cmd-solo']
    ])

    // Asymmetric neighbor order: pairA skipped as resolved singleton must NOT be marked processed,
    // so pairB can still pull pairA into a multi-record cluster later in the pass.
    const asymmetricStore = {
      query: async ({ offset }: { offset: number }) => (offset === 0 ? [pairA, pairB] : []),
      vectorSearchSimilar: async (q: VectorSimilarQuery) =>
        q.excludeId === 'err-pair-b' ? [{ record: pairA, similarity: 0.9 }] : []
    } as unknown as MemoryStore
    const asymmetricCandidates = await findWarningCandidatesCore(asymmetricStore, settings(), { embedder, clock })
    expect(asymmetricCandidates.map(c => c.records.map(r => r.id))).toEqual([
      ['err-pair-b', 'err-pair-a']
    ])
  })
})

describe('consolidation scope/project preservation and summary deprecation accounting', () => {
  it('blocks cross-scope and cross-project clustering in both same-type and cross-type consolidation', async () => {
    const envPython = rec('env-py', 'discovery', { scope: 'environment', project: '' })
    const saccadeErr: ErrorRecord = {
      id: 'sac-err',
      type: 'error',
      errorText: 'ModuleNotFoundError: numpy',
      errorType: 'ImportError',
      resolution: 'Use /usr/bin/python3',
      context: { project: 'repo:saccade' },
      scope: 'project',
      project: 'repo:saccade',
      embedding: [1, 0, 0]
    }
    const envVarde = rec('env-varde', 'discovery', { scope: 'environment', project: '' })
    const projVarde = rec('proj-varde', 'discovery', { scope: 'project', project: 'repo:varde' })
    const arcRec = rec('arc-rec', 'discovery', { scope: 'project', project: 'repo:jarvis-arc' })
    const rescueRec = rec('rescue-rec', 'discovery', { scope: 'project', project: 'repo:jarvis-rescue' })
    const proxyDisc = rec('proxy-disc', 'discovery', { scope: 'project', project: 'repo:ai-proxy' })
    const memWarn = rec('mem-warn', 'warning', { scope: 'project', project: 'repo:claude-memory' })
    const globalRec = rec('glob-rec', 'discovery', { scope: 'global', project: '' })
    // Legitimate same-scope, same-project pair that MUST still cluster
    const proxyDisc2 = rec('proxy-disc-2', 'discovery', { scope: 'project', project: 'repo:ai-proxy' })

    const seeds = [envPython, saccadeErr, envVarde, projVarde, arcRec, rescueRec, proxyDisc, proxyDisc2, memWarn, globalRec]
    const neighbors: Neighbors = {
      'env-py': [['sac-err', 0.95], ['glob-rec', 0.92]],
      'sac-err': [['env-py', 0.95]],
      'env-varde': [['proj-varde', 0.93]],
      'proj-varde': [['env-varde', 0.93]],
      'arc-rec': [['rescue-rec', 0.94]],
      'rescue-rec': [['arc-rec', 0.94]],
      'proxy-disc': [['mem-warn', 0.92], ['proxy-disc-2', 0.91]],
      'proxy-disc-2': [['proxy-disc', 0.91]],
      'mem-warn': [['proxy-disc', 0.92]]
    }

    const sameScan = createScanStore(seeds, neighbors)
    const sameClusters = await findSimilarClustersCore(sameScan.store, settings(), { embedder, clock })
    expect(memberIds(sameClusters)).toEqual([['proxy-disc', 'proxy-disc-2']])
    // Verify scope-restricted queries are passed down to vectorSearchSimilar
    const arcQuery = sameScan.queries.find(q => q.excludeId === 'arc-rec')
    expect(arcQuery).toMatchObject({ scope: 'project', project: 'repo:jarvis-arc', includeGlobal: false, includeSharedScopes: false })
    const envQuery = sameScan.queries.find(q => q.excludeId === 'env-py')
    expect(envQuery).toMatchObject({ scope: 'environment', includeSharedScopes: true })
    expect(envQuery?.project).toBeUndefined()
    const globQuery = sameScan.queries.find(q => q.excludeId === 'glob-rec')
    expect(globQuery).toMatchObject({ scope: 'global', includeSharedScopes: true })

    const crossScan = createScanStore(seeds, neighbors)
    const crossClusters = await findCrossTypeClustersCore(crossScan.store, settings(), { embedder, clock })
    expect(crossClusters).toEqual([])
  })

  it('rejects mixed-element arrays, stringified malformed arrays, and context.project synthesis without deprecating merged sources', async () => {
    const procKeeper: ProcedureRecord = {
      id: 'keeper',
      type: 'procedure',
      name: 'Run build',
      steps: ['Step 1'],
      context: { project: 'repo:app' },
      scope: 'project',
      project: 'repo:app',
      timestamp: 1000,
      embedding: [1, 0, 0]
    }
    const procDup: ProcedureRecord = { ...procKeeper, id: 'dup', timestamp: 900 }
    const makeSynthLlm = (synthesizedFields: Record<string, unknown>): LlmTransport => ({
      complete: async () => ({
        toolUse: {
          name: CONSOLIDATION_VERIFICATION_TOOL_NAME,
          input: {
            mergeGroups: [{
              keptId: 'keeper',
              mergedIds: ['dup'],
              reason: 'merge',
              synthesizedFields
            }],
            reason: 'duplicate'
          }
        },
        usage: { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
      })
    })
    const makeStore = (records: MemoryRecord[]) => {
      const updates: Array<{ id: string; updates: Partial<MemoryRecord> }> = []
      const ops: string[] = []
      const byId = new Map(records.map(r => [r.id, r]))
      const store = {
        query: async ({ offset }: { offset: number }) => (offset === 0 ? records : []),
        vectorSearchSimilar: async (q: VectorSimilarQuery) =>
          q.excludeId === 'keeper' ? [{ record: records[1]!, similarity: 0.95 }] : [],
        getById: async (id: string) => byId.get(id) ?? null,
        update: async (id: string, u: Partial<MemoryRecord>) => {
          updates.push({ id, updates: u })
          ops.push(`synth:${id}`)
          return true
        },
        patchMany: async (patches: Array<{ id: string; patch: MemoryScalarPatch }>) => {
          for (const p of patches) if (p.patch.deprecated) ops.push(`dep:${p.id}`)
          return patches.length
        },
        incrementCounters: async () => true
      } as unknown as Parameters<typeof runConsolidationCore>[2]['store']
      return { store, updates, ops }
    }

    for (const badFields of [
      { steps: ['Step 1', '', 'Step 2'] },
      { steps: '["Step 1", {"bad": 1}]' },
      { context: '{"project":"repo:other"}' }
    ]) {
      const { store, updates, ops } = makeStore([procKeeper, procDup])
      const res = await runConsolidationCore(false, settings({ enableConsolidationLlmVerification: true }), {
        store, embedder, llm: makeSynthLlm(badFields), model: 'm', maxTokens: 1000, clock
      })
      expect(res.summary).toMatchObject({ merged: 0, deprecated: 0, errors: 1 })
      expect(updates).toEqual([])
      expect(ops).toEqual([])
    }

    // Error record synthesis must also refuse to mutate context.project
    const errKeeper: ErrorRecord = {
      id: 'keeper',
      type: 'error',
      errorText: 'boom',
      errorType: 'runtime',
      resolution: 'fix',
      context: { project: 'repo:app', tool: 'Bash' },
      scope: 'project',
      project: 'repo:app',
      timestamp: 1000,
      embedding: [1, 0, 0]
    }
    const errDup: ErrorRecord = { ...errKeeper, id: 'dup', timestamp: 900 }
    const errCtx = makeStore([errKeeper, errDup])
    const errRes = await runConsolidationCore(false, settings({ enableConsolidationLlmVerification: true }), {
      store: errCtx.store,
      embedder,
      llm: makeSynthLlm({ context: '{"project":"repo:other"}' }),
      model: 'm',
      maxTokens: 1000,
      clock
    })
    expect(errRes.summary).toMatchObject({ merged: 0, deprecated: 0, errors: 1 })
    expect(errCtx.updates).toEqual([])
    expect(errCtx.ops).toEqual([])
  })

  it('counts merge deprecatedIds into summary.totalDeprecated in aggregateResults', () => {
    const summary = aggregateResults([
      {
        operation: 'consolidation',
        dryRun: false,
        duration: 10,
        candidates: [],
        summary: { merged: 1, deprecated: 2, errors: 0 },
        actions: [
          {
            type: 'merge',
            recordId: 'keeper-1',
            snippet: 'merged',
            reason: 'merge 2 duplicates',
            details: { keptId: 'keeper-1', deprecatedIds: ['dup-1', 'dup-2'] }
          }
        ]
      },
      {
        operation: 'ttl-decay',
        dryRun: false,
        duration: 5,
        candidates: [],
        summary: { deprecated: 1, errors: 0 },
        actions: [
          { type: 'deprecate', recordId: 'old-1', snippet: 'expired', reason: 'ttl expired' }
        ]
      }
    ])
    expect(summary.totalMerged).toBe(1)
    expect(summary.totalDeprecated).toBe(3)
    expect(summary.totalActions).toBe(2)
  })
})
