import { beforeEach, describe, expect, it, vi } from 'vitest'
import {
  CONSOLIDATION_VERIFICATION_TOOL_NAME,
  DEFAULT_MAINTENANCE_SETTINGS
} from '@claude-memory/core'
import { DEFAULT_CONFIG, type Config, type MemoryRecord } from '../src/lib/types.js'
import { runConsolidation, runCrossTypeConsolidation } from '../src/lib/maintenance/runners/consolidation-runners.js'
import {
  batchUpdateRecords,
  incrementRecordsCounters,
  patchRecordsByIds,
  queryRecords,
  updateRecord,
  vectorSearchSimilar
} from '../src/lib/lancedb.js'
import {
  cleanupConsolidationNoMergeVerdicts,
  loadConsolidationNoMergeVerdict,
  saveConsolidationNoMergeVerdict
} from '../src/lib/maintenance/consolidation-verdicts.js'
import { getAnthropicClient } from '../src/lib/maintenance/prompts.js'
import { createMockDiscoveryRecord } from './helpers.js'

const TEST_CONFIG: Config = {
  ...DEFAULT_CONFIG,
  embeddings: {
    ...DEFAULT_CONFIG.embeddings,
    dimensions: 3
  }
}

const mockState = vi.hoisted(() => ({
  records: [] as MemoryRecord[],
  matchesBySeed: new Map<string, Array<{ record: MemoryRecord; similarity: number }>>(),
  cachedVerdict: null as any,
  llmCreate: vi.fn()
}))

vi.mock('../src/lib/lancedb.js', () => ({
  batchUpdateRecords: vi.fn(async (records: MemoryRecord[]) => ({ updated: records.length, failed: 0 })),
  fetchRecordsByIds: vi.fn(async (ids: string[]) => {
    const idSet = new Set(ids)
    return mockState.records.filter(record => idSet.has(record.id))
  }),
  getRecord: vi.fn(async (id: string) => mockState.records.find(record => record.id === id) ?? null),
  incrementRecordsCounters: vi.fn(async (deltas: Array<{ id: string }>) => deltas.length),
  patchRecordsByIds: vi.fn(async (ids: string[]) => ids.length),
  queryRecords: vi.fn(async (opts?: { offset?: number }) => ((opts?.offset ?? 0) === 0 ? mockState.records : [])),
  updateRecord: vi.fn(async () => true),
  vectorSearchSimilar: vi.fn(async (embedding: number[]) => {
    const seed = mockState.records.find(record => record.embedding === embedding)
    if (!seed) return []
    return mockState.matchesBySeed.get(seed.id) ?? []
  })
}))

vi.mock('../src/lib/maintenance/prompts.js', () => ({
  getAnthropicClient: vi.fn(async () => ({
    messages: {
      create: mockState.llmCreate
    }
  }))
}))

vi.mock('../src/lib/maintenance/consolidation-verdicts.js', () => ({
  cleanupConsolidationNoMergeVerdicts: vi.fn(() => 0),
  loadConsolidationNoMergeVerdict: vi.fn(() => mockState.cachedVerdict),
  saveConsolidationNoMergeVerdict: vi.fn((_mode, records, reason, model, options) => ({
    mode: 'same-type',
    memberIds: records.map((record: MemoryRecord) => record.id).sort(),
    durableContentHash: 'hash',
    reason,
    checkedAt: options.now,
    model,
    policyVersion: 'test'
  }))
}))

function makePairRecords(): [MemoryRecord, MemoryRecord] {
  const a = createMockDiscoveryRecord({
    id: 'a',
    what: 'First durable fact.',
    embedding: [1, 0, 0]
  })
  const b = createMockDiscoveryRecord({
    id: 'b',
    what: 'Second durable fact.',
    embedding: [0.95, 0.05, 0]
  })
  return [a, b]
}

function mockVerificationResponse(input: {
  mergeGroups: Array<{ keptId: string; mergedIds: string[]; reason: string; synthesizedFields?: Record<string, string> }>
  reason: string
}) {
  mockState.llmCreate.mockResolvedValueOnce({
    content: [{
      type: 'tool_use',
      id: 'toolu_consolidate',
      name: CONSOLIDATION_VERIFICATION_TOOL_NAME,
      input
    }],
    usage: { input_tokens: 100, output_tokens: 40 }
  })
}

const settings = {
  ...DEFAULT_MAINTENANCE_SETTINGS,
  enableConsolidationLlmVerification: true,
  consolidationNoMergeBackoffDays: 90
}

describe('consolidation runner no-merge verdict cache and atomic patches', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    const [a, b] = makePairRecords()
    mockState.records = [a, b]
    mockState.matchesBySeed = new Map([
      [a.id, [{ record: b, similarity: 0.9 }]]
    ])
    mockState.cachedVerdict = null
    mockState.llmCreate.mockReset()
    mockVerificationResponse({
      mergeGroups: [],
      reason: 'The records are related but preserve distinct durable facts.'
    })
  })

  it('skips LLM verification for a cached rejection and refreshes check markers via patchMany', async () => {
    mockState.cachedVerdict = {
      reason: 'Cached no-merge verdict.',
      checkedAt: Date.now()
    }

    const result = await runConsolidation(false, TEST_CONFIG, settings)

    expect(mockState.llmCreate).not.toHaveBeenCalled()
    expect(saveConsolidationNoMergeVerdict).not.toHaveBeenCalled()
    expect(cleanupConsolidationNoMergeVerdicts).toHaveBeenCalledWith({
      collection: TEST_CONFIG.lancedb.table,
      backoffDays: 90
    })
    expect(result.summary).toMatchObject({
      rejected: 1,
      clustersRejectedFromCache: 1,
      errors: 0
    })
    expect(patchRecordsByIds).toHaveBeenCalledWith(
      expect.arrayContaining(['a', 'b']),
      { lastConsolidationCheck: expect.any(Number) },
      TEST_CONFIG
    )
    expect(batchUpdateRecords).not.toHaveBeenCalled()
  })

  it('persists an explicit non-dry-run LLM rejection', async () => {
    const result = await runConsolidation(false, TEST_CONFIG, settings)

    expect(mockState.llmCreate).toHaveBeenCalledTimes(1)
    expect(getAnthropicClient).toHaveBeenCalled()
    expect(loadConsolidationNoMergeVerdict).toHaveBeenCalledWith(
      'same-type',
      expect.any(Array),
      expect.objectContaining({
        collection: TEST_CONFIG.lancedb.table,
        backoffDays: 90,
        deleteInvalid: true
      })
    )
    expect(saveConsolidationNoMergeVerdict).toHaveBeenCalledWith(
      'same-type',
      expect.any(Array),
      'The records are related but preserve distinct durable facts.',
      TEST_CONFIG.extraction.model,
      expect.objectContaining({ collection: TEST_CONFIG.lancedb.table, now: expect.any(Number) })
    )
    expect(result.summary).toMatchObject({ rejected: 1, clustersRejectedFromCache: 0 })
    expect(patchRecordsByIds).toHaveBeenCalledWith(
      expect.arrayContaining(['a', 'b']),
      { lastConsolidationCheck: expect.any(Number) },
      TEST_CONFIG
    )
  })

  it('uses a distinct cross-type cache mode', async () => {
    const [a] = makePairRecords()
    const b: MemoryRecord = {
      id: 'b',
      type: 'warning',
      avoid: 'Old flag',
      useInstead: 'New flag',
      reason: 'Deprecated',
      severity: 'warning',
      scope: 'project',
      project: a.project,
      timestamp: Date.now(),
      embedding: [0.95, 0.05, 0]
    }
    mockState.records = [a, b]
    mockState.matchesBySeed = new Map([
      [a.id, [{ record: b, similarity: 0.9 }]]
    ])
    mockState.cachedVerdict = {
      reason: 'Cached cross-type no-merge verdict.',
      checkedAt: Date.now()
    }

    const result = await runCrossTypeConsolidation(false, TEST_CONFIG, settings)

    expect(loadConsolidationNoMergeVerdict).toHaveBeenCalledWith(
      'cross-type',
      expect.any(Array),
      expect.objectContaining({ backoffDays: 90 })
    )
    expect(mockState.llmCreate).not.toHaveBeenCalled()
    expect(result.summary).toMatchObject({ rejected: 1, clustersRejectedFromCache: 1 })
    expect(patchRecordsByIds).toHaveBeenCalledWith(
      expect.arrayContaining(['a', 'b']),
      { lastCrossTypeConsolidationCheck: expect.any(Number) },
      TEST_CONFIG
    )
    expect(batchUpdateRecords).not.toHaveBeenCalled()
  })

  it('does not persist or refresh markers during a dry-run rejection', async () => {
    const result = await runConsolidation(true, TEST_CONFIG, settings)

    expect(result.summary).toMatchObject({ rejected: 1, clustersRejectedFromCache: 0 })
    expect(loadConsolidationNoMergeVerdict).toHaveBeenCalledWith(
      'same-type',
      expect.any(Array),
      expect.objectContaining({ deleteInvalid: false })
    )
    expect(saveConsolidationNoMergeVerdict).not.toHaveBeenCalled()
    expect(cleanupConsolidationNoMergeVerdicts).not.toHaveBeenCalled()
    expect(patchRecordsByIds).not.toHaveBeenCalled()
    expect(batchUpdateRecords).not.toHaveBeenCalled()
  })

  it('skips cluster instead of falling back to blind merge when LLM verification fails', async () => {
    mockState.llmCreate.mockReset()
    mockState.llmCreate.mockRejectedValueOnce(new Error('503 Service Unavailable'))

    const result = await runConsolidation(false, TEST_CONFIG, settings)

    expect(updateRecord).not.toHaveBeenCalled()
    expect(saveConsolidationNoMergeVerdict).not.toHaveBeenCalled()
    expect(patchRecordsByIds).not.toHaveBeenCalled()
    expect(batchUpdateRecords).not.toHaveBeenCalled()
    expect(result.summary).toMatchObject({
      merged: 0,
      rejected: 0,
      deprecated: 0,
      errors: 1
    })
  })

  it('merges cluster using updateRecord, incrementCounters, and atomic patchMany without rewriting snapshots', async () => {
    const keeper = createMockDiscoveryRecord({
      id: 'keeper',
      what: 'Original keeper text',
      deprecated: false,
      usageCount: 2,
      retrievalCount: 5,
      embedding: [1, 0, 0]
    })
    const dup = createMockDiscoveryRecord({
      id: 'dup',
      what: 'Duplicate text',
      deprecated: false,
      usageCount: 3,
      retrievalCount: 4,
      embedding: [0.98, 0.02, 0]
    })
    mockState.records = [keeper, dup]
    mockState.matchesBySeed = new Map([
      [keeper.id, [{ record: dup, similarity: 0.92 }]]
    ])
    const synthesizedFields = {
      what: 'Synthesized merged fact',
      evidence: 'Combined observations from the keeper and duplicate',
      confidence: 'verified'
    }
    mockState.llmCreate.mockReset()
    mockVerificationResponse({
      mergeGroups: [{
        keptId: 'keeper',
        mergedIds: ['dup'],
        reason: 'Exact duplicates',
        synthesizedFields
      }],
      reason: 'Exact duplicates'
    })

    const result = await runConsolidation(false, TEST_CONFIG, settings)

    expect(result.summary).toMatchObject({ merged: 1, deprecated: 1, errors: 0 })
    expect(updateRecord).toHaveBeenCalledWith(
      'keeper',
      expect.objectContaining(synthesizedFields),
      TEST_CONFIG,
      expect.anything()
    )
    expect(incrementRecordsCounters).toHaveBeenCalledWith(
      [expect.objectContaining({ id: 'keeper', retrievalDelta: 4, usageDelta: 3 })],
      TEST_CONFIG
    )
    expect(patchRecordsByIds).toHaveBeenCalledWith(
      ['dup'],
      expect.objectContaining({
        deprecated: true,
        supersedingRecordId: 'keeper',
        deprecatedReason: 'consolidation:merged-into:keeper'
      }),
      TEST_CONFIG
    )
    // The keeper received synthesized text, so only the deprecated duplicate is stamped;
    // the keeper stays unchecked and seeds the next consolidation run.
    expect(patchRecordsByIds).toHaveBeenCalledWith(
      ['dup'],
      { lastConsolidationCheck: expect.any(Number) },
      TEST_CONFIG
    )
    expect(patchRecordsByIds).not.toHaveBeenCalledWith(
      expect.arrayContaining(['keeper']),
      { lastConsolidationCheck: expect.any(Number) },
      TEST_CONFIG
    )
    expect(batchUpdateRecords).not.toHaveBeenCalled()
  })

  it('marks unclustered singletons via atomic patchMany instead of batchUpdateRecords', async () => {
    const singleton = createMockDiscoveryRecord({
      id: 'singleton-1',
      what: 'Unique fact',
      embedding: [0.5, 0.5, 0]
    })
    mockState.records = [singleton]
    mockState.matchesBySeed = new Map()

    const result = await runConsolidation(false, TEST_CONFIG, settings)

    expect(result.summary.errors).toBe(0)
    expect(queryRecords).toHaveBeenCalledTimes(1)
    expect(vectorSearchSimilar).toHaveBeenCalledTimes(1)
    expect(patchRecordsByIds).toHaveBeenCalledWith(
      ['singleton-1'],
      { lastConsolidationCheck: expect.any(Number) },
      TEST_CONFIG
    )
    expect(batchUpdateRecords).not.toHaveBeenCalled()
  })
})
