import { beforeEach, describe, expect, it, vi } from 'vitest'
import { CURRENTNESS_TOOL_NAME, DEFAULT_MAINTENANCE_SETTINGS } from '@claude-memory/core'
import { DEFAULT_CONFIG, EMBEDDING_DIM, type DiscoveryRecord } from '../src/lib/types.js'
import type { MaintenanceSettings } from '../src/lib/settings.js'
import { runCurrentnessCheck } from '../src/lib/maintenance/runners/currentness-runner.js'
import { batchUpdateRecords, patchRecordsByIds, queryRecords, vectorSearchSimilar } from '../src/lib/lancedb.js'
import { recordTokenUsageEventsAsync } from '../src/lib/token-usage-events.js'
import { createMockDiscoveryRecord } from './helpers.js'

const mockState = vi.hoisted(() => ({
  records: [] as DiscoveryRecord[],
  matchesBySeed: new Map<string, string[]>(),
  verdictInput: {} as Record<string, unknown>
}))

vi.mock('../src/lib/lancedb.js', () => ({
  batchUpdateRecords: vi.fn(async () => ({ updated: mockState.records.length, failed: 0 })),
  fetchRecordsByIds: vi.fn(async (ids: string[]) => {
    const idSet = new Set(ids)
    return mockState.records.filter(record => idSet.has(record.id))
  }),
  getRecord: vi.fn(async (id: string) => mockState.records.find(record => record.id === id) ?? null),
  patchRecordsByIds: vi.fn(async (ids: string[]) => ids.length),
  queryRecords: vi.fn(async (opts?: { offset?: number }) => ((opts?.offset ?? 0) === 0 ? mockState.records : [])),
  updateRecord: vi.fn(async () => true),
  vectorSearchSimilar: vi.fn(async (embedding: number[]) => {
    const seed = mockState.records.find(record => record.embedding === embedding)
    if (!seed) return []
    const matchIds = mockState.matchesBySeed.get(seed.id) ?? []
    return matchIds
      .map(id => mockState.records.find(record => record.id === id))
      .filter((record): record is DiscoveryRecord => Boolean(record))
      .map(record => ({ record, similarity: 0.74 }))
  })
}))

vi.mock('../src/lib/token-usage-events.js', () => ({
  recordTokenUsageEventsAsync: vi.fn()
}))

vi.mock('../src/lib/maintenance/prompts.js', () => ({
  getAnthropicClient: vi.fn(async () => ({
    messages: {
      create: vi.fn(async () => ({
        content: [{
          type: 'tool_use',
          id: 'toolu_currentness',
          name: CURRENTNESS_TOOL_NAME,
          input: mockState.verdictInput
        }],
        usage: { input_tokens: 120, output_tokens: 40 }
      }))
    }
  }))
}))

const settings: MaintenanceSettings = {
  ...DEFAULT_MAINTENANCE_SETTINGS,
  currentnessRecheckDays: 7
}

function embedding(index: number): number[] {
  const vector = new Array<number>(EMBEDDING_DIM).fill(0)
  vector[index] = 1
  return vector
}

function discovery(id: string, what: string, timestamp: string, index: number): DiscoveryRecord {
  return createMockDiscoveryRecord({
    id,
    what,
    where: '/home/luthriel/Programming/borg',
    evidence: 'Repository inspection and test output.',
    timestamp: Date.parse(timestamp),
    embedding: embedding(index)
  })
}

describe('currentness runner', () => {
  beforeEach(() => {
    mockState.records = []
    mockState.matchesBySeed = new Map<string, string[]>()
    mockState.verdictInput = {}
    vi.mocked(queryRecords).mockClear()
    vi.mocked(vectorSearchSimilar).mockClear()
    vi.mocked(patchRecordsByIds).mockClear()
    vi.mocked(batchUpdateRecords).mockClear()
    vi.mocked(recordTokenUsageEventsAsync).mockClear()
  })

  it('uses embedding clusters instead of English currentness keywords', async () => {
    const oldTools = discovery(
      'finalizer-tools-12',
      "The finalizer's tools array contains 12 internal tools.",
      '2026-05-08T09:00:00.000Z',
      0
    )
    const currentTools = discovery(
      'finalizer-tools-3',
      "The finalizer's tools array contains 3 emission tools.",
      '2026-05-10T09:00:00.000Z',
      1
    )
    const unrelated = discovery(
      'unrelated-cache',
      'The cache writer persists token usage events as JSONL.',
      '2026-05-10T10:00:00.000Z',
      2
    )

    mockState.records = [oldTools, currentTools, unrelated]
    mockState.matchesBySeed.set(oldTools.id, [currentTools.id])
    mockState.verdictInput = {
      records: [
        {
          id: oldTools.id,
          verdict: 'superseded',
          reason: 'The newer record gives the replacement tool count.',
          supersedingRecordId: currentTools.id
        },
        {
          id: currentTools.id,
          verdict: 'current',
          reason: 'This is the latest observed tool count.'
        }
      ],
      reason: 'The records describe the same finalizer tool array at different points in time.'
    }

    const result = await runCurrentnessCheck(false, DEFAULT_CONFIG, settings)

    expect(result.summary).toMatchObject({
      candidates: 3,
      clusters: 1,
      checked: 2,
      current: 1,
      historical: 0,
      deprecated: 1,
      errors: 0
    })
    expect(vectorSearchSimilar).toHaveBeenCalled()
    expect(result.candidates[0]?.records.map(record => record.id)).toEqual([oldTools.id, currentTools.id])
    expect(patchRecordsByIds).toHaveBeenCalledWith(
      [oldTools.id],
      expect.objectContaining({
        deprecated: true,
        deprecatedReason: `currentness:superseded-by:${currentTools.id}`,
        supersedingRecordId: currentTools.id
      }),
      DEFAULT_CONFIG
    )
    expect(patchRecordsByIds).toHaveBeenCalledWith(
      [oldTools.id, currentTools.id],
      { lastCurrentnessCheck: expect.any(Number) },
      DEFAULT_CONFIG
    )
    expect(batchUpdateRecords).not.toHaveBeenCalled()
    expect(recordTokenUsageEventsAsync).toHaveBeenCalledWith(
      [expect.objectContaining({
        source: 'maintenance',
        model: DEFAULT_CONFIG.extraction.model,
        inputTokens: 120,
        outputTokens: 40
      })],
      { collection: DEFAULT_CONFIG.lancedb.table }
    )
  })

  it('adjudicates a Polish-language topical cluster', async () => {
    const oldRecord = discovery(
      'narzedzia-finalizatora-12',
      'Tablica narzedzi finalizatora ma 12 narzedzi wewnetrznych.',
      '2026-05-08T09:00:00.000Z',
      3
    )
    const currentRecord = discovery(
      'narzedzia-finalizatora-3',
      'Tablica narzedzi finalizatora ma 3 narzedzia emisji.',
      '2026-05-10T09:00:00.000Z',
      4
    )

    mockState.records = [oldRecord, currentRecord]
    mockState.matchesBySeed.set(oldRecord.id, [currentRecord.id])
    mockState.verdictInput = {
      records: [
        {
          id: oldRecord.id,
          verdict: 'superseded',
          reason: 'Nowszy rekord opisuje aktualna liczbe narzedzi.',
          supersedingRecordId: currentRecord.id
        },
        {
          id: currentRecord.id,
          verdict: 'current',
          reason: 'To najnowszy opis tej samej tablicy narzedzi.'
        }
      ],
      reason: 'Rekordy opisuja ten sam temat w roznych momentach.'
    }

    const result = await runCurrentnessCheck(false, DEFAULT_CONFIG, settings)

    expect(result.summary).toMatchObject({
      candidates: 2,
      clusters: 1,
      checked: 2,
      current: 1,
      deprecated: 1,
      errors: 0
    })
    expect(result.candidates[0]?.records.map(record => record.id)).toEqual([oldRecord.id, currentRecord.id])
    expect(patchRecordsByIds).toHaveBeenCalledWith(
      [oldRecord.id],
      expect.objectContaining({
        deprecated: true,
        deprecatedReason: `currentness:superseded-by:${currentRecord.id}`,
        supersedingRecordId: currentRecord.id
      }),
      DEFAULT_CONFIG
    )
  })

  it('downgrades mutual cyclic superseded verdicts to historical_useful without deprecating either record', async () => {
    const recA = discovery('cycle-a', 'Version A state.', '2026-05-08T09:00:00.000Z', 5)
    const recB = discovery('cycle-b', 'Version B state.', '2026-05-10T09:00:00.000Z', 6)

    mockState.records = [recA, recB]
    mockState.matchesBySeed.set(recA.id, [recB.id])
    mockState.verdictInput = {
      records: [
        { id: recA.id, verdict: 'superseded', reason: 'Superseded by B.', supersedingRecordId: recB.id },
        { id: recB.id, verdict: 'superseded', reason: 'Superseded by A.', supersedingRecordId: recA.id }
      ]
    }

    const result = await runCurrentnessCheck(false, DEFAULT_CONFIG, settings)

    const deprecationCalls = vi.mocked(patchRecordsByIds).mock.calls.filter(([, patch]) => patch.deprecated === true)
    expect(deprecationCalls).toHaveLength(0)
    expect(result.summary).toMatchObject({
      deprecated: 0,
      historical: 2,
      current: 0,
      errors: 0
    })
  })

  it('flattens acyclic supersession chains so all superseded records point at the surviving record', async () => {
    const recA = discovery('chain-a', 'Oldest version.', '2026-05-01T09:00:00.000Z', 7)
    const recB = discovery('chain-b', 'Middle version.', '2026-05-05T09:00:00.000Z', 8)
    const recC = discovery('chain-c', 'Latest version.', '2026-05-10T09:00:00.000Z', 9)

    mockState.records = [recA, recB, recC]
    mockState.matchesBySeed.set(recA.id, [recB.id, recC.id])
    mockState.verdictInput = {
      records: [
        { id: recA.id, verdict: 'superseded', reason: 'Replaced by B.', supersedingRecordId: recB.id },
        { id: recB.id, verdict: 'superseded', reason: 'Replaced by C.', supersedingRecordId: recC.id },
        { id: recC.id, verdict: 'current', reason: 'Latest version.' }
      ]
    }

    const result = await runCurrentnessCheck(false, DEFAULT_CONFIG, settings)

    expect(result.summary).toMatchObject({
      deprecated: 2,
      current: 1,
      historical: 0,
      errors: 0
    })
    expect(patchRecordsByIds).toHaveBeenCalledWith(
      [recA.id],
      expect.objectContaining({
        deprecated: true,
        deprecatedReason: `currentness:superseded-by:${recC.id}`,
        supersedingRecordId: recC.id
      }),
      DEFAULT_CONFIG
    )
    expect(patchRecordsByIds).toHaveBeenCalledWith(
      [recB.id],
      expect.objectContaining({
        deprecated: true,
        deprecatedReason: `currentness:superseded-by:${recC.id}`,
        supersedingRecordId: recC.id
      }),
      DEFAULT_CONFIG
    )
  })
})
