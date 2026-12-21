import { beforeEach, describe, expect, it, vi } from 'vitest'
import { CONFLICT_ADJUDICATION_TOOL, CONFLICT_ADJUDICATION_TOOL_NAME } from '@claude-memory/core'
import { DEFAULT_CONFIG, EMBEDDING_DIM, type MemoryRecord } from '../src/lib/types.js'
import { runConflictResolution } from '../src/lib/maintenance.js'
import {
  batchUpdateRecords,
  findSimilar,
  patchRecordsByIds,
  queryRecords
} from '../src/lib/lancedb.js'
import { createMockDiscoveryRecord } from './helpers.js'

const mockState = vi.hoisted(() => ({
  unchecked: [] as MemoryRecord[],
  matches: [] as Array<{ record: MemoryRecord; similarity: number }>,
  verdictInput: {} as Record<string, unknown>,
  llmRequest: undefined as unknown
}))

vi.mock('../src/lib/lancedb.js', () => ({
  batchUpdateRecords: vi.fn(async (records: MemoryRecord[]) => ({ updated: records.length, failed: 0 })),
  fetchRecordsByIds: vi.fn(async () => []),
  findSimilar: vi.fn(async () => mockState.matches),
  getRecord: vi.fn(async (id: string) =>
    mockState.unchecked.find(r => r.id === id)
    ?? mockState.matches.find(m => m.record.id === id)?.record
    ?? null
  ),
  patchRecordsByIds: vi.fn(async (ids: string[]) => ids.length),
  queryRecords: vi.fn(async (opts?: { offset?: number }) => ((opts?.offset ?? 0) === 0 ? mockState.unchecked : [])),
  updateRecord: vi.fn(async () => true),
  vectorSearchSimilar: vi.fn(async () => [])
}))

vi.mock('../src/lib/maintenance/prompts.js', () => ({
  getAnthropicClient: vi.fn(async () => ({
    messages: {
      create: vi.fn(async (request: unknown) => {
        mockState.llmRequest = request
        return {
          content: [{
            type: 'tool_use',
            id: 'toolu_conflict',
            name: CONFLICT_ADJUDICATION_TOOL_NAME,
            input: mockState.verdictInput
          }],
          usage: { input_tokens: 90, output_tokens: 30 }
        }
      })
    }
  }))
}))

function embedding(index: number): number[] {
  const vector = new Array<number>(EMBEDDING_DIM).fill(0)
  vector[index] = 1
  return vector
}

describe('conflict resolution verdict actions', () => {
  beforeEach(() => {
    mockState.unchecked = []
    mockState.matches = []
    mockState.verdictInput = {}
    mockState.llmRequest = undefined
    vi.mocked(queryRecords).mockClear()
    vi.mocked(patchRecordsByIds).mockClear()
    vi.mocked(batchUpdateRecords).mockClear()
    vi.mocked(findSimilar).mockClear()
  })

  it('deprecates an older candidate when the existing record is the later resolution', async () => {
    const candidate = createMockDiscoveryRecord({
      id: 'd921ef0e-864c-44e4-bd73-aab9acb63dc7',
      what: 'Remaining quality debt from code review: cli/app.ts is a 1959 LOC god-file; self/repository.ts is 1779 LOC; storage codecs are duplicated.',
      where: 'src/cli/app.ts, src/memory/self/repository.ts, src/storage',
      evidence: 'Quality review findings deferred to future sprints.',
      timestamp: Date.parse('2026-04-23T20:48:30.198Z'),
      lastConflictCheck: 0,
      embedding: embedding(0)
    })
    const existing = createMockDiscoveryRecord({
      id: '6c959156-e1a7-4bed-ba5b-a85bfccbc075',
      what: 'Sprint 27 split remaining quality debt: cli/app.ts 1959 to 75 LOC, self/repository.ts 1779 to 13 LOC re-export shim, and shared storage codecs were extracted.',
      where: 'src/cli/, src/memory/self/, src/storage/codecs.ts',
      evidence: 'Commits ed4b5e9, c1babe9, and 5fa96f6 completed the split.',
      timestamp: Date.parse('2026-04-24T09:58:25.539Z'),
      lastConflictCheck: Date.parse('2026-04-24T10:00:00.000Z'),
      embedding: embedding(1)
    })

    mockState.unchecked = [candidate]
    mockState.matches = [{ record: existing, similarity: 0.75 }]
    mockState.verdictInput = {
      verdict: 'deprecate_candidate',
      reason: 'The existing record is the later resolved state for the same quality-debt topic.',
      supersedingRecordId: 'record-outside-the-adjudicated-pair'
    }

    const result = await runConflictResolution(false, DEFAULT_CONFIG)

    expect(result.summary).toMatchObject({
      candidates: 1,
      pairs: 1,
      checked: 1,
      deprecatedExisting: 0,
      deprecatedNew: 1,
      keptBoth: 0
    })
    expect(result.actions).toHaveLength(1)
    expect(result.actions[0]).toMatchObject({
      type: 'deprecate',
      recordId: candidate.id,
      details: {
        verdict: 'deprecate_candidate',
        candidateId: candidate.id,
        existingId: existing.id,
        supersedingRecordId: existing.id
      }
    })
    expect(patchRecordsByIds).toHaveBeenCalledWith(
      [candidate.id],
      expect.objectContaining({
        deprecated: true,
        deprecatedReason: `conflict-resolution:superseded-by:${existing.id}`,
        supersedingRecordId: existing.id
      }),
      DEFAULT_CONFIG
    )
  })

  it('does not deprecate a newer existing record when an older candidate receives a bad deprecate_existing verdict', async () => {
    const candidate = createMockDiscoveryRecord({
      id: 'older-candidate',
      what: 'Remaining quality debt from code review: cli/app.ts is still large.',
      where: 'src/cli/app.ts',
      evidence: 'Deferred to future sprint.',
      timestamp: Date.parse('2026-04-23T20:48:30.198Z'),
      lastConflictCheck: 0,
      embedding: embedding(0)
    })
    const existing = createMockDiscoveryRecord({
      id: 'newer-existing',
      what: 'Sprint 27 split remaining quality debt: cli/app.ts was reduced to 75 LOC.',
      where: 'src/cli/',
      evidence: 'Commit ed4b5e9 completed the split.',
      timestamp: Date.parse('2026-04-24T09:58:25.539Z'),
      embedding: embedding(1)
    })

    mockState.unchecked = [candidate]
    mockState.matches = [{ record: existing, similarity: 0.75 }]
    mockState.verdictInput = {
      verdict: 'deprecate_existing',
      reason: 'The existing record supersedes the candidate, but the emitted action is wrong.',
      supersedingRecordId: candidate.id
    }

    const result = await runConflictResolution(false, DEFAULT_CONFIG)

    expect(result.summary).toMatchObject({
      checked: 1,
      deprecatedExisting: 0,
      deprecatedNew: 0,
      keptBoth: 1
    })
    expect(result.actions).toHaveLength(0)
    const deprecationCalls = vi.mocked(patchRecordsByIds).mock.calls.filter(([, patch]) => patch.deprecated === true)
    expect(deprecationCalls).toHaveLength(0)
  })

  it('uses action-oriented conflict verdict labels in the tool schema', () => {
    const properties = CONFLICT_ADJUDICATION_TOOL.input_schema.properties as Record<string, unknown>
    expect(properties?.verdict).toEqual({
      type: 'string',
      enum: ['deprecate_existing', 'deprecate_candidate', 'keep_both']
    })
  })

  it('fetches unchecked records once and marks only surviving records via atomic patchMany without batchUpdateRecords', async () => {
    const newer = createMockDiscoveryRecord({
      id: 'newer-record',
      what: 'Updated state after migration',
      where: 'src/db.ts',
      evidence: 'Observed live',
      timestamp: Date.parse('2026-04-24T10:00:00.000Z'),
      lastConflictCheck: 0,
      embedding: embedding(0)
    })
    const older = createMockDiscoveryRecord({
      id: 'older-record',
      what: 'Old state before migration',
      where: 'src/db.ts',
      evidence: 'Observed earlier',
      timestamp: Date.parse('2026-04-23T10:00:00.000Z'),
      lastConflictCheck: 0,
      embedding: embedding(1)
    })

    mockState.unchecked = [newer, older]
    vi.mocked(findSimilar).mockImplementation(async (record) => {
      if (record.id === newer.id) return [{ record: older, similarity: 0.9 }]
      return [{ record: newer, similarity: 0.9 }]
    })
    mockState.verdictInput = {
      verdict: 'deprecate_existing',
      reason: 'Newer record supersedes older record.',
      supersedingRecordId: newer.id
    }

    const result = await runConflictResolution(false, DEFAULT_CONFIG)

    expect(queryRecords).toHaveBeenCalledTimes(1)
    expect(patchRecordsByIds).toHaveBeenCalledWith(
      [older.id],
      expect.objectContaining({
        deprecated: true,
        deprecatedReason: `conflict-resolution:superseded-by:${newer.id}`,
        supersedingRecordId: newer.id
      }),
      DEFAULT_CONFIG
    )
    const checkCalls = vi.mocked(patchRecordsByIds).mock.calls.filter(
      ([, patch]) => typeof patch.lastConflictCheck === 'number'
    )
    expect(checkCalls).toHaveLength(1)
    expect(checkCalls[0]![0]).toEqual([newer.id])
    expect(batchUpdateRecords).not.toHaveBeenCalled()
    expect(result.summary.deprecatedExisting).toBe(1)
  })
})
