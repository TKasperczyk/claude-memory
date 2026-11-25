import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { MemoryCounterDelta } from '@claude-memory/core'
import { DEFAULT_CONFIG, type InjectedMemoryEntry, type MemoryRecord } from '../src/lib/types.js'
import { createMockDiscoveryRecord } from './helpers.js'

const mocks = vi.hoisted(() => ({
  incrementRecordsCounters: vi.fn(),
  rateInjectedMemories: vi.fn(),
  removeSessionTracking: vi.fn(),
  sessionMemories: [] as InjectedMemoryEntry[]
}))

vi.mock('../src/lib/lancedb.js', () => ({
  closeLanceDB: vi.fn(async () => {}),
  flushCollection: vi.fn(async () => {}),
  incrementRecordsCounters: mocks.incrementRecordsCounters,
  initLanceDB: vi.fn(async () => {})
}))

vi.mock('../src/lib/session-tracking.js', () => ({
  dedupeInjectedMemories: vi.fn((entries: unknown[]) => entries),
  loadSessionTracking: vi.fn(() => ({ memories: mocks.sessionMemories })),
  removeSessionTracking: mocks.removeSessionTracking
}))

vi.mock('../src/lib/extract.js', () => ({
  rateInjectedMemories: mocks.rateInjectedMemories,
  sanitizeExtractionFailure: vi.fn((value: unknown) => value)
}))

import { processUsefulnessRating } from '../src/hooks/post-session-worker.js'

const transcript = {
  messages: [],
  events: [],
  toolCalls: [],
  toolResults: [],
  parseErrors: 0
}

describe('post-session counter batching', () => {
  const records = new Map<string, MemoryRecord>()
  const deltaBatches: MemoryCounterDelta[][] = []
  const lifecycle: string[] = []

  beforeEach(() => {
    records.clear()
    deltaBatches.length = 0
    lifecycle.length = 0
    vi.clearAllMocks()

    mocks.sessionMemories = [
      { id: 'memory-1', snippet: 'first', injectedAt: 1 },
      { id: 'memory-1', snippet: 'first repeated', injectedAt: 2 },
      { id: 'memory-2', snippet: 'second', injectedAt: 3 }
    ]
    records.set('memory-1', createMockDiscoveryRecord({
      id: 'memory-1',
      retrievalCount: 4,
      usageCount: 2,
      embedding: [0.1, 0.2]
    }))
    records.set('memory-2', createMockDiscoveryRecord({
      id: 'memory-2',
      retrievalCount: 7,
      usageCount: 0,
      embedding: [0.3, 0.4]
    }))

    mocks.incrementRecordsCounters.mockImplementation(async (deltas: MemoryCounterDelta[]) => {
      const kind = deltas.some(delta => delta.usageDelta) ? 'usage' : 'retrieval'
      lifecycle.push(`increment:${kind}`)
      deltaBatches.push(deltas.map(delta => ({ ...delta })))
      let updated = 0
      for (const delta of deltas) {
        const existing = records.get(delta.id)
        if (!existing) continue
        if (delta.retrievalDelta) existing.retrievalCount = (existing.retrievalCount ?? 0) + delta.retrievalDelta
        if (delta.usageDelta) existing.usageCount = (existing.usageCount ?? 0) + delta.usageDelta
        if (delta.lastRetrievedAt !== undefined) existing.lastRetrievedAt = delta.lastRetrievedAt
        if (delta.lastUsed !== undefined) existing.lastUsed = delta.lastUsed
        updated += 1
      }
      return updated
    })
    mocks.rateInjectedMemories.mockImplementation(async () => {
      lifecycle.push('rate')
      return {
        helpfulIds: ['memory-1'],
        tokenUsage: {
          inputTokens: 1,
          outputTokens: 1,
          cacheCreationInputTokens: 0,
          cacheReadInputTokens: 0
        }
      }
    })
  })

  it('sends one atomic retrieval delta batch and a later usage delta batch', async () => {
    const result = await processUsefulnessRating({
      hook_event_name: 'SessionEnd',
      session_id: 'batch-session',
      transcript_path: '/unused/transcript.jsonl',
      cwd: '/tmp/project'
    }, DEFAULT_CONFIG, transcript)

    expect(result).toMatchObject({ updated: true, ran: true })
    expect(lifecycle).toEqual([
      'increment:retrieval',
      'rate',
      'increment:usage'
    ])
    expect(deltaBatches).toHaveLength(2)
    expect(deltaBatches[0]).toEqual(expect.arrayContaining([
      expect.objectContaining({
        id: 'memory-1',
        retrievalDelta: 2,
        lastRetrievedAt: expect.any(Number)
      }),
      expect.objectContaining({
        id: 'memory-2',
        retrievalDelta: 1,
        lastRetrievedAt: expect.any(Number)
      })
    ]))
    expect(deltaBatches[1]).toEqual([
      expect.objectContaining({
        id: 'memory-1',
        usageDelta: 1,
        lastUsed: expect.any(Number)
      })
    ])
    expect(records.get('memory-1')?.retrievalCount).toBe(6)
    expect(records.get('memory-1')?.usageCount).toBe(3)
    expect(records.get('memory-2')?.retrievalCount).toBe(8)
    expect(records.get('memory-2')?.usageCount).toBe(0)
    expect(mocks.incrementRecordsCounters).toHaveBeenNthCalledWith(1, expect.any(Array), DEFAULT_CONFIG)
    expect(mocks.incrementRecordsCounters).toHaveBeenNthCalledWith(2, expect.any(Array), DEFAULT_CONFIG)
    expect(mocks.removeSessionTracking).toHaveBeenCalledWith('batch-session', DEFAULT_CONFIG.lancedb.table)
  })

  it('reports updated=false when missing record IDs match zero rows', async () => {
    mocks.sessionMemories = [{ id: 'missing-memory', snippet: 'missing', injectedAt: 1 }]
    mocks.rateInjectedMemories.mockResolvedValueOnce({
      helpfulIds: [],
      tokenUsage: {
        inputTokens: 1,
        outputTokens: 1,
        cacheCreationInputTokens: 0,
        cacheReadInputTokens: 0
      }
    })

    const result = await processUsefulnessRating({
      hook_event_name: 'SessionEnd',
      session_id: 'missing-session',
      transcript_path: '/unused/transcript.jsonl',
      cwd: '/tmp/project'
    }, DEFAULT_CONFIG, transcript)

    expect(result).toMatchObject({ updated: false, ran: true })
    expect(mocks.incrementRecordsCounters).toHaveBeenCalledWith(
      [expect.objectContaining({ id: 'missing-memory', retrievalDelta: 1 })],
      DEFAULT_CONFIG
    )
    expect(mocks.rateInjectedMemories).toHaveBeenCalledTimes(1)
  })

  it('logs counter increment failures while continuing usefulness rating', async () => {
    mocks.sessionMemories = [{ id: 'memory-1', snippet: 'first', injectedAt: 1 }]
    const incrementError = new Error('embedding vector was not preserved')
    mocks.incrementRecordsCounters.mockRejectedValueOnce(incrementError)
    mocks.rateInjectedMemories.mockResolvedValueOnce({
      helpfulIds: [],
      tokenUsage: {
        inputTokens: 1,
        outputTokens: 1,
        cacheCreationInputTokens: 0,
        cacheReadInputTokens: 0
      }
    })
    const errorLog = vi.spyOn(console, 'error').mockImplementation(() => {})

    const result = await processUsefulnessRating({
      hook_event_name: 'SessionEnd',
      session_id: 'preparation-failure-session',
      transcript_path: '/unused/transcript.jsonl',
      cwd: '/tmp/project'
    }, DEFAULT_CONFIG, transcript)

    expect(result).toMatchObject({ updated: false, ran: true })
    expect(mocks.rateInjectedMemories).toHaveBeenCalledTimes(1)
    const loggedFailure = errorLog.mock.calls.find(call => call[0] === '[claude-memory] Failed to update retrieval counts:')?.[1]
    expect(loggedFailure).toBe(incrementError)
  })
})
