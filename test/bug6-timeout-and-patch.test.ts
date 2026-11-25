import fs from 'fs'
import os from 'os'
import path from 'path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_CONFIG, type Config, type DiscoveryRecord } from '../src/lib/types.js'
import { createMockDiscoveryRecord } from './helpers.js'

vi.mock('../src/lib/anthropic.js', () => ({
  CLAUDE_CODE_SYSTEM_PROMPT: 'Claude Code system prompt',
  createAnthropicClient: vi.fn()
}))

vi.mock('../src/lib/token-usage-events.js', () => ({
  recordTokenUsageEventsAsync: vi.fn()
}))

import { createAnthropicClient } from '../src/lib/anthropic.js'
import { rerankRetrievedCandidates } from '../src/lib/retrieval-reranker.js'
import { generateRetrievalQueryPlan } from '../src/lib/retrieval-query-generator.js'
import { reconcileIncomingRecord } from '../src/lib/write-reconciliation.js'
import {
  closeLanceDB,
  deleteRecord,
  getRecord,
  incrementRecordsCounters,
  initLanceDB,
  insertRecord,
  patchRecordsByIds,
  updateRecord
} from '../src/lib/lancedb.js'

const mockedCreateAnthropicClient = vi.mocked(createAnthropicClient)

describe('Bug #6a: slow/hanging createAnthropicClient is bounded by core timeout', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockedCreateAnthropicClient.mockImplementation(() => new Promise(() => {}))
  })

  it('bounds rerankRetrievedCandidates when createAnthropicClient hangs', async () => {
    const start = Date.now()
    const result = await rerankRetrievedCandidates({
      prompt: 'why did TLS fail?',
      candidates: [{
        record: createMockDiscoveryRecord({ id: 'c1', what: 'Caddy needs tls internal' }),
        score: 0.8,
        similarity: 0.8,
        keywordMatch: true
      }],
      maxRecords: 3,
      timeoutMs: 40
    })

    expect(result).toBeNull()
    expect(Date.now() - start).toBeLessThan(500)
    expect(mockedCreateAnthropicClient).toHaveBeenCalledTimes(1)
  })

  it('bounds generateRetrievalQueryPlan when createAnthropicClient hangs', async () => {
    const start = Date.now()
    const result = await generateRetrievalQueryPlan('how do we deploy?', undefined, {
      timeoutMs: 40
    })

    expect(result).toBeNull()
    expect(Date.now() - start).toBeLessThan(500)
    expect(mockedCreateAnthropicClient).toHaveBeenCalledTimes(1)
  })

  it('bounds reconcileIncomingRecord when createAnthropicClient hangs', async () => {
    const incoming = createMockDiscoveryRecord({ id: 'inc-1', what: 'New port 4000' })
    const neighbor = createMockDiscoveryRecord({ id: 'nbr-1', what: 'Old port 3000' })
    const start = Date.now()
    const result = await reconcileIncomingRecord(
      incoming,
      [{ record: neighbor, similarity: 0.85 }],
      DEFAULT_CONFIG,
      { timeoutMs: 40 }
    )

    expect(result).toBeNull()
    expect(Date.now() - start).toBeLessThan(500)
    expect(mockedCreateAnthropicClient).toHaveBeenCalledTimes(1)
  })
})

describe('Bug #5: LanceDB atomic patchRecordsByIds and incrementRecordsCounters', () => {
  let tempDir = ''
  let config: Config

  beforeEach(async () => {
    tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'claude-memory-patch-test-'))
    config = {
      ...DEFAULT_CONFIG,
      lancedb: {
        directory: tempDir,
        table: 'patch_test_memories'
      },
      embeddings: {
        ...DEFAULT_CONFIG.embeddings,
        dimensions: 4
      }
    }
    await initLanceDB(config)
  })

  afterEach(async () => {
    await closeLanceDB()
    if (tempDir) fs.rmSync(tempDir, { recursive: true, force: true })
    tempDir = ''
  })

  it('patchRecordsByIds preserves concurrent content edits, clears nullable fields on restore, and never resurrects deleted rows', async () => {
    const recA: DiscoveryRecord = createMockDiscoveryRecord({
      id: 'rec-a',
      what: 'Original fact A',
      where: 'src/a.ts',
      evidence: 'v1',
      deprecated: false,
      retrievalCount: 2,
      embedding: [1, 0, 0, 0]
    })
    const recDeleted: DiscoveryRecord = createMockDiscoveryRecord({
      id: 'rec-deleted',
      what: 'Soon deleted',
      where: 'src/b.ts',
      evidence: 'v1',
      deprecated: false,
      embedding: [0, 1, 0, 0]
    })

    await insertRecord(recA, config)
    await insertRecord(recDeleted, config)

    // Simulate concurrent content update on recA and deletion of recDeleted after a scan started
    await updateRecord(recA.id, { what: 'Concurrently edited fact A', embedding: [1, 0, 0, 0] }, config)
    await deleteRecord(recDeleted.id, config)

    const patchedCount = await patchRecordsByIds(
      [recA.id, recDeleted.id],
      {
        deprecated: true,
        deprecatedAt: 1700000000000,
        deprecatedReason: 'manual:test',
        supersedingRecordId: 'keeper-1',
        lastConflictCheck: 1700000000123
      },
      config
    )

    expect(patchedCount).toBe(1)
    expect(await getRecord(recDeleted.id, config)).toBeNull()

    const afterDeprecate = await getRecord(recA.id, config) as DiscoveryRecord
    expect(afterDeprecate.what).toBe('Concurrently edited fact A')
    expect(afterDeprecate.deprecated).toBe(true)
    expect(afterDeprecate.deprecatedAt).toBe(1700000000000)
    expect(afterDeprecate.deprecatedReason).toBe('manual:test')
    expect(afterDeprecate.supersedingRecordId).toBe('keeper-1')
    expect(afterDeprecate.lastConflictCheck).toBe(1700000000123)

    // Restore clears nullable deprecation metadata while preserving content and check markers
    const restoredCount = await patchRecordsByIds(
      [recA.id],
      {
        deprecated: false,
        deprecatedAt: null,
        deprecatedReason: null,
        supersedingRecordId: null
      },
      config
    )
    expect(restoredCount).toBe(1)

    const afterRestore = await getRecord(recA.id, config) as DiscoveryRecord
    expect(afterRestore.what).toBe('Concurrently edited fact A')
    expect(afterRestore.deprecated).toBe(false)
    expect(afterRestore.deprecatedAt).toBeUndefined()
    expect(afterRestore.deprecatedReason).toBeUndefined()
    expect(afterRestore.supersedingRecordId).toBeUndefined()
    expect(afterRestore.lastConflictCheck).toBe(1700000000123)
  })

  it('incrementRecordsCounters applies relative deltas against persisted rows and skips missing rows', async () => {
    const rec: DiscoveryRecord = createMockDiscoveryRecord({
      id: 'rec-counters',
      what: 'Counter target',
      retrievalCount: 5,
      usageCount: 1,
      lastRetrievedAt: 1000,
      lastUsed: 1000,
      embedding: [0, 0, 1, 0]
    })
    await insertRecord(rec, config)

    // Concurrent edit changes content & bumps counters before our delta arrives
    await updateRecord(rec.id, { what: 'Edited concurrently', retrievalCount: 7, embedding: [0, 0, 1, 0] }, config)

    const updated = await incrementRecordsCounters([
      { id: rec.id, retrievalDelta: 2, usageDelta: 3, lastRetrievedAt: 2000, lastUsed: 3000 },
      { id: rec.id, retrievalDelta: 1, lastRetrievedAt: 2500 },
      { id: 'non-existent', retrievalDelta: 5 }
    ], config)

    expect(updated).toBe(1)
    expect(await getRecord('non-existent', config)).toBeNull()

    const latest = await getRecord(rec.id, config) as DiscoveryRecord
    expect(latest.what).toBe('Edited concurrently')
    expect(latest.retrievalCount).toBe(10) // 7 + 2 + 1
    expect(latest.usageCount).toBe(4) // 1 + 3
    expect(latest.lastRetrievedAt).toBe(2500)
    expect(latest.lastUsed).toBe(3000)
  })
})
