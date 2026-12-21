import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_CONFIG, EMBEDDING_DIM, type DiscoveryRecord } from '../src/lib/types.js'
import { cleanupTempFiles, createMockDiscoveryRecord, createMockTranscript } from './helpers.js'

process.env.CC_MEMORIES_SETTING_EXTRACTION_MIN_TOKENS = '0'

vi.mock('../src/lib/extract.js', async () => {
  const actual = await vi.importActual<typeof import('../src/lib/extract.js')>('../src/lib/extract.js')
  return {
    ...actual,
    extractRecords: vi.fn()
  }
})

vi.mock('../src/lib/embed.js', () => ({
  embed: vi.fn(),
  embedBatch: vi.fn()
}))

vi.mock('../src/lib/lancedb.js', () => ({
  buildEmbeddingInput: vi.fn(() => ''),
  escapeFilterValue: vi.fn((value: string) => value.replace(/'/g, "''")),
  findSimilar: vi.fn(),
  getRecord: vi.fn(),
  insertRecord: vi.fn(),
  patchRecordsByIds: vi.fn(),
  updateRecord: vi.fn()
}))

vi.mock('../src/lib/anthropic.js', () => ({
  CLAUDE_CODE_SYSTEM_PROMPT: 'Claude Code system prompt',
  createAnthropicClient: vi.fn()
}))

vi.mock('../src/lib/token-usage-events.js', () => ({
  recordTokenUsageEventsAsync: vi.fn()
}))

import { handlePostSession, buildUpdates } from '../src/hooks/post-session.js'
import { createAnthropicClient } from '../src/lib/anthropic.js'
import { extractRecords } from '../src/lib/extract.js'
import { findSimilar, getRecord, insertRecord, patchRecordsByIds, updateRecord } from '../src/lib/lancedb.js'

const mockedExtract = vi.mocked(extractRecords)
const mockedFindSimilar = vi.mocked(findSimilar)
const mockedGetRecord = vi.mocked(getRecord)
const mockedInsert = vi.mocked(insertRecord)
const mockedPatch = vi.mocked(patchRecordsByIds)
const mockedUpdate = vi.mocked(updateRecord)
const mockedCreateAnthropicClient = vi.mocked(createAnthropicClient)
const mockedMessagesCreate = vi.fn()

function makeVec(axis: number): number[] {
  const v = new Array<number>(EMBEDDING_DIM).fill(0)
  v[axis] = 1
  return v
}

function makeTranscript(): string {
  return createMockTranscript([
    { type: 'user', message: { role: 'user', content: 'Update config details' } },
    { type: 'assistant', message: { role: 'assistant', content: 'Updated port from 3001 to 4001' } }
  ])
}

function makeReconcileToolResponse(
  input: {
    action: 'ADD' | 'NOOP' | 'UPDATE' | 'SUPERSEDE'
    targetIndex?: number
    reason: string
    mergedUpdates?: Record<string, unknown>
  },
  usage: { input_tokens: number; output_tokens: number } = { input_tokens: 0, output_tokens: 0 }
) {
  return {
    content: [{
      type: 'tool_use',
      id: 'toolu_reconcile',
      name: 'emit_reconciliation_decision',
      input
    }],
    usage
  }
}

describe('Phase 3: Write-time reconciliation (ADD / NOOP / UPDATE / SUPERSEDE)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockedInsert.mockResolvedValue(undefined)
    mockedGetRecord.mockImplementation(async (id: string) => createMockDiscoveryRecord({ id, project: '/srv/demo' }))
    mockedUpdate.mockResolvedValue(true)
    mockedPatch.mockResolvedValue(1)
    mockedMessagesCreate.mockReset()
    mockedCreateAnthropicClient.mockResolvedValue({
      messages: { create: mockedMessagesCreate, stream: vi.fn() }
    } as any)
  })

  afterEach(() => {
    cleanupTempFiles()
  })

  it('handles ADD, NOOP, UPDATE, and SUPERSEDE verdicts from write reconciliation transport', async () => {
    const incomingNoop = createMockDiscoveryRecord({
      id: 'inc-noop',
      what: 'Proxy listens on HTTPS 8443',
      where: 'config',
      evidence: 'checked config',
      project: '/srv/demo',
      embedding: makeVec(0)
    })
    const neighborNoop: DiscoveryRecord = createMockDiscoveryRecord({
      id: 'nbr-noop',
      what: 'The AI proxy runs on port 8443 over TLS',
      where: 'settings.json',
      evidence: 'observed',
      project: '/srv/demo',
      embedding: makeVec(0)
    })

    const incomingUpdate = createMockDiscoveryRecord({
      id: 'inc-update',
      what: 'LanceDB compaction drops old versions after 24h',
      where: 'lancedb-client.ts',
      evidence: 'also rebuilds FTS index',
      project: '/srv/demo',
      embedding: makeVec(1)
    })
    const neighborUpdate: DiscoveryRecord = createMockDiscoveryRecord({
      id: 'nbr-update',
      what: 'LanceDB compaction merges fragments',
      where: 'lancedb-client.ts',
      evidence: 'compactTable()',
      project: '/srv/demo',
      embedding: makeVec(1)
    })

    const incomingSupersede = createMockDiscoveryRecord({
      id: 'inc-supersede',
      what: 'Dashboard API moved to port 4001',
      where: 'dashboard/server',
      evidence: 'changed PORT default',
      project: '/srv/demo',
      embedding: makeVec(2)
    })
    const neighborOld: DiscoveryRecord = createMockDiscoveryRecord({
      id: 'nbr-old',
      what: 'Dashboard API listens on port 3001',
      where: 'dashboard/server',
      evidence: 'old config',
      project: '/srv/demo',
      embedding: makeVec(2)
    })

    const incomingAdd = createMockDiscoveryRecord({
      id: 'inc-add',
      what: 'Worker queues SessionEnd when PreCompact holds session lock',
      where: 'post-session-worker.ts',
      evidence: 'enqueuePendingPayload',
      project: '/srv/demo',
      embedding: makeVec(3)
    })
    const neighborDistinct: DiscoveryRecord = createMockDiscoveryRecord({
      id: 'nbr-distinct',
      what: 'Worker cleans lock files stale after 10 minutes',
      where: 'post-session-worker.ts',
      evidence: 'LOCK_STALE_MS',
      project: '/srv/demo',
      embedding: makeVec(3)
    })

    mockedExtract.mockResolvedValueOnce({
      records: [incomingNoop, incomingUpdate, incomingSupersede, incomingAdd],
      tokenUsage: { inputTokens: 0, outputTokens: 0, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
    })

    mockedFindSimilar
      .mockResolvedValueOnce([{ record: neighborNoop, similarity: 0.78 }])
      .mockResolvedValueOnce([{ record: neighborUpdate, similarity: 0.76 }])
      .mockResolvedValueOnce([{ record: neighborOld, similarity: 0.81 }])
      .mockResolvedValueOnce([{ record: neighborDistinct, similarity: 0.73 }])

    mockedMessagesCreate
      .mockResolvedValueOnce(makeReconcileToolResponse({
        action: 'NOOP',
        targetIndex: 0,
        reason: 'already covered'
      }))
      .mockResolvedValueOnce(makeReconcileToolResponse({
        action: 'UPDATE',
        targetIndex: 0,
        mergedUpdates: {
          what: 'LanceDB compaction merges fragments, prunes versions >24h, and rebuilds FTS index',
          evidence: `${neighborUpdate.evidence}; ${incomingUpdate.evidence}`,
          confidence: incomingUpdate.confidence
        },
        reason: 'adds FTS rebuild detail'
      }))
      .mockResolvedValueOnce(makeReconcileToolResponse({
        action: 'SUPERSEDE',
        targetIndex: 0,
        reason: 'port changed from 3001 to 4001'
      }))
      .mockResolvedValueOnce(makeReconcileToolResponse({
        action: 'ADD',
        reason: 'distinct locking mechanism'
      }))

    const res = await handlePostSession({
      hook_event_name: 'SessionEnd',
      session_id: 'reconcile-sess',
      transcript_path: makeTranscript(),
      cwd: '/srv/demo',
      permission_mode: 'default',
      reason: 'prompt_input_exit'
    }, DEFAULT_CONFIG)

    expect(res.skipped).toBe(1) // NOOP
    expect(res.updated).toBe(1) // UPDATE
    expect(res.inserted).toBe(2) // SUPERSEDE + ADD
    expect(res.updatedIds).toEqual(['nbr-update'])
    expect(res.insertedIds).toEqual(['inc-supersede', 'inc-add'])
    expect(mockedUpdate).toHaveBeenCalledWith(
      'nbr-update',
      expect.objectContaining({
        what: 'LanceDB compaction merges fragments, prunes versions >24h, and rebuilds FTS index'
      }),
      DEFAULT_CONFIG,
      expect.any(Object)
    )
    expect(mockedPatch).toHaveBeenCalledWith(
      ['nbr-old'],
      expect.objectContaining({ deprecated: true, supersedingRecordId: 'inc-supersede' }),
      DEFAULT_CONFIG
    )
  })

  it('does NOT fast-path NOOP procedures with updated steps or commands with flipped outcomes, accumulates reconcile tokens, and protects shared-scope projects', async () => {
    const existingProc = {
      id: 'proc-old',
      type: 'procedure' as const,
      name: 'Deploy API',
      steps: ['pnpm build', 'ssh old-host'],
      context: { project: '/srv/demo' },
      project: '/srv/demo',
      scope: 'project' as const,
      embedding: makeVec(4)
    }
    const updatedProc = {
      id: 'proc-new',
      type: 'procedure' as const,
      name: 'Deploy API',
      steps: ['pnpm build', 'ssh new-host'],
      context: { project: '/srv/demo' },
      project: '/srv/demo',
      scope: 'project' as const,
      embedding: makeVec(4)
    }
    const existingCmd = {
      id: 'cmd-old',
      type: 'command' as const,
      command: 'pnpm deploy',
      exitCode: 0,
      outcome: 'success' as const,
      context: { project: '/srv/demo', cwd: '/srv/demo', intent: 'deploy' },
      project: '/srv/demo',
      scope: 'project' as const,
      embedding: makeVec(5)
    }
    const failedCmd = {
      id: 'cmd-new',
      type: 'command' as const,
      command: 'pnpm deploy',
      exitCode: 1,
      outcome: 'failure' as const,
      resolution: 'Must pass --confirm flag now',
      context: { project: '/srv/demo', cwd: '/srv/demo', intent: 'deploy' },
      project: '/srv/demo',
      scope: 'project' as const,
      embedding: makeVec(5)
    }

    mockedExtract.mockResolvedValueOnce({
      records: [updatedProc, failedCmd],
      tokenUsage: { inputTokens: 100, outputTokens: 20, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
    })
    mockedFindSimilar
      .mockResolvedValueOnce([{ record: existingProc, similarity: 0.95 }])
      .mockResolvedValueOnce([{ record: existingCmd, similarity: 0.96 }])
    mockedMessagesCreate
      .mockResolvedValueOnce(makeReconcileToolResponse(
        {
          action: 'UPDATE',
          targetIndex: 0,
          mergedUpdates: { steps: ['pnpm build', 'ssh new-host'] },
          reason: 'host changed'
        },
        { input_tokens: 50, output_tokens: 15 }
      ))
      .mockResolvedValueOnce(makeReconcileToolResponse(
        {
          action: 'SUPERSEDE',
          targetIndex: 0,
          reason: 'command now fails without --confirm'
        },
        { input_tokens: 60, output_tokens: 10 }
      ))

    const res = await handlePostSession({
      hook_event_name: 'SessionEnd',
      session_id: 'reconcile-steps-sess',
      transcript_path: makeTranscript(),
      cwd: '/srv/demo',
      permission_mode: 'default',
      reason: 'prompt_input_exit'
    }, DEFAULT_CONFIG)

    // Both MUST invoke reconciliation LLM instead of fast-pathing!
    expect(mockedMessagesCreate).toHaveBeenCalledTimes(2)
    expect(res.updated).toBe(1)
    expect(res.inserted).toBe(1)
    expect(res.tokenUsage?.inputTokens).toBe(210)
    expect(res.tokenUsage?.outputTokens).toBe(45)

    // buildUpdates must NOT attach incoming.project to environment-scoped records
    const envTarget = createMockDiscoveryRecord({ id: 'env-1', scope: 'environment', project: '' })
    const projIncoming = createMockDiscoveryRecord({ id: 'p-1', scope: 'project', project: '/srv/demo' })
    expect(buildUpdates(envTarget, projIncoming).project).toBeUndefined()
  })

  it('deprecates only the explicit record.supersedes when reconciliation picks a different target', async () => {
    const incoming = createMockDiscoveryRecord({
      id: 'inc-dual',
      what: 'API runs on port 5000',
      where: 'server.ts',
      evidence: 'updated',
      project: '/srv/demo',
      supersedes: 'old-explicit-id',
      embedding: makeVec(6)
    })
    const neighbor = createMockDiscoveryRecord({
      id: 'old-neighbor-id',
      what: 'API runs on port 4000',
      where: 'server.ts',
      evidence: 'stale',
      project: '/srv/demo',
      embedding: makeVec(6)
    })

    mockedExtract.mockResolvedValueOnce({
      records: [incoming],
      tokenUsage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
    })
    mockedFindSimilar.mockResolvedValueOnce([{ record: neighbor, similarity: 0.88 }])
    mockedMessagesCreate.mockResolvedValueOnce(makeReconcileToolResponse({
      action: 'SUPERSEDE',
      targetIndex: 0,
      reason: 'obsolete port'
    }))

    await handlePostSession({
      hook_event_name: 'SessionEnd',
      session_id: 'reconcile-dual-sup',
      transcript_path: makeTranscript(),
      cwd: '/srv/demo',
      permission_mode: 'default',
      reason: 'prompt_input_exit'
    }, DEFAULT_CONFIG)

    expect(mockedPatch).toHaveBeenCalledWith(['old-explicit-id'], expect.objectContaining({ deprecated: true }), DEFAULT_CONFIG)
    expect(mockedPatch).toHaveBeenCalledTimes(1)
  })

  it('inserts a distinct record when an UPDATE verdict has no substantive field changes', async () => {
    const incoming = createMockDiscoveryRecord({
      id: 'inc-empty-update',
      what: 'Existing fact paraphrased',
      where: 'server.ts',
      evidence: 'checked',
      project: '/srv/demo',
      embedding: makeVec(7)
    })
    const crossTypeNeighbor = {
      id: 'warn-neighbor-id',
      type: 'warning' as const,
      avoid: 'Using old endpoint',
      useInstead: 'Use new endpoint',
      reason: 'deprecated',
      severity: 'warning' as const,
      project: '/srv/demo',
      scope: 'project' as const,
      embedding: makeVec(7)
    }

    mockedExtract.mockResolvedValueOnce({
      records: [incoming],
      tokenUsage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
    })
    mockedFindSimilar.mockResolvedValueOnce([{ record: crossTypeNeighbor, similarity: 0.78 }])
    mockedMessagesCreate.mockResolvedValueOnce(makeReconcileToolResponse({
      action: 'UPDATE',
      targetIndex: 0,
      reason: 'covered by warning'
    }))

    const res = await handlePostSession({
      hook_event_name: 'SessionEnd',
      session_id: 'reconcile-empty-upd',
      transcript_path: makeTranscript(),
      cwd: '/srv/demo',
      permission_mode: 'default',
      reason: 'prompt_input_exit'
    }, DEFAULT_CONFIG)

    expect(mockedUpdate).not.toHaveBeenCalled()
    expect(res.updated).toBe(0)
    expect(res.updatedIds).toEqual([])
    expect(res.insertedIds).toEqual([incoming.id])
    expect(res.skipped).toBe(0)
  })
})
