import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { EMBEDDING_DIM, type CommandRecord, type TokenUsage } from '../src/lib/types.js'
import { handlePostSession, buildUpdates } from '../src/hooks/post-session.js'
import { coerceExtractionResult, extractRecords } from '../src/lib/extract.js'
import { findSimilar, getRecord, insertRecord, patchRecordsByIds, updateRecord } from '../src/lib/lancedb.js'
import { DEFAULT_CONFIG } from '../src/lib/types.js'
import { TEST_PROJECT } from './config.js'
import { cleanupTempFiles, createMockCommandRecord, createMockTranscript } from './helpers.js'

process.env.CC_MEMORIES_SETTING_EXTRACTION_MIN_TOKENS = '0'

vi.mock('../src/lib/extract.js', async () => {
  const actual = await vi.importActual<typeof import('../src/lib/extract.js')>('../src/lib/extract.js')
  return {
    ...actual,
    extractRecords: vi.fn()
  }
})

vi.mock('../src/lib/lancedb.js', () => ({
  buildEmbeddingInput: vi.fn(() => ''),
  escapeFilterValue: vi.fn((value: string) => value.replace(/'/g, "''")),
  findSimilar: vi.fn(),
  getRecord: vi.fn(),
  insertRecord: vi.fn(),
  patchRecordsByIds: vi.fn(),
  updateRecord: vi.fn()
}))

const mockedExtractRecords = vi.mocked(extractRecords)
const mockedFindSimilar = vi.mocked(findSimilar)
const mockedGetRecord = vi.mocked(getRecord)
const mockedInsertRecord = vi.mocked(insertRecord)
const mockedPatchRecordsByIds = vi.mocked(patchRecordsByIds)
const mockedUpdateRecord = vi.mocked(updateRecord)

function makeEmbedding(index: number): number[] {
  const embedding = new Array<number>(EMBEDDING_DIM).fill(0)
  embedding[index] = 1
  return embedding
}

function emptyUsage(): TokenUsage {
  return {
    inputTokens: 0,
    outputTokens: 0,
    cacheCreationInputTokens: 0,
    cacheReadInputTokens: 0
  }
}

describe('supersedes wiring', () => {
  beforeEach(() => {
    mockedExtractRecords.mockReset()
    mockedFindSimilar.mockReset()
    mockedGetRecord.mockReset()
    mockedInsertRecord.mockReset()
    mockedPatchRecordsByIds.mockReset()
    mockedUpdateRecord.mockReset()
    mockedFindSimilar.mockResolvedValue([])
    mockedGetRecord.mockImplementation(async (id: string) => createMockCommandRecord({ id }))
    mockedInsertRecord.mockResolvedValue(undefined)
    mockedPatchRecordsByIds.mockResolvedValue(1)
    mockedUpdateRecord.mockResolvedValue(true)
  })

  it('preserves incoming supersedes on dedup updates', () => {
    const existing = createMockCommandRecord({ command: 'pnpm build' })
    const incoming = createMockCommandRecord({ command: 'pnpm build', supersedes: 'old-id' })

    expect(buildUpdates(existing, incoming).supersedes).toBe('old-id')
  })

  it('does not copy incoming supersedes when it points to the dedup-matched record', () => {
    const existing = createMockCommandRecord({ command: 'pnpm build' })
    const incoming = createMockCommandRecord({ command: 'pnpm build', supersedes: existing.id })

    expect(buildUpdates(existing, incoming).supersedes).toBeUndefined()
  })

  it('coerces supersedes when the target was shown in prior knowledge', () => {
    const targetId = 'old-memory-id'
    const records = coerceExtractionResult({
      records: [{
        type: 'discovery',
        what: 'New API behavior',
        where: 'SDK docs',
        evidence: 'The newer endpoint replaces the old behavior.',
        confidence: 'verified',
        sourceExcerpt: 'SDK docs discussion',
        supersedes: targetId
      }]
    }, {
      sessionId: 'coerce-session',
      cwd: TEST_PROJECT,
      project: TEST_PROJECT,
      injectedMemories: [{ id: targetId, type: 'discovery', snippet: 'Old API behavior', injectedAt: 1000 }]
    })

    expect(records).toHaveLength(1)
    expect(records[0].supersedes).toBe(targetId)
  })

  it('marks superseded records deprecated after extracted replacement is stored', async () => {
    const oldRecord = createMockCommandRecord({
      command: 'old-command',
      embedding: makeEmbedding(0),
      deprecated: false
    })

    const replacement: CommandRecord = createMockCommandRecord({
      command: 'new-command',
      supersedes: oldRecord.id,
      embedding: makeEmbedding(0),
      deprecated: false
    })
    mockedExtractRecords.mockResolvedValueOnce({ records: [replacement], tokenUsage: emptyUsage() })

    const transcriptPath = createMockTranscript([
      { type: 'user', message: { role: 'user', content: 'replace old command' } },
      { type: 'assistant', message: { role: 'assistant', content: 'done' } }
    ])

    const result = await handlePostSession({
      hook_event_name: 'SessionEnd',
      session_id: 'supersedes-session',
      transcript_path: transcriptPath,
      cwd: TEST_PROJECT,
      reason: 'prompt_input_exit'
    }, DEFAULT_CONFIG)

    expect(result.inserted).toBe(1)
    expect(result.updated).toBe(0)
    expect(result.supersedesMissing).toBe(0)
    expect(mockedFindSimilar).toHaveBeenCalledWith(
      replacement,
      expect.any(Number),
      expect.any(Number),
      DEFAULT_CONFIG,
      `id <> '${oldRecord.id}'`,
      expect.anything()
    )
    expect(mockedInsertRecord).toHaveBeenCalledWith(
      expect.objectContaining({ id: replacement.id, supersedes: oldRecord.id }),
      DEFAULT_CONFIG,
      expect.anything()
    )
    expect(mockedPatchRecordsByIds).toHaveBeenCalledWith(
      [oldRecord.id],
      expect.objectContaining({
        deprecated: true,
        deprecatedAt: expect.any(Number),
        supersedingRecordId: replacement.id,
        deprecatedReason: `extraction:superseded-by:${replacement.id}`
      }),
      DEFAULT_CONFIG
    )
  })
})

afterEach(() => {
  cleanupTempFiles()
})
