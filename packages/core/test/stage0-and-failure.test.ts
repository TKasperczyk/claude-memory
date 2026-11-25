import { describe, expect, it } from 'vitest'
import {
  TASK_NOTIFICATION_PREFIX,
  extractFailureSignature,
  isProvenTaskNotificationQueuedAttachment,
  isProvenTaskNotificationUserEntry,
  isTrailingBookkeepingEntry,
  isTrivialPrompt,
  lookupFailureMemoriesCore,
  type ErrorRecord,
  type HybridSearchResult,
  type MemoryStore
} from '../src/index.js'

describe('Stage-0 gating & provenance predicates', () => {
  it('filters trivial confirmations, empty prompts, image placeholders, and bare slash commands', () => {
    expect(isTrivialPrompt('')).toBe(true)
    expect(isTrivialPrompt('   ')).toBe(true)
    expect(isTrivialPrompt('ok go ahead')).toBe(true)
    expect(isTrivialPrompt('looks good, option 2')).toBe(true)
    expect(isTrivialPrompt('[Image #1] [Image #2]')).toBe(true)
    expect(isTrivialPrompt('/help')).toBe(true)
  })

  it('preserves prompts containing code, paths, URLs, flags, or technical queries', () => {
    expect(isTrivialPrompt('fix `src/lib/retrieval.ts`')).toBe(false)
    expect(isTrivialPrompt('check https://127.0.0.1:1234/v1')).toBe(false)
    expect(isTrivialPrompt('run pnpm test --run')).toBe(false)
    expect(isTrivialPrompt('why does LanceDB fail on lock contention?')).toBe(false)
  })

  it('verifies task-notification transcript provenance predicates', () => {
    const prompt = `${TASK_NOTIFICATION_PREFIX}done</task-notification>`
    expect(
      isProvenTaskNotificationUserEntry(
        {
          type: 'user',
          isSidechain: false,
          isMeta: false,
          origin: { kind: 'task-notification' },
          promptSource: 'system',
          message: { role: 'user', content: prompt }
        },
        prompt
      )
    ).toBe(true)

    expect(
      isProvenTaskNotificationQueuedAttachment(
        {
          type: 'attachment',
          attachment: {
            type: 'queued_command',
            commandMode: 'task-notification',
            origin: { kind: 'task-notification' },
            humanTurn: false,
            prompt
          }
        },
        prompt
      )
    ).toBe(true)

    expect(isTrailingBookkeepingEntry({ type: 'queue-operation' })).toBe(true)
    expect(isTrailingBookkeepingEntry({ type: 'attachment', attachment: { type: 'queued_command' } })).toBe(false)
  })
})

describe('failure lookup core', () => {
  it('extracts failure signatures and skips benign non-technical failures', () => {
    expect(
      extractFailureSignature({
        tool_name: 'Bash',
        tool_input: { command: 'rm -rf dist' },
        error: 'Permission for this command was denied'
      })
    ).toBeNull()

    const sig = extractFailureSignature({
      tool_name: 'Bash',
      tool_input: { command: 'sqlite3 /tmp/app.db "SELECT 1"' },
      error: 'Error: SQLITE_BUSY database is locked'
    })
    expect(sig).not.toBeNull()
    expect(sig?.errorCodes.has('sqlite_busy')).toBe(true)
    expect(sig?.distinctiveTokens.has('locked')).toBe(true)
  })

  it('scores BM25 matches via mock MemoryStore and respects suppressedIds', async () => {
    const recMatched: ErrorRecord = {
      id: 'err-sqlite-busy',
      type: 'error',
      errorText: 'SQLITE_BUSY database is locked during migration',
      resolution: 'Enable WAL mode and retry with busy_timeout=5000',
      project: '/workspace/app',
      scope: 'project',
      context: {}
    }
    const recSuppressed: ErrorRecord = {
      ...recMatched,
      id: 'err-suppressed'
    }

    const fakeHits: HybridSearchResult[] = [
      { record: recMatched, score: 2.0, similarity: 0, keywordMatch: true, bm25Score: 3.2 },
      { record: recSuppressed, score: 2.5, similarity: 0, keywordMatch: true, bm25Score: 4.5 }
    ]

    const store = {
      bm25Search: async () => fakeHits
    } as unknown as MemoryStore

    const result = await lookupFailureMemoriesCore(
      {
        payload: {
          tool_name: 'Bash',
          tool_input: { command: 'sqlite3 app.db' },
          error: 'SQLITE_BUSY: database is locked'
        },
        project: '/workspace/app',
        suppressedIds: new Set(['err-suppressed'])
      },
      store,
      { now: () => 1000 }
    )

    expect(result.records.map(r => r.id)).toEqual(['err-sqlite-busy'])
    expect(result.context).toContain('<known-failure-matches>')
    expect(result.context).toContain('WAL mode')
    expect(result.durationMs).toBe(0)
  })
})
