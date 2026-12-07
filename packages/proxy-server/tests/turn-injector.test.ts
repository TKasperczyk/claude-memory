import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'bun:test'
import { NamespaceDbPool, openNamespaceDatabase } from '../src/db.js'
import { analyzeGeminiRequest } from '../src/gemini-parser.js'
import { extractEventsFromObservePayload } from '../src/session-wire-mapper.js'
import { SqliteSessionObserverStore } from '../src/store-adapter.js'
import {
  SessionInjectionStore,
  advanceCompactionEpochForSession,
  type CompactionEvent,
  type SessionInjectionRepo,
  type StoredInjectionRow
} from '../src/turn-injector.js'
import { GEMINI_MEMORY_CONTEXT_FIELD, extractCompactObserveSnapshot, extractGeminiResponse } from '../src/wire-utils.js'
import {
  GEMINI_COMMAND,
  GEMINI_COMPACTION_PROMPT,
  GEMINI_FAILURE_OUTPUT,
  GEMINI_PATH,
  GEMINI_SESSION,
  geminiBody,
  geminiCall,
  geminiResult,
  geminiUser
} from './gemini-fixture.js'

const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cm-proxy-injector-test-'))
  tempDirs.push(dir)
  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

describe('Gemini turn injection', () => {
  it('returns the persisted winner when two prepares commit different text for the same turn', async () => {
    const { db } = openNamespaceDatabase(makeTempDir(), 'gemini_commit_race')
    try {
      const store = new SessionInjectionStore()
      const user = geminiUser('Run the checks')
      const call = { role: 'model', parts: [geminiCall()] }
      const result = { role: 'model', parts: [geminiResult()] }
      const prepare = (contents: Array<Record<string, unknown>>) => store.prepareTurn({
        db, provider: 'google', path: GEMINI_PATH, headers: {}, rawBody: JSON.stringify(geminiBody(contents))
      })
      const first = await prepare([user])
      const priorKnowledge = '<prior-knowledge>Existing prefix</prior-knowledge>'
      store.commitInjection({ db, ctx: first, kind: 'prompt', injectedText: priorKnowledge, memoryIds: ['first'] })
      const contents = [user, call, result]
      const [winnerCtx, loserCtx] = await Promise.all([prepare(contents), prepare(contents)])
      expect(loserCtx.alreadyAnchoredCurrentTurn).toBe(false)
      const suppression = { enabled: true, windowSize: 5 }
      const winnerIds = ['winner']
      const winner = store.commitInjection({
        db, ctx: winnerCtx, kind: 'failure', suppression,
        injectedText: '<known-failure-matches>Winning prefix</known-failure-matches>', memoryIds: winnerIds
      })
      const loser = store.commitInjection({
        db, ctx: loserCtx, kind: 'failure', suppression,
        injectedText: '<known-failure-matches>Losing prefix</known-failure-matches>', memoryIds: ['loser']
      })
      expect(winner.body).toContain(priorKnowledge)
      expect(loser).toMatchObject({ kind: 'replay', modified: true, body: winner.body, injectedIds: winnerIds, injectedCount: 1 })
      const replay = await prepare(contents)
      expect(store.recordNoopOrReplay({ db, ctx: replay }).body).toBe(winner.body)
      const session = db.query('SELECT recently_injected_ids_json, injected_memories_json FROM active_sessions').get()
      expect(session?.recently_injected_ids_json).toBe(JSON.stringify(winnerIds))
      expect(session?.injected_memories_json).not.toContain('loser')
    } finally {
      db.close(false)
    }
  })

  it('keeps numeric tool data clean in snapshots and stable in anonymous failure anchors', async () => {
    const { db } = openNamespaceDatabase(makeTempDir(), 'gemini_numeric_failure')
    try {
      const numericText = '{"ratio":1.20e-2,"unsafe":9007199254740993}'
      const marker = 'numeric-fixture'
      const call = geminiCall()
      const rawBody = JSON.stringify(geminiBody([
        geminiUser('Run the checks'),
        { role: 'model', parts: [{ functionCall: { ...call.functionCall, args: { CommandLine: [GEMINI_COMMAND, marker] } } }] },
        { role: 'model', parts: [{ functionResponse: { name: 'run_command', response: { error: marker } } }] }
      ])).replaceAll(JSON.stringify(marker), numericText)
      const store = new SessionInjectionStore()
      const prepare = () => store.prepareTurn({ db, provider: 'google', path: GEMINI_PATH, headers: {}, rawBody })
      const first = await prepare()
      const second = await prepare()
      expect(first.failure?.anchorKey).toMatch(/^tool:anonymous:/)
      expect(second.failure?.anchorKey).toBe(first.failure?.anchorKey)
      expect(first.failure?.errorText).toBe(JSON.stringify(JSON.parse(numericText)))
      const snapshot = extractCompactObserveSnapshot(first.wire!, first.parsedBody, GEMINI_PATH)!
      expect(snapshot.requestBody).toMatchObject({
        contents: [
          { role: 'user' },
          { parts: [{ functionCall: { args: { CommandLine: [GEMINI_COMMAND, JSON.parse(numericText)] } } }] },
          { parts: [{ functionResponse: { response: { output: first.failure?.errorText, isError: true } } }] }
        ]
      })
      expect(JSON.stringify(snapshot.requestBody)).not.toContain('__ai_proxy_number_')
      const numericGuidance = '<known-failure-matches>Persist numeric tool guidance</known-failure-matches>'
      const injected = store.commitInjection({
        db, ctx: first, kind: 'failure', injectedText: numericGuidance, memoryIds: ['numeric']
      })
      expect(injected.body).toContain(numericText)
      expect(injected.body).toContain(
        `"ratio":1.20e-2,"unsafe":9007199254740993,"_claudeMemoryContext":${JSON.stringify(numericGuidance)}`
      )
      const injectedParsed = JSON.parse(injected.body!)
      expect(injectedParsed.contents[2].parts).toHaveLength(1)
      expect(injectedParsed.contents[2].parts[0].functionResponse.response.error[GEMINI_MEMORY_CONTEXT_FIELD]).toBe(
        numericGuidance
      )
      const reanalyzed = analyzeGeminiRequest({ path: GEMINI_PATH, headers: {}, body: injectedParsed })
      expect(reanalyzed.failure?.anchorKey).toBe(first.failure?.anchorKey)
      expect(reanalyzed.failure?.errorText).toBe(first.failure?.errorText)
      expect(extractCompactObserveSnapshot(reanalyzed, injectedParsed, GEMINI_PATH)?.requestBody).toEqual(snapshot.requestBody)
    } finally {
      db.close(false)
    }
  })

  it('preserves the original wire bytes around prompt and model-role failure injections across replay', async () => {
    const root = makeTempDir()
    const namespace = 'gemini_replay'
    const store = new SessionInjectionStore()
    const priorKnowledge = '<prior-knowledge>Configure WAL</prior-knowledge>'
    const knownFailure = '<known-failure-matches>Retry after releasing lock</known-failure-matches>'
    const prompt = geminiUser('Check the WAL lock configuration')
    const call = {
      role: 'model',
      parts: [
        { thought: true, thoughtSignature: 'signed', text: 'private' },
        { ...geminiCall(), thoughtSignature: 'opaque-signature' },
        { inlineData: { mimeType: 'image/png', data: 'data' } }
      ]
    }
    const result = { role: 'model', parts: [geminiResult()] }
    const encode = (contents: Array<Record<string, unknown>>) =>
      JSON.stringify(geminiBody(contents), null, 2)
        .replace('Check the WAL', 'Check the \\u0057AL')
        .replace('"temperature": 1', '"temperature": 1.00')
        .replace('"data": "data"', '"data": "data", "numeric": 9007199254740993')

    const first = openNamespaceDatabase(root, namespace)
    const params = { provider: 'google', path: GEMINI_PATH, headers: {} } as const
    try {
      const body = encode([prompt])
      const ctx = await store.prepareTurn({ db: first.db, ...params, rawBody: body })
      const fresh = store.commitInjection({
        db: first.db, ctx, kind: 'prompt', injectedText: priorKnowledge, memoryIds: ['gemini-prompt']
      })
      expect(fresh.body).toBe(body.replace('</USER_REQUEST>', `</USER_REQUEST>\\n\\n${priorKnowledge}`))
    } finally {
      first.db.close(false)
    }

    const { db } = openNamespaceDatabase(root, namespace)
    try {
      const rawBody = encode([prompt, call, result])
      const ctx = await store.prepareTurn({ db, ...params, rawBody })
      expect(ctx.kind).toBe('failure')
      expect(ctx.replayedIds).toEqual(['gemini-prompt'])
      const injected = store.commitInjection({ db, ctx, kind: 'failure', injectedText: knownFailure, memoryIds: ['gemini-failure'] })
      expect(injected.body?.replace(`\\n\\n${priorKnowledge}`, '')
        .replace(`\\n\\n${knownFailure}`, '')).toBe(rawBody)
      const parsed = JSON.parse(injected.body!)
      expect(parsed.contents[2]).toEqual({
        role: 'model',
        parts: [{
          functionResponse: {
            name: 'run_command',
            response: { output: `${GEMINI_FAILURE_OUTPUT}\n\n${knownFailure}` }
          }
        }]
      })

      const retry = await store.prepareTurn({ db, ...params, rawBody, mode: 'replay_only' })
      expect(store.recordNoopOrReplay({ db, ctx: retry }).body).toBe(injected.body)
      const next = await store.prepareTurn({ db, ...params, rawBody: encode([prompt, call, result, geminiUser('What changed?')]) })
      const replay = store.recordNoopOrReplay({ db, ctx: next })
      expect(next.replayedIds).toEqual(['gemini-prompt', 'gemini-failure'])
      expect(JSON.parse(replay.body!).contents.slice(0, 3)).toEqual(parsed.contents)
      // Re-analyzing already-injected bytes stays idempotent and keeps observe cursors invariant.
      const rePrepared = await store.prepareTurn({ db, ...params, rawBody: injected.body!, mode: 'replay_only' })
      expect(store.recordNoopOrReplay({ db, ctx: rePrepared }).modified).toBe(false)
      const preObs = extractEventsFromObservePayload(
        { provider: 'google', path: GEMINI_PATH, sessionId: GEMINI_SESSION, namespace, requestBody: rawBody },
        { existingEventCount: 0, nowMs: 1000 }
      )
      const postObs = extractEventsFromObservePayload(
        { provider: 'google', path: GEMINI_PATH, sessionId: GEMINI_SESSION, namespace, requestBody: injected.body! },
        { existingEventCount: 0, nowMs: 1000 }
      )
      expect(postObs.ingestCursor).toEqual(preObs.ingestCursor)
      expect(postObs.events).toEqual(preObs.events)
    } finally {
      db.close(false)
    }
  })

  it('skips failure injection for an ambiguous parallel tool batch', async () => {
    const { db } = openNamespaceDatabase(makeTempDir(), 'gemini_ambiguous')
    try {
      const contents = [
        geminiUser('Run the checks'),
        { role: 'model', parts: [geminiCall(), geminiCall('echo unrelated')] },
        { role: 'model', parts: [geminiResult(), geminiResult()] }
      ]
      const store = new SessionInjectionStore()
      const ctx = await store.prepareTurn({
        db, provider: 'google', path: GEMINI_PATH, headers: {}, rawBody: JSON.stringify(geminiBody(contents))
      })
      expect(ctx.failure).toBeUndefined()
      expect(store.recordNoopOrReplay({ db, ctx }).modified).toBe(false)
    } finally {
      db.close(false)
    }
  })

  it('replays the old epoch for compaction and advances once for the summary, even with an identical prompt', async () => {
    const { db } = openNamespaceDatabase(makeTempDir(), 'gemini_compaction')
    try {
      const user = geminiUser('Check database settings')
      const store = new SessionInjectionStore()
      const prepare = (contents: Array<Record<string, unknown>>, mode?: 'compaction') => store.prepareTurn({
        db, provider: 'google', path: GEMINI_PATH, headers: {}, rawBody: JSON.stringify(geminiBody(contents)), mode
      })
      const first = await prepare([user])
      const injectedText = '<prior-knowledge>before compaction</prior-knowledge>'
      store.commitInjection({ db, ctx: first, kind: 'prompt', injectedText, memoryIds: ['pre-compact'] })

      const compact = { role: 'user', parts: [{ text: GEMINI_COMPACTION_PROMPT }] }
      for (const ctx of [await prepare([user, compact]), await prepare([user], 'compaction')]) {
        expect(ctx).toMatchObject({ kind: 'compaction', compactionEpoch: 0, replayedIds: ['pre-compact'] })
      }

      const summary = { role: 'user', parts: [{ text: '<CONTEXT_SUMMARY>New prefix</CONTEXT_SUMMARY>' }] }
      const post = await prepare([summary, user])
      expect(post).toMatchObject({ kind: 'prompt', compactionEpoch: 1, compacted: true, replayedIds: [] })
      expect(post.compactionEvent?.reason).toBe('explicit')
      expect(await prepare([summary, user])).toMatchObject({ compactionEpoch: 1, compacted: false })
      const newInjection = '<prior-knowledge>after compaction</prior-knowledge>'
      store.commitInjection({ db, ctx: post, kind: 'prompt', injectedText: newInjection, memoryIds: ['post-compact'] })
      const later = await prepare([summary, user, geminiUser('Check the rest')])
      store.commitInjection({ db, ctx: later, kind: 'prompt', injectedText: newInjection, memoryIds: ['later'] })
      const rewind = await prepare([summary, user])
      expect(rewind).toMatchObject({ compactionEpoch: 1, compacted: false, replayedIds: ['post-compact'], prunedAnchorCount: 1 })
    } finally {
      db.close(false)
    }
  })

  it('detects an implicit compaction from a progress drop even without stored anchors', async () => {
    const { db } = openNamespaceDatabase(makeTempDir(), 'gemini_progress_drop')
    try {
      const store = new SessionInjectionStore()
      const prepare = (text: string) => store.prepareTurn({
        db, provider: 'google', path: GEMINI_PATH, headers: {}, rawBody: JSON.stringify(geminiBody([geminiUser(text)]))
      })
      store.recordNoopOrReplay({ db, ctx: await prepare('Investigate '.repeat(200)) })
      const after = await prepare('Continue from here')
      expect(after).toMatchObject({ compactionEpoch: 1, compactionEvent: { reason: 'progress_drop' } })
    } finally {
      db.close(false)
    }
  })

  it('places nested failure guidance across response shapes and preserves replay, snapshot, and observe invariance', async () => {
    const knownFailure = '<known-failure-matches>\n- Check lock timeout\n</known-failure-matches>'
    const cases: Array<{
      name: string
      response: Record<string, unknown>
      assertInjected: (response: Record<string, unknown>) => void
    }> = [
      {
        name: 'string_output_and_error',
        response: { output: 'stdout line', error: 'EACCES' },
        assertInjected: r => {
          expect(r.output).toBe(`stdout line\n\n${knownFailure}`)
          expect(r.error).toBe('EACCES')
        }
      },
      {
        name: 'empty_output_prefers_string_error',
        response: { output: '', error: 'EACCES' },
        assertInjected: r => {
          expect(r.output).toBe('')
          expect(r.error).toBe(`EACCES\n\n${knownFailure}`)
        }
      },
      {
        name: 'empty_output_with_is_error',
        response: { output: '', isError: true },
        assertInjected: r => {
          expect(r.output).toBe(`\n\n${knownFailure}`)
        }
      },
      {
        name: 'object_error_keeps_fields',
        response: { error: { message: 'EACCES', code: 13 } },
        assertInjected: r => {
          expect(r.error).toEqual({ message: 'EACCES', code: 13, [GEMINI_MEMORY_CONTEXT_FIELD]: knownFailure })
          expect('output' in r).toBe(false)
        }
      },
      {
        name: 'object_output_with_is_error',
        response: { output: { stderr: 'boom' }, isError: true },
        assertInjected: r => {
          expect(r.output).toEqual({ stderr: 'boom', [GEMINI_MEMORY_CONTEXT_FIELD]: knownFailure })
        }
      },
      {
        name: 'exit_code_only_uses_response_root',
        response: { exitCode: 1 },
        assertInjected: r => {
          expect(r).toEqual({ exitCode: 1, [GEMINI_MEMORY_CONTEXT_FIELD]: knownFailure })
        }
      },
      {
        name: 'details_without_output_or_error_uses_response_root',
        response: { isError: true, details: 'EACCES' },
        assertInjected: r => {
          expect(r).toEqual({ isError: true, details: 'EACCES', [GEMINI_MEMORY_CONTEXT_FIELD]: knownFailure })
        }
      }
    ]

    for (const tc of cases) {
      const { db } = openNamespaceDatabase(makeTempDir(), `gemini_shape_${tc.name}`)
      try {
        const store = new SessionInjectionStore()
        const rawBody = JSON.stringify(geminiBody([
          geminiUser('Run checks'),
          { role: 'model', parts: [geminiCall()] },
          { role: 'model', parts: [{ functionResponse: { name: 'run_command', response: tc.response } }] }
        ]))
        const ctx = await store.prepareTurn({ db, provider: 'google', path: GEMINI_PATH, headers: {}, rawBody })
        expect(ctx.kind).toBe('failure')
        const preSnapshot = extractCompactObserveSnapshot(ctx.wire!, ctx.parsedBody, GEMINI_PATH)!
        const preObs = extractEventsFromObservePayload(
          { provider: 'google', path: GEMINI_PATH, sessionId: GEMINI_SESSION, namespace: `gemini_shape_${tc.name}`, requestBody: rawBody },
          { existingEventCount: 0, nowMs: 1000 }
        )

        const injected = store.commitInjection({
          db, ctx, kind: 'failure', injectedText: knownFailure, memoryIds: [`mem-${tc.name}`]
        })
        expect(injected.modified).toBe(true)
        const injectedParsed = JSON.parse(injected.body!)
        expect(injectedParsed.contents[2].role).toBe('model')
        expect(injectedParsed.contents[2].parts).toHaveLength(1)
        tc.assertInjected(injectedParsed.contents[2].parts[0].functionResponse.response)

        // Retry from original bytes produces the exact same wire body.
        const retry = await store.prepareTurn({ db, provider: 'google', path: GEMINI_PATH, headers: {}, rawBody, mode: 'replay_only' })
        expect(store.recordNoopOrReplay({ db, ctx: retry }).body).toBe(injected.body)

        // Re-analysis of already-injected bytes preserves anonymous ID, errorText, snapshot, and observe cursor.
        const postWire = analyzeGeminiRequest({ path: GEMINI_PATH, headers: {}, body: injectedParsed })
        expect(postWire.failure?.anchorKey).toBe(ctx.failure?.anchorKey)
        expect(postWire.failure?.toolUseId).toBe(ctx.failure?.toolUseId)
        expect(postWire.failure?.errorText).toBe(ctx.failure?.errorText)
        expect(extractCompactObserveSnapshot(postWire, injectedParsed, GEMINI_PATH)?.requestBody).toEqual(preSnapshot.requestBody)
        const postObs = extractEventsFromObservePayload(
          { provider: 'google', path: GEMINI_PATH, sessionId: GEMINI_SESSION, namespace: `gemini_shape_${tc.name}`, requestBody: injected.body! },
          { existingEventCount: 0, nowMs: 1000 }
        )
        expect(postObs.ingestCursor).toEqual(preObs.ingestCursor)
        expect(postObs.events).toEqual(preObs.events)

        const rePrepared = await store.prepareTurn({
          db, provider: 'google', path: GEMINI_PATH, headers: {}, rawBody: injected.body!, mode: 'replay_only'
        })
        expect(store.recordNoopOrReplay({ db, ctx: rePrepared }).modified).toBe(false)
      } finally {
        db.close(false)
      }
    }
  })

  it('anchors parallel failed functionResponses independently in one content and skips unsupported or ambiguous edits', async () => {
    const { db } = openNamespaceDatabase(makeTempDir(), 'gemini_parallel_and_skips')
    try {
      const store = new SessionInjectionStore()
      const user = geminiUser('Run both commands')
      const call1 = geminiCall('cargo test a', 'call_a')
      const call2 = geminiCall('cargo test b', 'call_b')
      const fail1 = geminiResult('Output:\nerr A\nCommand exited with code 1.', 'call_a')
      const fail2 = geminiResult('Output:\nerr B\nCommand exited with code 1.', 'call_b')
      const matchA = '<known-failure-matches>Fix A</known-failure-matches>'
      const matchB = '<known-failure-matches>Fix B</known-failure-matches>'

      // Turn 1: first failure arrives and commits against call_a.
      const turn1Raw = JSON.stringify(geminiBody([user, { role: 'model', parts: [call1] }, { role: 'model', parts: [fail1] }]))
      const ctx1 = await store.prepareTurn({ db, provider: 'google', path: GEMINI_PATH, headers: {}, rawBody: turn1Raw })
      store.commitInjection({ db, ctx: ctx1, kind: 'failure', injectedText: matchA, memoryIds: ['mem-a'] })

      // Turn 2: both failed functionResponses share one model content block; each lands in its own response.
      const combinedRaw = JSON.stringify(geminiBody([
        user,
        { role: 'model', parts: [call1, call2] },
        { role: 'model', parts: [fail1, fail2] }
      ]))
      const ctx2 = await store.prepareTurn({ db, provider: 'google', path: GEMINI_PATH, headers: {}, rawBody: combinedRaw })
      expect(ctx2.kind).toBe('failure')
      expect(ctx2.failure?.toolUseId).toBe('call_b')
      expect(ctx2.replayedIds).toEqual(['mem-a'])
      const committed = store.commitInjection({ db, ctx: ctx2, kind: 'failure', injectedText: matchB, memoryIds: ['mem-b'] })
      const parsed = JSON.parse(committed.body!)
      expect(parsed.contents[2].parts).toHaveLength(2)
      expect(parsed.contents[2].parts[0].functionResponse.response.output).toBe(
        `${fail1.functionResponse.response.output}\n\n${matchA}`
      )
      expect(parsed.contents[2].parts[1].functionResponse.response.output).toBe(
        `${fail2.functionResponse.response.output}\n\n${matchB}`
      )

      // Unsupported response shapes and ambiguous wrapper text skip cleanly without mutating body.
      for (const [label, fnResp, injectedText] of [
        ['numeric_error', { name: 'run_command', id: 'skip_1', response: { error: 500 } }, matchA],
        ['occupied_reserved', { name: 'run_command', id: 'skip_2', response: { exitCode: 1, [GEMINI_MEMORY_CONTEXT_FIELD]: 'existing' } }, matchA],
        ['missing_response', { name: 'run_command', id: 'skip_3', isError: true }, matchA],
        ['untagged_on_string', geminiResult(undefined, 'skip_4').functionResponse, 'untagged plain text'],
        ['nested_close_tag', geminiResult(undefined, 'skip_5').functionResponse, '<known-failure-matches>a</known-failure-matches>b</known-failure-matches>']
      ] as const) {
        const raw = JSON.stringify(geminiBody([
          user,
          { role: 'model', parts: [geminiCall('echo fail', label)] },
          { role: 'model', parts: [{ functionResponse: { ...fnResp, id: label } }] }
        ]))
        const ctx = await store.prepareTurn({ db, provider: 'google', path: GEMINI_PATH, headers: {}, rawBody: raw })
        expect(ctx.kind).toBe('failure')
        const res = store.commitInjection({ db, ctx, kind: 'failure', injectedText, memoryIds: [`skip-${label}`] })
        expect(res.modified).toBe(false)
      }

      // Pre-existing unwrapped _claudeMemoryContext tool data is preserved by extraction.
      expect(extractGeminiResponse({
        name: 'run_command',
        response: { error: { code: 13, [GEMINI_MEMORY_CONTEXT_FIELD]: 'tool-owned diagnostic' } }
      })).toEqual({
        outputText: '{"code":13,"_claudeMemoryContext":"tool-owned diagnostic"}',
        isError: true
      })

      // Injected exit-code line inside a successful output never flips isError to true.
      const cleanSuccess = extractGeminiResponse({
        name: 'run_command',
        response: {
          output: 'Output:\nCommand exited with code 0.\n\n<known-failure-matches>\nCommand exited with code 7.\n</known-failure-matches>'
        }
      })
      expect(cleanSuccess).toEqual({ outputText: 'Output:\nCommand exited with code 0.', isError: false })
    } finally {
      db.close(false)
    }
  })
})

function buildAnthropicRaw(
  sessionId: string,
  messages: Array<Record<string, unknown>>,
  extraFields: Record<string, unknown> = {}
): { headers: Record<string, string>; rawBody: string } {
  const body = {
    model: 'claude-sonnet-4-5',
    max_tokens: 4096,
    stream: true,
    metadata: { user_id: JSON.stringify({ session_id: sessionId }) },
    tools: [
      {
        name: 'Bash',
        description: 'Run command',
        input_schema: { type: 'object', properties: { command: { type: 'string' } } },
        cache_control: { type: 'ephemeral', ttl: '1h' }
      }
    ],
    system: [
      { type: 'text', text: 'You are Claude Code.' },
      {
        type: 'text',
        text: '<env>\nPrimary working directory: /Users/dev/work/app\n</env>',
        cache_control: { type: 'ephemeral', ttl: '1h' }
      }
    ],
    messages,
    ...extraFields
  }
  return {
    headers: {
      'x-app': 'cli',
      'user-agent': 'claude-cli/2.1.316 (external, cli)',
      'x-claude-code-session-id': sessionId,
      'x-claude-code-request-class': 'main'
    },
    rawBody: JSON.stringify(body)
  }
}

function buildCodexRaw(
  sessionId: string,
  input: Array<Record<string, unknown>>,
  opts: { previousResponseId?: string; requestKind?: string } = {}
): { headers: Record<string, string>; rawBody: string } {
  const body = {
    model: 'gpt-5.3-codex',
    stream: true,
    store: false,
    prompt_cache_key: sessionId,
    instructions: 'You are Codex.',
    tools: [{ type: 'function', name: 'shell' }],
    text: { format: { type: 'text' } },
    input,
    ...(opts.previousResponseId ? { previous_response_id: opts.previousResponseId } : {})
  }
  return {
    headers: {
      'session-id': sessionId,
      'x-codex-turn-metadata': JSON.stringify({
        request_kind: opts.requestKind ?? 'turn',
        agent_name: '/root'
      })
    },
    rawBody: JSON.stringify(body)
  }
}

describe('turn-injector.ts — SessionInjectionStore replay, disambiguation, compaction & lossless JSON', () => {
  it('replays Anthropic multi-turn history byte-identically across DB reopen while preserving cache_control and lossless numbers', async () => {
    const root = makeTempDir()
    const ns = 'replay_anthro'
    const sid = 'sess-anthro-1'
    let now = 10_000
    const store = new SessionInjectionStore({ clock: { now: () => now } })

    const { db } = openNamespaceDatabase(root, ns)
    let turn1InjectedMsg0Text = ''
    try {
      // Turn 1 with lossless edge-case numbers in rawBody
      const t1 = buildAnthropicRaw(sid, [
        {
          role: 'user',
          content: [
            { type: 'text', text: '<system-reminder>ignored</system-reminder>' },
            { type: 'text', text: 'How do we run migrations?', cache_control: { type: 'ephemeral', ttl: '1h' } }
          ]
        }
      ])
      const rawWithLossless = t1.rawBody.slice(0, -1) + ',"x_big":9007199254740993,"x_neg_zero":-0,"x_dec":1.00,"x_sci":1e-7}'

      const ctx1 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t1.headers,
        sessionId: sid,
        rawBody: rawWithLossless
      })
      expect(ctx1.kind).toBe('prompt')
      const res1 = store.commitInjection({
        db,
        ctx: ctx1,
        injectedText: '<prior-knowledge>\nRun bun migrate\n</prior-knowledge>',
        memoryIds: ['mem-1'],
        kind: 'prompt'
      })
      expect(res1.modified).toBe(true)
      expect(res1.injectedIds).toEqual(['mem-1'])
      expect(res1.body).toContain('"x_big":9007199254740993')
      expect(res1.body).toContain('"x_neg_zero":-0')
      expect(res1.body).toContain('"x_dec":1.00')
      expect(res1.body).toContain('"x_sci":1e-7')

      const parsedOut1 = JSON.parse(res1.body!) as { messages: Array<{ content: Array<{ text: string; cache_control?: unknown }> }> }
      expect(parsedOut1.messages[0]!.content).toHaveLength(2)
      expect(parsedOut1.messages[0]!.content[1]!.cache_control).toEqual({ type: 'ephemeral', ttl: '1h' })
      turn1InjectedMsg0Text = parsedOut1.messages[0]!.content[1]!.text
    } finally {
      db.close(false)
    }

    // Reopen DB from disk (simulating sidecar restart) and send Turn 2 (tool_result ok -> replay)
    now += 1000
    const { db: db2 } = openNamespaceDatabase(root, ns)
    try {
      const t2 = buildAnthropicRaw(sid, [
        {
          role: 'user',
          content: [
            { type: 'text', text: '<system-reminder>ignored</system-reminder>' },
            { type: 'text', text: 'How do we run migrations?', cache_control: { type: 'ephemeral', ttl: '1h' } }
          ]
        },
        {
          role: 'assistant',
          content: [{ type: 'tool_use', id: 'toolu_1', name: 'Bash', input: { command: 'ls' } }]
        },
        {
          role: 'user',
          content: [{ type: 'tool_result', tool_use_id: 'toolu_1', is_error: false, content: 'ok' }]
        }
      ])

      const ctx2 = await store.prepareTurn({
        db: db2,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t2.headers,
        sessionId: sid,
        rawBody: t2.rawBody
      })
      expect(ctx2.kind).toBe('replay')
      expect(ctx2.replayedAny).toBe(true)
      expect(ctx2.replayedIds).toEqual(['mem-1'])

      const res2 = store.recordNoopOrReplay({
        db: db2,
        ctx: ctx2
      })
      expect(res2.modified).toBe(true)
      expect(res2.injectedCount).toBe(0)
      expect(res2.injectedIds).toEqual([])
      expect(res2.kind).toBe('replay')
      const parsedOut2 = JSON.parse(res2.body!) as { messages: Array<{ content: Array<{ text: string }> }> }
      expect(parsedOut2.messages[0]!.content[1]!.text).toBe(turn1InjectedMsg0Text)
    } finally {
      db2.close(false)
    }
  })

  it('disambiguates duplicate identical prompts via occurrence_idx and prevents tool_use_id double-injection', async () => {
    const root = makeTempDir()
    const { db } = openNamespaceDatabase(root, 'dup_prompts')
    const store = new SessionInjectionStore()
    const sid = 'sess-dup-1'

    try {
      // Turn 1: prompt A injected
      const t1 = buildAnthropicRaw(sid, [{ role: 'user', content: 'Check WAL status' }])
      const ctx1 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t1.headers,
        sessionId: sid,
        rawBody: t1.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctx1,
        injectedText: '<prior-knowledge>\nWAL_MEM\n</prior-knowledge>',
        memoryIds: ['m-wal'],
        kind: 'prompt'
      })

      // Turn 2: identical prompt A again, but suppressed (recordNoopOrReplay)
      const t2 = buildAnthropicRaw(sid, [
        { role: 'user', content: 'Check WAL status' },
        { role: 'assistant', content: 'Checked.' },
        { role: 'user', content: 'Check WAL status' }
      ])
      const ctx2 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t2.headers,
        sessionId: sid,
        rawBody: t2.rawBody
      })
      expect(ctx2.kind).toBe('prompt')
      expect(ctx2.currentAnchor?.occurrenceIdx).toBe(1)
      expect(ctx2.alreadyAnchoredCurrentTurn).toBe(false)

      const res2 = store.recordNoopOrReplay({ db, ctx: ctx2 })
      expect(res2.modified).toBe(true)
      expect(res2.injectedCount).toBe(0)
      const out2 = JSON.parse(res2.body!) as { messages: Array<{ content: string }> }
      expect(out2.messages[0]!.content).toContain('WAL_MEM')
      expect(out2.messages[2]!.content).toBe('Check WAL status')

      // Turn 3: failed Bash anchored on toolu_fail_1 -> idempotent if re-sent
      const t3 = buildAnthropicRaw(sid, [
        { role: 'user', content: 'Check WAL status' },
        { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_fail_1', name: 'Bash', input: { command: 'sqlite3' } }] },
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_fail_1', is_error: true, content: 'Exit code 1\nlocked' }] }
      ])
      const ctx3 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t3.headers,
        sessionId: sid,
        rawBody: t3.rawBody
      })
      expect(ctx3.kind).toBe('failure')
      store.commitInjection({
        db,
        ctx: ctx3,
        injectedText: '<known-failure-matches>\nBUSY_TIMEOUT\n</known-failure-matches>',
        memoryIds: ['m-busy'],
        kind: 'failure'
      })

      // Re-sending exact same toolu_fail_1 downgrades to replay and does not double-inject
      const ctx3Again = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t3.headers,
        sessionId: sid,
        rawBody: t3.rawBody
      })
      expect(ctx3Again.alreadyAnchoredCurrentTurn).toBe(true)
      expect(ctx3Again.kind).toBe('replay')
      const res3Again = store.recordNoopOrReplay({ db, ctx: ctx3Again })
      expect(res3Again.injectedCount).toBe(0)
      const matches = res3Again.body?.match(/<known-failure-matches>/g) ?? []
      expect(matches).toHaveLength(1)
    } finally {
      db.close(false)
    }
  })

  it('supports Codex store=false multi-turn replay and preserves epoch without false compaction in previous_response_id delta mode', async () => {
    const root = makeTempDir()
    const { db } = openNamespaceDatabase(root, 'codex_delta')
    const store = new SessionInjectionStore()
    const sid = 'sess-cx-delta'

    try {
      // Turn 1: full input[] (large enough to exceed minProgressBytesForDrop = 512)
      const longDetails = 'x'.repeat(700)
      const t1 = buildCodexRaw(sid, [
        { type: 'message', role: 'user', content: [{ type: 'input_text', text: '<environment_context><cwd>/srv/varde</cwd></environment_context>' }] },
        { type: 'message', role: 'user', content: [{ type: 'input_text', text: `Inspect config ${longDetails}` }] }
      ])
      const ctx1 = await store.prepareTurn({
        db,
        provider: 'openai',
        path: '/codex/responses',
        headers: t1.headers,
        sessionId: sid,
        rawBody: t1.rawBody
      })
      expect(ctx1.isDeltaMode).toBe(false)
      store.commitInjection({
        db,
        ctx: ctx1,
        injectedText: '<prior-knowledge>\nCX_FACT\n</prior-knowledge>',
        memoryIds: ['m-cx-1'],
        kind: 'prompt'
      })

      // Turn 2: previous_response_id delta mode (only 1 short item, Turn 1 absent, bytes << 50%)
      const t2Delta = buildCodexRaw(
        sid,
        [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Next step?' }] }],
        { previousResponseId: 'resp_1' }
      )
      const ctx2 = await store.prepareTurn({
        db,
        provider: 'openai',
        path: '/codex/responses',
        headers: t2Delta.headers,
        sessionId: sid,
        rawBody: t2Delta.rawBody
      })
      expect(ctx2.isDeltaMode).toBe(true)
      expect(ctx2.compacted).toBe(false)
      expect(ctx2.compactionEpoch).toBe(0)
      expect(ctx2.replayedAny).toBe(false)
      expect(ctx2.compactionEvent).toBeUndefined()

      const res2 = store.commitInjection({
        db,
        ctx: ctx2,
        injectedText: '<prior-knowledge>\nCX_DELTA_FACT\n</prior-knowledge>',
        memoryIds: ['m-cx-2'],
        kind: 'prompt'
      })
      expect(res2.modified).toBe(true)
      expect(res2.compacted).toBeUndefined()
    } finally {
      db.close(false)
    }
  })

  it('distinguishes Codex previous_response_id delta-mode new turns vs retries on identical prompt text and resets on compaction', async () => {
    const root = makeTempDir()
    const { db } = openNamespaceDatabase(root, 'codex_delta_dup')
    const store = new SessionInjectionStore()
    const sid = 'sess-cx-delta-dup'
    const dupPrompt = 'Check delta mode checkpoint workflow'

    try {
      // Turn 0: initial full turn without previous_response_id
      const t0 = buildCodexRaw(sid, [
        { type: 'message', role: 'user', content: [{ type: 'input_text', text: '<environment_context><cwd>/srv/varde</cwd></environment_context>' }] },
        { type: 'message', role: 'user', content: [{ type: 'input_text', text: dupPrompt }] }
      ])
      const ctx0 = await store.prepareTurn({
        db,
        provider: 'openai',
        path: '/codex/responses',
        headers: t0.headers,
        sessionId: sid,
        rawBody: t0.rawBody
      })
      expect(ctx0.kind).toBe('prompt')
      expect(ctx0.isDeltaMode).toBe(false)
      expect(ctx0.currentAnchor?.occurrenceIdx).toBe(0)
      expect(ctx0.dbAnchor?.occurrenceIdx).toBe(0)
      const res0 = store.commitInjection({
        db,
        ctx: ctx0,
        injectedText: '<known-pitfalls>\nMEM_A\n</known-pitfalls>',
        memoryIds: ['mem-a'],
        kind: 'prompt'
      })
      expect(res0.modified).toBe(true)

      // Turn 1: delta mode with previous_response_id="resp_delta_turn_0" and identical prompt
      const t1 = buildCodexRaw(
        sid,
        [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: dupPrompt }] }],
        { previousResponseId: 'resp_delta_turn_0' }
      )
      const ctx1 = await store.prepareTurn({
        db,
        provider: 'openai',
        path: '/codex/responses',
        headers: t1.headers,
        sessionId: sid,
        rawBody: t1.rawBody
      })
      expect(ctx1.kind).toBe('prompt')
      expect(ctx1.isDeltaMode).toBe(true)
      expect(ctx1.previousResponseId).toBe('resp_delta_turn_0')
      expect(ctx1.alreadyAnchoredCurrentTurn).toBe(false)
      expect(ctx1.currentAnchor?.occurrenceIdx).toBe(0)
      expect(ctx1.dbAnchor?.occurrenceIdx).toBe(1)
      const res1 = store.commitInjection({
        db,
        ctx: ctx1,
        injectedText: '<prior-knowledge>\nMEM_B\n</prior-knowledge>',
        memoryIds: ['mem-b'],
        kind: 'prompt'
      })
      expect(res1.modified).toBe(true)
      expect(res1.body).toContain('MEM_B')
      expect(res1.body).not.toContain('MEM_A')

      // Turn 1 Retry: same previous_response_id="resp_delta_turn_0" -> idempotent replay of MEM_B onto in-body idx 0
      const ctx1Retry = await store.prepareTurn({
        db,
        provider: 'openai',
        path: '/codex/responses',
        headers: t1.headers,
        sessionId: sid,
        rawBody: t1.rawBody
      })
      expect(ctx1Retry.kind).toBe('replay')
      expect(ctx1Retry.alreadyAnchoredCurrentTurn).toBe(true)
      expect(ctx1Retry.replayedAny).toBe(true)
      expect(ctx1Retry.replayedIds).toEqual(['mem-b'])
      const res1Retry = store.recordNoopOrReplay({
        db,
        ctx: ctx1Retry
      })
      expect(res1Retry.modified).toBe(true)
      expect(res1Retry.kind).toBe('replay')
      expect(res1Retry.injectedCount).toBe(0)
      expect(res1Retry.body).toContain('MEM_B')
      expect(res1Retry.body).not.toContain('MEM_A')

      // Turn 2: new previous_response_id="resp_delta_turn_1" with 2 occurrences of identical prompt in delta input[]
      const t2Multi = buildCodexRaw(
        sid,
        [
          { type: 'message', role: 'user', content: [{ type: 'input_text', text: dupPrompt }] },
          { type: 'agent_message', content: 'Ack' },
          { type: 'message', role: 'user', content: [{ type: 'input_text', text: dupPrompt }] }
        ],
        { previousResponseId: 'resp_delta_turn_1' }
      )
      const ctx2 = await store.prepareTurn({
        db,
        provider: 'openai',
        path: '/codex/responses',
        headers: t2Multi.headers,
        sessionId: sid,
        rawBody: t2Multi.rawBody
      })
      expect(ctx2.kind).toBe('prompt')
      expect(ctx2.alreadyAnchoredCurrentTurn).toBe(false)
      expect(ctx2.currentAnchor?.occurrenceIdx).toBe(1)
      expect(ctx2.dbAnchor?.occurrenceIdx).toBe(3)
      const res2 = store.commitInjection({
        db,
        ctx: ctx2,
        injectedText: '<prior-knowledge>\nMEM_C\n</prior-knowledge>',
        memoryIds: ['mem-c'],
        kind: 'prompt'
      })
      expect(res2.modified).toBe(true)
      const parsed2 = JSON.parse(res2.body!) as { input: Array<{ content: Array<{ text: string }> }> }
      expect(parsed2.input[0]!.content[0]!.text).toBe(dupPrompt)
      expect(parsed2.input[2]!.content[0]!.text).toContain('MEM_C')

      // Turn 2 Retry: replays MEM_C onto in-body idx 1 cleanly
      const ctx2Retry = await store.prepareTurn({
        db,
        provider: 'openai',
        path: '/codex/responses',
        headers: t2Multi.headers,
        sessionId: sid,
        rawBody: t2Multi.rawBody
      })
      expect(ctx2Retry.kind).toBe('replay')
      expect(ctx2Retry.replayedAny).toBe(true)
      const res2Retry = store.recordNoopOrReplay({
        db,
        ctx: ctx2Retry
      })
      expect(res2Retry.modified).toBe(true)
      expect(res2Retry.injectedCount).toBe(0)
      const parsed2Retry = JSON.parse(res2Retry.body!) as { input: Array<{ content: Array<{ text: string }> }> }
      expect(parsed2Retry.input[0]!.content[0]!.text).toBe(dupPrompt)
      expect(parsed2Retry.input[2]!.content[0]!.text).toContain('MEM_C')

      // Compaction request replays & emits compactionEvent without premature epoch bump;
      // epoch advances once upstream 2xx compaction is observed (advanceCompactionEpochForSession).
      const tCompact = buildCodexRaw(sid, [], { requestKind: 'compact' })
      const ctxCompact = await store.prepareTurn({
        db,
        provider: 'openai',
        path: '/codex/responses/compact',
        headers: tCompact.headers,
        sessionId: sid,
        rawBody: tCompact.rawBody
      })
      expect(ctxCompact.kind).toBe('compaction')
      expect(ctxCompact.compacted).toBe(false)
      expect(ctxCompact.compactionEpoch).toBe(0)
      expect(ctxCompact.compactionEvent?.reason).toBe('explicit')

      advanceCompactionEpochForSession(db, { sessionId: sid, provider: 'openai', now: 20_000 })

      const t3 = buildCodexRaw(
        sid,
        [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: dupPrompt }] }],
        { previousResponseId: 'resp_delta_turn_compact' }
      )
      const ctx3 = await store.prepareTurn({
        db,
        provider: 'openai',
        path: '/codex/responses',
        headers: t3.headers,
        sessionId: sid,
        rawBody: t3.rawBody
      })
      expect(ctx3.kind).toBe('prompt')
      expect(ctx3.compactionEpoch).toBe(1)
      expect(ctx3.dbAnchor?.occurrenceIdx).toBe(0)
      const res3 = store.commitInjection({
        db,
        ctx: ctx3,
        injectedText: '<known-pitfalls>\nMEM_A\n</known-pitfalls>',
        memoryIds: ['mem-a'],
        kind: 'prompt'
      })
      expect(res3.modified).toBe(true)
      expect(res3.body).toContain('MEM_A')
    } finally {
      db.close(false)
    }
  })

  it('handles explicit, missing-anchor, and progress-drop compaction triggers with atomic reset, per-session isolation, and returned compactionEvent', async () => {
    const root = makeTempDir()
    const { db } = openNamespaceDatabase(root, 'compaction_all')
    const events: CompactionEvent[] = []
    const store = new SessionInjectionStore()

    try {
      // Seed Session A and Session B
      const sA = 'sess-A'
      const sB = 'sess-B'
      const tA1 = buildAnthropicRaw(sA, [{ role: 'user', content: 'Session A prompt 1' }])
      const ctxA1 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tA1.headers,
        sessionId: sA,
        rawBody: tA1.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctxA1,
        injectedText: '<prior-knowledge>\nA1\n</prior-knowledge>',
        memoryIds: ['m-a1'],
        kind: 'prompt'
      })
      db.run(
        `UPDATE active_sessions SET recently_injected_ids_json = '["m-a1"]', previous_prompt_embedding = X'0000803f', last_prompt_at = '2026-11-24T10:00:00Z' WHERE session_id = ?`,
        sA
      )

      const tB1 = buildAnthropicRaw(sB, [{ role: 'user', content: 'Session B prompt 1' }])
      const ctxB1 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tB1.headers,
        sessionId: sB,
        rawBody: tB1.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctxB1,
        injectedText: '<prior-knowledge>\nB1\n</prior-knowledge>',
        memoryIds: ['m-b1'],
        kind: 'prompt'
      })

      // 1. Explicit compaction request on Session A via x-cc-compaction-request:
      //    replays matching anchors & emits compactionEvent WITHOUT prematurely bumping epoch!
      const tACmp = buildAnthropicRaw(sA, [{ role: 'user', content: 'Session A prompt 1' }])
      const ctxACmp = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: { ...tACmp.headers, 'x-cc-compaction-request': '1' },
        sessionId: sA,
        rawBody: tACmp.rawBody
      })
      expect(ctxACmp.kind).toBe('compaction')
      expect(ctxACmp.compacted).toBe(false)
      expect(ctxACmp.compactionEpoch).toBe(0)
      expect(ctxACmp.replayedAny).toBe(true)
      expect(ctxACmp.replayedIds).toEqual(['m-a1'])
      if (ctxACmp.compactionEvent) events.push(ctxACmp.compactionEvent)

      const resCmp = store.recordNoopOrReplay({ db, ctx: ctxACmp })
      expect(resCmp.modified).toBe(true)
      expect(resCmp.kind).toBe('compaction')
      expect(resCmp.compacted).toBeUndefined()
      expect(resCmp.body).toContain('A1')

      // Retrying compaction request STILL replays A1 (prompt cache HIT!) because epoch wasn't bumped prematurely
      const ctxACmpRetry = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: { ...tACmp.headers, 'x-cc-compaction-request': '1' },
        sessionId: sA,
        rawBody: tACmp.rawBody
      })
      expect(ctxACmpRetry.compactionEpoch).toBe(0)
      expect(ctxACmpRetry.replayedAny).toBe(true)
      expect(ctxACmpRetry.replayedIds).toEqual(['m-a1'])

      // Post-compaction turn (Session A prompt 1 missing -> anchors lost) bumps epoch 0 -> 1 and resets suppression!
      const tA2 = buildAnthropicRaw(sA, [{ role: 'user', content: 'Epoch 1 prompt' }])
      const ctxA2 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tA2.headers,
        sessionId: sA,
        rawBody: tA2.rawBody
      })
      expect(ctxA2.compacted).toBe(true)
      expect(ctxA2.compactionEpoch).toBe(1)

      // Verify Session A reset and Session B completely untouched
      const rowA = db
        .query<{
          compaction_epoch: number
          recently_injected_ids_json: string
          previous_prompt_embedding: Uint8Array | null
          retrieval_state_version: number
        }, [string]>(
          `SELECT compaction_epoch, recently_injected_ids_json, previous_prompt_embedding, retrieval_state_version
           FROM active_sessions WHERE session_id = ?`
        )
        .get(sA)
      expect(rowA).toEqual({
        compaction_epoch: 1,
        recently_injected_ids_json: '[]',
        previous_prompt_embedding: null,
        retrieval_state_version: 1
      })

      const rowB = db
        .query<{ compaction_epoch: number }, [string]>(
          `SELECT compaction_epoch FROM active_sessions WHERE session_id = ?`
        )
        .get(sB)
      expect(rowB?.compaction_epoch).toBe(0)

      // 2. Missing active-epoch anchor triggers implicit compaction on Session A epoch 1 -> 2
      store.commitInjection({
        db,
        ctx: ctxA2,
        injectedText: '<prior-knowledge>\nA2\n</prior-knowledge>',
        memoryIds: ['m-a2'],
        kind: 'prompt'
      })

      const tA3MissingAnchor = buildAnthropicRaw(sA, [{ role: 'user', content: 'Post-summary fresh prompt' }])
      const ctxA3 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tA3MissingAnchor.headers,
        sessionId: sA,
        rawBody: tA3MissingAnchor.rawBody
      })
      expect(ctxA3.compacted).toBe(true)
      expect(ctxA3.compactionEpoch).toBe(2)
      expect(ctxA3.kind).toBe('prompt')
      expect(ctxA3.replayedAny).toBe(false)
      if (ctxA3.compactionEvent) events.push(ctxA3.compactionEvent)

      // 3. Progress-drop compaction without prior injections in current epoch
      db.run(`UPDATE active_sessions SET last_progress_bytes = 2000 WHERE session_id = ?`, sA)
      const tA4Drop = buildAnthropicRaw(sA, [{ role: 'user', content: 'Tiny post-compact prompt' }])
      const ctxA4 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tA4Drop.headers,
        sessionId: sA,
        rawBody: tA4Drop.rawBody
      })
      expect(ctxA4.compacted).toBe(true)
      expect(ctxA4.compactionEpoch).toBe(3)
      if (ctxA4.compactionEvent) events.push(ctxA4.compactionEvent)
      store.commitInjection({
        db,
        ctx: ctxA4,
        injectedText: '<prior-knowledge>\nA4\n</prior-knowledge>',
        memoryIds: ['m-a4'],
        kind: 'prompt'
      })

      // 4. Post-compaction main turn (x-claude-code-context-compacted) bumps epoch ONCE when prior anchor is missing and continues as prompt
      const tA5Post = buildAnthropicRaw(sA, [{ role: 'user', content: 'Post-compaction main prompt' }])
      const ctxA5 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: { ...tA5Post.headers, 'x-claude-code-context-compacted': 'manual' },
        sessionId: sA,
        rawBody: tA5Post.rawBody
      })
      expect(ctxA5.kind).toBe('prompt')
      expect(ctxA5.compacted).toBe(true)
      expect(ctxA5.compactionEpoch).toBe(4)
      expect(ctxA5.replayedAny).toBe(false)
      if (ctxA5.compactionEvent) events.push(ctxA5.compactionEvent)

      const resA5 = store.commitInjection({
        db,
        ctx: ctxA5,
        injectedText: '<prior-knowledge>\nA5\n</prior-knowledge>',
        memoryIds: ['m-a5'],
        kind: 'prompt'
      })
      expect(resA5.modified).toBe(true)
      expect(resA5.kind).toBe('prompt')
      expect(resA5.compacted).toBe(true)
      expect(resA5.injectedIds).toEqual(['m-a5'])
      expect(events.map(e => e.reason)).toEqual(['explicit', 'missing_anchors', 'progress_drop', 'explicit'])
    } finally {
      db.close(false)
    }
  })

  it('fails open on malformed inner JSON and never re-serializes body when modified=false', async () => {
    const root = makeTempDir()
    const { db } = openNamespaceDatabase(root, 'noop_untouched')
    const store = new SessionInjectionStore()

    try {
      const ctxBad = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: { 'x-app': 'cli', 'user-agent': 'claude-cli/2.1.316' },
        sessionId: 'sess-bad',
        rawBody: '{broken-inner-json'
      })
      expect(ctxBad.invalidJson).toBe(true)
      expect(ctxBad.kind).toBe('noop')
      const resBad = store.recordNoopOrReplay({ db, ctx: ctxBad })
      expect(resBad).toEqual({
        modified: false,
        injectedCount: 0,
        injectedIds: [],
        kind: 'noop'
      })
      expect('body' in resBad).toBe(false)

      // Valid prompt where retrieval yields 0 memories -> modified=false, body omitted
      const tValid = buildAnthropicRaw('sess-nomatch', [{ role: 'user', content: 'Hello?' }])
      const ctxValid = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tValid.headers,
        sessionId: 'sess-nomatch',
        rawBody: tValid.rawBody
      })
      const resNoMatch = store.recordNoopOrReplay({ db, ctx: ctxValid })
      expect(resNoMatch.modified).toBe(false)
      expect(resNoMatch.body).toBeUndefined()
    } finally {
      db.close(false)
    }
  })

  it('preserves compaction_epoch across pruneIdleSessionRetainingWatermark (Case A: epoch-1 injection retained; Case B: zero epoch-1 injections; Case C: multi-compaction monotonicity)', async () => {
    const root = makeTempDir()
    let now = 50_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const ns = 'idle_epoch_persist'
    const observerStore = new SqliteSessionObserverStore({ namespace: ns, dbPool: pool, clock })
    const store = new SessionInjectionStore({ clock })
    const db = pool.getDb(ns)

    try {
      // --- Case A: Epoch 0 injection -> compaction -> epoch 1 injection -> idle prune -> Turn 3 retains Turn 2 anchor ---
      const sA = 'sess-idle-a'
      const tA1 = buildAnthropicRaw(sA, [{ role: 'user', content: 'Initial epoch 0 prompt' }])
      const ctxA1 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tA1.headers,
        sessionId: sA,
        rawBody: tA1.rawBody
      })
      expect(ctxA1.compactionEpoch).toBe(0)
      store.commitInjection({
        db,
        ctx: ctxA1,
        injectedText: '<prior-knowledge>\nM_EPOCH0\n</prior-knowledge>',
        memoryIds: ['m-e0'],
        kind: 'prompt'
      })

      now += 1000
      const tA2Msgs = [{ role: 'user', content: 'Post-compaction epoch 1 prompt' }]
      const tA2 = buildAnthropicRaw(sA, tA2Msgs)
      const ctxA2 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tA2.headers,
        sessionId: sA,
        rawBody: tA2.rawBody
      })
      expect(ctxA2.compacted).toBe(true)
      expect(ctxA2.compactionEpoch).toBe(1)
      const resA2 = store.commitInjection({
        db,
        ctx: ctxA2,
        injectedText: '<prior-knowledge>\nM_EPOCH1\n</prior-knowledge>',
        memoryIds: ['m-e1'],
        kind: 'prompt'
      })
      expect(resA2.modified).toBe(true)
      const tA2Parsed = JSON.parse(resA2.body!) as { messages: Array<Record<string, unknown>> }
      const turn2Msg0 = JSON.stringify(tA2Parsed.messages[0])

      // Idle prune marks pruned_at & clears events_json while retaining active_sessions suppression & compaction_epoch
      const pruneTimeA = now
      expect(observerStore.pruneIdleSessionRetainingWatermark(sA, pruneTimeA, 'anthropic')).toBe(true)
      expect(observerStore.loadSession(sA, 'anthropic')).toBeNull()
      const prunedRowA = db
        .query<{ events_json: string; pruned_at: number | null; compaction_epoch: number }, [string, string]>(
          'SELECT events_json, pruned_at, compaction_epoch FROM active_sessions WHERE session_id = ? AND provider = ?'
        )
        .get(sA, 'anthropic')
      expect(prunedRowA?.events_json).toBe('[]')
      expect(prunedRowA?.pruned_at).toBe(pruneTimeA)
      expect(prunedRowA?.compaction_epoch).toBe(1)

      // Turn 3 retains Turn 2 anchor -> must NOT trigger spurious compaction, must replay Turn 2 byte-identically
      now += 10_000
      const tA3 = buildAnthropicRaw(sA, [
        ...tA2Msgs,
        { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_a3', name: 'Read', input: { path: 'a.ts' } }] },
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_a3', is_error: false, content: 'ok' }] }
      ])
      const ctxA3 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tA3.headers,
        sessionId: sA,
        rawBody: tA3.rawBody
      })
      expect(ctxA3.compacted).toBe(false)
      expect(ctxA3.compactionEpoch).toBe(1)
      expect(ctxA3.replayedIds).toEqual(['m-e1'])
      const resA3 = store.recordNoopOrReplay({ db, ctx: ctxA3 })
      expect(resA3.modified).toBe(true)
      const tA3Parsed = JSON.parse(resA3.body!) as { messages: Array<Record<string, unknown>> }
      expect(JSON.stringify(tA3Parsed.messages[0])).toBe(turn2Msg0)
      const epochRowA = db
        .query<{ compaction_epoch: number }, [string, string]>(
          'SELECT compaction_epoch FROM session_epochs WHERE session_id = ? AND provider = ?'
        )
        .get(sA, 'anthropic')
      expect(epochRowA?.compaction_epoch).toBe(1)

      // --- Case B: Epoch 0 injection -> compaction (epoch 1, zero epoch-1 injections) -> idle prune -> post-prune Turn 2 ---
      // Subcase B1: Anthropic repeated "continue" prompt
      const sB1 = 'sess-idle-b1'
      const tB1Init = buildAnthropicRaw(sB1, [{ role: 'user', content: 'continue' }])
      const ctxB1Init = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tB1Init.headers,
        sessionId: sB1,
        rawBody: tB1Init.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctxB1Init,
        injectedText: '<prior-knowledge>\nSTALE_E0\n</prior-knowledge>',
        memoryIds: ['m-b1-e0'],
        kind: 'prompt'
      })

      now += 1000
      expect(advanceCompactionEpochForSession(db, { sessionId: sB1, provider: 'anthropic', now }).newEpoch).toBe(1)
      expect(observerStore.pruneIdleSessionRetainingWatermark(sB1, now, 'anthropic')).toBe(true)
      expect(observerStore.loadSession(sB1, 'anthropic')).toBeNull()

      now += 5000
      const tB1Post = buildAnthropicRaw(sB1, [{ role: 'user', content: 'continue' }])
      const ctxB1Post = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tB1Post.headers,
        sessionId: sB1,
        rawBody: tB1Post.rawBody
      })
      expect(ctxB1Post.compactionEpoch).toBe(1)
      expect(ctxB1Post.compacted).toBe(false)
      expect(ctxB1Post.replayedIds).toEqual([])
      expect(ctxB1Post.replayedAny).toBe(false)
      expect(ctxB1Post.kind).toBe('prompt')

      // Subcase B2: Codex isDeltaMode (previous_response_id) after compaction + zero epoch-1 injections + idle prune
      const sB2 = 'sess-idle-b2-codex'
      const tB2Init = buildCodexRaw(sB2, [{ role: 'user', content: [{ type: 'input_text', text: 'continue' }] }])
      const ctxB2Init = await store.prepareTurn({
        db,
        provider: 'openai',
        path: '/codex/responses',
        headers: tB2Init.headers,
        sessionId: sB2,
        rawBody: tB2Init.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctxB2Init,
        injectedText: '<prior-knowledge>\nCODEX_E0\n</prior-knowledge>',
        memoryIds: ['m-b2-e0'],
        kind: 'prompt'
      })

      now += 1000
      expect(advanceCompactionEpochForSession(db, { sessionId: sB2, provider: 'openai', now }).newEpoch).toBe(1)
      expect(observerStore.pruneIdleSessionRetainingWatermark(sB2, now, 'openai')).toBe(true)
      expect(observerStore.loadSession(sB2, 'openai')).toBeNull()

      now += 5000
      const tB2Delta = buildCodexRaw(
        sB2,
        [{ role: 'user', content: [{ type: 'input_text', text: 'continue' }] }],
        { previousResponseId: 'resp_prev_1' }
      )
      const ctxB2Delta = await store.prepareTurn({
        db,
        provider: 'openai',
        path: '/codex/responses',
        headers: tB2Delta.headers,
        sessionId: sB2,
        rawBody: tB2Delta.rawBody
      })
      expect(ctxB2Delta.isDeltaMode).toBe(true)
      expect(ctxB2Delta.compactionEpoch).toBe(1)
      expect(ctxB2Delta.compacted).toBe(false)
      expect(ctxB2Delta.replayedIds).toEqual([])
      expect(ctxB2Delta.replayedAny).toBe(false)

      // --- Case C: Two compactions (epoch = 2) -> idle prune -> third compaction -> compactionEpoch === 3 ---
      const sC = 'sess-idle-c'
      expect(advanceCompactionEpochForSession(db, { sessionId: sC, provider: 'anthropic', now }).newEpoch).toBe(1)
      now += 1000
      expect(advanceCompactionEpochForSession(db, { sessionId: sC, provider: 'anthropic', now }).newEpoch).toBe(2)
      expect(observerStore.pruneIdleSessionRetainingWatermark(sC, now, 'anthropic')).toBe(true)
      expect(observerStore.loadSession(sC, 'anthropic')).toBeNull()

      now += 5000
      expect(advanceCompactionEpochForSession(db, { sessionId: sC, provider: 'anthropic', now }).newEpoch).toBe(3)
    } finally {
      pool.closeAll()
    }
  })

  it('isolates concurrent anthropic and openai turns sharing an identical session_id before idle prune (1D-Deep-Collision)', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    try {
      const db = pool.getDb('ns_deep_collision')
      let now = 5_000_000
      const store = new SessionInjectionStore({ clock: { now: () => now } })
      const sharedSessionId = 'collision-sess'

      // 1. Anthropic compacts to epoch 1 and injects m-a1 with progressBytes > 512
      expect(
        advanceCompactionEpochForSession(db, {
          sessionId: sharedSessionId,
          provider: 'anthropic',
          now
        }).newEpoch
      ).toBe(1)

      now += 1000
      const largePrompt = `Investigate SQLite composite PK migration details: ${'x'.repeat(700)}`
      const anthTurn1 = buildAnthropicRaw(sharedSessionId, [{ role: 'user', content: largePrompt }])
      const ctxAnth1 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: anthTurn1.headers,
        sessionId: sharedSessionId,
        rawBody: anthTurn1.rawBody
      })
      expect(ctxAnth1.compactionEpoch).toBe(1)
      expect(ctxAnth1.compacted).toBe(false)
      expect(ctxAnth1.progressBytes).toBeGreaterThan(512)

      const anthTurn1Res = store.commitInjection({
        db,
        ctx: ctxAnth1,
        injectedText: '<prior-knowledge>\nANTHROPIC_MEM_1\n</prior-knowledge>',
        memoryIds: ['m-a1'],
        kind: 'prompt'
      })
      expect(anthTurn1Res.modified).toBe(true)

      // 2. Before idle prune, OpenAI sends a short prompt with the identical session_id
      now += 1000
      const openaiTurn1 = buildCodexRaw(sharedSessionId, [
        { role: 'user', content: [{ type: 'input_text', text: 'short codex prompt' }] }
      ])
      const ctxOpenai1 = await store.prepareTurn({
        db,
        provider: 'openai',
        path: '/codex/responses',
        headers: openaiTurn1.headers,
        sessionId: sharedSessionId,
        rawBody: openaiTurn1.rawBody
      })
      expect(ctxOpenai1.compactionEpoch).toBe(0)
      expect(ctxOpenai1.compacted).toBe(false)
      store.recordNoopOrReplay({ db, ctx: ctxOpenai1 })

      // 3. Anthropic Turn 2 (clean client history, retaining Turn 1's user prompt) must stay at epoch 1 and replay m-a1 byte-identically
      now += 1000
      const anthTurn1Parsed = JSON.parse(anthTurn1Res.body!) as {
        messages: Array<Record<string, unknown>>
      }
      const anthTurn2 = buildAnthropicRaw(sharedSessionId, [
        { role: 'user', content: largePrompt },
        { role: 'assistant', content: [{ type: 'text', text: 'Ack.' }] },
        { role: 'user', content: 'Follow-up prompt on Anthropic' }
      ])
      const ctxAnth2 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: anthTurn2.headers,
        sessionId: sharedSessionId,
        rawBody: anthTurn2.rawBody
      })
      expect(ctxAnth2.compactionEpoch).toBe(1)
      expect(ctxAnth2.compacted).toBe(false)
      expect(ctxAnth2.replayedIds).toEqual(['m-a1'])
      expect(ctxAnth2.replayedAny).toBe(true)
      const anthTurn2Msg0 = (ctxAnth2.parsedBody as { messages: unknown[] }).messages[0]
      expect(JSON.stringify(anthTurn2Msg0)).toBe(JSON.stringify(anthTurn1Parsed.messages[0]))
    } finally {
      pool.closeAll()
    }
  })

  it('prevents spurious progress_drop when anchors survive, makes post-compaction retry idempotent, exports advanceCompactionEpochForSession, avoids replay DB writes, and honors abort+atomic suppression', async () => {
    const root = makeTempDir()
    const { db } = openNamespaceDatabase(root, 'wave2a_regressions')
    let now = 200_000
    const store = new SessionInjectionStore({ clock: { now: () => now } })

    try {
      // 1. progressDropped must NOT fire when storedRows > 0 and all stored anchors remain present (in-place tool elision)
      const sMicro = 'sess-microcompact'
      const t1 = buildAnthropicRaw(sMicro, [
        { role: 'user', content: 'Inspect logs and fix WAL' },
        { role: 'assistant', content: [{ type: 'tool_use', id: 'tu_big', name: 'Bash', input: { command: 'cat big.log' } }] },
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'tu_big', is_error: false, content: 'L'.repeat(50_000) }] },
        { role: 'assistant', content: 'Looked at big.log.' },
        { role: 'user', content: 'Now apply the migration fix' }
      ])
      const ctx1 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t1.headers,
        sessionId: sMicro,
        rawBody: t1.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctx1,
        injectedText: '<prior-knowledge>\nKEEP_CACHE\n</prior-knowledge>',
        memoryIds: ['m-keep'],
        kind: 'prompt'
      })

      // Next turn: Claude Code clears the 50KB tool_result in place -> progressBytes drops >95%, but all anchors remain!
      now += 1000
      const t2Elided = buildAnthropicRaw(sMicro, [
        { role: 'user', content: 'Inspect logs and fix WAL' },
        { role: 'assistant', content: [{ type: 'tool_use', id: 'tu_big', name: 'Bash', input: { command: 'cat big.log' } }] },
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'tu_big', is_error: false, content: '[Old tool result content cleared]' }] },
        { role: 'assistant', content: 'Looked at big.log.' },
        { role: 'user', content: 'Now apply the migration fix' },
        { role: 'assistant', content: [{ type: 'tool_use', id: 'tu_next', name: 'Read', input: { path: 'x.ts' } }] },
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'tu_next', is_error: false, content: 'ok' }] }
      ])
      const beforeSeen = db
        .query<{ last_seen_at: number }, [string, string]>(
          'SELECT last_seen_at FROM active_sessions WHERE session_id = ? AND provider = ?'
        )
        .get(sMicro, 'anthropic')?.last_seen_at

      const ctx2Elided = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t2Elided.headers,
        sessionId: sMicro,
        rawBody: t2Elided.rawBody
      })
      expect(ctx2Elided.compacted).toBe(false)
      expect(ctx2Elided.compactionEvent).toBeUndefined()
      expect(ctx2Elided.compactionEpoch).toBe(0)
      expect(ctx2Elided.replayedIds).toEqual(['m-keep'])
      expect(ctx2Elided.kind).toBe('replay')

      // Pure replay must NOT write active_sessions.last_seen_at
      const res2Elided = store.recordNoopOrReplay({ db, ctx: ctx2Elided })
      expect(res2Elided.modified).toBe(true)
      expect(res2Elided.body).toContain('KEEP_CACHE')
      const afterSeen = db
        .query<{ last_seen_at: number }, [string, string]>(
          'SELECT last_seen_at FROM active_sessions WHERE session_id = ? AND provider = ?'
        )
        .get(sMicro, 'anthropic')?.last_seen_at
      expect(afterSeen).toBe(beforeSeen)

      // 2. Post-compaction retry idempotency (x-claude-code-context-compacted resent on retry)
      now += 1000
      const postTurn = buildAnthropicRaw(sMicro, [{ role: 'user', content: 'Resume after compaction' }])
      const postHeaders = { ...postTurn.headers, 'x-claude-code-context-compacted': 'manual' }
      const ctxPost1 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: postHeaders,
        sessionId: sMicro,
        rawBody: postTurn.rawBody
      })
      expect(ctxPost1.compacted).toBe(true)
      expect(ctxPost1.compactionEpoch).toBe(1)
      expect(ctxPost1.compactionEvent?.reason).toBe('explicit')
      const commitPost1 = store.commitInjection({
        db,
        ctx: ctxPost1,
        injectedText: '<prior-knowledge>\nPOST_MEM_1\n</prior-knowledge>',
        memoryIds: ['m-post-1'],
        kind: 'prompt',
        suppression: { enabled: true, windowSize: 10, expectedRetrievalStateVersion: 1 }
      })
      expect(commitPost1.modified).toBe(true)

      // Verify atomic suppression writeback landed inside commitInjection (epoch bump set version 0 -> 1, commit bumped 1 -> 2)
      const postSessionRow = db
        .query<{ recently_injected_ids_json: string; retrieval_state_version: number }, [string, string]>(
          'SELECT recently_injected_ids_json, retrieval_state_version FROM active_sessions WHERE session_id = ? AND provider = ?'
        )
        .get(sMicro, 'anthropic')
      expect(JSON.parse(postSessionRow!.recently_injected_ids_json)).toEqual(['m-post-1'])
      expect(postSessionRow!.retrieval_state_version).toBe(2)

      // Retry of the exact same post-compaction turn with the same header stays at epoch 1 and replays
      now += 500
      const ctxPostRetry = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: postHeaders,
        sessionId: sMicro,
        rawBody: postTurn.rawBody
      })
      expect(ctxPostRetry.compacted).toBe(false)
      expect(ctxPostRetry.compactionEvent).toBeUndefined()
      expect(ctxPostRetry.compactionEpoch).toBe(1)
      expect(ctxPostRetry.kind).toBe('replay')
      expect(ctxPostRetry.replayedIds).toEqual(['m-post-1'])

      // 3. Duplicate prompt where Turn 0 replayed text contains embedded </prior-knowledge> still injects Turn 1
      const sDupTag = 'sess-dup-embedded-tag'
      const dupT0 = buildAnthropicRaw(sDupTag, [{ role: 'user', content: 'Review tag parser' }])
      const ctxDup0 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: dupT0.headers,
        sessionId: sDupTag,
        rawBody: dupT0.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctxDup0,
        injectedText: '<prior-knowledge>\nNote: handle </prior-knowledge> safely\n</prior-knowledge>',
        memoryIds: ['m-tag-0'],
        kind: 'prompt'
      })
      const dupT1 = buildAnthropicRaw(sDupTag, [
        { role: 'user', content: 'Review tag parser' },
        { role: 'assistant', content: 'Done.' },
        { role: 'user', content: 'Review tag parser' }
      ])
      const ctxDup1 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: dupT1.headers,
        sessionId: sDupTag,
        rawBody: dupT1.rawBody
      })
      expect(ctxDup1.kind).toBe('prompt')
      expect(ctxDup1.replayedIds).toEqual(['m-tag-0'])
      const commitDup1 = store.commitInjection({
        db,
        ctx: ctxDup1,
        injectedText: '<prior-knowledge>\nSECOND_OCCURRENCE\n</prior-knowledge>',
        memoryIds: ['m-tag-1'],
        kind: 'prompt'
      })
      expect(commitDup1.modified).toBe(true)
      const parsedDup1 = JSON.parse(commitDup1.body!) as { messages: Array<{ content: string }> }
      expect(parsedDup1.messages[0]!.content).toContain('handle </prior-knowledge> safely')
      expect(parsedDup1.messages[2]!.content).toContain('SECOND_OCCURRENCE')

      // 4. advanceCompactionEpochForSession resets Codex delta-mode suppression + bumps epoch (Contract B)
      const sCodexAsync = 'sess-codex-async-compact'
      const cxT0 = buildCodexRaw(sCodexAsync, [
        { type: 'message', role: 'user', content: [{ type: 'input_text', text: '<environment_context><cwd>/srv/app</cwd></environment_context>' }] },
        { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Check migrations' }] }
      ])
      const ctxCx0 = await store.prepareTurn({
        db,
        provider: 'openai',
        path: '/codex/responses',
        headers: cxT0.headers,
        sessionId: sCodexAsync,
        rawBody: cxT0.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctxCx0,
        injectedText: '<prior-knowledge>\nCX_E0\n</prior-knowledge>',
        memoryIds: ['m-cx-e0'],
        kind: 'prompt',
        suppression: { enabled: true, windowSize: 10 }
      })

      const adv = advanceCompactionEpochForSession(db, {
        sessionId: sCodexAsync,
        provider: 'openai',
        now: now + 2000
      })
      expect(adv).toEqual({ previousEpoch: 0, newEpoch: 1 })
      const cxAfterAdv = db
        .query<{ compaction_epoch: number; recently_injected_ids_json: string; project: string | null }, [string, string]>(
          'SELECT compaction_epoch, recently_injected_ids_json, project FROM active_sessions WHERE session_id = ? AND provider = ?'
        )
        .get(sCodexAsync, 'openai')
      expect(cxAfterAdv).toEqual({
        compaction_epoch: 1,
        recently_injected_ids_json: '[]',
        project: 'repo:app'
      })

      // 5. Aborted commitInjection performs zero DB writes and returns modified: false
      const sAbort = 'sess-abort-commit'
      const tAbort = buildAnthropicRaw(sAbort, [{ role: 'user', content: 'Should abort before commit' }])
      const ctxAbort = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tAbort.headers,
        sessionId: sAbort,
        rawBody: tAbort.rawBody
      })
      const abortCtrl = new AbortController()
      abortCtrl.abort()
      const abortRes = store.commitInjection({
        db,
        ctx: ctxAbort,
        injectedText: '<prior-knowledge>\nNEVER_PERSIST\n</prior-knowledge>',
        memoryIds: ['m-never'],
        kind: 'prompt',
        signal: abortCtrl.signal
      })
      expect(abortRes.modified).toBe(false)
      expect(abortRes.injectedCount).toBe(0)
      const phantomRows = db
        .query<{ cnt: number }, [string]>(
          'SELECT COUNT(*) AS cnt FROM session_injections WHERE session_id = ?'
        )
        .get(sAbort)
      expect(phantomRows?.cnt).toBe(0)
    } finally {
      db.close(false)
    }
  })

  it('replays stored anchors on compaction, replay_only, non-streaming, no-tools, and subagent requests without bumping epoch or pruning (Bug #1)', async () => {
    const root = makeTempDir()
    const { db } = openNamespaceDatabase(root, 'replay_decoupled')
    let now = 300_000
    const store = new SessionInjectionStore({ clock: { now: () => now } })
    const sid = 'sess-decoupled-1'

    try {
      // Turn 1 & Turn 2: commit two stored anchors in epoch 0
      const msg1 = { role: 'user', content: 'First prompt about WAL tuning' }
      const t1 = buildAnthropicRaw(sid, [msg1])
      const ctx1 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t1.headers,
        sessionId: sid,
        rawBody: t1.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctx1,
        injectedText: '<prior-knowledge>\nWAL_FACT_1\n</prior-knowledge>',
        memoryIds: ['m-1'],
        kind: 'prompt'
      })

      now += 1000
      const msg2 = { role: 'user', content: 'Second prompt about FTS5 rowid' }
      const fullHistory = [
        msg1,
        { role: 'assistant', content: 'WAL reply.' },
        msg2
      ]
      const t2 = buildAnthropicRaw(sid, fullHistory)
      const ctx2 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t2.headers,
        sessionId: sid,
        rawBody: t2.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctx2,
        injectedText: '<prior-knowledge>\nFTS_FACT_2\n</prior-knowledge>',
        memoryIds: ['m-2'],
        kind: 'prompt'
      })

      // 1. mode: 'replay_only' replays BOTH anchors and disallows fresh retrieval
      now += 1000
      const tReplayOnly = buildAnthropicRaw(sid, [
        ...fullHistory,
        { role: 'assistant', content: 'FTS reply.' },
        { role: 'user', content: 'Third prompt in replay_only' }
      ])
      const ctxReplayOnly = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tReplayOnly.headers,
        sessionId: sid,
        rawBody: tReplayOnly.rawBody,
        mode: 'replay_only'
      })
      expect(ctxReplayOnly.eligible).toBe(false)
      expect(ctxReplayOnly.kind).toBe('replay')
      expect(ctxReplayOnly.compacted).toBe(false)
      expect(ctxReplayOnly.compactionEpoch).toBe(0)
      expect(ctxReplayOnly.replayedAny).toBe(true)
      expect(ctxReplayOnly.replayedIds).toEqual(['m-1', 'm-2'])
      const resReplayOnly = store.recordNoopOrReplay({ db, ctx: ctxReplayOnly })
      expect(resReplayOnly.modified).toBe(true)
      expect(resReplayOnly.kind).toBe('replay')
      expect(resReplayOnly.body).toContain('WAL_FACT_1')
      expect(resReplayOnly.body).toContain('FTS_FACT_2')

      // 2. Non-streaming retry (stream: false) & missing tools (tools: []) still replay byte-for-byte
      const tNonStream = buildAnthropicRaw(sid, fullHistory, { stream: false, tools: [] })
      const ctxNonStream = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tNonStream.headers,
        sessionId: sid,
        rawBody: tNonStream.rawBody
      })
      expect(ctxNonStream.eligible).toBe(false)
      expect(ctxNonStream.kind).toBe('replay')
      expect(ctxNonStream.replayedIds).toEqual(['m-1', 'm-2'])
      const resNonStream = store.recordNoopOrReplay({ db, ctx: ctxNonStream })
      expect(resNonStream.modified).toBe(true)
      expect(resNonStream.body).toContain('WAL_FACT_1')
      expect(resNonStream.body).toContain('FTS_FACT_2')

      // 3. Subagent carrying ONLY prefix (msg1) replays msg1 without pruning msg2 or bumping epoch!
      const tSubagent = buildAnthropicRaw(sid, [msg1, { role: 'user', content: 'Subagent task' }])
      const ctxSub = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: { ...tSubagent.headers, 'x-claude-code-agent-id': 'sub-explore' },
        sessionId: sid,
        rawBody: tSubagent.rawBody
      })
      expect(ctxSub.eligible).toBe(false)
      expect(ctxSub.kind).toBe('replay')
      expect(ctxSub.compacted).toBe(false)
      expect(ctxSub.compactionEpoch).toBe(0)
      expect(ctxSub.prunedAnchorCount).toBe(0)
      expect(ctxSub.replayedIds).toEqual(['m-1'])
      const resSub = store.recordNoopOrReplay({ db, ctx: ctxSub })
      expect(resSub.modified).toBe(true)
      expect(resSub.body).toContain('WAL_FACT_1')

      // Subagent with zero matching anchors returns kind: 'noop', modified: false, leaving DB intact
      const tSubUnrelated = buildAnthropicRaw(sid, [{ role: 'user', content: 'Unrelated title summary' }])
      const ctxSubUnrelated = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: { ...tSubUnrelated.headers, 'x-claude-code-request-class': 'background' },
        sessionId: sid,
        rawBody: tSubUnrelated.rawBody,
        mode: 'replay_only'
      })
      expect(ctxSubUnrelated.kind).toBe('noop')
      expect(ctxSubUnrelated.replayedAny).toBe(false)
      expect(ctxSubUnrelated.compacted).toBe(false)
      expect(store.recordNoopOrReplay({ db, ctx: ctxSubUnrelated }).modified).toBe(false)

      // 4. Compaction request with full history replays BOTH pre-compaction anchors (prompt cache HIT!)
      //    and emits compactionEvent WITHOUT bumping compaction_epoch prematurely — retries still hit cache!
      now += 1000
      const tCompactWithHistory = buildAnthropicRaw(
        sid,
        [...fullHistory, { role: 'user', content: 'Summarize conversation for compaction' }],
        { stream: false, tools: [] }
      )
      const ctxCompact = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: { ...tCompactWithHistory.headers, 'x-claude-code-compaction': '1' },
        sessionId: sid,
        rawBody: tCompactWithHistory.rawBody,
        mode: 'compaction'
      })
      expect(ctxCompact.kind).toBe('compaction')
      expect(ctxCompact.compacted).toBe(false)
      expect(ctxCompact.compactionEpoch).toBe(0)
      expect(ctxCompact.compactionEvent?.reason).toBe('explicit')
      expect(ctxCompact.replayedAny).toBe(true)
      expect(ctxCompact.replayedIds).toEqual(['m-1', 'm-2'])
      const resCompact = store.recordNoopOrReplay({ db, ctx: ctxCompact })
      expect(resCompact.modified).toBe(true)
      expect(resCompact.kind).toBe('compaction')
      expect(resCompact.compacted).toBeUndefined()
      expect(resCompact.injectedCount).toBe(0)
      expect(resCompact.body).toContain('WAL_FACT_1')
      expect(resCompact.body).toContain('FTS_FACT_2')

      // Retried or abandoned compaction still replays BOTH pre-compaction anchors byte-identically!
      const ctxCompactRetry = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: { ...tCompactWithHistory.headers, 'x-claude-code-compaction': '1' },
        sessionId: sid,
        rawBody: tCompactWithHistory.rawBody,
        mode: 'compaction'
      })
      expect(ctxCompactRetry.compactionEpoch).toBe(0)
      expect(ctxCompactRetry.replayedIds).toEqual(['m-1', 'm-2'])
      const resCompactRetry = store.recordNoopOrReplay({ db, ctx: ctxCompactRetry })
      expect(resCompactRetry.body).toBe(resCompact.body)

      // Cancelled compaction -> subsequent normal turn with intact history still replays BOTH anchors!
      const tContinueAfterCancel = buildAnthropicRaw(sid, [
        ...fullHistory,
        { role: 'assistant', content: 'Continuing without compact.' },
        { role: 'user', content: 'Keep working normally' }
      ])
      const ctxContinue = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tContinueAfterCancel.headers,
        sessionId: sid,
        rawBody: tContinueAfterCancel.rawBody
      })
      expect(ctxContinue.compacted).toBe(false)
      expect(ctxContinue.compactionEpoch).toBe(0)
      expect(ctxContinue.replayedIds).toEqual(['m-1', 'm-2'])
    } finally {
      db.close(false)
    }
  })

  it('does not bump epoch on sticky x-claude-code-context-compacted header during tool-loop or follow-up turns when anchors are intact (Bug #3)', async () => {
    const root = makeTempDir()
    const { db } = openNamespaceDatabase(root, 'sticky_post_compact_hdr')
    let now = 350_000
    const store = new SessionInjectionStore({ clock: { now: () => now } })
    const sid = 'sess-sticky-hdr'

    try {
      // Pre-compaction Turn 1 commits anchor in epoch 0
      const t0 = buildAnthropicRaw(sid, [{ role: 'user', content: 'Pre-compaction prompt' }])
      const ctx0 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t0.headers,
        sessionId: sid,
        rawBody: t0.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctx0,
        injectedText: '<prior-knowledge>\nPRE_COMPACT\n</prior-knowledge>',
        memoryIds: ['m-pre'],
        kind: 'prompt'
      })

      // First post-compaction turn with header (old anchor missing) -> bumps epoch 0 -> 1 and commits B1
      now += 1000
      const postMsg1 = { role: 'user', content: 'Post-compaction summary and task' }
      const t1 = buildAnthropicRaw(sid, [postMsg1])
      const stickyHeaders = { ...t1.headers, 'x-claude-code-context-compacted': 'manual' }
      const ctx1 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: stickyHeaders,
        sessionId: sid,
        rawBody: t1.rawBody
      })
      expect(ctx1.compacted).toBe(true)
      expect(ctx1.compactionEpoch).toBe(1)
      expect(ctx1.compactionEvent?.reason).toBe('explicit')
      store.commitInjection({
        db,
        ctx: ctx1,
        injectedText: '<prior-knowledge>\nPOST_B1\n</prior-knowledge>',
        memoryIds: ['m-post-b1'],
        kind: 'prompt'
      })

      // Tool-loop turn STILL carrying sticky header while B1 is intact (currentAnchor === null) -> NO epoch bump!
      now += 1000
      const t1ToolLoop = buildAnthropicRaw(sid, [
        postMsg1,
        { role: 'assistant', content: [{ type: 'tool_use', id: 'tu_read_1', name: 'Read', input: { path: 'x.ts' } }] },
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'tu_read_1', is_error: false, content: 'ok' }] }
      ])
      const ctxToolLoop = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: stickyHeaders,
        sessionId: sid,
        rawBody: t1ToolLoop.rawBody
      })
      expect(ctxToolLoop.compacted).toBe(false)
      expect(ctxToolLoop.compactionEvent).toBeUndefined()
      expect(ctxToolLoop.compactionEpoch).toBe(1)
      expect(ctxToolLoop.kind).toBe('replay')
      expect(ctxToolLoop.replayedIds).toEqual(['m-post-b1'])

      // Next user prompt turn STILL carrying sticky header while B1 is intact -> STILL NO epoch bump!
      now += 1000
      const t2FollowUp = buildAnthropicRaw(sid, [
        postMsg1,
        { role: 'assistant', content: 'Done reading.' },
        { role: 'user', content: 'Second post-compaction prompt' }
      ])
      const ctxFollowUp = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: stickyHeaders,
        sessionId: sid,
        rawBody: t2FollowUp.rawBody
      })
      expect(ctxFollowUp.compacted).toBe(false)
      expect(ctxFollowUp.compactionEvent).toBeUndefined()
      expect(ctxFollowUp.compactionEpoch).toBe(1)
      expect(ctxFollowUp.kind).toBe('prompt')
      expect(ctxFollowUp.replayedIds).toEqual(['m-post-b1'])
    } finally {
      db.close(false)
    }
  })

  it('prunes ONLY missing anchors on partial anchor loss (user rewind/edit) without bumping compaction_epoch, and compacts only on total anchor loss (Bug #1 bullet 5)', async () => {
    const root = makeTempDir()
    const { db } = openNamespaceDatabase(root, 'partial_anchor_prune')
    let now = 400_000
    const store = new SessionInjectionStore({ clock: { now: () => now } })
    const sid = 'sess-rewind-1'

    try {
      // Turn 1: prompt 1 -> m-1
      const t1 = buildAnthropicRaw(sid, [{ role: 'user', content: 'Prompt one stays intact' }])
      const ctx1 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t1.headers,
        sessionId: sid,
        rawBody: t1.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctx1,
        injectedText: '<prior-knowledge>\nKEEP_ME_1\n</prior-knowledge>',
        memoryIds: ['m-1'],
        kind: 'prompt'
      })

      // Turn 2: prompt 2 -> m-2
      now += 1000
      const t2 = buildAnthropicRaw(sid, [
        { role: 'user', content: 'Prompt one stays intact' },
        { role: 'assistant', content: 'Reply 1.' },
        { role: 'user', content: 'Prompt two will be rewound' }
      ])
      const ctx2 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t2.headers,
        sessionId: sid,
        rawBody: t2.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctx2,
        injectedText: '<prior-knowledge>\nREWIND_ME_2\n</prior-knowledge>',
        memoryIds: ['m-2'],
        kind: 'prompt'
      })

      // Turn 3 (Rewind/Edit): Prompt 1 STILL PRESENT, Prompt 2 REPLACED!
      now += 1000
      const tRewind = buildAnthropicRaw(sid, [
        { role: 'user', content: 'Prompt one stays intact' },
        { role: 'assistant', content: 'Reply 1.' },
        { role: 'user', content: 'Prompt two EDITED instead' }
      ])
      const ctxRewind = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tRewind.headers,
        sessionId: sid,
        rawBody: tRewind.rawBody
      })
      expect(ctxRewind.compacted).toBe(false)
      expect(ctxRewind.compactionEvent).toBeUndefined()
      expect(ctxRewind.compactionEpoch).toBe(0)
      expect(ctxRewind.prunedAnchorCount).toBe(1)
      expect(ctxRewind.replayedAny).toBe(true)
      expect(ctxRewind.replayedIds).toEqual(['m-1'])
      expect(ctxRewind.kind).toBe('prompt')

      // Commit fresh memory on edited Turn 2 and verify Turn 1 replay + Turn 2 fresh both present
      const resRewind = store.commitInjection({
        db,
        ctx: ctxRewind,
        injectedText: '<prior-knowledge>\nFRESH_EDITED_2\n</prior-knowledge>',
        memoryIds: ['m-2-edited'],
        kind: 'prompt'
      })
      expect(resRewind.modified).toBe(true)
      expect(resRewind.body).toContain('KEEP_ME_1')
      expect(resRewind.body).toContain('FRESH_EDITED_2')
      expect(resRewind.body).not.toContain('REWIND_ME_2')

      // DB should have exactly 2 rows in epoch 0: m-1 and m-2-edited (m-2 was pruned!)
      const remainingRows = db
        .query<{ memory_ids_json: string; compaction_epoch: number }, [string]>(
          'SELECT memory_ids_json, compaction_epoch FROM session_injections WHERE session_id = ? ORDER BY created_at ASC'
        )
        .all(sid)
      expect(remainingRows).toEqual([
        { memory_ids_json: '["m-1"]', compaction_epoch: 0 },
        { memory_ids_json: '["m-2-edited"]', compaction_epoch: 0 }
      ])

      // Turn 4 (Total anchor loss): NEITHER Turn 1 NOR Turn 2 present -> full compaction!
      now += 1000
      const tTotalLoss = buildAnthropicRaw(sid, [
        { role: 'user', content: 'Completely compacted summary start' }
      ])
      const ctxTotalLoss = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: tTotalLoss.headers,
        sessionId: sid,
        rawBody: tTotalLoss.rawBody
      })
      expect(ctxTotalLoss.compacted).toBe(true)
      expect(ctxTotalLoss.compactionEpoch).toBe(1)
      expect(ctxTotalLoss.compactionEvent?.reason).toBe('missing_anchors')
      expect(ctxTotalLoss.replayedAny).toBe(false)
    } finally {
      db.close(false)
    }
  })

  it('prunes only the missing occurrence on duplicate-prompt rewind without deleting surviving occurrence 0', async () => {
    const root = makeTempDir()
    const { db } = openNamespaceDatabase(root, 'dup_rewind_prune')
    const store = new SessionInjectionStore()
    const sid = 'sess-dup-rewind'

    try {
      const t1 = buildAnthropicRaw(sid, [{ role: 'user', content: 'continue' }])
      const ctx1 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t1.headers,
        sessionId: sid,
        rawBody: t1.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctx1,
        injectedText: '<prior-knowledge>\nOCC_0_KEEP\n</prior-knowledge>',
        memoryIds: ['m-occ-0'],
        kind: 'prompt'
      })

      const t2 = buildAnthropicRaw(sid, [
        { role: 'user', content: 'continue' },
        { role: 'assistant', content: 'Step 1 done.' },
        { role: 'user', content: 'continue' }
      ])
      const ctx2 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t2.headers,
        sessionId: sid,
        rawBody: t2.rawBody
      })
      store.commitInjection({
        db,
        ctx: ctx2,
        injectedText: '<prior-knowledge>\nOCC_1_DROP\n</prior-knowledge>',
        memoryIds: ['m-occ-1'],
        kind: 'prompt'
      })

      // Rewind second "continue" to a different prompt
      const t3 = buildAnthropicRaw(sid, [
        { role: 'user', content: 'continue' },
        { role: 'assistant', content: 'Step 1 done.' },
        { role: 'user', content: 'Actually stop and inspect config' }
      ])
      const ctx3 = await store.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: t3.headers,
        sessionId: sid,
        rawBody: t3.rawBody
      })
      expect(ctx3.compacted).toBe(false)
      expect(ctx3.compactionEpoch).toBe(0)
      expect(ctx3.prunedAnchorCount).toBe(1)
      expect(ctx3.replayedIds).toEqual(['m-occ-0'])

      const rows = db
        .query<{ occurrence_idx: number; memory_ids_json: string }, [string]>(
          'SELECT occurrence_idx, memory_ids_json FROM session_injections WHERE session_id = ? ORDER BY occurrence_idx ASC'
        )
        .all(sid)
      expect(rows).toEqual([{ occurrence_idx: 0, memory_ids_json: '["m-occ-0"]' }])
    } finally {
      db.close(false)
    }
  })

  it('delegates all persistence strictly through SessionInjectionRepo (fake repo spy verifies partial prune & zero writes on replay_only)', async () => {
    const prunedCalls: Array<{ epoch: number; keys: string[] }> = []
    const advanceCalls: number[] = []
    const touchCalls: number[] = []
    const commitCalls: number[] = []

    const sid = 'sess-fake-repo'
    const tSetup = buildAnthropicRaw(sid, [
      { role: 'user', content: 'Keep this prompt' },
      { role: 'assistant', content: 'Ok.' },
      { role: 'user', content: 'Drop this prompt' }
    ])
    const setupParsed = JSON.parse(tSetup.rawBody) as Record<string, unknown>
    const { analyzeAnthropicRequest } = await import('../src/anthropic-parser.js')
    const analyzed = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: tSetup.headers,
      body: setupParsed
    })
    const keepAnchor = analyzed.anchorsInRequest[0]!
    const dropAnchor = analyzed.anchorsInRequest[1]!

    let rows: StoredInjectionRow[] = [
      {
        anchorKey: keepAnchor.anchorKey,
        anchorKind: 'prompt',
        occurrenceIdx: 0,
        injectedText: '<prior-knowledge>\nSPY_KEEP\n</prior-knowledge>',
        memoryIds: ['spy-1'],
        createdAt: 1000
      },
      {
        anchorKey: dropAnchor.anchorKey,
        anchorKind: 'prompt',
        occurrenceIdx: 0,
        injectedText: '<prior-knowledge>\nSPY_DROP\n</prior-knowledge>',
        memoryIds: ['spy-2'],
        createdAt: 2000
      }
    ]

    const fakeRepo: SessionInjectionRepo = {
      readSessionEpochState: () => ({ maxEpoch: 0, lastProgressBytes: 500 }),
      loadEpochInjections: () => [...rows],
      pruneInjectionsByKeys: (_db, _sid, _prov, epoch, keys) => {
        prunedCalls.push({ epoch, keys })
        const keySet = new Set(keys)
        const before = rows.length
        rows = rows.filter(r => !keySet.has(r.anchorKey))
        return before - rows.length
      },
      pruneInjectionsByAnchors: (_db, _sid, _prov, _epoch, anchors) => {
        const before = rows.length
        rows = rows.filter(
          r => !anchors.some(a => a.anchorKey === r.anchorKey && a.occurrenceIdx === r.occurrenceIdx)
        )
        return before - rows.length
      },
      advanceCompactionEpochTx: () => {
        advanceCalls.push(1)
        return { previousEpoch: 0, newEpoch: 1 }
      },
      commitInjectionTx: (_db, params) => {
        commitCalls.push(params.memoryIds.length)
        return { inserted: true, injectedCount: params.memoryIds.length }
      },
      touchActiveSessionProgress: () => {
        touchCalls.push(1)
      }
    }

    const fakeDb = {} as Parameters<SessionInjectionStore['prepareTurn']>[0]['db']
    const store = new SessionInjectionStore({ repo: fakeRepo })

    // 1. replay_only with partial history replays SPY_KEEP with ZERO prune/advance/touch calls
    const tSub = buildAnthropicRaw(sid, [{ role: 'user', content: 'Keep this prompt' }])
    const ctxSub = await store.prepareTurn({
      db: fakeDb,
      provider: 'anthropic',
      path: '/v1/messages',
      headers: tSub.headers,
      sessionId: sid,
      rawBody: tSub.rawBody,
      mode: 'replay_only'
    })
    expect(ctxSub.kind).toBe('replay')
    expect(ctxSub.replayedIds).toEqual(['spy-1'])
    expect(prunedCalls).toHaveLength(0)
    expect(advanceCalls).toHaveLength(0)
    const subRes = store.recordNoopOrReplay({ db: fakeDb, ctx: ctxSub })
    expect(subRes.modified).toBe(true)
    expect(subRes.body).toContain('SPY_KEEP')
    expect(touchCalls).toHaveLength(0)

    // 2. full mode with partial loss calls pruneInjectionsByKeys ONLY for dropAnchor and does NOT bump epoch
    const tRewind = buildAnthropicRaw(sid, [
      { role: 'user', content: 'Keep this prompt' },
      { role: 'assistant', content: 'Ok.' },
      { role: 'user', content: 'Edited prompt' }
    ])
    const ctxRewind = await store.prepareTurn({
      db: fakeDb,
      provider: 'anthropic',
      path: '/v1/messages',
      headers: tRewind.headers,
      sessionId: sid,
      rawBody: tRewind.rawBody,
      mode: 'full'
    })
    expect(ctxRewind.compacted).toBe(false)
    expect(ctxRewind.replayedIds).toEqual(['spy-1'])
    expect(ctxRewind.prunedAnchorCount).toBe(1)
    expect(prunedCalls).toEqual([{ epoch: 0, keys: [dropAnchor.anchorKey] }])
    expect(advanceCalls).toHaveLength(0)

    const committed = store.commitInjection({
      db: fakeDb,
      ctx: ctxRewind,
      injectedText: '<prior-knowledge>\nSPY_NEW\n</prior-knowledge>',
      memoryIds: ['spy-3'],
      kind: 'prompt'
    })
    expect(committed.modified).toBe(true)
    expect(committed.body).toContain('SPY_KEEP')
    expect(committed.body).toContain('SPY_NEW')
    expect(commitCalls).toEqual([1])
  })
})
