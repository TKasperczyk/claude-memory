import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'bun:test'
import {
  DEFAULT_SERVER_EMBEDDING_DIM,
  LEGACY_CONTEXT_PREAMBLES,
  MAX_ERROR_TOOL_RESULT_CHARS,
  MAX_TOOL_INPUT_CHARS,
  MAX_TOOL_RESULT_CHARS,
  NEW_EVENTS_BOUNDARY_MARKER,
  emptyTokenUsage,
  type CoreTranscriptEvent,
  type DiscoveryRecord,
  type EmbeddingClient,
  type ExtractionRun,
  type LlmCompletionRequest,
  type LlmCompletionResponse,
  type LlmTransport
} from '@claude-memory/core'
import { listExtractionRuns } from '../src/analytics/queries.js'
import { analyzeAnthropicRequest } from '../src/anthropic-parser.js'
import { NamespaceDbPool } from '../src/db.js'
import { analyzeGeminiRequest } from '../src/gemini-parser.js'
import { SERVER_CONTEXT_PREAMBLE } from '../src/retrieval-service.js'
import { stripInjectedAndMachineText } from '../src/text-sanitize.js'
import {
  DEFAULT_EXTRACTION_CHUNK_MAX_CHARS,
  MAX_INCREMENTAL_OVERLAP_CHARS
} from '../src/session-extractor.js'
import {
  DEFAULT_MARATHON_COOLDOWN_MS,
  MARATHON_CHAR_THRESHOLD,
  SessionObserver
} from '../src/session-observer.js'
import { measureEventsChars } from '../src/session-wire-mapper.js'
import {
  HELPFUL_NOTICE_ONBOARDING_LIMIT,
  ackHelpfulNotice,
  getDeliveredHelpfulNoticeCount,
  peekPendingHelpfulNotice
} from '../src/sqlite-helpful-notices.js'
import {
  SqliteSessionObserverStore,
  createNamespaceAdapters
} from '../src/store-adapter.js'
import { createSqliteSessionInjectionRepo } from '../src/sqlite-sessions.js'
import { SessionInjectionStore } from '../src/turn-injector.js'
import { VectorIndexCache } from '../src/vector-index.js'
import { extractCompactObserveSnapshot } from '../src/wire-utils.js'
import {
  GEMINI_COMMAND,
  GEMINI_COMPACTION_PROMPT,
  GEMINI_CWD,
  GEMINI_ERROR,
  GEMINI_PATH,
  GEMINI_PROJECT,
  GEMINI_SESSION,
  geminiBody,
  geminiCall,
  geminiResult,
  geminiUser
} from './gemini-fixture.js'

const DIM = DEFAULT_SERVER_EMBEDDING_DIM
const HELPFUL_RATING_SUMMARY = 'Recalled WAL settings and verified the journal mode.'
const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cm-proxy-observer-test-'))
  tempDirs.push(dir)
  return dir
}

function unitBasis(index: number, secondary?: number, weight = 0.2): number[] {
  const vec = new Array<number>(DIM).fill(0)
  vec[index % DIM] = 1
  if (secondary !== undefined) vec[secondary % DIM] += weight
  let norm = 0
  for (let i = 0; i < DIM; i += 1) norm += vec[i] * vec[i]
  norm = Math.sqrt(norm)
  return vec.map(v => v / norm)
}

function makeEmbedder(onCall?: (texts: string[], apiKey?: string) => void): EmbeddingClient {
  return {
    dimensions: DIM,
    async embed(texts, options) {
      onCall?.(texts, options?.apiKey)
      return texts.map(() => new Float32Array(unitBasis(5)))
    }
  }
}

function setupHelpfulRating(llm: LlmTransport) {
  const namespace = 'obs_helpful_rating'
  const userId = 'rating-user'
  const memoryId = 'rating-memory'
  const injectedAt = 1_000
  const promptArrivalMs = injectedAt + 100
  const clock = { now: () => promptArrivalMs }
  const pool = new NamespaceDbPool({ dataDir: makeTempDir(), clock })
  const vectorCache = new VectorIndexCache({ dim: DIM })
  const embedder = makeEmbedder()
  const observer = new SessionObserver({ dbPool: pool, clock, vectorCache, baseEmbedder: embedder, llm })
  const observerStore = new SqliteSessionObserverStore({ namespace, dbPool: pool, clock })
  const db = pool.getDb(namespace)
  const repo = createSqliteSessionInjectionRepo()
  const adapters = createNamespaceAdapters({ namespace, dbPool: pool, clock, vectorCache, embedder })
  const initialPrompt = 'Run the SQLite migration and verify the journal mode'
  const resultText = 'The migration completed and SQLite reported WAL mode.'
  const followUpPrompt = 'That succeeded. Proceed to the next task.'
  adapters.settingsStore.saveSettings({ extractionMinTokens: 0 })
  const seed = (
    sessionId: string,
    provider: 'anthropic' | 'openai' = 'anthropic',
    events: CoreTranscriptEvent[] = [
      { type: 'user', text: initialPrompt, timestampMs: injectedAt - 1 },
      { type: 'assistant', text: resultText, timestampMs: injectedAt + 1 }
    ]
  ) => {
    repo.commitInjectionTx(db, {
      sessionId, provider, userId, epoch: 0, anchorKey: 'initial', anchorKind: 'prompt',
      occurrenceIdx: 0, injectedText: 'Use PRAGMA journal_mode = WAL',
      memoryIds: [memoryId], nowMs: injectedAt
    })
    observerStore.appendEvents({ sessionId, provider, events })
    return { namespace, sessionId, provider, userId, promptArrivalMs, incomingPromptText: followUpPrompt }
  }
  return {
    initialPrompt, resultText, followUpPrompt, memoryId, injectedAt, db, observer, observerStore,
    seed,
    async close() {
      await observer.stop()
      pool.closeAll()
    }
  }
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

describe('session-observer.ts — async observer, triggers, reconciliation & rating', () => {
  it('scrubs tool output and arguments before SQLite persistence and legacy events before extraction', async () => {
    const namespace = 'observe_secret_redaction'
    const provider = 'anthropic' as const
    const sessionId = 'sess-raw-secret-redaction'
    const snapshotSessionId = 'sess-snapshot-secret-redaction'
    const legacyId = 'sess-legacy-secret-redaction'
    const toolId = 'toolu_redaction'
    const internalSecret = 'internal-fixture-789'
    const OAuthSecret = 'oauth-fixture-456'
    const apiKey = `ap-${'df'.repeat(24)}`
    const privateKeyLine = 'fixture-private-key-material'
    const privateKey = [
      '-----BEGIN PRIVATE KEY-----',
      privateKeyLine.repeat(MAX_TOOL_RESULT_CHARS),
      '-----END PRIVATE KEY-----'
    ].join('\n')
    const userText = `Inspect audit findings.\nFALLBACK_AUTH_TOKEN=${internalSecret}`
    const assistantText = `Audit results copied from ${apiKey}`
    const outputText = `PORT=8080\nGOOGLE_OAUTH_CLIENT_SECRET=${OAuthSecret}\n${privateKey}\nDB_PATH=/opt/app/data`
    const toolInput = { command: `JEV_API_KEY=${OAuthSecret} printenv`, config: { internalSecret } }
    const emittedSecret = 'fixture-pg-password-from-llm'
    const clippedSecret = 'fixture-db-password-from-write'
    const clipAt = 16 * 1024
    const clippedWrite = JSON.stringify({
      file_path: '.env', content: `PORT=1000\nDB_PASSWORD=${clippedSecret}\n${'x'.repeat(clipAt)}`
    }).slice(0, clipAt)
    const embeddingInputs: string[] = []
    const extractionPrompts: string[] = []
    const pool = new NamespaceDbPool({ dataDir: makeTempDir() })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    const embedder = makeEmbedder(texts => embeddingInputs.push(...texts))
    const observer = new SessionObserver({
      dbPool: pool, vectorCache, baseEmbedder: embedder,
      llm: {
        async complete(req) {
          extractionPrompts.push(String(req.messages[0]!.content))
          const records = extractionPrompts.length === 1 ? [{
            type: 'discovery', scope: 'global', what: 'The service accepts a database password', where: '.env',
            evidence: `Tool result included PGPASSWORD=${emittedSecret}`, confidence: 'verified',
            sourceExcerpt: 'Inspect audit findings.'
          }] : []
          return { toolUse: { name: 'emit_records', input: { records } }, usage: emptyTokenUsage() }
        }
      }
    })
    try {
      const { store, settingsStore } = createNamespaceAdapters({ namespace, dbPool: pool, vectorCache, embedder })
      settingsStore.saveSettings({ extractionMinTokens: 0, extractionContextOverlapTurns: 1 })
      const requestBody = {
        messages: [
          { role: 'user', content: userText },
          { role: 'assistant', content: [{ type: 'tool_use', id: toolId, name: 'Bash', input: toolInput }] },
          { role: 'user', content: [{ type: 'tool_result', tool_use_id: toolId, content: outputText }] }
        ]
      }
      const requestPath = '/v1/messages'
      const observe = {
        namespace, provider, path: requestPath, assistantText,
        toolCalls: [{ name: 'Write', input: clippedWrite }]
      }
      observer.enqueue({ ...observe, sessionId, requestBody })
      await observer.flushSession(namespace, sessionId, 'compaction', { provider })

      const db = pool.getDb(namespace)
      expect(embeddingInputs.join('\n')).toContain('PGPASSWORD=[REDACTED]')
      expect(embeddingInputs.join('\n')).not.toContain(emittedSecret)
      const stored = await store.listEarlierSessionRecords(sessionId, provider, 5)
      expect(stored).toMatchObject([
        { evidence: 'Tool result included PGPASSWORD=[REDACTED]' }
      ])
      const selectEvents = db.query<{ events_json: string }, [string]>(
        'SELECT events_json FROM active_sessions WHERE session_id = ?'
      )
      const persisted = selectEvents.get(sessionId)!.events_json
      expect(JSON.parse(persisted)).toMatchObject([
        { type: 'user', text: 'Inspect audit findings.\nFALLBACK_AUTH_TOKEN=[REDACTED]' },
        { type: 'tool_call', input: {
          command: 'JEV_API_KEY=[REDACTED] printenv', config: { internalSecret: '[REDACTED]' }
        } },
        { type: 'tool_result', outputText: 'PORT=8080\nGOOGLE_OAUTH_CLIENT_SECRET=[REDACTED]\n[REDACTED]\nDB_PATH=/opt/app/data' },
        { type: 'tool_call', name: 'Write', input: clippedWrite.replace(clippedSecret, '[REDACTED]') },
        { type: 'assistant', text: 'Audit results copied from [REDACTED]' }
      ])
      expect(requestBody.messages[1]!.content).toEqual([{ type: 'tool_use', id: toolId, name: 'Bash', input: toolInput }])
      expect(toolInput.config.internalSecret).toBe(internalSecret)

      const wire = analyzeAnthropicRequest({
        path: requestPath,
        headers: { 'x-app': 'cli', 'user-agent': 'claude-cli/2.1.331' },
        body: requestBody,
        sessionId: snapshotSessionId
      })
      const snapshot = extractCompactObserveSnapshot(wire, requestBody)!
      const snapshotId = observer.putPreparedSnapshot(namespace, snapshot)
      observer.enqueue({ ...observe, sessionId: snapshotSessionId, snapshotId })
      await observer.flushSession(namespace, snapshotSessionId, 'compaction', { provider })
      const fromSnapshot = selectEvents.get(snapshotSessionId)!.events_json
      expect(fromSnapshot).not.toContain(privateKeyLine)
      expect(fromSnapshot).toContain('DB_PATH=/opt/app/data')

      // Simulate rows written before redaction existed by bypassing the store's writer.
      const legacyEvents: CoreTranscriptEvent[] = [
        { type: 'assistant', text: 'Older turn already extracted.' },
        { type: 'user', text: userText },
        { type: 'tool_call', name: 'Bash', input: toolInput },
        { type: 'assistant', text: assistantText },
        { type: 'tool_result', name: 'Bash', outputText }
      ]
      const now = Date.now()
      db.run(`INSERT INTO active_sessions (session_id, provider, created_at, last_seen_at, events_json)
              VALUES (?, ?, ?, ?, ?)`, legacyId, provider, now, now, JSON.stringify(legacyEvents))
      const observerStore = new SqliteSessionObserverStore({ namespace, dbPool: pool })
      observerStore.appendEvents({ sessionId: legacyId, provider, events: [{ type: 'assistant', text: assistantText }] })
      const appended = JSON.parse(selectEvents.get(legacyId)!.events_json)
      expect(appended.slice(0, -1)).toEqual(legacyEvents)
      expect(appended.at(-1)).toEqual({ type: 'assistant', text: 'Audit results copied from [REDACTED]' })
      await observer.flushSession(namespace, legacyId, 'compaction', { provider })
      expect(JSON.parse(selectEvents.get(legacyId)!.events_json)).toEqual(appended.slice(1))
      expect(extractionPrompts).toHaveLength(3)
      for (const prompt of extractionPrompts) {
        for (const value of [internalSecret, OAuthSecret, apiKey, privateKeyLine, clippedSecret]) expect(prompt).not.toContain(value)
        expect(prompt).toContain('FALLBACK_AUTH_TOKEN=[REDACTED]')
        expect(prompt).toContain('"internalSecret": "[REDACTED]"')
        expect(prompt).toContain('GOOGLE_OAUTH_CLIENT_SECRET=[REDACTED]')
        expect(prompt).toContain('DB_PATH=/opt/app/data')
      }
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('switches mid-session, extraction, and fallback ratings to terse after the tenth delivery', async () => {
    const calls: LlmCompletionRequest[] = []
    let forceFallback = false
    const recordsTool = 'emit_records'
    const usefulnessTool = 'emit_usefulness'
    const fixture = setupHelpfulRating({
      async complete(req) {
        calls.push(req)
        const name = req.tools![0]!.name
        const usage = emptyTokenUsage()
        if (name === recordsTool && forceFallback) return { usage }
        const ids = [fixture.memoryId]
        const input = name === recordsTool ? { records: [], helpfulMemoryIds: ids } : { helpfulIds: ids }
        return { toolUse: { name, input: { ...input, helpfulSummary: HELPFUL_RATING_SUMMARY } }, usage }
      }
    })
    const { db, observer, seed } = fixture
    try {
      const onboarding = seed('mid-session-onboarding')
      const { userId } = onboarding
      db.run(
        'INSERT INTO helpful_notice_delivery_counts (user_id, delivered_count) VALUES (?, ?)',
        userId, HELPFUL_NOTICE_ONBOARDING_LIMIT - 1
      )

      for (const [label, midSession, maxLength] of [
        ['onboarding', onboarding, 220],
        ['terse', seed('mid-session-terse'), 180]
      ] as const) {
        await observer.scheduleHelpfulRating(midSession)
        const merged = seed(`merged-${label}`)
        await observer.flushSession(merged.namespace, merged.sessionId, 'idle', { provider: merged.provider })
        const fallback = seed(`fallback-${label}`)
        forceFallback = true
        await observer.flushSession(fallback.namespace, fallback.sessionId, 'idle', { provider: fallback.provider })
        forceFallback = false

        const tools = calls.splice(0).map(req => req.tools![0]!)
        expect(tools.map(tool => tool.name)).toEqual([usefulnessTool, recordsTool, recordsTool, usefulnessTool])
        for (const tool of tools) {
          expect(tool.input_schema).toMatchObject({ properties: { helpfulSummary: { maxLength } } })
        }

        if (midSession === onboarding) {
          const notice = peekPendingHelpfulNotice(db, midSession, midSession.promptArrivalMs)
          expect(notice?.summary).toBe(HELPFUL_RATING_SUMMARY)
          ackHelpfulNotice(db, userId, notice!.id, midSession.promptArrivalMs)
          expect(getDeliveredHelpfulNoticeCount(db, userId)).toBe(HELPFUL_NOTICE_ONBOARDING_LIMIT)
        }
      }
    } finally {
      await fixture.close()
    }
  })

  it('keeps valid positive verdicts but drops extraction summaries that also cite an unknown ID', async () => {
    const fixture = setupHelpfulRating({
      async complete(req) {
        const name = req.tools![0]!.name
        const input = {
          records: [], helpfulMemoryIds: [fixture.memoryId, 'unknown'], helpfulSummary: HELPFUL_RATING_SUMMARY
        }
        return { toolUse: { name, input }, usage: emptyTokenUsage() }
      }
    })
    try {
      const { namespace, sessionId, provider } = fixture.seed('mixed-unknown-rating')
      await fixture.observer.flushSession(namespace, sessionId, 'idle', { provider })
      expect(fixture.db.query('SELECT memory_id, auto_verdict FROM session_memory_verdicts').all())
        .toEqual([{ memory_id: fixture.memoryId, auto_verdict: 'helpful' }])
      expect(fixture.db.query('SELECT id FROM pending_helpful_notices').all()).toEqual([])
    } finally {
      await fixture.close()
    }
  })

  it('advances the helpfulness cursor for empty, unknown-ID and truncated ratings without writing verdicts', async () => {
    const calls: LlmCompletionRequest[] = []
    let response: LlmCompletionResponse
    const fixture = setupHelpfulRating({
      async complete(req) {
        calls.push(req)
        return response
      }
    })
    const { memoryId, observer, observerStore, db, seed, injectedAt } = fixture
    try {
      for (const [label, helpfulIds, stopReason] of [
        ['empty', [], 'tool_use'],
        ['unknown-id', [memoryId, 'unknown'], 'tool_use'],
        ['truncated', [memoryId], 'max_tokens']
      ] as const) {
        response = {
          toolUse: { name: 'emit_usefulness', input: { helpfulIds, helpfulSummary: HELPFUL_RATING_SUMMARY } },
          usage: emptyTokenUsage(),
          stopReason
        }
        const prompt = seed(label)
        await observer.scheduleHelpfulRating(prompt)
        expect(observerStore.loadSession(prompt.sessionId, prompt.provider)).toMatchObject({
          helpfulRatedThrough: injectedAt, ratedMemoryIds: [], countedMemoryCount: 0, ratedMemoryCount: 0
        })
        await observer.scheduleHelpfulRating({ ...prompt, promptArrivalMs: prompt.promptArrivalMs + 1 })
      }
      expect(calls).toHaveLength(3)

      const noEvidence = seed('no-evidence', 'anthropic', [
        { type: 'user', text: fixture.initialPrompt, timestampMs: injectedAt }
      ])
      await observer.scheduleHelpfulRating(noEvidence)
      expect(observerStore.loadSession(noEvidence.sessionId, noEvidence.provider)?.helpfulRatedThrough).toBe(injectedAt)
      const staleEvidence = seed('stale-evidence', 'anthropic', [
        { type: 'user', text: fixture.initialPrompt, timestampMs: injectedAt - 1 },
        { type: 'assistant', text: fixture.resultText, timestampMs: injectedAt - 1 }
      ])
      await observer.scheduleHelpfulRating(staleEvidence)
      expect(observerStore.loadSession(staleEvidence.sessionId, staleEvidence.provider)?.helpfulRatedThrough).toBe(injectedAt)
      expect(calls).toHaveLength(3)
      expect(db.query('SELECT memory_id FROM session_memory_verdicts').all()).toEqual([])
      expect(db.query('SELECT id FROM pending_helpful_notices').all()).toEqual([])
    } finally {
      await fixture.close()
    }
  })

  it('keeps bounded hindsight and skips duplicate ratings when a terminal flush wins the race', async () => {
    const started = Promise.withResolvers<LlmCompletionRequest>()
    const release = Promise.withResolvers<void>()
    const fixture = setupHelpfulRating({
      async complete(req) {
        const name = req.tools![0]!.name
        const usage = emptyTokenUsage()
        if (name === 'emit_usefulness') {
          started.resolve(req)
          await release.promise
          return {
            toolUse: { name, input: { helpfulIds: [fixture.memoryId], helpfulSummary: HELPFUL_RATING_SUMMARY } },
            usage
          }
        }
        return {
          toolUse: {
            name, input: { records: [], helpfulMemoryIds: [fixture.memoryId], helpfulSummary: HELPFUL_RATING_SUMMARY }
          },
          usage
        }
      }
    })
    const { observer, observerStore, db, seed, injectedAt, initialPrompt, resultText, followUpPrompt } = fixture
    const events: CoreTranscriptEvent[] = [
      { type: 'user', text: 'Older unrelated turn', timestampMs: injectedAt },
      { type: 'assistant', text: 'Older unrelated response', timestampMs: injectedAt },
      { type: 'user', text: initialPrompt, timestampMs: injectedAt },
      ...Array.from({ length: 5 }, (_, i): CoreTranscriptEvent => ({
        type: 'assistant', text: `Log ${i} ${'x'.repeat(16_000)}`, timestampMs: injectedAt
      })),
      { type: 'assistant', text: resultText, timestampMs: injectedAt }
    ]
    try {
      const prompt = seed('flush-race', 'anthropic', events)
      const rating = observer.scheduleHelpfulRating(prompt)
      const request = await started.promise
      const transcript = request.messages[0]!.content.split('\n\nTranscript:\n')[1]!
      expect(transcript.length).toBeLessThanOrEqual(48_000)
      expect(transcript).toContain(initialPrompt)
      expect(transcript).toContain(resultText)
      expect(transcript).not.toContain('Older unrelated turn')
      expect(transcript.trimEnd().endsWith(followUpPrompt)).toBe(true)

      await observer.flushSession(prompt.namespace, prompt.sessionId, 'idle', { provider: prompt.provider })
      const notices = () => db.query('SELECT helpful_memory_ids_json, delivered_at FROM pending_helpful_notices').all()
      const expected = [{ helpful_memory_ids_json: JSON.stringify([fixture.memoryId]), delivered_at: null }]
      expect(notices()).toEqual(expected)

      release.resolve()
      await rating
      expect(notices()).toEqual(expected)
      expect(observerStore.loadSession(prompt.sessionId, prompt.provider)).toMatchObject({
        helpfulRatedThrough: injectedAt, ratedMemoryIds: [fixture.memoryId]
      })
    } finally {
      release.resolve()
      await fixture.close()
    }
  })

  it('limits mid-session ratings to two in flight and aborts both when the observer stops', async () => {
    const started = Promise.withResolvers<void>()
    const release = Promise.withResolvers<void>()
    const calls: LlmCompletionRequest[] = []
    const fixture = setupHelpfulRating({
      async complete(req) {
        calls.push(req)
        if (calls.length === 2) started.resolve()
        await release.promise
        return { usage: emptyTokenUsage() }
      }
    })
    const { observer, observerStore, seed } = fixture
    try {
      const first = seed('shared-id')
      const second = seed(first.sessionId, 'openai')
      const skipped = seed('over-capacity')
      const firstRating = observer.scheduleHelpfulRating(first)
      await observer.scheduleHelpfulRating(first)
      const secondRating = observer.scheduleHelpfulRating(second)
      await started.promise
      await observer.scheduleHelpfulRating(skipped)
      expect(calls).toHaveLength(2)
      await observer.stop()
      await Promise.all([firstRating, secondRating])
      expect(calls.every(call => call.signal?.aborted)).toBe(true)
      for (const prompt of [first, second, skipped]) {
        expect(observerStore.loadSession(prompt.sessionId, prompt.provider)?.helpfulRatedThrough).toBe(0)
      }
    } finally {
      release.resolve()
      await fixture.close()
    }
  })

  it('keeps the initiating prompt after imported history, preserves marathon triggers on drain, and suppresses mixed or manually-rejected notices', async () => {
    const importedTranscript = Promise.withResolvers<string>()
    const partialStarted = Promise.withResolvers<void>()
    const partialRelease = Promise.withResolvers<void>()
    let marathonExtractions = 0
    const memoryA = 'mem-race-a'
    const memoryB = 'mem-race-b'
    const namespace = 'obs_helpful_edge_fixes'
    const userId = 'rating-user'
    const injectedAt = 1_000
    const promptArrivalMs = injectedAt + 100
    const clock = { now: () => promptArrivalMs }
    const pool = new NamespaceDbPool({ dataDir: makeTempDir(), clock })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    const embedder = makeEmbedder()
    const observer = new SessionObserver({
      dbPool: pool,
      clock,
      vectorCache,
      baseEmbedder: embedder,
      marathonCharThreshold: 200,
      marathonCooldownMs: 0,
      llm: {
        async complete(req) {
          const toolName = req.tools![0]!.name
          const content = req.messages[0]!.content
          if (toolName === 'emit_records') {
            marathonExtractions += 1
            return { toolUse: { name: toolName, input: { records: [], helpfulMemoryIds: [] } }, usage: emptyTokenUsage() }
          }
          if (content.includes('imported-match-prompt')) {
            importedTranscript.resolve(content.split('\n\nTranscript:\n')[1]!)
            return { toolUse: { name: toolName, input: { helpfulIds: [] } }, usage: emptyTokenUsage() }
          }
          if (content.includes(memoryB)) {
            partialStarted.resolve()
            await partialRelease.promise
            return {
              toolUse: { name: toolName, input: { helpfulIds: [memoryA, memoryB], helpfulSummary: 'Used A and B.' } },
              usage: emptyTokenUsage()
            }
          }
          return {
            toolUse: { name: toolName, input: { helpfulIds: [memoryA], helpfulSummary: 'Used A.' } },
            usage: emptyTokenUsage()
          }
        }
      }
    })
    const observerStore = new SqliteSessionObserverStore({ namespace, dbPool: pool, clock })
    const db = pool.getDb(namespace)
    const repo = createSqliteSessionInjectionRepo()
    const adapters = createNamespaceAdapters({ namespace, dbPool: pool, clock, vectorCache, embedder })
    adapters.settingsStore.saveSettings({ extractionMinTokens: 0 })

    try {
      // 1. Imported history batch + later newer tool timestamp still retains actual initiating prompt
      const importedSid = 'sess-imported-history'
      repo.commitInjectionTx(db, {
        sessionId: importedSid, provider: 'anthropic', userId, epoch: 0, anchorKey: 'imp', anchorKind: 'prompt',
        occurrenceIdx: 0, injectedText: 'WAL note', memoryIds: [memoryA],
        injectedMemories: [{ id: memoryA, type: 'discovery', snippet: 'WAL note', injectedAt, prompt: 'imported-match-prompt' }],
        nowMs: injectedAt
      })
      observerStore.appendEvents({
        sessionId: importedSid, provider: 'anthropic', userId,
        events: [
          { type: 'user', text: 'Earlier unrelated imported prompt', timestampMs: injectedAt },
          { type: 'assistant', text: 'Earlier unrelated reply', timestampMs: injectedAt },
          { type: 'user', text: 'imported-match-prompt', timestampMs: injectedAt },
          { type: 'assistant', text: 'Used WAL note to run migration.', timestampMs: injectedAt + 20 }
        ]
      })
      await observer.scheduleHelpfulRating({
        namespace, sessionId: importedSid, provider: 'anthropic', userId,
        promptArrivalMs, incomingPromptText: 'Great, continue.'
      })
      const slice = await importedTranscript.promise
      expect(slice).toContain('imported-match-prompt')
      expect(slice).not.toContain('Earlier unrelated imported prompt')

      // 2. Partial flush race suppresses mixed summary while still recording remaining verdict
      const partialSid = 'sess-partial-race'
      repo.commitInjectionTx(db, {
        sessionId: partialSid, provider: 'anthropic', userId, epoch: 0, anchorKey: 'ab', anchorKind: 'prompt',
        occurrenceIdx: 0, injectedText: 'Notes A and B', memoryIds: [memoryA, memoryB], nowMs: injectedAt
      })
      observerStore.appendEvents({
        sessionId: partialSid, provider: 'anthropic', userId,
        events: [
          { type: 'user', text: 'Apply A and B', timestampMs: injectedAt - 1 },
          { type: 'assistant', text: 'Applied both.', timestampMs: injectedAt + 1 }
        ]
      })
      const partialPromise = observer.scheduleHelpfulRating({
        namespace, sessionId: partialSid, provider: 'anthropic', userId,
        promptArrivalMs, incomingPromptText: 'Looks good.'
      })
      await partialStarted.promise
      observerStore.markMemoriesRated(partialSid, [memoryA], undefined, 'anthropic')
      partialRelease.resolve()
      await partialPromise
      expect(db.query('SELECT memory_id, auto_verdict FROM session_memory_verdicts WHERE session_id = ?').all(partialSid))
        .toEqual([{ memory_id: memoryB, auto_verdict: 'helpful' }])
      expect(db.query('SELECT id FROM pending_helpful_notices WHERE session_id = ?').all(partialSid)).toEqual([])

      // 3. Manual unhelpful override suppresses helpful notice enqueueing
      const overrideSid = 'sess-manual-unhelpful'
      repo.commitInjectionTx(db, {
        sessionId: overrideSid, provider: 'anthropic', userId, epoch: 0, anchorKey: 'ov', anchorKind: 'prompt',
        occurrenceIdx: 0, injectedText: 'Note A', memoryIds: [memoryA], nowMs: injectedAt
      })
      observerStore.appendEvents({
        sessionId: overrideSid, provider: 'anthropic', userId,
        events: [
          { type: 'user', text: 'Use A', timestampMs: injectedAt - 1 },
          { type: 'assistant', text: 'Done.', timestampMs: injectedAt + 1 }
        ]
      })
      db.run(
        `INSERT INTO session_memory_verdicts (
          session_id, provider, memory_id, snippet, first_injected_at, last_injected_at,
          user_verdict, user_rated_at, usage_counted
        ) VALUES (?, 'anthropic', ?, 'Note A', ?, ?, 'unhelpful', ?, 0)`,
        overrideSid, memoryA, injectedAt, injectedAt, injectedAt + 5
      )
      await observer.scheduleHelpfulRating({
        namespace, sessionId: overrideSid, provider: 'anthropic', userId,
        promptArrivalMs, incomingPromptText: 'Next step.'
      })
      expect(db.query('SELECT id FROM pending_helpful_notices WHERE session_id = ?').all(overrideSid)).toEqual([])

      // 4. Draining queued marathon-crossing observation inside scheduleHelpfulRating still triggers marathon extraction
      const marathonSid = 'sess-drain-marathon'
      repo.commitInjectionTx(db, {
        sessionId: marathonSid, provider: 'anthropic', userId, epoch: 0, anchorKey: 'm', anchorKind: 'prompt',
        occurrenceIdx: 0, injectedText: 'Note A', memoryIds: [memoryA], nowMs: injectedAt
      })
      observer.enqueue({
        namespace, provider: 'anthropic', path: '/v1/messages', sessionId: marathonSid, userId,
        assistantText: 'x'.repeat(500), toolCalls: []
      })
      await observer.scheduleHelpfulRating({
        namespace, sessionId: marathonSid, provider: 'anthropic', userId,
        promptArrivalMs, incomingPromptText: 'Continue.'
      })
      expect(marathonExtractions).toBeGreaterThanOrEqual(1)
    } finally {
      partialRelease.resolve()
      await observer.stop()
      pool.closeAll()
    }
  })

  it('observes Gemini snapshots and raw history, then extracts the model-role tool failure on compaction', async () => {
    const namespace = 'obs_google'
    const pool = new NamespaceDbPool({ dataDir: makeTempDir() })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    const extractionInputs: string[] = []
    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      defaultOpenRouterApiKey: 'sk-or-observer-google',
      llm: {
        async complete(req) {
          extractionInputs.push(JSON.stringify(req.messages))
          return {
            toolUse: {
              name: 'emit_records',
              input: {
                records: [{
                  type: 'discovery',
                  what: 'Serialize widget-core tests to prevent SQLite lock contention',
                  where: 'widget-core',
                  evidence: GEMINI_ERROR,
                  confidence: 'verified'
                }]
              }
            },
            usage: { inputTokens: 200, outputTokens: 50, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
          }
        }
      }
    })
    try {
      const base = { provider: 'google', path: GEMINI_PATH, namespace, sessionId: GEMINI_SESSION } as const
      const prompt = 'Diagnose the SQLite WAL contention in the widget-core test suite'
      const user = geminiUser(prompt)
      const call = geminiCall()
      const turn1 = geminiBody([user])
      const wire = analyzeGeminiRequest({ path: GEMINI_PATH, headers: {}, body: turn1 })
      const snapshot = extractCompactObserveSnapshot(wire, turn1)!
      const snapshotId = observer.putPreparedSnapshot(namespace, snapshot)
      expect(observer.enqueue({
        ...base,
        snapshotId,
        toolCalls: [{ name: call.functionCall.name, input: call.functionCall.args }]
      })).toBe(true)

      const result = geminiResult()
      const injectedResult = geminiResult(
        `${result.functionResponse.response.output}\n\n<known-failure-matches>injected guidance</known-failure-matches>`
      )
      const history = [
        user,
        { role: 'model', parts: [{ ...call, thoughtSignature: 'opaque' }] },
        { role: 'model', parts: [injectedResult] }
      ]
      const rawBody = JSON.stringify(geminiBody(history))
      const assistantText = 'I reproduced the contention in the test suite. Using a fresh database for each worker and waiting for the first transaction to release its lock avoids the failure in the subsequent rounds. '.repeat(3)
      expect(observer.enqueue({ ...base, requestBody: rawBody, assistantText })).toBe(true)
      while (observer.pendingCount() > 0) await Bun.sleep(5)

      const observerStore = new SqliteSessionObserverStore({ namespace, dbPool: pool })
      const session = observerStore.loadSession(GEMINI_SESSION, 'google')
      expect(session).toMatchObject({ provider: 'google', cwd: GEMINI_CWD, project: GEMINI_PROJECT })
      expect(session?.events.map(event => event.type)).toEqual(['user', 'tool_call', 'tool_result', 'assistant'])
      expect(session?.events[2]).toMatchObject({
        type: 'tool_result',
        name: 'run_command',
        input: { CommandLine: GEMINI_COMMAND },
        isError: true
      })

      const compaction = geminiBody([
        ...history,
        { role: 'model', parts: [{ text: assistantText }] },
        { role: 'user', parts: [{ text: GEMINI_COMPACTION_PROMPT }] }
      ])
      expect(observer.enqueue({ ...base, requestBody: compaction, assistantText: 'Machine summary' })).toBe(true)
      while (observer.pendingCount() > 0) await Bun.sleep(5)
      expect(extractionInputs.some(value => value.includes(prompt) && value.includes(GEMINI_ERROR))).toBe(true)
      expect(extractionInputs.join('\n')).not.toMatch(/USER_REQUEST|metadata text|injected guidance|Machine summary/)
      expect(observerStore.loadSession(GEMINI_SESSION, 'google')?.compactionEpoch).toBe(0)
      expect(observerStore.loadSession(GEMINI_SESSION, 'anthropic')).toBeNull()
      const db = pool.getDb(namespace)
      expect(db.query('SELECT provider, project, first_prompt FROM session_history').get()).toEqual({
        provider: 'google', project: GEMINI_PROJECT, first_prompt: prompt
      })
      expect(db.query('SELECT provider, project FROM extraction_runs').get()).toEqual({
        provider: 'google', project: GEMINI_PROJECT
      })
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('requires both summary text and a prepared snapshot to advance a Google compaction', async () => {
    const namespace = 'obs_google_compaction'
    const pool = new NamespaceDbPool({ dataDir: makeTempDir() })
    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache: new VectorIndexCache({ dim: DIM }),
      baseEmbedder: makeEmbedder(),
      llm: { async complete() { throw new Error('No extraction expected') } }
    })
    try {
      const base = { provider: 'google', path: GEMINI_PATH, namespace, sessionId: GEMINI_SESSION } as const
      const db = pool.getDb(namespace)
      const epoch = () => db.query<{ compaction_epoch: number }, [string, string]>(
        'SELECT compaction_epoch FROM session_epochs WHERE session_id = ? AND provider = ?'
      ).get(base.sessionId, base.provider)?.compaction_epoch ?? 0
      const user = geminiUser('Check the WAL configuration')
      const compaction = geminiBody([user, { role: 'user', parts: [{ text: GEMINI_COMPACTION_PROMPT }] }])
      const wire = analyzeGeminiRequest({ path: GEMINI_PATH, headers: {}, body: compaction })
      const makeSnapshot = () => observer.putPreparedSnapshot(namespace, {
        ...extractCompactObserveSnapshot(wire, null)!, compactionEpoch: epoch()
      })
      const summaryText = 'The prior conversation covered SQLite WAL settings.'
      const acknowledge = async (assistantText?: string, snapshotId?: string) => {
        expect(observer.enqueue({ ...base, isCompaction: true, assistantText, snapshotId })).toBe(true)
        while (observer.pendingCount() > 0) await Bun.sleep(5)
      }

      for (const empty of [undefined, '', ' \n\t ']) {
        await acknowledge(empty, makeSnapshot())
        expect(epoch()).toBe(0)
      }
      await acknowledge(summaryText)
      expect(epoch()).toBe(0)

      const store = new SessionInjectionStore()
      const prepare = (contents: Array<Record<string, unknown>>) => store.prepareTurn({
        db, provider: base.provider, path: base.path, headers: {}, rawBody: JSON.stringify(geminiBody(contents))
      })
      const injectedText = '<prior-knowledge>Configure WAL</prior-knowledge>'
      await prepare([user]).then(ctx => store.commitInjection({
        db, ctx, kind: 'prompt', injectedText, memoryIds: ['before']
      }))
      const summary = { role: 'user', parts: [{ text: `<CONTEXT_SUMMARY>${summaryText}</CONTEXT_SUMMARY>` }] }
      const post = await prepare([summary, user])
      expect(post.compactionEpoch).toBe(1)
      const injected = store.commitInjection({ db, ctx: post, kind: 'prompt', injectedText, memoryIds: ['after'] })
      await acknowledge(summaryText)
      expect(epoch()).toBe(1)
      const retry = await prepare([summary, user])
      expect(store.recordNoopOrReplay({ db, ctx: retry }).body).toBe(injected.body)

      const snapshotId = makeSnapshot()
      await acknowledge(summaryText, snapshotId)
      expect(epoch()).toBe(2)
      await acknowledge(summaryText, snapshotId)
      expect(epoch()).toBe(2)
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('enqueues non-blockingly under slow LLM and rejects cleanly when queue is full', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    const slowLlm: LlmTransport = {
      async complete() {
        await Bun.sleep(50)
        return {
          toolUse: { name: 'emit_records', input: { records: [] } },
          usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm: slowLlm,
      maxQueueSize: 2,
      concurrency: 1
    })

    try {
      const start = performance.now()
      expect(
        observer.enqueue({
          provider: 'anthropic',
          path: '/v1/messages',
          sessionId: 's-q-1',
          namespace: 'obs_q_ns',
          assistantText: 'reply 1'
        })
      ).toBe(true)
      expect(
        observer.enqueue({
          provider: 'openai',
          path: '/codex/responses',
          sessionId: 's-q-2',
          namespace: 'obs_q_ns',
          assistantText: 'reply 2'
        })
      ).toBe(true)
      // 3rd enqueue hits maxQueueSize=2 before setTimeout pumps
      expect(
        observer.enqueue({
          provider: 'anthropic',
          path: '/v1/messages',
          sessionId: 's-q-3',
          namespace: 'obs_q_ns',
          assistantText: 'reply 3'
        })
      ).toBe(false)
      expect(performance.now() - start).toBeLessThan(20)
      expect(observer.pendingCount()).toBe(2)

      await observer.stop()
      expect(observer.pendingCount()).toBe(0)
    } finally {
      pool.closeAll()
    }
  })

  it('deduplicates multi-turn Anthropic & Codex history, strips injected/machine tags, and flushes on compaction without local guidance', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    const llmRequests: LlmCompletionRequest[] = []
    const dirtyCalls: string[] = []
    const embedKeys: Array<string | undefined> = []

    const llm: LlmTransport = {
      async complete(req) {
        llmRequests.push(req)
        return {
          toolUse: {
            name: 'emit_records',
            input: {
              records: [
                {
                  type: 'discovery',
                  what: 'SQLite WAL mode runs cleanly across connections',
                  where: 'src/db.ts',
                  evidence: 'verified in session',
                  confidence: 'verified',
                  sourceExcerpt: 'Configured WAL mode'
                }
              ]
            }
          },
          usage: { inputTokens: 100, outputTokens: 40, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder((_texts, apiKey) => embedKeys.push(apiKey)),
      llm,
      onNamespaceDirty: (ns) => dirtyCalls.push(ns)
    })

    try {
      const ccAssistant1 =
        'Use PRAGMA journal_mode = WAL; with PRAGMA busy_timeout = 5000 before switching journal mode so concurrent SQLite readers and writers never collide on WAL initialization or transaction locks across parallel worker tasks in production.'
      const ccAssistant2 =
        'Configured WAL mode with busy_timeout=5000 and verified PRAGMA synchronous = NORMAL, foreign_keys = ON, and temp_store = MEMORY across all namespace handles in the database pool.'

      // Turn 1 Anthropic (with injected prior-knowledge + system-reminder + SERVER_CONTEXT_PREAMBLE)
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-cc-1',
        namespace: 'obs_delta_ns',
        openRouterApiKey: 'sk-or-cc-session',
        requestBody: JSON.stringify({
          system: [{ type: 'text', text: '<env>\nPrimary working directory: /srv/myrepo\n</env>' }],
          messages: [
            {
              role: 'user',
              content: [
                {
                  type: 'text',
                  text: `<system-reminder>Ignore this</system-reminder>\nHow do we enable WAL?\n\n${SERVER_CONTEXT_PREAMBLE}\n<prior-knowledge>\n- old injected fact\n</prior-knowledge>`
                }
              ]
            }
          ]
        }),
        assistantText: ccAssistant1,
        toolCalls: [{ id: 'tc_1', name: 'Bash', input: { command: 'sqlite3 test.db "PRAGMA journal_mode;"' } }]
      })

      // Turn 2 Anthropic (full history including Turn 1)
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-cc-1',
        namespace: 'obs_delta_ns',
        requestBody: JSON.stringify({
          system: [{ type: 'text', text: '<env>\nPrimary working directory: /srv/myrepo\n</env>' }],
          messages: [
            { role: 'user', content: 'How do we enable WAL?' },
            { role: 'assistant', content: [{ type: 'text', text: ccAssistant1 }] },
            {
              role: 'user',
              content: [
                { type: 'tool_result', tool_use_id: 'tc_1', content: 'wal\n<known-failure-matches>ignore</known-failure-matches>' },
                { type: 'text', text: 'Now verify busy_timeout' }
              ]
            }
          ]
        }),
        assistantText: ccAssistant2
      })

      // Wait for queue to drain
      while (observer.pendingCount() > 0) {
        await Bun.sleep(5)
      }

      const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_delta_ns', dbPool: pool })
      const loaded = observerStore.loadSession('sess-cc-1')!
      expect(loaded.project).toBe('repo:myrepo')
      // Turn 1 user was NOT duplicated on Turn 2
      const userTexts = loaded.events.filter(e => e.type === 'user').map(e => (e as { text: string }).text)
      expect(userTexts).toEqual(['How do we enable WAL?', 'Now verify busy_timeout'])
      expect(JSON.stringify(loaded.events)).not.toContain('old injected fact')
      expect(JSON.stringify(loaded.events)).not.toContain('Ignore this')
      expect(JSON.stringify(loaded.events)).not.toContain('call search_memories')

      // Trigger compaction via /observe header
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        headers: { 'x-cc-compaction-request': '1' },
        sessionId: 'sess-cc-1',
        namespace: 'obs_delta_ns'
      })
      while (observer.pendingCount() > 0) {
        await Bun.sleep(5)
      }

      expect(llmRequests).toHaveLength(1)
      const sysBlocks = llmRequests[0].system as Array<{ text: string }>
      const sysPrompt = sysBlocks.map(b => b.text).join('\n')
      expect(sysPrompt).not.toContain('Tier-0 static docs')
      expect(sysPrompt).not.toContain('memory_write')
      expect(embedKeys).toEqual(['sk-or-cc-session'])
      expect(dirtyCalls).toEqual(['obs_delta_ns'])

      // Back-to-back compaction skips LLM (0 extra calls)
      await observer.flushSession('obs_delta_ns', 'sess-cc-1', 'compaction')
      expect(llmRequests).toHaveLength(1)

      // Codex full-history + /codex/responses/compact path
      const codexAns1 =
        'Codex answer 1: verified SQLite WAL settings, busy_timeout configuration, and incremental overlap indexing for multi-turn session capture across full-history requests.'
      const codexAns2 =
        'Codex answer 2: confirmed compaction triggers flush buffered session events, bump compaction_epoch cleanly, and avoid duplicating earlier conversation turns in active_sessions.'
      observer.enqueue({
        provider: 'openai',
        path: '/codex/responses',
        sessionId: 'sess-codex-1',
        namespace: 'obs_delta_ns',
        requestBody: JSON.stringify({
          input: [
            {
              role: 'user',
              content: '<environment_context><cwd>/srv/codex-repo</cwd></environment_context>\nFirst codex question about WAL locking and compaction checkpointing'
            }
          ]
        }),
        assistantText: codexAns1
      })
      observer.enqueue({
        provider: 'openai',
        path: '/codex/responses',
        sessionId: 'sess-codex-1',
        namespace: 'obs_delta_ns',
        requestBody: JSON.stringify({
          input: [
            { role: 'user', content: 'First codex question about WAL locking and compaction checkpointing' },
            { role: 'assistant', content: codexAns1 },
            { role: 'user', content: 'Second codex question about delta compaction and flush ordering' }
          ]
        }),
        assistantText: codexAns2
      })
      observer.enqueue({
        provider: 'openai',
        path: '/codex/responses/compact',
        sessionId: 'sess-codex-1',
        namespace: 'obs_delta_ns'
      })
      while (observer.pendingCount() > 0) {
        await Bun.sleep(5)
      }
      expect(llmRequests).toHaveLength(2)
      const codexState = observerStore.loadSession('sess-codex-1', 'openai')!
      expect(codexState.project).toBe('repo:codex-repo')
      expect(codexState.events.filter(e => e.type === 'user').map(e => (e as { text: string }).text)).toEqual([
        'First codex question about WAL locking and compaction checkpointing',
        'Second codex question about delta compaction and flush ordering'
      ])
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('triggers marathon extraction (>80K chars), idle sweep pruning (preserving session_injections), and guards concurrent activity', async () => {
    const root = makeTempDir()
    let now = 10_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    let llmCalls = 0
    let bumpDuringExtract = false

    const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_life_ns', dbPool: pool, clock })
    const llm: LlmTransport = {
      async complete() {
        llmCalls += 1
        if (bumpDuringExtract) {
          // Simulate concurrent /observe activity arriving mid-idle-extraction
          observerStore.appendEvents({
            sessionId: 'sess-concurrent',
            provider: 'anthropic',
            events: [{ type: 'user', text: 'new activity!', timestampMs: now + 500 }],
            nowMs: now + 500
          })
        }
        return {
          toolUse: { name: 'emit_records', input: { records: [] } },
          usage: { inputTokens: 20, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      idleMs: 1_000,
      marathonCharThreshold: 80_000,
      clock
    })

    try {
      // 1. Marathon checkpoint
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-marathon',
        namespace: 'obs_life_ns',
        requestBody: JSON.stringify({
          messages: [{ role: 'user', content: 'x'.repeat(80_500) }]
        }),
        assistantText: 'done'
      })
      while (observer.pendingCount() > 0) {
        await Bun.sleep(5)
      }
      expect(llmCalls).toBe(1)
      const marathonState = observerStore.loadSession('sess-marathon')!
      expect(marathonState.lastExtractedEventIdx).toBe(marathonState.events.length)

      now += 2_000 // keep sess-marathon fresh at now, while sess-idle is stale at now - 2_000
      observerStore.appendEvents({
        sessionId: 'sess-marathon',
        provider: 'anthropic',
        events: [],
        nowMs: now
      })

      // 2. Idle sweep deletes active_sessions row while preserving session_injections
      const db = pool.getDb('obs_life_ns')
      db.run(
        `INSERT INTO session_injections (
          session_id, provider, anchor_key, occurrence_idx, injected_text, memory_ids_json, compaction_epoch, created_at
        ) VALUES ('sess-idle', 'anthropic', 'prompt:abc', 0, 'injected', '["m1"]', 0, ?)`,
        now - 2_000
      )
      observerStore.appendEvents({
        sessionId: 'sess-idle',
        provider: 'anthropic',
        events: [{ type: 'user', text: 'short idle prompt', timestampMs: now - 2_000 }],
        nowMs: now - 2_000
      })

      const pruned = await observer.sweepIdleSessions(now)
      expect(pruned).toBe(1)
      expect(observerStore.loadSession('sess-idle', 'anthropic')).toBeNull()
      const prunedIdleRow = db
        .query<{ events_json: string; pruned_at: number | null }, []>(
          "SELECT events_json, pruned_at FROM active_sessions WHERE session_id = 'sess-idle' AND provider = 'anthropic'"
        )
        .get()
      expect(prunedIdleRow?.events_json).toBe('[]')
      expect(prunedIdleRow?.pruned_at).not.toBeNull()
      const injCount = db
        .query<{ c: number }, []>("SELECT COUNT(*) AS c FROM session_injections WHERE session_id = 'sess-idle'")
        .get()
      expect(injCount?.c).toBe(1)

      // 3. Concurrent activity during async idle extraction prevents deletion
      const detailedEarlierPrompt =
        'Earlier prompt investigating database WAL checkpointing, connection pool idle eviction, and concurrent request handling so this idle session exceeds the minimum extraction token threshold cleanly across sweeps. '.repeat(3)
      observerStore.appendEvents({
        sessionId: 'sess-concurrent',
        provider: 'anthropic',
        events: [{ type: 'user', text: detailedEarlierPrompt, timestampMs: now - 2_000 }],
        nowMs: now - 2_000
      })
      bumpDuringExtract = true
      const prunedConcurrent = await observer.sweepIdleSessions(now)
      expect(prunedConcurrent).toBe(0)
      expect(observerStore.loadSession('sess-concurrent')).not.toBeNull()
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('reconciles merged usefulness rating, fallback rating, failure logging, and 0.70 write reconciliation SUPERSEDE', async () => {
    const root = makeTempDir()
    const now = 20_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    const adapters = createNamespaceAdapters({
      namespace: 'obs_reconcile_ns',
      dbPool: pool,
      vectorCache,
      clock
    })
    const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_reconcile_ns', dbPool: pool, clock })

    const existingMem: DiscoveryRecord = {
      id: 'mem-injected-1',
      type: 'discovery',
      what: 'Legacy port is 3000',
      where: 'server.ts',
      evidence: 'old config',
      confidence: 'verified',
      scope: 'project',
      project: 'repo:svc',
      timestamp: now - 10_000,
      retrievalCount: 1,
      usageCount: 0,
      embedding: unitBasis(5) // cos 1.0 with unitBasis(5) -> > 0.70 threshold
    }
    await adapters.store.insert(existingMem)

    let mode: 'merged_supersede' | 'fallback_rate' | 'api_error' = 'merged_supersede'
    const llmCalls: string[] = []
    const llm: LlmTransport = {
      async complete(req) {
        const toolName = req.tools?.[0]?.name ?? 'text'
        llmCalls.push(toolName)

        if (mode === 'api_error') {
          throw Object.assign(new Error('HTTP 500 upstream error'), { status: 500 })
        }

        if (toolName === 'emit_records') {
          if (mode === 'fallback_rate') {
            return {
              text: 'oops no tool call',
              usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
              stopReason: 'end_turn'
            }
          }
          return {
            toolUse: {
              name: 'emit_records',
              input: {
                records: [
                  {
                    type: 'discovery',
                    what: 'New port is 3001',
                    where: 'server.ts',
                    evidence: 'updated config',
                    confidence: 'verified',
                    sourceExcerpt: 'changed port to 3001'
                  }
                ],
                helpfulMemoryIds: ['mem-injected-1', 'hallucinated-id-999']
              }
            },
            usage: { inputTokens: 80, outputTokens: 30, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }

        if (toolName === 'emit_reconciliation_decision') {
          return {
            toolUse: {
              name: 'emit_reconciliation_decision',
              input: {
                action: 'SUPERSEDE',
                targetId: 'mem-injected-1',
                reason: 'Port changed from 3000 to 3001'
              }
            },
            usage: { inputTokens: 40, outputTokens: 15, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }

        if (toolName === 'emit_usefulness') {
          return {
            toolUse: {
              name: 'emit_usefulness',
              input: { helpfulIds: ['mem-injected-1'] }
            },
            usage: { inputTokens: 30, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }

        return { usage: { inputTokens: 0, outputTokens: 0, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 } }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      clock
    })

    try {
      const db = pool.getDb('obs_reconcile_ns')
      const injStore = new SessionInjectionStore({ clock })
      const ctx = await injStore.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: {
          'x-app': 'cli',
          'user-agent': 'claude-cli/2.1.330',
          'x-claude-code-session-id': 'sess-rec-1'
        },
        sessionId: 'sess-rec-1',
        rawBody: JSON.stringify({
          stream: true,
          tools: [{ name: 'Bash', input_schema: { type: 'object' } }],
          system: [{ type: 'text', text: '<env>Primary working directory: /srv/svc</env>' }],
          messages: [{ role: 'user', content: 'Update server port to 3001' }]
        }),
        nowMs: now
      })
      injStore.commitInjection({
        db,
        ctx,
        injectedText: '<prior-knowledge>Legacy port is 3000</prior-knowledge>',
        memoryIds: ['mem-injected-1'],
        kind: 'prompt',
        nowMs: now
      })

      const detailedPortEvent =
        'Update server port to 3001 in server.ts after confirming legacy port 3000 collided with the local development dashboard server; verified the systemd unit, reverse proxy upstream, and health check endpoint all point to port 3001 cleanly. '.repeat(2)
      observerStore.appendEvents({
        sessionId: 'sess-rec-1',
        provider: 'anthropic',
        project: 'repo:svc',
        cwd: '/srv/svc',
        events: [{ type: 'user', text: detailedPortEvent, timestampMs: now }],
        nowMs: now
      })

      await observer.flushSession('obs_reconcile_ns', 'sess-rec-1', 'compaction')

      expect(llmCalls).toContain('emit_records')
      expect(llmCalls).toContain('emit_reconciliation_decision')

      // Existing memory deprecated + superseded + retrieval/usage incremented
      const updatedOld = await adapters.store.getById('mem-injected-1')
      expect(updatedOld?.deprecated).toBe(true)
      expect(updatedOld?.supersedingRecordId).toBeDefined()
      expect(updatedOld?.retrievalCount).toBe(2)
      expect(updatedOld?.usageCount).toBe(1)

      const newRec = await adapters.store.getById(updatedOld!.supersedingRecordId!)
      expect(newRec?.supersedes).toBe('mem-injected-1')
      expect(newRec?.relations?.some(r => r.kind === 'supersedes' && r.targetId === 'mem-injected-1')).toBe(true)

      const sessionAfter = observerStore.loadSession('sess-rec-1')!
      expect(sessionAfter.countedMemoryCount).toBe(1)
      expect(sessionAfter.ratedMemoryCount).toBe(1)
      expect(sessionAfter.ratedMemoryIds).toEqual(['mem-injected-1'])

      // Fallback usefulness rating when emit_records misses tool call
      mode = 'fallback_rate'
      const fallbackMem: DiscoveryRecord = {
        id: 'mem-injected-2',
        type: 'discovery',
        what: 'Fallback memory check',
        where: 'app.ts',
        evidence: 'test',
        confidence: 'verified',
        scope: 'project',
        project: 'repo:svc',
        timestamp: now,
        retrievalCount: 0,
        usageCount: 0,
        embedding: unitBasis(8)
      }
      await adapters.store.insert(fallbackMem)
      db.run(
        `UPDATE active_sessions SET injected_memories_json = ?, rated_memory_ids_json = '[]', rated_memory_count = 1, counted_memory_count = 1 WHERE session_id = 'sess-rec-1'`,
        JSON.stringify([
          { id: 'mem-injected-1', snippet: 'old', injectedAt: now },
          { id: 'mem-injected-2', snippet: 'fallback', injectedAt: now }
        ])
      )
      observerStore.appendEvents({
        sessionId: 'sess-rec-1',
        provider: 'anthropic',
        events: [{ type: 'user', text: 'second turn prompt', timestampMs: now + 100 }],
        nowMs: now + 100
      })

      llmCalls.length = 0
      await observer.flushSession('obs_reconcile_ns', 'sess-rec-1', 'compaction')
      expect(llmCalls).toEqual(['emit_records', 'emit_usefulness'])
      // Note: helpfulIds returned mem-injected-1 (not in unratedMemories [mem-injected-2]), so mem-injected-2 usageCount stays 0!
      expect((await adapters.store.getById('mem-injected-2'))?.usageCount).toBe(0)
      expect((await adapters.store.getById('mem-injected-2'))?.retrievalCount).toBe(1)

      // Failed extraction logs to extraction_runs without advancing lastExtractedEventIdx
      mode = 'api_error'
      const preFailIdx = observerStore.loadSession('sess-rec-1')!.lastExtractedEventIdx
      observerStore.appendEvents({
        sessionId: 'sess-rec-1',
        provider: 'anthropic',
        events: [{ type: 'user', text: 'third turn fails', timestampMs: now + 200 }],
        nowMs: now + 200
      })
      await observer.flushSession('obs_reconcile_ns', 'sess-rec-1', 'compaction')
      expect(observerStore.loadSession('sess-rec-1')!.lastExtractedEventIdx).toBe(preFailIdx)
      const latestRunRow = db
        .query<{ payload_json: string }, [string]>(
          'SELECT payload_json FROM extraction_runs WHERE session_id = ? ORDER BY timestamp DESC, rowid DESC LIMIT 1'
        )
        .get('sess-rec-1')
      const latestRun = latestRunRow ? (JSON.parse(latestRunRow.payload_json) as ExtractionRun) : undefined
      expect(latestRun?.error?.kind).toBe('api_error')
      expect(latestRun?.extractedEventCount).toBeUndefined()
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('drains queued turn synchronously before flushSession(compaction) without double-extracting', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    const seenPrompts: string[] = []

    const llm: LlmTransport = {
      async complete(req) {
        const userMsg = req.messages.map(m => (typeof m.content === 'string' ? m.content : JSON.stringify(m.content))).join('\n')
        seenPrompts.push(userMsg)
        return {
          toolUse: {
            name: 'emit_records',
            input: {
              records: [
                {
                  type: 'discovery',
                  what: 'Turn 1 queued before immediate compaction flush',
                  where: 'src/queue.ts',
                  evidence: 'observed',
                  confidence: 'verified',
                  sourceExcerpt: 'Immediate compaction flush'
                }
              ]
            }
          },
          usage: { inputTokens: 40, outputTokens: 20, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm
    })

    try {
      expect(
        observer.enqueue({
          provider: 'anthropic',
          path: '/v1/messages',
          sessionId: 'sess-imm-flush',
          namespace: 'obs_imm_ns',
          openRouterApiKey: 'sk-or-imm',
          requestBody: JSON.stringify({
            messages: [
              {
                role: 'user',
                content:
                  'Turn 1 unique prompt before compaction covering SQLite busy_timeout configuration, WAL checkpoint retention, and synchronous queue draining before compaction extraction runs.'
              }
            ]
          }),
          assistantText:
            'Turn 1 assistant reply confirming that queued observation events drain synchronously before compaction extraction begins so no technical discoveries, error resolutions, command outputs, or architecture warnings are lost across compaction boundaries even when compaction triggers immediately on the same tick.'
        })
      ).toBe(true)

      // Immediately flush without yielding a macrotask
      await observer.flushSession('obs_imm_ns', 'sess-imm-flush', 'compaction')

      expect(seenPrompts).toHaveLength(1)
      expect(seenPrompts[0]).toContain('Turn 1 unique prompt before compaction')
      expect(seenPrompts[0]).toContain('Turn 1 assistant reply')

      // Yield macrotasks and stop; queued turn must NOT be processed/extracted twice
      await Bun.sleep(20)
      await observer.stop()
      expect(seenPrompts).toHaveLength(1)

      const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_imm_ns', dbPool: pool })
      const loaded = observerStore.loadSession('sess-imm-flush')!
      expect(loaded.lastExtractedEventIdx).toBe(loaded.events.length)
      expect(loaded.events.filter(e => e.type === 'user').map(e => (e as { text: string }).text)).toEqual([
        'Turn 1 unique prompt before compaction covering SQLite busy_timeout configuration, WAL checkpoint retention, and synchronous queue draining before compaction extraction runs.'
      ])
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('drains multiple queued payloads in FIFO order on flushSession(compaction) while leaving other sessions intact', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    const seenPrompts: string[] = []

    const llm: LlmTransport = {
      async complete(req) {
        const userMsg = req.messages.map(m => (typeof m.content === 'string' ? m.content : JSON.stringify(m.content))).join('\n')
        seenPrompts.push(userMsg)
        return {
          toolUse: { name: 'emit_records', input: { records: [] } },
          usage: { inputTokens: 30, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm
    })

    try {
      const fifoAns1 =
        'FIFO Turn 1 answer detailing the queue drain ordering invariant across concurrent session observations and flush locks so earlier turns always precede later turns in active_sessions without dropping or reordering events under load.'
      const fifoAns2 =
        'FIFO Turn 2 answer confirming that unrelated session queues remain completely isolated while per-session compaction drains all matching payloads deterministically and constructs an ordered transcript for knowledge extraction.'
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-fifo',
        namespace: 'obs_fifo_ns',
        requestBody: JSON.stringify({
          messages: [{ role: 'user', content: 'FIFO Turn 1 prompt' }]
        }),
        assistantText: fifoAns1
      })
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-other',
        namespace: 'obs_fifo_ns',
        requestBody: JSON.stringify({
          messages: [{ role: 'user', content: 'Unrelated session prompt' }]
        }),
        assistantText: 'Unrelated session answer'
      })
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-fifo',
        namespace: 'obs_fifo_ns',
        requestBody: JSON.stringify({
          messages: [
            { role: 'user', content: 'FIFO Turn 1 prompt' },
            { role: 'assistant', content: [{ type: 'text', text: fifoAns1 }] },
            { role: 'user', content: 'FIFO Turn 2 prompt' }
          ]
        }),
        assistantText: fifoAns2
      })

      await observer.flushSession('obs_fifo_ns', 'sess-fifo', 'compaction')

      expect(seenPrompts).toHaveLength(1)
      const promptText = seenPrompts[0]!
      const transcriptSection = promptText.slice(promptText.indexOf('\nTranscript:\n'))
      const idx1 = transcriptSection.indexOf('FIFO Turn 1 prompt')
      const idx2 = transcriptSection.indexOf('FIFO Turn 2 prompt')
      expect(idx1).toBeGreaterThanOrEqual(0)
      expect(idx2).toBeGreaterThan(idx1)
      expect(transcriptSection.match(/FIFO Turn 1 prompt/g)).toHaveLength(1)
      expect(promptText).not.toContain('Unrelated session prompt')

      const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_fifo_ns', dbPool: pool })
      const fifoSession = observerStore.loadSession('sess-fifo')!
      expect(fifoSession.events.filter(e => e.type === 'user').map(e => (e as { text: string }).text)).toEqual([
        'FIFO Turn 1 prompt',
        'FIFO Turn 2 prompt'
      ])

      // Now let the unrelated session drain normally
      await observer.stop()
      const otherSession = observerStore.loadSession('sess-other')!
      expect(otherSession.events.filter(e => e.type === 'user').map(e => (e as { text: string }).text)).toEqual([
        'Unrelated session prompt'
      ])
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('drains queued payloads in sweepIdleSessions before idle extraction and pruning', async () => {
    const root = makeTempDir()
    const now = 30_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    const seenPrompts: string[] = []

    const llm: LlmTransport = {
      async complete(req) {
        seenPrompts.push(req.messages.map(m => (typeof m.content === 'string' ? m.content : JSON.stringify(m.content))).join('\n'))
        return {
          toolUse: { name: 'emit_records', input: { records: [] } },
          usage: { inputTokens: 15, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      idleMs: 1_000,
      clock
    })

    try {
      const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_sweep_drain', dbPool: pool, clock })
      observerStore.appendEvents({
        sessionId: 'sess-sweep-q',
        provider: 'anthropic',
        events: [
          {
            type: 'user',
            text: 'Earlier turn examining idle session sweeping, pre-flush queue draining, and WAL persistence before cleanup.',
            timestampMs: now
          }
        ],
        nowMs: now
      })
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-sweep-q',
        namespace: 'obs_sweep_drain',
        requestBody: JSON.stringify({
          messages: [
            { role: 'user', content: 'Earlier turn examining idle session sweeping, pre-flush queue draining, and WAL persistence before cleanup.' },
            { role: 'assistant', content: [{ type: 'text', text: 'Earlier reply confirming idle sweep drains queued payloads.' }] },
            { role: 'user', content: 'Queued turn before idle sweep with full technical context about database pool cleanup and retention rules.' }
          ]
        }),
        assistantText:
          'Queued assistant reply confirming all pending session turns are flushed into the extraction transcript prior to pruning the idle session row from active_sessions, preserving full conversation fidelity and technical context during idle sweeps.'
      })

      const pruned = await observer.sweepIdleSessions(now + 2_000)
      expect(pruned).toBe(1)
      expect(seenPrompts).toHaveLength(1)
      expect(seenPrompts[0]).toContain('Queued turn before idle sweep')
      expect(observerStore.loadSession('sess-sweep-q', 'anthropic')).toBeNull()
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('prevents pumpQueue lock-inversion race when flushSession(compaction) waits behind in-flight processPayload and does not block unrelated sessions', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    const seenPrompts: string[] = []

    let releaseTurn1!: () => void
    const turn1HoldingLock = new Promise<void>(resolve => {
      releaseTurn1 = resolve
    })
    let notifyTurn1InLlm!: () => void
    const turn1EnteredLlm = new Promise<void>(resolve => {
      notifyTurn1InLlm = resolve
    })

    let llmCallIdx = 0
    const llm: LlmTransport = {
      async complete(req) {
        llmCallIdx += 1
        const callNum = llmCallIdx
        const userMsg = req.messages.map(m => (typeof m.content === 'string' ? m.content : JSON.stringify(m.content))).join('\n')
        seenPrompts.push(userMsg)
        if (callNum === 1) {
          notifyTurn1InLlm()
          await turn1HoldingLock
        }
        return {
          toolUse: { name: 'emit_records', input: { records: [] } },
          usage: { inputTokens: 25, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      concurrency: 4,
      marathonCharThreshold: 450
    })

    try {
      const turn1Prompt = `Turn 1 long marathon payload ${'x'.repeat(460)}`
      expect(
        observer.enqueue({
          provider: 'anthropic',
          path: '/v1/messages',
          sessionId: 'sess-lock-race',
          namespace: 'obs_lock_race',
          requestBody: JSON.stringify({
            messages: [{ role: 'user', content: turn1Prompt }]
          }),
          assistantText: 'Turn 1 assistant reply'
        })
      ).toBe(true)

      // Wait until processPayload(turn1) holds sessionLocks inside llm.complete()
      await turn1EnteredLlm

      // Enqueue Turn 2 + unrelated session, then immediately flushSession('compaction') while Turn 1 holds the lock
      expect(
        observer.enqueue({
          provider: 'anthropic',
          path: '/v1/messages',
          sessionId: 'sess-lock-race',
          namespace: 'obs_lock_race',
          requestBody: JSON.stringify({
            messages: [
              { role: 'user', content: turn1Prompt },
              { role: 'assistant', content: [{ type: 'text', text: 'Turn 1 assistant reply' }] },
              { role: 'user', content: 'Turn 2 queued while Turn 1 holds lock' }
            ]
          }),
          assistantText: 'Turn 2 assistant reply'
        })
      ).toBe(true)

      const flushPromise = observer.flushSession('obs_lock_race', 'sess-lock-race', 'compaction')

      // Enqueue Turn 3 (after flushSession started) and an unrelated session behind it in the queue
      expect(
        observer.enqueue({
          provider: 'anthropic',
          path: '/v1/messages',
          sessionId: 'sess-lock-race',
          namespace: 'obs_lock_race',
          requestBody: JSON.stringify({
            messages: [
              { role: 'user', content: turn1Prompt },
              { role: 'assistant', content: [{ type: 'text', text: 'Turn 1 assistant reply' }] },
              { role: 'user', content: 'Turn 2 queued while Turn 1 holds lock' },
              { role: 'assistant', content: [{ type: 'text', text: 'Turn 2 assistant reply' }] },
              { role: 'user', content: 'Turn 3 queued after flushSession began' }
            ]
          }),
          assistantText: 'Turn 3 assistant reply'
        })
      ).toBe(true)

      expect(
        observer.enqueue({
          provider: 'anthropic',
          path: '/v1/messages',
          sessionId: 'sess-unrelated-free',
          namespace: 'obs_lock_race',
          requestBody: JSON.stringify({
            messages: [{ role: 'user', content: 'Unrelated session must not be blocked' }]
          }),
          assistantText: 'Unrelated assistant reply'
        })
      ).toBe(true)

      // Turn 1 (inFlight) + Turn 2 (preDrained) + Turn 3 (queued) + Unrelated (queued) = 4
      expect(observer.pendingCount()).toBe(4)

      // Yield 20ms so pumpQueue()'s setTimeout(0) fires while Turn 1 still holds sessionLocks
      await Bun.sleep(20)

      // Unrelated session must already be processed without being blocked by Turn 3 ahead of it
      const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_lock_race', dbPool: pool })
      const unrelatedSession = observerStore.loadSession('sess-unrelated-free')
      expect(unrelatedSession).not.toBeNull()
      expect(unrelatedSession!.events.filter(e => e.type === 'user').map(e => (e as { text: string }).text)).toEqual([
        'Unrelated session must not be blocked'
      ])

      // Release Turn 1 and await compaction flush + stop
      releaseTurn1()
      await flushPromise
      await observer.stop()

      expect(observer.pendingCount()).toBe(0)
      expect(seenPrompts).toHaveLength(2)

      const compactionTranscript = seenPrompts[1]!.slice(seenPrompts[1]!.indexOf('\nTranscript:\n'))
      const idx2 = compactionTranscript.indexOf('Turn 2 queued while Turn 1 holds lock')
      const idx3 = compactionTranscript.indexOf('Turn 3 queued after flushSession began')
      expect(idx2).toBeGreaterThanOrEqual(0)
      expect(idx3).toBeGreaterThan(idx2)

      const loaded = observerStore.loadSession('sess-lock-race')!
      expect(loaded.lastExtractedEventIdx).toBe(loaded.events.length)
      expect(loaded.events.filter(e => e.type === 'user').map(e => (e as { text: string }).text)).toEqual([
        turn1Prompt,
        'Turn 2 queued while Turn 1 holds lock',
        'Turn 3 queued after flushSession began'
      ])
    } finally {
      releaseTurn1()
      await observer.stop()
      pool.closeAll()
    }
  })

  it('isolates concurrent anthropic and openai observations sharing sessionId across flushSession and sweepIdleSessions', async () => {
    const root = makeTempDir()
    let now = 3_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ maxBytes: 1024 * 1024, idleTtlMs: 60_000 })
    const extractedTranscripts: string[] = []

    const llm: LlmTransport = {
      async complete(req: LlmCompletionRequest) {
        const userMsg = req.messages.map(m => m.content).join('\n')
        extractedTranscripts.push(userMsg)
        return {
          toolUse: { name: 'emit_records', input: { records: [] } },
          usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      idleMs: 1000,
      sweepIntervalMs: 60_000,
      clock
    })

    try {
      const sharedSid = 'obs-shared-provider-sid'
      expect(
        observer.enqueue({
          provider: 'anthropic',
          path: '/v1/messages',
          sessionId: sharedSid,
          namespace: 'obs_dual_ns',
          requestBody: JSON.stringify({
            messages: [
              {
                role: 'user',
                content:
                  'Anthropic isolated event alpha detailing composite primary key (session_id, provider) isolation across concurrent Anthropic and OpenAI observations sharing the same session identifier.'
              }
            ]
          }),
          assistantText:
            'Anthropic reply alpha verifying that flushing, extracting, and pruning the Anthropic session row never collides with or drops buffered events from the OpenAI session row sharing the same identifier across namespace storage.'
        })
      ).toBe(true)

      await observer.flushSession('obs_dual_ns', sharedSid, 'compaction', { provider: 'anthropic' })
      expect(extractedTranscripts).toHaveLength(1)
      expect(extractedTranscripts[0]).toContain('Anthropic isolated event alpha')

      now += 2000
      expect(
        observer.enqueue({
          provider: 'openai',
          path: '/codex/responses',
          sessionId: sharedSid,
          namespace: 'obs_dual_ns',
          requestBody: JSON.stringify({
            input: [
              {
                type: 'message',
                role: 'user',
                content: [
                  {
                    type: 'input_text',
                    text: 'OpenAI isolated event beta verifying that independent Codex transcripts sharing sessionId remain intact after the stale Anthropic row is pruned by idle sweep.'
                  }
                ]
              }
            ]
          }),
          assistantText:
            'OpenAI reply beta confirming Codex compaction extracts exclusively the OpenAI transcript without leaking Anthropic events across provider boundaries or resetting unrelated compaction epochs in active_sessions during concurrent dual-provider operation.'
        })
      ).toBe(true)

      // Wait for OpenAI enqueue to finish processing
      for (let i = 0; i < 40 && observer.pendingCount() > 0; i += 1) {
        await Bun.sleep(5)
      }

      // Advance clock so anthropic (lastSeenAt = 3_000_000) is idle (>1000ms), while openai (3_002_000) is fresh
      now = 3_002_500
      const pruned = await observer.sweepIdleSessions(now)
      expect(pruned).toBe(1)

      const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_dual_ns', dbPool: pool })
      expect(observerStore.loadSession(sharedSid, 'anthropic')).toBeNull()
      const openaiSession = observerStore.loadSession(sharedSid, 'openai')
      expect(openaiSession).not.toBeNull()
      expect(openaiSession!.events.filter(e => e.type === 'user').map(e => (e as { text: string }).text)).toEqual([
        'OpenAI isolated event beta verifying that independent Codex transcripts sharing sessionId remain intact after the stale Anthropic row is pruned by idle sweep.'
      ])

      await observer.flushSession('obs_dual_ns', sharedSid, 'compaction', { provider: 'openai' })
      expect(extractedTranscripts).toHaveLength(2)
      expect(extractedTranscripts[1]).toContain('OpenAI isolated event beta')
      expect(extractedTranscripts[1]).not.toContain('Anthropic isolated event alpha')
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('reconciles retrievalCount and lastRetrievedAt on substantive turns even when autoExtract is false', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    let now = 4_000_000
    const clock = { now: () => now }
    let llmCalls = 0

    const llm: LlmTransport = {
      async complete() {
        llmCalls += 1
        return {
          toolUse: { name: 'emit_records', input: { records: [] } },
          usage: { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      clock
    })

    try {
      const adapters = createNamespaceAdapters({ namespace: 'obs_no_extract_ns', dbPool: pool, vectorCache, clock })
      const memRecord: DiscoveryRecord = {
        id: 'mem-no-extract-1',
        type: 'discovery',
        scope: 'project',
        project: 'repo:app',
        what: 'Use explicit timeout budgets',
        where: 'src/bridge.ts',
        evidence: 'verified',
        confidence: 'verified',
        timestamp: 1000,
        retrievalCount: 0,
        usageCount: 0,
        lastRetrievedAt: 0
      }
      await adapters.store.insert({ ...memRecord, embedding: unitBasis(3) })
      adapters.settingsStore.saveSettings({
        autoInject: true,
        autoExtract: false
      })

      const db = pool.getDb('obs_no_extract_ns')
      const injStore = new SessionInjectionStore({ clock })
      const rawBody = JSON.stringify({
        stream: true,
        tools: [{ name: 'Bash', input_schema: { type: 'object' } }],
        system: [{ type: 'text', text: '<env>Primary working directory: /srv/app</env>' }],
        messages: [{ role: 'user', content: 'Please explain the timeout budget configuration.' }]
      })
      const ctx = await injStore.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: {
          'x-app': 'cli',
          'user-agent': 'claude-cli/2.1.330',
          'x-claude-code-session-id': 'sess-no-ext-1'
        },
        sessionId: 'sess-no-ext-1',
        rawBody,
        nowMs: now
      })
      injStore.commitInjection({
        db,
        ctx,
        injectedText: '<prior-knowledge>timeout budgets</prior-knowledge>',
        memoryIds: ['mem-no-extract-1'],
        kind: 'prompt',
        nowMs: now
      })

      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-no-ext-1',
        namespace: 'obs_no_extract_ns',
        requestBody: rawBody,
        assistantText: 'The timeout budget is 3000ms for new prompts.'
      })

      await observer.flushSession('obs_no_extract_ns', 'sess-no-ext-1', 'compaction', { provider: 'anthropic' })

      expect(llmCalls).toBe(0)
      const updated = await adapters.store.getById('mem-no-extract-1', { includeEmbedding: false })
      expect(updated?.retrievalCount).toBe(1)
      expect(updated?.lastRetrievedAt).toBe(now)

      // Bug #3c: autoExtract=false must store ZERO transcript events in active_sessions
      const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_no_extract_ns', dbPool: pool, clock })
      expect(observerStore.loadSession('sess-no-ext-1', 'anthropic')?.events).toEqual([])
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('enforces persisted.settings.extractionMinTokens before invoking extraction LLM while still reconciling retrievalCount', async () => {
    const root = makeTempDir()
    const now = 5_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    let llmCalls = 0

    const llm: LlmTransport = {
      async complete() {
        llmCalls += 1
        return {
          toolUse: { name: 'emit_records', input: { records: [] } },
          usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      clock
    })

    try {
      const adapters = createNamespaceAdapters({ namespace: 'obs_min_tok_ns', dbPool: pool, vectorCache, clock })
      const memRec: DiscoveryRecord = {
        id: 'mem-min-tok-1',
        type: 'discovery',
        scope: 'project',
        project: 'repo:short',
        what: 'Short session memory check',
        where: 'src/app.ts',
        evidence: 'verified',
        confidence: 'verified',
        timestamp: 1000,
        retrievalCount: 0,
        usageCount: 0
      }
      await adapters.store.insert({ ...memRec, embedding: unitBasis(6) })

      const db = pool.getDb('obs_min_tok_ns')
      const injStore = new SessionInjectionStore({ clock })
      const shortBody = JSON.stringify({
        stream: true,
        tools: [{ name: 'Bash', input_schema: { type: 'object' } }],
        system: [{ type: 'text', text: '<env>Primary working directory: /srv/short</env>' }],
        messages: [{ role: 'user', content: 'hi there' }]
      })
      const ctx = await injStore.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: {
          'x-app': 'cli',
          'user-agent': 'claude-cli/2.1.330',
          'x-claude-code-session-id': 'sess-min-tok'
        },
        sessionId: 'sess-min-tok',
        rawBody: shortBody,
        nowMs: now
      })
      injStore.commitInjection({
        db,
        ctx,
        injectedText: '<prior-knowledge>Short session memory check</prior-knowledge>',
        memoryIds: ['mem-min-tok-1'],
        kind: 'prompt',
        nowMs: now
      })

      // Default extractionMinTokens is 100 (= 400 chars); short session (~20 chars) must skip LLM
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-min-tok',
        namespace: 'obs_min_tok_ns',
        requestBody: shortBody,
        assistantText: 'hello!'
      })
      await observer.flushSession('obs_min_tok_ns', 'sess-min-tok', 'compaction', { provider: 'anthropic' })
      expect(llmCalls).toBe(0)
      // Retrieval count was still reconciled
      expect((await adapters.store.getById('mem-min-tok-1', { includeEmbedding: false }))?.retrievalCount).toBe(1)

      // Once transcript crosses extractionMinTokens * 4, extraction runs cleanly
      const longMsg = 'Detailed engineering notes explaining SQLite WAL busy_timeout, FTS5 Porter tokenization, and compaction boundary synchronization across multiple concurrent proxy requests. '.repeat(3)
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-min-tok',
        namespace: 'obs_min_tok_ns',
        requestBody: JSON.stringify({
          system: [{ type: 'text', text: '<env>Primary working directory: /srv/short</env>' }],
          messages: [{ role: 'user', content: longMsg }]
        }),
        assistantText: 'Confirmed all invariants.'
      })
      await observer.flushSession('obs_min_tok_ns', 'sess-min-tok', 'compaction', { provider: 'anthropic' })
      expect(llmCalls).toBe(1)
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('handles Contract B isCompaction: true on Codex delta mode by bumping compaction_epoch, clearing suppression, and extracting', async () => {
    const root = makeTempDir()
    let now = 6_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    let llmCalls = 0

    const llm: LlmTransport = {
      async complete() {
        llmCalls += 1
        return {
          toolUse: { name: 'emit_records', input: { records: [] } },
          usage: { inputTokens: 20, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      clock
    })

    try {
      const db = pool.getDb('obs_contract_b_ns')
      const injStore = new SessionInjectionStore({ clock })
      const sid = 'sess-codex-delta-compact-b'
      const rawBody = JSON.stringify({
        model: 'gpt-5-codex',
        store: true,
        prompt_cache_key: sid,
        input: [
          {
            type: 'message',
            role: 'user',
            content: [
              {
                type: 'input_text',
                text: '<environment_context><cwd>/srv/delta-repo</cwd></environment_context>\nInvestigate Codex delta-mode compaction epoch reset and hard suppression clearing across previous_response_id turns in detail.'
              }
            ]
          }
        ]
      })
      const ctx = await injStore.prepareTurn({
        db,
        provider: 'openai',
        path: '/codex/responses',
        headers: { 'x-codex-turn-metadata': JSON.stringify({ request_kind: 'turn', agent_name: '/root' }) },
        sessionId: sid,
        rawBody,
        nowMs: now
      })
      injStore.commitInjection({
        db,
        ctx,
        injectedText: '<prior-knowledge>Delta fact</prior-knowledge>',
        memoryIds: ['mem-delta-1'],
        kind: 'prompt',
        suppression: { enabled: true, windowSize: 10 },
        nowMs: now
      })

      observer.enqueue({
        provider: 'openai',
        path: '/codex/responses',
        sessionId: sid,
        namespace: 'obs_contract_b_ns',
        requestBody: rawBody,
        assistantText:
          'Verified Codex delta mode stores previous_response_id on every turn and relies on explicit /codex/responses/compact async observation to advance compaction_epoch, clear hard suppression state in active_sessions, and run pre-compaction extraction without mutating the upstream compaction request payload.'
      })
      while (observer.pendingCount() > 0) {
        await Bun.sleep(5)
      }

      const beforeRow = db
        .query<{ compaction_epoch: number; recently_injected_ids_json: string }, [string]>(
          "SELECT compaction_epoch, recently_injected_ids_json FROM active_sessions WHERE session_id = ? AND provider = 'openai'"
        )
        .get(sid)
      expect(beforeRow?.compaction_epoch).toBe(0)
      expect(JSON.parse(beforeRow!.recently_injected_ids_json)).toEqual(['mem-delta-1'])

      // Contract B explicit compaction via /observe (isCompaction: true)
      now += 1000
      observer.enqueue({
        provider: 'openai',
        path: '/codex/responses/compact',
        sessionId: sid,
        namespace: 'obs_contract_b_ns',
        isCompaction: true,
        assistantText: '',
        toolCalls: []
      })
      while (observer.pendingCount() > 0) {
        await Bun.sleep(5)
      }

      expect(llmCalls).toBe(1)
      const afterRow = db
        .query<{ compaction_epoch: number; recently_injected_ids_json: string }, [string]>(
          "SELECT compaction_epoch, recently_injected_ids_json FROM active_sessions WHERE session_id = ? AND provider = 'openai'"
        )
        .get(sid)
      expect(afterRow?.compaction_epoch).toBe(1)
      expect(JSON.parse(afterRow!.recently_injected_ids_json)).toEqual([])
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('persists exponential backoff across restarts and retains failed idle sessions up to 24h retention (Bug #3b)', async () => {
    const root = makeTempDir()
    let now = 7_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    let shouldFail = true
    let llmCalls = 0

    const llm: LlmTransport = {
      async complete() {
        llmCalls += 1
        if (shouldFail) {
          throw Object.assign(new Error('HTTP 503 transient outage'), { status: 503 })
        }
        return {
          toolUse: { name: 'emit_records', input: { records: [] } },
          usage: { inputTokens: 20, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      idleMs: 1_000,
      failureBackoffBaseMs: 60_000,
      failureBackoffMaxMs: 3_600_000,
      maxFailedIdleRetentionMs: 24 * 60 * 60 * 1000,
      clock
    })

    try {
      const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_retry_ns', dbPool: pool, clock })
      const longText =
        'Detailed debugging transcript documenting transient 503 outage resilience so idle session sweeping preserves unextracted events with exponential backoff until retries succeed or 24h retention expires. '.repeat(3)

      // Session A: fails 4 times with exponential backoff (60s, 120s, 240s, 480s) -> NEVER pruned after 3 tries!
      observerStore.appendEvents({
        sessionId: 'sess-backoff-recover',
        provider: 'anthropic',
        events: [{ type: 'user', text: longText, timestampMs: now - 2_000 }],
        nowMs: now - 2_000
      })

      // Failure 1 at T0 -> nextRetryAt = T0 + 60s
      expect(await observer.sweepIdleSessions(now)).toBe(0)
      expect(llmCalls).toBe(1)
      let state = observerStore.loadSession('sess-backoff-recover', 'anthropic')!
      expect(state.retryCount).toBe(1)
      expect(state.firstFailureAt).toBe(now)
      expect(state.nextRetryAt).toBe(now + 60_000)

      // Sweep at T0 + 30s (within backoff) -> skipped, 0 LLM calls!
      expect(await observer.sweepIdleSessions(now + 30_000)).toBe(0)
      expect(llmCalls).toBe(1)

      // Failure 2 at T0 + 60s -> nextRetryAt = T0 + 60s + 120s = T0 + 180s
      expect(await observer.sweepIdleSessions(now + 60_000)).toBe(0)
      expect(llmCalls).toBe(2)
      state = observerStore.loadSession('sess-backoff-recover', 'anthropic')!
      expect(state.retryCount).toBe(2)
      expect(state.nextRetryAt).toBe(now + 180_000)

      // Failure 3 at T0 + 180s -> STILL preserved (NOT deleted on 3rd strike!), nextRetryAt = T0 + 420s
      expect(await observer.sweepIdleSessions(now + 180_000)).toBe(0)
      expect(llmCalls).toBe(3)
      state = observerStore.loadSession('sess-backoff-recover', 'anthropic')!
      expect(state).not.toBeNull()
      expect(state.retryCount).toBe(3)
      expect(state.nextRetryAt).toBe(now + 420_000)

      // Simulated restart: fresh SessionObserver instance still respects persisted backoff in SQLite
      const observerRestarted = new SessionObserver({
        dbPool: pool,
        vectorCache,
        baseEmbedder: makeEmbedder(),
        llm,
        idleMs: 1_000,
        failureBackoffBaseMs: 60_000,
        failureBackoffMaxMs: 3_600_000,
        maxFailedIdleRetentionMs: 24 * 60 * 60 * 1000,
        clock
      })
      try {
        expect(await observerRestarted.sweepIdleSessions(now + 300_000)).toBe(0)
        expect(llmCalls).toBe(3)

        // Recovery at T0 + 420s -> extracts cleanly and prunes retaining watermark!
        shouldFail = false
        expect(await observerRestarted.sweepIdleSessions(now + 420_000)).toBe(1)
        expect(llmCalls).toBe(4)
        expect(observerStore.loadSession('sess-backoff-recover', 'anthropic')).toBeNull()
        expect(observerStore.getSessionWatermark('sess-backoff-recover', 'anthropic')?.extractedHighWater).toBeGreaterThan(0)
      } finally {
        await observerRestarted.stop()
      }

      // Session B: keeps failing until 24h retention expires -> pruned ONLY once 24h elapses
      shouldFail = true
      observerStore.appendEvents({
        sessionId: 'sess-retention-expire',
        provider: 'anthropic',
        events: [{ type: 'user', text: longText, timestampMs: now - 2_000 }],
        nowMs: now - 2_000
      })
      expect(await observer.sweepIdleSessions(now)).toBe(0)
      expect(observerStore.loadSession('sess-retention-expire', 'anthropic')).not.toBeNull()

      // Just before 24h (even past nextRetryAt): fails again, still retained!
      const almost24h = now + 24 * 60 * 60 * 1000 - 10_000
      expect(await observer.sweepIdleSessions(almost24h)).toBe(0)
      expect(observerStore.loadSession('sess-retention-expire', 'anthropic')).not.toBeNull()

      // At 24h: retentionExpired === true -> pruned cleanly!
      const at24h = now + 24 * 60 * 60 * 1000
      expect(await observer.sweepIdleSessions(at24h)).toBe(1)
      expect(observerStore.loadSession('sess-retention-expire', 'anthropic')).toBeNull()
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('evicts cached personal OpenRouter keys on clearNamespaceApiKey / hasOpenRouterKey: false, never caches server default, and aborts in-flight LLM on stop()', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    const embedKeys: Array<string | undefined> = []

    let markLlmEntered!: () => void
    const llmEntered = new Promise<void>(resolve => {
      markLlmEntered = resolve
    })
    let llmSawAbort = false

    const llm: LlmTransport = {
      async complete(req) {
        if (req.messages.some(m => String(m.content).includes('HANG_FOREVER_SHUTDOWN_TEST'))) {
          markLlmEntered()
          return await new Promise((_resolve, reject) => {
            req.signal?.addEventListener(
              'abort',
              () => {
                llmSawAbort = true
                reject(new Error('Aborted by shutdown'))
              },
              { once: true }
            )
          })
        }
        return {
          toolUse: {
            name: 'emit_records',
            input: {
              records: [
                {
                  type: 'discovery',
                  what: 'Key eviction verified',
                  where: 'src/session-observer.ts',
                  evidence: 'observed',
                  confidence: 'verified',
                  sourceExcerpt: 'Key eviction verified'
                }
              ]
            }
          },
          usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder((_texts, apiKey) => embedKeys.push(apiKey)),
      llm,
      defaultOpenRouterApiKey: 'sk-or-server-default'
    })

    try {
      const longMsg = 'Investigate personal OpenRouter API key caching and explicit revocation eviction so removed keys never linger in background observer or maintenance workers. '.repeat(3)

      // 1. Personal key gets cached, server default is never cached
      observer.setNamespaceApiKey('obs_key_ns', 'sk-or-server-default')
      expect(observer.getNamespaceApiKey('obs_key_ns')).toBeUndefined()

      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-key-1',
        namespace: 'obs_key_ns',
        openRouterApiKey: 'sk-or-personal-1',
        hasOpenRouterKey: true,
        requestBody: JSON.stringify({ messages: [{ role: 'user', content: longMsg }] }),
        assistantText: 'Recorded key.'
      })
      expect(observer.getNamespaceApiKey('obs_key_ns')).toBe('sk-or-personal-1')

      // 2. Evict personal key via hasOpenRouterKey: false -> falls back to defaultOpenRouterApiKey at call time only
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-key-1',
        namespace: 'obs_key_ns',
        hasOpenRouterKey: false,
        assistantText: 'Key removed by user.'
      })
      expect(observer.getNamespaceApiKey('obs_key_ns')).toBeUndefined()

      await observer.flushSession('obs_key_ns', 'sess-key-1', 'compaction', { provider: 'anthropic' })
      expect(embedKeys).toEqual(['sk-or-server-default'])
      expect(observer.getNamespaceApiKey('obs_key_ns')).toBeUndefined()

      // 3. Shutdown AbortController immediately aborts hanging LLM calls
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-hang',
        namespace: 'obs_key_ns',
        requestBody: JSON.stringify({
          messages: [{ role: 'user', content: `HANG_FOREVER_SHUTDOWN_TEST ${longMsg}` }]
        }),
        assistantText: 'Waiting...'
      })
      while (observer.pendingCount() > 0) {
        await Bun.sleep(5)
      }

      const flushPromise = observer.flushSession('obs_key_ns', 'sess-hang', 'compaction', {
        provider: 'anthropic'
      })
      await llmEntered

      const t0 = performance.now()
      await observer.stop()
      await flushPromise
      expect(performance.now() - t0).toBeLessThan(1_000)
      expect(llmSawAbort).toBe(true)
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('retains extraction watermark across idle prune so resuming after 15m pause never re-extracts earlier turns (Bug #3a)', async () => {
    const root = makeTempDir()
    let now = 50_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    const seenTranscripts: string[] = []

    const llm: LlmTransport = {
      async complete(req) {
        seenTranscripts.push(req.messages.map(m => m.content).join('\n'))
        return {
          toolUse: { name: 'emit_records', input: { records: [] } },
          usage: { inputTokens: 20, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      idleMs: 15 * 60 * 1000,
      clock
    })

    try {
      const turn1Prompt =
        'EARLY_TURN_ONE_UNIQUE_MARKER: Explain SQLite WAL journal initialization and busy_timeout ordering across concurrent sidecar workers in production so multi-namespace handle pools stay contention-free during startup and sweeps. '.repeat(2)
      const turn1Reply =
        'EARLY_REPLY_ONE_UNIQUE_MARKER: Always configure PRAGMA busy_timeout = 5000 before enabling WAL mode so concurrent namespace opens never fail with SQLITE_BUSY under parallel proxy traffic. '.repeat(2)
      const turn2Prompt =
        'LATER_RESUMED_TURN_TWO_MARKER: After our 20-minute break, verify how FTS5 content_rowid binds to the explicit INTEGER PRIMARY KEY seq column during VACUUM without corrupting full-text search joins. '.repeat(2)
      const turn2Reply =
        'LATER_RESUMED_REPLY_TWO_MARKER: Binding content_rowid to seq prevents VACUUM from rewriting implicit rowids and breaking FTS5 joins across compacted SQLite databases. '.repeat(2)

      // Turn 1 observed -> extracted & pruned after 15m idle
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-resume-wm',
        namespace: 'obs_wm_ns',
        requestBody: JSON.stringify({
          system: [{ type: 'text', text: ' - Primary working directory: /srv/wm-app' }],
          messages: [{ role: 'user', content: turn1Prompt }]
        }),
        assistantText: turn1Reply
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)

      now += 16 * 60 * 1000
      expect(await observer.sweepIdleSessions(now)).toBe(1)
      expect(seenTranscripts).toHaveLength(1)
      expect(seenTranscripts[0]).toContain('EARLY_TURN_ONE_UNIQUE_MARKER')

      const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_wm_ns', dbPool: pool, clock })
      expect(observerStore.loadSession('sess-resume-wm', 'anthropic')).toBeNull()
      expect(observerStore.getSessionWatermark('sess-resume-wm', 'anthropic')?.extractedHighWater).toBeGreaterThan(0)

      // 20 minutes later: Turn 2 arrives with FULL Anthropic history [Turn 1, Turn 2]
      // Even if prepareTurn recreated active_sessions row with empty events first, watermark prevents re-ingesting Turn 1!
      now += 20 * 60 * 1000
      const injStore = new SessionInjectionStore({ clock })
      const db = pool.getDb('obs_wm_ns')
      const resumeBody = JSON.stringify({
        stream: true,
        tools: [{ name: 'Bash', input_schema: { type: 'object' } }],
        system: [{ type: 'text', text: ' - Primary working directory: /srv/wm-app' }],
        messages: [
          { role: 'user', content: turn1Prompt },
          { role: 'assistant', content: [{ type: 'text', text: turn1Reply }] },
          { role: 'user', content: turn2Prompt }
        ]
      })
      const ctxResume = await injStore.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: {
          'x-app': 'cli',
          'user-agent': 'claude-cli/2.1.331',
          'x-claude-code-session-id': 'sess-resume-wm'
        },
        sessionId: 'sess-resume-wm',
        rawBody: resumeBody,
        nowMs: now
      })
      injStore.recordNoopOrReplay({ db, ctx: ctxResume, nowMs: now })

      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-resume-wm',
        namespace: 'obs_wm_ns',
        requestBody: resumeBody,
        assistantText: turn2Reply
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)

      const resumedSession = observerStore.loadSession('sess-resume-wm', 'anthropic')!
      expect(JSON.stringify(resumedSession.events)).not.toContain('EARLY_TURN_ONE_UNIQUE_MARKER')
      expect(JSON.stringify(resumedSession.events)).toContain('LATER_RESUMED_TURN_TWO_MARKER')

      await observer.flushSession('obs_wm_ns', 'sess-resume-wm', 'compaction', { provider: 'anthropic' })
      expect(seenTranscripts).toHaveLength(2)
      expect(seenTranscripts[1]).toContain('LATER_RESUMED_TURN_TWO_MARKER')
      expect(seenTranscripts[1]).not.toContain('EARLY_TURN_ONE_UNIQUE_MARKER')
      expect(seenTranscripts[1]).not.toContain('EARLY_REPLY_ONE_UNIQUE_MARKER')
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('skips transcript persistence when autoExtract=false while still honoring explicit compaction epoch bumps (Bug #3c)', async () => {
    const root = makeTempDir()
    const now = 60_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    let llmCalls = 0

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm: {
        async complete() {
          llmCalls += 1
          return {
            toolUse: { name: 'emit_records', input: { records: [] } },
            usage: { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
          }
        }
      },
      clock
    })

    try {
      const adapters = createNamespaceAdapters({ namespace: 'obs_off_ns', dbPool: pool, vectorCache, clock })
      adapters.settingsStore.saveSettings({ autoExtract: false })

      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-off-1',
        namespace: 'obs_off_ns',
        requestBody: JSON.stringify({
          messages: [{ role: 'user', content: 'Do not persist this transcript when autoExtract is false.' }]
        }),
        assistantText: 'Assistant reply that must not be stored.'
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)

      const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_off_ns', dbPool: pool, clock })
      expect(observerStore.loadSession('sess-off-1', 'anthropic')).toBeNull()
      expect(llmCalls).toBe(0)

      // Explicit compaction still advances compaction_epoch even when autoExtract=false
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-off-1',
        namespace: 'obs_off_ns',
        isCompaction: true,
        assistantText: ''
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)

      const db = pool.getDb('obs_off_ns')
      const epochRow = db
        .query<{ compaction_epoch: number }, [string]>(
          "SELECT compaction_epoch FROM session_epochs WHERE session_id = ? AND provider = 'anthropic'"
        )
        .get('sess-off-1')
      expect(epochRow?.compaction_epoch).toBe(1)
      expect(llmCalls).toBe(0)
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('resolves snapshotId without requestBody, enforces namespace isolation & TTL, and preserves user turns + project (Bug #7)', async () => {
    const root = makeTempDir()
    let now = 70_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    const seenTranscripts: string[] = []

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm: {
        async complete(req) {
          seenTranscripts.push(req.messages.map(m => m.content).join('\n'))
          return {
            toolUse: { name: 'emit_records', input: { records: [] } },
            usage: { inputTokens: 15, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
          }
        }
      },
      preparedSnapshotTtlMs: 60_000,
      clock
    })

    try {
      const bigBase64 = 'Z'.repeat(4096)
      const snapBody = {
        model: 'claude-sonnet-4-5',
        stream: true,
        tools: [{ name: 'Bash', input_schema: { type: 'object' } }],
        system: [{ type: 'text', text: ' - Primary working directory: /home/dev/snapshot-repo' }],
        messages: [
          {
            role: 'user',
            content: [
              { type: 'image', source: { type: 'base64', media_type: 'image/png', data: bigBase64 } },
              {
                type: 'text',
                text: 'SNAPSHOT_USER_TURN_MARKER: Debug why requests over 4 MB used to drop the user side of the transcript and lose project scoping when ai-proxy omitted requestBody on observe calls for large screenshots or documents. '.repeat(2)
              }
            ]
          }
        ]
      }
      const wire = analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: {
          'x-app': 'cli',
          'user-agent': 'claude-cli/2.1.331 (external, cli)',
          'x-claude-code-session-id': 'sess-snap-1'
        },
        body: snapBody
      })
      const snapshot = extractCompactObserveSnapshot(wire, snapBody, '/v1/messages')!
      expect(snapshot).not.toBeNull()

      const snapshotId = observer.putPreparedSnapshot('obs_snap_a', snapshot)

      // Cross-namespace theft attempt fails and does NOT delete obs_snap_a's snapshot
      expect(observer.takePreparedSnapshot('obs_snap_b', snapshotId)).toBeNull()

      // Observe omits requestBody completely and uses snapshotId
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-snap-1',
        namespace: 'obs_snap_a',
        snapshotId,
        assistantText:
          'SNAPSHOT_ASSISTANT_MARKER: Caching a compact text-only snapshot behind X-Memory-Snapshot-Id preserves the user side and project attribution without re-sending multi-MB bodies over localhost HTTP. '.repeat(2)
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)

      // Snapshot was consumed one-shot
      expect(observer.takePreparedSnapshot('obs_snap_a', snapshotId)).toBeNull()

      const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_snap_a', dbPool: pool, clock })
      const loaded = observerStore.loadSession('sess-snap-1', 'anthropic')!
      expect(loaded.project).toBe('repo:snapshot-repo')
      expect(loaded.cwd).toBe('/home/dev/snapshot-repo')
      expect(JSON.stringify(loaded.events)).toContain('SNAPSHOT_USER_TURN_MARKER')
      expect(JSON.stringify(loaded.events)).not.toContain(bigBase64)

      await observer.flushSession('obs_snap_a', 'sess-snap-1', 'compaction', { provider: 'anthropic' })
      expect(seenTranscripts).toHaveLength(1)
      expect(seenTranscripts[0]).toContain('SNAPSHOT_USER_TURN_MARKER')

      // TTL expiry returns null
      const expiredId = observer.putPreparedSnapshot('obs_snap_a', snapshot)
      now += 61_000
      expect(observer.takePreparedSnapshot('obs_snap_a', expiredId)).toBeNull()
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('does not open closed/idle namespace DBs during sweepIdleSessions (Bug #8)', async () => {
    const root = makeTempDir()
    let now = 80_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm: {
        async complete() {
          return {
            toolUse: { name: 'emit_records', input: { records: [] } },
            usage: { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
          }
        }
      },
      idleMs: 1_000,
      clock
    })

    try {
      // Seed 3 namespace DB files on disk with old rows, then evict/close them all
      for (const ns of ['closed_ns_1', 'closed_ns_2', 'closed_ns_3']) {
        const s = new SqliteSessionObserverStore({ namespace: ns, dbPool: pool, clock })
        s.appendEvents({
          sessionId: `old-${ns}`,
          provider: 'anthropic',
          events: [{ type: 'user', text: 'old idle session', timestampMs: now - 10_000 }],
          nowMs: now - 10_000
        })
      }
      now += 10_000_000
      pool.evictIdle()
      expect(pool.listOpenNamespaces()).toEqual([])

      // Idle sweep must NEVER scan disk or reopen closed namespace DBs
      const pruned = await observer.sweepIdleSessions(now)
      expect(pruned).toBe(0)
      expect(pool.listOpenNamespaces()).toEqual([])
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('applies atomic incrementCounters without resurrecting concurrently edited or deprecated records (Bug #5)', async () => {
    const root = makeTempDir()
    const now = 90_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm: {
        async complete() {
          return {
            toolUse: {
              name: 'emit_records',
              input: { records: [], helpfulMemoryIds: ['mem-atomic-1'] }
            },
            usage: { inputTokens: 20, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }
      },
      clock
    })

    try {
      const adapters = createNamespaceAdapters({ namespace: 'obs_atomic_ns', dbPool: pool, vectorCache, clock })
      await adapters.store.insert({
        id: 'mem-atomic-1',
        type: 'discovery',
        what: 'Original statement',
        where: 'src/app.ts',
        evidence: 'v1',
        confidence: 'verified',
        scope: 'project',
        project: 'repo:svc',
        timestamp: now - 5_000,
        retrievalCount: 1,
        usageCount: 0,
        embedding: unitBasis(4)
      })

      const db = pool.getDb('obs_atomic_ns')
      const injStore = new SessionInjectionStore({ clock })
      const rawBody = JSON.stringify({
        stream: true,
        tools: [{ name: 'Bash', input_schema: { type: 'object' } }],
        system: [{ type: 'text', text: ' - Primary working directory: /srv/svc' }],
        messages: [
          {
            role: 'user',
            content:
              'Verify atomic counter increments do not overwrite concurrent edits or resurrect deprecated records when session observer reconciles retrievalCount and usageCount after long extraction runs. '.repeat(2)
          }
        ]
      })
      const ctx = await injStore.prepareTurn({
        db,
        provider: 'anthropic',
        path: '/v1/messages',
        headers: {
          'x-app': 'cli',
          'user-agent': 'claude-cli/2.1.331',
          'x-claude-code-session-id': 'sess-atomic-1'
        },
        sessionId: 'sess-atomic-1',
        rawBody,
        nowMs: now
      })
      injStore.commitInjection({
        db,
        ctx,
        injectedText: '<prior-knowledge>Original statement</prior-knowledge>',
        memoryIds: ['mem-atomic-1'],
        kind: 'prompt',
        nowMs: now
      })

      // User concurrently edits & deprecates mem-atomic-1 BEFORE observer flushes!
      await adapters.store.update('mem-atomic-1', { what: 'Concurrently edited statement' })
      await adapters.store.patchMany(['mem-atomic-1'], {
        deprecated: true,
        deprecatedAt: now,
        deprecatedReason: 'User deprecated'
      })

      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-atomic-1',
        namespace: 'obs_atomic_ns',
        requestBody: rawBody,
        assistantText:
          'Confirmed that atomic incrementCounters updates only retrieval_count, usage_count, last_retrieved_at, and last_used in SQL without touching content_json or deprecated flags during concurrent user mutations. '.repeat(2)
      })
      await observer.flushSession('obs_atomic_ns', 'sess-atomic-1', 'compaction', { provider: 'anthropic' })

      const finalRec = (await adapters.store.getById('mem-atomic-1')) as DiscoveryRecord | null
      expect(finalRec?.what).toBe('Concurrently edited statement')
      expect(finalRec?.deprecated).toBe(true)
      expect(finalRec?.retrievalCount).toBe(2)
      expect(finalRec?.usageCount).toBe(1)
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('does not refresh dbPool LRU/lastUsedAt during repeated 60s idle sweeps so dbIdleTtlMs evicts open handles cleanly (Bug #8)', async () => {
    const root = makeTempDir()
    let now = 100_000_000
    const clock = { now: () => now }
    const dbIdleTtlMs = 15 * 60_000
    const pool = new NamespaceDbPool({
      dataDir: root,
      maxOpenDbs: 8,
      idleTtlMs: dbIdleTtlMs,
      clock
    })
    const vectorCache = new VectorIndexCache({ dim: DIM, idleTtlMs: dbIdleTtlMs, clock })

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm: {
        async complete() {
          return {
            toolUse: { name: 'emit_records', input: { records: [] } },
            usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }
      },
      idleMs: 5 * 60_000,
      sweepIntervalMs: 60_000,
      clock
    })

    try {
      // 1. Open ns_me_only (e.g. via /me/* or /mcp — zero active sessions)
      pool.getDb('ns_me_only')
      // 2. Open ns_pruned_session and observe a short turn that gets pruned at t+5m
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-evict-check',
        namespace: 'ns_pruned_session',
        requestBody: JSON.stringify({
          messages: [{ role: 'user', content: 'short' }]
        }),
        assistantText: 'ok'
      })
      for (let i = 0; i < 40 && observer.pendingCount() > 0; i += 1) {
        await Bun.sleep(5)
      }
      expect(pool.listOpenNamespaces().sort()).toEqual(['ns_me_only', 'ns_pruned_session'])

      // Sweep every 60s across 15 minutes — ns_me_only has zero idle work and must NEVER have lastUsedAt refreshed!
      for (let min = 1; min <= 15; min += 1) {
        now += 60_000
        await observer.sweepIdleSessions(now)
      }

      // ns_me_only was opened 15m ago and swept 15 times; dbPool.evictIdle() MUST evict it now!
      expect(pool.evictIdle()).toBe(1)
      expect(pool.hasOpenDb('ns_me_only')).toBe(false)
      // ns_pruned_session was pruned at min 5 (lastUsedAt = t+5m -> age = 10m < 15m)
      expect(pool.hasOpenDb('ns_pruned_session')).toBe(true)

      // Sweep 5 more minutes (age of ns_pruned_session reaches 15m without any new activity) -> evicted too!
      for (let min = 16; min <= 20; min += 1) {
        now += 60_000
        await observer.sweepIdleSessions(now)
      }
      expect(pool.evictIdle()).toBe(1)
      expect(pool.hasOpenDb('ns_pruned_session')).toBe(false)
      expect(pool.listOpenNamespaces().length).toBe(0)
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('uses model max output tokens, splits dense windows on max_tokens truncation, and respects persisted marathon cooldown (Bug #1)', async () => {
    const root = makeTempDir()
    let now = 110_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    const seenMaxTokens: number[] = []
    let llmCallCount = 0
    let behavior: 'split_then_succeed' | 'always_truncate' = 'split_then_succeed'

    const llm: LlmTransport = {
      async complete(req) {
        llmCallCount += 1
        seenMaxTokens.push(req.maxTokens)
        const promptText = req.messages.map(m => String(m.content)).join('\n')
        if (behavior === 'split_then_succeed') {
          // Fail full 4-event batch with max_tokens (0 records), succeed once split to <=2 events!
          if (promptText.includes('DENSE_EVENT_3') && promptText.includes('DENSE_EVENT_0')) {
            return {
              text: '',
              usage: { inputTokens: 200, outputTokens: 100, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
              stopReason: 'max_tokens'
            }
          }
          return {
            toolUse: {
              name: 'emit_records',
              input: {
                records: [
                  {
                    type: 'discovery',
                    what: 'Split window extracted dense session cleanly',
                    where: 'src/session-extractor.ts',
                    evidence: 'observed',
                    confidence: 'verified',
                    sourceExcerpt: 'DENSE_EVENT_0'
                  }
                ]
              }
            },
            usage: { inputTokens: 100, outputTokens: 50, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }
        return {
          text: '',
          usage: { inputTokens: 150, outputTokens: 150, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'max_tokens'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      marathonCharThreshold: 1_000,
      failureBackoffBaseMs: 60_000,
      clock
    })

    try {
      const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_bug1_ns', dbPool: pool, clock })
      // 1. Dense multi-event session hits max_tokens with 0 records -> splits window and succeeds!
      observerStore.appendEvents({
        sessionId: 'sess-split',
        provider: 'anthropic',
        events: [0, 1, 2, 3].map(i => ({
          type: 'user' as const,
          text: `DENSE_EVENT_${i}: ${'detail '.repeat(50)}`,
          timestampMs: now + i
        })),
        nowMs: now
      })

      await observer.flushSession('obs_bug1_ns', 'sess-split', 'compaction', { provider: 'anthropic' })
      // Must pass model cap (128000 for default claude-sonnet-5-5), never hardcoded 4096!
      expect(seenMaxTokens.length).toBeGreaterThanOrEqual(2)
      expect(seenMaxTokens.every(t => t >= 64_000)).toBe(true)
      const splitState = observerStore.loadSession('sess-split', 'anthropic')!
      expect(splitState.lastExtractedEventIdx).toBe(4)
      expect(splitState.retryCount).toBe(0)

      // 2. Unwinnable marathon max_tokens truncation records backoff and cools down subsequent turns!
      behavior = 'always_truncate'
      llmCallCount = 0
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-marathon-cool',
        namespace: 'obs_bug1_ns',
        requestBody: JSON.stringify({
          messages: [{ role: 'user', content: `MARATHON_TURN_1 ${'x'.repeat(1_200)}` }]
        }),
        assistantText: 'a'.repeat(200)
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)

      expect(llmCallCount).toBeGreaterThanOrEqual(1)
      const callsAfterFirstFailure = llmCallCount
      const failedState = observerStore.loadSession('sess-marathon-cool', 'anthropic')!
      expect(failedState.retryCount).toBe(1)
      expect(failedState.nextRetryAt).toBe(now + 60_000)

      // Turn 2 arrives 10s later (inside 60s cooldown) -> appendEvents preserves backoff & marathon skips LLM!
      now += 10_000
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-marathon-cool',
        namespace: 'obs_bug1_ns',
        requestBody: JSON.stringify({
          messages: [
            { role: 'user', content: `MARATHON_TURN_1 ${'x'.repeat(1_200)}` },
            { role: 'assistant', content: 'a'.repeat(200) },
            { role: 'user', content: `MARATHON_TURN_2 ${'y'.repeat(1_200)}` }
          ]
        }),
        assistantText: 'b'.repeat(200)
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)
      expect(llmCallCount).toBe(callsAfterFirstFailure)

      // Turn 3 arrives after 60s cooldown expires -> marathon retries once and doubles backoff!
      now += 55_000
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-marathon-cool',
        namespace: 'obs_bug1_ns',
        requestBody: JSON.stringify({
          messages: [
            { role: 'user', content: `MARATHON_TURN_1 ${'x'.repeat(1_200)}` },
            { role: 'assistant', content: 'a'.repeat(200) },
            { role: 'user', content: `MARATHON_TURN_2 ${'y'.repeat(1_200)}` },
            { role: 'assistant', content: 'b'.repeat(200) },
            { role: 'user', content: `MARATHON_TURN_3 ${'z'.repeat(1_200)}` }
          ]
        }),
        assistantText: 'c'.repeat(200)
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)
      expect(llmCallCount).toBeGreaterThan(callsAfterFirstFailure)
      expect(observerStore.loadSession('sess-marathon-cool', 'anthropic')?.retryCount).toBe(2)
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('skips locked sessions in pumpQueue so 1 busy session cannot starve other sessions across worker slots (Bug #1)', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    let notifyBusyStarted!: () => void
    const busyStarted = new Promise<void>(resolve => {
      notifyBusyStarted = resolve
    })
    let releaseBusy!: () => void
    const busyGate = new Promise<void>(resolve => {
      releaseBusy = resolve
    })

    const llm: LlmTransport = {
      async complete() {
        notifyBusyStarted()
        await busyGate
        return {
          toolUse: { name: 'emit_records', input: { records: [] } },
          usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      concurrency: 2,
      marathonCharThreshold: 500
    })

    try {
      // Session A item 1 triggers marathon LLM and holds Session A's lock
      const a1 = `BUSY_SESS_A_1 ${'x'.repeat(550)}`
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-busy-a',
        namespace: 'obs_starve_ns',
        requestBody: JSON.stringify({ messages: [{ role: 'user', content: a1 }] }),
        assistantText: 'a1-reply'
      })
      await busyStarted

      // Enqueue 3 MORE items for Session A, followed by 1 item for unrelated Session B!
      // With concurrency=2, if pumpQueue did not skip locked Session A, worker slot 2 would
      // block on Session A and starve Session B indefinitely.
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-busy-a',
        namespace: 'obs_starve_ns',
        assistantText: 'a2-reply'
      })
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-busy-a',
        namespace: 'obs_starve_ns',
        assistantText: 'a3-reply'
      })
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-free-b',
        namespace: 'obs_starve_ns',
        requestBody: JSON.stringify({ messages: [{ role: 'user', content: 'FREE_SESSION_B_PROMPT' }] }),
        assistantText: 'b-reply'
      })

      const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_starve_ns', dbPool: pool })
      let sessionBProcessed = false
      for (let i = 0; i < 40; i += 1) {
        if (observerStore.loadSession('sess-free-b', 'anthropic') !== null) {
          sessionBProcessed = true
          break
        }
        await Bun.sleep(5)
      }
      expect(sessionBProcessed).toBe(true)

      // Release Session A and confirm its queued items drain in order
      releaseBusy()
      for (let i = 0; i < 60 && observer.pendingCount() > 0; i += 1) {
        await Bun.sleep(5)
      }
      expect(observer.pendingCount()).toBe(0)
      const sessionA = observerStore.loadSession('sess-busy-a', 'anthropic')!
      const aTexts = sessionA.events.filter(e => e.type === 'assistant').map(e => (e as { text: string }).text)
      expect(aTexts).toEqual(['a1-reply', 'a2-reply', 'a3-reply'])
    } finally {
      releaseBusy()
      await observer.stop()
      pool.closeAll()
    }
  })

  it('guards sweepIdleSessions against overlapping re-entrant invocations via isSweeping', async () => {
    const root = makeTempDir()
    const now = 120_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    let llmCalls = 0
    let notifyEntered!: () => void
    const entered = new Promise<void>(resolve => {
      notifyEntered = resolve
    })
    let releaseLlm!: () => void
    const gate = new Promise<void>(resolve => {
      releaseLlm = resolve
    })

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm: {
        async complete() {
          llmCalls += 1
          notifyEntered()
          await gate
          return {
            toolUse: { name: 'emit_records', input: { records: [] } },
            usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }
      },
      idleMs: 1_000,
      clock
    })

    try {
      const store = new SqliteSessionObserverStore({ namespace: 'obs_reentrant_ns', dbPool: pool, clock })
      store.appendEvents({
        sessionId: 'sess-reentrant',
        provider: 'anthropic',
        events: [{ type: 'user', text: 'Re-entrancy guard test event '.repeat(30), timestampMs: now - 5_000 }],
        nowMs: now - 5_000
      })

      const sweep1 = observer.sweepIdleSessions(now)
      await entered

      // Overlapping sweep immediately short-circuits with 0 without triggering a second extraction!
      expect(await observer.sweepIdleSessions(now)).toBe(0)
      expect(llmCalls).toBe(1)

      releaseLlm()
      expect(await sweep1).toBe(1)
      expect(llmCalls).toBe(1)
    } finally {
      releaseLlm()
      await observer.stop()
      pool.closeAll()
    }
  })

  it('self-heals missed/interrupted observe turns across Anthropic and Codex full history using persisted ingest cursor (Bug #4)', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm: {
        async complete() {
          return {
            toolUse: { name: 'emit_records', input: { records: [] } },
            usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }
      }
    })

    try {
      const observerStore = new SqliteSessionObserverStore({ namespace: 'obs_heal_ns', dbPool: pool })

      // 1. Anthropic: Turn 1 observed, Turn 2 MISSED (interrupted!), Turn 3 observed -> heals Turn 2 with 0 duplicates!
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-heal-cc',
        namespace: 'obs_heal_ns',
        requestBody: JSON.stringify({
          messages: [{ role: 'user', content: 'Turn 1 user prompt' }]
        }),
        assistantText: 'Turn 1 assistant reply'
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)

      // Turn 2 was NEVER sent to /observe; Turn 3 carries full history [U1, A1, U2, A2_partial, U3]
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-heal-cc',
        namespace: 'obs_heal_ns',
        requestBody: JSON.stringify({
          messages: [
            { role: 'user', content: 'Turn 1 user prompt' },
            { role: 'assistant', content: [{ type: 'text', text: 'Turn 1 assistant reply' }] },
            { role: 'user', content: 'Turn 2 MISSED user prompt' },
            { role: 'assistant', content: [{ type: 'text', text: 'Turn 2 MISSED partial assistant reply' }] },
            { role: 'user', content: 'Turn 3 user prompt' }
          ]
        }),
        assistantText: 'Turn 3 assistant reply'
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)

      const ccState = observerStore.loadSession('sess-heal-cc', 'anthropic')!
      expect(ccState.lastIngestedMsgCount).toBe(5)
      expect(ccState.lastIngestedTailHash.length).toBeGreaterThan(0)
      expect(
        ccState.events.map(e => `${e.type}:${'text' in e ? e.text : ''}`)
      ).toEqual([
        'user:Turn 1 user prompt',
        'assistant:Turn 1 assistant reply',
        'user:Turn 2 MISSED user prompt',
        'assistant:Turn 2 MISSED partial assistant reply',
        'user:Turn 3 user prompt',
        'assistant:Turn 3 assistant reply'
      ])

      // 2. Codex store:false full-history: Turn 1 observed, Turn 2 MISSED, Turn 3 observed -> heals Turn 2 cleanly!
      observer.enqueue({
        provider: 'openai',
        path: '/codex/responses',
        sessionId: 'sess-heal-cx',
        namespace: 'obs_heal_ns',
        requestBody: JSON.stringify({
          input: [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Codex T1 prompt' }] }]
        }),
        assistantText: 'Codex T1 answer'
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)

      observer.enqueue({
        provider: 'openai',
        path: '/codex/responses',
        sessionId: 'sess-heal-cx',
        namespace: 'obs_heal_ns',
        requestBody: JSON.stringify({
          input: [
            { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Codex T1 prompt' }] },
            { type: 'agent_message', content: 'Codex T1 answer' },
            { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Codex T2 MISSED prompt' }] },
            { type: 'agent_message', content: 'Codex T2 MISSED answer' },
            { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Codex T3 prompt' }] }
          ]
        }),
        assistantText: 'Codex T3 answer'
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)

      const cxState = observerStore.loadSession('sess-heal-cx', 'openai')!
      expect(cxState.lastIngestedMsgCount).toBe(5)
      expect(
        cxState.events.map(e => `${e.type}:${'text' in e ? e.text : ''}`)
      ).toEqual([
        'user:Codex T1 prompt',
        'assistant:Codex T1 answer',
        'user:Codex T2 MISSED prompt',
        'assistant:Codex T2 MISSED answer',
        'user:Codex T3 prompt',
        'assistant:Codex T3 answer'
      ])
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('bounds prepared snapshot cache by per-namespace and global byte caps with LRU eviction and 5m TTL, and isolates keys by (namespace, userId)', async () => {
    const root = makeTempDir()
    let now = 130_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm: {
        async complete() {
          return {
            toolUse: { name: 'emit_records', input: { records: [] } },
            usage: { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
          }
        }
      },
      maxSnapshotCacheBytes: 4_000,
      maxSnapshotNamespaceBytes: 2_000,
      clock
    })

    try {
      const makeSnap = (sessionId: string, approxChars: number) => ({
        provider: 'anthropic' as const,
        path: '/v1/messages',
        sessionId,
        portableProject: { scope: 'project' as const, project: 'repo:snap' },
        isDeltaMode: false,
        requestBody: { messages: [] },
        approxChars
      })

      // 1. Namespace A caches a 500-char (~1000B) live snapshot
      const idA = observer.putPreparedSnapshot('ns_snap_a', makeSnap('s-a', 500))
      expect(idA).toBeTruthy()

      // 2. Noisy Namespace B pushes three 500-char (~1000B) snapshots -> capped at 2000B per namespace,
      //    evicting ONLY B's oldest snapshot and NEVER evicting A's live snapshot!
      const idB1 = observer.putPreparedSnapshot('ns_snap_b', makeSnap('s-b1', 500))
      const idB2 = observer.putPreparedSnapshot('ns_snap_b', makeSnap('s-b2', 500))
      const idB3 = observer.putPreparedSnapshot('ns_snap_b', makeSnap('s-b3', 500))

      const stats = observer.getPreparedSnapshotStats()
      expect(stats.totalBytes).toBeLessThanOrEqual(4_000)
      expect(stats.namespaceBytes.ns_snap_b).toBeLessThanOrEqual(2_000)
      expect(observer.takePreparedSnapshot('ns_snap_b', idB1)).toBeNull() // evicted by per-ns cap
      expect(observer.takePreparedSnapshot('ns_snap_a', idA)).not.toBeNull() // A's live snapshot survived!
      expect(observer.takePreparedSnapshot('ns_snap_b', idB2)).not.toBeNull()
      expect(observer.takePreparedSnapshot('ns_snap_b', idB3)).not.toBeNull()
      expect(observer.getPreparedSnapshotStats().totalBytes).toBe(0)

      // 3. Default 5m TTL expires stale snapshots cleanly
      const idTtl = observer.putPreparedSnapshot('ns_snap_a', makeSnap('s-ttl', 200))
      now += 5 * 60 * 1000 + 1
      expect(observer.takePreparedSnapshot('ns_snap_a', idTtl)).toBeNull()

      // 4. Shared-namespace (namespace, userId) OpenRouter key isolation:
      //    keyless codex request must NEVER clear claude-code's personal key!
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-cc-shared',
        namespace: 'ns_shared_keys',
        userId: 'claude-code',
        openRouterApiKey: 'sk-or-cc-personal',
        hasOpenRouterKey: true,
        assistantText: 'ok'
      })
      expect(observer.getNamespaceApiKey('ns_shared_keys')).toBe('sk-or-cc-personal')

      observer.enqueue({
        provider: 'openai',
        path: '/codex/responses',
        sessionId: 'sess-cx-shared',
        namespace: 'ns_shared_keys',
        userId: 'codex',
        hasOpenRouterKey: false,
        assistantText: 'ok'
      })
      expect(observer.getNamespaceApiKey('ns_shared_keys')).toBe('sk-or-cc-personal')

      // Only claude-code's own hasOpenRouterKey: false clears claude-code's key
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-cc-shared',
        namespace: 'ns_shared_keys',
        userId: 'claude-code',
        hasOpenRouterKey: false,
        assistantText: 'ok'
      })
      expect(observer.getNamespaceApiKey('ns_shared_keys')).toBeUndefined()
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('enforces 400k/30m marathon cadence, caps tool measurement, bounds overlap to 12k with boundary marker, and persists flushReason', async () => {
    expect(MARATHON_CHAR_THRESHOLD).toBe(400_000)
    expect(DEFAULT_MARATHON_COOLDOWN_MS).toBe(30 * 60 * 1000)
    expect(DEFAULT_EXTRACTION_CHUNK_MAX_CHARS).toBe(480_000)
    expect(MAX_INCREMENTAL_OVERLAP_CHARS).toBe(12_000)

    // P0 #2: Single massive tool output / input is capped to extractor truncation limits when measuring
    expect(
      measureEventsChars([
        { type: 'tool_result', name: 'Bash', outputText: 'z'.repeat(500_000) },
        { type: 'tool_call', name: 'Write', input: { content: 'q'.repeat(500_000) } }
      ])
    ).toBe(MAX_TOOL_RESULT_CHARS + 'Write'.length + MAX_TOOL_INPUT_CHARS)

    const root = makeTempDir()
    let now = 50_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    const capturedPrompts: string[] = []
    const llm: LlmTransport = {
      async complete(req: LlmCompletionRequest) {
        capturedPrompts.push(req.messages[0]?.content ?? '')
        return {
          toolUse: { name: 'emit_records', input: { records: [] } },
          usage: { inputTokens: 100, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      marathonCharThreshold: 2_000,
      marathonCooldownMs: 30 * 60 * 1000,
      clock
    })

    try {
      const turn1 = `TURN1_MARKER ${'a'.repeat(2_500)}`
      const turn2 = `TURN2_MARKER ${'b'.repeat(2_500)}`
      const turn3 = `TURN3_MARKER ${'c'.repeat(2_500)}`

      // 1. First marathon run fires immediately when unextracted chars > threshold
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-cadence',
        namespace: 'obs_cadence_ns',
        requestBody: JSON.stringify({ messages: [{ role: 'user', content: turn1 }] }),
        assistantText: `REPLY1 ${'r'.repeat(10_500)}`
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)
      expect(capturedPrompts).toHaveLength(1)

      // 2. Second huge turn 5 minutes later (inside 30m marathon cooldown) does NOT trigger marathon
      now += 5 * 60 * 1000
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-cadence',
        namespace: 'obs_cadence_ns',
        requestBody: JSON.stringify({
          messages: [
            { role: 'user', content: turn1 },
            { role: 'assistant', content: `REPLY1 ${'r'.repeat(10_500)}` },
            { role: 'user', content: turn2 }
          ]
        }),
        assistantText: 'REPLY2 short'
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)
      expect(capturedPrompts).toHaveLength(1)

      // 3. Turn 3 after 30 minutes triggers marathon, caps overlap to <=12k (keeping REPLY1 ~10.5k, dropping TURN1 ~2.5k),
      //    and inserts literal NEW_EVENTS_BOUNDARY_MARKER between prior overlap and new events!
      now += 26 * 60 * 1000
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-cadence',
        namespace: 'obs_cadence_ns',
        requestBody: JSON.stringify({
          messages: [
            { role: 'user', content: turn1 },
            { role: 'assistant', content: `REPLY1 ${'r'.repeat(10_500)}` },
            { role: 'user', content: turn2 },
            { role: 'assistant', content: 'REPLY2 short' },
            { role: 'user', content: turn3 }
          ]
        }),
        assistantText: 'REPLY3 short'
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)
      expect(capturedPrompts).toHaveLength(2)

      const secondPrompt = capturedPrompts[1]!
      const transcriptBody = secondPrompt.slice(secondPrompt.indexOf('Transcript:\n'))
      expect(transcriptBody).toContain(NEW_EVENTS_BOUNDARY_MARKER)
      expect(transcriptBody).toContain('REPLY1')
      expect(transcriptBody).not.toContain('TURN1_MARKER')
      expect(transcriptBody.indexOf('REPLY1')).toBeLessThan(transcriptBody.indexOf(NEW_EVENTS_BOUNDARY_MARKER))
      expect(transcriptBody.indexOf(NEW_EVENTS_BOUNDARY_MARKER)).toBeLessThan(transcriptBody.indexOf('TURN2_MARKER'))

      // 4. Compaction flush ignores marathon cooldown and persists flushReason: 'compaction'
      now += 60 * 1000
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-cadence',
        namespace: 'obs_cadence_ns',
        requestBody: JSON.stringify({
          messages: [
            { role: 'user', content: turn1 },
            { role: 'assistant', content: `REPLY1 ${'r'.repeat(10_500)}` },
            { role: 'user', content: turn2 },
            { role: 'assistant', content: 'REPLY2 short' },
            { role: 'user', content: turn3 },
            { role: 'assistant', content: 'REPLY3 short' },
            { role: 'user', content: 'TURN4_COMPACTION final prompt before compaction with enough text to pass min tokens threshold' }
          ]
        }),
        assistantText: 'REPLY4 final answer'
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)
      await observer.flushSession('obs_cadence_ns', 'sess-cadence', 'compaction', { provider: 'anthropic' })
      expect(capturedPrompts).toHaveLength(3)

      const runsRes = listExtractionRuns(pool.getDb('obs_cadence_ns'), 'obs_cadence_ns', { limit: 10 })
      const reasons = runsRes.runs.map(r => r.flushReason)
      expect(reasons).toEqual(['compaction', 'marathon', 'marathon'])
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('records positive-only verdicts on marathon/partial windows, never stamps false unhelpful on trimmed or post-prune resumed turns, and rejects invalid helpfulMemoryIds', async () => {
    // Error tool_result gets MAX_ERROR_TOOL_RESULT_CHARS while normal gets MAX_TOOL_RESULT_CHARS,
    // and standalone AGENTS.md / Varde directive wrappers contribute 0 measured chars.
    expect(
      measureEventsChars([
        { type: 'user', text: '# AGENTS.md instructions\n\n<INSTRUCTIONS>\nrules\n</INSTRUCTIONS>' },
        { type: 'tool_result', name: 'Bash', isError: true, outputText: 'e'.repeat(20_000) },
        { type: 'tool_result', name: 'Bash', isError: false, outputText: 'o'.repeat(20_000) }
      ])
    ).toBe(MAX_ERROR_TOOL_RESULT_CHARS + MAX_TOOL_RESULT_CHARS)

    const root = makeTempDir()
    let now = 60_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    const adapters = createNamespaceAdapters({
      namespace: 'obs_verdict_defer_ns',
      dbPool: pool,
      vectorCache,
      embedder: makeEmbedder(),
      clock
    })

    const seedMem = async (id: string, what: string, basis: number) => {
      const rec: DiscoveryRecord = {
        id,
        type: 'discovery',
        what,
        where: 'codex-plugin/config.ts',
        evidence: 'verified',
        confidence: 'verified',
        scope: 'project',
        project: 'repo:varde',
        timestamp: now,
        retrievalCount: 0,
        usageCount: 0,
        embedding: unitBasis(basis)
      }
      await adapters.store.insert(rec)
    }
    await seedMem('mem-early-helpful', 'Use readReleaseFile for non-secret binding files', 3)
    await seedMem('mem-still-unused', 'Check second config path later', 4)
    await seedMem('mem-resumed-short', 'Post-prune newly injected memory', 5)
    await seedMem('mem-invalid-a', 'Single-chunk memory A', 6)
    await seedMem('mem-invalid-b', 'Single-chunk memory B', 7)

    const llmCalls: Array<{ tool: string; prompt: string }> = []
    let nextHelpfulPayload: unknown = ['mem-early-helpful']
    let includeHelpfulField = true
    const llm: LlmTransport = {
      async complete(req: LlmCompletionRequest) {
        const toolName = req.tools?.[0]?.name ?? ''
        const prompt = req.messages[0]?.content ?? ''
        llmCalls.push({ tool: toolName, prompt })
        return {
          toolUse: {
            name: 'emit_records',
            input: includeHelpfulField
              ? { records: [], helpfulMemoryIds: nextHelpfulPayload }
              : { records: [] }
          },
          usage: { inputTokens: 100, outputTokens: 20, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      clock
    })

    try {
      const db = pool.getDb('obs_verdict_defer_ns')
      const injStore = new SessionInjectionStore({ clock })
      const observerStore = new SqliteSessionObserverStore({
        namespace: 'obs_verdict_defer_ns',
        dbPool: pool,
        clock
      })

      const injectForSession = async (sessionId: string, prompt: string, memoryIds: string[]) => {
        const ctx = await injStore.prepareTurn({
          db,
          provider: 'anthropic',
          path: '/v1/messages',
          headers: {
            'x-app': 'cli',
            'user-agent': 'claude-cli/2.1.336',
            'x-claude-code-session-id': sessionId
          },
          sessionId,
          rawBody: JSON.stringify({
            stream: true,
            tools: [{ name: 'Bash', input_schema: { type: 'object' } }],
            system: [{ type: 'text', text: '<env>Primary working directory: /srv/varde</env>' }],
            messages: [{ role: 'user', content: prompt }]
          }),
          nowMs: now
        })
        injStore.commitInjection({
          db,
          ctx,
          injectedText: '<prior-knowledge>injected facts</prior-knowledge>',
          memoryIds,
          kind: 'prompt',
          nowMs: now
        })
      }

      const getAutoVerdict = (sessionId: string, memoryId: string): string | null =>
        db
          .query<{ auto_verdict: string | null }, [string, string]>(
            "SELECT auto_verdict FROM session_memory_verdicts WHERE session_id = ? AND provider = 'anthropic' AND memory_id = ?"
          )
          .get(sessionId, memoryId)?.auto_verdict ?? null

      // 1. 8-turn marathon flush: Turn 1 used mem-early-helpful, mem-still-unused not yet used.
      //    Marathon immediately persists mem-early-helpful=helpful (before overlap trim drops Turn 1!)
      //    and leaves mem-still-unused UNSET (never false unhelpful).
      await injectForSession('sess-marathon-8', 'Implement phase 1 optimization', ['mem-early-helpful', 'mem-still-unused'])
      const eightTurns = Array.from({ length: 8 }, (_, idx) => ([
        { type: 'user' as const, text: `Turn ${idx + 1}: working through varde files ${'x'.repeat(120)}`, timestampMs: now + idx * 20 },
        { type: 'assistant' as const, text: `Completed step ${idx + 1} ${'y'.repeat(120)}`, timestampMs: now + idx * 20 + 10 }
      ])).flat()
      observerStore.appendEvents({
        sessionId: 'sess-marathon-8',
        provider: 'anthropic',
        project: 'repo:varde',
        cwd: '/srv/varde',
        events: eightTurns,
        nowMs: now + 200
      })

      nextHelpfulPayload = ['mem-early-helpful']
      await observer.flushSession('obs_verdict_defer_ns', 'sess-marathon-8', 'marathon', { provider: 'anthropic' })
      expect(llmCalls).toHaveLength(1)
      expect(getAutoVerdict('sess-marathon-8', 'mem-early-helpful')).toBe('helpful')
      expect(getAutoVerdict('sess-marathon-8', 'mem-still-unused')).toBeNull()
      expect((await adapters.store.getById('mem-early-helpful'))?.usageCount).toBe(1)
      expect((await adapters.store.getById('mem-still-unused'))?.usageCount).toBe(0)

      // Subsequent idle flush with 0 new turns makes 0 extra LLM calls and leaves mem-still-unused unset
      // (never stamps unhelpful on a trimmed 5-turn overlap window!).
      await observer.flushSession('obs_verdict_defer_ns', 'sess-marathon-8', 'idle', { provider: 'anthropic' })
      expect(llmCalls).toHaveLength(1)
      expect(getAutoVerdict('sess-marathon-8', 'mem-still-unused')).toBeNull()

      // 2. Resumed session after idle prune (extractedHighWater > 0) with short "hi" + newly injected memory
      //    must skip LLM (< extractionMinTokens) and leave mem-resumed-short UNSET.
      now += 1_000_000
      expect(observerStore.pruneIdleSessionRetainingWatermark('sess-marathon-8', now, 'anthropic')).toBe(true)
      now += 10_000
      await injectForSession('sess-marathon-8', 'hi', ['mem-resumed-short'])
      observerStore.appendEvents({
        sessionId: 'sess-marathon-8',
        provider: 'anthropic',
        project: 'repo:varde',
        cwd: '/srv/varde',
        events: [{ type: 'user', text: 'hi', timestampMs: now }],
        nowMs: now
      })
      await observer.flushSession('obs_verdict_defer_ns', 'sess-marathon-8', 'idle', { provider: 'anthropic' })
      expect(llmCalls).toHaveLength(1)
      expect(getAutoVerdict('sess-marathon-8', 'mem-resumed-short')).toBeNull()

      // 3. Single-chunk terminal flush with invalid helpfulMemoryIds (['unknown-only'], [123], omitted)
      //    leaves verdicts UNSET; mixed valid + unknown credits valid positive without stamping other
      //    unrated memory unhelpful.
      await injectForSession('sess-invalid-ids', 'Investigate config loading', ['mem-invalid-a', 'mem-invalid-b'])
      observerStore.appendEvents({
        sessionId: 'sess-invalid-ids',
        provider: 'anthropic',
        project: 'repo:varde',
        cwd: '/srv/varde',
        events: [{ type: 'user', text: 'Investigate config loading thoroughly ' + 'z'.repeat(600), timestampMs: now }],
        nowMs: now
      })

      nextHelpfulPayload = ['unknown-only-id']
      await observer.flushSession('obs_verdict_defer_ns', 'sess-invalid-ids', 'idle', { provider: 'anthropic' })
      expect(getAutoVerdict('sess-invalid-ids', 'mem-invalid-a')).toBeNull()
      expect(getAutoVerdict('sess-invalid-ids', 'mem-invalid-b')).toBeNull()

      // Mixed valid + unknown ID credits mem-invalid-a=helpful while leaving mem-invalid-b unset (not unhelpful)
      observerStore.appendEvents({
        sessionId: 'sess-invalid-ids',
        provider: 'anthropic',
        events: [{ type: 'assistant', text: 'Follow-up details ' + 'q'.repeat(600), timestampMs: now + 50 }],
        nowMs: now + 50
      })
      nextHelpfulPayload = ['mem-invalid-a', 'truncated-b']
      await observer.flushSession('obs_verdict_defer_ns', 'sess-invalid-ids', 'idle', { provider: 'anthropic' })
      expect(getAutoVerdict('sess-invalid-ids', 'mem-invalid-a')).toBe('helpful')
      expect(getAutoVerdict('sess-invalid-ids', 'mem-invalid-b')).toBeNull()
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('advances watermark with zero overlap on deterministic provider refusal without retrying', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    let now = 1_760_000_000_000
    const clock = { now: () => now }

    const seenPrompts: string[] = []
    const llm: LlmTransport = {
      async complete(req) {
        const prompt = req.messages.map(m => m.content).join('\n')
        seenPrompts.push(prompt)
        if (prompt.includes('TRIGGER_REFUSAL_PAYLOAD')) {
          return {
            text: '',
            usage: { inputTokens: 120, outputTokens: 0, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'refusal'
          }
        }
        return {
          toolUse: {
            name: 'emit_records',
            input: {
              records: [
                {
                  type: 'discovery',
                  scope: 'project',
                  project: 'repo:clean-app',
                  what: 'Clean chunk after refused chunk still extracts normally',
                  where: 'src/clean.ts',
                  evidence: 'Verified after refusal watermark advance',
                  confidence: 'verified',
                  sourceExcerpt: 'CLEAN_FOLLOWUP_TURN'
                }
              ]
            }
          },
          usage: { inputTokens: 80, outputTokens: 25, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      clock,
      idleMs: 60_000,
      failureBackoffBaseMs: 60_000,
      failureBackoffMaxMs: 3_600_000,
      maxFailedIdleRetentionMs: 86_400_000,
      defaultOpenRouterApiKey: 'sk-refusal-test'
    })

    try {
      const observerStore = new SqliteSessionObserverStore({
        namespace: 'obs_refusal_ns',
        dbPool: pool,
        clock
      })

      // 1. Single-chunk idle session hits refusal -> advances watermark, clears backoff,
      //    records failed run with code='refusal', prunes cleanly, and NEVER retries on later sweeps!
      observerStore.appendEvents({
        sessionId: 'sess-refusal-idle',
        provider: 'openai',
        project: 'repo:clean-app',
        cwd: '/srv/clean-app',
        events: [
          { type: 'user', text: `TRIGGER_REFUSAL_PAYLOAD ${'x'.repeat(600)}`, timestampMs: now },
          { type: 'assistant', text: `Assistant response ${'y'.repeat(200)}`, timestampMs: now + 10 }
        ],
        nowMs: now
      })

      now += 120_000
      expect(await observer.sweepIdleSessions(now)).toBe(1)
      expect(seenPrompts).toHaveLength(1)

      // Session must be pruned with watermark retained and zero retry backoff
      expect(observerStore.loadSession('sess-refusal-idle', 'openai')).toBeNull()
      expect(observerStore.getSessionWatermark('sess-refusal-idle', 'openai')?.extractedHighWater).toBe(2)

      // Extraction run still records the refusal as failed for observability
      const runs = listExtractionRuns(pool.getDb('obs_refusal_ns'), 'obs_refusal_ns', { limit: 10 }).runs
      expect(runs).toHaveLength(1)
      expect(runs[0]?.status).toBe('failed')
      expect(runs[0]?.error?.kind === 'api_error' ? runs[0].error.code : undefined).toBe('refusal')
      const rawRunPayload = pool
        .getDb('obs_refusal_ns')
        .query<{ payload_json: string }, [string]>('SELECT payload_json FROM extraction_runs WHERE run_id = ?')
        .get(runs[0]!.runId)
      const parsedRun = JSON.parse(rawRunPayload!.payload_json) as ExtractionRun
      expect(parsedRun.extractedEventCount).toBe(2)

      // Subsequent idle sweeps make ZERO further LLM calls
      now += 3_600_000
      expect(await observer.sweepIdleSessions(now)).toBe(0)
      now += 3_600_000
      expect(await observer.sweepIdleSessions(now)).toBe(0)
      expect(seenPrompts).toHaveLength(1)

      // 2. Resumed/ongoing session: refused chunk is trimmed with 0 overlap so subsequent clean turns
      //    never carry the refused payload into the next extraction!
      observerStore.appendEvents({
        sessionId: 'sess-refusal-resume',
        provider: 'openai',
        project: 'repo:clean-app',
        cwd: '/srv/clean-app',
        events: [
          { type: 'user', text: `TRIGGER_REFUSAL_PAYLOAD ${'a'.repeat(600)}`, timestampMs: now },
          { type: 'assistant', text: `Refused turn reply ${'b'.repeat(200)}`, timestampMs: now + 10 }
        ],
        nowMs: now
      })
      await observer.flushSession('obs_refusal_ns', 'sess-refusal-resume', 'compaction', { provider: 'openai' })
      expect(seenPrompts).toHaveLength(2)

      const afterRefusal = observerStore.loadSession('sess-refusal-resume', 'openai')!
      expect(afterRefusal.events).toHaveLength(0)
      expect(afterRefusal.lastExtractedEventIdx).toBe(0)
      expect(afterRefusal.extractedHighWater).toBe(2)
      expect(afterRefusal.retryCount).toBe(0)
      expect(afterRefusal.nextRetryAt).toBeNull()

      // Append clean follow-up turns and flush -> must NOT contain TRIGGER_REFUSAL_PAYLOAD and must succeed!
      now += 5_000
      observerStore.appendEvents({
        sessionId: 'sess-refusal-resume',
        provider: 'openai',
        project: 'repo:clean-app',
        cwd: '/srv/clean-app',
        events: [
          { type: 'user', text: `CLEAN_FOLLOWUP_TURN ${'c'.repeat(600)}`, timestampMs: now },
          { type: 'assistant', text: `Clean discovery output ${'d'.repeat(200)}`, timestampMs: now + 10 }
        ],
        nowMs: now
      })
      await observer.flushSession('obs_refusal_ns', 'sess-refusal-resume', 'compaction', { provider: 'openai' })
      expect(seenPrompts).toHaveLength(3)
      expect(seenPrompts[2]).toContain('CLEAN_FOLLOWUP_TURN')
      expect(seenPrompts[2]).not.toContain('TRIGGER_REFUSAL_PAYLOAD')

      const adapters = createNamespaceAdapters({
        namespace: 'obs_refusal_ns',
        dbPool: pool,
        vectorCache,
        embedder: makeEmbedder(),
        clock
      })
      const stored = await adapters.store.query({
        filter: { project: 'repo:clean-app', excludeDeprecated: true },
        limit: 10,
        offset: 0
      })
      expect(stored.some(r => r.type === 'discovery' && r.what.includes('Clean chunk after refused chunk'))).toBe(true)
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('preserves response-dedup across zero-overlap marathon refusal, skips short intermediate chunks without pruning later clean chunks, isolates poisoned injected snippets, and clears stale catch-all projects', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    let now = 1_760_100_000_000
    const clock = { now: () => now }

    const seenPrompts: string[] = []
    const llm: LlmTransport = {
      async complete(req) {
        const prompt = req.messages.map(m => m.content).join('\n')
        seenPrompts.push(prompt)
        if (prompt.includes('TRIGGER_REFUSAL_PAYLOAD')) {
          return {
            text: '',
            usage: { inputTokens: 100, outputTokens: 0, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'refusal'
          }
        }
        return {
          toolUse: {
            name: 'emit_records',
            input: {
              records: [
                {
                  type: 'discovery',
                  scope: 'project',
                  what: 'Extracted clean turn cleanly',
                  where: 'src/ok.ts',
                  evidence: 'CLEAN_MARKER',
                  confidence: 'verified',
                  sourceExcerpt: 'CLEAN_MARKER'
                }
              ]
            }
          },
          usage: { inputTokens: 60, outputTokens: 20, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      llm,
      clock,
      idleMs: 60_000,
      marathonCharThreshold: 500,
      marathonCooldownMs: 0,
      maxExtractionChunkChars: 4_000,
      defaultOpenRouterApiKey: 'sk-refusal-edge'
    })

    try {
      const ns = 'obs_refusal_edges_ns'
      const observerStore = new SqliteSessionObserverStore({ namespace: ns, dbPool: pool, clock })

      // 1. Marathon refusal where marker is ONLY in assistantText: zero-overlap trim preserves
      //    lastEventWasResponse so Turn 2 full-history enqueue skips the refused assistant reply!
      const u1 = `CLEAN_USER_TURN_1 ${'u'.repeat(550)}`
      const a1Refused = `TRIGGER_REFUSAL_PAYLOAD ${'r'.repeat(200)}`
      const u2Clean = `CLEAN_MARKER follow-up user turn ${'v'.repeat(550)}`
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-marathon-refused-asst',
        namespace: ns,
        requestBody: JSON.stringify({
          system: 'Primary working directory: /mnt/Programming/clean-app',
          messages: [{ role: 'user', content: u1 }]
        }),
        assistantText: a1Refused
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)
      expect(seenPrompts).toHaveLength(1)
      expect(seenPrompts[0]).toContain('TRIGGER_REFUSAL_PAYLOAD')
      expect(observerStore.loadSession('sess-marathon-refused-asst', 'anthropic')?.lastEventWasResponse).toBe(true)

      now += 5_000
      observer.enqueue({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-marathon-refused-asst',
        namespace: ns,
        requestBody: JSON.stringify({
          system: 'Primary working directory: /mnt/Programming/clean-app',
          messages: [
            { role: 'user', content: u1 },
            { role: 'assistant', content: a1Refused },
            { role: 'user', content: u2Clean }
          ]
        }),
        assistantText: 'CLEAN_MARKER assistant reply'
      })
      while (observer.pendingCount() > 0) await Bun.sleep(5)
      expect(seenPrompts).toHaveLength(2)
      expect(seenPrompts[1]).toContain('CLEAN_MARKER')
      expect(seenPrompts[1]).not.toContain('TRIGGER_REFUSAL_PAYLOAD')

      // 2. Short intermediate chunk ('hi') between refused chunk and 4,009-char clean chunk:
      //    idle sweep must advance past 'hi' and extract the clean chunk without pruning it unseen!
      const promptsBeforeCase2 = seenPrompts.length
      observerStore.appendEvents({
        sessionId: 'sess-short-middle',
        provider: 'openai',
        project: 'repo:clean-app',
        cwd: '/mnt/Programming/clean-app',
        events: [
          { type: 'user', text: `TRIGGER_REFUSAL_PAYLOAD ${'x'.repeat(4_010)}`, timestampMs: now },
          { type: 'user', text: 'hi', timestampMs: now + 10 },
          { type: 'user', text: `CLEAN_MARKER_AFTER_SHORT ${'y'.repeat(4_009)}`, timestampMs: now + 20 }
        ],
        nowMs: now
      })
      now += 120_000
      await observer.sweepIdleSessions(now)
      const case2Prompts = seenPrompts.slice(promptsBeforeCase2)
      expect(case2Prompts).toHaveLength(2)
      expect(case2Prompts[0]).toContain('TRIGGER_REFUSAL_PAYLOAD')
      expect(case2Prompts[1]).toContain('CLEAN_MARKER_AFTER_SHORT')

      // 3. Refusal triggered ONLY by an unrated injected memory snippet:
      //    retries once without injected snippets, extracts clean chunk, and skips re-sending snippet!
      const promptsBeforeCase3 = seenPrompts.length
      observerStore.appendEvents({
        sessionId: 'sess-poison-snippet',
        provider: 'anthropic',
        project: 'repo:clean-app',
        cwd: '/mnt/Programming/clean-app',
        events: [
          { type: 'user', text: `CLEAN_MARKER_POISON_TEST ${'p'.repeat(600)}`, timestampMs: now }
        ],
        nowMs: now
      })
      pool.getDb(ns).run(
        'UPDATE active_sessions SET injected_memories_json = ? WHERE session_id = ? AND provider = ?',
        JSON.stringify([{ id: 'mem-poison', type: 'warning', snippet: 'TRIGGER_REFUSAL_PAYLOAD snippet', injectedAt: now }]),
        'sess-poison-snippet',
        'anthropic'
      )
      await observer.flushSession(ns, 'sess-poison-snippet', 'compaction', { provider: 'anthropic' })
      const case3Prompts = seenPrompts.slice(promptsBeforeCase3)
      expect(case3Prompts).toHaveLength(2)
      expect(case3Prompts[0]).toContain('TRIGGER_REFUSAL_PAYLOAD snippet')
      expect(case3Prompts[1]).toContain('CLEAN_MARKER_POISON_TEST')
      expect(case3Prompts[1]).not.toContain('TRIGGER_REFUSAL_PAYLOAD')
      // Poisoned snippet was marked rated/skipped so subsequent clean chunk does not resend it
      now += 5_000
      observerStore.appendEvents({
        sessionId: 'sess-poison-snippet',
        provider: 'anthropic',
        events: [{ type: 'user', text: `CLEAN_MARKER_SECOND_CHUNK ${'q'.repeat(600)}`, timestampMs: now }],
        nowMs: now
      })
      await observer.flushSession(ns, 'sess-poison-snippet', 'compaction', { provider: 'anthropic' })
      expect(seenPrompts).toHaveLength(promptsBeforeCase3 + 3)
      expect(seenPrompts[seenPrompts.length - 1]).not.toContain('TRIGGER_REFUSAL_PAYLOAD')

      // 4. Existing session with stale repo:Programming heals to environment when /mnt/Programming observed
      const promptsBeforeCase4 = seenPrompts.length
      observerStore.appendEvents({
        sessionId: 'sess-stale-catchall',
        provider: 'openai',
        project: 'repo:Programming',
        cwd: '/mnt/Programming',
        events: [{ type: 'user', text: `Initial turn ${'m'.repeat(200)}`, timestampMs: now }],
        nowMs: now
      })
      expect(observerStore.loadSession('sess-stale-catchall', 'openai')?.project).toBe('repo:Programming')
      observerStore.appendEvents({
        sessionId: 'sess-stale-catchall',
        provider: 'openai',
        project: '',
        cwd: '/mnt/Programming',
        events: [{ type: 'user', text: `CLEAN_MARKER catch-all follow-up ${'n'.repeat(600)}`, timestampMs: now + 10 }],
        nowMs: now + 10
      })
      expect(observerStore.loadSession('sess-stale-catchall', 'openai')?.project).toBeNull()
      await observer.flushSession(ns, 'sess-stale-catchall', 'compaction', { provider: 'openai' })
      expect(seenPrompts[promptsBeforeCase4]).not.toContain('repo:Programming')
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('stamps sourceCompactionEpoch on extracted records (previousEpoch on compaction, current epoch on idle)', async () => {
    const root = makeTempDir()
    const now = 9_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    const ns = 'obs_epoch_stamp'
    let emittedIdx = 0
    let embedIdx = 0

    const distinctEmbedder: EmbeddingClient = {
      dimensions: DIM,
      async embed(texts) {
        return texts.map(() => {
          embedIdx += 1
          return new Float32Array(unitBasis(embedIdx))
        })
      }
    }

    const llm: LlmTransport = {
      async complete() {
        emittedIdx += 1
        return {
          toolUse: {
            name: 'emit_records',
            input: {
              records: [
                {
                  type: 'discovery',
                  scope: 'project',
                  project: 'repo:epoch-app',
                  what: `Epoch stamping discovery #${emittedIdx} with distinct wording`,
                  where: `src/file${emittedIdx}.ts`,
                  evidence: 'Verified in unit test',
                  confidence: 'verified',
                  sourceExcerpt: `Observed in turn ${emittedIdx}`
                }
              ]
            }
          },
          usage: { inputTokens: 30, outputTokens: 20, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: distinctEmbedder,
      defaultOpenRouterApiKey: 'sk-or-epoch-stamp-test',
      llm,
      clock
    })

    try {
      const observerStore = new SqliteSessionObserverStore({ namespace: ns, dbPool: pool, clock })
      observerStore.appendEvents({
        sessionId: 'sess-epoch-stamp',
        provider: 'google',
        project: 'repo:epoch-app',
        cwd: '/mnt/Programming/epoch-app',
        events: [
          { type: 'user', text: `Pre-compaction work in epoch 1 ${'a'.repeat(500)}`, timestampMs: now },
          { type: 'tool_call', name: 'run_command', input: { CommandLine: 'git status' }, timestampMs: now + 5 },
          { type: 'tool_result', name: 'run_command', outputText: 'On branch main', timestampMs: now + 8 },
          { type: 'assistant', text: `Finished pre-compaction work ${'b'.repeat(500)}`, timestampMs: now + 10 }
        ],
        nowMs: now
      })
      // Simulate compaction_epoch already bumped from 1 -> 2 before compaction flush runs
      pool.getDb(ns).run(
        'UPDATE active_sessions SET compaction_epoch = 2 WHERE session_id = ? AND provider = ?',
        'sess-epoch-stamp',
        'google'
      )

      await observer.flushSession(ns, 'sess-epoch-stamp', 'compaction', {
        provider: 'google',
        sourceCompactionEpoch: 1
      })

      // Mid-epoch 2 idle flush (no explicit sourceCompactionEpoch -> stamps current epoch 2)
      observerStore.appendEvents({
        sessionId: 'sess-epoch-stamp',
        provider: 'google',
        project: 'repo:epoch-app',
        cwd: '/mnt/Programming/epoch-app',
        events: [
          { type: 'user', text: `Mid-epoch 2 follow-up ${'c'.repeat(500)}`, timestampMs: now + 100 },
          { type: 'tool_call', name: 'run_command', input: { CommandLine: 'bun test' }, timestampMs: now + 105 },
          { type: 'tool_result', name: 'run_command', outputText: '10 pass', timestampMs: now + 108 },
          { type: 'assistant', text: `Mid-epoch 2 reply ${'d'.repeat(500)}`, timestampMs: now + 110 }
        ],
        nowMs: now + 110
      })
      await observer.flushSession(ns, 'sess-epoch-stamp', 'idle', { provider: 'google' })

      const adapters = createNamespaceAdapters({ namespace: ns, dbPool: pool, vectorCache, clock })
      const ids = pool
        .getDb(ns)
        .query<{ id: string }, []>('SELECT id FROM memories ORDER BY seq ASC')
        .all()
        .map(row => row.id)
      const all = (await Promise.all(ids.map(id => adapters.store.getById(id, { includeEmbedding: false }))))
        .filter((r): r is NonNullable<typeof r> => r !== null)
      const byWhat = new Map(all.map(r => [r.type === 'discovery' ? r.what : '', r]))
      const rec1 = byWhat.get('Epoch stamping discovery #1 with distinct wording')
      const rec2 = byWhat.get('Epoch stamping discovery #2 with distinct wording')
      expect(rec1?.sourceSessionId).toBe('sess-epoch-stamp')
      expect(rec1?.sourceCompactionEpoch).toBe(1)
      expect(rec2?.sourceSessionId).toBe('sess-epoch-stamp')
      expect(rec2?.sourceCompactionEpoch).toBe(2)
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('keeps already-rated injected memories visible for dedup on later chunks without re-rating, and strips legacy preambles', async () => {
    for (const legacy of LEGACY_CONTEXT_PREAMBLES) {
      expect(stripInjectedAndMachineText(`${legacy}\nActual user prompt`)).toBe('Actual user prompt')
    }
    expect(stripInjectedAndMachineText(`${SERVER_CONTEXT_PREAMBLE}\nActual user prompt`)).toBe('Actual user prompt')

    const root = makeTempDir()
    let now = 10_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    const ns = 'obs_dedup_already_rated'
    const adapters = createNamespaceAdapters({ namespace: ns, dbPool: pool, vectorCache, clock })
    await adapters.store.insert({
      id: 'mem-rated-1',
      type: 'warning',
      scope: 'environment',
      avoid: 'Overriding speed tier without explicit user request',
      reason: 'Old lab policy',
      useInstead: 'Inherit effective defaults',
      severity: 'caution',
      timestamp: now - 86_400_000,
      createdAt: now - 86_400_000,
      observedAt: now - 86_400_000
    })

    const extractionPrompts: string[] = []
    const toolNames: string[] = []
    const llm: LlmTransport = {
      async complete(request) {
        const userText = request.messages.map(m => (typeof m.content === 'string' ? m.content : '')).join('\n')
        const toolName = request.tools?.[0]?.name ?? 'unknown'
        toolNames.push(toolName)
        if (toolName === 'emit_records') {
          extractionPrompts.push(userText)
          return {
            toolUse: { name: 'emit_records', input: { records: [], helpfulMemoryIds: [] } },
            usage: { inputTokens: 20, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }
        return {
          toolUse: { name: toolName, input: {} },
          usage: { inputTokens: 10, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      defaultOpenRouterApiKey: 'sk-or-dedup-test',
      llm,
      clock
    })

    try {
      const observerStore = new SqliteSessionObserverStore({ namespace: ns, dbPool: pool, clock })
      observerStore.appendEvents({
        sessionId: 'sess-dedup-rated',
        provider: 'anthropic',
        project: 'repo:test-app',
        cwd: '/mnt/Programming/test-app',
        events: [
          { type: 'user', text: `First chunk prompt ${'a'.repeat(500)}`, timestampMs: now },
          { type: 'assistant', text: `First chunk reply ${'b'.repeat(500)}`, timestampMs: now + 10 }
        ],
        nowMs: now
      })
      pool.getDb(ns).run(
        'UPDATE active_sessions SET injected_memories_json = ? WHERE session_id = ? AND provider = ?',
        JSON.stringify([{ id: 'mem-rated-1', type: 'warning', snippet: 'Legacy speed-tier warning snippet', injectedAt: now }]),
        'sess-dedup-rated',
        'anthropic'
      )

      await observer.flushSession(ns, 'sess-dedup-rated', 'compaction', { provider: 'anthropic' })
      expect(extractionPrompts).toHaveLength(1)
      expect(extractionPrompts[0]).toContain('[mem-rated-1]')
      expect(extractionPrompts[0]).not.toContain('(already rated - dedup/change-detection only)')

      now += 60_000
      observerStore.appendEvents({
        sessionId: 'sess-dedup-rated',
        provider: 'anthropic',
        project: 'repo:test-app',
        cwd: '/mnt/Programming/test-app',
        events: [
          { type: 'user', text: `Second chunk prompt ${'c'.repeat(500)}`, timestampMs: now },
          { type: 'assistant', text: `Second chunk reply ${'d'.repeat(500)}`, timestampMs: now + 10 }
        ],
        nowMs: now
      })

      await observer.flushSession(ns, 'sess-dedup-rated', 'compaction', { provider: 'anthropic' })
      expect(extractionPrompts).toHaveLength(2)
      expect(extractionPrompts[1]).toContain('[mem-rated-1]')
      expect(extractionPrompts[1]).toContain('(already rated - dedup/change-detection only)')
      expect(toolNames).toEqual(['emit_records', 'emit_records'])
      expect(toolNames).not.toContain('emit_usefulness')
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('preserves already-rated healthy memories on refusal, keeps reinjected poisoned IDs excluded, and never excludes on retry timeout', async () => {
    const root = makeTempDir()
    let now = 11_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    const ns = 'obs_refusal_sticky'

    let failRetryWithTimeout = false
    const seenPrompts: string[] = []
    const llm: LlmTransport = {
      async complete(request) {
        const userText = request.messages.map(m => (typeof m.content === 'string' ? m.content : '')).join('\n')
        seenPrompts.push(userText)
        if (userText.includes('POISON_SNIPPET_MARKER')) {
          return {
            text: '',
            usage: { inputTokens: 10, outputTokens: 0, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'refusal'
          }
        }
        if (failRetryWithTimeout) {
          throw new Error('Request timed out')
        }
        return {
          toolUse: { name: 'emit_records', input: { records: [], helpfulMemoryIds: [] } },
          usage: { inputTokens: 20, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'tool_use'
        }
      }
    }

    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: makeEmbedder(),
      defaultOpenRouterApiKey: 'sk-or-refusal-sticky',
      llm,
      clock
    })

    try {
      const observerStore = new SqliteSessionObserverStore({ namespace: ns, dbPool: pool, clock })
      // Chunk 1: healthy memory gets rated cleanly
      observerStore.appendEvents({
        sessionId: 'sess-sticky',
        provider: 'anthropic',
        project: 'repo:test-app',
        cwd: '/mnt/Programming/test-app',
        events: [
          { type: 'user', text: `Chunk 1 healthy ${'a'.repeat(500)}`, timestampMs: now },
          { type: 'assistant', text: `Reply 1 ${'b'.repeat(500)}`, timestampMs: now + 10 }
        ],
        nowMs: now
      })
      pool.getDb(ns).run(
        'UPDATE active_sessions SET injected_memories_json = ? WHERE session_id = ? AND provider = ?',
        JSON.stringify([{ id: 'mem-healthy', type: 'discovery', snippet: 'HEALTHY_DEDUP_SNIPPET', injectedAt: now }]),
        'sess-sticky',
        'anthropic'
      )
      await observer.flushSession(ns, 'sess-sticky', 'compaction', { provider: 'anthropic' })
      expect(seenPrompts).toHaveLength(1)
      expect(seenPrompts[0]).toContain('HEALTHY_DEDUP_SNIPPET')

      // Chunk 2: new poisoned snippet triggers refusal, retry times out -> NOTHING should be excluded yet
      now += 10_000
      failRetryWithTimeout = true
      observerStore.appendEvents({
        sessionId: 'sess-sticky',
        provider: 'anthropic',
        events: [
          { type: 'user', text: `Chunk 2 timeout retry ${'c'.repeat(500)}`, timestampMs: now },
          { type: 'assistant', text: `Reply 2 ${'d'.repeat(500)}`, timestampMs: now + 10 }
        ],
        nowMs: now
      })
      pool.getDb(ns).run(
        'UPDATE active_sessions SET injected_memories_json = ? WHERE session_id = ? AND provider = ?',
        JSON.stringify([
          { id: 'mem-healthy', type: 'discovery', snippet: 'HEALTHY_DEDUP_SNIPPET', injectedAt: now - 10_000 },
          { id: 'mem-poison', type: 'warning', snippet: 'POISON_SNIPPET_MARKER', injectedAt: now }
        ]),
        'sess-sticky',
        'anthropic'
      )
      await observer.flushSession(ns, 'sess-sticky', 'compaction', { provider: 'anthropic' })
      const afterTimeout = observerStore.loadSession('sess-sticky', 'anthropic')
      expect(afterTimeout?.injectedMemories.some(m => m.refusalExcluded)).toBe(false)

      // Retry succeeds now -> only mem-poison is marked refusalExcluded; mem-healthy stays active!
      now += 10_000
      failRetryWithTimeout = false
      await observer.flushSession(ns, 'sess-sticky', 'compaction', { provider: 'anthropic' })
      const afterClean = observerStore.loadSession('sess-sticky', 'anthropic')
      expect(afterClean?.injectedMemories.find(m => m.id === 'mem-healthy')?.refusalExcluded).toBeUndefined()
      expect(afterClean?.injectedMemories.find(m => m.id === 'mem-poison')?.refusalExcluded).toBe(true)

      // Chunk 3: even if mem-poison is reinjected via commitInjectionTx, it stays excluded while mem-healthy remains in dedup prompt!
      now += 10_000
      const injRepo = createSqliteSessionInjectionRepo()
      injRepo.commitInjectionTx(pool.getDb(ns), {
        sessionId: 'sess-sticky',
        provider: 'anthropic',
        epoch: 1,
        anchorKey: 'a3',
        anchorKind: 'prompt',
        occurrenceIdx: 0,
        injectedText: '<prior-knowledge/>',
        memoryIds: ['mem-poison'],
        injectedMemories: [{ id: 'mem-poison', type: 'warning', snippet: 'POISON_SNIPPET_MARKER', injectedAt: now }],
        nowMs: now
      })
      observerStore.appendEvents({
        sessionId: 'sess-sticky',
        provider: 'anthropic',
        events: [
          { type: 'user', text: `Chunk 3 after reinject ${'e'.repeat(500)}`, timestampMs: now },
          { type: 'assistant', text: `Reply 3 ${'f'.repeat(500)}`, timestampMs: now + 10 }
        ],
        nowMs: now
      })
      const promptsBeforeChunk3 = seenPrompts.length
      await observer.flushSession(ns, 'sess-sticky', 'compaction', { provider: 'anthropic' })
      expect(seenPrompts).toHaveLength(promptsBeforeChunk3 + 1)
      expect(seenPrompts[promptsBeforeChunk3]).toContain('HEALTHY_DEDUP_SNIPPET')
      expect(seenPrompts[promptsBeforeChunk3]).not.toContain('POISON_SNIPPET_MARKER')
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })
})
