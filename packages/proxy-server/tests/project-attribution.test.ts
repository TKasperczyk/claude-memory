import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'bun:test'
import {
  MAX_EARLIER_SESSION_RECORDS,
  type CoreTranscriptEvent,
  type DiscoveryRecord,
  type EmbeddingClient,
  type ExtractionFlushReason,
  type LlmCompletionRequest,
  type LlmTransport
} from '@claude-memory/core'
import { loadProxyServerConfig } from '../src/config.js'
import { NamespaceDbPool } from '../src/db.js'
import { runPromptRetrieval } from '../src/retrieval-service.js'
import { createSidecarServer, type MemorySidecarServer } from '../src/server.js'
import {
  MAX_EXTRACTION_ALLOWED_PROJECTS,
  buildExtractionAllowedProjects,
  collectObservedProjects,
  collectToolInputRepoProjects,
  extractSessionDelta
} from '../src/session-extractor.js'
import { SqliteExtractionRunStore, SqliteSessionObserverStore, createNamespaceAdapters } from '../src/store-adapter.js'
import type { WireProvider } from '../src/wire-types.js'
import { VectorIndexCache } from '../src/vector-index.js'

const DIM = 1024
const SESSION_ID = 'sess-attr'
const SESSION_PROJECT = 'repo:claude-memory'
const SESSION_CWD = '/mnt/Programming/claude-memory'
const KIRA = 'repo:kira-runtime'
const HOME_CWD = '/home/luthriel'
const INTERNAL_SECRET = 'attr-test-secret'
const tempDirs: string[] = []
const runningServers: MemorySidecarServer[] = []
const usage = { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
const silentLogger = { info() {}, warn() {}, error() {} }

function vectorAt(similarity: number): number[] {
  const vec = new Array<number>(DIM).fill(0)
  vec[0] = similarity
  vec[1] = Math.sqrt(1 - similarity * similarity)
  return vec
}

const embedder: EmbeddingClient = {
  dimensions: DIM,
  async embed(texts) {
    return texts.map(() => new Float32Array(vectorAt(1)))
  }
}

function discovery(id: string, project: string, extra: Partial<DiscoveryRecord> = {}): DiscoveryRecord {
  return {
    id,
    type: 'discovery',
    what: `State sync restarts need a lock file cleanup (${id})`,
    where: 'state dir',
    evidence: 'observed',
    confidence: 'verified',
    scope: project ? 'project' : 'environment',
    project,
    timestamp: 1000,
    embedding: vectorAt(1),
    ...extra
  }
}

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cm-proxy-attr-test-'))
  tempDirs.push(dir)
  return dir
}

function setup(namespace: string) {
  const clock = { now: () => 1_800_000_000_000 }
  const pool = new NamespaceDbPool({ dataDir: makeTempDir(), clock })
  const vectorCache = new VectorIndexCache({ dim: DIM, clock })
  const adapters = createNamespaceAdapters({ namespace, dbPool: pool, vectorCache, embedder, clock })
  return { pool, vectorCache, adapters, clock }
}

async function seedRetrievalMemories(adapters: ReturnType<typeof setup>['adapters']): Promise<void> {
  adapters.settingsStore.saveSettings({ minSemanticSimilarity: 0.4, minScore: 0.2 })
  await adapters.store.insert(discovery('kira-fact', KIRA))
  await adapters.store.insert(discovery('other-fact', 'repo:other-app'))
  await adapters.store.insert(discovery('env-fact', '', { embedding: vectorAt(0.9) }))
}

afterEach(async () => {
  while (runningServers.length > 0) await runningServers.pop()!.stop()
  while (tempDirs.length > 0) fs.rmSync(tempDirs.pop()!, { recursive: true, force: true })
})

describe('extraction allowlist inputs', () => {
  it('collects repos from tool-call inputs only, including nested strings, never from tool results', () => {
    const events: CoreTranscriptEvent[] = [
      { type: 'user', text: 'compare /mnt/Programming/from-user-text with kira' },
      { type: 'tool_call', name: 'Bash', input: { command: 'ls\n/mnt/Programming/kira-runtime/state' } },
      { type: 'tool_call', name: 'MultiEdit', input: { edits: [{ file_path: '/home/luthriel/Programming/dots/zshrc' }] } },
      { type: 'tool_result', name: 'Bash', input: { command: 'ls /mnt/Programming' }, outputText: '/mnt/Programming/from-result-only' }
    ]
    expect(collectToolInputRepoProjects(events)).toEqual([KIRA, 'repo:dots'])
    expect(collectObservedProjects(SESSION_PROJECT, events)).toEqual([SESSION_PROJECT, KIRA, 'repo:dots'])
    expect(collectObservedProjects('', [])).toEqual([])
  })

  it('orders observed projects before known repos, deduped and capped', () => {
    expect(buildExtractionAllowedProjects(['repo:app', 'repo:tool'], ['repo:known', 'repo:tool']))
      .toEqual(['repo:app', 'repo:tool', 'repo:known'])
    expect(buildExtractionAllowedProjects([], ['repo:known'])).toEqual(['repo:known'])

    const known = Array.from({ length: 80 }, (_, i) => `repo:k${i}`)
    const capped = buildExtractionAllowedProjects(['repo:app', 'repo:tool'], known)
    expect(capped).toHaveLength(MAX_EXTRACTION_ALLOWED_PROJECTS)
    expect(capped.slice(0, 2)).toEqual(['repo:app', 'repo:tool'])
  })
})

describe('extractSessionDelta project attribution and cross-scope reconciliation', () => {
  /**
   * Runs one extraction in a `claude-memory` session whose single tool call runs `toolCommand`.
   * The LLM extracts an environment-scoped restatement of `kira-fact` plus an off-list record,
   * and write reconciliation answers NOOP against `kira-fact`.
   */
  async function extractWithToolCall(toolCommand: string) {
    const namespace = 'attr_extract'
    const { pool, vectorCache, adapters, clock } = setup(namespace)
    const requests: LlmCompletionRequest[] = []
    const llm: LlmTransport = {
      async complete(req) {
        requests.push(req)
        if (req.tools?.[0]?.name === 'emit_records') {
          return {
            toolUse: {
              name: 'emit_records',
              input: {
                records: [
                  {
                    type: 'discovery',
                    what: 'State sync restarts need a lock file cleanup',
                    where: 'state dir',
                    evidence: 'observed again',
                    confidence: 'verified',
                    scope: 'environment',
                    sourceExcerpt: 'lock file'
                  },
                  {
                    type: 'discovery',
                    what: 'Invented repo fact',
                    where: 'nowhere',
                    evidence: 'none',
                    confidence: 'verified',
                    scope: 'project',
                    project: 'invented-repo',
                    sourceExcerpt: 'invented'
                  }
                ]
              }
            },
            usage
          }
        }
        return { toolUse: { name: 'emit_reconciliation_decision', input: { action: 'NOOP', targetIndex: 0, reason: 'same fact' } }, usage }
      }
    }

    try {
      adapters.settingsStore.saveSettings({ extractionMinTokens: 0 })
      await adapters.store.insert(discovery('kira-fact', KIRA))
      await adapters.store.insert(discovery('known-fact', 'repo:known-only', { embedding: vectorAt(0.1) }))

      new SqliteSessionObserverStore({ namespace, dbPool: pool, clock }).appendEvents({
        sessionId: SESSION_ID,
        provider: 'anthropic',
        cwd: SESSION_CWD,
        events: [
          { type: 'user', text: 'Why does state sync need a lock file cleanup again?' },
          { type: 'tool_call', name: 'Bash', input: { command: toolCommand } },
          { type: 'tool_result', name: 'Bash', outputText: 'see /mnt/Programming/from-result-only/notes' },
          { type: 'assistant', text: 'The lock file must be removed before restarting state sync.' }
        ]
      })

      const outcome = await extractSessionDelta({
        namespace,
        sessionId: SESSION_ID,
        reason: 'idle',
        dbPool: pool,
        vectorCache,
        embedder,
        llm,
        clock,
        ids: { nextId: () => crypto.randomUUID() },
        isAborted: () => false,
        logger: silentLogger
      })
      expect(outcome.ok).toBe(true)

      const reconcileRequests = requests.filter(r => r.tools?.[0]?.name === 'emit_reconciliation_decision')
      expect(reconcileRequests).toHaveLength(1)
      return {
        extractionPrompt: requests[0].messages[0].content,
        reconcilePrompt: reconcileRequests[0].messages[0].content,
        kiraFact: await adapters.store.getById('kira-fact')
      }
    } finally {
      pool.closeAll()
    }
  }

  it('does not widen a repo memory re-observed by a session whose tool calls touched that repo', async () => {
    const { extractionPrompt, reconcilePrompt, kiraFact } = await extractWithToolCall('cd /mnt/Programming/kira-runtime && ls state')
    expect(extractionPrompt).toContain(`- allowed_projects: ${SESSION_PROJECT}, ${KIRA}, repo:known-only`)
    expect(extractionPrompt).toContain(`- observed_projects: ${SESSION_PROJECT}, ${KIRA}\n- known_projects: repo:known-only`)
    expect(extractionPrompt).not.toContain('repo:from-result-only')
    expect(reconcilePrompt).toContain(`"observedIn":"${SESSION_PROJECT}, ${KIRA}"`)
    expect(kiraFact?.scope).toBe('project')
    expect(kiraFact?.project).toBe(KIRA)
  })

  it('widens a repo memory re-observed by a session that never touched that repo', async () => {
    const { extractionPrompt, reconcilePrompt, kiraFact } = await extractWithToolCall('ls /mnt/Programming/claude-memory/state')
    expect(extractionPrompt).toContain(`- allowed_projects: ${SESSION_PROJECT}, ${KIRA}, repo:known-only`)
    expect(extractionPrompt).toContain(`- observed_projects: ${SESSION_PROJECT}\n- known_projects: ${KIRA}, repo:known-only`)
    expect(reconcilePrompt).toContain(`"observedIn":"${SESSION_PROJECT}"`)
    expect(kiraFact?.scope).toBe('environment')
    expect(kiraFact?.project).toBe('')
  })
})

describe('same-session extraction continuity', () => {
  async function seedIncrementalSession(namespace: string) {
    const { pool, vectorCache, adapters, clock } = setup(namespace)
    const provider = 'anthropic' as const
    const observer = new SqliteSessionObserverStore({ namespace, dbPool: pool, clock })
    const append = (events: CoreTranscriptEvent[]) =>
      observer.appendEvents({ sessionId: SESSION_ID, provider, cwd: SESSION_CWD, events })
    const prior = discovery('earlier-claim', SESSION_PROJECT, { sourceSessionId: SESSION_ID })
    await adapters.store.insert(prior)
    new SqliteExtractionRunStore({ namespace, dbPool: pool, clock }).saveRun({
      runId: 'earlier-run',
      sessionId: SESSION_ID,
      timestamp: clock.now(),
      transcriptPath: '',
      recordCount: 1,
      parseErrorCount: 0,
      duration: 1,
      extractedRecordIds: [prior.id]
    }, { provider })
    append([{ type: 'user', text: 'The previous extraction already analysed the lock.' }])
    observer.advanceExtractedEventIdx(SESSION_ID, 1, provider, { overlapTurns: 0 })
    adapters.settingsStore.saveSettings({ extractionMinTokens: 100 })
    const extract = (llm: LlmTransport) => extractSessionDelta({
      namespace, sessionId: SESSION_ID, provider, reason: 'idle', dbPool: pool,
      vectorCache, embedder, llm, clock, ids: { nextId: () => crypto.randomUUID() },
      isAborted: () => false, logger: silentLogger
    })
    return { pool, adapters, clock, observer, prior, provider, append, extract }
  }

  for (const { text, assistantText, toolCall, expectedCalls } of [
    { text: 'Okay, thanks!', assistantText: 'OK.', toolCall: false, expectedCalls: 0 },
    { text: 'Thanks!', assistantText: 'Correction: the state lock is actually owned by kira-runtime, not the sidecar.', toolCall: false, expectedCalls: 1 },
    { text: 'No.', assistantText: undefined, toolCall: false, expectedCalls: 1 },
    { text: 'Stop.', assistantText: undefined, toolCall: false, expectedCalls: 1 },
    { text: 'Got it.', assistantText: undefined, toolCall: true, expectedCalls: 1 }
  ]) {
    it(`handles short "${text}" continuations (assistant=${Boolean(assistantText)}, toolCall=${toolCall})`, async () => {
      const { pool, append, extract } = await seedIncrementalSession('ack_continuity')
      try {
        append([
          ...(assistantText ? [{ type: 'assistant' as const, text: assistantText }] : []),
          { type: 'user', text },
          ...(toolCall ? [{ type: 'tool_call' as const, name: 'Read' }] : [])
        ])
        const requests: LlmCompletionRequest[] = []
        await extract({
          async complete(req) {
            requests.push(req)
            return { toolUse: { name: 'emit_records', input: { records: [] } }, usage }
          }
        })
        expect(requests).toHaveLength(expectedCalls)
      } finally {
        pool.closeAll()
      }
    })
  }

  it('preserves same-session cross-repo supersession provenance when an earlier record was reinjected', async () => {
    const namespace = 'reinjected_cross_repo'
    const { pool, adapters, clock, prior, provider, append, extract } = await seedIncrementalSession(namespace)
    const correctionWhat = 'Verified: the runtime lock belongs to kira-runtime.'
    try {
      pool.getDb(namespace).run(
        'UPDATE active_sessions SET injected_memories_json = ? WHERE session_id = ? AND provider = ?',
        JSON.stringify([{ id: prior.id, type: prior.type, snippet: prior.what, injectedAt: clock.now() }]),
        SESSION_ID,
        provider
      )
      append([
        { type: 'tool_call', name: 'Read', input: { file_path: '/mnt/Programming/kira-runtime/src/worker.ts' } },
        { type: 'assistant', text: correctionWhat }
      ])
      const requests: LlmCompletionRequest[] = []
      expect(await extract({
        async complete(req) {
          requests.push(req)
          return {
            toolUse: {
              name: 'emit_records',
              input: {
                records: [{
                  type: 'discovery',
                  scope: 'project',
                  project: KIRA,
                  what: correctionWhat,
                  where: '/mnt/Programming/kira-runtime/src/worker.ts',
                  evidence: 'Observed lock ownership in worker.ts',
                  confidence: 'verified',
                  sourceExcerpt: correctionWhat,
                  supersedes: prior.id
                }]
              }
            },
            usage
          }
        }
      })).toMatchObject({ ok: true })
      expect(requests).toHaveLength(1)
      expect(requests[0].messages[0].content.split(`[${prior.id}]`)).toHaveLength(2)
      expect(await adapters.store.getById(prior.id)).toMatchObject({ deprecated: true })
    } finally {
      pool.closeAll()
    }
  })

  for (const includeInjected of [false, true]) {
    it(`removes earlier candidates on refusal retry with injected memories=${includeInjected}`, async () => {
      const namespace = 'refusal_continuity'
      const { pool, adapters, clock, observer, prior, provider, append, extract } = await seedIncrementalSession(namespace)
      const injected = discovery('injected-prior', SESSION_PROJECT)
      const correctionWhat = 'The lock cleared after the Kira worker restarted.'
      try {
        append([
          { type: 'user', text: correctionWhat },
          { type: 'tool_call', name: 'Read', input: { file_path: '/mnt/Programming/kira-runtime/src/worker.ts' } }
        ])
        if (includeInjected) {
          await adapters.store.insert(injected)
          pool.getDb(namespace).run(
            'UPDATE active_sessions SET injected_memories_json = ? WHERE session_id = ? AND provider = ?',
            JSON.stringify([{ id: injected.id, type: injected.type, snippet: injected.what, injectedAt: clock.now() }]),
            SESSION_ID,
            provider
          )
        }
        const requests: LlmCompletionRequest[] = []
        expect(await extract({
          async complete(req) {
            requests.push(req)
            if (requests.length === 1) return { stopReason: 'refusal', usage }
            return { toolUse: { name: 'emit_records', input: { records: [
              {
                type: 'discovery', what: correctionWhat, where: 'runtime lock', scope: 'project', project: KIRA,
                confidence: 'verified', evidence: correctionWhat, sourceExcerpt: correctionWhat, supersedes: prior.id
              }
            ] } }, usage }
          }
        })).toMatchObject({ ok: true })
        expect(requests).toHaveLength(2)
        const [first, retry] = requests.map(req => req.messages[0].content)
        expect(first).toContain(`[${prior.id}]`)
        if (includeInjected) expect(first).toContain(`[${injected.id}]`)
        expect(retry).not.toContain(`[${prior.id}]`)
        expect(retry).not.toContain(`[${injected.id}]`)
        expect(await adapters.store.getById(prior.id)).toMatchObject({ deprecated: false })
        const [correction] = await adapters.store.listEarlierSessionRecords(SESSION_ID, provider, 1)
        expect(correction).toMatchObject({ what: correctionWhat })
        expect(correction.supersedes).toBeUndefined()
        const session = observer.loadSession(SESSION_ID, provider)
        expect(session?.ratedMemoryCount).toBe(0)
        expect(session?.injectedMemories.some(memory => memory.refusalExcluded)).toBe(false)
      } finally {
        pool.closeAll()
      }
    })
  }

  it('uses the bounded creation history to correct a record across repos after idle pruning', async () => {
    const namespace = 'attr_continuity'
    const { pool, vectorCache, adapters, clock } = setup(namespace)
    const observer = new SqliteSessionObserverStore({ namespace, dbPool: pool, clock })
    const runs = new SqliteExtractionRunStore({ namespace, dbPool: pool, clock })
    const provider = 'anthropic'
    const correction = 'Verified: the runtime lock was held by a stale Kira worker.'
    const correctionFile = '/mnt/Programming/kira-runtime/src/worker.ts'
    const earlierWhat = 'The state sync lock appears to be held by the local memory sidecar.'
    const earlierId = crypto.randomUUID()
    const newerId = crypto.randomUUID()
    const record = {
      type: 'discovery',
      scope: 'project',
      what: earlierWhat,
      evidence: 'The PID file contained a stale value.',
      confidence: 'inferred',
      where: 'sync state',
      sourceExcerpt: earlierWhat
    }
    const requests: LlmCompletionRequest[] = []
    const llm: LlmTransport = {
      async complete(req) {
        requests.push(req)
        const emitted = requests.length === 1 ? record : {
          ...record,
          what: correction,
          evidence: 'The lock was released after the Kira worker stopped.',
          confidence: 'verified',
          where: correctionFile,
          sourceExcerpt: correction,
          supersedes: earlierId
        }
        return {
          toolUse: { name: 'emit_records', input: { records: [emitted], helpfulMemoryIds: [earlierId] } },
          usage
        }
      }
    }
    const outputIds = [crypto.randomUUID(), earlierId, crypto.randomUUID(), newerId]
    const append = (events: CoreTranscriptEvent[]) =>
      observer.appendEvents({ sessionId: SESSION_ID, provider, cwd: SESSION_CWD, events })
    const extract = (reason: ExtractionFlushReason = 'idle') => extractSessionDelta({
      namespace,
      sessionId: SESSION_ID,
      provider,
      reason,
      dbPool: pool,
      vectorCache,
      embedder,
      llm,
      clock,
      ids: { nextId: () => outputIds.shift()! },
      isAborted: () => false,
      logger: silentLogger
    })

    try {
      adapters.settingsStore.saveSettings({ extractionMinTokens: 100 })
      append([{ type: 'user', text: 'Can you check sync?' }])
      expect(await extract()).toMatchObject({ skipped: true })
      expect(requests).toHaveLength(0)
      append([{ type: 'assistant', text: (earlierWhat + ' Reviewing the sync logs and lock state. ').repeat(5) }])
      expect(await extract()).toMatchObject({ ok: true })
      expect((await adapters.store.getById(earlierId))?.project).toBe(SESSION_PROJECT)
      expect(observer.pruneIdleSessionRetainingWatermark(SESSION_ID, clock.now(), provider)).toBe(true)
      expect(observer.loadSession(SESSION_ID, provider)).toBeNull()

      const historicalIds = Array.from({ length: MAX_EARLIER_SESSION_RECORDS }, (_, i) => `historical-${i}`)
      const deprecatedId = 'deprecated-record'
      const foreignProviderId = 'other-provider-record'
      const updatedOnlyId = 'updated-only-record'
      const otherSessionId = 'elsewhere-record'
      for (const id of [...historicalIds, deprecatedId, foreignProviderId, updatedOnlyId, otherSessionId]) {
        await adapters.store.insert(discovery(id, SESSION_PROJECT, {
          sourceSessionId: id === otherSessionId ? 'elsewhere' : SESSION_ID,
          deprecated: id === deprecatedId
        }))
      }
      const saveRun = (runProvider: WireProvider, extractedRecordIds: string[], updatedRecordIds: string[] = []) => {
        runs.saveRun({
          runId: crypto.randomUUID(),
          sessionId: SESSION_ID,
          timestamp: clock.now() - 1,
          transcriptPath: '',
          recordCount: extractedRecordIds.length + updatedRecordIds.length,
          parseErrorCount: 0,
          duration: 1,
          extractedRecordIds,
          updatedRecordIds
        }, { provider: runProvider })
      }
      saveRun(provider, [...historicalIds, deprecatedId, otherSessionId], [updatedOnlyId])
      saveRun('openai', [foreignProviderId])

      append([
        { type: 'tool_call', name: 'Read', input: { file_path: correctionFile } },
        { type: 'assistant', text: correction }
      ])
      expect(await extract('marathon')).toMatchObject({ skipped: true })
      expect(requests).toHaveLength(1)
      expect(await extract()).toMatchObject({ ok: true })
      expect(requests.map(req => req.tools?.[0]?.name)).toEqual(['emit_records', 'emit_records'])
      const prompt = requests[1].messages[0].content
      expect(prompt).toContain('Earlier extractions from this same session')
      expect(prompt).toContain(`[${earlierId}]`)
      expect(prompt).toContain(`[${historicalIds.at(-1)}]`)
      for (const excluded of [historicalIds[0], deprecatedId, foreignProviderId, updatedOnlyId, otherSessionId]) {
        expect(prompt).not.toContain(`[${excluded}]`)
      }
      expect(prompt).not.toContain('Prior knowledge (memories injected during this session)')
      expect(await adapters.store.getById(earlierId)).toMatchObject({ deprecated: true, supersedingRecordId: newerId, usageCount: 0 })
      expect(await adapters.store.getById(newerId)).toMatchObject({ project: KIRA, supersedes: earlierId })
      expect(observer.loadSession(SESSION_ID, provider)?.ratedMemoryIds).toEqual([])
    } finally {
      pool.closeAll()
    }
  })
})

describe('runPromptRetrieval catch-all repo scoping', () => {
  /** Mirrors prepare-handler: a `~` cwd resolves to no project and an explicit `onlySharedScopes: true`. */
  async function retrieveFromHome(prompt: string) {
    const namespace = 'attr_retrieval'
    const { pool, vectorCache, adapters, clock } = setup(namespace)
    try {
      await seedRetrievalMemories(adapters)
      return await runPromptRetrieval({
        namespace,
        dbPool: pool,
        vectorCache,
        baseEmbedder: embedder,
        sessionId: 'sess-home',
        prompt,
        turns: [],
        cwd: HOME_CWD,
        project: undefined,
        onlySharedScopes: true,
        clock
      })
    } finally {
      pool.closeAll()
    }
  }

  it('scopes a catch-all prompt that names a known repo to that repo plus shared scopes', async () => {
    const res = await retrieveFromHome('How do I restart kira-runtime state sync after the lock file error?')
    expect(res.status).toBe('injected')
    expect(res.injectedIds).toContain('kira-fact')
    expect(res.injectedIds).not.toContain('other-fact')
    expect(res.telemetry?.project).toBe(KIRA)
  })

  it('links additional mentioned repos as linked workspaces', async () => {
    const res = await retrieveFromHome('Compare kira-runtime and /mnt/Programming/other-app/src state sync lock file handling')
    expect(res.injectedIds).toContain('kira-fact')
    expect(res.injectedIds).toContain('other-fact')
  })

  it('keeps a catch-all prompt without known repo mentions on shared scopes only', async () => {
    for (const prompt of [
      'How do I restart the state sync after the lock file error?',
      'Check /mnt/Programming/CLAUDE.md and /mnt/Programming/unknown-repo/x for the state sync lock file error'
    ]) {
      const res = await retrieveFromHome(prompt)
      expect(res.injectedIds).toEqual(['env-fact'])
    }
  })

  it('reaches repo memories through the real /v1/memory/prepare route for a ~ session', async () => {
    const namespace = 'attr_prepare'
    const server = createSidecarServer(loadProxyServerConfig({
      MEMORY_DATA_DIR: makeTempDir(),
      MEMORY_INTERNAL_SECRET: INTERNAL_SECRET,
      OPENROUTER_API_KEY: 'sk-or-attr'
    }), {
      llm: {
        async complete(req) {
          const text = req.messages.map(m => m.content).join('\n')
          const indices = [...text.matchAll(/^\[(\d+)\]/gm)].map(m => Number(m[1]))
          return {
            toolUse: {
              name: req.tools?.[0]?.name ?? 'emit_reranked_memories',
              input: { selectedIndices: indices }
            },
            usage: { inputTokens: 80, outputTokens: 15, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }
      },
      fetchFn: async () => Response.json({ data: [{ index: 0, embedding: vectorAt(1) }] })
    })
    runningServers.push(server)
    await seedRetrievalMemories(createNamespaceAdapters({
      namespace,
      dbPool: server.dbPool,
      vectorCache: server.vectorCache,
      embedder
    }))

    const prepare = (text: string) => server.handleRequest(new Request('http://localhost/v1/memory/prepare', {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'X-Memory-Internal-Secret': INTERNAL_SECRET,
        'X-Memory-Namespace': namespace,
        'X-Memory-Wire-Format': 'raw',
        'X-Memory-Provider': 'anthropic',
        'X-Memory-Path': '/v1/messages',
        'X-Memory-Session-Id': `sess-${text.length}`,
        'X-Memory-Headers': JSON.stringify({ 'x-app': 'cli', 'user-agent': 'claude-cli/2.1.330' })
      },
      body: JSON.stringify({
        model: 'claude-sonnet-4-5',
        stream: true,
        tools: [{ name: 'Bash', input_schema: { type: 'object' } }],
        system: [{ type: 'text', text: `<env>\nPrimary working directory: ${HOME_CWD}\n</env>` }],
        messages: [{ role: 'user', content: [{ type: 'text', text }] }]
      })
    }))
    const injectedIds = (res: Response) => JSON.parse(res.headers.get('x-memory-injected-ids') ?? '[]') as string[]

    const mentioned = await prepare('How do I restart kira-runtime state sync after the lock file error?')
    expect(mentioned.status).toBe(200)
    expect(injectedIds(mentioned)).toContain('kira-fact')
    expect(injectedIds(mentioned)).not.toContain('other-fact')

    const unmentioned = await prepare('How do I restart the state sync after the lock file error?')
    expect(injectedIds(unmentioned)).toEqual(['env-fact'])
  })
})
