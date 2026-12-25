import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'bun:test'
import { MAX_RERANK_TURN_CHARS } from '@claude-memory/core'
import type {
  DiscoveryRecord,
  EmbeddingClient,
  LlmCompletionRequest,
  LlmTransport
} from '@claude-memory/core'
import { NamespaceDbPool } from '../src/db.js'
import {
  SERVER_CONTEXT_PREAMBLE,
  buildRetrievalCoreDeps,
  capSettingsForDeadline,
  createScopedEmbedder,
  recordCommittedRetrievalEvents,
  runPromptRetrieval
} from '../src/retrieval-service.js'
import {
  SqliteRerankCaptureStore,
  SqliteRetrievalTelemetryStore,
  createNamespaceAdapters
} from '../src/store-adapter.js'
import { VectorIndexCache } from '../src/vector-index.js'

const DIM = 1024
const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cm-proxy-retrieval-test-'))
  tempDirs.push(dir)
  return dir
}

function unitBasis(index: number, secondary?: number, weight = 0.25): number[] {
  const vec = new Array<number>(DIM).fill(0)
  vec[index % DIM] = 1
  if (secondary !== undefined) vec[secondary % DIM] += weight
  let norm = 0
  for (let i = 0; i < DIM; i += 1) norm += vec[i] * vec[i]
  norm = Math.sqrt(norm)
  return vec.map(v => v / norm)
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

describe('retrieval-service.ts — Stage-0/1/2 retrieval & telemetry', () => {
  it('short-circuits autoInject: false, empty prompts, and Stage-0 trivial prompts with 0 embedder/LLM calls', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    let embedCalls = 0
    let llmCalls = 0

    const baseEmbedder: EmbeddingClient = {
      dimensions: DIM,
      async embed() {
        embedCalls += 1
        return []
      }
    }
    const llm: LlmTransport = {
      async complete() {
        llmCalls += 1
        return { usage: { inputTokens: 0, outputTokens: 0, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 } }
      }
    }

    try {
      const telStore = new SqliteRetrievalTelemetryStore({ namespace: 'ret_stage0_ns', dbPool: pool })

      // Empty & trivial prompts
      const emptyRes = await runPromptRetrieval({
        namespace: 'ret_stage0_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder,
        llm,
        sessionId: 's-1',
        prompt: '   ',
        turns: []
      })
      expect(emptyRes.status).toBe('empty_prompt')
      expect(emptyRes.context).toBe('')

      for (const trivial of ['thanks!', '/help', '[Image #1]']) {
        const res = await runPromptRetrieval({
          namespace: 'ret_stage0_ns',
          dbPool: pool,
          vectorCache,
          baseEmbedder,
          llm,
          sessionId: 's-1',
          prompt: trivial,
          turns: []
        })
        expect(res.status).toBe('trivial_prompt')
        expect(res.context).toBe('')
      }

      expect(embedCalls).toBe(0)
      expect(llmCalls).toBe(0)
      expect(telStore.listRecent(10).map(r => r.status)).toEqual([
        'trivial_prompt',
        'trivial_prompt',
        'trivial_prompt',
        'empty_prompt'
      ])

      // autoInject: false
      const adapters = createNamespaceAdapters({
        namespace: 'ret_stage0_ns',
        dbPool: pool,
        vectorCache
      })
      adapters.settingsStore.saveSettings({ autoInject: false })

      const disabledRes = await runPromptRetrieval({
        namespace: 'ret_stage0_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder,
        llm,
        sessionId: 's-1',
        prompt: 'How do we configure SQLite WAL mode?',
        turns: []
      })
      expect(disabledRes.status).toBe('disabled')
      expect(disabledRes.settings?.autoInject).toBe(false)
      expect(embedCalls).toBe(0)
      expect(llmCalls).toBe(0)
    } finally {
      pool.closeAll()
    }
  })

  it('passes per-request openRouterApiKey, turns, 1h cache, portable labels, SERVER_CONTEXT_PREAMBLE, and stays pure until post-commit writeback', async () => {
    const root = makeTempDir()
    let now = 5_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    const capturedEmbedKeys: Array<string | undefined> = []
    const capturedLlmRequests: LlmCompletionRequest[] = []

    const baseEmbedder: EmbeddingClient = {
      dimensions: DIM,
      async embed(texts, options) {
        capturedEmbedKeys.push(options?.apiKey)
        return texts.map(() => new Float32Array(unitBasis(7)))
      }
    }

    const llm: LlmTransport = {
      async complete(request) {
        capturedLlmRequests.push(request)
        return {
          toolUse: {
            name: 'emit_reranked_memories',
            input: { selectedIndices: [0] }
          },
          usage: {
            inputTokens: 100,
            outputTokens: 20,
            cacheCreationInputTokens: 50,
            cacheReadInputTokens: 0
          },
          stopReason: 'tool_use'
        }
      }
    }

    try {
      const adapters = createNamespaceAdapters({
        namespace: 'ret_main_ns',
        dbPool: pool,
        vectorCache,
        clock
      })
      adapters.settingsStore.saveSettings({
        minSemanticSimilarity: 0.4,
        minScore: 0.2
      })

      const rec1: DiscoveryRecord = {
        id: '11111111-1111-4111-8111-111111111111',
        type: 'discovery',
        what: 'SQLite WAL mode uses PRAGMA busy_timeout=5000 for concurrent access',
        where: 'packages/proxy-server/src/db.ts',
        evidence: 'Verified in db.ts',
        confidence: 'verified',
        scope: 'project',
        project: 'git:github.com/acme/proxy-app',
        timestamp: now - 3600_000,
        embedding: unitBasis(7)
      }
      const rec2: DiscoveryRecord = {
        id: '22222222-2222-4222-8222-222222222222',
        type: 'discovery',
        what: 'Deprecated WAL memory should never be injected',
        where: 'old.ts',
        evidence: 'old',
        confidence: 'verified',
        scope: 'project',
        project: 'git:github.com/acme/proxy-app',
        timestamp: now - 3600_000,
        deprecated: true,
        embedding: unitBasis(7)
      }

      await adapters.store.insert(rec1)
      await adapters.store.insert(rec2)

      // Turn 1: prompt starts with /skip-extraction (must NOT be skipped!)
      const res1 = await runPromptRetrieval({
        namespace: 'ret_main_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder,
        openRouterApiKey: 'sk-or-user-turn1',
        llm,
        sessionId: 'sess-ret-1',
        prompt: '/skip-extraction how does SQLite WAL mode work?',
        turns: [{ user: 'Earlier we checked db.ts', assistant: 'Yes, WAL is enabled.' }],
        cwd: '/Users/alice/dev/proxy-app',
        project: 'git:github.com/acme/proxy-app',
        clock
      })

      expect(res1.status).toBe('injected')
      expect(res1.injectedIds).toEqual([rec1.id])
      expect(res1.settings?.autoInject).toBe(true)
      expect(res1.suppressionWritebackVersion).toBe(0)
      expect(res1.context).toContain(SERVER_CONTEXT_PREAMBLE)
      expect(res1.context).toContain('call search_memories')
      expect(res1.context).not.toContain('mcp__claude-memory__search_memories')
      expect(res1.context).toContain('[acme/proxy-app | 1h ago]')
      expect(res1.context).not.toContain('Deprecated WAL memory')

      // Scoped embedder received per-request OpenRouter key
      expect(capturedEmbedKeys).toEqual(['sk-or-user-turn1'])

      // Stage-2 Haiku prompt received turns & 1h cache control
      expect(capturedLlmRequests).toHaveLength(1)
      expect(capturedLlmRequests[0].messages[0].content).toContain('Earlier we checked db.ts')
      const systemBlocks = capturedLlmRequests[0].system as Array<{ cacheControl?: { ttl?: string } }>
      expect(systemBlocks[0]?.cacheControl).toEqual({ type: 'ephemeral', ttl: '1h' })

      // Pure compute/read: NO suppression or retrieval_events written before commit!
      expect(adapters.sessionStore.load('sess-ret-1')).toBeNull()
      expect(adapters.retrievalEvents.listEvents(1)).toHaveLength(0)

      // Post-commit persistence (as server.ts performs after commitInjection succeeds)
      adapters.sessionStore.updateRetrievalState('sess-ret-1', {
        recentlyInjectedIds: res1.injectedIds
      })
      recordCommittedRetrievalEvents({
        namespace: 'ret_main_ns',
        dbPool: pool,
        vectorCache,
        records: res1.injectedRecords,
        clock
      })

      const loadedSession = adapters.sessionStore.load('sess-ret-1')
      expect(loadedSession?.recentlyInjectedIds).toEqual([rec1.id])
      expect(loadedSession?.retrievalStateVersion).toBe(1)

      const events = adapters.retrievalEvents.listEvents(1)
      expect(events).toHaveLength(1)
      expect(events[0].id).toBe(rec1.id)
      expect(events[0].coInjectedIds).toEqual([rec1.id])
      expect(typeof events[0].groupId).toBe('string')

      const telRows = new SqliteRetrievalTelemetryStore({
        namespace: 'ret_main_ns',
        dbPool: pool
      }).listRecent(5)
      expect(telRows).toHaveLength(1)
      expect(telRows[0].status).toBe('injected')
      expect(telRows[0].injectedCount).toBe(1)

      // Turn 2: same session suppresses rec1 on hard suppression
      now += 1000
      const res2 = await runPromptRetrieval({
        namespace: 'ret_main_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder,
        openRouterApiKey: 'sk-or-user-turn2',
        llm,
        sessionId: 'sess-ret-1',
        prompt: 'Explain SQLite WAL mode again please',
        turns: [],
        cwd: '/Users/alice/dev/proxy-app',
        project: 'git:github.com/acme/proxy-app',
        clock
      })

      expect(res2.status).toBe('no_matches')
      expect(res2.injectedIds).toEqual([])
      expect(capturedEmbedKeys).toEqual(['sk-or-user-turn1', 'sk-or-user-turn2'])
    } finally {
      pool.closeAll()
    }
  })

  it('falls back to BM25 on embedder 503 and MMR on Stage-2 LLM error, honors signal abort, caps timeoutBudgetMs, and ignores git URLs in prompts', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    // Verify createScopedEmbedder key precedence
    const seenKeys: Array<string | undefined> = []
    const scoped = createScopedEmbedder(
      {
        dimensions: DIM,
        async embed(_texts, opts) {
          seenKeys.push(opts?.apiKey)
          return []
        }
      },
      'bound-key'
    )
    await scoped.embed(['a'])
    await scoped.embed(['b'], { apiKey: 'override-key' })
    expect(seenKeys).toEqual(['bound-key', 'override-key'])

    try {
      const adapters = createNamespaceAdapters({
        namespace: 'ret_fallback_ns',
        dbPool: pool,
        vectorCache
      })
      adapters.settingsStore.saveSettings({
        minScore: 0.1
      })

      await adapters.store.insert({
        id: 'fb-rec-1',
        type: 'discovery',
        what: 'Kubernetes Ingress NGINX annotations control proxy_read_timeout',
        where: 'k8s/ingress.yaml',
        evidence: 'ops guide',
        confidence: 'verified',
        scope: 'project',
        project: 'repo:infra',
        timestamp: 1000,
        embedding: unitBasis(33)
      })

      const failingEmbedder: EmbeddingClient = {
        dimensions: DIM,
        async embed() {
          throw new Error('OpenRouter embedding API returned HTTP 503')
        }
      }
      const failingLlm: LlmTransport = {
        async complete() {
          throw new Error('Anthropic proxy HTTP 500')
        }
      }

      // Fail-closed: when embedder throws 503 and there are no exact error/command signals,
      // broad-BM25-only matches must NOT be sent to reranker or injected (abstain cleanly).
      const res = await runPromptRetrieval({
        namespace: 'ret_fallback_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: failingEmbedder,
        llm: failingLlm,
        sessionId: 'sess-fb-1',
        prompt: 'Clone https://github.com/other/repo.git and check what controls proxy_read_timeout in Kubernetes Ingress NGINX?',
        turns: [],
        cwd: '/srv/infra'
      })

      expect(res.status).toBe('no_matches')
      expect(res.injectedIds).toEqual([])
      expect(res.telemetry?.rerankerAbstained).toBe(true)
      expect(res.telemetry?.abstainReason).toBe('embedding_unavailable')

      // Fail-closed in unreranked fallback too: when BOTH embeddings fail and Haiku cannot
      // judge, never inject unverified FTS OR signal-BM25 matches.
      const signalRes = await runPromptRetrieval({
        namespace: 'ret_fallback_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: failingEmbedder,
        llm: failingLlm,
        sessionId: 'sess-fb-signal',
        prompt: 'Error: proxy_read_timeout failed in Kubernetes Ingress NGINX',
        turns: [],
        cwd: '/srv/infra'
      })
      expect(signalRes.status).toBe('no_matches')
      expect(signalRes.injectedIds).toEqual([])
      expect(signalRes.telemetry?.rerankerFallback).toBe(false)
      expect(signalRes.telemetry?.rerankerAbstained).toBe(true)
      expect(signalRes.telemetry?.abstainReason).toBe('embedding_unavailable')

      // When Haiku IS available during an embedding outage, a valid Haiku selection on
      // exact signal-BM25 hits is still honored.
      const rerankedSignalRes = await runPromptRetrieval({
        namespace: 'ret_fallback_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: failingEmbedder,
        llm: {
          async complete() {
            return {
              toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [0] } },
              usage: { inputTokens: 80, outputTokens: 15, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
              stopReason: 'tool_use'
            }
          }
        },
        sessionId: 'sess-fb-signal-reranked',
        prompt: 'Error: proxy_read_timeout failed in Kubernetes Ingress NGINX',
        turns: [],
        cwd: '/srv/infra'
      })
      expect(rerankedSignalRes.status).toBe('injected')
      expect(rerankedSignalRes.injectedIds).toEqual(['fb-rec-1'])
      expect(rerankedSignalRes.telemetry?.rerankerCalled).toBe(true)
      expect(rerankedSignalRes.telemetry?.rerankerFallback).toBe(false)

      // When embeddings SUCCEED and only the reranker is unavailable, fail closed instead of
      // injecting un-reranked Stage-1 hits.
      const orthogonalEmbedder: EmbeddingClient = {
        dimensions: DIM,
        async embed(texts) {
          return texts.map(() => new Float32Array(unitBasis(99)))
        }
      }
      const healthyEmbedRerankFailRes = await runPromptRetrieval({
        namespace: 'ret_fallback_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: orthogonalEmbedder,
        llm: failingLlm,
        sessionId: 'sess-fb-healthy-embed',
        prompt: 'Error: proxy_read_timeout failed in Kubernetes Ingress NGINX',
        turns: [],
        cwd: '/srv/infra'
      })
      expect(healthyEmbedRerankFailRes.status).toBe('no_matches')
      expect(healthyEmbedRerankFailRes.injectedIds).toEqual([])
      expect(healthyEmbedRerankFailRes.telemetry?.rerankerFallback).toBe(false)
      expect(healthyEmbedRerankFailRes.telemetry?.rerankerAbstained).toBe(true)

      // Pre-aborted signal returns status: 'aborted' with 0 embed/LLM calls
      let abortedEmbedCalled = false
      const abortCtrl = new AbortController()
      abortCtrl.abort()
      const abortedRes = await runPromptRetrieval({
        namespace: 'ret_fallback_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: {
          dimensions: DIM,
          async embed() {
            abortedEmbedCalled = true
            return [new Float32Array(unitBasis(33))]
          }
        },
        llm: failingLlm,
        sessionId: 'sess-fb-abort',
        prompt: 'What controls proxy_read_timeout in Kubernetes Ingress NGINX?',
        turns: [],
        cwd: '/srv/infra',
        signal: abortCtrl.signal
      })
      expect(abortedEmbedCalled).toBe(false)
      expect(abortedRes.status).toBe('aborted')
      expect(abortedRes.injectedIds).toEqual([])

      // retrievalBudgetMs caps Stage-2 reranker cleanly so slow reranker falls back to Stage-1 MMR before bridge timeout
      const slowLlm: LlmTransport = {
        async complete(req) {
          return await new Promise((resolve, reject) => {
            const timer = setTimeout(() => {
              resolve({
                toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [0] } },
                usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
              })
            }, 5_000)
            req.signal?.addEventListener('abort', () => {
              clearTimeout(timer)
              reject(new Error('Rerank aborted'))
            }, { once: true })
          })
        }
      }
      const fastEmbedder: EmbeddingClient = {
        dimensions: DIM,
        async embed(texts) {
          return texts.map(() => new Float32Array(unitBasis(33)))
        }
      }
      const startWall = Date.now()
      const budgetRes = await runPromptRetrieval({
        namespace: 'ret_fallback_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: fastEmbedder,
        llm: slowLlm,
        sessionId: 'sess-fb-budget',
        prompt: 'What controls proxy_read_timeout in Kubernetes Ingress NGINX?',
        turns: [],
        cwd: '/srv/infra',
        requestStartMs: startWall,
        retrievalBudgetMs: 1100
      })
      const elapsed = Date.now() - startWall
      expect(budgetRes.status).toBe('no_matches')
      expect(budgetRes.injectedIds).toEqual([])
      expect(budgetRes.telemetry?.rerankerFallback).toBe(false)
      expect(budgetRes.telemetry?.rerankerAbstained).toBe(true)
      expect(elapsed).toBeLessThan(1100)

      // Arrival-based deadline exhausted (requestStartMs + retrievalBudgetMs <= now) skips retrieval cleanly with 0 embed/LLM calls
      let expiredEmbedCalls = 0
      const expiredEmbedder: EmbeddingClient = {
        dimensions: DIM,
        async embed() {
          expiredEmbedCalls += 1
          return [new Float32Array(unitBasis(33))]
        }
      }
      const nowFixed = 100_000
      const expiredRes = await runPromptRetrieval({
        namespace: 'ret_fallback_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: expiredEmbedder,
        llm: slowLlm,
        sessionId: 'sess-fb-expired',
        prompt: 'What controls proxy_read_timeout in Kubernetes Ingress NGINX?',
        turns: [],
        cwd: '/srv/infra',
        requestStartMs: nowFixed - 2600,
        retrievalBudgetMs: 2500,
        clock: { now: () => nowFixed }
      })
      expect(expiredRes.status).toBe('aborted')
      expect(expiredRes.injectedIds).toEqual([])
      expect(expiredEmbedCalls).toBe(0)

      // Zero budget (e.g. replay_only/compaction) skips retrieval cleanly
      const zeroBudgetRes = await runPromptRetrieval({
        namespace: 'ret_fallback_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: expiredEmbedder,
        llm: slowLlm,
        sessionId: 'sess-fb-zero',
        prompt: 'What controls proxy_read_timeout in Kubernetes Ingress NGINX?',
        turns: [],
        cwd: '/srv/infra',
        requestStartMs: nowFixed,
        retrievalBudgetMs: 0,
        clock: { now: () => nowFixed }
      })
      expect(zeroBudgetRes.status).toBe('aborted')
      expect(expiredEmbedCalls).toBe(0)

      // Future clock skew on requestStartMs is clamped to now + retrievalBudgetMs (never waits 60s)
      const skewStartWall = Date.now()
      const skewRes = await runPromptRetrieval({
        namespace: 'ret_fallback_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: fastEmbedder,
        llm: slowLlm,
        sessionId: 'sess-fb-skew',
        prompt: 'What controls proxy_read_timeout in Kubernetes Ingress NGINX?',
        turns: [],
        cwd: '/srv/infra',
        requestStartMs: skewStartWall + 60_000,
        retrievalBudgetMs: 900
      })
      const skewElapsed = Date.now() - skewStartWall
      expect(skewRes.status).toBe('no_matches')
      expect(skewRes.injectedIds).toEqual([])
      expect(skewRes.telemetry?.rerankerFallback).toBe(false)
      expect(skewRes.telemetry?.rerankerAbstained).toBe(true)
      expect(skewElapsed).toBeLessThan(900)

      // Late completion past arrival deadline returns aborted instead of injected so server never commits late
      let syntheticNow = 200_000
      const overrunEmbedder: EmbeddingClient = {
        dimensions: DIM,
        async embed(texts) {
          syntheticNow += 600
          return texts.map(() => new Float32Array(unitBasis(33)))
        }
      }
      const overrunRes = await runPromptRetrieval({
        namespace: 'ret_fallback_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: overrunEmbedder,
        llm: failingLlm,
        sessionId: 'sess-fb-overrun',
        prompt: 'What controls proxy_read_timeout in Kubernetes Ingress NGINX?',
        turns: [],
        cwd: '/srv/infra',
        requestStartMs: 200_000 - 2000,
        retrievalBudgetMs: 2500,
        clock: { now: () => syntheticNow }
      })
      expect(overrunRes.status).toBe('aborted')
      expect(overrunRes.injectedIds).toEqual([])

      // Budget-exhausted exits MUST record timeout telemetry (never silently hidden), while client signal aborts do not!
      const telStore = new SqliteRetrievalTelemetryStore({
        namespace: 'ret_fallback_ns',
        dbPool: pool
      })
      const recentTel = telStore.listRecent(20)
      const expiredTel = recentTel.find(r => r.sessionId === 'sess-fb-expired')
      expect(expiredTel).toBeDefined()
      expect(expiredTel?.status).toBe('timeout')
      expect((expiredTel?.payload as { abstainReason?: string })?.abstainReason).toBe('budget_exhausted')

      const overrunTel = recentTel.find(r => r.sessionId === 'sess-fb-overrun')
      expect(overrunTel).toBeDefined()
      expect(overrunTel?.status).toBe('timeout')
      expect((overrunTel?.payload as { abstainReason?: string })?.abstainReason).toBe('budget_exhausted')

      const clientAbortTel = recentTel.find(r => r.sessionId === 'sess-fb-abort')
      expect(clientAbortTel).toBeUndefined()
    } finally {
      pool.closeAll()
    }
  })

  it('sanitizes secrets, absolute paths, and SQLite error codes in retrieval error abstainReason and shares deadline/deps helpers', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const ns = 'ret_sanitize_ns'
      const adapters = createNamespaceAdapters({
        namespace: ns,
        dbPool: pool,
        vectorCache
      })

      // Test shared capSettingsForDeadline & buildRetrievalCoreDeps helpers
      const settings = adapters.settingsStore.loadSettings().settings
      const capped = capSettingsForDeadline(
        { ...settings, prePromptTimeoutMs: 12_000, rerankTimeoutMs: 10_000 },
        10_000 + 8_000,
        10_000,
        { rerankReserveMs: 1_000, minRerankBudgetMs: 500 }
      )
      expect(capped.prePromptTimeoutMs).toBe(8_000)
      expect(capped.rerankTimeoutMs).toBe(7_000)

      const readOnlyDeps = buildRetrievalCoreDeps({
        store: adapters.store,
        embedder: { dimensions: DIM, async embed() { return [] } },
        clock: { now: () => 1000 }
      })
      expect(readOnlyDeps.sessionStore).toBeUndefined()
      expect(readOnlyDeps.tokenUsage).toBeUndefined()
      expect(readOnlyDeps.contextPreamble).toBe(SERVER_CONTEXT_PREAMBLE)

      // Force an unhandled storage error inside retrieveContextCore (loading active_sessions)
      // containing a secret key, Bearer token, absolute path, and SQLITE_* code.
      const sanitAdapters = createNamespaceAdapters({
        namespace: ns,
        dbPool: pool,
        vectorCache
      })
      await sanitAdapters.store.insert({
        id: 'err-sanit-seed',
        type: 'discovery',
        what: 'Database recovery uses WAL replay',
        where: 'db.ts',
        evidence: 'test',
        confidence: 'verified',
        scope: 'global',
        project: '',
        timestamp: 1000,
        embedding: unitBasis(1)
      })
      const db = pool.getDb(ns)
      const origQuery = db.query.bind(db)
      const secretKey = 'sk-or-v1-supersecret987654'
      const dummyEmbedder: EmbeddingClient = {
        dimensions: DIM,
        async embed(texts) {
          return texts.map(() => new Float32Array(unitBasis(1)))
        }
      }
      let failMode: 'secret' | 'sqlite' = 'secret'
      db.query = ((sql: string) => {
        if (sql.includes('FROM active_sessions')) {
          throw new Error(
            failMode === 'secret'
              ? `Failed with key ${secretKey} Bearer tok_abc12345 at /home/luthriel/private.db`
              : 'SQLITE_CORRUPT: database disk image is malformed at /var/lib/secret.db'
          )
        }
        return origQuery(sql)
      }) as typeof db.query

      const secretRes = await runPromptRetrieval({
        namespace: ns,
        dbPool: pool,
        vectorCache,
        baseEmbedder: dummyEmbedder,
        openRouterApiKey: secretKey,
        sessionId: 'sess-err-secret',
        prompt: 'Explain how database recovery works',
        turns: []
      })
      expect(secretRes.status).toBe('error')
      expect(secretRes.abstainReason).toBeDefined()
      expect(secretRes.abstainReason).not.toContain(secretKey)
      expect(secretRes.abstainReason).not.toContain('tok_abc12345')
      expect(secretRes.abstainReason).not.toContain('/home/luthriel')
      expect(secretRes.abstainReason).toContain('[REDACTED]')
      expect(secretRes.abstainReason).toContain('[path]')

      failMode = 'sqlite'
      const sqliteRes = await runPromptRetrieval({
        namespace: ns,
        dbPool: pool,
        vectorCache,
        baseEmbedder: dummyEmbedder,
        openRouterApiKey: secretKey,
        sessionId: 'sess-err-sqlite',
        prompt: 'Explain how database recovery works',
        turns: []
      })
      expect(sqliteRes.status).toBe('error')
      expect(sqliteRes.abstainReason).toBe('Storage operation failed')
    } finally {
      pool.closeAll()
    }
  })

  it('enforces interactive Stage-1/Stage-2 admission budgets (1900ms embed cap, 1200-1400ms Haiku window) and records accurate telemetry outcomes', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const ns = 'ret_stage_budgets'
      const adapters = createNamespaceAdapters({
        namespace: ns,
        dbPool: pool,
        vectorCache
      })
      await adapters.store.insert({
        id: 'mem-budget-1',
        type: 'discovery',
        what: 'Use PrimeIntellect first for OpenRouter qwen3-embedding-8b latency',
        where: 'packages/proxy-server/src/openrouter-embed.ts',
        evidence: 'VPS probes showed 202-300ms steady-state vs 2.4-3.2s DeepInfra spikes',
        project: 'repo:claude-memory',
        scope: 'project',
        confidence: 'verified',
        timestamp: 1000,
        embedding: unitBasis(0)
      })

      // 1. Fast embed (400ms of 2500ms budget): Haiku gets the full remaining budget (2500 - 400 - 100 = 2000ms)
      //    instead of being artificially capped at 1400ms; a 3500ms first turn caps cleanly at 2200ms.
      let nowMs = 10_000
      const clock = { now: () => nowMs }
      let observedEmbedTimeout: number | undefined
      let observedRerankTimeout: number | undefined
      let rerankCalls = 0

      const fastEmbedder: EmbeddingClient = {
        dimensions: DIM,
        async embed(texts, options) {
          observedEmbedTimeout = options?.timeoutMs
          nowMs += 400
          return texts.map(() => new Float32Array(unitBasis(0)))
        }
      }
      const okLlm = {
        async complete(req: { timeoutMs?: number; tools?: Array<{ name: string }> }) {
          rerankCalls += 1
          observedRerankTimeout = req.timeoutMs
          return {
            stopReason: 'tool_use' as const,
            toolUse: { name: req.tools?.[0]?.name ?? 'select_memories', input: { selectedIndices: [0] } },
            usage: { inputTokens: 100, outputTokens: 20, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
          }
        }
      }

      const admitted = await runPromptRetrieval({
        namespace: ns,
        dbPool: pool,
        vectorCache,
        baseEmbedder: fastEmbedder,
        llm: okLlm,
        sessionId: 'sess-budget-admit',
        project: 'repo:claude-memory',
        prompt: 'Fix OpenRouter embedding latency timeouts in claude-memory',
        turns: [],
        requestStartMs: 10_000,
        retrievalBudgetMs: 2_500,
        clock
      })
      expect(observedEmbedTimeout).toBe(1_900)
      expect(rerankCalls).toBe(1)
      expect(admitted.status).toBe('injected')
      expect(admitted.telemetry?.embedOutcome).toBe('ok')
      expect(admitted.telemetry?.rerankBudgetMs).toBe(2_000)
      expect(admitted.telemetry?.rerankOutcome).toBe('ok')

      // 1b. Larger 3500ms initial-turn budget caps Haiku cleanly at 2200ms (INTERACTIVE_RERANK_MAX_CALL_MS)
      nowMs = 15_000
      const admittedFirstTurn = await runPromptRetrieval({
        namespace: ns,
        dbPool: pool,
        vectorCache,
        baseEmbedder: fastEmbedder,
        llm: okLlm,
        sessionId: 'sess-budget-admit-first',
        project: 'repo:claude-memory',
        prompt: 'Fix OpenRouter embedding latency timeouts in claude-memory',
        turns: [],
        requestStartMs: 15_000,
        retrievalBudgetMs: 3_500,
        clock
      })
      expect(admittedFirstTurn.telemetry?.rerankBudgetMs).toBe(2_200)
      expect(admittedFirstTurn.telemetry?.rerankOutcome).toBe('ok')

      // 2. Slow embed (1400ms of 2500ms budget -> 1000ms available after 100ms reserve < 1200ms min):
      //    Haiku is skipped immediately instead of launching a doomed call; strict local fallback still uses vector.
      nowMs = 20_000
      rerankCalls = 0
      const slowEmbedder: EmbeddingClient = {
        dimensions: DIM,
        async embed(texts) {
          nowMs += 1_400
          return texts.map(() => new Float32Array(unitBasis(0)))
        }
      }
      const skipped = await runPromptRetrieval({
        namespace: ns,
        dbPool: pool,
        vectorCache,
        baseEmbedder: slowEmbedder,
        llm: okLlm,
        sessionId: 'sess-budget-skip',
        project: 'repo:claude-memory',
        prompt: 'Fix OpenRouter embedding latency timeouts in claude-memory',
        turns: [],
        requestStartMs: 20_000,
        retrievalBudgetMs: 2_500,
        clock
      })
      expect(rerankCalls).toBe(0)
      expect(skipped.telemetry?.embedOutcome).toBe('ok')
      expect(skipped.telemetry?.rerankerCalled).toBe(false)
      expect(skipped.telemetry?.rerankerFallback).toBe(false)
      expect(skipped.telemetry?.rerankBudgetMs).toBe(1_000)
      expect(skipped.telemetry?.rerankOutcome).toBe('skipped_budget')
      expect(skipped.telemetry?.rerankerAbstained).toBe(true)
      expect(skipped.telemetry?.abstainReason).toBe('skipped_budget')
      expect(skipped.status).toBe('no_matches')
      expect(skipped.injectedIds).toEqual([])

      // 3. Embedding timeout vs HTTP error attribution in persisted retrieval_telemetry
      nowMs = 30_000
      const timeoutEmbedder: EmbeddingClient = {
        dimensions: DIM,
        async embed() {
          nowMs += 1_900
          throw Object.assign(new Error('OpenRouter embedding request timed out after 1900ms'), {
            code: 'EMBEDDING_TIMEOUT'
          })
        }
      }
      const timedOut = await runPromptRetrieval({
        namespace: ns,
        dbPool: pool,
        vectorCache,
        baseEmbedder: timeoutEmbedder,
        llm: okLlm,
        sessionId: 'sess-embed-timeout',
        project: 'repo:claude-memory',
        prompt: 'Fix OpenRouter embedding latency timeouts in claude-memory',
        turns: [],
        requestStartMs: 30_000,
        retrievalBudgetMs: 2_500,
        clock
      })
      expect(timedOut.telemetry?.embedOutcome).toBe('timeout')
      expect(timedOut.telemetry?.abstainReason).toBe('embedding_unavailable')

      nowMs = 40_000
      const httpErrEmbedder: EmbeddingClient = {
        dimensions: DIM,
        async embed() {
          nowMs += 3
          // Upstream 502 error text mentioning "timed out" WITHOUT typed EMBEDDING_TIMEOUT must stay 'error'
          throw new Error('OpenRouter embedding API returned HTTP 502: Upstream request timed out')
        }
      }
      const errored = await runPromptRetrieval({
        namespace: ns,
        dbPool: pool,
        vectorCache,
        baseEmbedder: httpErrEmbedder,
        llm: okLlm,
        sessionId: 'sess-embed-http-err',
        project: 'repo:claude-memory',
        prompt: 'Fix OpenRouter embedding latency timeouts in claude-memory',
        turns: [],
        requestStartMs: 40_000,
        retrievalBudgetMs: 2_500,
        clock
      })
      expect(errored.telemetry?.embedOutcome).toBe('error')

      // 4. Configured rerankTimeoutMs below 1200ms (e.g. 1000ms) is still admitted, not silently disabled
      adapters.settingsStore.saveSettings({ rerankTimeoutMs: 1_000 })
      nowMs = 50_000
      rerankCalls = 0
      const customTimeout = await runPromptRetrieval({
        namespace: ns,
        dbPool: pool,
        vectorCache,
        baseEmbedder: fastEmbedder,
        llm: okLlm,
        sessionId: 'sess-rerank-1000ms',
        project: 'repo:claude-memory',
        prompt: 'Fix OpenRouter embedding latency timeouts in claude-memory',
        turns: [],
        requestStartMs: 50_000,
        retrievalBudgetMs: 2_500,
        clock
      })
      expect(rerankCalls).toBe(1)
      expect(customTimeout.telemetry?.rerankBudgetMs).toBe(1_000)
      expect(customTimeout.telemetry?.rerankOutcome).toBe('ok')
      adapters.settingsStore.saveSettings({ rerankTimeoutMs: 4_000 })

      // 5. Nonempty selectedIndices containing only out-of-range indices records 'invalid_output' + stage2RerankMs
      nowMs = 60_000
      const invalidIdxLlm: LlmTransport = {
        async complete(req) {
          nowMs += 45
          return {
            toolUse: { name: req.tools?.[0]?.name ?? 'emit_reranked_memories', input: { selectedIndices: [99] } },
            usage: { inputTokens: 100, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }
      }
      const invalidIdx = await runPromptRetrieval({
        namespace: ns,
        dbPool: pool,
        vectorCache,
        baseEmbedder: fastEmbedder,
        llm: invalidIdxLlm,
        sessionId: 'sess-rerank-invalid-idx',
        project: 'repo:claude-memory',
        prompt: 'Fix OpenRouter embedding latency timeouts in claude-memory',
        turns: [],
        requestStartMs: 60_000,
        retrievalBudgetMs: 2_500,
        clock
      })
      expect(invalidIdx.telemetry?.rerankOutcome).toBe('invalid_output')
      expect(invalidIdx.telemetry?.rerankerFallback).toBe(false)
      expect(invalidIdx.telemetry?.stage2RerankMs).toBe(45)

      // 6. Real reranker timeout still records stage2RerankMs (not undefined) alongside rerankOutcome: 'timeout'
      adapters.settingsStore.saveSettings({ rerankTimeoutMs: 500 })
      const realClock = { now: () => Date.now() }
      const realTimedOut = await runPromptRetrieval({
        namespace: ns,
        dbPool: pool,
        vectorCache,
        baseEmbedder: {
          dimensions: DIM,
          async embed(texts) {
            return texts.map(() => new Float32Array(unitBasis(0)))
          }
        },
        llm: {
          async complete(req) {
            return await new Promise((_resolve, reject) => {
              req.signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true })
            })
          }
        },
        sessionId: 'sess-rerank-real-timeout',
        project: 'repo:claude-memory',
        prompt: 'Fix OpenRouter embedding latency timeouts in claude-memory',
        turns: [],
        requestStartMs: realClock.now(),
        retrievalBudgetMs: 2_500,
        clock: realClock
      })
      expect(realTimedOut.telemetry?.rerankOutcome).toBe('timeout')
      expect(realTimedOut.telemetry?.stage2RerankMs).toBeGreaterThanOrEqual(450)
      adapters.settingsStore.saveSettings({ rerankTimeoutMs: 4_000 })

      // Verify persisted telemetry payloads carry embedOutcome, rerankBudgetMs, and rerankOutcome
      const db = pool.getDb(ns)
      const payloads = db
        .query<{ payload_json: string }>('SELECT payload_json FROM retrieval_telemetry ORDER BY id ASC')
        .all()
        .map(row => JSON.parse(row.payload_json) as Record<string, unknown>)
      expect(payloads[0]).toMatchObject({ embedOutcome: 'ok', rerankBudgetMs: 2000, rerankOutcome: 'ok' })
      expect(payloads[1]).toMatchObject({ embedOutcome: 'ok', rerankBudgetMs: 2200, rerankOutcome: 'ok' })
      expect(payloads[2]).toMatchObject({ embedOutcome: 'ok', rerankBudgetMs: 1000, rerankOutcome: 'skipped_budget' })
      expect(payloads[3]).toMatchObject({ embedOutcome: 'timeout' })
      expect(payloads[4]).toMatchObject({ embedOutcome: 'error' })
      expect(payloads[5]).toMatchObject({ embedOutcome: 'ok', rerankBudgetMs: 1000, rerankOutcome: 'ok' })
      expect(payloads[6]).toMatchObject({ embedOutcome: 'ok', rerankOutcome: 'invalid_output' })
      expect(payloads[7]).toMatchObject({ embedOutcome: 'ok', rerankOutcome: 'timeout' })
      expect(observedRerankTimeout).toBeUndefined()
    } finally {
      pool.closeAll()
    }
  })

  it('short-circuits empty namespaces before calling embedder or reranker', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      let embedCalls = 0
      let llmCalls = 0
      const res = await runPromptRetrieval({
        namespace: 'ret_empty_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: {
          dimensions: DIM,
          async embed(texts) {
            embedCalls += 1
            return texts.map(() => new Float32Array(unitBasis(0)))
          }
        },
        llm: {
          async complete() {
            llmCalls += 1
            return {
              toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [] } },
              usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
            }
          }
        },
        sessionId: 'sess-empty-1',
        project: 'repo:new-colleague',
        prompt: 'Explain how the billing service authenticates requests',
        turns: []
      })
      expect(res.status).toBe('no_matches')
      expect(res.pipeline).toBe('short-circuit')
      expect(res.abstainReason).toBe('empty_store')
      expect(res.injectedIds).toEqual([])
      expect(embedCalls).toBe(0)
      expect(llmCalls).toBe(0)
    } finally {
      pool.closeAll()
    }
  })

  it('forwards HARNESS label, uses briefCheck as abstainReason, and filters same-epoch self-session memories while allowing prior-epoch recall', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const adapters = createNamespaceAdapters({
        namespace: 'ret_epoch_self_ns',
        dbPool: pool,
        vectorCache,
        embeddingDim: DIM
      })
      const vec = unitBasis(0)
      await adapters.store.insert({
        id: 'mem-prior-epoch',
        type: 'discovery',
        scope: 'project',
        project: 'repo:varde',
        what: 'Prior-epoch varde deploy rule before compaction',
        where: 'varde',
        evidence: 'Verified in deploy script',
        confidence: 'verified',
        sourceSessionId: 'sess-self-epoch',
        sourceCompactionEpoch: 1,
        timestamp: Date.now() - 60_000,
        embedding: vec
      })
      await adapters.store.insert({
        id: 'mem-same-epoch',
        type: 'discovery',
        scope: 'project',
        project: 'repo:varde',
        what: 'Same-epoch varde note extracted mid-epoch 2',
        where: 'varde',
        evidence: 'Extracted in epoch 2',
        confidence: 'verified',
        sourceSessionId: 'sess-self-epoch',
        sourceCompactionEpoch: 2,
        timestamp: Date.now() - 10_000,
        embedding: vec
      })

      let seenUserPrompt = ''
      const res = await runPromptRetrieval({
        namespace: 'ret_epoch_self_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: {
          dimensions: DIM,
          async embed(texts) {
            return texts.map(() => new Float32Array(vec))
          }
        },
        llm: {
          async complete(req) {
            seenUserPrompt = typeof req.messages[0]?.content === 'string' ? req.messages[0].content : ''
            return {
              toolUse: {
                name: 'emit_reranked_memories',
                input: {
                  briefCheck: 'Prior-epoch deploy note matches varde deploy task.',
                  selectedIndices: [0]
                }
              },
              usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
            }
          }
        },
        sessionId: 'sess-self-epoch',
        compactionEpoch: 2,
        provider: 'google',
        project: 'repo:varde',
        prompt: 'Remind me of the varde deploy rule before restarting',
        turns: []
      })

      expect(res.status).toBe('injected')
      expect(res.injectedIds).toEqual(['mem-prior-epoch'])
      expect(seenUserPrompt).toContain('HARNESS: Antigravity')
      expect(seenUserPrompt).toContain('Prior-epoch varde deploy rule')
      expect(seenUserPrompt).not.toContain('Same-epoch varde note')

      // Abstention falls back to briefCheck for abstainReason
      const abstained = await runPromptRetrieval({
        namespace: 'ret_epoch_self_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: {
          dimensions: DIM,
          async embed(texts) {
            return texts.map(() => new Float32Array(vec))
          }
        },
        llm: {
          async complete() {
            return {
              toolUse: {
                name: 'emit_reranked_memories',
                input: {
                  briefCheck: 'Bare follow-up introduces no new target.',
                  selectedIndices: []
                }
              },
              usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
            }
          }
        },
        sessionId: 'sess-other',
        compactionEpoch: 0,
        provider: 'anthropic',
        project: 'repo:varde',
        prompt: 'Sounds good, proceed with the inspection',
        turns: []
      })
      expect(abstained.status).toBe('no_matches')
      expect(abstained.abstainReason).toBe('Bare follow-up introduces no new target.')

      // Verify contemporaneous rerank captures were persisted for both turns
      const captureStore = new SqliteRerankCaptureStore({ namespace: 'ret_epoch_self_ns', dbPool: pool })
      const captures = captureStore.listRecent(10)
      expect(captures).toHaveLength(2)
      expect(captures[0]?.rerankOutcome).toBe('abstained')
      expect(captures[0]?.selectedCount).toBe(0)
      expect(captures[0]?.candidateCount).toBeGreaterThan(0)
      expect(captures[1]?.rerankOutcome).toBe('ok')
      expect(captures[1]?.selectedCount).toBe(1)
      expect((captures[1]?.payload as { selectedIds?: string[] }).selectedIds).toEqual(['mem-prior-epoch'])
    } finally {
      pool.closeAll()
    }
  })

  it('records servingToken, remainingBudgetMs, and rerank_captures on completed and timed-out reranks', async () => {
    const dataDir = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir, embeddingDim: DIM })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    try {
      const vec = unitBasis(42)
      const adapters = createNamespaceAdapters({
        namespace: 'ret_cap_ns',
        dbPool: pool,
        vectorCache,
        embeddingDim: DIM
      })
      await adapters.store.insert({
        id: 'mem-cap-1',
        type: 'discovery',
        scope: 'project',
        project: 'repo:cap',
        what: 'Capture target memory for offline rerank evaluation',
        where: 'packages/proxy-server/src/retrieval-service.ts',
        evidence: 'Persisted verbatim in rerank_captures',
        confidence: 'verified',
        timestamp: 1_700_000_000_000,
        embedding: vec
      } as DiscoveryRecord)

      const startMs = 1_750_000_000_000
      let nowMs = startMs
      const clock = { now: () => nowMs }

      const okRes = await runPromptRetrieval({
        namespace: 'ret_cap_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: {
          dimensions: DIM,
          async embed(texts) {
            nowMs += 400
            return texts.map(() => new Float32Array(vec))
          }
        },
        llm: {
          async complete() {
            nowMs += 600
            return {
              toolUse: {
                name: 'emit_reranked_memories',
                input: { briefCheck: 'Matches capture target', selectedIndices: [0] }
              },
              servingToken: 'fallback-pool',
              usage: { inputTokens: 100, outputTokens: 20, cacheCreationInputTokens: 0, cacheReadInputTokens: 80 }
            }
          }
        },
        sessionId: 'sess-cap',
        provider: 'openai',
        project: 'repo:cap',
        prompt: 'Inspect the capture target memory for offline rerank evaluation',
        turns: [{ user: 'Prior turn', assistant: 'Prior reply' }],
        requestStartMs: startMs,
        retrievalBudgetMs: 3500,
        clock
      })

      expect(okRes.status).toBe('injected')
      expect(okRes.telemetry?.servingToken).toBe('fallback-pool')
      expect(okRes.telemetry?.remainingBudgetMs).toBe(2500)

      const telStore = new SqliteRetrievalTelemetryStore({ namespace: 'ret_cap_ns', dbPool: pool })
      const tel = telStore.listRecent(1)[0]
      expect(tel?.payload).toMatchObject({
        servingToken: 'fallback-pool',
        remainingBudgetMs: 2500,
        rerankOutcome: 'ok'
      })

      const capStore = new SqliteRerankCaptureStore({ namespace: 'ret_cap_ns', dbPool: pool })
      const cap = capStore.listRecent(1)[0]
      expect(cap?.servingToken).toBe('fallback-pool')
      expect(cap?.remainingBudgetMs).toBe(2500)
      expect(cap?.candidateCount).toBe(1)
      expect(cap?.selectedCount).toBe(1)
      const capPayload = cap?.payload as { redacted?: boolean; candidates?: Array<{ id: string; summary: string }> }
      expect(capPayload.candidates?.[0]).toMatchObject({ id: 'mem-cap-1' })
      expect(capPayload.redacted).toBeUndefined()

      // Timed-out rerank after response headers retains servingToken and remainingBudgetMs in telemetry + capture
      adapters.settingsStore.saveSettings({ rerankTimeoutMs: 500 })
      const timeoutStartMs = Date.now()
      const timeoutRes = await runPromptRetrieval({
        namespace: 'ret_cap_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: {
          dimensions: DIM,
          async embed(texts) {
            return texts.map(() => new Float32Array(vec))
          }
        },
        llm: {
          async complete(req) {
            req.onResponseMeta?.({ servingToken: '6:Tom' })
            return await new Promise((_, reject) => {
              req.signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true })
            })
          }
        },
        sessionId: 'sess-cap-timeout',
        provider: 'anthropic',
        project: 'repo:cap',
        prompt: 'Inspect the capture target memory for timeout attribution',
        turns: [],
        requestStartMs: timeoutStartMs,
        retrievalBudgetMs: 3500
      })
      expect(timeoutRes.status).toBe('no_matches')
      expect(timeoutRes.telemetry?.rerankOutcome).toBe('timeout')
      expect(timeoutRes.telemetry?.servingToken).toBe('6:Tom')
      expect(typeof timeoutRes.telemetry?.remainingBudgetMs).toBe('number')

      const latestTel = telStore.listRecent(1)[0]
      expect(latestTel?.payload).toMatchObject({
        rerankOutcome: 'timeout',
        servingToken: '6:Tom'
      })
      const latestCap = capStore.listRecent(1)[0]
      expect(latestCap?.rerankOutcome).toBe('timeout')
      expect(latestCap?.servingToken).toBe('6:Tom')
      expect(typeof latestCap?.remainingBudgetMs).toBe('number')
    } finally {
      pool.closeAll()
    }
  })

  it('skips rerank_captures when autoExtract is false and redacts secrets while preserving multiline prompts and paths', async () => {
    const dataDir = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir, embeddingDim: DIM })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    try {
      const vec = unitBasis(43)
      const adapters = createNamespaceAdapters({
        namespace: 'ret_priv_ns',
        dbPool: pool,
        vectorCache,
        embeddingDim: DIM
      })
      const callerKey = 'or-custom-caller-key-987654321'
      const turnPadding = 'z'.repeat(MAX_RERANK_TURN_CHARS - 12)
      const rerankPrompts: string[] = []
      const embeddingQueries: string[] = []
      await adapters.store.insert({
        id: 'mem-secret-1',
        type: 'discovery',
        scope: 'project',
        project: 'repo:priv',
        what: 'Auth check uses /mnt/Programming/ai-proxy/src/proxy.ts with sk-or-v1-secretcandidate999',
        where: '/mnt/Programming/ai-proxy/src/proxy.ts',
        evidence: 'Header Authorization: Bearer cand-bearer-tok-123',
        confidence: 'verified',
        timestamp: 1_700_000_000_000,
        embedding: vec
      } as DiscoveryRecord)

      const embedder: EmbeddingClient = {
        dimensions: DIM,
        async embed(texts) {
          embeddingQueries.push(...texts)
          return texts.map(() => new Float32Array(vec))
        }
      }
      const llm: LlmTransport = {
        async complete(req) {
          rerankPrompts.push(String(req.messages[0]!.content))
          return {
            toolUse: {
              name: 'emit_reranked_memories',
              input: {
                briefCheck: `Checked ${callerKey} in /mnt/Programming/ai-proxy/src/proxy.ts`,
                selectedIndices: []
              }
            },
            servingToken: 'fallback-pool',
            usage: { inputTokens: 80, outputTokens: 15, cacheCreationInputTokens: 0, cacheReadInputTokens: 60 }
          }
        }
      }

      // 1. autoExtract: false -> telemetry still recorded, rerank_captures skipped
      adapters.settingsStore.saveSettings({ autoExtract: false, autoInject: true })
      const noCapRes = await runPromptRetrieval({
        namespace: 'ret_priv_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: embedder,
        openRouterApiKey: callerKey,
        llm,
        sessionId: 'sess-no-extract',
        provider: 'anthropic',
        project: 'repo:priv',
        prompt: `Sensitive prompt including PGPASSWORD=${callerKey} when autoExtract is off`,
        turns: [{ user: 'Prior private user msg', assistant: 'Prior private reply' }]
      })
      expect(noCapRes.status).toBe('no_matches')
      const telStore = new SqliteRetrievalTelemetryStore({ namespace: 'ret_priv_ns', dbPool: pool })
      const capStore = new SqliteRerankCaptureStore({ namespace: 'ret_priv_ns', dbPool: pool })
      expect(telStore.listRecent(10)).toHaveLength(1)
      expect(capStore.listRecent(10)).toHaveLength(0)
      expect(embeddingQueries.at(-1)).not.toContain(callerKey)
      expect(rerankPrompts.at(-1)).toContain('PGPASSWORD=[REDACTED]')

      // 2. autoExtract: true -> secrets redacted from prompt/turns/candidates/briefCheck, paths & newlines preserved, redacted: true
      adapters.settingsStore.saveSettings({ autoExtract: true, autoInject: true })
      await runPromptRetrieval({
        namespace: 'ret_priv_ns',
        dbPool: pool,
        vectorCache,
        baseEmbedder: embedder,
        openRouterApiKey: callerKey,
        llm,
        sessionId: 'sess-with-extract',
        provider: 'anthropic',
        project: 'repo:priv',
        prompt: `Inspect /mnt/Programming/ai-proxy/src/proxy.ts\nUse key ${callerKey} and Bearer prompt-bearer-secret-456`,
        turns: [
          {
            user: 'Passed sk-ant-turn-user-secret123456',
            assistant: 'Got Authorization: Bearer turn-asst-secret-789'
          },
          { user: `${turnPadding} ${callerKey}` }
        ]
      })
      const captures = capStore.listRecent(10)
      expect(captures).toHaveLength(1)
      const payload = captures[0]!.payload as {
        prompt: string
        turns: Array<{ user: string; assistant?: string }>
        candidates: Array<{ summary: string }>
        briefCheck?: string
        redacted?: boolean
      }
      const serialized = JSON.stringify(payload)
      expect(serialized).not.toContain(callerKey)
      expect(serialized).not.toContain('prompt-bearer-secret-456')
      expect(serialized).not.toContain('sk-ant-turn-user-secret123456')
      expect(serialized).not.toContain('turn-asst-secret-789')
      expect(serialized).not.toContain('sk-or-v1-secretcandidate999')
      expect(serialized).not.toContain('cand-bearer-tok-123')
      expect(payload.redacted).toBe(true)
      expect(payload.turns[1]!.user).toBe(`${turnPadding} [REDACTED]`)
      const outboundRerank = rerankPrompts.at(-1)!
      expect(outboundRerank).toContain(payload.turns[1]!.user)
      expect(outboundRerank).toContain(payload.candidates[0]!.summary)
      for (const secret of [callerKey, 'prompt-bearer-secret-456', 'sk-ant-turn-user-secret123456',
        'turn-asst-secret-789', 'sk-or-v1-secretcandidate999', 'cand-bearer-tok-123']) {
        expect(outboundRerank).not.toContain(secret)
        expect(embeddingQueries.at(-1)).not.toContain(secret)
      }
      // Multiline structure and host paths are preserved for offline replay fidelity
      expect(payload.prompt).toContain('/mnt/Programming/ai-proxy/src/proxy.ts\nUse key [REDACTED] and Bearer [REDACTED]')
      expect(payload.candidates[0]?.summary).toContain('/mnt/Programming/ai-proxy/src/proxy.ts')
    } finally {
      pool.closeAll()
    }
  })
})
