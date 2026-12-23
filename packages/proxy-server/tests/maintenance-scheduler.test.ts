import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'bun:test'
import {
  DEFAULT_SERVER_EMBEDDING_DIM,
  type CommandRecord,
  type DiscoveryRecord,
  type EmbeddingClient,
  type ErrorRecord,
  type LlmTransport
} from '@claude-memory/core'
import { NamespaceDbPool } from '../src/db.js'
import { NamespaceApiKeyRegistry } from '../src/http-utils.js'
import {
  MaintenanceScheduler,
  SERVER_MAINTENANCE_OPERATIONS
} from '../src/maintenance-scheduler.js'
import {
  SqliteMaintenanceRunStore,
  SqliteSessionObserverStore,
  SqliteSettingsStore,
  createNamespaceAdapters,
  insertPreparedMemoryBatch
} from '../src/store-adapter.js'
import { VectorIndexCache } from '../src/vector-index.js'

const DIM = DEFAULT_SERVER_EMBEDDING_DIM
const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cm-proxy-maint-test-'))
  tempDirs.push(dir)
  return dir
}

function unitBasis(index: number, secondary?: number, weight = 0.05): number[] {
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

describe('maintenance-scheduler.ts — staggered per-namespace 1024-dim maintenance', () => {
  it('runs all 8 pure core operations with embeddingDim: 1024, scoped embedder, verdict_cache, and maintenance_runs persistence', async () => {
    const root = makeTempDir()
    const now = 1_750_000_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    const embedKeys: Array<string | undefined> = []
    const baseEmbedder: EmbeddingClient = {
      dimensions: DIM,
      async embed(texts, options) {
        embedKeys.push(options?.apiKey)
        return texts.map(() => new Float32Array(unitBasis(99)))
      }
    }

    const calledTools: string[] = []
    const llm: LlmTransport = {
      async complete(req) {
        const toolName = req.tools?.[0]?.name ?? 'text'
        calledTools.push(toolName)

        if (toolName === 'emit_consolidation_verification') {
          return {
            toolUse: {
              name: 'emit_consolidation_verification',
              input: { mergeGroups: [], reason: 'distinct complementary records' }
            },
            usage: { inputTokens: 40, outputTokens: 15, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }
        if (toolName === 'emit_conflict_verdict') {
          return {
            toolUse: {
              name: 'emit_conflict_verdict',
              input: { verdict: 'keep_both', reason: 'both useful' }
            },
            usage: { inputTokens: 30, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }
        if (toolName === 'emit_currentness_verdicts') {
          return {
            toolUse: {
              name: 'emit_currentness_verdicts',
              input: {
                records: [
                  { id: 'disc-cluster-1', verdict: 'historical_useful', reason: 'still helpful' },
                  { id: 'disc-cluster-2', verdict: 'current', reason: 'current state' }
                ],
                reason: 'cluster checked'
              }
            },
            usage: { inputTokens: 35, outputTokens: 15, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }
        if (toolName === 'emit_warning') {
          return {
            toolUse: {
              name: 'emit_warning',
              input: {
                warning: {
                  avoid: 'running raw rm -rf without path guard',
                  useInstead: 'validate target path before cleanup',
                  reason: 'repeated ENOENT/EPERM failures',
                  severity: 'warning'
                }
              }
            },
            usage: { inputTokens: 35, outputTokens: 20, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }

        // global-promotion JSON response
        return {
          text: JSON.stringify({
            shouldPromote: true,
            confidence: 'high',
            reason: 'Universally applicable CLI best practice'
          }),
          usage: { inputTokens: 25, outputTokens: 12, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'end_turn'
        }
      }
    }

    const scheduler = new MaintenanceScheduler({
      dbPool: pool,
      vectorCache,
      baseEmbedder,
      llm,
      resolveOpenRouterApiKey: (ns) => (ns === 'maint_full_ns' ? 'sk-or-maint-user' : undefined),
      clock
    })

    try {
      const adapters = createNamespaceAdapters({
        namespace: 'maint_full_ns',
        dbPool: pool,
        vectorCache,
        clock
      })

      // 1. Quality deprecation artifact
      const qualityArtifact: DiscoveryRecord = {
        id: 'qual-art-1',
        type: 'discovery',
        what: '[Tool Result] raw dump',
        where: 'tool',
        evidence: 'tool output',
        confidence: 'tentative',
        scope: 'project',
        project: 'repo:app',
        timestamp: now - 10_000,
        embedding: unitBasis(1)
      }

      // 2. Expired ephemeral record (stale-check pure TTL, no validityChecker)
      const expiredEphemeral: DiscoveryRecord = {
        id: 'ttl-exp-1',
        type: 'discovery',
        what: 'Temporary migration flag for sprint 4',
        where: 'flags.ts',
        evidence: 'sprint',
        confidence: 'verified',
        scope: 'project',
        project: 'repo:app',
        volatility: 'ephemeral',
        ttlDays: 7,
        timestamp: now - 20 * 24 * 60 * 60 * 1000,
        lastUsed: now - 20 * 24 * 60 * 60 * 1000,
        embedding: unitBasis(2)
      }

      // 3. Discovery cluster (same-type consolidation + currentness-check -> verdict_cache)
      const disc1: DiscoveryRecord = {
        id: 'disc-cluster-1',
        type: 'discovery',
        what: 'API rate limiter uses token bucket with 100 req/min',
        where: 'rate-limit.ts',
        evidence: 'checked config',
        confidence: 'verified',
        scope: 'project',
        project: 'repo:app',
        timestamp: now - 5_000,
        embedding: unitBasis(10)
      }
      const disc2: DiscoveryRecord = {
        id: 'disc-cluster-2',
        type: 'discovery',
        what: 'API rate limiter allows burst up to 120 req/min',
        where: 'rate-limit.ts',
        evidence: 'checked code',
        confidence: 'verified',
        scope: 'project',
        project: 'repo:app',
        timestamp: now - 4_000,
        embedding: unitBasis(10, 11, 0.05) // high similarity ~0.998 -> triggers consolidation, currentness, conflict
      }

      // 4. Cross-type neighbor for cross-type-consolidation
      const errNeighbor: ErrorRecord = {
        id: 'err-cross-1',
        type: 'error',
        errorText: 'HTTP 429 rate limit exceeded on API token bucket',
        errorType: 'http',
        resolution: 'Back off exponentially',
        context: { project: 'repo:app' },
        scope: 'project',
        project: 'repo:app',
        timestamp: now - 3_000,
        failureCount: 0,
        embedding: unitBasis(10, 12, 0.05)
      }

      // 5. Repeated failure record for warning-synthesis (uses scoped embedder)
      const failCmd: CommandRecord = {
        id: 'fail-warn-1',
        type: 'command',
        command: 'rm -rf dist/cache',
        exitCode: 1,
        outcome: 'failure',
        context: { project: 'repo:app', cwd: '/srv/app', intent: 'clean cache' },
        scope: 'project',
        project: 'repo:app',
        timestamp: now - 2_000,
        failureCount: 4,
        embedding: unitBasis(30)
      }

      // 6. High-utility project record eligible for global-promotion
      const promoCandidate: CommandRecord = {
        id: 'promo-cand-1',
        type: 'command',
        command: 'git diff --stat HEAD~1',
        exitCode: 0,
        outcome: 'success',
        context: { project: 'repo:app', cwd: '/srv/app', intent: 'inspect diff summary' },
        scope: 'project',
        project: 'repo:app',
        timestamp: now - 1_000,
        successCount: 5,
        retrievalCount: 6,
        usageCount: 5,
        embedding: unitBasis(40)
      }

      // 7. Zero-usage high-retrieval memories for low-usage-deprecation (>= 10 deprecated, 9 kept)
      const zeroUsageHigh: DiscoveryRecord = {
        id: 'low-usage-10',
        type: 'discovery',
        what: 'Unhelpful noise memory retrieved 10 times',
        where: 'src/noise.ts',
        evidence: 'observed',
        confidence: 'verified',
        scope: 'environment',
        project: '',
        timestamp: now - 1_500,
        retrievalCount: 10,
        usageCount: 0,
        embedding: unitBasis(50)
      }
      const zeroUsageBelowThreshold: DiscoveryRecord = {
        id: 'low-usage-9',
        type: 'discovery',
        what: 'Below threshold zero-usage memory retrieved 9 times',
        where: 'src/noise2.ts',
        evidence: 'observed',
        confidence: 'verified',
        scope: 'environment',
        project: '',
        timestamp: now - 1_500,
        retrievalCount: 9,
        usageCount: 0,
        embedding: unitBasis(51)
      }

      for (const rec of [
        qualityArtifact,
        expiredEphemeral,
        disc1,
        disc2,
        errNeighbor,
        failCmd,
        promoCandidate,
        zeroUsageHigh,
        zeroUsageBelowThreshold
      ]) {
        await adapters.store.insert(rec)
      }

      const run = await scheduler.runOnceForNamespace('maint_full_ns', 'auto')
      expect(run).not.toBeNull()
      expect(run!.dryRun).toBe(false)
      expect(run!.operations).toEqual([...SERVER_MAINTENANCE_OPERATIONS])
      expect(run!.hasErrors).toBe(false)

      // Quality, TTL & zero-usage high-retrieval (>= 10) deprecations applied
      expect((await adapters.store.getById('qual-art-1'))?.deprecated).toBe(true)
      expect((await adapters.store.getById('ttl-exp-1'))?.deprecated).toBe(true)
      expect((await adapters.store.getById('low-usage-10'))?.deprecated).toBe(true)
      expect((await adapters.store.getById('low-usage-9'))?.deprecated).toBe(false)

      // 1024-dim clustering + verdict_cache populated
      expect(calledTools).toContain('emit_consolidation_verification')
      expect(calledTools).toContain('emit_conflict_verdict')
      expect(calledTools).toContain('emit_currentness_verdicts')
      expect(calledTools).toContain('emit_warning')

      const db = pool.getDb('maint_full_ns')
      const verdictCount = db.query<{ c: number }, []>('SELECT COUNT(*) AS c FROM verdict_cache').get()
      expect(verdictCount?.c).toBeGreaterThanOrEqual(2)

      // Warning synthesized & embedded using scoped OpenRouter key
      expect(embedKeys).toEqual(['sk-or-maint-user'])
      const warnings = await adapters.store.query({
        filter: { type: 'warning', excludeDeprecated: true },
        limit: 10,
        offset: 0
      })
      expect(warnings.length).toBe(1)

      // Global promotion updated scope -> 'global'
      expect((await adapters.store.getById('promo-cand-1'))?.scope).toBe('global')

      // maintenance_runs persisted with dry_run = 0
      const runStore = new SqliteMaintenanceRunStore({
        namespace: 'maint_full_ns',
        dbPool: pool,
        clock
      })
      const savedRun = runStore.getLastRun({ excludeDryRun: true, fullOnly: true })
      expect(savedRun?.runId).toBe(run!.runId)

      // When autoExtract is disabled, low-usage-deprecation must NOT deprecate unrated records
      const settingsStore = new SqliteSettingsStore({ namespace: 'maint_full_ns', dbPool: pool, clock })
      settingsStore.saveSettings({ autoExtract: false })
      await adapters.store.insert({
        id: 'low-usage-autoextract-off',
        type: 'discovery',
        what: 'Unrated memory while autoExtract is disabled',
        where: 'src/unrated.ts',
        evidence: 'observed',
        confidence: 'verified',
        scope: 'environment',
        project: '',
        timestamp: now - 1_500,
        retrievalCount: 20,
        usageCount: 0,
        embedding: unitBasis(52)
      })
      const runWithOff = await scheduler.runOnceForNamespace('maint_full_ns', 'dashboard')
      expect(runWithOff?.hasErrors).toBe(false)
      expect((await adapters.store.getById('low-usage-autoextract-off'))?.deprecated).toBe(false)
      settingsStore.saveSettings({ autoExtract: true })
    } finally {
      await scheduler.stop()
      pool.closeAll()
    }
  })

  it('discovers pre-existing .db files on startup, respects interval/cadence/disabled/empty-DB skips, and isolates namespace errors', async () => {
    const root = makeTempDir()
    const now = 1_750_000_000_000
    const clock = { now: () => now }

    // Pre-populate disk DBs and close pool before starting scheduler (simulating sidecar restart with 0 HTTP traffic)
    {
      const seedPool = new NamespaceDbPool({ dataDir: root, clock })
      const seedCache = new VectorIndexCache({ dim: DIM, clock })

      // ns_a: has a quality artifact (will fail LLM or succeed cleanly)
      const a = createNamespaceAdapters({ namespace: 'ns_a', dbPool: seedPool, vectorCache: seedCache, clock })
      await a.store.insert({
        id: 'a-qual-1',
        type: 'discovery',
        what: '[Tool Result] temp',
        where: 'x',
        evidence: 'y',
        confidence: 'tentative',
        scope: 'project',
        project: 'repo:a',
        timestamp: now,
        embedding: unitBasis(1)
      })
      await a.store.insert({
        id: 'a-promo-1',
        type: 'command',
        command: 'echo ok',
        exitCode: 0,
        outcome: 'success',
        context: { project: 'repo:a', cwd: '/srv/a', intent: 'ok' },
        scope: 'project',
        project: 'repo:a',
        timestamp: now,
        successCount: 5,
        retrievalCount: 5,
        usageCount: 5,
        embedding: unitBasis(2)
      })

      // ns_b: has a quality artifact too (verifies ns_a errors don't block ns_b)
      const b = createNamespaceAdapters({ namespace: 'ns_b', dbPool: seedPool, vectorCache: seedCache, clock })
      await b.store.insert({
        id: 'b-qual-1',
        type: 'discovery',
        what: '[Tool Result] temp b',
        where: 'x',
        evidence: 'y',
        confidence: 'tentative',
        scope: 'project',
        project: 'repo:b',
        timestamp: now,
        embedding: unitBasis(3)
      })

      // ns_empty: 0 active records -> 0 LLM calls
      seedPool.getDb('ns_empty')

      // ns_disabled: autoMaintenanceIntervalHours = 0 -> skipped
      const d = createNamespaceAdapters({ namespace: 'ns_disabled', dbPool: seedPool, vectorCache: seedCache, clock })
      d.settingsStore.saveSettings({ autoMaintenanceIntervalHours: 0 })
      await d.store.insert({
        id: 'd-qual-1',
        type: 'discovery',
        what: '[Tool Result] disabled',
        where: 'x',
        evidence: 'y',
        confidence: 'tentative',
        scope: 'project',
        project: 'repo:d',
        timestamp: now,
        embedding: unitBasis(4)
      })

      seedPool.closeAll()
    }

    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    let llmCalls = 0
    const llm: LlmTransport = {
      async complete(req) {
        llmCalls += 1
        if (req.messages[0]?.content.includes('echo ok')) {
          throw new Error('simulated ns_a LLM failure')
        }
        return {
          text: '{"shouldPromote":false,"confidence":"low","reason":"no"}',
          usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
        }
      }
    }

    const scheduler = new MaintenanceScheduler({
      dbPool: pool,
      vectorCache,
      baseEmbedder: { dimensions: DIM, async embed() { return [] } },
      llm,
      initialDelayMs: 25,
      intervalMs: 500,
      hasExplicitIntervalOverride: true,
      clock
    })

    try {
      scheduler.start()
      await Bun.sleep(100)

      const aStore = createNamespaceAdapters({ namespace: 'ns_a', dbPool: pool, vectorCache, clock }).store
      const bStore = createNamespaceAdapters({ namespace: 'ns_b', dbPool: pool, vectorCache, clock }).store
      const dStore = createNamespaceAdapters({ namespace: 'ns_disabled', dbPool: pool, vectorCache, clock }).store

      expect((await aStore.getById('a-qual-1'))?.deprecated).toBe(true)
      expect((await bStore.getById('b-qual-1'))?.deprecated).toBe(true)
      expect((await dStore.getById('d-qual-1'))?.deprecated).toBe(false)
      expect(llmCalls).toBe(1) // Only ns_a's promo candidate hit LLM; ns_empty & ns_disabled skipped

      // Dry-run maintenance_runs row does NOT satisfy getLastRun({ excludeDryRun: true })
      const emptyCount = pool
        .getDb('ns_empty')
        .query<{ c: number }, []>('SELECT COUNT(*) AS c FROM maintenance_runs')
        .get()?.c
      expect(emptyCount).toBe(0)

      const bRunStore = new SqliteMaintenanceRunStore({
        namespace: 'ns_b',
        dbPool: pool,
        clock
      })
      expect(bRunStore.getLastRun({ excludeDryRun: true, fullOnly: true })).not.toBeNull()
    } finally {
      await scheduler.stop()
      pool.closeAll()
    }
  })

  it('stop() awaits in-flight manual runOnceForNamespace() so dbPool.closeAll() leaves openCount() at 0 and rejects post-stop runs', async () => {
    const root = makeTempDir()
    const now = 1_750_000_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    let markInLlm!: () => void
    const inLlmPromise = new Promise<void>(resolve => {
      markInLlm = resolve
    })
    let releaseLlm!: () => void
    const releaseLlmPromise = new Promise<void>(resolve => {
      releaseLlm = resolve
    })

    const llm: LlmTransport = {
      async complete() {
        markInLlm()
        await releaseLlmPromise
        return {
          text: '{"shouldPromote":false,"confidence":"low","reason":"no"}',
          usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
        }
      }
    }

    const scheduler = new MaintenanceScheduler({
      dbPool: pool,
      vectorCache,
      baseEmbedder: { dimensions: DIM, async embed() { return [] } },
      llm,
      clock
    })

    try {
      const adapters = createNamespaceAdapters({
        namespace: 'maint_race_ns',
        dbPool: pool,
        vectorCache,
        clock
      })
      await adapters.store.insert({
        id: 'race-promo-1',
        type: 'command',
        command: 'git status --short',
        exitCode: 0,
        outcome: 'success',
        context: { project: 'repo:app', cwd: '/srv/app', intent: 'check status' },
        scope: 'project',
        project: 'repo:app',
        timestamp: now - 1_000,
        successCount: 5,
        retrievalCount: 6,
        usageCount: 5,
        embedding: unitBasis(42)
      })

      const runPromise = scheduler.runOnceForNamespace('maint_race_ns', 'dashboard')
      await inLlmPromise

      let stopResolved = false
      const stopPromise = scheduler.stop().then(() => {
        stopResolved = true
      })

      // stop() must wait for the in-flight manual runOnceForNamespace()
      await Bun.sleep(25)
      expect(stopResolved).toBe(false)

      releaseLlm()
      await stopPromise
      expect(stopResolved).toBe(true)

      pool.closeAll()
      expect(pool.listOpenNamespaces()).toHaveLength(0)

      const runResult = await runPromise
      expect(runResult).toBeNull()
      await Bun.sleep(20)
      expect(pool.listOpenNamespaces()).toHaveLength(0)

      // Subsequent runOnceForNamespace() calls after stop() are no-ops and do not open SQLite
      const postStopResult = await scheduler.runOnceForNamespace('maint_race_ns', 'dashboard')
      expect(postStopResult).toBeNull()
      expect(pool.listOpenNamespaces()).toHaveLength(0)
    } finally {
      await scheduler.stop()
      pool.closeAll()
    }
  })

  it('enforces autoMaintenanceIntervalHours even when namespace is dirty, skips clean namespaces, clears cached API keys, aborts LLM on stop(), and prunes retention tables', async () => {
    const root = makeTempDir()
    const HOUR_MS = 60 * 60 * 1000
    const DAY_MS = 24 * HOUR_MS
    let now = 1_750_000_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    const embedKeys: Array<string | undefined> = []
    const baseEmbedder: EmbeddingClient = {
      dimensions: DIM,
      async embed(texts, options) {
        embedKeys.push(options?.apiKey)
        return texts.map(() => new Float32Array(unitBasis(77)))
      }
    }

    let llmCalls = 0
    const llm: LlmTransport = {
      async complete(req) {
        llmCalls += 1
        if (req.tools?.[0]?.name === 'emit_warning') {
          return {
            toolUse: {
              name: 'emit_warning',
              input: {
                warning: {
                  avoid: 'running raw cleanup',
                  useInstead: 'use guarded cleanup',
                  reason: 'repeated errors',
                  severity: 'warning'
                }
              }
            },
            usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
          }
        }
        return {
          text: '{"shouldPromote":false,"confidence":"low","reason":"no"}',
          usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
        }
      }
    }

    const scheduler = new MaintenanceScheduler({
      dbPool: pool,
      vectorCache,
      baseEmbedder,
      llm,
      defaultOpenRouterApiKey: 'sk-server-default',
      initialDelayMs: 10,
      intervalMs: 25,
      hasExplicitIntervalOverride: false, // production mode: respects 24h autoMaintenanceIntervalHours
      clock
    })

    try {
      const adapters = createNamespaceAdapters({
        namespace: 'cadence_ns',
        dbPool: pool,
        vectorCache,
        clock
      })
      await adapters.store.insert({
        id: 'cad-rec-1',
        type: 'command',
        command: 'rm -rf tmp/bad',
        exitCode: 1,
        outcome: 'failure',
        context: { project: 'repo:app', cwd: '/srv/app', intent: 'clean' },
        scope: 'project',
        project: 'repo:app',
        timestamp: now - 1_000,
        failureCount: 3,
        embedding: unitBasis(12)
      })

      // Seed aged retention rows (40 days old) + active session row that must survive
      const db = pool.getDb('cadence_ns')
      const oldTs = now - 40 * DAY_MS
      db.run(
        `INSERT INTO session_injections (
          session_id, provider, anchor_key, occurrence_idx, injected_text, memory_ids_json, compaction_epoch, created_at
        ) VALUES ('old-sess', 'anthropic', 'prompt:h1', 0, 'ctx', '["m1"]', 0, ?)`,
        oldTs
      )
      db.run(
        `INSERT INTO retrieval_telemetry (timestamp, pipeline, status, injected_count, total_ms, payload_json)
         VALUES (?, 'stage1', 'injected', 1, 5, '{}')`,
        oldTs
      )
      db.run(
        `INSERT INTO retrieval_events (id, type, timestamp) VALUES ('m1', 'command', ?)`,
        oldTs
      )
      db.run(
        `INSERT INTO token_usage_events (
          timestamp, source, model, input_tokens, output_tokens, cache_creation_input_tokens, cache_read_input_tokens
        ) VALUES (?, 'extraction', 'claude-sonnet-5-5', 10, 5, 0, 0)`,
        now - 120 * DAY_MS
      )

      // 1. Personal key cached via markDirty, then cleared via clearNamespaceApiKey -> falls back to default
      scheduler.markDirty('cadence_ns', 'sk-personal-revoked')
      scheduler.clearNamespaceApiKey('cadence_ns')
      // Passing default key to markDirty must never pin it into per-namespace cache
      scheduler.markDirty('cadence_ns', 'sk-server-default')

      // First run executes immediately (no prior run) and prunes aged retention rows
      const firstRun = await scheduler.runOnceForNamespace('cadence_ns', 'auto')
      expect(firstRun).not.toBeNull()
      expect(embedKeys).toEqual(['sk-server-default'])
      expect(db.query<{ c: number }, []>('SELECT COUNT(*) AS c FROM session_injections').get()?.c).toBe(0)
      expect(db.query<{ c: number }, []>('SELECT COUNT(*) AS c FROM retrieval_telemetry').get()?.c).toBe(0)
      expect(db.query<{ c: number }, []>('SELECT COUNT(*) AS c FROM retrieval_events').get()?.c).toBe(0)
      // Aged 120-day token_usage_events row is pruned while the new warning-synthesis event at `now` survives
      expect(
        db.query<{ c: number }, [number]>('SELECT COUNT(*) AS c FROM token_usage_events WHERE timestamp < ?').get(now)?.c
      ).toBe(0)
      expect(
        db.query<{ c: number }, [number]>('SELECT COUNT(*) AS c FROM token_usage_events WHERE timestamp = ?').get(now)?.c
      ).toBe(1)

      // 2. Mark dirty 1 hour later and run scheduler ticks -> MUST NOT bypass 24h cadence!
      now += HOUR_MS
      scheduler.markDirty('cadence_ns', 'sk-personal-active')
      scheduler.start()
      await Bun.sleep(90)

      const countRuns = () =>
        db.query<{ c: number }, []>('SELECT COUNT(*) AS c FROM maintenance_runs').get()?.c ?? 0
      expect(countRuns()).toBe(1)

      // 3. Advance past 24h -> dirty namespace now runs!
      now += 24 * HOUR_MS
      await Bun.sleep(90)
      expect(countRuns()).toBe(2)

      // 4. Advance another 25h WITHOUT dirtying or adding new records -> clean namespace skipped
      const llmCallsBeforeCleanWait = llmCalls
      now += 25 * HOUR_MS
      await Bun.sleep(90)
      expect(countRuns()).toBe(2)
      expect(llmCalls).toBe(llmCallsBeforeCleanWait)
    } finally {
      await scheduler.stop()
      pool.closeAll()
    }

    // 5. Verify stop() aborts in-flight LLM AbortSignal immediately
    const root2 = makeTempDir()
    const pool2 = new NamespaceDbPool({ dataDir: root2, clock })
    const cache2 = new VectorIndexCache({ dim: DIM, clock })
    let capturedSignal: AbortSignal | undefined
    let markStarted!: () => void
    const started = new Promise<void>(resolve => {
      markStarted = resolve
    })
    const abortAwareLlm: LlmTransport = {
      async complete(req) {
        capturedSignal = req.signal
        markStarted()
        return await new Promise((_resolve, reject) => {
          req.signal?.addEventListener('abort', () => reject(new Error('aborted by stop')))
        })
      }
    }
    const abortScheduler = new MaintenanceScheduler({
      dbPool: pool2,
      vectorCache: cache2,
      baseEmbedder: { dimensions: DIM, async embed() { return [] } },
      llm: abortAwareLlm,
      clock
    })
    try {
      const a = createNamespaceAdapters({ namespace: 'abort_ns', dbPool: pool2, vectorCache: cache2, clock })
      await a.store.insert({
        id: 'abort-promo-1',
        type: 'command',
        command: 'git log -n 5',
        exitCode: 0,
        outcome: 'success',
        context: { project: 'repo:app', cwd: '/srv/app', intent: 'log' },
        scope: 'project',
        project: 'repo:app',
        timestamp: now,
        successCount: 5,
        retrievalCount: 5,
        usageCount: 5,
        embedding: unitBasis(5)
      })
      const runP = abortScheduler.runOnceForNamespace('abort_ns', 'dashboard')
      await started
      expect(capturedSignal?.aborted).toBe(false)
      await abortScheduler.stop()
      expect(capturedSignal?.aborted).toBe(true)
      expect(await runP).toBeNull()
    } finally {
      await abortScheduler.stop()
      pool2.closeAll()
    }
  })

  it('yields to the macrotask queue during multi-hundred-record maintenance vector scans so /prepare timers fire (Bug #2)', async () => {
    const root = makeTempDir()
    const now = 1_750_000_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    const llm: LlmTransport = {
      async complete() {
        return {
          text: '{"shouldPromote":false,"confidence":"low","reason":"no"}',
          usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
        }
      }
    }

    const scheduler = new MaintenanceScheduler({
      dbPool: pool,
      vectorCache,
      baseEmbedder: { dimensions: DIM, async embed() { return [] } },
      llm,
      clock
    })

    try {
      const db = pool.getDb('yield_scan_ns')
      // Seed 450 orthogonal records so consolidation, cross-type-consolidation, conflict-resolution,
      // and currentness-check run hundreds of vectorSearchSimilar / findSimilarToRecord scans
      // without invoking LLM calls, exercising the synchronous brute-force vector scan loop.
      const rows = Array.from({ length: 450 }, (_, i) => ({
        record: {
          id: `yield-rec-${i}`,
          type: 'discovery' as const,
          what: `Orthogonal architectural fact number ${i} for event loop yield verification`,
          where: `src/mod-${i}.ts`,
          evidence: 'verified',
          confidence: 'verified' as const,
          scope: 'project' as const,
          project: 'repo:yield',
          timestamp: now - 10_000 - i,
          embedding: unitBasis(i % DIM)
        }
      }))
      insertPreparedMemoryBatch(db, rows, { embeddingDim: DIM, nowMs: now })

      let macrotaskTicksDuringRun = 0
      let finished = false
      const scheduleTick = (): void => {
        if (finished) return
        setTimeout(() => {
          if (finished) return
          macrotaskTicksDuringRun += 1
          scheduleTick()
        }, 0)
      }

      scheduleTick()
      const run = await scheduler.runOnceForNamespace('yield_scan_ns', 'auto')
      finished = true

      expect(run).not.toBeNull()
      expect(run!.hasErrors).toBe(false)
      expect(macrotaskTicksDuringRun).toBeGreaterThanOrEqual(2)
    } finally {
      await scheduler.stop()
      pool.closeAll()
    }
  })

  it('preserves dirtyNamespaces and does not suppress 24h retry when ALL maintenance operations fail, runs 24h retention even when autoMaintenance is disabled, and reads shared NamespaceApiKeyRegistry', async () => {
    const root = makeTempDir()
    const HOUR_MS = 60 * 60 * 1000
    const DAY_MS = 24 * HOUR_MS
    let now = 1_800_000_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    const apiKeyRegistry = new NamespaceApiKeyRegistry()

    const embedKeys: Array<string | undefined> = []
    const baseEmbedder: EmbeddingClient = {
      dimensions: DIM,
      async embed(texts, options) {
        embedKeys.push(options?.apiKey)
        return texts.map(() => new Float32Array(unitBasis(88)))
      }
    }

    const llm: LlmTransport = {
      async complete(req) {
        if (req.tools?.[0]?.name === 'emit_warning') {
          return {
            toolUse: {
              name: 'emit_warning',
              input: {
                warning: {
                  avoid: 'avoid raw rm',
                  useInstead: 'use guarded rm',
                  reason: 'failures',
                  severity: 'warning'
                }
              }
            },
            usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
          }
        }
        return {
          text: '{"shouldPromote":false,"confidence":"low","reason":"no"}',
          usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
        }
      }
    }

    try {
      // 1. All operations fail -> dirtyNamespaces kept & no successful lastRun suppressing 24h retry
      const failAdapters = createNamespaceAdapters({
        namespace: 'all_fail_ns',
        dbPool: pool,
        vectorCache,
        clock
      })
      await failAdapters.store.insert({
        id: 'af-1',
        type: 'command',
        command: 'rm -rf tmp/fail',
        exitCode: 1,
        outcome: 'failure',
        context: { project: 'repo:app', cwd: '/srv/app', intent: 'clean' },
        scope: 'project',
        project: 'repo:app',
        timestamp: now - 1000,
        failureCount: 4,
        embedding: unitBasis(15)
      })

      let failMemorySelects = true
      const failDb = pool.getDb('all_fail_ns')
      const origQuery = failDb.query.bind(failDb)
      failDb.query = ((sql: string, ...rest: unknown[]) => {
        if (
          failMemorySelects
          && sql.includes('FROM memories')
          && !sql.includes('COUNT(*) AS c FROM memories')
        ) {
          throw new Error('simulated transient storage fault')
        }
        return (origQuery as (...args: unknown[]) => unknown)(sql, ...rest)
      }) as typeof failDb.query

      // Shared NamespaceApiKeyRegistry: claude-code sets key, keyless codex clears its own userId
      apiKeyRegistry.setUserKey('all_fail_ns', 'claude-code', 'sk-or-cc-shared')
      apiKeyRegistry.clearUserKey('all_fail_ns', 'codex')

      const scheduler = new MaintenanceScheduler({
        dbPool: pool,
        vectorCache,
        baseEmbedder,
        llm,
        apiKeyRegistry,
        defaultOpenRouterApiKey: 'sk-server-fallback',
        initialDelayMs: 10,
        intervalMs: 25,
        hasExplicitIntervalOverride: false,
        clock
      })

      try {
        scheduler.markDirty('all_fail_ns')
        const failedRun = await scheduler.runOnceForNamespace('all_fail_ns', 'auto')
        expect(failedRun).not.toBeNull()
        expect(failedRun!.hasErrors).toBe(true)
        expect(failedRun!.summary.operationsFailed).toBe(SERVER_MAINTENANCE_OPERATIONS.length)

        // Must NOT have recorded a successful lastRun that suppresses retry for 24h
        const runStore = new SqliteMaintenanceRunStore({
          namespace: 'all_fail_ns',
          dbPool: pool,
          clock
        })
        expect(runStore.getLastRun({ excludeDryRun: true, fullOnly: true })).toBeNull()

        // 2. Also seed a namespace with autoMaintenance disabled (autoMaintenanceIntervalHours: 0)
        // and verify scheduled tick STILL runs 24h retention pruning (including aged pruned active_sessions)!
        const disabledAdapters = createNamespaceAdapters({
          namespace: 'disabled_retention_ns',
          dbPool: pool,
          vectorCache,
          clock
        })
        disabledAdapters.settingsStore.saveSettings({ autoMaintenanceIntervalHours: 0 })
        await disabledAdapters.store.insert({
          id: 'dis-qual-1',
          type: 'discovery',
          what: '[Tool Result] untouched quality artifact',
          where: 'x',
          evidence: 'y',
          confidence: 'tentative',
          scope: 'project',
          project: 'repo:dis',
          timestamp: now,
          embedding: unitBasis(22)
        })
        const disDb = pool.getDb('disabled_retention_ns')
        const disObserver = new SqliteSessionObserverStore({
          namespace: 'disabled_retention_ns',
          dbPool: pool,
          clock
        })
        const oldSessionTs = now - 30 * HOUR_MS
        disObserver.appendEvents({
          sessionId: 'old-pruned-sess',
          provider: 'anthropic',
          events: [{ type: 'user', text: 'old', timestampMs: oldSessionTs }],
          nowMs: oldSessionTs
        })
        disObserver.pruneIdleSessionRetainingWatermark('old-pruned-sess', oldSessionTs, 'anthropic')
        disDb.run(
          `INSERT INTO retrieval_telemetry (timestamp, pipeline, status, injected_count, total_ms, payload_json)
           VALUES (?, 'stage1', 'injected', 1, 5, '{}')`,
          now - 40 * DAY_MS
        )

        // Clear fault and advance only 1 hour (< 24h!) -> scheduled tick MUST retry all_fail_ns
        // AND prune disabled_retention_ns without running maintenance on disabled_retention_ns!
        failMemorySelects = false
        now += HOUR_MS
        scheduler.start()
        await Bun.sleep(100)

        expect(runStore.getLastRun({ excludeDryRun: true, fullOnly: true })).not.toBeNull()
        expect(embedKeys).toEqual(['sk-or-cc-shared'])

        // Disabled namespace: maintenance did NOT run, but aged telemetry & >24h pruned session WERE deleted!
        expect((await disabledAdapters.store.getById('dis-qual-1'))?.deprecated).toBe(false)
        const queryDisabledCount = (table: string): number =>
          pool
            .getDb('disabled_retention_ns')
            .query<{ c: number }, []>(`SELECT COUNT(*) AS c FROM ${table}`)
            .get()?.c ?? -1
        expect(queryDisabledCount('retrieval_telemetry')).toBe(0)
        expect(queryDisabledCount('active_sessions')).toBe(0)

        // Insert another aged telemetry row 1h later -> NOT pruned until 24h retention cadence elapses
        pool.getDb('disabled_retention_ns').run(
          `INSERT INTO retrieval_telemetry (timestamp, pipeline, status, injected_count, total_ms, payload_json)
           VALUES (?, 'stage1', 'injected', 1, 5, '{}')`,
          now - 40 * DAY_MS
        )
        now += HOUR_MS
        await Bun.sleep(60)
        expect(queryDisabledCount('retrieval_telemetry')).toBe(1)

        // Advance past 24h retention cadence -> pruned!
        now += 24 * HOUR_MS
        await Bun.sleep(80)
        expect(queryDisabledCount('retrieval_telemetry')).toBe(0)
      } finally {
        await scheduler.stop()
      }
    } finally {
      pool.closeAll()
    }
  })

  it('sanitizes API keys, Bearer tokens, absolute paths, and SQLITE_* codes in persisted maintenance results[].error (P1-3)', async () => {
    const root = makeTempDir()
    const now = 1_764_500_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    const secretKey = 'sk-or-v1-maintsecret123456'

    try {
      const ns = 'maint_sanitize_ns'
      const adapters = createNamespaceAdapters({
        namespace: ns,
        dbPool: pool,
        vectorCache,
        clock
      })
      await adapters.store.insert({
        id: 'ms-1',
        type: 'discovery',
        what: 'Discovery A for consolidation',
        where: 'a.ts',
        evidence: 'verified',
        confidence: 'verified',
        scope: 'project',
        project: 'repo:san',
        timestamp: now - 10_000,
        embedding: unitBasis(3)
      })
      await adapters.store.insert({
        id: 'ms-2',
        type: 'discovery',
        what: 'Discovery B for consolidation',
        where: 'a.ts',
        evidence: 'verified',
        confidence: 'verified',
        scope: 'project',
        project: 'repo:san',
        timestamp: now - 9_000,
        embedding: unitBasis(3)
      })

      // Fault storage queries inside operation runners with secret + path + SQLITE_* errors
      const db = pool.getDb(ns)
      const origQuery = db.query.bind(db)
      let faultCall = 0
      db.query = ((sql: string) => {
        if (sql.includes('FROM memories') && !sql.includes('SELECT COUNT(*) AS c FROM memories')) {
          faultCall += 1
          if (faultCall % 2 === 1) {
            throw new Error(`Upstream failed with ${secretKey} Bearer secret_bearer_999 at /home/luthriel/keys.json`)
          }
          throw new Error('SQLITE_BUSY: database is locked at /srv/db/test.db')
        }
        return origQuery(sql)
      }) as typeof db.query

      const scheduler = new MaintenanceScheduler({
        dbPool: pool,
        vectorCache,
        baseEmbedder: {
          dimensions: DIM,
          async embed(texts) {
            return texts.map(() => new Float32Array(unitBasis(3)))
          }
        },
        llm: {
          async complete() {
            return {
              text: '{}',
              usage: { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
              stopReason: 'end_turn'
            }
          }
        },
        clock,
        logger: { info: () => {}, warn: () => {}, error: () => {} }
      })

      try {
        const run = await scheduler.runOnceForNamespace(ns, 'dashboard', {
          dryRun: true,
          openRouterApiKey: secretKey
        })
        expect(run).not.toBeNull()
        const errored = run!.results.filter(r => typeof r.error === 'string' && r.error.length > 0)
        expect(errored.length).toBeGreaterThan(0)
        expect(errored.some(r => r.error === 'Storage operation failed')).toBe(true)
        expect(errored.some(r => r.error?.includes('[REDACTED]') && r.error?.includes('[path]'))).toBe(true)
        for (const opRes of errored) {
          expect(opRes.error).not.toContain(secretKey)
          expect(opRes.error).not.toContain('secret_bearer_999')
          expect(opRes.error).not.toContain('/home/luthriel')
          expect(opRes.error).not.toContain('/srv/db')
          expect(opRes.error).not.toContain('SQLITE_')
        }
      } finally {
        await scheduler.stop()
      }
    } finally {
      pool.closeAll()
    }
  })

  it('persists hasErrors=false for explicit refusals', () => assertMaintenanceRunErrorPersistence(false))
  it('persists hasErrors=true for retryable transport failures', () => assertMaintenanceRunErrorPersistence(true))

  async function assertMaintenanceRunErrorPersistence(hasErrors: boolean) {
    const root = makeTempDir()
    const now = 6_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    const ns = 'item_err_ns'

    try {
      const adapters = createNamespaceAdapters({
        namespace: ns,
        dbPool: pool,
        vectorCache,
        embeddingDim: DIM,
        clock
      })
      const sharedVec = unitBasis(4)
      await adapters.store.insert({
        id: 'dup-rec-1',
        type: 'discovery',
        scope: 'project',
        project: 'repo:err-app',
        what: 'Voice gate threshold is 0.20 calibrated on recorded audio',
        where: 'voice-gate.py',
        evidence: 'Measured on recordings',
        confidence: 'verified',
        timestamp: now - 10_000,
        embedding: sharedVec
      })
      await adapters.store.insert({
        id: 'dup-rec-2',
        type: 'discovery',
        scope: 'project',
        project: 'repo:err-app',
        what: 'Voice gate threshold is 0.20 based on recorded session audio',
        where: 'voice-gate.py',
        evidence: 'Measured on live session',
        confidence: 'verified',
        timestamp: now - 5_000,
        embedding: sharedVec
      })

      const scheduler = new MaintenanceScheduler({
        dbPool: pool,
        vectorCache,
        baseEmbedder: {
          dimensions: DIM,
          async embed(texts) {
            return texts.map(() => new Float32Array(sharedVec))
          }
        },
        llm: {
          async complete() {
            if (hasErrors) throw new Error('Anthropic proxy HTTP 503: No tokens available in pool')
            return {
              stopReason: 'refusal',
              usage: { inputTokens: 10, outputTokens: 2, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
            }
          }
        },
        clock,
        logger: { info: () => {}, warn: () => {}, error: () => {} }
      })

      try {
        const run = await scheduler.runOnceForNamespace(ns, 'auto', {
          dryRun: false
        })
        expect(run).not.toBeNull()
        const consolidation = run!.results.find(r => r.operation === 'consolidation')
        expect(consolidation?.summary).toMatchObject({ refused: Number(!hasErrors), errors: Number(hasErrors) })
        expect(run!.hasErrors).toBe(hasErrors)

        const persistedRow = pool
          .getDb(ns)
          .query<{ has_errors: number }, [string]>('SELECT has_errors FROM maintenance_runs WHERE run_id = ?')
          .get(run!.runId)
        expect(persistedRow?.has_errors).toBe(Number(hasErrors))
      } finally {
        await scheduler.stop()
      }
    } finally {
      pool.closeAll()
    }
  }
})
