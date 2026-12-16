import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { Database } from 'bun:sqlite'
import { afterEach, describe, expect, it } from 'bun:test'
import {
  DAY_MS,
  DEFAULT_SERVER_EMBEDDING_DIM,
  startOfDayUtc,
  toDateKeyUtc,
  type CommandRecord,
  type DiscoveryRecord,
  type EmbeddingClient,
  type ErrorRecord,
  type ExtractionRun,
  type LlmTransport,
  type MaintenanceRun,
  type ProcedureRecord,
  type WarningRecord
} from '@claude-memory/core'
import { NamespaceDbPool, resolveNamespaceDbPath } from '../src/db.js'
import { MaintenanceScheduler } from '../src/maintenance-scheduler.js'
import { handlePrepareRoute } from '../src/prepare-handler.js'
import { SessionObserver } from '../src/session-observer.js'
import {
  applyAutoSessionVerdicts,
  buildExtractionWarnings,
  collectExtractionWarnings,
  extractHumanPromptPreview,
  formatFailureTriggerPreview,
  formatMeRecordPayload,
  formatReadableMemory,
  getExtractionRunDetail,
  getMemoryOverview,
  getSessionDetail,
  listDistinctMemoryProjects,
  listExtractionRuns,
  listMaintenanceRuns,
  listSessions,
  recordCompactionInSessionHistory,
  recordExtractionInSessionHistory,
  recordObservedSessionActivity,
  recordSessionInjectionEvent,
  sanitizePreviewText,
  setManualSessionVerdict,
  stripTypePrefix,
  truncateAtWord,
  upsertDailyStatsSnapshot,
  type CounterIncrementStore
} from '../src/sqlite-analytics.js'
import {
  SqliteExtractionRunStore,
  SqliteMaintenanceRunStore,
  SqliteSessionObserverStore,
  createNamespaceAdapters,
  createSqliteSessionInjectionRepo
} from '../src/store-adapter.js'
import { SessionInjectionStore } from '../src/turn-injector.js'
import { VectorIndexCache } from '../src/vector-index.js'

const DIM = DEFAULT_SERVER_EMBEDDING_DIM
const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cm-proxy-analytics-test-'))
  tempDirs.push(dir)
  return dir
}

function unitBasis(index: number, secondary?: number, weight = 0.05): number[] {
  const vec = new Array<number>(DIM).fill(0)
  vec[index % DIM] = 1
  if (secondary !== undefined) vec[secondary % DIM] += weight
  let norm = 0
  for (let i = 0; i < DIM; i += 1) norm += vec[i]! * vec[i]!
  norm = Math.sqrt(norm)
  return vec.map(v => v / norm)
}

function makeFakeEmbedder(basisIndex = 1): EmbeddingClient {
  return {
    dimensions: DIM,
    async embed(texts) {
      return texts.map(() => new Float32Array(unitBasis(basisIndex)))
    }
  }
}

const silentLogger = {
  info: () => {},
  warn: () => {},
  error: () => {}
}

function createHarness(namespace: string, now: number) {
  const root = makeTempDir()
  const clock = { now: () => now }
  const pool = new NamespaceDbPool({ dataDir: root, clock })
  const vectorCache = new VectorIndexCache({ dim: DIM, clock })
  const adapters = createNamespaceAdapters({
    namespace,
    dbPool: pool,
    vectorCache,
    embedder: makeFakeEmbedder(1),
    clock
  })
  const db = pool.getDb(namespace)
  return { root, clock, pool, vectorCache, adapters, db }
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

describe('analytics/verdicts — synchronous atomicity, rollback, and vector cache refresh', () => {
  it('enforces manual & auto verdict transitions (override, clear, idempotency, clamp, not_found, ambiguity)', async () => {
    const now = 1_764_000_000_000
    const { pool, adapters, db } = createHarness('verdict_atomicity', now)

    try {
      const recA: DiscoveryRecord = {
        id: 'mem-a',
        type: 'discovery',
        what: 'Use tx.immediate() for verdict counter updates',
        where: 'analytics/verdicts.ts',
        evidence: 'Prevents write races',
        confidence: 'verified',
        scope: 'project',
        project: 'claude-memory',
        timestamp: now - 5_000,
        retrievalCount: 2,
        usageCount: 0,
        embedding: unitBasis(1)
      }
      const recB: DiscoveryRecord = {
        id: 'mem-b',
        type: 'discovery',
        what: 'Always count totalTokens as input + output only',
        where: 'analytics/queries.ts',
        evidence: 'Cache fields are subsets of input',
        confidence: 'verified',
        scope: 'project',
        project: 'claude-memory',
        timestamp: now - 4_000,
        retrievalCount: 1,
        usageCount: 0,
        embedding: unitBasis(2)
      }
      await adapters.store.insert(recA)
      await adapters.store.insert(recB)

      recordSessionInjectionEvent(db, {
        sessionId: 'sess-v1',
        provider: 'anthropic',
        compactionEpoch: 0,
        project: 'claude-memory',
        cwd: '/repo/cm',
        kind: 'prompt',
        status: 'injected',
        pipeline: 'stage2-rerank',
        triggerPreview: 'Explain verdict atomicity',
        injectedCount: 2,
        contextChars: 240,
        totalMs: 120,
        matches: [
          { id: 'mem-a', type: 'discovery', snippet: recA.what, similarity: 0.91, score: 0.94, keywordMatch: true },
          { id: 'mem-b', type: 'discovery', snippet: recB.what, similarity: 0.77, score: 0.80, keywordMatch: false }
        ],
        nowMs: now - 3_000
      })

      // 1. Manual thumbs-up BEFORE auto-rating (sync!)
      const r1 = setManualSessionVerdict({
        db,
        store: adapters.store,
        sessionId: 'sess-v1',
        memoryId: 'mem-a',
        verdict: 'helpful',
        nowMs: now - 2_000
      })
      expect(r1.ok).toBe(true)
      if (!r1.ok) throw new Error('expected ok')
      expect(r1.provider).toBe('anthropic')
      expect(r1.usageDelta).toBe(1)
      expect(r1.effectiveVerdict).toBe('helpful')
      expect(r1.sessionCounts).toEqual({ helpfulCount: 1, unhelpfulCount: 0, ratedCount: 1 })
      expect(r1.recordStats).toEqual({ retrievalCount: 2, usageCount: 1, usageRatio: 0.5 })

      // Re-voting same verdict is strictly idempotent
      const r1Repeat = setManualSessionVerdict({
        db,
        store: adapters.store,
        sessionId: 'sess-v1',
        memoryId: 'mem-a',
        verdict: 'helpful',
        nowMs: now - 1_900
      })
      expect(r1Repeat.ok).toBe(true)
      if (!r1Repeat.ok) throw new Error('expected ok')
      expect(r1Repeat.usageDelta).toBe(0)
      expect(r1Repeat.recordStats?.usageCount).toBe(1)

      // 2. Manual thumbs-down BEFORE auto-rating
      const r2 = setManualSessionVerdict({
        db,
        store: adapters.store,
        sessionId: 'sess-v1',
        memoryId: 'mem-b',
        verdict: 'unhelpful',
        nowMs: now - 1_800
      })
      expect(r2.ok).toBe(true)
      if (!r2.ok) throw new Error('expected ok')
      expect(r2.usageDelta).toBe(0)
      expect(r2.sessionCounts).toEqual({ helpfulCount: 1, unhelpfulCount: 1, ratedCount: 2 })

      // 3. Auto-rating marks both helpful -> mem-a already counted, mem-b manual override wins
      const autoRes = applyAutoSessionVerdicts({
        db,
        store: adapters.store,
        sessionId: 'sess-v1',
        provider: 'anthropic',
        project: 'claude-memory',
        memories: [
          { id: 'mem-a', snippet: recA.what, injectedAt: now - 3_000 },
          { id: 'mem-b', snippet: recB.what, injectedAt: now - 3_000 }
        ],
        helpfulIds: new Set(['mem-a', 'mem-b']),
        ratedAt: now - 1_000
      })
      expect(autoRes.updatedCount).toBe(2)
      expect(autoRes.usageDeltasApplied).toBe(0)
      expect((await adapters.store.getById('mem-a'))?.usageCount).toBe(1)
      expect((await adapters.store.getById('mem-b'))?.usageCount).toBe(0)

      // 4. Clearing manual override on mem-b falls back to auto_verdict='helpful' -> +1
      const r3 = setManualSessionVerdict({
        db,
        store: adapters.store,
        sessionId: 'sess-v1',
        memoryId: 'mem-b',
        verdict: null,
        nowMs: now - 500
      })
      expect(r3.ok).toBe(true)
      if (!r3.ok) throw new Error('expected ok')
      expect(r3.autoVerdict).toBe('helpful')
      expect(r3.userVerdict).toBeNull()
      expect(r3.effectiveVerdict).toBe('helpful')
      expect(r3.usageDelta).toBe(1)
      expect(r3.recordStats?.usageCount).toBe(1)
      expect(r3.sessionCounts).toEqual({ helpfulCount: 2, unhelpfulCount: 0, ratedCount: 2 })

      // 5. Override mem-a helpful -> unhelpful -> decrements back to 0
      const r4 = setManualSessionVerdict({
        db,
        store: adapters.store,
        sessionId: 'sess-v1',
        memoryId: 'mem-a',
        verdict: 'unhelpful',
        nowMs: now - 200
      })
      expect(r4.ok).toBe(true)
      if (!r4.ok) throw new Error('expected ok')
      expect(r4.usageDelta).toBe(-1)
      expect(r4.recordStats?.usageCount).toBe(0)
      expect(r4.sessionCounts).toEqual({ helpfulCount: 1, unhelpfulCount: 1, ratedCount: 2 })

      // 6. Missing verdict -> not_found
      const missing = setManualSessionVerdict({
        db,
        store: adapters.store,
        sessionId: 'sess-v1',
        memoryId: 'mem-nonexistent',
        verdict: 'helpful',
        nowMs: now
      })
      expect(missing.ok).toBe(false)
      if (!missing.ok) expect(missing.code).toBe('not_found')

      // 7. Ambiguous provider across anthropic & openai
      recordSessionInjectionEvent(db, {
        sessionId: 'sess-v1',
        provider: 'openai',
        compactionEpoch: 0,
        project: 'claude-memory',
        kind: 'prompt',
        status: 'injected',
        pipeline: 'legacy',
        triggerPreview: 'Codex turn',
        injectedCount: 1,
        contextChars: 80,
        totalMs: 45,
        matches: [{ id: 'mem-a', type: 'discovery', snippet: recA.what, similarity: 0.88, score: 0.9 }],
        nowMs: now - 100
      })
      const ambig = setManualSessionVerdict({
        db,
        store: adapters.store,
        sessionId: 'sess-v1',
        memoryId: 'mem-a',
        verdict: 'helpful',
        nowMs: now
      })
      expect(ambig.ok).toBe(false)
      if (!ambig.ok) expect(ambig.code).toBe('ambiguous_provider')

      const disambig = setManualSessionVerdict({
        db,
        store: adapters.store,
        sessionId: 'sess-v1',
        provider: 'openai',
        memoryId: 'mem-a',
        verdict: 'helpful',
        nowMs: now
      })
      expect(disambig.ok).toBe(true)
      if (disambig.ok) {
        expect(disambig.provider).toBe('openai')
        expect(disambig.usageDelta).toBe(1)
        expect(disambig.recordStats?.usageCount).toBe(1)
      }
    } finally {
      pool.closeAll()
    }
  })

  it('rolls back verdict rows and session_history counts cleanly when incrementCountersInTx throws (P1-1)', async () => {
    const now = 1_764_000_000_000
    const { root, pool, adapters, db } = createHarness('verdict_rollback', now)

    try {
      await adapters.store.insert({
        id: 'mem-rb',
        type: 'discovery',
        what: 'Transactional rollback test record',
        where: 'verdicts.ts',
        evidence: 'verified',
        confidence: 'verified',
        scope: 'project',
        project: 'claude-memory',
        timestamp: now - 5_000,
        retrievalCount: 1,
        usageCount: 0,
        embedding: unitBasis(1)
      })

      recordSessionInjectionEvent(db, {
        sessionId: 'sess-rb',
        provider: 'anthropic',
        compactionEpoch: 0,
        project: 'claude-memory',
        kind: 'prompt',
        status: 'injected',
        pipeline: 'legacy',
        triggerPreview: 'Rollback test',
        injectedCount: 1,
        contextChars: 100,
        totalMs: 25,
        matches: [{ id: 'mem-rb', type: 'discovery', snippet: 'Rollback record' }],
        nowMs: now - 3_000
      })

      let refreshCalls = 0
      const failingStore: CounterIncrementStore = {
        incrementCountersInTx() {
          throw new Error('Simulated counter write failure')
        },
        refreshVectorCacheMetadataForActiveIds() {
          refreshCalls += 1
        }
      }

      // 1. Manual verdict throw -> rolls back user_verdict, usage_counted, and session_history!
      expect(() =>
        setManualSessionVerdict({
          db,
          store: failingStore,
          sessionId: 'sess-rb',
          provider: 'anthropic',
          memoryId: 'mem-rb',
          verdict: 'helpful',
          nowMs: now - 2_000
        })
      ).toThrow('Simulated counter write failure')

      expect(refreshCalls).toBe(0)
      const verdictAfterManual = db
        .query<{ user_verdict: string | null; auto_verdict: string | null; usage_counted: number }, []>(
          `SELECT user_verdict, auto_verdict, usage_counted FROM session_memory_verdicts WHERE session_id = 'sess-rb' AND memory_id = 'mem-rb'`
        )
        .get()
      expect(verdictAfterManual).toEqual({ user_verdict: null, auto_verdict: null, usage_counted: 0 })
      const histAfterManual = db
        .query<{ helpful_count: number; rated_count: number }, []>(
          `SELECT helpful_count, rated_count FROM session_history WHERE session_id = 'sess-rb'`
        )
        .get()
      expect(histAfterManual).toEqual({ helpful_count: 0, rated_count: 0 })

      // 2. Auto verdict throw -> rolls back auto_verdict, usage_counted, and session_history!
      expect(() =>
        applyAutoSessionVerdicts({
          db,
          store: failingStore,
          sessionId: 'sess-rb',
          provider: 'anthropic',
          project: 'claude-memory',
          memories: [{ id: 'mem-rb', snippet: 'Rollback record', injectedAt: now - 3_000 }],
          helpfulIds: new Set(['mem-rb']),
          ratedAt: now - 1_000
        })
      ).toThrow('Simulated counter write failure')

      expect(refreshCalls).toBe(0)
      const verdictAfterAuto = db
        .query<{ user_verdict: string | null; auto_verdict: string | null; usage_counted: number }, []>(
          `SELECT user_verdict, auto_verdict, usage_counted FROM session_memory_verdicts WHERE session_id = 'sess-rb' AND memory_id = 'mem-rb'`
        )
        .get()
      expect(verdictAfterAuto).toEqual({ user_verdict: null, auto_verdict: null, usage_counted: 0 })
      const histAfterAuto = db
        .query<{ helpful_count: number; rated_count: number }, []>(
          `SELECT helpful_count, rated_count FROM session_history WHERE session_id = 'sess-rb'`
        )
        .get()
      expect(histAfterAuto).toEqual({ helpful_count: 0, rated_count: 0 })

      // 3. Succeeding call refreshes vector cache metadata strictly AFTER commit
      const observedRefreshIds: string[] = []
      const dbPath = resolveNamespaceDbPath(root, 'verdict_rollback')
      const observingStore: CounterIncrementStore = {
        incrementCountersInTx(txDb, deltas) {
          return adapters.store.incrementCountersInTx(txDb, deltas)
        },
        refreshVectorCacheMetadataForActiveIds(txDb, ids) {
          // Verify transaction is ALREADY COMMITTED by reading usage_count from an independent read-only connection
          const reader = new Database(dbPath, { readonly: true })
          try {
            const committed = reader
              .query<{ usage_count: number }, []>(`SELECT usage_count FROM memories WHERE id = 'mem-rb'`)
              .get()
            expect(committed?.usage_count).toBe(1)
          } finally {
            reader.close(false)
          }
          observedRefreshIds.push(...ids)
          adapters.store.refreshVectorCacheMetadataForActiveIds(txDb, ids)
        }
      }
      const okRes = setManualSessionVerdict({
        db,
        store: observingStore,
        sessionId: 'sess-rb',
        provider: 'anthropic',
        memoryId: 'mem-rb',
        verdict: 'helpful',
        nowMs: now
      })
      expect(okRes.ok).toBe(true)
      expect(observedRefreshIds).toEqual(['mem-rb'])
    } finally {
      pool.closeAll()
    }
  })

  it('does NOT bump session_history.last_activity_at during background extraction or auto-rating (P2)', async () => {
    const now = 1_764_000_000_000
    const { pool, adapters, db } = createHarness('no_bump_activity', now)

    try {
      await adapters.store.insert({
        id: 'mem-nb',
        type: 'discovery',
        what: 'No bump memory',
        where: 'writes.ts',
        evidence: 'verified',
        confidence: 'verified',
        scope: 'project',
        project: 'claude-memory',
        timestamp: now - 10_000,
        embedding: unitBasis(1)
      })

      const initialActivity = now - 3_600_000 // 1 hour ago
      recordSessionInjectionEvent(db, {
        sessionId: 'sess-nb',
        provider: 'anthropic',
        compactionEpoch: 0,
        project: 'claude-memory',
        kind: 'prompt',
        status: 'injected',
        pipeline: 'legacy',
        triggerPreview: 'Initial user prompt',
        injectedCount: 1,
        contextChars: 80,
        totalMs: 30,
        matches: [{ id: 'mem-nb', type: 'discovery', snippet: 'No bump memory' }],
        nowMs: initialActivity
      })

      // Auto-rating runs 1 hour later -> last_activity_at MUST stay at initialActivity!
      applyAutoSessionVerdicts({
        db,
        store: adapters.store,
        sessionId: 'sess-nb',
        provider: 'anthropic',
        project: 'claude-memory',
        memories: [{ id: 'mem-nb', snippet: 'No bump memory', injectedAt: initialActivity }],
        helpfulIds: new Set(['mem-nb']),
        ratedAt: now
      })

      // Background extraction finishes 1 hour later -> last_activity_at MUST stay at initialActivity!
      recordExtractionInSessionHistory(db, {
        sessionId: 'sess-nb',
        provider: 'anthropic',
        project: 'claude-memory',
        extractedCountDelta: 2,
        timestamp: now + 5_000,
        succeeded: true
      })

      const hist = db
        .query<{ last_activity_at: number; last_extracted_at: number | null; extracted_count: number }, []>(
          `SELECT last_activity_at, last_extracted_at, extracted_count FROM session_history WHERE session_id = 'sess-nb'`
        )
        .get()
      expect(hist).toEqual({
        last_activity_at: initialActivity,
        last_extracted_at: now + 5_000,
        extracted_count: 2
      })
    } finally {
      pool.closeAll()
    }
  })
})

describe('analytics/queries — Overview KPIs, SQL timeseries, and P1-4 helpfulness consistency', () => {
  it('builds Overview with strict input+output tokens, single-pass estimated days, storeStats reuse, and consistent per-day helpfulnessRate (P1-2 & P1-4)', async () => {
    const now = Date.UTC(2026, 10, 25, 14, 0, 0)
    const { pool, clock, adapters, db } = createHarness('overview_ns', now)

    try {
      const memOld: DiscoveryRecord = {
        id: 'mem-old',
        type: 'discovery',
        what: 'Use bun:sqlite tx.immediate() for atomic multi-table updates',
        historyPreview: { topic: 'SQLite transactions', detail: 'Update related tables together.' },
        where: 'packages/proxy-server',
        evidence: 'verified',
        confidence: 'verified',
        scope: 'project',
        project: 'claude-memory',
        timestamp: now - 4 * DAY_MS,
        retrievalCount: 10,
        usageCount: 8,
        lastUsed: now - 1_000,
        embedding: unitBasis(1)
      }
      const memDep: ErrorRecord = {
        id: 'mem-dep',
        type: 'error',
        errorText: 'Legacy v2 schema error',
        errorType: 'schema',
        resolution: 'Upgrade to v4',
        context: { project: 'ai-proxy' },
        scope: 'project',
        project: 'ai-proxy',
        timestamp: now - 3 * DAY_MS,
        deprecated: true,
        deprecatedAt: now - 1 * DAY_MS,
        deprecatedReason: 'Superseded by v4 migration',
        embedding: unitBasis(2)
      }
      const memNew: CommandRecord = {
        id: 'mem-new',
        type: 'command',
        command: 'bun test packages/proxy-server/tests/',
        exitCode: 0,
        context: { project: '', cwd: '/tmp', intent: 'Run server test suite' },
        outcome: 'success',
        scope: 'global',
        timestamp: now - 2 * 60 * 60 * 1000,
        retrievalCount: 4,
        usageCount: 2,
        lastUsed: now - 500,
        embedding: unitBasis(3)
      }
      await adapters.store.insert(memOld)
      await adapters.store.insert(memDep)
      await adapters.store.insert(memNew)

      recordSessionInjectionEvent(db, {
        sessionId: 'sess-cc',
        provider: 'anthropic',
        compactionEpoch: 0,
        project: 'claude-memory',
        kind: 'prompt',
        status: 'injected',
        pipeline: 'stage2-rerank',
        triggerPreview: 'How does WAL work?',
        injectedCount: 2,
        contextChars: 300,
        totalMs: 200,
        matches: [
          { id: 'mem-old', type: 'discovery', snippet: memOld.what, similarity: 0.85, score: 0.9 },
          { id: 'mem-new', type: 'command', snippet: memNew.command, similarity: 0.72, score: 0.75 }
        ],
        nowMs: now - 60_000
      })
      recordSessionInjectionEvent(db, {
        sessionId: 'sess-cx',
        provider: 'openai',
        compactionEpoch: 0,
        project: 'ai-proxy',
        kind: 'failure',
        status: 'injected',
        pipeline: 'failure-bm25',
        triggerPreview: formatFailureTriggerPreview('Bash', 'bun test', 'ENOENT'),
        injectedCount: 1,
        contextChars: 120,
        totalMs: 40,
        matches: [{ id: 'mem-old', type: 'discovery', snippet: memOld.what, keywordMatch: true }],
        nowMs: now - 30_000
      })

      db.run(
        `INSERT INTO active_sessions (session_id, provider, project, created_at, last_seen_at)
         VALUES ('sess-cc', 'anthropic', 'claude-memory', ?, ?)`,
        now - 60_000,
        now - 10_000
      )

      // 1 helpful verdict today -> today's per-day verdict ratio = 1.0 (whereas pool ratio = 11/14 ≈ 0.786)
      setManualSessionVerdict({
        db,
        store: adapters.store,
        sessionId: 'sess-cc',
        provider: 'anthropic',
        memoryId: 'mem-old',
        verdict: 'helpful',
        nowMs: now - 20_000
      })

      // Also insert a historical snapshot 2 days ago with NO verdicts that day -> P1-4 expects null, NOT pool ratio!
      const dMinus2Start = startOfDayUtc(now) - 2 * DAY_MS
      db.run(
        `INSERT INTO daily_stats_snapshots (
          day_key, timestamp, active_count, deprecated_count, total_count,
          avg_retrieval_count, avg_usage_count, avg_usage_ratio, by_type_json, updated_at
        ) VALUES (?, ?, 2, 0, 2, 5, 4, 0.8, '{}', ?)`,
        toDateKeyUtc(dMinus2Start),
        dMinus2Start,
        dMinus2Start + 1000
      )

      adapters.tokenUsage.record({
        timestamp: now - 50_000,
        source: 'extraction',
        model: 'claude-sonnet-5-5',
        sessionId: 'sess-cc',
        runId: 'run-a',
        inputTokens: 10_000,
        outputTokens: 1_500,
        cacheCreationInputTokens: 4_000,
        cacheReadInputTokens: 5_000
      })
      adapters.tokenUsage.record({
        timestamp: now - 40_000,
        source: 'rerank',
        model: 'claude-haiku-4-5',
        sessionId: 'sess-cc',
        inputTokens: 2_000,
        outputTokens: 300,
        cacheCreationInputTokens: 0,
        cacheReadInputTokens: 1_200
      })

      const extStore = new SqliteExtractionRunStore({ namespace: 'overview_ns', dbPool: pool, clock })
      extStore.saveRun(
        {
          runId: 'run-rate-limit',
          sessionId: 'sess-cc',
          transcriptPath: '',
          timestamp: now - 10_000,
          recordCount: 0,
          parseErrorCount: 0,
          extractedRecordIds: [],
          duration: 450,
          tokenUsage: {
            inputTokens: 10_000,
            outputTokens: 1_500,
            cacheCreationInputTokens: 4_000,
            cacheReadInputTokens: 5_000
          },
          error: { kind: 'api_error', status: 429, code: 'rate_limit_error', message: '429 Too Many Requests' }
        },
        { provider: 'anthropic', project: 'claude-memory' }
      )

      const maintStore = new SqliteMaintenanceRunStore({ namespace: 'overview_ns', dbPool: pool, clock })
      const maintRun: MaintenanceRun = {
        runId: 'maint-1',
        timestamp: now - 5_000,
        dryRun: false,
        trigger: 'auto',
        operations: ['stale-check'],
        results: [
          {
            operation: 'stale-check',
            dryRun: false,
            actions: [{ type: 'deprecate', recordId: 'mem-dep', snippet: 'Legacy v2', reason: 'expired' }],
            summary: { deprecated: 1 },
            candidates: [],
            duration: 95
          }
        ],
        summary: {
          totalActions: 1,
          totalDeprecated: 1,
          totalUpdated: 0,
          totalMerged: 0,
          totalPromoted: 0,
          totalSuggestions: 0,
          operationsRun: 1,
          operationsFailed: 0
        },
        duration: 95,
        hasErrors: false
      }
      maintStore.saveRun(maintRun)

      const overview = getMemoryOverview({
        db,
        namespace: 'overview_ns',
        settings: adapters.settingsStore.loadSettings(),
        storeStats: adapters.store.getStats(),
        inProgressExtractions: 1,
        maintenanceRunning: true,
        days: 7,
        nowMs: now
      })

      expect(overview.days).toBe(7)
      expect(overview.kpis.activeMemories).toBe(2)
      expect(overview.kpis.deprecatedMemories).toBe(1)
      expect(overview.kpis.totalMemories).toBe(3)
      expect(overview.kpis.memoriesAddedInWindow).toBe(3)
      expect(overview.kpis.totalSessions).toBe(2)
      expect(overview.kpis.activeSessions).toBe(1)
      expect(overview.kpis.injectionsInWindow).toBe(2)
      expect(overview.kpis.memoriesInjectedInWindow).toBe(3)
      expect(overview.kpis.helpfulnessRate).toBeCloseTo(11 / 14, 5) // Pool ratio kept as KPI!
      expect(overview.kpis.sessionHelpfulnessRate).toBe(1)
      expect(overview.kpis.tokensInWindow).toEqual({
        inputTokens: 12_000,
        outputTokens: 1_800,
        totalTokens: 13_800,
        cacheReadInputTokens: 6_200,
        cacheCreationInputTokens: 4_000
      })
      expect(overview.kpis.ratedVerdictsInWindow).toEqual({ helpful: 1, unhelpful: 0, pending: 2 })
      expect(overview.kpis.avgRetrievalMs).toBe(200)

      expect(overview.breakdowns.byType).toEqual({
        command: 1,
        error: 0,
        discovery: 1,
        procedure: 0,
        warning: 0
      })
      expect(overview.breakdowns.byScope).toEqual({
        project: 1,
        environment: 0,
        global: 1
      })
      expect(overview.breakdowns.byClient).toEqual({
        claudeCode: { sessions: 1, injections: 1 },
        codex: { sessions: 1, injections: 1 },
        antigravity: { sessions: 0, injections: 0 }
      })

      // Timeseries points (single-pass running counters + P1-4 consistent per-day verdict ratio)
      expect(overview.timeseries).toHaveLength(7)
      const byDate = new Map(overview.timeseries.map(pt => [pt.date, pt]))
      const dMinus5 = byDate.get(toDateKeyUtc(startOfDayUtc(now) - 5 * DAY_MS))!
      const dMinus4 = byDate.get(toDateKeyUtc(startOfDayUtc(now) - 4 * DAY_MS))!
      const dMinus3 = byDate.get(toDateKeyUtc(startOfDayUtc(now) - 3 * DAY_MS))!
      const dMinus2 = byDate.get(toDateKeyUtc(startOfDayUtc(now) - 2 * DAY_MS))!
      const dMinus1 = byDate.get(toDateKeyUtc(startOfDayUtc(now) - 1 * DAY_MS))!
      const dToday = byDate.get(toDateKeyUtc(startOfDayUtc(now)))!

      expect(dMinus5.snapshotSource).toBe('estimated')
      expect(dMinus5.activeMemories).toBe(0)
      expect(dMinus4.activeMemories).toBe(1)
      expect(dMinus4.memoriesCreated).toBe(1)
      expect(dMinus3.activeMemories).toBe(2)
      expect(dMinus3.deprecatedMemories).toBe(0)
      // Snapshot day with zero verdicts MUST report null (not snap.avg_usage_ratio = 0.8!)
      expect(dMinus2.snapshotSource).toBe('snapshot')
      expect(dMinus2.helpfulnessRate).toBeNull()
      // Estimated day AFTER snapshot day keeps exact running counters!
      expect(dMinus1.snapshotSource).toBe('estimated')
      expect(dMinus1.activeMemories).toBe(1)
      expect(dMinus1.deprecatedMemories).toBe(1)
      // Today's snapshot day uses per-day verdict ratio (1.0), NOT pool ratio (11/14)!
      expect(dToday.snapshotSource).toBe('snapshot')
      expect(dToday.activeMemories).toBe(2)
      expect(dToday.deprecatedMemories).toBe(1)
      expect(dToday.totalTokens).toBe(13_800)
      expect(dToday.helpfulnessRate).toBe(1)

      // Lazy snapshot throttle
      expect(upsertDailyStatsSnapshot(db, now + 5 * 60 * 1000, { minIntervalMs: 15 * 60 * 1000 })).toBe(false)
      expect(upsertDailyStatsSnapshot(db, now + 16 * 60 * 1000, { minIntervalMs: 15 * 60 * 1000 })).toBe(true)

      // Top helpful & health
      expect(overview.topHelpful.map(r => r.id)).toEqual(['mem-old', 'mem-new'])
      expect(overview.topHelpful[0]!.usageRatio).toBeCloseTo(0.9, 5)
      const recent = overview.recentMemories.find(r => r.id === memOld.id)
      expect(recent?.title).toBe(memOld.what)
      expect(recent?.historyPreview).toEqual(memOld.historyPreview)
      expect(overview.topHelpful[0]!.historyPreview).toEqual(memOld.historyPreview)
      expect(overview.topHelpful[1]!.historyPreview).toBeUndefined()
      const indexed = db.query('SELECT search_text, exact_text FROM memories WHERE id = ?').get(memOld.id)
      expect(JSON.stringify(indexed)).not.toContain(memOld.historyPreview!.topic)
      expect(overview.health.warnings.some(w => w.id === 'rate_limited')).toBe(true)
      expect(overview.lastMaintenance?.runId).toBe('maint-1')

      // Days clamping
      expect(
        getMemoryOverview({
          db,
          namespace: 'overview_ns',
          settings: adapters.settingsStore.loadSettings(),
          inProgressExtractions: 0,
          maintenanceRunning: false,
          days: 2,
          nowMs: now
        }).days
      ).toBe(7)
      expect(
        getMemoryOverview({
          db,
          namespace: 'overview_ns',
          settings: adapters.settingsStore.loadSettings(),
          inProgressExtractions: 0,
          maintenanceRunning: false,
          days: 365,
          nowMs: now
        }).days
      ).toBe(90)
    } finally {
      pool.closeAll()
    }
  })
})

describe('analytics/queries — Sessions browser, newest-N timeline, SQL extraction listing, and store.listRecordsPage', () => {
  it('filters and sorts sessions via listSessions', () => {
    const now = 1_764_000_000_000
    const { pool, db } = createHarness('sessions_list_ns', now)

    try {
      recordSessionInjectionEvent(db, {
        sessionId: 'sess-alpha',
        provider: 'anthropic',
        compactionEpoch: 0,
        project: 'project-a',
        cwd: '/repo/a',
        kind: 'prompt',
        status: 'injected',
        pipeline: 'stage2-rerank',
        triggerPreview: 'Investigate alpha caching bug',
        injectedCount: 1,
        contextChars: 150,
        totalMs: 120,
        matches: [{ id: 'rec-1', type: 'discovery', snippet: 'Alpha' }],
        nowMs: now - 50_000
      })
      db.run(
        `INSERT INTO active_sessions (session_id, provider, project, created_at, last_seen_at)
         VALUES ('sess-alpha', 'anthropic', 'project-a', ?, ?)`,
        now - 50_000,
        now - 40_000
      )

      recordSessionInjectionEvent(db, {
        sessionId: 'sess-beta',
        provider: 'openai',
        compactionEpoch: 0,
        project: 'project-b',
        kind: 'prompt',
        status: 'no_matches',
        pipeline: 'legacy',
        triggerPreview: 'Beta codex question',
        injectedCount: 0,
        contextChars: 0,
        totalMs: 50,
        matches: [],
        nowMs: now - 5 * DAY_MS
      })
      db.run(
        `INSERT INTO active_sessions (session_id, provider, project, created_at, last_seen_at, events_json, pruned_at)
         VALUES ('sess-beta', 'openai', 'project-b', ?, ?, '[]', ?)`,
        now - 5 * DAY_MS,
        now - 5 * DAY_MS,
        now - 4 * DAY_MS
      )

      const allSess = listSessions(db, 'sessions_list_ns', { nowMs: now })
      expect(allSess.total).toBe(2)
      expect(allSess.projects).toEqual(['project-a', 'project-b'])
      expect(allSess.summary.activeSessions).toBe(1)

      expect(listSessions(db, 'sessions_list_ns', { status: 'active', nowMs: now }).sessions.map(s => s.sessionId)).toEqual(['sess-alpha'])
      expect(listSessions(db, 'sessions_list_ns', { status: 'idle', nowMs: now }).sessions.map(s => s.sessionId)).toEqual(['sess-beta'])
      expect(listSessions(db, 'sessions_list_ns', { client: 'codex', nowMs: now }).sessions.map(s => s.sessionId)).toEqual(['sess-beta'])
      expect(listSessions(db, 'sessions_list_ns', { hasInjections: true, nowMs: now }).sessions.map(s => s.sessionId)).toEqual(['sess-alpha'])
      expect(listSessions(db, 'sessions_list_ns', { days: 1, nowMs: now }).sessions.map(s => s.sessionId)).toEqual(['sess-alpha'])
      expect(listSessions(db, 'sessions_list_ns', { q: 'caching', nowMs: now }).sessions.map(s => s.sessionId)).toEqual(['sess-alpha'])
    } finally {
      pool.closeAll()
    }
  })

  it('returns the NEWEST maxEvents ordered chronologically ASC in getSessionDetail and honors injected nowMs (P2)', async () => {
    const now = 1_764_000_000_000
    const { pool, clock, adapters, db } = createHarness('session_detail_ns', now)

    try {
      const rec1: DiscoveryRecord = {
        id: 'rec-1',
        type: 'discovery',
        what: 'Alpha discovery for project-a',
        where: 'a.ts',
        evidence: 'checked',
        confidence: 'verified',
        scope: 'project',
        project: 'project-a',
        timestamp: now - 10_000,
        retrievalCount: 10,
        usageCount: 9,
        sourceSessionId: 'sess-alpha',
        embedding: unitBasis(1)
      }
      const rec2: DiscoveryRecord = {
        id: 'rec-2',
        type: 'discovery',
        what: 'Beta discovery for project-b',
        where: 'b.ts',
        evidence: 'checked',
        confidence: 'verified',
        scope: 'project',
        project: 'project-b',
        timestamp: now - 5_000,
        retrievalCount: 20,
        usageCount: 4,
        embedding: unitBasis(2)
      }
      await adapters.store.insert(rec1)
      await adapters.store.insert(rec2)

      // Record 4 chronological events so maxEvents: 2 must return events #3 and #4 (newest 2, ASC!)
      for (let i = 1; i <= 4; i += 1) {
        recordSessionInjectionEvent(db, {
          sessionId: 'sess-alpha',
          provider: 'anthropic',
          compactionEpoch: i >= 3 ? 1 : 0,
          project: 'project-a',
          cwd: '/repo/a',
          kind: 'prompt',
          status: i === 1 ? 'injected' : 'no_matches',
          pipeline: 'stage2-rerank',
          triggerPreview: `Prompt #${i}`,
          injectedCount: i === 1 ? 2 : 0,
          contextChars: i === 1 ? 200 : 0,
          totalMs: 50 + i * 10,
          matches: i === 1
            ? [
                { id: 'rec-1', type: 'discovery', snippet: rec1.what, similarity: 0.9, score: 0.92, keywordMatch: true },
                { id: 'rec-deleted', type: 'warning', snippet: 'Deleted warning snapshot', similarity: 0.66, score: 0.7 }
              ]
            : [],
          nowMs: now - (50_000 - i * 5_000)
        })
      }
      recordCompactionInSessionHistory(db, {
        sessionId: 'sess-alpha',
        provider: 'anthropic',
        project: 'project-a',
        nowMs: now - 35_000,
        newEpoch: 1
      })

      adapters.tokenUsage.record({
        timestamp: now - 20_000,
        source: 'extraction',
        model: 'claude-sonnet-5-5',
        sessionId: 'sess-alpha',
        inputTokens: 3_000,
        outputTokens: 500,
        cacheCreationInputTokens: 1_000,
        cacheReadInputTokens: 2_000
      })
      adapters.tokenUsage.record({
        timestamp: now - 19_000,
        source: 'rerank',
        model: 'claude-haiku-4-5',
        sessionId: 'sess-alpha',
        inputTokens: 800,
        outputTokens: 100,
        cacheCreationInputTokens: 0,
        cacheReadInputTokens: 400
      })

      new SqliteExtractionRunStore({ namespace: 'session_detail_ns', dbPool: pool, clock }).saveRun(
        {
          runId: 'ext-1',
          sessionId: 'sess-alpha',
          transcriptPath: '',
          timestamp: now - 15_000,
          recordCount: 2,
          parseErrorCount: 0,
          extractedRecordIds: ['rec-1'],
          updatedRecordIds: ['rec-2'],
          duration: 1_500
        },
        { provider: 'anthropic', project: 'project-a' }
      )

      // Truncated to 2 -> MUST be Prompt #3 then Prompt #4 (newest 2 in ascending order!)
      const trunc = getSessionDetail({
        db,
        namespace: 'session_detail_ns',
        sessionId: 'sess-alpha',
        provider: 'anthropic',
        maxEvents: 2,
        nowMs: now
      })!
      expect(trunc.eventsTruncated).toBe(true)
      expect(trunc.injectionEvents.map(e => e.triggerPreview)).toEqual(['Prompt #3', 'Prompt #4'])
      expect(trunc.injectionEvents[0]!.timestamp).toBeLessThan(trunc.injectionEvents[1]!.timestamp)

      // Full detail
      const detail = getSessionDetail({ db, namespace: 'session_detail_ns', sessionId: 'sess-alpha', nowMs: now })!
      expect(detail.eventsTruncated).toBe(false)
      expect(detail.injectionEvents).toHaveLength(4)
      expect(detail.session.client).toBe('claude-code')
      expect(detail.session.compactionCount).toBe(1)
      expect(detail.tokenUsage).toEqual({
        inputTokens: 3_800,
        outputTokens: 600,
        totalTokens: 4_400,
        bySource: { extraction: 3_500, rerank: 900 }
      })
      const liveMem = detail.injectedMemories.find(m => m.memoryId === 'rec-1')!
      const deletedMem = detail.injectedMemories.find(m => m.memoryId === 'rec-deleted')!
      expect(liveMem.exists).toBe(true)
      expect(liveMem.recordStats).toEqual({ retrievalCount: 10, usageCount: 9, usageRatio: 0.9 })
      expect(deletedMem.exists).toBe(false)
      expect(deletedMem.recordStats).toBeNull()
      expect(detail.extractedRecords.map(r => ({ id: r.record.id, relation: r.relation }))).toEqual([
        { id: 'rec-1', relation: 'created' },
        { id: 'rec-2', relation: 'updated' }
      ])
    } finally {
      pool.closeAll()
    }
  })

  it('filters, aggregates, and paginates extraction runs strictly in SQL (P1-2a) and lists maintenance/records pages', async () => {
    const now = 1_764_000_000_000
    const { pool, clock, adapters, db } = createHarness('ext_sql_ns', now)

    try {
      const rec1: DiscoveryRecord = {
        id: 'rec-1',
        type: 'discovery',
        what: 'Alpha discovery',
        where: 'a.ts',
        evidence: 'ok',
        confidence: 'verified',
        scope: 'project',
        project: 'project-a',
        timestamp: now - 10_000,
        retrievalCount: 10,
        usageCount: 9,
        embedding: unitBasis(1)
      }
      const rec2: DiscoveryRecord = {
        id: 'rec-2',
        type: 'discovery',
        what: 'Beta discovery',
        where: 'b.ts',
        evidence: 'ok',
        confidence: 'verified',
        scope: 'project',
        project: 'project-b',
        timestamp: now - 5_000,
        retrievalCount: 20,
        usageCount: 4,
        embedding: unitBasis(2)
      }
      await adapters.store.insert(rec1)
      await adapters.store.insert(rec2)

      const extStore = new SqliteExtractionRunStore({ namespace: 'ext_sql_ns', dbPool: pool, clock })
      extStore.saveRun(
        {
          runId: 'ext-completed',
          sessionId: 'sess-alpha',
          transcriptPath: '',
          timestamp: now - 10_000,
          recordCount: 2,
          parseErrorCount: 0,
          skippedRecordCount: 1,
          failedRecordCount: 0,
          extractedRecordIds: ['rec-1'],
          updatedRecordIds: ['rec-2'],
          duration: 1_500,
          tokenUsage: {
            inputTokens: 3_000,
            outputTokens: 500,
            cacheCreationInputTokens: 1_000,
            cacheReadInputTokens: 2_000
          }
        },
        { provider: 'anthropic', project: 'project-a' }
      )
      extStore.saveRun(
        {
          runId: 'ext-skipped',
          sessionId: 'sess-beta',
          transcriptPath: '',
          timestamp: now - 4 * DAY_MS,
          recordCount: 0,
          parseErrorCount: 0,
          extractedRecordIds: [],
          duration: 300,
          skipReason: 'no_records'
        },
        { provider: 'openai', project: 'project-b' }
      )
      extStore.saveRun(
        {
          runId: 'ext-failed',
          sessionId: 'sess-beta',
          transcriptPath: '',
          timestamp: now - 5_000,
          recordCount: 0,
          parseErrorCount: 0,
          extractedRecordIds: [],
          duration: 600,
          error: { kind: 'api_error', status: 500, message: 'boom' }
        },
        { provider: 'openai', project: 'project-b' }
      )

      const all = listExtractionRuns(db, 'ext_sql_ns', { inProgressCount: 2, nowMs: now })
      expect(all.total).toBe(3)
      expect(all.inProgressCount).toBe(2)
      expect(all.summary).toEqual({
        totalRuns: 3,
        completedRuns: 1,
        failedRuns: 1,
        skippedRuns: 1,
        totalCreated: 1,
        totalUpdated: 1,
        totalSkipped: 1,
        totalTokens: 3_500,
        avgDurationMs: 800
      })

      // SQL status filter + pagination
      const completedOnly = listExtractionRuns(db, 'ext_sql_ns', { status: 'completed', nowMs: now })
      expect(completedOnly.total).toBe(1)
      expect(completedOnly.runs.map(r => r.runId)).toEqual(['ext-completed'])
      expect(completedOnly.summary.totalTokens).toBe(3_500)

      const page2 = listExtractionRuns(db, 'ext_sql_ns', { limit: 1, offset: 1, nowMs: now })
      expect(page2.total).toBe(3)
      expect(page2.runs.map(r => r.runId)).toEqual(['ext-completed'])

      const detail = getExtractionRunDetail(db, 'ext_sql_ns', 'ext-completed', now)!
      expect(detail.run.extractedRecordIds).toEqual(['rec-1'])
      expect(detail.run.updatedRecordIds).toEqual(['rec-2'])
      expect(detail.records.map(r => r.id)).toEqual(['rec-1', 'rec-2'])
      expect(getExtractionRunDetail(db, 'ext_sql_ns', 'missing-run')).toBeNull()

      // Empty maintenance runs list
      const maintEmpty = listMaintenanceRuns(db, 'ext_sql_ns', {
        running: false,
        autoMaintenanceIntervalHours: 24
      })
      expect(maintEmpty.total).toBe(0)
      expect(maintEmpty.lastRunAt).toBeNull()

      // Unified store.listRecordsPage (DRY #1 — project filter, sort, projects[])
      expect(listDistinctMemoryProjects(db)).toEqual(['project-a', 'project-b'])
      const byHelpful = adapters.store.listRecordsPage({ sort: 'helpful' })
      expect(byHelpful.projects).toEqual(['project-a', 'project-b'])
      expect(byHelpful.records.map(r => r.id)).toEqual(['rec-1', 'rec-2'])
      const byRetrieved = adapters.store.listRecordsPage({ sort: 'retrieved' })
      expect(byRetrieved.records.map(r => r.id)).toEqual(['rec-2', 'rec-1'])
      const byProject = adapters.store.listRecordsPage({ project: 'project-b' })
      expect(byProject.total).toBe(1)
      expect(byProject.records.map(r => r.id)).toEqual(['rec-2'])
    } finally {
      pool.closeAll()
    }
  })
})

describe('analytics write paths — end-to-end integration', () => {
  it('wires prepare-handler (zero writes on replay/noop), observer/extractor (verdicts + denorm columns + inProgress), and maintenance snapshots', async () => {
    const root = makeTempDir()
    const now = 1_764_000_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    const embedder: EmbeddingClient = {
      dimensions: DIM,
      async embed(texts) {
        return texts.map(t => new Float32Array(unitBasis(t.includes('New extracted') ? 15 : 7)))
      }
    }

    let releaseExtractionLlm!: () => void
    const extractionLlmGate = new Promise<void>(resolve => {
      releaseExtractionLlm = resolve
    })
    let extractionLlmEntered!: () => void
    const extractionLlmStarted = new Promise<void>(resolve => {
      extractionLlmEntered = resolve
    })

    const llm: LlmTransport = {
      async complete(req) {
        const toolName = req.tools?.[0]?.name ?? ''
        if (toolName === 'emit_reranked_memories') {
          return {
            toolUse: { name: toolName, input: { selectedIndices: [0] } },
            usage: { inputTokens: 80, outputTokens: 20, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
            stopReason: 'tool_use'
          }
        }
        if (toolName.includes('record')) {
          extractionLlmEntered()
          await extractionLlmGate
          return {
            toolUse: {
              name: toolName,
              input: {
                records: [
                  {
                    type: 'discovery',
                    what: 'New extracted fact from live session',
                    where: 'server.ts',
                    evidence: 'observed in transcript',
                    confidence: 'verified',
                    sourceExcerpt: 'Call flush() before closing the process.',
                    scope: 'project',
                    project: 'repo:demo-repo'
                  }
                ],
                helpfulMemoryIds: ['seed-prompt-mem']
              }
            },
            usage: { inputTokens: 500, outputTokens: 120, cacheCreationInputTokens: 100, cacheReadInputTokens: 200 },
            stopReason: 'tool_use'
          }
        }
        return {
          text: JSON.stringify({ shouldPromote: false, confidence: 'low', reason: 'project-specific' }),
          usage: { inputTokens: 20, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 },
          stopReason: 'end_turn'
        }
      }
    }

    const ns = 'write_path_e2e'
    const observer = new SessionObserver({
      dbPool: pool,
      vectorCache,
      baseEmbedder: embedder,
      llm,
      clock,
      logger: silentLogger
    })
    const injectionStore = new SessionInjectionStore({ clock })

    try {
      const adapters = createNamespaceAdapters({
        namespace: ns,
        dbPool: pool,
        vectorCache,
        embedder,
        clock
      })
      adapters.settingsStore.saveSettings({
        extractionMinTokens: 1
      })

      await adapters.store.insert({
        id: 'seed-prompt-mem',
        type: 'discovery',
        what: 'HyperWidgetCache requires explicit flush before shutdown',
        where: 'cache.ts',
        evidence: 'verified',
        confidence: 'verified',
        scope: 'project',
        project: 'repo:demo-repo',
        timestamp: now - 10_000,
        embedding: unitBasis(7)
      })
      await adapters.store.insert({
        id: 'seed-fail-mem',
        type: 'error',
        errorText: 'EACCES permission denied running hyperwidget-cli deploy',
        errorType: 'EACCES',
        resolution: 'Run chmod +x ./bin/hyperwidget-cli before deploy',
        context: { project: 'repo:demo-repo', tool: 'Bash' },
        scope: 'project',
        project: 'repo:demo-repo',
        timestamp: now - 9_000,
        embedding: unitBasis(8)
      })

      const sid = 'sess-live-1'
      const makePrepareReq = (bodyObj: Record<string, unknown>, mode: 'full' | 'replay_only' | 'compaction' = 'full') =>
        new Request('http://127.0.0.1/v1/memory/prepare', {
          method: 'POST',
          headers: {
            'content-type': 'application/json',
            'x-memory-wire-format': 'raw',
            'x-memory-provider': 'anthropic',
            'x-memory-mode': mode,
            'x-memory-session-id': sid,
            'x-memory-path': '/v1/messages',
            'x-memory-headers': JSON.stringify({
              'x-app': 'cli',
              'user-agent': 'claude-cli/2.1.331',
              'x-claude-code-session-id': sid
            })
          },
          body: JSON.stringify(bodyObj)
        })

      const systemBlock = 'Primary working directory: /workspace/demo-repo'
      const tools = [{ name: 'Bash', input_schema: { type: 'object' } }]
      const turn1Body = {
        model: 'claude-sonnet-5-5',
        stream: true,
        system: systemBlock,
        tools,
        messages: [{ role: 'user', content: [{ type: 'text', text: 'How does HyperWidgetCache handle shutdown?' }] }]
      }

      // 1. Fresh prompt prepare
      const prep1 = await handlePrepareRoute({
        req: makePrepareReq(turn1Body),
        namespace: ns,
        dbPool: pool,
        vectorCache,
        baseEmbedder: embedder,
        llm,
        injectionStore,
        observer,
        clock
      })
      expect(prep1.status).toBe(200)
      expect(prep1.headers.get('x-memory-injected-count')).toBe('1')

      const db = pool.getDb(ns)
      const detail1 = getSessionDetail({ db, namespace: ns, sessionId: sid, provider: 'anthropic', nowMs: now })!
      expect(detail1.injectionEvents).toHaveLength(1)
      expect(detail1.injectionEvents[0]!.matches[0]!.id).toBe('seed-prompt-mem')
      expect(detail1.injectedMemories[0]!.similarity).toBeGreaterThan(0.9)

      // 2. Replay & replay_only -> ZERO writes
      const dataVersionBeforeReplay = db.query<{ data_version: number }, []>('PRAGMA data_version').get()!.data_version
      const histBeforeReplay = db.query<Record<string, unknown>, [string]>('SELECT * FROM session_history WHERE session_id = ?').get(sid)

      const replayResp = await handlePrepareRoute({
        req: makePrepareReq(turn1Body),
        namespace: ns,
        dbPool: pool,
        vectorCache,
        baseEmbedder: embedder,
        llm,
        injectionStore,
        observer,
        clock
      })
      expect(replayResp.headers.get('x-memory-kind')).toBe('replay')
      expect(db.query<{ cnt: number }, []>('SELECT COUNT(*) AS cnt FROM session_injection_events').get()!.cnt).toBe(1)
      expect(db.query<Record<string, unknown>, [string]>('SELECT * FROM session_history WHERE session_id = ?').get(sid)).toEqual(histBeforeReplay)
      expect(db.query<{ data_version: number }, []>('PRAGMA data_version').get()!.data_version).toBe(dataVersionBeforeReplay)

      // 3. Failure injection turn
      const failBody = {
        model: 'claude-sonnet-5-5',
        stream: true,
        system: systemBlock,
        tools,
        messages: [
          ...turn1Body.messages,
          { role: 'assistant', content: [{ type: 'tool_use', id: 'tu-1', name: 'Bash', input: { command: 'hyperwidget-cli deploy' } }] },
          { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'tu-1', is_error: true, content: 'EACCES permission denied running hyperwidget-cli deploy' }] }
        ]
      }
      const failResp = await handlePrepareRoute({
        req: makePrepareReq(failBody),
        namespace: ns,
        dbPool: pool,
        vectorCache,
        baseEmbedder: embedder,
        llm,
        injectionStore,
        observer,
        clock
      })
      expect(failResp.status).toBe(200)
      expect(failResp.headers.get('x-memory-kind')).toBe('failure')

      const detailAfterFail = getSessionDetail({ db, namespace: ns, sessionId: sid, provider: 'anthropic', nowMs: now })!
      expect(detailAfterFail.session.failureInjectionCount).toBe(1)
      expect(detailAfterFail.session.uniqueInjectedCount).toBe(2)

      // 4. Observe + compaction + live extraction
      const obsStore = new SqliteSessionObserverStore({ namespace: ns, dbPool: pool, clock })
      obsStore.appendEvents({
        sessionId: sid,
        provider: 'anthropic',
        project: 'repo:demo-repo',
        cwd: '/workspace/demo-repo',
        events: [
          { type: 'user', text: 'How does HyperWidgetCache handle shutdown?', timestampMs: now },
          { type: 'assistant', text: 'Call flush() before closing the process.', timestampMs: now }
        ],
        nowMs: now + 1_000
      })
      createSqliteSessionInjectionRepo().advanceCompactionEpochTx(db, {
        sessionId: sid,
        provider: 'anthropic',
        nowMs: now + 1_500,
        project: 'repo:demo-repo',
        cwd: '/workspace/demo-repo'
      })

      const flushPromise = observer.flushSession(ns, sid, 'compaction', { provider: 'anthropic' })
      await extractionLlmStarted
      expect(observer.getInProgressExtractionCount(ns)).toBe(1)
      expect(observer.getInProgressExtractionCount('other_ns')).toBe(0)
      releaseExtractionLlm()
      await flushPromise
      expect(observer.getInProgressExtractionCount(ns)).toBe(0)

      const afterExt = getSessionDetail({ db, namespace: ns, sessionId: sid, provider: 'anthropic', nowMs: now })!
      expect(afterExt.session.extractionRunCount).toBe(1)
      expect(afterExt.session.extractedCount).toBe(1)
      expect(afterExt.session.helpfulCount).toBe(1)
      expect(afterExt.session.unhelpfulCount).toBe(1)
      expect((await adapters.store.getById('seed-prompt-mem'))?.usageCount).toBe(1)
      expect((await adapters.store.getById('seed-fail-mem'))?.usageCount).toBe(0)

      const extRow = db
        .query<{ provider: string | null; project: string | null; status: string | null; created_count: number; total_tokens: number }, [string]>(
          'SELECT provider, project, status, created_count, total_tokens FROM extraction_runs WHERE session_id = ?'
        )
        .get(sid)
      expect(extRow).toEqual({
        provider: 'anthropic',
        project: 'repo:demo-repo',
        status: 'completed',
        created_count: 1,
        total_tokens: 620
      })

      // 5. Maintenance snapshot refresh
      db.run('DELETE FROM daily_stats_snapshots')
      const scheduler = new MaintenanceScheduler({
        dbPool: pool,
        vectorCache,
        baseEmbedder: embedder,
        llm,
        clock,
        logger: silentLogger
      })
      try {
        await scheduler.runOnceForNamespace(ns, 'auto')
        expect(scheduler.isRunning(ns)).toBe(false)
        expect(db.query<{ cnt: number }, []>('SELECT COUNT(*) AS cnt FROM daily_stats_snapshots').get()!.cnt).toBe(1)
      } finally {
        await scheduler.stop()
      }
    } finally {
      await observer.stop()
      pool.closeAll()
    }
  })

  it('produces extraction warnings via shared @claude-memory/core helpers and sanitizes preview text', () => {
    const now = 1_764_000_000_000
    const baseRun = (overrides: Partial<ExtractionRun>): ExtractionRun => ({
      runId: 'r',
      sessionId: 's',
      transcriptPath: '',
      timestamp: now - 1000,
      recordCount: 1,
      parseErrorCount: 0,
      extractedRecordIds: ['m1'],
      duration: 100,
      ...overrides
    })

    const oldCadenceRuns: ExtractionRun[] = [
      baseRun({ runId: 's1', timestamp: now - 5 * DAY_MS - 3 * 3600_000 }),
      baseRun({ runId: 's2', timestamp: now - 5 * DAY_MS - 2 * 3600_000 }),
      baseRun({ runId: 's3', timestamp: now - 5 * DAY_MS - 1 * 3600_000 }),
      baseRun({ runId: 's4', timestamp: now - 5 * DAY_MS })
    ]
    expect(collectExtractionWarnings(oldCadenceRuns, 0, now).map(w => w.id)).toEqual(['stalled'])
    const suppressedPayload = buildExtractionWarnings(oldCadenceRuns, 1, now)
    expect(suppressedPayload.warnings).toEqual([])
    expect(suppressedPayload.summary.stalledSuppressedByInProgress).toBe(true)

    const errorRuns: ExtractionRun[] = [
      baseRun({ runId: 'f1', recordCount: 0, extractedRecordIds: [], error: { kind: 'no_auth', message: 'missing key' } }),
      baseRun({ runId: 'f2', recordCount: 0, extractedRecordIds: [], error: { kind: 'internal_error', message: 'boom' } }),
      baseRun({ runId: 'ok1', failedRecordCount: 2 })
    ]
    const ids = collectExtractionWarnings(errorRuns, 0, now).map(w => w.id)
    expect(ids).toContain('auth')
    expect(ids).toContain('internal_error')
    expect(ids).toContain('record_store_failures')
    expect(ids).toContain('high_failure_rate')

    expect(
      sanitizePreviewText('<prior-knowledge>hidden</prior-knowledge>  Fix   SQLite\n\tbug ', 50)
    ).toBe('Fix SQLite bug')
    expect(formatFailureTriggerPreview('Bash', 'pnpm test', 'Exit code 1').length).toBeLessThanOrEqual(300)
  })
})

describe('Simple Mode data quality — prompt cleanup, readable memories, recentMemories, and hasActivity SQL', () => {
  it('extractHumanPromptPreview strips Codex & CLI instruction wrappers and returns empty string for pure boilerplate', () => {
    expect(
      extractHumanPromptPreview(
        '# AGENTS.md instructions for /home/luthriel/Programming/claude-memory\n\n<INSTRUCTIONS>\n## Skills\nDo not leak this.\n</INSTRUCTIONS>'
      )
    ).toBe('')

    // Already-truncated / collapsed DB row with unclosed <INSTRUCTIONS>
    expect(
      extractHumanPromptPreview(
        '# AGENTS.md instructions for /home/luthriel/Programming/ai-proxy <INSTRUCTIONS> ## Skills A skill is a set of local instructions...'
      )
    ).toBe('')

    // Pure AGENTS.md header line without <INSTRUCTIONS>
    expect(
      extractHumanPromptPreview('AGENTS.md instructions for /home/luthriel/Programming/foo')
    ).toBe('')

    // Mixed boilerplate + real human text (multi-line & single-line collapsed)
    expect(
      extractHumanPromptPreview(
        [
          '<environment_context><cwd>/repo/app</cwd></environment_context>',
          '<permissions instructions>Allow workspace writes</permissions instructions>',
          '<collaboration_mode># Collaboration Mode: Default</collaboration_mode>',
          '<user_instructions>Be concise</user_instructions>',
          '# AGENTS.md instructions for /repo/app',
          '<INSTRUCTIONS>Internal rules</INSTRUCTIONS>',
          '',
          'Fix the flaky WebSocket reconnect timer in dashboard'
        ].join('\n')
      )
    ).toBe('Fix the flaky WebSocket reconnect timer in dashboard')

    expect(
      extractHumanPromptPreview(
        '# AGENTS.md instructions for /repo/app <INSTRUCTIONS>Short rules</INSTRUCTIONS> Investigate SQLite checkpoint stall'
      )
    ).toBe('Investigate SQLite checkpoint stall')

    // Real prompt mentioning AGENTS.md mid-sentence is preserved
    expect(
      extractHumanPromptPreview('Please update the AGENTS.md instructions for onboarding')
    ).toBe('Please update the AGENTS.md instructions for onboarding')

    // Exact tag-name matching: `<instructions-foo>` must NOT match `<instructions>`
    expect(
      extractHumanPromptPreview('Keep <instructions-foo>custom tag</instructions-foo> intact')
    ).toBe('Keep <instructions-foo>custom tag</instructions-foo> intact')

    // Linear-time guard: repeated unclosed `<instructions>` and malformed opens finish in milliseconds (O(n), capped at 64 KiB)
    const t0 = performance.now()
    expect(extractHumanPromptPreview('<instructions>'.repeat(40_000))).toBe('')
    expect(extractHumanPromptPreview('<instructions '.repeat(40_000) + '>').length).toBeLessThanOrEqual(240)
    expect(extractHumanPromptPreview('<system-reminder>'.repeat(40_000) + 'ok')).toContain('<system-reminder>')
    expect(performance.now() - t0).toBeLessThan(250)
  })

  it('fills first_prompt on the first non-boilerplate turn and cleans already-polluted DB rows on read', () => {
    const now = 1_764_000_000_000
    const { pool, clock, adapters, db } = createHarness('prompt_cleanup_ns', now)

    try {
      // Turn 1: pure Codex boilerplate -> first_prompt must stay NULL in SQLite
      recordObservedSessionActivity(db, {
        sessionId: 'sess-codex-clean',
        provider: 'openai',
        project: 'repo:codex-app',
        userTurnDelta: 1,
        firstPromptCandidate:
          '# AGENTS.md instructions for /repo/codex-app\n\n<INSTRUCTIONS>\nRules...\n</INSTRUCTIONS>',
        nowMs: now - 5_000
      })
      const afterTurn1 = db
        .query<{ first_prompt: string | null }, [string]>(
          `SELECT first_prompt FROM session_history WHERE session_id = ?`
        )
        .get('sess-codex-clean')
      expect(afterTurn1?.first_prompt).toBeNull()

      // Turn 2: real human prompt -> fills first_prompt cleanly
      recordObservedSessionActivity(db, {
        sessionId: 'sess-codex-clean',
        provider: 'openai',
        project: 'repo:codex-app',
        userTurnDelta: 1,
        firstPromptCandidate:
          '<collaboration_mode>default</collaboration_mode>\nRefactor the billing webhook retry loop',
        nowMs: now - 3_000
      })
      const afterTurn2 = db
        .query<{ first_prompt: string | null }, [string]>(
          `SELECT first_prompt FROM session_history WHERE session_id = ?`
        )
        .get('sess-codex-clean')
      expect(afterTurn2?.first_prompt).toBe('Refactor the billing webhook retry loop')

      // Simulate already-backfilled live DB rows with raw boilerplate stored in session_history & extraction_runs
      db.run(
        `INSERT INTO session_history (session_id, provider, project, first_prompt, created_at, last_activity_at)
         VALUES ('sess-legacy-pure', 'openai', 'repo:legacy', ?, ?, ?)`,
        '# AGENTS.md instructions for /repo/legacy <INSTRUCTIONS> ## Skills truncated...',
        now - 2_000,
        now - 2_000
      )
      db.run(
        `INSERT INTO session_history (session_id, provider, project, first_prompt, created_at, last_activity_at)
         VALUES ('sess-legacy-mixed', 'openai', 'repo:legacy', ?, ?, ?)`,
        '<user_instructions>internal</user_instructions> Help me migrate schema v4',
        now - 1_000,
        now - 1_000
      )
      new SqliteExtractionRunStore({ namespace: 'prompt_cleanup_ns', dbPool: pool, clock }).saveRun(
        {
          runId: 'run-legacy-boiler',
          sessionId: 'sess-legacy-pure',
          transcriptPath: '',
          timestamp: now - 1_500,
          recordCount: 0,
          parseErrorCount: 0,
          extractedRecordIds: [],
          duration: 50,
          skipReason: 'no_records',
          firstPrompt: '# AGENTS.md instructions for /repo/legacy\n<INSTRUCTIONS>rules</INSTRUCTIONS>'
        },
        { provider: 'openai', project: 'repo:legacy' }
      )

      // Read paths: listSessions, getSessionDetail, getMemoryOverview, listExtractionRuns
      const listed = listSessions(db, 'prompt_cleanup_ns', { nowMs: now })
      const byId = new Map(listed.sessions.map(s => [s.sessionId, s]))
      expect(byId.get('sess-codex-clean')?.firstPrompt).toBe('Refactor the billing webhook retry loop')
      expect(byId.get('sess-legacy-pure')?.firstPrompt).toBeNull()
      expect(byId.get('sess-legacy-mixed')?.firstPrompt).toBe('Help me migrate schema v4')

      const legacyDetail = getSessionDetail({
        db,
        namespace: 'prompt_cleanup_ns',
        sessionId: 'sess-legacy-pure',
        provider: 'openai',
        nowMs: now
      })!
      expect(legacyDetail.session.firstPrompt).toBeNull()
      expect(legacyDetail.extractionRuns[0]?.firstPrompt).toBeNull()

      const extList = listExtractionRuns(db, 'prompt_cleanup_ns', { nowMs: now })
      expect(extList.runs[0]?.firstPrompt).toBeNull()

      const overview = getMemoryOverview({
        db,
        namespace: 'prompt_cleanup_ns',
        settings: adapters.settingsStore.loadSettings(),
        inProgressExtractions: 0,
        maintenanceRunning: false,
        nowMs: now
      })
      const ovById = new Map(overview.recentSessions.map(s => [s.sessionId, s]))
      expect(ovById.get('sess-legacy-pure')?.firstPrompt).toBeNull()
      expect(ovById.get('sess-legacy-mixed')?.firstPrompt).toBe('Help me migrate schema v4')
      expect(overview.recentExtractions[0]?.firstPrompt).toBeNull()

      // Legacy truncated Varde guidance previews clean cleanly across all 3 readers,
      // while intact short literal quotations like "BEGIN VARDE PEER CONTEXT" survive verbatim.
      const clippedVardeGuidance =
        'Yes BEGIN VARDE PEER CONTEXT 8f15be70-6f26-40aa-8b40-b8acd509a65e These are other AI coding sessions of the same owner on the named machines. To avoid interference, use mcp_varde_peers…'
      db.run(
        `INSERT INTO session_history (session_id, provider, project, first_prompt, created_at, last_activity_at)
         VALUES ('sess-varde-clipped', 'google', 'repo:varde', ?, ?, ?)`,
        clippedVardeGuidance,
        now - 900,
        now - 900
      )
      db.run(
        `INSERT INTO session_history (session_id, provider, project, first_prompt, created_at, last_activity_at)
         VALUES ('sess-varde-literal', 'google', 'repo:varde', ?, ?, ?)`,
        'BEGIN VARDE PEER CONTEXT',
        now - 800,
        now - 800
      )
      db.run(
        `INSERT INTO session_injection_events (
           session_id, provider, compaction_epoch, kind, status, pipeline,
           trigger_preview, stage1_candidates, bm25_hits, vector_hits, suppressed_count,
           reranker_called, reranker_abstained, injected_count, context_chars, total_ms, matches_json, created_at
         ) VALUES
           ('sess-varde-clipped', 'google', 0, 'prompt', 'no_matches', 'short-circuit', ?, 0, 0, 0, 0, 0, 0, 0, 0, 1, '[]', ?),
           ('sess-varde-literal', 'google', 0, 'prompt', 'no_matches', 'short-circuit', ?, 0, 0, 0, 0, 0, 0, 0, 0, 1, '[]', ?)`,
        clippedVardeGuidance,
        now - 850,
        'BEGIN VARDE PEER CONTEXT',
        now - 750
      )
      new SqliteExtractionRunStore({ namespace: 'prompt_cleanup_ns', dbPool: pool, clock }).saveRun(
        {
          runId: 'run-varde-clipped',
          sessionId: 'sess-varde-clipped',
          transcriptPath: '',
          timestamp: now - 700,
          recordCount: 0,
          parseErrorCount: 0,
          extractedRecordIds: [],
          duration: 30,
          skipReason: 'no_records',
          firstPrompt: clippedVardeGuidance
        },
        { provider: 'google', project: 'repo:varde' }
      )
      new SqliteExtractionRunStore({ namespace: 'prompt_cleanup_ns', dbPool: pool, clock }).saveRun(
        {
          runId: 'run-varde-literal',
          sessionId: 'sess-varde-literal',
          transcriptPath: '',
          timestamp: now - 650,
          recordCount: 0,
          parseErrorCount: 0,
          extractedRecordIds: [],
          duration: 30,
          skipReason: 'no_records',
          firstPrompt: 'BEGIN VARDE PEER CONTEXT'
        },
        { provider: 'google', project: 'repo:varde' }
      )
      const listedAfterVarde = new Map(listSessions(db, 'prompt_cleanup_ns', { nowMs: now }).sessions.map(s => [s.sessionId, s]))
      expect(listedAfterVarde.get('sess-varde-clipped')?.firstPrompt).toBe('Yes')
      expect(listedAfterVarde.get('sess-varde-literal')?.firstPrompt).toBe('BEGIN VARDE PEER CONTEXT')
      const clippedDetail = getSessionDetail({ db, namespace: 'prompt_cleanup_ns', sessionId: 'sess-varde-clipped', provider: 'google', nowMs: now })!
      expect(clippedDetail.injectionEvents[0]?.triggerPreview).toBe('Yes')
      expect(clippedDetail.extractionRuns[0]?.firstPrompt).toBe('Yes')
      const literalDetail = getSessionDetail({ db, namespace: 'prompt_cleanup_ns', sessionId: 'sess-varde-literal', provider: 'google', nowMs: now })!
      expect(literalDetail.injectionEvents[0]?.triggerPreview).toBe('BEGIN VARDE PEER CONTEXT')
      expect(literalDetail.extractionRuns[0]?.firstPrompt).toBe('BEGIN VARDE PEER CONTEXT')
      const extRunsById = new Map(listExtractionRuns(db, 'prompt_cleanup_ns', { nowMs: now }).runs.map(r => [r.runId, r]))
      expect(extRunsById.get('run-varde-clipped')?.firstPrompt).toBe('Yes')
      expect(extRunsById.get('run-varde-literal')?.firstPrompt).toBe('BEGIN VARDE PEER CONTEXT')
    } finally {
      pool.closeAll()
    }
  })

  it('stripTypePrefix, truncateAtWord, and formatReadableMemory produce clean summaries without mid-word cutoffs', () => {
    expect(stripTypePrefix('discovery: SQLite WAL mode')).toBe('SQLite WAL mode')
    expect(stripTypePrefix('WARNING: Don\'t force push')).toBe("Don't force push")
    expect(stripTypePrefix('Procedure : Deploy sidecar')).toBe('Deploy sidecar')
    expect(stripTypePrefix('error: ECONNREFUSED')).toBe('ECONNREFUSED')
    expect(stripTypePrefix('command: bun test')).toBe('bun test')
    expect(stripTypePrefix('Discoveries are cached locally')).toBe('Discoveries are cached locally')

    // Word-boundary truncation never chops mid-word like `run-mcp.s`
    const trunc = truncateAtWord('Run the local helper script run-mcp.sh before starting tests', 36)
    expect(trunc).toBe('Run the local helper script…')
    expect(trunc.length).toBeLessThanOrEqual(36)
    expect(trunc).not.toContain('run-mcp.s')

    // Exact boundary followed by space keeps the whole word
    expect(truncateAtWord('hello world again', 12)).toBe('hello world…')
    // Single unbroken token falls back cleanly within maxChars
    expect(truncateAtWord('abcdefghijklmnopqrstuvwxyz', 10)).toBe('abcdefghi…')
    // Long-URL fallback: does NOT collapse "fix <300-char URL>" to "fix…"
    const longUrlTrunc = truncateAtWord(`fix https://example.com/${'a'.repeat(300)}`, 60)
    expect(longUrlTrunc.length).toBe(60)
    expect(longUrlTrunc.startsWith('fix https://example.com/aaaa')).toBe(true)
    expect(longUrlTrunc.endsWith('…')).toBe(true)
    // Surrogate-pair safety: never emits an orphan high surrogate
    const emojiTrunc = truncateAtWord('🚀'.repeat(10), 4)
    expect(emojiTrunc).toBe('🚀…')
    expect(emojiTrunc.isWellFormed()).toBe(true)

    const disc: DiscoveryRecord = {
      id: 'd1',
      type: 'discovery',
      what: 'discovery: Use run-mcp.sh to start the stdio bridge',
      where: 'scripts/run-mcp.sh',
      evidence: 'Sets required env vars automatically',
      confidence: 'verified'
    }
    const fDisc = formatReadableMemory(disc)
    expect(fDisc.title).toBe('Use run-mcp.sh to start the stdio bridge')
    expect(fDisc.details).toBe('Sets required env vars automatically · Where: scripts/run-mcp.sh')
    expect(fDisc.summary).not.toMatch(/^discovery:/i)

    // Raw errorText starting with "Error:" must NOT be stripped by stripTypePrefix
    const err: ErrorRecord = {
      id: 'e1',
      type: 'error',
      errorText: 'Error: SQLITE_BUSY under concurrent writes',
      errorType: 'SQLiteError',
      cause: 'Missing busy_timeout pragma',
      resolution: 'Set PRAGMA busy_timeout = 5000',
      context: { project: 'repo:app' }
    }
    const fErr = formatReadableMemory(err)
    expect(fErr.title).toBe('Error: SQLITE_BUSY under concurrent writes')
    expect(fErr.details).toBe('Fix: Set PRAGMA busy_timeout = 5000 · Cause: Missing busy_timeout pragma')

    const warn: WarningRecord = {
      id: 'w1',
      type: 'warning',
      avoid: 'Calling async helpers inside db.transaction()',
      useInstead: 'Use sync in-tx helpers and refresh caches post-commit',
      reason: 'bun:sqlite transactions cannot await promises',
      severity: 'critical'
    }
    const fWarn = formatReadableMemory(warn)
    expect(fWarn.title).toBe('Avoid: Calling async helpers inside db.transaction()')
    expect(fWarn.details).toContain('Use instead: Use sync in-tx helpers')
    expect(fWarn.details).toContain('Why: bun:sqlite transactions cannot await promises')

    const proc: ProcedureRecord = {
      id: 'p1',
      type: 'procedure',
      name: 'Release sidecar',
      prerequisites: ['Clean git tree'],
      steps: ['Run pnpm build', 'Run bun test'],
      verification: 'GET /health returns 200',
      context: { project: 'repo:app' }
    }
    const fProc = formatReadableMemory(proc)
    expect(fProc.title).toBe('Release sidecar')
    expect(fProc.details).toBe('Requires: Clean git tree · 1. Run pnpm build 2. Run bun test · Verify: GET /health returns 200')

    const cmd: CommandRecord = {
      id: 'c1',
      type: 'command',
      command: 'bun test --bail',
      exitCode: 0,
      outcome: 'success',
      resolution: 'Fails fast on first broken assertion',
      context: { project: 'repo:app', cwd: '/repo', intent: 'Quick smoke test' }
    }
    const fCmd = formatReadableMemory(cmd)
    expect(fCmd.title).toBe('bun test --bail')
    expect(fCmd.details).toBe('Quick smoke test · Fails fast on first broken assertion')

    // formatMeRecordPayload exposes title & details directly (P1-4)
    for (const [rec, expected] of [
      [disc, fDisc],
      [err, fErr],
      [warn, fWarn],
      [proc, fProc],
      [cmd, fCmd]
    ] as const) {
      const payload = formatMeRecordPayload(rec)
      expect(payload.title).toBe(expected.title)
      expect(payload.details).toBe(expected.details)
    }
  })

  it('returns full clean title/details/snippet in getSessionDetail, clean topHelpful/matches, and SQL-limited recentMemories in overview', async () => {
    const now = 1_764_000_000_000
    const { pool, adapters, db } = createHarness('readable_overview_ns', now)

    try {
      const longWhat =
        'The MCP sidecar launcher script packages/proxy-server/scripts/run-mcp.sh configures the Unix socket path, internal secret header, and embedding fallback automatically so desktop clients can connect cleanly'
      await adapters.store.insert({
        id: 'mem-long',
        type: 'discovery',
        scope: 'project',
        project: 'repo:alpha',
        what: longWhat,
        where: 'scripts/run-mcp.sh',
        evidence: 'Verified across Claude Code and Codex',
        confidence: 'verified',
        sourceSessionId: 'sess-src-1',
        timestamp: now - 1_000,
        retrievalCount: 10,
        usageCount: 9,
        embedding: unitBasis(1)
      })

      // Insert 9 more active memories (total 10 active) + 1 deprecated (newest timestamp!)
      for (let i = 1; i <= 9; i += 1) {
        await adapters.store.insert({
          id: `mem-recent-${i}`,
          type: 'discovery',
          scope: 'project',
          project: 'repo:alpha',
          what: `Recent learning #${i}`,
          where: `src/file-${i}.ts`,
          evidence: `Evidence #${i}`,
          confidence: 'verified',
          sourceSessionId: i % 2 === 0 ? `sess-src-${i}` : undefined,
          timestamp: now - (i + 1) * 1_000,
          retrievalCount: 2,
          usageCount: 1,
          embedding: unitBasis(i + 2)
        })
      }
      await adapters.store.insert({
        id: 'mem-deprecated-newest',
        type: 'discovery',
        scope: 'project',
        project: 'repo:alpha',
        what: 'Deprecated item must not appear in recentMemories',
        where: 'old.ts',
        evidence: 'stale',
        confidence: 'tentative',
        deprecated: true,
        timestamp: now,
        embedding: unitBasis(15)
      })

      // Record injection event with polluted legacy snippet prefixes (both live & deleted memories)
      recordSessionInjectionEvent(db, {
        sessionId: 'sess-detail-clean',
        provider: 'anthropic',
        compactionEpoch: 0,
        project: 'repo:alpha',
        kind: 'prompt',
        status: 'injected',
        pipeline: 'stage2-rerank',
        triggerPreview: 'How does run-mcp.sh work?',
        injectedCount: 2,
        contextChars: 300,
        totalMs: 90,
        matches: [
          {
            id: 'mem-long',
            type: 'discovery',
            snippet: `discovery: ${longWhat}`
          },
          {
            id: 'mem-deleted',
            type: 'warning',
            snippet: 'warning: Never commit credentials or raw tokens to git history'
          }
        ],
        nowMs: now - 500
      })

      // Simulate an already-stored pre-upgrade truncated verdict snippet with `discovery:` prefix
      db.run(
        `UPDATE session_memory_verdicts SET snippet = ? WHERE session_id = 'sess-detail-clean' AND memory_id = 'mem-long'`,
        'discovery: The MCP sidecar launcher script packages/proxy-server/scripts/run-mcp.s'
      )

      const detail = getSessionDetail({
        db,
        namespace: 'readable_overview_ns',
        sessionId: 'sess-detail-clean',
        provider: 'anthropic',
        nowMs: now
      })!
      const liveItem = detail.injectedMemories.find(m => m.memoryId === 'mem-long')!
      const deletedItem = detail.injectedMemories.find(m => m.memoryId === 'mem-deleted')!

      // Live memory gets FULL clean title, details, and snippet (not cut off at `run-mcp.s`!)
      expect(liveItem.exists).toBe(true)
      expect(liveItem.title).toBe(longWhat)
      expect(liveItem.details).toBe('Verified across Claude Code and Codex · Where: scripts/run-mcp.sh')
      expect(liveItem.snippet).toContain('connect cleanly')
      expect(liveItem.snippet).not.toMatch(/^discovery:/i)

      // Deleted memory cleans leading type prefix cleanly
      expect(deletedItem.exists).toBe(false)
      expect(deletedItem.title).toBe('Never commit credentials or raw tokens to git history')
      expect(deletedItem.details).toBeNull()
      expect(deletedItem.snippet).toBe('Never commit credentials or raw tokens to git history')

      // Timeline match snippet is cleaned and word-boundary truncated (<= 160 chars, ends with …)
      const matchLong = detail.injectionEvents[0]!.matches.find(m => m.id === 'mem-long')!
      expect(matchLong.snippet).not.toMatch(/^discovery:/i)
      expect(matchLong.snippet.length).toBeLessThanOrEqual(160)
      expect(matchLong.snippet.endsWith('…')).toBe(true)
      expect(matchLong.snippet).not.toMatch(/run-mcp\.s$/)

      // Overview: topHelpful summary is word-boundary truncated & clean; recentMemories returns newest 8 active
      const overview = getMemoryOverview({
        db,
        namespace: 'readable_overview_ns',
        settings: adapters.settingsStore.loadSettings(),
        inProgressExtractions: 0,
        maintenanceRunning: false,
        nowMs: now
      })
      expect(overview.topHelpful[0]!.id).toBe('mem-long')
      expect(overview.topHelpful[0]!.summary.length).toBeLessThanOrEqual(160)
      expect(overview.topHelpful[0]!.summary.endsWith('…')).toBe(true)
      expect(overview.topHelpful[0]!.summary).not.toMatch(/^discovery:/i)

      expect(overview.recentMemories).toHaveLength(8)
      expect(overview.recentMemories.map(m => m.id)).toEqual([
        'mem-long',
        'mem-recent-1',
        'mem-recent-2',
        'mem-recent-3',
        'mem-recent-4',
        'mem-recent-5',
        'mem-recent-6',
        'mem-recent-7'
      ])
      expect(overview.recentMemories.some(m => m.id === 'mem-deprecated-newest')).toBe(false)
      expect(overview.recentMemories[0]).toEqual({
        id: 'mem-long',
        type: 'discovery',
        scope: 'project',
        project: 'repo:alpha',
        title: longWhat,
        details: 'Verified across Claude Code and Codex · Where: scripts/run-mcp.sh',
        summary: `${longWhat} — Verified across Claude Code and Codex · Where: scripts/run-mcp.sh`,
        timestamp: now - 1_000,
        sourceSessionId: 'sess-src-1',
        retrievalCount: 10,
        usageCount: 9,
        usageRatio: 0.9
      })
    } finally {
      pool.closeAll()
    }
  })

  it('filters sessions in SQL with hasActivity (injection_event_count, unique_injected_count, or extracted_count)', () => {
    const now = 1_764_000_000_000
    const { pool, adapters, db } = createHarness('has_activity_ns', now)

    try {
      // 1. Session with injection event
      recordSessionInjectionEvent(db, {
        sessionId: 'sess-inj',
        provider: 'anthropic',
        compactionEpoch: 0,
        project: 'repo:a',
        kind: 'prompt',
        status: 'injected',
        pipeline: 'legacy',
        triggerPreview: 'Prompt with injection',
        injectedCount: 1,
        contextChars: 100,
        totalMs: 40,
        matches: [{ id: 'm1', type: 'discovery', snippet: 'fact' }],
        nowMs: now - 4_000
      })

      // 2. Session with only unique_injected_count > 0 (e.g. backfilled verdicts without event log)
      db.run(
        `INSERT INTO session_history (
          session_id, provider, project, first_prompt, created_at, last_activity_at,
          injection_event_count, unique_injected_count, extracted_count
        ) VALUES ('sess-uniq-only', 'openai', 'repo:a', 'Backfilled chat', ?, ?, 0, 2, 0)`,
        now - 3_000,
        now - 3_000
      )

      // 3. Session with only extracted_count > 0
      recordExtractionInSessionHistory(db, {
        sessionId: 'sess-ext-only',
        provider: 'anthropic',
        project: 'repo:a',
        extractedCountDelta: 2,
        timestamp: now - 2_000,
        succeeded: true,
        firstPrompt: 'Session that learned facts'
      })

      // 4. Zero-activity throwaway session (no injections, no extractions)
      recordObservedSessionActivity(db, {
        sessionId: 'sess-empty',
        provider: 'openai',
        project: 'repo:a',
        userTurnDelta: 1,
        firstPromptCandidate: 'Just saying hi',
        nowMs: now - 1_000
      })

      const all = listSessions(db, 'has_activity_ns', { nowMs: now })
      expect(all.total).toBe(4)

      const activeOnly = listSessions(db, 'has_activity_ns', { hasActivity: true, nowMs: now })
      expect(activeOnly.total).toBe(3)
      expect(activeOnly.sessions.map(s => s.sessionId)).toEqual([
        'sess-ext-only',
        'sess-uniq-only',
        'sess-inj'
      ])

      const emptyOnly = listSessions(db, 'has_activity_ns', { hasActivity: false, nowMs: now })
      expect(emptyOnly.total).toBe(1)
      expect(emptyOnly.sessions.map(s => s.sessionId)).toEqual(['sess-empty'])

      // Overview exposes recentActiveSessions (activity-filtered in SQL) alongside recentSessions
      const ov = getMemoryOverview({
        db,
        namespace: 'has_activity_ns',
        settings: adapters.settingsStore.loadSettings(),
        inProgressExtractions: 0,
        maintenanceRunning: false,
        nowMs: now
      })
      expect(ov.kpis.sessionsInWindow).toBe(4)
      expect(ov.kpis.helpedSessionsInWindow).toBe(3)
      expect(ov.recentSessions.map(s => s.sessionId)).toEqual([
        'sess-empty',
        'sess-ext-only',
        'sess-uniq-only',
        'sess-inj'
      ])
      expect(ov.recentActiveSessions.map(s => s.sessionId)).toEqual([
        'sess-ext-only',
        'sess-uniq-only',
        'sess-inj'
      ])
    } finally {
      pool.closeAll()
    }
  })

  it('merges duplicate project path variants in overview byProject, matches canonical filters without suffix leaks, and Bayesian-ranks topHelpful', async () => {
    const now = 1_764_100_000_000
    const { pool, adapters, db } = createHarness('proj_merge_ns', now)
    try {
      // 1. Memories spread across repo:varde, /mnt/Programming/varde/, C:\work\varde, bare varde,
      //    plus prefix/suffix lookalikes (repo:varde-msg, repo:myvarde) that MUST stay excluded.
      await adapters.store.insert({
        id: 'm-varde-1',
        type: 'discovery',
        scope: 'project',
        what: 'Varde discovery via repo prefix',
        where: 'src/varde.ts',
        evidence: 'Observed in repo:varde',
        confidence: 'verified',
        project: 'repo:varde',
        timestamp: now - 6_000,
        retrievalCount: 1,
        usageCount: 1
      })
      await adapters.store.insert({
        id: 'm-varde-2',
        type: 'discovery',
        scope: 'project',
        what: 'Varde discovery via POSIX path with trailing slash',
        where: 'src/varde-worker.ts',
        evidence: 'Observed in /mnt/Programming/varde/',
        confidence: 'verified',
        project: '/mnt/Programming/varde/',
        timestamp: now - 5_000,
        retrievalCount: 9,
        usageCount: 6
      })
      await adapters.store.insert({
        id: 'm-varde-3',
        type: 'warning',
        scope: 'project',
        avoid: 'Varde warning via bare name',
        useInstead: 'Use canonical helper',
        reason: 'Must stay scoped',
        severity: 'warning',
        project: 'varde',
        timestamp: now - 4_000,
        retrievalCount: 5,
        usageCount: 0
      })
      await adapters.store.insert({
        id: 'm-varde-win',
        type: 'discovery',
        scope: 'project',
        what: 'Varde discovery via Windows path',
        where: 'src/win.ts',
        evidence: 'Observed in C:\\work\\varde',
        confidence: 'verified',
        project: 'C:\\work\\varde',
        timestamp: now - 3_000,
        retrievalCount: 0,
        usageCount: 0
      })
      await adapters.store.insert({
        id: 'm-other',
        type: 'discovery',
        scope: 'project',
        what: 'Sibling project (tail suffix) must stay separate',
        where: 'src/msg.ts',
        evidence: 'Observed in repo:varde-msg',
        confidence: 'verified',
        project: 'repo:varde-msg',
        timestamp: now - 2_000,
        retrievalCount: 3,
        usageCount: 2
      })
      await adapters.store.insert({
        id: 'm-head-lookalike',
        type: 'discovery',
        scope: 'project',
        what: 'Head-prefixed lookalike must NEVER match canonical varde filter',
        where: 'src/myvarde.ts',
        evidence: 'Observed in repo:myvarde',
        confidence: 'verified',
        project: 'repo:myvarde',
        timestamp: now - 1_000,
        retrievalCount: 0,
        usageCount: 0
      })

      // 2. Sessions spread across path variants + lookalikes
      recordObservedSessionActivity(db, {
        sessionId: 's-v1',
        provider: 'anthropic',
        project: 'repo:varde',
        userTurnDelta: 1,
        firstPromptCandidate: 'Varde repo session',
        nowMs: now - 5_000
      })
      recordObservedSessionActivity(db, {
        sessionId: 's-v2',
        provider: 'openai',
        project: '/mnt/Programming/varde/',
        userTurnDelta: 1,
        firstPromptCandidate: 'Varde path session',
        nowMs: now - 4_000
      })
      recordObservedSessionActivity(db, {
        sessionId: 's-other',
        provider: 'anthropic',
        project: 'repo:varde-msg',
        userTurnDelta: 1,
        firstPromptCandidate: 'Sibling session',
        nowMs: now - 3_000
      })
      recordObservedSessionActivity(db, {
        sessionId: 's-lookalike',
        provider: 'anthropic',
        project: 'repo:myvarde',
        userTurnDelta: 1,
        firstPromptCandidate: 'Lookalike session',
        nowMs: now - 2_000
      })

      const ov = getMemoryOverview({
        db,
        namespace: 'proj_merge_ns',
        settings: adapters.settingsStore.loadSettings(),
        inProgressExtractions: 0,
        maintenanceRunning: false,
        nowMs: now
      })

      // Overview byProject merges all 4 varde variants into one clean 'varde' entry (4 memories, 2 sessions)
      expect(ov.breakdowns.byProject).toEqual([
        { project: 'varde', memoryCount: 4, sessionCount: 2 },
        { project: 'myvarde', memoryCount: 1, sessionCount: 1 },
        { project: 'varde-msg', memoryCount: 1, sessionCount: 1 }
      ])

      // Bayesian-smoothed (u+1)/(r+3) topHelpful: 6/9 (0.583) > 2/3 (0.50, u=2) > 1/1 (0.50, u=1), and 0/5 is excluded!
      expect(ov.topHelpful.map(r => r.id)).toEqual(['m-varde-2', 'm-other', 'm-varde-1'])

      // Canonical project filter 'varde' matches all 4 memory variants + both sessions, NOT 'varde-msg' or 'repo:myvarde'
      const recsVarde = adapters.store.listRecordsPage({ project: 'varde' })
      expect(recsVarde.total).toBe(4)
      expect(recsVarde.records.map(r => r.id).sort()).toEqual(['m-varde-1', 'm-varde-2', 'm-varde-3', 'm-varde-win'])

      // Qualified filter stays exact
      const recsExact = adapters.store.listRecordsPage({ project: '/mnt/Programming/varde/' })
      expect(recsExact.total).toBe(1)
      expect(recsExact.records[0]!.id).toBe('m-varde-2')

      const sessVarde = listSessions(db, 'proj_merge_ns', { project: 'varde', nowMs: now })
      expect(sessVarde.total).toBe(2)
      expect(sessVarde.sessions.map(s => s.sessionId).sort()).toEqual(['s-v1', 's-v2'])
    } finally {
      pool.closeAll()
    }
  })
})
