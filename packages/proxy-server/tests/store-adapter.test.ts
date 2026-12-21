import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'bun:test'
import {
  DEFAULT_SETTINGS,
  findSimilarClustersCore,
  ingestExtractedRecords,
  lookupFailureMemoriesCore,
  retrieveContextCore,
  type CommandRecord,
  type DiscoveryRecord,
  type EmbeddingClient,
  type ErrorRecord,
  type WarningRecord
} from '@claude-memory/core'
import { NamespaceDbPool } from '../src/db.js'
import {
  DEFAULT_EXTRACTION_BACKOFF_BASE_MS,
  SettingsValidationError,
  SqliteExtractionRunStore,
  SqliteMaintenanceRunStore,
  SqliteMemoryStore,
  SqliteRetrievalTelemetryStore,
  SqliteSessionObserverStore,
  createNamespaceAdapters,
  createSqliteSessionInjectionRepo,
  insertPreparedMemoryBatch,
  pruneRetentionData
} from '../src/store-adapter.js'
import { VectorIndexCache } from '../src/vector-index.js'

const DIM = 1024
const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cm-proxy-store-test-'))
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

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

describe('store-adapter.ts — SqliteMemoryStore & auxiliary port adapters', () => {
  it('supports insert, getById, getByIds order preservation, query filters, iterate, update re-embed, deprecate/restore & prefix resolution', async () => {
    const root = makeTempDir()
    let now = 50_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    let embedCalls = 0
    const mockEmbedder: EmbeddingClient = {
      dimensions: DIM,
      async embed(texts) {
        embedCalls += 1
        return texts.map(t => new Float32Array(unitBasis(t.includes('updated') ? 99 : 5)))
      }
    }

    try {
      const { store } = createNamespaceAdapters({
        namespace: 'user_alice',
        dbPool: pool,
        vectorCache,
        embedder: mockEmbedder,
        clock
      })

      const cmd: CommandRecord = {
        id: '1111aaaa-0000-4000-8000-000000000001',
        type: 'command',
        command: 'bun test --bail',
        exitCode: 0,
        outcome: 'success',
        context: { project: '/srv/app', cwd: '/srv/app', intent: 'run unit tests fast' },
        scope: 'project',
        project: '/srv/app',
        timestamp: 1000,
        lastUsed: 1000,
        retrievalCount: 6,
        usageCount: 3,
        failureCount: 0
      }
      const errRec: ErrorRecord = {
        id: '2222bbbb-0000-4000-8000-000000000002',
        type: 'error',
        errorText: 'SQLITE_BUSY: database is locked at /var/run/db.sock',
        errorType: 'sqlite',
        resolution: 'Set PRAGMA busy_timeout = 5000 and WAL mode',
        context: { project: '/srv/app' },
        scope: 'global',
        project: '',
        timestamp: 2000,
        lastUsed: 2000,
        failureCount: 3,
        retrievalCount: 2,
        usageCount: 1,
        embedding: unitBasis(12)
      }
      const discRec: DiscoveryRecord = {
        id: '3333cccc-0000-4000-8000-000000000003',
        type: 'discovery',
        what: 'Auth middleware lives in /srv/api/auth.ts',
        where: '/srv/api/auth.ts',
        evidence: 'Read auth.ts',
        confidence: 'verified',
        scope: 'environment',
        project: '',
        volatility: 'evolving',
        ttlDays: 30,
        timestamp: 3000,
        lastUsed: 3000,
        embedding: unitBasis(25)
      }

      // cmd lacks embedding -> triggers mockEmbedder on insert
      await store.insert(cmd)
      expect(embedCalls).toBe(1)
      await store.insert(errRec)
      await store.insert(discRec)

      const fetched = await store.getById(cmd.id, { includeEmbedding: true })
      expect(fetched?.embedding).toHaveLength(DIM)
      expect(fetched?.embedding?.[5]).toBeCloseTo(1, 5)

      // getByIds preserves caller order
      const ordered = await store.getByIds([discRec.id, cmd.id, 'missing', errRec.id])
      expect(ordered.map(r => r.id)).toEqual([discRec.id, cmd.id, errRec.id])
      expect(ordered[0].embedding).toBeUndefined()

      // query filter parity
      const onlyShared = await store.query({
        filter: { onlySharedScopes: true, excludeDeprecated: true },
        limit: 10,
        offset: 0
      })
      expect(onlyShared.map(r => r.id)).toEqual([discRec.id, errRec.id])

      const highFail = await store.query({
        filter: { minFailureCount: 2, uncheckedField: 'lastConsolidationCheck' },
        limit: 10,
        offset: 0
      })
      expect(highFail.map(r => r.id)).toEqual([errRec.id])

      // iterate yields all 3 in ascending seq order (keyset pagination)
      const iterated: string[] = []
      for await (const rec of store.iterate({ filter: { excludeDeprecated: true } })) {
        iterated.push(rec.id)
      }
      expect(iterated).toEqual([cmd.id, errRec.id, discRec.id])

      // update changing content triggers re-embed and bumps timestamp
      now = 75_000
      const updated = await store.update(cmd.id, { command: 'bun test --updated' })
      expect(updated).toBe(true)
      expect(embedCalls).toBe(2)
      const afterUpdate = await store.getById(cmd.id, { includeEmbedding: true })
      expect(afterUpdate?.timestamp).toBe(75_000)
      expect(afterUpdate?.embedding?.[99]).toBeCloseTo(1, 5)

      // deprecate removes from active vector search & stats; restore re-indexes immediately
      expect(await store.patchMany([cmd.id], { deprecated: true, deprecatedAt: now, deprecatedReason: 'outdated' })).toBe(1)
      const statsDeprecated = store.getStats()
      expect(statsDeprecated.activeCount).toBe(2)
      expect(statsDeprecated.deprecatedCount).toBe(1)
      expect(statsDeprecated.totalCount).toBe(3)

      const simWhileDeprecated = await store.vectorSearchSimilar({
        embedding: unitBasis(99),
        limit: 5,
        similarityThreshold: 0.9,
        excludeDeprecated: true
      })
      expect(simWhileDeprecated).toEqual([])

      expect(
        await store.patchMany([cmd.id], {
          deprecated: false,
          deprecatedAt: null,
          deprecatedReason: null,
          supersedingRecordId: null
        })
      ).toBe(1)
      const simAfterRestore = await store.vectorSearchSimilar({
        embedding: unitBasis(99),
        limit: 5,
        similarityThreshold: 0.9,
        excludeDeprecated: true
      })
      expect(simAfterRestore.map(m => m.record.id)).toEqual([cmd.id])

      // prefix resolution
      expect((await store.resolveRecordByIdOrPrefix('1111')).status).toBe('prefix_too_short')
      const resolved = await store.resolveRecordByIdOrPrefix('2222bbbb')
      expect(resolved.status).toBe('resolved')
      if (resolved.status === 'resolved') {
        expect(resolved.matchedBy).toBe('prefix')
        expect(resolved.record.id).toBe(errRec.id)
      }
    } finally {
      pool.closeAll()
    }
  })

  it('passes lookupFailureMemoriesCore on 2-row small corpus and 50-row corpus', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const { store } = createNamespaceAdapters({
        namespace: 'failure_test',
        dbPool: pool,
        vectorCache
      })

      const unrelatedWarning: WarningRecord = {
        id: 'warn-0001-4000-8000-000000000001',
        type: 'warning',
        avoid: 'Using Vibma MCP server for creating or modifying Figma designs when running scripts',
        useInstead: 'Use Vibma only for reading Figma documents',
        reason: 'Creates broken layers when using automated calls without manual review',
        severity: 'warning',
        scope: 'global',
        project: '',
        timestamp: 1000,
        lastUsed: 1000,
        deprecated: false,
        embedding: unitBasis(30)
      }
      const glibError: ErrorRecord = {
        id: 'err-0002-4000-8000-000000000002',
        type: 'error',
        errorText: 'GLib-GObject:ERROR:../glib/gobject/gsignal.c:4084:invalid_closure_notify: assertion failed',
        errorType: 'runtime',
        resolution: 'Restart wireplumber user service after disabling bluez monitor plugin',
        context: { project: '/srv/audio' },
        scope: 'global',
        project: '',
        timestamp: 1000,
        lastUsed: 1000,
        deprecated: false,
        embedding: unitBasis(31)
      }

      await store.insert(unrelatedWarning)
      await store.insert(glibError)

      // Noise query sharing English words must not match
      const noiseRes = await lookupFailureMemoriesCore(
        {
          payload: {
            hook_event_name: 'PostToolUseFailure',
            session_id: 's1',
            transcript_path: '',
            cwd: '/srv/app',
            permission_mode: 'default',
            tool_name: 'Bash',
            tool_input: { command: 'python3 -c "print(\'creating designs when running\')"' },
            error: "Exit code 1\nTypeError: cannot use 'tuple' when creating without key"
          },
          project: '/srv/app'
        },
        store
      )
      expect(noiseRes.records).toEqual([])

      // Punctuation-glued GLib error matches even on N=2 corpus
      const glibRes = await lookupFailureMemoriesCore(
        {
          payload: {
            hook_event_name: 'PostToolUseFailure',
            session_id: 's2',
            transcript_path: '',
            cwd: '/srv/audio',
            permission_mode: 'default',
            tool_name: 'Bash',
            tool_input: { command: 'wireplumber' },
            error: 'Exit code 134\nGLib-GObject:ERROR:../glib/gobject/gsignal.c:4084:invalid_closure_notify: assertion failed'
          },
          project: '/srv/audio'
        },
        store
      )
      expect(glibRes.records.map(r => r.id)).toEqual([glibError.id])

      // Grow corpus to 50 rows and verify native FTS5 bm25 still matches accurately
      for (let i = 0; i < 48; i += 1) {
        await store.insert({
          id: `filler-${i}`,
          type: 'discovery',
          what: `Unrelated discovery item ${i} about nginx upstream timeouts`,
          where: `/etc/nginx/conf.d/${i}.conf`,
          evidence: 'Inspected config',
          confidence: 'verified',
          scope: 'project',
          project: '/srv/other',
          timestamp: 1000 + i,
          embedding: unitBasis(100 + i)
        })
      }

      const largeCorpusRes = await lookupFailureMemoriesCore(
        {
          payload: {
            hook_event_name: 'PostToolUseFailure',
            session_id: 's3',
            transcript_path: '',
            cwd: '/srv/audio',
            permission_mode: 'default',
            tool_name: 'Bash',
            tool_input: { command: 'wireplumber' },
            error: 'Exit code 134\nGLib-GObject:ERROR:../glib/gobject/gsignal.c:4084:invalid_closure_notify: assertion failed'
          },
          project: '/srv/audio'
        },
        store
      )
      expect(largeCorpusRes.records.map(r => r.id)).toEqual([glibError.id])
    } finally {
      pool.closeAll()
    }
  })

  it('supports hybridSearch diagnostic near-misses, multi-needle interleaving, and core retrieval/ingest/clustering pipelines', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    const queryVec = unitBasis(10)
    const embedder: EmbeddingClient = {
      dimensions: DIM,
      async embed(texts) {
        return texts.map(() => new Float32Array(queryVec))
      }
    }

    try {
      const { store, sessionStore } = createNamespaceAdapters({
        namespace: 'pipeline_ns',
        dbPool: pool,
        vectorCache,
        embedder
      })

      const highSimRec: DiscoveryRecord = {
        id: 'disc-high-1',
        type: 'discovery',
        what: 'Redis cache runs on port 6380 in staging',
        where: 'deploy/redis.yml',
        evidence: 'Checked compose file',
        confidence: 'verified',
        scope: 'project',
        project: '/srv/web',
        timestamp: 2000,
        embedding: unitBasis(10, 11, 0.1) // ~0.995 similarity
      }
      const nearMissRec: DiscoveryRecord = {
        id: 'disc-near-2',
        type: 'discovery',
        what: 'Postgres pool size is 20',
        where: 'src/db.ts',
        evidence: 'Read pool config',
        confidence: 'verified',
        scope: 'project',
        project: '/srv/web',
        timestamp: 2000,
        embedding: unitBasis(10, 12, 1.8) // ~0.485 similarity -> below 0.65
      }
      const broadNeedleRec: CommandRecord = {
        id: 'cmd-needle-a',
        type: 'command',
        command: 'docker compose up -d',
        exitCode: 0,
        outcome: 'success',
        context: { project: '/srv/web', cwd: '/srv/web', intent: 'start stack' },
        scope: 'project',
        project: '/srv/web',
        timestamp: 1500,
        embedding: unitBasis(50)
      }
      const rareNeedleRec: CommandRecord = {
        id: 'cmd-needle-b',
        type: 'command',
        command: 'prisma migrate deploy',
        exitCode: 0,
        outcome: 'success',
        context: { project: '/srv/web', cwd: '/srv/web', intent: 'apply database migrations' },
        scope: 'project',
        project: '/srv/web',
        timestamp: 1500,
        embedding: unitBasis(51)
      }

      await store.insert(highSimRec)
      await store.insert(nearMissRec)
      await store.insert(broadNeedleRec)
      await store.insert(rareNeedleRec)

      // Diagnostic search tracks similarity_below_threshold near-miss
      const diag = await store.hybridSearch({
        query: 'redis staging port',
        embedding: queryVec,
        project: '/srv/web',
        vectorWeight: 1,
        keywordWeight: 0,
        minSimilarity: 0.65,
        minScore: 0.5,
        limit: 5,
        diagnostic: true
      })
      expect(diag.qualified.map(q => q.record.id)).toEqual([highSimRec.id])
      expect(diag.nearMisses.some(m =>
        m.record.record.id === nearMissRec.id
        && m.exclusionReasons.some(e => e.reason === 'similarity_below_threshold')
      )).toBe(true)

      // Multi-needle interleaving retrieves both needles fairly
      const interleaved = await store.hybridSearch({
        query: 'docker',
        keywordQueries: ['docker', 'prisma'],
        project: '/srv/web',
        vectorWeight: 0,
        keywordWeight: 1,
        keywordLimit: 2,
        limit: 2
      })
      expect(interleaved.map(r => r.record.id).sort()).toEqual(['cmd-needle-a', 'cmd-needle-b'])

      // retrieveContextCore integration
      const retrieval = await retrieveContextCore(
        {
          prompt: 'Which port does redis staging run on?',
          cwd: '/srv/web',
          project: '/srv/web',
          sessionId: 'sess-ret-1',
          settings: DEFAULT_SETTINGS,
          injectionConfig: { maxRecords: 5, maxTokens: 2000 },
          signals: { errors: [], commands: [] }
        },
        {
          store,
          embedder,
          sessionStore
        }
      )
      expect(retrieval.injectedRecords.map(r => r.id)).toContain(highSimRec.id)
      expect(retrieval.context).toContain('6380')

      // ingestExtractedRecords integration (dedup skips exact semantic match >= threshold)
      const duplicateCandidate: DiscoveryRecord = {
        ...highSimRec,
        id: 'disc-dup-99',
        embedding: unitBasis(10, 11, 0.1)
      }
      const ingestResult = await ingestExtractedRecords(
        {
          records: [duplicateCandidate],
          sessionId: 'sess-ingest-1',
          settings: { ...DEFAULT_SETTINGS, enableWriteReconciliation: false, extractionDedupThreshold: 0.9 }
        },
        { store, embedder }
      )
      expect(ingestResult.skipped).toBe(1)

      // findSimilarClustersCore integration
      const clusterMember: DiscoveryRecord = {
        id: 'disc-cluster-2',
        type: 'discovery',
        what: 'Redis cache port is 6380 in staging environment',
        where: 'deploy/redis.yml',
        evidence: 'Compose',
        confidence: 'verified',
        scope: 'project',
        project: '/srv/web',
        timestamp: 2500,
        embedding: unitBasis(10, 11, 0.12)
      }
      await store.insert(clusterMember)
      const clusters = await findSimilarClustersCore(store, DEFAULT_SETTINGS, {
        similarityThreshold: 0.9,
        embedder
      })
      expect(clusters.length).toBe(1)
      expect(clusters[0].map(r => r.id).sort()).toEqual(['disc-cluster-2', 'disc-high-1'])
    } finally {
      pool.closeAll()
    }
  })

  it('implements SessionSuppressionStore CAS, VerdictCache, TokenUsageRecorder, RetrievalEventSource, and SqliteSettingsStore with tenant isolation', async () => {
    const root = makeTempDir()
    let now = 1_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    try {
      const alice = createNamespaceAdapters({ namespace: 'alice', dbPool: pool, vectorCache, clock })
      const bob = createNamespaceAdapters({ namespace: 'bob', dbPool: pool, vectorCache, clock })

      // 1. SessionSuppressionStore CAS
      expect(alice.sessionStore.load('s1')).toBeNull()
      const first = alice.sessionStore.updatePromptStateIfVersion('s1', {
        previousPromptEmbedding: unitBasis(1),
        lastPromptAt: '2026-11-24T10:00:00Z',
        expectedRetrievalStateVersion: 0
      })
      expect(first?.retrievalStateVersion).toBe(1)

      // Stale expected version returns null (CAS conflict)
      const conflict = alice.sessionStore.updatePromptStateIfVersion('s1', {
        previousPromptEmbedding: unitBasis(2),
        lastPromptAt: '2026-11-24T10:01:00Z',
        expectedRetrievalStateVersion: 0
      })
      expect(conflict).toBeNull()

      const updatedState = alice.sessionStore.updateRetrievalState('s1', {
        recentlyInjectedIds: ['m1', 'm2']
      })
      expect(updatedState?.retrievalStateVersion).toBe(2)
      expect(updatedState?.recentlyInjectedIds).toEqual(['m1', 'm2'])
      expect(bob.sessionStore.load('s1')).toBeNull()

      // 2. VerdictCache
      const d1: DiscoveryRecord = {
        id: 'v1',
        type: 'discovery',
        what: 'Fact A',
        where: 'a.ts',
        evidence: 'e1',
        confidence: 'verified',
        timestamp: 1000
      }
      const d2: DiscoveryRecord = {
        id: 'v2',
        type: 'discovery',
        what: 'Fact B',
        where: 'b.ts',
        evidence: 'e2',
        confidence: 'verified',
        timestamp: 1000
      }
      expect(alice.verdictCache.saveConsolidationNoMerge('same-type', [d1, d2], 'distinct files', 'claude-sonnet-5-5', now)).toBe(true)
      expect(alice.verdictCache.loadConsolidationNoMerge('same-type', [d1, d2], { backoffDays: 90, dryRun: false })).toEqual({
        reason: 'distinct files'
      })
      expect(bob.verdictCache.loadConsolidationNoMerge('same-type', [d1, d2], { backoffDays: 90, dryRun: false })).toBeNull()

      expect(alice.verdictCache.saveCurrentnessNoChange([d1, d2], 'claude-sonnet-5-5', now)).toBe(true)
      expect(alice.verdictCache.loadCurrentnessNoChange([d1, d2], { backoffDays: 90, dryRun: false })).toBe(true)

      // Advance past backoffDays -> dryRun returns null without deleting, non-dryRun cleans up
      now += 91 * 24 * 60 * 60 * 1000
      expect(alice.verdictCache.loadConsolidationNoMerge('same-type', [d1, d2], { backoffDays: 90, dryRun: true })).toBeNull()
      expect(alice.verdictCache.cleanupConsolidationNoMerge(90)).toBe(1)
      expect(alice.verdictCache.cleanupCurrentnessNoChange(90)).toBe(1)

      // 3. TokenUsageRecorder & RetrievalEventSource
      alice.tokenUsage.record({
        timestamp: now,
        source: 'extraction',
        model: 'claude-sonnet-5-5',
        sessionId: 's1',
        inputTokens: 100,
        outputTokens: 50,
        cacheCreationInputTokens: 20,
        cacheReadInputTokens: 40
      })
      expect(
        pool.getDb('alice').query<{ c: number }, []>('SELECT COUNT(*) AS c FROM token_usage_events').get()?.c
      ).toBe(1)
      expect(
        pool.getDb('bob').query<{ c: number }, []>('SELECT COUNT(*) AS c FROM token_usage_events').get()?.c
      ).toBe(0)

      alice.retrievalEvents.recordEvents([
        { id: 'm1', type: 'command', timestamp: now, groupId: 'g1', coInjectedIds: ['m2'] }
      ])
      expect(alice.retrievalEvents.listEvents(7)).toHaveLength(1)
      expect(bob.retrievalEvents.listEvents(7)).toHaveLength(0)

      // 4. SqliteSettingsStore
      const initialSettings = alice.settingsStore.loadSettings()
      expect(initialSettings.settings.maxRecords).toBe(DEFAULT_SETTINGS.maxRecords)
      expect(initialSettings.topK).toBe(DEFAULT_SETTINGS.maxRecords)

      const saved = alice.settingsStore.saveSettings({
        topK: 12,
        minSemanticSimilarity: 0.55,
        autoExtract: false
      })
      expect(saved.settings.maxRecords).toBe(12)
      expect(saved.topK).toBe(12)
      expect(saved.settings.minSemanticSimilarity).toBe(0.55)
      expect(saved.autoExtract).toBe(false)
      expect(saved.overrides).toEqual({
        maxRecords: 12,
        minSemanticSimilarity: 0.55,
        autoExtract: false
      })

      expect(() => alice.settingsStore.saveSettings({ minSemanticSimilarity: 2.5 })).toThrow(SettingsValidationError)
      expect(() => alice.settingsStore.saveSettings({ unknownKey: 1 } as never)).toThrow(SettingsValidationError)
      expect(bob.settingsStore.loadSettings().settings.maxRecords).toBe(DEFAULT_SETTINGS.maxRecords)
    } finally {
      pool.closeAll()
    }
  })

  it('covers batchUpdate, LIKE fallback, score_below_threshold diagnostics, and utility ordering without gate inflation', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const { store } = createNamespaceAdapters({
        namespace: 'edge_cases',
        dbPool: pool,
        vectorCache
      })

      const lowUtilityRec: CommandRecord = {
        id: 'edge-cmd-1',
        type: 'command',
        command: 'systemctl --user restart wireplumber',
        exitCode: 0,
        outcome: 'success',
        context: { project: '/srv/audio', cwd: '/srv/audio', intent: 'restart audio' },
        scope: 'project',
        project: '/srv/audio',
        timestamp: 1000,
        retrievalCount: 10,
        usageCount: 0,
        embedding: unitBasis(70)
      }
      const highUtilityRec: CommandRecord = {
        id: 'edge-cmd-2',
        type: 'command',
        command: 'systemctl --user status pipewire',
        exitCode: 0,
        outcome: 'success',
        context: { project: '/srv/audio', cwd: '/srv/audio', intent: 'check audio' },
        scope: 'project',
        project: '/srv/audio',
        timestamp: 1000,
        retrievalCount: 10,
        usageCount: 10,
        embedding: unitBasis(70)
      }
      // Similarity 0.72 * weight 0.7 = 0.504 -> passes minSimilarity 0.5 but fails minScore 0.65 (even with high usageCount!)
      const scoreGateMissRec: CommandRecord = {
        id: 'edge-cmd-3',
        type: 'command',
        command: 'pactl list sinks',
        exitCode: 0,
        outcome: 'success',
        context: { project: '/srv/audio', cwd: '/srv/audio', intent: 'list sinks' },
        scope: 'project',
        project: '/srv/audio',
        timestamp: 1000,
        retrievalCount: 10,
        usageCount: 10,
        embedding: unitBasis(70, 71, 0.96) // cos ~ 0.721
      }

      await store.insert(lowUtilityRec)
      await store.insert(highUtilityRec)
      await store.insert(scoreGateMissRec)

      // batchUpdate preserves embeddings and updates consolidation check timestamps
      const batchRes = await store.batchUpdate([lowUtilityRec, highUtilityRec], {
        lastConsolidationCheck: 123456
      })
      expect(batchRes.updated).toBe(2)
      expect(batchRes.failed).toBe(0)
      const fetchedBatch = await store.getByIds([lowUtilityRec.id, highUtilityRec.id], { includeEmbeddings: true })
      expect(fetchedBatch[0].lastConsolidationCheck).toBe(123456)
      expect(fetchedBatch[0].embedding).toHaveLength(DIM)

      // Utility orders highUtilityRec before lowUtilityRec, while scoreGateMissRec is excluded by relevance < minScore
      const diag = await store.hybridSearch({
        query: 'audio service',
        embedding: unitBasis(70),
        project: '/srv/audio',
        vectorWeight: 0.7,
        keywordWeight: 0,
        minSimilarity: 0.5,
        minScore: 0.65,
        usageRatioWeight: 0.2,
        limit: 10,
        diagnostic: true
      })
      expect(diag.qualified.map(r => r.record.id)).toEqual([highUtilityRec.id, lowUtilityRec.id])
      expect(diag.nearMisses.some(m =>
        m.record.record.id === scoreGateMissRec.id
        && m.exclusionReasons.some(e => e.reason === 'score_below_threshold')
      )).toBe(true)

      // LIKE fallback triggers on partial-token substring when FTS returns empty
      const likeHits = await store.bm25Search({
        query: 'wirepl',
        project: '/srv/audio'
      })
      expect(likeHits.map(h => h.record.id)).toEqual([lowUtilityRec.id])
      expect(likeHits[0].bm25Score).toBe(1)
    } finally {
      pool.closeAll()
    }
  })

  it('batchUpdate with includeEmbeddings: false preserves SQLite embeddings & VectorIndexCache searchability, and update without embedder preserves existing embedding', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const { store } = createNamespaceAdapters({
        namespace: 'batch_emb_preserve',
        dbPool: pool,
        vectorCache
      })

      const recA: DiscoveryRecord = {
        id: 'preserve-a',
        type: 'discovery',
        what: 'Redis runs on port 6379',
        where: 'redis.conf',
        evidence: 'checked config',
        confidence: 'verified',
        scope: 'project',
        project: '/srv/app',
        timestamp: 1000,
        embedding: unitBasis(15)
      }
      const recB: DiscoveryRecord = {
        id: 'preserve-b',
        type: 'discovery',
        what: 'SQLite uses WAL mode',
        where: 'db.ts',
        evidence: 'pragma check',
        confidence: 'verified',
        scope: 'project',
        project: '/srv/app',
        timestamp: 2000,
        embedding: unitBasis(16)
      }

      await store.insert(recA)
      await store.insert(recB)

      // Prime VectorIndexCache before batchUpdate
      const preHits = await store.vectorSearchSimilar({
        embedding: unitBasis(15),
        limit: 5,
        similarityThreshold: 0.9,
        project: '/srv/app'
      })
      expect(preHits.map(h => h.record.id)).toEqual(['preserve-a'])
      expect(vectorCache.isLoaded('batch_emb_preserve')).toBe(true)

      // Fetch without embeddings (default includeEmbeddings: false)
      const fetchedWithoutEmb = await store.query({
        filter: { excludeDeprecated: true },
        limit: 10,
        offset: 0,
        includeEmbeddings: false
      })
      expect(fetchedWithoutEmb).toHaveLength(2)
      expect(fetchedWithoutEmb.every(r => r.embedding === undefined)).toBe(true)

      // batchUpdate metadata & scope without passing embedding
      const res = await store.batchUpdate(fetchedWithoutEmb, {
        lastConsolidationCheck: 55_555,
        scope: 'global',
        project: ''
      })
      expect(res.updated).toBe(2)
      expect(res.failed).toBe(0)

      // SQLite embedding & embedding_dim must still be intact
      const db = pool.getDb('batch_emb_preserve')
      const rawRow = db
        .query<{ embedding_dim: number; embedding_len: number | null }, [string]>(
          'SELECT embedding_dim, length(embedding) AS embedding_len FROM memories WHERE id = ?'
        )
        .get('preserve-a')
      expect(rawRow?.embedding_dim).toBe(DIM)
      expect(rawRow?.embedding_len).toBe(DIM * 4)

      const hydrated = await store.getById('preserve-a', { includeEmbedding: true })
      expect(hydrated?.embedding).toHaveLength(DIM)
      expect(hydrated?.embedding?.[15]).toBeCloseTo(1, 5)
      expect(hydrated?.lastConsolidationCheck).toBe(55_555)
      expect(hydrated?.scope).toBe('global')

      // VectorIndexCache remains searchable AND reflects patched scope metadata (now shared global)
      const postHits = await store.vectorSearchSimilar({
        embedding: unitBasis(15),
        limit: 5,
        similarityThreshold: 0.9,
        includeSharedScopes: true
      })
      expect(postHits.map(h => h.record.id)).toEqual(['preserve-a'])

      // batchUpdate deprecate removes from active cache; batchUpdate restore re-indexes from preserved SQLite BLOB
      const refetchedB = (await store.getById('preserve-b'))!
      await store.batchUpdate([refetchedB], { deprecated: true })
      expect(
        await store.vectorSearchSimilar({
          embedding: unitBasis(16),
          limit: 5,
          similarityThreshold: 0.9,
          includeSharedScopes: true,
          excludeDeprecated: true
        })
      ).toEqual([])
      await store.batchUpdate([{ ...refetchedB, deprecated: true }], { deprecated: false })
      const restoredHits = await store.vectorSearchSimilar({
        embedding: unitBasis(16),
        limit: 5,
        similarityThreshold: 0.9,
        includeSharedScopes: true,
        excludeDeprecated: true
      })
      expect(restoredHits.map(h => h.record.id)).toEqual(['preserve-b'])

      // update() when needsEmbeddingRefresh is true and embedder is undefined preserves existing embedding
      const updatedNoEmbedder = await store.update('preserve-a', {
        what: 'Redis runs on port 6380 in production'
      })
      expect(updatedNoEmbedder).toBe(true)
      const afterContentUpdate = await store.getById('preserve-a', { includeEmbedding: true })
      expect(afterContentUpdate?.embedding).toHaveLength(DIM)
      expect(afterContentUpdate?.embedding?.[15]).toBeCloseTo(1, 5)
      const vecAfterContentUpdate = await store.vectorSearchSimilar({
        embedding: unitBasis(15),
        limit: 5,
        similarityThreshold: 0.9,
        includeSharedScopes: true
      })
      expect(vecAfterContentUpdate.map(h => h.record.id)).toEqual(['preserve-a'])
    } finally {
      pool.closeAll()
    }
  })

  it('hybridSearch onlySharedScopes without project returns both global and environment records, and excludeDeprecated: undefined is consistent across keyword & vector branches', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const { store } = createNamespaceAdapters({
        namespace: 'scope_dep_parity',
        dbPool: pool,
        vectorCache
      })

      const globalRec: DiscoveryRecord = {
        id: 'shared-global-1',
        type: 'discovery',
        what: 'Shared telemetry token lives in vault',
        where: 'vault/config.json',
        evidence: 'checked vault',
        confidence: 'verified',
        scope: 'global',
        project: '',
        timestamp: 1000,
        embedding: unitBasis(20)
      }
      const envRec: DiscoveryRecord = {
        id: 'shared-env-1',
        type: 'discovery',
        what: 'Shared environment bun runtime path is /usr/local/bin/bun',
        where: '/etc/profile',
        evidence: 'which bun',
        confidence: 'verified',
        scope: 'environment',
        project: '',
        timestamp: 2000,
        embedding: unitBasis(20)
      }
      const projRec: DiscoveryRecord = {
        id: 'proj-only-1',
        type: 'discovery',
        what: 'Shared project local fixture only',
        where: 'src/fixture.ts',
        evidence: 'local',
        confidence: 'verified',
        scope: 'project',
        project: '/srv/some-project',
        timestamp: 3000,
        embedding: unitBasis(20)
      }
      const depRec: DiscoveryRecord = {
        id: 'deprecated-rec-1',
        type: 'discovery',
        what: 'Deprecated legacy zzz_unique_marker setting',
        where: 'legacy.ts',
        evidence: 'old',
        confidence: 'verified',
        scope: 'project',
        project: '/srv/dep-app',
        timestamp: 4000,
        deprecated: true,
        embedding: unitBasis(21)
      }

      await store.insert(globalRec)
      await store.insert(envRec)
      await store.insert(projRec)
      await store.insert(depRec)

      // 1. onlySharedScopes: true without project — vector branch
      const vecShared = await store.hybridSearch({
        query: '',
        embedding: unitBasis(20),
        onlySharedScopes: true,
        excludeDeprecated: true,
        vectorWeight: 1,
        keywordWeight: 0,
        minSimilarity: 0.5,
        minScore: 0.1,
        limit: 10
      })
      expect(vecShared.map(r => r.record.id).sort()).toEqual(['shared-env-1', 'shared-global-1'])

      // 2. onlySharedScopes: true without project — keyword branch
      const kwShared = await store.hybridSearch({
        query: 'Shared',
        onlySharedScopes: true,
        excludeDeprecated: true,
        vectorWeight: 0,
        keywordWeight: 1,
        minScore: 0,
        limit: 10
      })
      expect(kwShared.map(r => r.record.id).sort()).toEqual(['shared-env-1', 'shared-global-1'])

      // 3. Deprecated records are excluded by default across keyword and vector branches
      const hybridOmittedDep = await store.hybridSearch({
        query: 'zzz_unique_marker',
        embedding: unitBasis(21),
        project: '/srv/dep-app',
        includeGlobal: false,
        vectorWeight: 0.5,
        keywordWeight: 0.5,
        minSimilarity: 0.5,
        minScore: 0.1,
        limit: 10
      })
      expect(hybridOmittedDep).toEqual([])

      // Keyword branch with excludeDeprecated: false still finds deprecated text match
      const kwIncludeDep = await store.hybridSearch({
        query: 'zzz_unique_marker',
        project: '/srv/dep-app',
        includeGlobal: false,
        excludeDeprecated: false,
        vectorWeight: 0,
        keywordWeight: 1,
        minScore: 0,
        limit: 10
      })
      expect(kwIncludeDep.map(r => r.record.id)).toEqual(['deprecated-rec-1'])

      // With excludeDeprecated: true, both branches exclude it
      const hybridExcludedDep = await store.hybridSearch({
        query: 'zzz_unique_marker',
        embedding: unitBasis(21),
        project: '/srv/dep-app',
        includeGlobal: false,
        excludeDeprecated: true,
        vectorWeight: 0.5,
        keywordWeight: 0.5,
        minSimilarity: 0.5,
        minScore: 0.1,
        limit: 10
      })
      expect(hybridExcludedDep).toEqual([])
    } finally {
      pool.closeAll()
    }
  })

  it('small-corpus (N < 25) bm25Search & lookupFailureMemoriesCore align with FTS5 Porter stemming and NFD diacritic folding', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const { store } = createNamespaceAdapters({
        namespace: 'porter_diacritic_ns',
        dbPool: pool,
        vectorCache
      })

      const createRec: ErrorRecord = {
        id: 'porter-create-1',
        type: 'error',
        errorText: 'EACCES: failed to create database migration lockfile',
        errorType: 'filesystem',
        resolution: 'Use create migration script with writable directory',
        context: { project: '/srv/app' },
        scope: 'project',
        project: '/srv/app',
        timestamp: 1000,
        embedding: unitBasis(40)
      }
      const connectRec: ErrorRecord = {
        id: 'porter-connect-2',
        type: 'error',
        errorText: 'Postgres pool connections exhausted during startup',
        errorType: 'database',
        resolution: 'Increase max connections on postgres pool',
        context: { project: '/srv/app' },
        scope: 'project',
        project: '/srv/app',
        timestamp: 2000,
        embedding: unitBasis(41)
      }
      const cafeRec: DiscoveryRecord = {
        id: 'diacritic-cafe-3',
        type: 'discovery',
        what: 'Sample café fixture endpoint runs on port 4040',
        where: 'tests/cafe.ts',
        evidence: 'read fixture',
        confidence: 'verified',
        scope: 'project',
        project: '/srv/app',
        timestamp: 3000,
        embedding: unitBasis(42)
      }
      const fillerRec: DiscoveryRecord = {
        id: 'filler-noise-4',
        type: 'discovery',
        what: 'Nginx reload command uses systemctl reload nginx',
        where: 'docs/ops.md',
        evidence: 'ops',
        confidence: 'verified',
        scope: 'project',
        project: '/srv/app',
        timestamp: 4000,
        embedding: unitBasis(43)
      }

      await store.insert(createRec)
      await store.insert(connectRec)
      await store.insert(cafeRec)
      await store.insert(fillerRec)

      // Porter stem matches in N < 25 corpus must NOT collapse to 1e-6
      const createdHits = await store.bm25Search({ query: 'created', project: '/srv/app' })
      expect(createdHits.map(h => h.record.id)).toEqual(['porter-create-1'])
      expect(createdHits[0].bm25Score).toBeGreaterThan(0.2)

      const connectingHits = await store.bm25Search({ query: 'connecting', project: '/srv/app' })
      expect(connectingHits.map(h => h.record.id)).toEqual(['porter-connect-2'])
      expect(connectingHits[0].bm25Score).toBeGreaterThan(0.2)

      // Diacritic folding matches café <-> cafe in both directions
      const cafeAsciiQuery = await store.bm25Search({ query: 'cafe', project: '/srv/app' })
      expect(cafeAsciiQuery.map(h => h.record.id)).toEqual(['diacritic-cafe-3'])
      expect(cafeAsciiQuery[0].bm25Score).toBeGreaterThan(0.2)

      const cafeAccentedQuery = await store.bm25Search({ query: 'café', project: '/srv/app' })
      expect(cafeAccentedQuery.map(h => h.record.id)).toEqual(['diacritic-cafe-3'])
      expect(cafeAccentedQuery[0].bm25Score).toBeGreaterThan(0.2)

      // lookupFailureMemoriesCore matches literal normalized error recurrences on small corpora
      const failureRes = await lookupFailureMemoriesCore(
        {
          payload: {
            hook_event_name: 'PostToolUseFailure',
            session_id: 'sess-porter',
            transcript_path: '',
            cwd: '/srv/app',
            permission_mode: 'default',
            tool_name: 'Bash',
            tool_input: { command: 'psql' },
            error: 'Exit code 1\nFATAL: Postgres pool connections exhausted during startup'
          },
          project: '/srv/app'
        },
        store
      )
      expect(failureRes.records.map(r => r.id)).toEqual(['porter-connect-2'])
    } finally {
      pool.closeAll()
    }
  })

  it('supports commitInjectionTx suppression CAS semantics, window eviction, and counted/rated memory counts', () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    const repo = createSqliteSessionInjectionRepo()

    try {
      const { sessionStore } = createNamespaceAdapters({
        namespace: 'suppression_cas',
        dbPool: pool,
        vectorCache
      })
      const db = pool.getDb('suppression_cas')

      // Initial insert when session does not exist yet
      repo.commitInjectionTx(db, {
        sessionId: 'sess-sup-1',
        provider: 'anthropic',
        epoch: 0,
        anchorKey: 'p:1',
        anchorKind: 'prompt',
        occurrenceIdx: 0,
        injectedText: 'ctx1',
        memoryIds: ['m1', 'm2'],
        suppression: { enabled: true, windowSize: 3, expectedRetrievalStateVersion: 0 },
        nowMs: 1000
      })
      const first = sessionStore.load('sess-sup-1')
      expect(first?.retrievalStateVersion).toBe(1)
      expect(first?.recentlyInjectedIds).toEqual(['m1', 'm2'])
      expect(first?.countedMemoryCount).toBe(0)
      expect(first?.ratedMemoryCount).toBe(0)

      // Stale CAS version does not overwrite recentlyInjectedIds
      repo.commitInjectionTx(db, {
        sessionId: 'sess-sup-1',
        provider: 'anthropic',
        epoch: 0,
        anchorKey: 'p:2',
        anchorKind: 'prompt',
        occurrenceIdx: 0,
        injectedText: 'ctx2',
        memoryIds: ['m3'],
        suppression: { enabled: true, windowSize: 3, expectedRetrievalStateVersion: 0 },
        nowMs: 2000
      })
      expect(sessionStore.load('sess-sup-1')?.recentlyInjectedIds).toEqual(['m1', 'm2'])
      expect(sessionStore.load('sess-sup-1')?.retrievalStateVersion).toBe(1)

      // Matching version refreshes & enforces windowSize=3
      repo.commitInjectionTx(db, {
        sessionId: 'sess-sup-1',
        provider: 'anthropic',
        epoch: 0,
        anchorKey: 'p:3',
        anchorKind: 'prompt',
        occurrenceIdx: 0,
        injectedText: 'ctx3',
        memoryIds: ['m1', 'm3', 'm4'],
        suppression: { enabled: true, windowSize: 3, expectedRetrievalStateVersion: 1 },
        nowMs: 3000
      })
      const second = sessionStore.load('sess-sup-1')
      expect(second?.retrievalStateVersion).toBe(2)
      expect(second?.recentlyInjectedIds).toEqual(['m1', 'm3', 'm4'])

      // Unconditional call preserves existing version increment & window eviction
      repo.commitInjectionTx(db, {
        sessionId: 'sess-sup-1',
        provider: 'anthropic',
        epoch: 0,
        anchorKey: 'p:4',
        anchorKind: 'prompt',
        occurrenceIdx: 0,
        injectedText: 'ctx4',
        memoryIds: ['m5'],
        suppression: { enabled: true, windowSize: 3 },
        nowMs: 4000
      })
      const third = sessionStore.load('sess-sup-1')
      expect(third?.retrievalStateVersion).toBe(3)
      expect(third?.recentlyInjectedIds).toEqual(['m3', 'm4', 'm5'])
    } finally {
      pool.closeAll()
    }
  })

  it('implements SqliteSessionObserverStore, SqliteExtractionRunStore, SqliteMaintenanceRunStore, and SqliteRetrievalTelemetryStore', () => {
    const root = makeTempDir()
    let now = 1_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    try {
      const observerStore = new SqliteSessionObserverStore({
        namespace: 'obs_repo_ns',
        dbPool: pool,
        clock
      })
      const adapters = createNamespaceAdapters({
        namespace: 'obs_repo_ns',
        dbPool: pool,
        vectorCache,
        clock
      })

      // Seed session_injections and injected_memories_json on active_sessions
      const db = pool.getDb('obs_repo_ns')
      db.run(
        `INSERT INTO session_injections (
          session_id, provider, anchor_key, occurrence_idx, injected_text, memory_ids_json, compaction_epoch, created_at
        ) VALUES (?, 'anthropic', 'prompt:h1', 0, 'ctx', '["m1"]', 0, ?)`,
        'sess-obs-1',
        now
      )

      const s1 = observerStore.appendEvents({
        sessionId: 'sess-obs-1',
        provider: 'anthropic',
        project: 'repo:app',
        cwd: '/srv/app',
        events: [{ type: 'user', text: 'first prompt', timestampMs: now }],
        nowMs: now
      })
      expect(s1.events).toHaveLength(1)
      expect(s1.project).toBe('repo:app')
      expect(s1.lastExtractedEventIdx).toBe(0)

      now += 500
      const s2 = observerStore.appendEvents({
        sessionId: 'sess-obs-1',
        provider: 'anthropic',
        events: [{ type: 'assistant', text: 'first reply', timestampMs: now }],
        nowMs: now
      })
      expect(s2.events).toHaveLength(2)
      expect(s2.project).toBe('repo:app')
      expect(s2.lastSeenAt).toBe(1_000_500)

      // Set injected_memories_json directly and verify markMemoriesRated preserves it
      const injectedJson = JSON.stringify([
        { id: 'm1', snippet: 'disc: s1', injectedAt: now },
        { id: 'm2', snippet: 'disc: s2', injectedAt: now }
      ])
      db.run(
        'UPDATE active_sessions SET injected_memories_json = ? WHERE session_id = ?',
        injectedJson,
        'sess-obs-1'
      )

      observerStore.advanceExtractedEventIdx('sess-obs-1', 2)
      observerStore.advanceExtractedEventIdx('sess-obs-1', 1) // monotonic MAX
      observerStore.markRetrievalCounted('sess-obs-1', 1)
      observerStore.markMemoriesRated('sess-obs-1', ['m1', 'm1'], {
        countedMemoryCount: 2,
        ratedMemoryCount: 1
      })
      observerStore.markMemoriesRated('sess-obs-1', ['m2'], {
        countedMemoryCount: 2,
        ratedMemoryCount: 2
      })

      const reloaded = observerStore.loadSession('sess-obs-1')
      expect(reloaded?.lastExtractedEventIdx).toBe(2)
      expect(reloaded?.countedMemoryCount).toBe(2)
      expect(reloaded?.ratedMemoryCount).toBe(2)
      expect(reloaded?.ratedMemoryIds).toEqual(['m1', 'm2'])
      expect(reloaded?.injectedMemories.map(m => m.id)).toEqual(['m1', 'm2'])

      // Idle listing and pruning (must preserve session_injections!)
      expect(observerStore.listIdleSessions(1_000_499)).toEqual([])
      expect(observerStore.listIdleSessions(1_000_500)).toEqual([
        { sessionId: 'sess-obs-1', provider: 'anthropic', lastSeenAt: 1_000_500 }
      ])
      expect(observerStore.pruneIdleSessionRetainingWatermark('sess-obs-1', 1_000_499)).toBe(false)
      expect(observerStore.pruneIdleSessionRetainingWatermark('sess-obs-1', 1_000_500)).toBe(true)
      expect(observerStore.loadSession('sess-obs-1')).toBeNull()

      const injRows = db
        .query<{ c: number }, [string]>('SELECT COUNT(*) AS c FROM session_injections WHERE session_id = ?')
        .get('sess-obs-1')
      expect(injRows?.c).toBe(1)

      // SqliteExtractionRunStore
      const extStore = new SqliteExtractionRunStore({ namespace: 'obs_repo_ns', dbPool: pool, clock })
      extStore.saveRun({
        runId: 'run-ok-1',
        sessionId: 'sess-obs-1',
        transcriptPath: '',
        timestamp: 100_000,
        recordCount: 1,
        parseErrorCount: 0,
        extractedRecordIds: ['r1'],
        duration: 50,
        extractedEventCount: 2
      })
      extStore.saveRun({
        runId: 'run-fail-2',
        sessionId: 'sess-obs-1',
        transcriptPath: '',
        timestamp: 200_000,
        recordCount: 0,
        parseErrorCount: 0,
        extractedRecordIds: [],
        duration: 20,
        error: { kind: 'api_error', status: 500, message: 'boom' }
      })
      const extRows = db
        .query<{ run_id: string }, [string]>(
          'SELECT run_id FROM extraction_runs WHERE session_id = ? ORDER BY timestamp DESC'
        )
        .all('sess-obs-1')
      expect(extRows.map(r => r.run_id)).toEqual(['run-fail-2', 'run-ok-1'])

      now = 1_000_000 + 10 * 24 * 60 * 60 * 1000
      const deletedExt = extStore.cleanupOldRuns(7)
      expect(deletedExt).toBe(2)

      // SqliteMaintenanceRunStore
      const maintStore = new SqliteMaintenanceRunStore({ namespace: 'obs_repo_ns', dbPool: pool, clock })
      maintStore.saveRun({
        runId: 'm-full-1',
        timestamp: now - 5_000,
        dryRun: false,
        trigger: 'auto',
        operations: ['quality-deprecation', 'stale-check'],
        results: [],
        summary: {
          totalActions: 0,
          totalDeprecated: 0,
          totalUpdated: 0,
          totalMerged: 0,
          totalPromoted: 0,
          totalSuggestions: 0,
          operationsRun: 2,
          operationsFailed: 0
        },
        duration: 10,
        hasErrors: false
      })
      maintStore.saveRun({
        runId: 'm-dry-2',
        timestamp: now - 1_000,
        dryRun: true,
        trigger: 'dashboard',
        operations: ['quality-deprecation', 'stale-check'],
        results: [],
        summary: {
          totalActions: 0,
          totalDeprecated: 0,
          totalUpdated: 0,
          totalMerged: 0,
          totalPromoted: 0,
          totalSuggestions: 0,
          operationsRun: 2,
          operationsFailed: 0
        },
        duration: 5,
        hasErrors: false
      })
      expect(maintStore.getLastRun()?.runId).toBe('m-dry-2')
      expect(maintStore.getLastRun({ excludeDryRun: true, fullOnly: true })?.runId).toBe('m-full-1')
      expect(maintStore.getLastRun({ minOperations: 3 })).toBeNull()
      const maintRowIds = db
        .query<{ run_id: string }, []>('SELECT run_id FROM maintenance_runs ORDER BY timestamp DESC')
        .all()
        .map(r => r.run_id)
      expect(maintRowIds).toEqual(['m-dry-2', 'm-full-1'])

      // SqliteRetrievalTelemetryStore
      const telStore = new SqliteRetrievalTelemetryStore({ namespace: 'obs_repo_ns', dbPool: pool })
      telStore.record({
        timestamp: now,
        sessionId: 'sess-obs-1',
        project: 'repo:app',
        pipeline: 'stage2-rerank',
        status: 'injected',
        injectedCount: 2,
        totalMs: 14,
        payload: { stage1CandidateCount: 5 }
      })
      const recent = telStore.listRecent(10)
      expect(recent).toHaveLength(1)
      expect(recent[0].status).toBe('injected')
      expect(recent[0].payload).toEqual({ stage1CandidateCount: 5 })
      expect(adapters.namespace).toBe('obs_repo_ns')
    } finally {
      pool.closeAll()
    }
  })

  it('syncs VectorIndexCache and getStats().byProject when store.update() clears or changes project', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const { store } = createNamespaceAdapters({
        namespace: 'store_proj_sync',
        dbPool: pool,
        vectorCache
      })

      await store.insert({
        id: 'cmd-sync-1',
        type: 'command',
        command: 'bun run build',
        exitCode: 0,
        outcome: 'success',
        scope: 'project',
        project: 'repo:alpha',
        context: { project: 'repo:alpha', cwd: '/work/alpha', intent: 'build app' },
        timestamp: 1000,
        embedding: unitBasis(12)
      })

      // Prime VectorIndexCache
      const preAlpha = await store.vectorSearchSimilar({
        embedding: unitBasis(12),
        limit: 5,
        similarityThreshold: 0.9,
        project: 'repo:alpha'
      })
      expect(preAlpha.map(h => h.record.id)).toEqual(['cmd-sync-1'])
      expect(vectorCache.isLoaded('store_proj_sync')).toBe(true)

      // Change project via context.project -> VectorIndexCache & getStats() reflect repo:beta immediately
      await store.update('cmd-sync-1', { context: { project: 'repo:beta', cwd: '/work/alpha', intent: 'build app' } })
      const missAlpha = await store.vectorSearchSimilar({
        embedding: unitBasis(12),
        limit: 5,
        similarityThreshold: 0.9,
        project: 'repo:alpha'
      })
      expect(missAlpha).toEqual([])
      const hitBeta = await store.vectorSearchSimilar({
        embedding: unitBasis(12),
        limit: 5,
        similarityThreshold: 0.9,
        project: 'repo:beta'
      })
      expect(hitBeta.map(h => h.record.id)).toEqual(['cmd-sync-1'])
      expect(store.getStats().byProject).toEqual({ 'repo:beta': 1 })

      // Clear project explicitly via scope: 'environment' + project: '' -> VectorIndexCache & getStats() move to '(global)'
      await store.update('cmd-sync-1', { scope: 'environment', project: '' })
      const missBeta = await store.vectorSearchSimilar({
        embedding: unitBasis(12),
        limit: 5,
        similarityThreshold: 0.9,
        project: 'repo:beta'
      })
      expect(missBeta).toEqual([])
      const hitShared = await store.vectorSearchSimilar({
        embedding: unitBasis(12),
        limit: 5,
        similarityThreshold: 0.9,
        includeSharedScopes: true
      })
      expect(hitShared.map(h => h.record.id)).toEqual(['cmd-sync-1'])
      expect(store.getStats().byProject).toEqual({ '(global)': 1 })
    } finally {
      pool.closeAll()
    }
  })

  it('prevents insertion-order vector truncation before EB utility (equal-cosine N=1/3/300, scoreMargin, Stage-1 usageRatioWeight=0, excludeDeprecated=false)', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const makeRecord = (
        id: string,
        embedding: number[],
        opts: { retrievalCount?: number; usageCount?: number; deprecated?: boolean; what?: string } = {}
      ): DiscoveryRecord => ({
        id,
        type: 'discovery',
        what: opts.what ?? `Discovery ${id}`,
        where: 'src/app.ts',
        evidence: 'verified',
        confidence: 'verified',
        scope: 'project',
        project: '/srv/tie-app',
        timestamp: 1000,
        retrievalCount: opts.retrievalCount ?? 0,
        usageCount: opts.usageCount ?? 0,
        deprecated: opts.deprecated ?? false,
        embedding
      })

      // 1. N=1, N=3, and overflow N=300 equal-cosine records: helpful record inserted LAST wins limit: 1
      for (const nUnused of [1, 3, 300]) {
        const ns = `tie_n_${nUnused}`
        const { store } = createNamespaceAdapters({ namespace: ns, dbPool: pool, vectorCache })
        const vec = unitBasis(30)
        for (let i = 0; i < nUnused; i += 1) {
          await store.insert(makeRecord(`unused-${i}`, vec))
        }
        await store.insert(makeRecord('helpful-last', vec, { retrievalCount: 5, usageCount: 5 }))

        const hits = await store.hybridSearch({
          query: 'tie check',
          embedding: vec,
          project: '/srv/tie-app',
          limit: 1,
          vectorWeight: 1,
          keywordWeight: 0,
          usageRatioWeight: 0.2,
          minSimilarity: 0.5,
          minScore: 0.5
        })
        expect(hits.map(h => h.record.id)).toEqual(['helpful-last'])

        // Also verify cold-cache reload from SQLite produces the same winner
        vectorCache.invalidate(ns)
        const coldHits = await store.hybridSearch({
          query: 'tie check',
          embedding: vec,
          project: '/srv/tie-app',
          limit: 1,
          vectorWeight: 1,
          keywordWeight: 0,
          usageRatioWeight: 0.2,
          minSimilarity: 0.5,
          minScore: 0.5
        })
        expect(coldHits.map(h => h.record.id)).toEqual(['helpful-last'])
      }

      // 2. Lower-cosine high-utility record beats higher-cosine unused record within scoreMargin
      {
        const { store } = createNamespaceAdapters({ namespace: 'margin_ns', dbPool: pool, vectorCache })
        const queryVec = unitBasis(40)
        const highCosUnusedVec = unitBasis(40) // cos = 1.0
        const lowerCosHelpfulVec = unitBasis(40, 41, 0.35) // cos ~ 0.9437
        await store.insert(makeRecord('high-cos-unused', highCosUnusedVec, { retrievalCount: 5, usageCount: 0 }))
        await store.insert(makeRecord('lower-cos-helpful', lowerCosHelpfulVec, { retrievalCount: 10, usageCount: 10 }))

        const hits = await store.hybridSearch({
          query: 'margin check',
          embedding: queryVec,
          project: '/srv/tie-app',
          limit: 1,
          vectorWeight: 0.7,
          keywordWeight: 0,
          usageRatioWeight: 0.2,
          minSimilarity: 0.5,
          minScore: 0.5
        })
        // 1.0 * 0.7 + 0.05 * 0.2 = 0.71 vs 0.9437 * 0.7 + 0.7 * 0.2 = 0.6606 + 0.14 = 0.8006
        expect(hits.map(h => h.record.id)).toEqual(['lower-cos-helpful'])
      }

      // 3. Stage-1 (usageRatioWeight: 0) with N > 30 equal-cosine records breaks ties by EB utility
      {
        const { store } = createNamespaceAdapters({ namespace: 'stage1_tie_ns', dbPool: pool, vectorCache })
        const vec = unitBasis(50)
        for (let i = 0; i < 35; i += 1) {
          await store.insert(makeRecord(`s1-unused-${i}`, vec))
        }
        await store.insert(makeRecord('s1-helpful-last', vec, { retrievalCount: 4, usageCount: 4 }))

        const hits = await store.hybridSearch({
          query: 'stage1 tie',
          embedding: vec,
          project: '/srv/tie-app',
          limit: 25,
          vectorWeight: 1,
          keywordWeight: 0,
          usageRatioWeight: 0,
          minSimilarity: 0.5,
          minScore: 0.5
        })
        expect(hits[0]!.record.id).toBe('s1-helpful-last')
      }

      // 4. Active vector index strictly excludes deprecated records
      {
        const { store } = createNamespaceAdapters({ namespace: 'dep_tie_ns', dbPool: pool, vectorCache })
        const vec = unitBasis(60)
        await store.insert(makeRecord('dep-active-1', vec))
        await store.insert(makeRecord('dep-hidden-2', vec, { retrievalCount: 6, usageCount: 6, deprecated: true }))

        const hits = await store.hybridSearch({
          query: 'dep tie',
          embedding: vec,
          project: '/srv/tie-app',
          limit: 5,
          vectorWeight: 1,
          keywordWeight: 0,
          usageRatioWeight: 0.2,
          minSimilarity: 0.5,
          minScore: 0.5
        })
        expect(hits.map(h => h.record.id)).toEqual(['dep-active-1'])
      }
    } finally {
      pool.closeAll()
    }
  })

  it('isolates SqliteSessionSuppressionStore and SqliteSessionObserverStore across anthropic and openai sharing a session_id', () => {
    const root = makeTempDir()
    const vectorCache = new VectorIndexCache({ maxBytes: 1024 * 1024, idleTtlMs: 60_000 })
    let now = 2_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })

    try {
      const anthAdapters = createNamespaceAdapters({
        namespace: 'dual_provider_ns',
        dbPool: pool,
        vectorCache,
        provider: 'anthropic',
        clock
      })
      const openaiAdapters = createNamespaceAdapters({
        namespace: 'dual_provider_ns',
        dbPool: pool,
        vectorCache,
        provider: 'openai',
        clock
      })

      const sharedId = 'shared-sess-iso'
      const anthSup = anthAdapters.sessionStore.updateRetrievalState(sharedId, {
        recentlyInjectedIds: ['a-1']
      })
      expect(anthSup?.recentlyInjectedIds).toEqual(['a-1'])
      expect(anthSup?.retrievalStateVersion).toBe(1)

      // OpenAI sharing the same sessionId starts cleanly at version 0 with empty suppression list
      expect(openaiAdapters.sessionStore.load(sharedId)).toBeNull()
      const openaiSup = openaiAdapters.sessionStore.updateRetrievalState(sharedId, {
        recentlyInjectedIds: ['o-1']
      })
      expect(openaiSup?.recentlyInjectedIds).toEqual(['o-1'])
      expect(openaiSup?.retrievalStateVersion).toBe(1)

      // Prompt embedding state updates remain disjoint
      anthAdapters.sessionStore.updatePromptStateIfVersion(sharedId, {
        previousPromptEmbedding: unitBasis(1),
        lastPromptAt: '2026-11-24T12:00:00Z',
        expectedRetrievalStateVersion: 1
      })
      expect(anthAdapters.sessionStore.load(sharedId)?.recentlyInjectedIds).toEqual(['a-1'])
      expect(openaiAdapters.sessionStore.load(sharedId)?.recentlyInjectedIds).toEqual(['o-1'])
      expect(openaiAdapters.sessionStore.load(sharedId)?.retrievalStateVersion).toBe(1)

      // Observer store isolation
      const observerStore = new SqliteSessionObserverStore({
        namespace: 'dual_provider_ns',
        dbPool: pool,
        clock
      })

      observerStore.appendEvents({
        sessionId: sharedId,
        provider: 'anthropic',
        project: 'repo:anth',
        cwd: '/srv/anth',
        events: [{ type: 'user', text: 'Anthropic user prompt', timestampMs: now }],
        nowMs: now
      })

      now += 100
      observerStore.appendEvents({
        sessionId: sharedId,
        provider: 'openai',
        project: 'repo:openai',
        cwd: '/srv/openai',
        events: [{ type: 'user', text: 'OpenAI user prompt', timestampMs: now }],
        nowMs: now
      })

      expect(observerStore.listSessionProviders(sharedId)).toEqual(['openai', 'anthropic'])

      observerStore.advanceExtractedEventIdx(sharedId, 1, 'anthropic')
      observerStore.markRetrievalCounted(sharedId, 3, 'anthropic')
      observerStore.markMemoriesRated(
        sharedId,
        ['a-1'],
        { countedMemoryCount: 3, ratedMemoryCount: 1 },
        'anthropic'
      )

      const anthObs = observerStore.loadSession(sharedId, 'anthropic')!
      const openaiObs = observerStore.loadSession(sharedId, 'openai')!
      expect(anthObs.events.map(e => (e as { text: string }).text)).toEqual(['Anthropic user prompt'])
      expect(anthObs.lastExtractedEventIdx).toBe(1)
      expect(anthObs.countedMemoryCount).toBe(3)
      expect(anthObs.ratedMemoryIds).toEqual(['a-1'])

      expect(openaiObs.events.map(e => (e as { text: string }).text)).toEqual(['OpenAI user prompt'])
      expect(openaiObs.lastExtractedEventIdx).toBe(0)
      expect(openaiObs.countedMemoryCount).toBe(0)
      expect(openaiObs.ratedMemoryIds).toEqual([])

      // Idle prune of anthropic (lastSeenAt = 2_000_000) leaves openai (lastSeenAt = 2_000_100) intact
      expect(observerStore.listIdleSessions(2_000_050)).toEqual([
        { sessionId: sharedId, provider: 'anthropic', lastSeenAt: 2_000_000 }
      ])
      expect(observerStore.pruneIdleSessionRetainingWatermark(sharedId, 2_000_050, 'anthropic')).toBe(true)
      expect(observerStore.loadSession(sharedId, 'anthropic')).toBeNull()
      expect(observerStore.loadSession(sharedId, 'openai')).not.toBeNull()
    } finally {
      pool.closeAll()
    }
  })

  it('guards hybridSearch, query, and listRecordsPage against NaN and non-positive limits without SQLITE_MISMATCH', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ maxBytes: 1024 * 1024, idleTtlMs: 60_000 })

    try {
      const { store } = createNamespaceAdapters({ namespace: 'bounds_ns', dbPool: pool, vectorCache })
      const vec = unitBasis(7)
      const makeBoundsRecord = (id: string): DiscoveryRecord => ({
        id,
        type: 'discovery',
        what: `Token ${id} detail`,
        where: 'src/app.ts',
        evidence: 'verified',
        confidence: 'verified',
        scope: 'project',
        project: '/srv/bounds-app',
        timestamp: 1000,
        retrievalCount: 0,
        usageCount: 0,
        embedding: vec
      })
      await store.insert(makeBoundsRecord('bounds-1'))
      await store.insert(makeBoundsRecord('bounds-2'))
      await store.insert(makeBoundsRecord('bounds-3'))

      for (const badLimit of [Number.NaN, Number.POSITIVE_INFINITY, 0, -1, -5, 0.5]) {
        const res = await store.hybridSearch({
          query: 'token',
          embedding: vec,
          limit: badLimit,
          keywordLimit: 5,
          vectorWeight: 0,
          keywordWeight: 1
        })
        expect(res).toEqual([])

        const diagRes = await store.hybridSearch({
          query: 'token',
          embedding: vec,
          limit: badLimit,
          diagnostic: true
        })
        expect(diagRes).toEqual({ qualified: [], nearMisses: [] })

        expect(await store.query({ limit: badLimit, offset: 0 })).toEqual([])
        expect(store.listRecordsPage({ limit: badLimit, offset: Number.NaN }).records).toEqual([])
      }

      const badSubLimit = await store.hybridSearch({
        query: 'token',
        embedding: vec,
        limit: 5,
        keywordLimit: Number.NaN,
        vectorLimit: -1
      })
      expect(badSubLimit).toEqual([])

      // Also verify vectorSearchSimilar, bm25Search, listRuns, and listRecent guard against NaN/Infinity/non-positive limits
      const maintStore = new SqliteMaintenanceRunStore({ namespace: 'bounds_ns', dbPool: pool })
      maintStore.saveRun({
        runId: 'maint-bounds-1',
        timestamp: 1000,
        dryRun: false,
        trigger: 'dashboard',
        operations: ['quality-deprecation'],
        results: [],
        summary: {
          totalActions: 0,
          totalDeprecated: 0,
          totalUpdated: 0,
          totalMerged: 0,
          totalPromoted: 0,
          totalSuggestions: 0,
          operationsRun: 1,
          operationsFailed: 0
        },
        duration: 5,
        hasErrors: false
      })
      const telStore = new SqliteRetrievalTelemetryStore({ namespace: 'bounds_ns', dbPool: pool })
      telStore.record({
        timestamp: 1000,
        pipeline: 'stage2-rerank',
        status: 'injected',
        injectedCount: 1,
        totalMs: 5,
        payload: {}
      })
      const extStore = new SqliteExtractionRunStore({ namespace: 'bounds_ns', dbPool: pool })
      extStore.saveRun({
        runId: 'ext-bounds-1',
        sessionId: 'sess-bounds',
        transcriptPath: '',
        timestamp: 1000,
        recordCount: 1,
        parseErrorCount: 0,
        extractedRecordIds: ['bounds-1'],
        duration: 5
      })

      for (const badLimit of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 0, -1, 0.5]) {
        expect(await store.vectorSearchSimilar({ embedding: vec, limit: badLimit, similarityThreshold: 0 })).toEqual([])
        expect(await store.bm25Search({ query: 'token', limit: badLimit })).toEqual([])
        expect(telStore.listRecent(badLimit)).toEqual([])
      }
      expect(telStore.listRecent(1)).toHaveLength(1)
      expect(maintStore.getLastRun()?.runId).toBe('maint-bounds-1')
      expect(extStore.cleanupOldRuns(0)).toBeGreaterThanOrEqual(0)
    } finally {
      pool.closeAll()
    }
  })

  it('hybridSearch without params.embedding re-acquires live SQLite handle when maxOpenDbs: 1 evicts DB during embed()', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root, maxOpenDbs: 1 })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const vec = unitBasis(25)
      let evictOnEmbed = false
      const { store } = createNamespaceAdapters({
        namespace: 'hs_lru_a',
        dbPool: pool,
        vectorCache,
        embedder: {
          dimensions: DIM,
          async embed(texts) {
            if (evictOnEmbed) {
              // Evict hs_lru_a while inside embed()
              pool.getDb('hs_lru_b')
              expect(pool.hasOpenDb('hs_lru_a')).toBe(false)
            }
            return texts.map(() => new Float32Array(vec))
          }
        }
      })

      await store.insert({
        id: 'hs-lru-1',
        type: 'discovery',
        what: 'HybridSearchLruToken survives eviction during embed',
        where: 'src/store-adapter.ts',
        evidence: 'verified',
        confidence: 'verified',
        scope: 'project',
        project: '/srv/hs-lru',
        timestamp: 1000,
        embedding: vec
      })

      evictOnEmbed = true
      const hits = await store.hybridSearch({
        query: 'HybridSearchLruToken',
        project: '/srv/hs-lru',
        limit: 5,
        vectorWeight: 0.7,
        keywordWeight: 0.3,
        minSimilarity: 0.5,
        minScore: 0.1
      })
      expect(hits.map(h => h.record.id)).toEqual(['hs-lru-1'])
    } finally {
      pool.closeAll()
    }
  })

  it('clamps huge finite limit/offset (>= 2^63, e.g. 1e25 and Number.MAX_VALUE) to MAX_SAFE_INTEGER across all SQLite queries without SQLITE_MISMATCH', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const { store } = createNamespaceAdapters({
        namespace: 'huge_limit_ns',
        dbPool: pool,
        vectorCache
      })
      const vec = unitBasis(14)
      await store.insert({
        id: 'huge-rec-1',
        type: 'discovery',
        what: 'HugeLimitToken ___like_only___ verification',
        where: 'src/store-adapter.ts',
        evidence: 'verified',
        confidence: 'verified',
        scope: 'project',
        project: '/srv/huge',
        timestamp: 1000,
        embedding: vec
      })

      const extStore = new SqliteExtractionRunStore({ namespace: 'huge_limit_ns', dbPool: pool })
      extStore.saveRun({
        runId: 'ext-huge-1',
        sessionId: 'sess-huge-1',
        transcriptPath: '',
        timestamp: 1000,
        recordCount: 1,
        parseErrorCount: 0,
        extractedRecordIds: ['huge-rec-1'],
        duration: 5
      })

      const maintStore = new SqliteMaintenanceRunStore({ namespace: 'huge_limit_ns', dbPool: pool })
      maintStore.saveRun({
        runId: 'maint-huge-1',
        timestamp: 1000,
        dryRun: false,
        trigger: 'dashboard',
        operations: ['quality-deprecation'],
        results: [],
        summary: {
          totalActions: 0,
          totalDeprecated: 0,
          totalUpdated: 0,
          totalMerged: 0,
          totalPromoted: 0,
          totalSuggestions: 0,
          operationsRun: 1,
          operationsFailed: 0
        },
        duration: 5,
        hasErrors: false
      })

      const telStore = new SqliteRetrievalTelemetryStore({ namespace: 'huge_limit_ns', dbPool: pool })
      telStore.record({
        timestamp: 1000,
        pipeline: 'stage2-rerank',
        status: 'injected',
        injectedCount: 1,
        totalMs: 5,
        payload: {}
      })

      for (const huge of [1e25, Number.MAX_VALUE]) {
        // query() with huge limit and huge offset
        expect((await store.query({ limit: huge, offset: 0 })).map(r => r.id)).toEqual(['huge-rec-1'])
        expect(await store.query({ limit: 10, offset: huge })).toEqual([])

        // bm25Search() across both FTS5 and LIKE fallback paths
        expect((await store.bm25Search({ query: 'HugeLimitToken', limit: huge })).map(r => r.record.id)).toEqual([
          'huge-rec-1'
        ])
        expect((await store.bm25Search({ query: '___', limit: huge })).map(r => r.record.id)).toEqual([
          'huge-rec-1'
        ])

        // hybridSearch() including diagnostic mode
        const hybridHits = await store.hybridSearch({
          query: 'HugeLimitToken',
          embedding: vec,
          limit: huge,
          vectorLimit: huge,
          keywordLimit: huge,
          vectorWeight: 0.7,
          keywordWeight: 0.3,
          minSimilarity: 0.1,
          minScore: 0.1
        })
        expect(hybridHits.map(r => r.record.id)).toEqual(['huge-rec-1'])

        const diagHits = await store.hybridSearch({
          query: 'HugeLimitToken',
          embedding: vec,
          limit: huge,
          vectorLimit: huge,
          keywordLimit: huge,
          diagnostic: true
        })
        expect(diagHits.qualified.map(r => r.record.id)).toEqual(['huge-rec-1'])

        // vectorSearchSimilar()
        expect(
          (await store.vectorSearchSimilar({ embedding: vec, limit: huge, similarityThreshold: 0.1 })).map(
            r => r.record.id
          )
        ).toEqual(['huge-rec-1'])

        // listRecordsPage() across unfiltered, FTS5, and LIKE branches
        expect(store.listRecordsPage({ limit: huge, offset: 0 }).records.map(r => r.id)).toEqual(['huge-rec-1'])
        expect(store.listRecordsPage({ limit: 10, offset: huge })).toEqual({
          records: [],
          total: 1,
          projects: ['/srv/huge']
        })
        expect(store.listRecordsPage({ q: 'HugeLimitToken', limit: huge, offset: 0 }).records.map(r => r.id)).toEqual([
          'huge-rec-1'
        ])
        expect(store.listRecordsPage({ q: 'HugeLimitToken', limit: 10, offset: huge })).toEqual({
          records: [],
          total: 1,
          projects: ['/srv/huge']
        })
        expect(store.listRecordsPage({ q: '___', limit: huge, offset: 0 }).records.map(r => r.id)).toEqual([
          'huge-rec-1'
        ])
        expect(store.listRecordsPage({ q: '___', limit: 10, offset: huge })).toEqual({
          records: [],
          total: 1,
          projects: ['/srv/huge']
        })

        // listRecent
        expect(telStore.listRecent(huge)).toHaveLength(1)
        expect(maintStore.getLastRun()?.runId).toBe('maint-huge-1')
        expect(extStore.cleanupOldRuns(Number.POSITIVE_INFINITY)).toBe(0)
      }
    } finally {
      pool.closeAll()
    }
  })

  it('normalizes NaN, Infinity, and huge integers on NOT NULL integer writes without NOT NULL constraint failures', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const { store, tokenUsage, retrievalEvents } = createNamespaceAdapters({
        namespace: 'notnull_int_ns',
        dbPool: pool,
        vectorCache
      })
      const observerStore = new SqliteSessionObserverStore({ namespace: 'notnull_int_ns', dbPool: pool })
      const extStore = new SqliteExtractionRunStore({ namespace: 'notnull_int_ns', dbPool: pool })
      const maintStore = new SqliteMaintenanceRunStore({ namespace: 'notnull_int_ns', dbPool: pool })

      // Seed active session for observer updates
      observerStore.appendEvents({
        sessionId: 'sess-nan-1',
        provider: 'anthropic',
        events: [{ type: 'user', text: 'hello', timestampMs: 1000 }],
        nowMs: 1000
      })

      for (const badNum of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
        // 1. SqliteTokenUsageRecorder.record
        tokenUsage.record({
          timestamp: badNum,
          source: 'extraction',
          model: 'claude-sonnet-4-5',
          inputTokens: badNum,
          outputTokens: badNum,
          cacheCreationInputTokens: badNum,
          cacheReadInputTokens: badNum
        })

        // 2. SqliteRetrievalEventSource.recordEvents
        retrievalEvents.recordEvents([{ id: `ret-${String(badNum)}`, type: 'discovery', timestamp: badNum }])

        // 3. SqliteSessionObserverStore.advanceExtractedEventIdx
        observerStore.advanceExtractedEventIdx('sess-nan-1', badNum, 'anthropic')

        // 4. SqliteSessionObserverStore.markRetrievalCounted
        observerStore.markRetrievalCounted('sess-nan-1', badNum, 'anthropic')

        // 5. SqliteSessionObserverStore.markMemoriesRated
        observerStore.markMemoriesRated(
          'sess-nan-1',
          ['m1'],
          { countedMemoryCount: badNum, ratedMemoryCount: badNum },
          'anthropic'
        )

        // 6. SqliteExtractionRunStore.saveRun
        extStore.saveRun({
          runId: `ext-nan-${String(badNum)}`,
          sessionId: 'sess-nan-1',
          transcriptPath: '',
          timestamp: badNum,
          recordCount: badNum,
          parseErrorCount: 0,
          extractedRecordIds: [],
          duration: badNum
        })

        // 7. SqliteMaintenanceRunStore.saveRun
        maintStore.saveRun({
          runId: `maint-nan-${String(badNum)}`,
          timestamp: badNum,
          dryRun: false,
          trigger: 'auto',
          operations: [],
          results: [],
          summary: {
            totalActions: 0,
            totalDeprecated: 0,
            totalUpdated: 0,
            totalMerged: 0,
            totalPromoted: 0,
            totalSuggestions: 0,
            operationsRun: 0,
            operationsFailed: 0
          },
          duration: badNum,
          hasErrors: false
        })
      }

      // Verify SqliteMemoryStore.insert with NaN timestamp/lastUsed does not throw NOT NULL on last_used
      await store.insert({
        id: 'mem-nan-ts',
        type: 'discovery',
        what: 'Fact with NaN timestamp',
        where: 'src/a.ts',
        evidence: 'test',
        confidence: 'verified',
        scope: 'project',
        project: '/srv/nan',
        timestamp: Number.NaN,
        embedding: unitBasis(3)
      })
      const inserted = await store.getById('mem-nan-ts')
      expect(inserted).not.toBeNull()

      const db = pool.getDb('notnull_int_ns')
      const tokenRow = db
        .query<{
          timestamp: number
          input_tokens: number
          output_tokens: number
          cache_creation_input_tokens: number
          cache_read_input_tokens: number
        }, []>(
          `SELECT timestamp, input_tokens, output_tokens, cache_creation_input_tokens, cache_read_input_tokens
           FROM token_usage_events LIMIT 1`
        )
        .get()
      expect(tokenRow).toEqual({
        timestamp: 0,
        input_tokens: 0,
        output_tokens: 0,
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 0
      })

      const retRow = db.query<{ timestamp: number }, []>('SELECT timestamp FROM retrieval_events LIMIT 1').get()
      expect(retRow?.timestamp).toBe(0)

      const obsState = observerStore.loadSession('sess-nan-1', 'anthropic')!
      expect(obsState.lastExtractedEventIdx).toBe(0)
      expect(obsState.countedMemoryCount).toBe(0)
      expect(obsState.ratedMemoryCount).toBe(0)
      expect(obsState.ratedMemoryIds).toEqual(['m1'])

      const extRow = db
        .query<{ timestamp: number; record_count: number; duration_ms: number }, [string]>(
          'SELECT timestamp, record_count, duration_ms FROM extraction_runs WHERE run_id = ?'
        )
        .get('ext-nan-NaN')
      expect(extRow).toEqual({ timestamp: 0, record_count: 0, duration_ms: 0 })

      const maintRow = db
        .query<{ timestamp: number; duration_ms: number }, [string]>(
          'SELECT timestamp, duration_ms FROM maintenance_runs WHERE run_id = ?'
        )
        .get('maint-nan-NaN')
      expect(maintRow).toEqual({ timestamp: 0, duration_ms: 0 })

      // Also verify 1e25 clamps cleanly to MAX_SAFE_INTEGER as SQLite INTEGER (not REAL)
      tokenUsage.record({
        timestamp: 1e25,
        source: 'extraction',
        model: 'claude-sonnet-4-5',
        inputTokens: 1e25,
        outputTokens: 1e25,
        cacheCreationInputTokens: 1e25,
        cacheReadInputTokens: 1e25
      })
      const hugeTokenRow = db
        .query<{ timestamp: number; input_tokens: number; typeof_ts: string }, []>(
          `SELECT timestamp, input_tokens, typeof(timestamp) AS typeof_ts
           FROM token_usage_events ORDER BY id DESC LIMIT 1`
        )
        .get()
      expect(hugeTokenRow).toEqual({
        timestamp: Number.MAX_SAFE_INTEGER,
        input_tokens: Number.MAX_SAFE_INTEGER,
        typeof_ts: 'integer'
      })
    } finally {
      pool.closeAll()
    }
  })

  it('prevents TOCTOU resurrection & lost counter updates during async update() re-embedding and preserves raw BLOBs on metadata edits', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    let onEmbedStart!: () => void
    const embedStarted = new Promise<void>(resolve => {
      onEmbedStart = resolve
    })
    let releaseEmbed!: () => void
    const embedRelease = new Promise<void>(resolve => {
      releaseEmbed = resolve
    })
    let blockNextEmbed = false

    const embedder: EmbeddingClient = {
      dimensions: DIM,
      async embed(texts) {
        if (blockNextEmbed) {
          blockNextEmbed = false
          onEmbedStart()
          await embedRelease
        }
        return texts.map(() => new Float32Array(unitBasis(88)))
      }
    }

    try {
      const { store } = createNamespaceAdapters({
        namespace: 'toctou_ns',
        dbPool: pool,
        vectorCache,
        embedder
      })

      await store.insert({
        id: 'toctou-1',
        type: 'discovery',
        what: 'Original text',
        where: 'a.ts',
        evidence: 'e',
        confidence: 'verified',
        scope: 'project',
        project: 'repo:app',
        timestamp: 1000,
        retrievalCount: 1,
        usageCount: 0,
        embedding: unitBasis(10)
      })

      // Prime vector cache
      expect(
        (await store.vectorSearchSimilar({ embedding: unitBasis(10), limit: 5, similarityThreshold: 0.9 })).map(
          h => h.record.id
        )
      ).toEqual(['toctou-1'])

      // Start an async content update that blocks inside OpenRouter embed()
      blockNextEmbed = true
      const updatePromise = store.update('toctou-1', { what: 'Updated text while concurrent ops run' })
      await embedStarted

      // While awaiting OpenRouter, another writer increments counters AND deprecates the record
      await store.update('toctou-1', {
        retrievalCount: 7,
        usageCount: 4,
        lastConsolidationCheck: 99_999
      })
      await store.patchMany(['toctou-1'], {
        deprecated: true,
        deprecatedAt: 99_999,
        deprecatedReason: 'Deprecated mid-edit by maintenance'
      })

      releaseEmbed()
      expect(await updatePromise).toBe(true)

      const finalRec = await store.getById('toctou-1', { includeEmbedding: true })
      expect((finalRec as DiscoveryRecord).what).toBe('Updated text while concurrent ops run')
      // Fresh deprecation & counters MUST survive (no resurrection, no lost updates!)
      expect(finalRec?.deprecated).toBe(true)
      expect(finalRec?.deprecatedReason).toBe('Deprecated mid-edit by maintenance')
      expect(finalRec?.retrievalCount).toBe(7)
      expect(finalRec?.usageCount).toBe(4)
      // The concurrent consolidation stamp judged the OLD text; new content landing afterwards
      // invalidates it so the record re-enters the next consolidation scan.
      expect(finalRec?.lastConsolidationCheck).toBe(0)
      // Must remain absent from active vector index
      expect(
        await store.vectorSearchSimilar({
          embedding: unitBasis(88),
          limit: 5,
          similarityThreshold: 0.9,
          excludeDeprecated: true
        })
      ).toEqual([])

      // Metadata-only update preserves raw SQLite embedding BLOB even if undersized/legacy
      const db = pool.getDb('toctou_ns')
      const legacyShortBlob = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])
      db.run('UPDATE memories SET embedding = ?, embedding_dim = 2 WHERE id = ?', legacyShortBlob, 'toctou-1')
      expect(await store.update('toctou-1', { lastConflictCheck: 55_000 })).toBe(true)
      const afterMeta = db
        .query<{ embedding: Uint8Array | null; embedding_dim: number }, [string]>(
          'SELECT embedding, embedding_dim FROM memories WHERE id = ?'
        )
        .get('toctou-1')
      expect(afterMeta?.embedding_dim).toBe(2)
      expect(Buffer.from(afterMeta!.embedding!).equals(Buffer.from(legacyShortBlob))).toBe(true)
    } finally {
      pool.closeAll()
    }
  })

  it('skips Lucene full-table AVG / per-token DF rescore on large corpora (>= 25 rows)', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const { store } = createNamespaceAdapters({
        namespace: 'bm25_large_ns',
        dbPool: pool,
        vectorCache
      })

      // Insert 30 rows ALL sharing common token "commonword" so FTS5 native IDF clamps near 0
      for (let i = 0; i < 30; i += 1) {
        await store.insert({
          id: `large-${i}`,
          type: 'discovery',
          what: `commonword service entry ${i} uniquetok${i}`,
          where: 'srv.ts',
          evidence: 'e',
          confidence: 'verified',
          scope: 'project',
          project: 'repo:large',
          timestamp: 1000 + i,
          embedding: unitBasis(i % 100)
        })
      }

      const db = pool.getDb('bm25_large_ns')
      const queriesRun: string[] = []
      const origQuery = db.query.bind(db)
      db.query = ((sql: string) => {
        queriesRun.push(sql)
        return origQuery(sql)
      }) as typeof db.query

      const hits = await store.bm25Search({
        query: 'commonword uniquetok7',
        project: 'repo:large',
        limit: 10
      })
      expect(hits.length).toBeGreaterThan(0)
      expect(hits[0]!.record.id).toBe('large-7')
      // Must never run AVG(LENGTH(...)) or per-token FTS5 COUNT(*) rescore queries on >= 25 corpus
      expect(queriesRun.some(sql => /AVG\s*\(\s*LENGTH/i.test(sql))).toBe(false)
      expect(queriesRun.filter(sql => /memories_fts\s+MATCH/i.test(sql))).toHaveLength(1)
    } finally {
      pool.closeAll()
    }
  })

  it('trims extracted events from active_sessions.events_json, provides getActiveSessionProject, aligns getStats averages, and prunes retention tables', async () => {
    const root = makeTempDir()
    const DAY_MS = 24 * 60 * 60 * 1000
    const now = 2_000_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })

    try {
      const { store, sessionStore, settingsStore } = createNamespaceAdapters({
        namespace: 'trim_ret_ns',
        dbPool: pool,
        vectorCache,
        clock
      })
      const observerStore = new SqliteSessionObserverStore({
        namespace: 'trim_ret_ns',
        dbPool: pool,
        clock
      })

      // 1. Append 12 user+assistant turns (24 events), advance idx to 24 with overlapTurns = 3
      const events = Array.from({ length: 12 }, (_, turn) => [
        { type: 'user' as const, text: `user turn ${turn}`, timestampMs: now + turn * 2 },
        { type: 'assistant' as const, text: `assistant reply ${turn}`, timestampMs: now + turn * 2 + 1 }
      ]).flat()

      observerStore.appendEvents({
        sessionId: 'sess-trim-1',
        provider: 'openai',
        project: 'repo:codex',
        cwd: '/srv/codex',
        events,
        nowMs: now
      })

      expect(observerStore.getActiveSessionProject('sess-trim-1', 'openai')).toEqual({
        project: 'repo:codex',
        cwd: '/srv/codex'
      })
      expect(sessionStore.getActiveSessionProject('sess-trim-1', 'openai')).toEqual({
        project: 'repo:codex',
        cwd: '/srv/codex'
      })

      const trimRes = observerStore.advanceExtractedEventIdx('sess-trim-1', 24, 'openai', {
        overlapTurns: 3
      })
      // 12 turns - 3 overlap turns = 9 turns (18 events) trimmed; 6 events remain, rebased idx = 6
      expect(trimRes.trimmedCount).toBe(18)
      expect(trimRes.lastExtractedEventIdx).toBe(6)
      const reloaded = observerStore.loadSession('sess-trim-1', 'openai')!
      expect(reloaded.events).toHaveLength(6)
      expect(reloaded.lastExtractedEventIdx).toBe(6)
      expect((reloaded.events[0] as { text: string }).text).toBe('user turn 9')

      // 2. Aligned getStats(): averages strictly over active records with retrievalCount > 0
      await store.insert({
        id: 'stat-unretrieved',
        type: 'discovery',
        what: 'Never retrieved',
        where: 'a.ts',
        evidence: 'e',
        confidence: 'verified',
        scope: 'global',
        project: '',
        retrievalCount: 0,
        usageCount: 0,
        timestamp: now,
        embedding: unitBasis(1)
      })
      await store.insert({
        id: 'stat-retrieved',
        type: 'discovery',
        what: 'Retrieved four times, used twice',
        where: 'b.ts',
        evidence: 'e',
        confidence: 'verified',
        scope: 'project',
        project: 'repo:codex',
        retrievalCount: 4,
        usageCount: 2,
        timestamp: now,
        embedding: unitBasis(2)
      })
      const stats = store.getStats()
      expect(stats.active).toBe(2)
      expect(stats.avgRetrievalCount).toBe(4)
      expect(stats.avgUsageCount).toBe(2)
      expect(stats.avgUsageRatio).toBe(0.5)
      expect(stats.byProject['(global)']).toBe(1)

      // 3. pruneRetentionData preserves active session_injections while pruning aged orphaned rows
      const db = pool.getDb('trim_ret_ns')
      const oldTs = now - 45 * DAY_MS
      db.run(
        `INSERT INTO session_injections (
          session_id, provider, anchor_key, occurrence_idx, injected_text, memory_ids_json, compaction_epoch, created_at
        ) VALUES ('sess-trim-1', 'openai', 'prompt:active', 0, 'ctx', '[]', 0, ?)`,
        oldTs
      )
      db.run(
        `INSERT INTO session_injections (
          session_id, provider, anchor_key, occurrence_idx, injected_text, memory_ids_json, compaction_epoch, created_at
        ) VALUES ('sess-gone', 'openai', 'prompt:old', 0, 'ctx', '[]', 0, ?)`,
        oldTs
      )
      db.run(
        `INSERT INTO retrieval_telemetry (timestamp, pipeline, status, injected_count, total_ms, payload_json)
         VALUES (?, 'stage1', 'ok', 0, 1, '{}')`,
        oldTs
      )
      db.run(`INSERT INTO retrieval_events (id, type, timestamp) VALUES ('m1', 'discovery', ?)`, oldTs)
      db.run(
        `INSERT INTO token_usage_events (
          timestamp, source, model, input_tokens, output_tokens, cache_creation_input_tokens, cache_read_input_tokens
        ) VALUES (?, 'extraction', 'claude-sonnet-5-5', 10, 5, 0, 0)`,
        now - 100 * DAY_MS
      )

      db.run(
        `INSERT INTO session_extraction_watermarks (
          session_id, provider, extracted_high_water, last_extracted_at, pruned_at, updated_at
        ) VALUES ('sess-gone', 'openai', 12, ?, ?, ?)`,
        oldTs,
        oldTs,
        oldTs
      )
      db.run(
        `INSERT OR REPLACE INTO session_extraction_watermarks (
          session_id, provider, extracted_high_water, last_extracted_at, pruned_at, updated_at
        ) VALUES ('sess-trim-1', 'openai', 24, ?, 0, ?)`,
        oldTs,
        oldTs
      )

      // Seed v4 analytics tables: active session_history preserved, aged inactive pruned + orphan verdicts cleaned
      const veryOldTs = now - 120 * DAY_MS
      const ancientSnapTs = now - 200 * DAY_MS
      db.run(
        `INSERT OR REPLACE INTO session_history (
          session_id, provider, created_at, last_activity_at
        ) VALUES ('sess-trim-1', 'openai', ?, ?)`,
        veryOldTs,
        veryOldTs
      )
      db.run(
        `INSERT INTO session_history (
          session_id, provider, created_at, last_activity_at
        ) VALUES ('sess-gone', 'openai', ?, ?)`,
        veryOldTs,
        veryOldTs
      )
      db.run(
        `INSERT INTO session_memory_verdicts (
          session_id, provider, memory_id, first_injected_at, last_injected_at
        ) VALUES ('sess-gone', 'openai', 'm-old', ?, ?)`,
        veryOldTs,
        veryOldTs
      )
      db.run(
        `INSERT INTO session_memory_verdicts (
          session_id, provider, memory_id, first_injected_at, last_injected_at
        ) VALUES ('sess-trim-1', 'openai', 'm-active', ?, ?)`,
        veryOldTs,
        veryOldTs
      )
      db.run(
        `INSERT INTO session_injection_events (
          session_id, provider, kind, status, created_at
        ) VALUES ('sess-gone', 'openai', 'prompt', 'injected', ?)`,
        oldTs
      )
      db.run(
        `INSERT INTO daily_stats_snapshots (
          day_key, timestamp, active_count, deprecated_count, total_count, updated_at
        ) VALUES ('2020-01-01', ?, 1, 0, 1, ?)`,
        ancientSnapTs,
        ancientSnapTs
      )
      db.run(
        `INSERT INTO rerank_captures (
          timestamp, session_id, provider, project, rerank_outcome, serving_token,
          candidate_count, selected_count, duration_ms, remaining_budget_ms, payload_json
        ) VALUES (?, 'sess-old', 'anthropic', 'repo:a', 'ok', 'fallback-pool', 2, 1, 500, 2000, '{}')`,
        now - 20 * DAY_MS
      )

      const pruned = pruneRetentionData(db, now)
      expect(pruned).toEqual({
        prunedSessionsDeleted: 0,
        sessionInjectionsDeleted: 1,
        sessionWatermarksDeleted: 1,
        retrievalTelemetryDeleted: 1,
        retrievalEventsDeleted: 1,
        tokenUsageEventsDeleted: 1,
        sessionHistoryDeleted: 1,
        sessionVerdictsDeleted: 1,
        sessionInjectionEventsDeleted: 1,
        dailySnapshotsDeleted: 1,
        rerankCapturesDeleted: 1
      })
      const remainingInj = db
        .query<{ session_id: string }, []>('SELECT session_id FROM session_injections')
        .all()
      expect(remainingInj.map(r => r.session_id)).toEqual(['sess-trim-1'])
      const remainingHist = db
        .query<{ session_id: string }, []>('SELECT session_id FROM session_history')
        .all()
      expect(remainingHist.map(r => r.session_id)).toEqual(['sess-trim-1'])
      const remainingVerdicts = db
        .query<{ session_id: string; memory_id: string }, []>(
          'SELECT session_id, memory_id FROM session_memory_verdicts'
        )
        .all()
      expect(remainingVerdicts).toEqual([{ session_id: 'sess-trim-1', memory_id: 'm-active' }])

      // 4. Settings store allowlist mode rejects disallowed keys
      expect(() =>
        settingsStore.saveSettings({ extractionModel: 'claude-opus-5-5' }, { enforceUserAllowlist: true })
      ).toThrow(SettingsValidationError)
      const allowedSaved = settingsStore.saveSettings(
        { topK: 6, minSemanticSimilarity: 0.45, autoExtract: false },
        { enforceUserAllowlist: true }
      )
      expect(allowedSaved.settings.maxRecords).toBe(6)
      expect(allowedSaved.autoExtract).toBe(false)
    } finally {
      pool.closeAll()
    }
  })

  it('patchMany and incrementCounters apply atomic partial column updates without overwriting concurrent edits or resurrecting deprecated/deleted rows (Bug #5)', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const { store } = createNamespaceAdapters({
        namespace: 'atomic_patch_ns',
        dbPool: pool,
        vectorCache
      })

      await store.insert({
        id: 'p-1',
        type: 'discovery',
        what: 'Initial fact before maintenance snapshot',
        where: 'src/a.ts',
        evidence: 'initial',
        confidence: 'verified',
        scope: 'project',
        project: 'repo:alpha',
        volatility: 'evolving',
        ttlDays: 30,
        retrievalCount: 1,
        usageCount: 0,
        timestamp: 1000,
        embedding: unitBasis(11)
      })
      await store.insert({
        id: 'p-2',
        type: 'command',
        command: 'bun test',
        exitCode: 0,
        outcome: 'success',
        context: { project: 'repo:alpha', cwd: '/srv/alpha', intent: 'test' },
        scope: 'project',
        project: 'repo:alpha',
        retrievalCount: 2,
        usageCount: 1,
        timestamp: 2000,
        embedding: unitBasis(12)
      })

      // Prime vector cache
      expect(
        (await store.vectorSearchSimilar({ embedding: unitBasis(11), limit: 5, similarityThreshold: 0.9, project: 'repo:alpha' })).map(
          h => h.record.id
        )
      ).toEqual(['p-1'])

      // Concurrent user edits content AND deprecates p-1 while maintenance holds a stale snapshot
      await store.update('p-1', { what: 'User-edited fresh discovery content' })
      await store.patchMany(['p-1'], {
        deprecated: true,
        deprecatedAt: 40_000,
        deprecatedReason: 'User manually deprecated p-1'
      })

      // Maintenance stamps lastConsolidationCheck via patchMany (including a deleted/nonexistent id)
      const patched = await store.patchMany(['p-1', 'p-2', 'deleted-id'], {
        lastConsolidationCheck: 50_000
      })
      expect(patched).toBe(2)

      // Concurrent edit & deprecation on p-1 MUST survive intact (no resurrection, no clobber!)
      const p1 = await store.getById('p-1')
      expect((p1 as DiscoveryRecord).what).toBe('User-edited fresh discovery content')
      expect(p1?.deprecated).toBe(true)
      expect(p1?.deprecatedReason).toBe('User manually deprecated p-1')
      expect(p1?.lastConsolidationCheck).toBe(50_000)
      expect(await store.getById('deleted-id')).toBeNull()

      // patchMany restore clears deprecatedAt/deprecatedReason/supersedingRecordId cleanly in both SQL columns and content_json, and re-indexes vectorCache
      const restored = await store.patchMany(['p-1'], {
        deprecated: false,
        deprecatedAt: null,
        deprecatedReason: null,
        supersedingRecordId: null,
        volatility: null,
        ttlDays: null
      })
      expect(restored).toBe(1)
      const p1Restored = await store.getById('p-1')
      expect(p1Restored?.deprecated).toBe(false)
      expect(p1Restored?.deprecatedAt).toBeUndefined()
      expect(p1Restored?.deprecatedReason).toBeUndefined()
      expect(p1Restored?.volatility).toBeUndefined()
      expect(p1Restored?.ttlDays).toBeUndefined()
      expect(
        (await store.vectorSearchSimilar({ embedding: unitBasis(11), limit: 5, similarityThreshold: 0.9, project: 'repo:alpha' })).map(
          h => h.record.id
        )
      ).toEqual(['p-1'])

      // patchMany scope + project clear updates SQL columns, content_json.context, and VectorIndexCache
      await store.patchMany(['p-2'], { scope: 'global', project: null })
      const p2 = (await store.getById('p-2')) as CommandRecord
      expect(p2.scope).toBe('global')
      expect(p2.project).toBe('')
      expect(p2.context.project).toBe('')
      expect(
        (await store.vectorSearchSimilar({ embedding: unitBasis(12), limit: 5, similarityThreshold: 0.9, includeSharedScopes: true })).map(
          h => h.record.id
        )
      ).toEqual(['p-2'])

      // incrementCounters aggregates duplicate deltas, applies atomic increments, and preserves concurrent content/deprecation
      await store.patchMany(['p-2'], {
        deprecated: true,
        deprecatedAt: 70_000,
        deprecatedReason: 'deprecated before counter flush'
      })
      const incCount = await store.incrementCounters([
        { id: 'p-1', retrievalDelta: 2, usageDelta: 1, lastRetrievedAt: 80_000, lastUsed: 80_000 },
        { id: 'p-1', retrievalDelta: 3, usageDelta: 2, successDelta: 4, failureDelta: 1, lastRetrievedAt: 90_000 },
        { id: 'p-2', retrievalDelta: 1, lastRetrievedAt: 95_000 },
        { id: 'missing-id', retrievalDelta: 5 }
      ])
      expect(incCount).toBe(2)

      const p1AfterInc = await store.getById('p-1')
      expect((p1AfterInc as DiscoveryRecord).what).toBe('User-edited fresh discovery content')
      expect(p1AfterInc?.retrievalCount).toBe(6) // 1 + 2 + 3
      expect(p1AfterInc?.usageCount).toBe(3) // 0 + 1 + 2
      expect(p1AfterInc?.successCount).toBe(4)
      expect(p1AfterInc?.failureCount).toBe(1)
      expect(p1AfterInc?.lastRetrievedAt).toBe(90_000)
      expect(p1AfterInc?.lastUsed).toBe(80_000)

      const p2AfterInc = await store.getById('p-2')
      expect(p2AfterInc?.deprecated).toBe(true) // Never resurrected!
      expect(p2AfterInc?.retrievalCount).toBe(3) // 2 + 1
      expect(p2AfterInc?.lastRetrievedAt).toBe(95_000)
    } finally {
      pool.closeAll()
    }
  })

  it('exports insertPreparedMemoryBatch for reusable bulk imports', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const db = pool.getDb('import_batch_ns')
      const inserted = insertPreparedMemoryBatch(
        db,
        [
          {
            record: {
              id: 'imp-1',
              type: 'discovery',
              what: 'Imported bulk fact alpha',
              where: 'scripts/import.ts',
              evidence: 'verified',
              confidence: 'verified',
              scope: 'project',
              project: 'repo:imp',
              timestamp: 1000,
              embedding: unitBasis(3)
            }
          },
          {
            record: {
              id: 'imp-2',
              type: 'discovery',
              what: 'Imported bulk fact beta',
              where: 'scripts/import.ts',
              evidence: 'verified',
              confidence: 'verified',
              scope: 'global',
              project: '',
              timestamp: 2000,
              embedding: unitBasis(4)
            }
          }
        ],
        { embeddingDim: DIM, nowMs: 2000 }
      )
      expect(inserted).toBe(2)
      expect(insertPreparedMemoryBatch(db, [])).toBe(0)

      const { store } = createNamespaceAdapters({ namespace: 'import_batch_ns', dbPool: pool, vectorCache })
      const bm25 = await store.bm25Search({ query: 'Imported bulk fact', limit: 10 })
      expect(bm25.map(r => r.record.id).sort()).toEqual(['imp-1', 'imp-2'])
      const vecHits = await store.vectorSearchSimilar({
        embedding: unitBasis(4),
        limit: 5,
        similarityThreshold: 0.9,
        includeSharedScopes: true
      })
      expect(vecHits.map(r => r.record.id)).toEqual(['imp-2'])
    } finally {
      pool.closeAll()
    }
  })

  it('implements SessionInjectionRepo contract (epoch state, commitInjectionTx, partial-anchor pruning, delta progress preservation)', () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const repo = createSqliteSessionInjectionRepo()

    try {
      const db = pool.getDb('inj_repo_ns')

      // Absent session -> maxEpoch 0, lastProgressBytes null
      expect(repo.readSessionEpochState(db, 's-repo', 'anthropic')).toEqual({
        maxEpoch: 0,
        lastProgressBytes: null
      })

      // Commit two anchors (including duplicate anchorKey at occ 0 and occ 1)
      const c1 = repo.commitInjectionTx(db, {
        sessionId: 's-repo',
        provider: 'anthropic',
        epoch: 0,
        anchorKey: 'prompt:dup',
        anchorKind: 'prompt',
        occurrenceIdx: 0,
        injectedText: 'ctx-0',
        memoryIds: ['m1'],
        injectedMemories: [{ id: 'm1', type: 'discovery', snippet: 's1', injectedAt: 1000, prompt: 'hello' }],
        cwd: '/srv/app',
        project: 'repo:app',
        progressBytes: 2048,
        suppression: { enabled: true, windowSize: 5, expectedRetrievalStateVersion: 0 },
        nowMs: 1000
      })
      expect(c1).toEqual({ inserted: true, injectedCount: 1 })

      // Duplicate commit returns the persisted injection for replay.
      const dup = repo.commitInjectionTx(db, {
        sessionId: 's-repo',
        provider: 'anthropic',
        epoch: 0,
        anchorKey: 'prompt:dup',
        anchorKind: 'prompt',
        occurrenceIdx: 0,
        injectedText: 'different-context',
        memoryIds: ['different-memory'],
        nowMs: 1001
      })
      expect(dup).toEqual({ inserted: false, injectedCount: 0, existing: { injectedText: 'ctx-0', memoryIds: ['m1'] } })

      // Second occurrence with progressBytes: undefined (delta mode) preserves last_progress_bytes = 2048
      const c2 = repo.commitInjectionTx(db, {
        sessionId: 's-repo',
        provider: 'anthropic',
        epoch: 0,
        anchorKey: 'prompt:dup',
        anchorKind: 'prompt',
        occurrenceIdx: 1,
        injectedText: 'ctx-1',
        memoryIds: ['m2'],
        previousResponseId: 'resp_prev_1',
        nowMs: 1500
      })
      expect(c2).toEqual({ inserted: true, injectedCount: 1 })
      expect(repo.readSessionEpochState(db, 's-repo', 'anthropic')).toEqual({
        maxEpoch: 0,
        lastProgressBytes: 2048
      })

      // Commit a failure anchor too
      repo.commitInjectionTx(db, {
        sessionId: 's-repo',
        provider: 'anthropic',
        epoch: 0,
        anchorKey: 'tool:t1',
        anchorKind: 'failure',
        occurrenceIdx: 0,
        injectedText: 'fail-ctx',
        memoryIds: ['m3'],
        nowMs: 2000
      })

      const loaded = repo.loadEpochInjections(db, 's-repo', 'anthropic', 0)
      expect(loaded).toHaveLength(3)
      expect({
        anchorKey: loaded[1]!.anchorKey,
        anchorKind: loaded[1]!.anchorKind,
        occurrenceIdx: loaded[1]!.occurrenceIdx,
        previousResponseId: loaded[1]!.previousResponseId
      }).toEqual({
        anchorKey: 'prompt:dup',
        anchorKind: 'prompt',
        occurrenceIdx: 1,
        previousResponseId: 'resp_prev_1'
      })
      expect({
        anchorKey: loaded[2]!.anchorKey,
        anchorKind: loaded[2]!.anchorKind,
        occurrenceIdx: loaded[2]!.occurrenceIdx
      }).toEqual({
        anchorKey: 'tool:t1',
        anchorKind: 'failure',
        occurrenceIdx: 0
      })

      // Partial prune by composite key 'prompt:dup#1' removes ONLY occurrence 1, preserving occurrence 0!
      expect(repo.pruneInjectionsByKeys(db, 's-repo', 'anthropic', 0, ['prompt:dup#1'])).toBe(1)
      expect(repo.loadEpochInjections(db, 's-repo', 'anthropic', 0).map(r => `${r.anchorKey}#${r.occurrenceIdx}`)).toEqual([
        'prompt:dup#0',
        'tool:t1#0'
      ])

      // pruneInjectionsByAnchors removes specific (anchorKey, occurrenceIdx)
      expect(
        repo.pruneInjectionsByAnchors(db, 's-repo', 'anthropic', 0, [{ anchorKey: 'tool:t1', occurrenceIdx: 0 }])
      ).toBe(1)
      expect(repo.loadEpochInjections(db, 's-repo', 'anthropic', 0).map(r => r.anchorKey)).toEqual(['prompt:dup'])

      // touchActiveSessionProgress updates progress when defined, preserves when undefined
      repo.touchActiveSessionProgress(db, {
        sessionId: 's-repo',
        provider: 'anthropic',
        progressBytes: 4096,
        nowMs: 2500
      })
      expect(repo.readSessionEpochState(db, 's-repo', 'anthropic').lastProgressBytes).toBe(4096)
      repo.touchActiveSessionProgress(db, {
        sessionId: 's-repo',
        provider: 'anthropic',
        nowMs: 2600
      })
      expect(repo.readSessionEpochState(db, 's-repo', 'anthropic').lastProgressBytes).toBe(4096)

      // advanceCompactionEpochTx bumps epoch monotonically and clears suppression state
      const adv = repo.advanceCompactionEpochTx(db, {
        sessionId: 's-repo',
        provider: 'anthropic',
        progressBytes: 128,
        nowMs: 3000
      })
      expect(adv).toEqual({ previousEpoch: 0, newEpoch: 1 })
      expect(repo.readSessionEpochState(db, 's-repo', 'anthropic')).toEqual({
        maxEpoch: 1,
        lastProgressBytes: 128
      })
    } finally {
      pool.closeAll()
    }
  })

  it('persists session extraction watermarks across idle prune/resume and exponential backoff across failures (Bug #3)', () => {
    const root = makeTempDir()
    let now = 10_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })

    try {
      const observerStore = new SqliteSessionObserverStore({
        namespace: 'bug3_watermark_ns',
        dbPool: pool,
        clock
      })

      expect(observerStore.getSessionWatermark('sess-wm', 'anthropic')).toBeNull()

      // Turn 1..6 observed and extracted
      const events = Array.from({ length: 6 }, (_, i) => [
        { type: 'user' as const, text: `prompt ${i}`, timestampMs: now + i * 10 },
        { type: 'assistant' as const, text: `reply ${i}`, timestampMs: now + i * 10 + 5 }
      ]).flat()
      observerStore.appendEvents({
        sessionId: 'sess-wm',
        provider: 'anthropic',
        project: 'repo:app',
        cwd: '/srv/app',
        events,
        nowMs: now
      })
      observerStore.advanceExtractedEventIdx('sess-wm', 12, 'anthropic', { overlapTurns: 2 })

      const beforePrune = observerStore.loadSession('sess-wm', 'anthropic')!
      expect(beforePrune.extractedHighWater).toBe(12)
      expect(beforePrune.events.length).toBeLessThan(12)

      // Idle prune removes active_sessions row but RETAINS watermark so resume won't re-extract history!
      now += 16 * 60_000
      expect(observerStore.pruneIdleSessionRetainingWatermark('sess-wm', beforePrune.lastSeenAt, 'anthropic')).toBe(true)
      expect(observerStore.loadSession('sess-wm', 'anthropic')).toBeNull()

      const wmAfterPrune = observerStore.getSessionWatermark('sess-wm', 'anthropic')
      expect(wmAfterPrune).not.toBeNull()
      expect(wmAfterPrune!.extractedHighWater).toBe(12)
      expect(wmAfterPrune!.prunedAt).toBe(now)

      // Resuming the session inherits extractedHighWater = 12 monotonically
      now += 60_000
      const resumed = observerStore.appendEvents({
        sessionId: 'sess-wm',
        provider: 'anthropic',
        events: [{ type: 'user', text: 'resumed turn', timestampMs: now }],
        nowMs: now
      })
      expect(resumed.extractedHighWater).toBe(12)
      expect(resumed.retryCount).toBe(0)
      expect(resumed.nextRetryAt).toBeNull()

      // Persisted exponential backoff on extraction failures
      const idleCutoff = now + 20 * 60_000
      now = idleCutoff

      const fail1 = observerStore.recordExtractionFailureWithBackoff('sess-wm', 'anthropic', {
        nowMs: now,
        baseBackoffMs: DEFAULT_EXTRACTION_BACKOFF_BASE_MS,
        maxBackoffMs: 10 * 60_000,
        maxRetentionMs: 24 * 60 * 60 * 1000
      })!
      expect(fail1.retryCount).toBe(1)
      expect(fail1.firstFailureAt).toBe(now)
      expect(fail1.nextRetryAt).toBe(now + 60_000)
      expect(fail1.retentionExpired).toBe(false)

      // While backed off (now + 30s < nextRetryAt), listIdleSessions with nowMs skips it!
      expect(
        observerStore.listIdleSessions(idleCutoff, {
          nowMs: now + 30_000,
          maxFailedRetentionMs: 24 * 60 * 60 * 1000
        })
      ).toEqual([])

      // Once nextRetryAt arrives, it becomes eligible again
      now += 60_000
      expect(
        observerStore.listIdleSessions(idleCutoff, {
          nowMs: now,
          maxFailedRetentionMs: 24 * 60 * 60 * 1000
        })
      ).toHaveLength(1)

      // Second failure doubles backoff to 2 minutes and preserves original firstFailureAt
      const fail2 = observerStore.recordExtractionFailureWithBackoff('sess-wm', 'anthropic', {
        nowMs: now,
        baseBackoffMs: 60_000,
        maxBackoffMs: 10 * 60_000,
        maxRetentionMs: 24 * 60 * 60 * 1000
      })!
      expect(fail2.retryCount).toBe(2)
      expect(fail2.firstFailureAt).toBe(fail1.firstFailureAt)
      expect(fail2.nextRetryAt).toBe(now + 120_000)
      expect(fail2.retentionExpired).toBe(false)

      // 24h after firstFailureAt, failure marks retentionExpired = true and listIdleSessions surfaces it even before nextRetryAt
      const at24h = fail1.firstFailureAt + 24 * 60 * 60 * 1000
      const failExpired = observerStore.recordExtractionFailureWithBackoff('sess-wm', 'anthropic', {
        nowMs: at24h,
        baseBackoffMs: 60_000,
        maxBackoffMs: 10 * 60_000,
        maxRetentionMs: 24 * 60 * 60 * 1000
      })!
      expect(failExpired.retentionExpired).toBe(true)
      expect(
        observerStore.listIdleSessions(at24h, {
          nowMs: at24h,
          maxFailedRetentionMs: 24 * 60 * 60 * 1000
        })
      ).toHaveLength(1)

      // clearExtractionFailure resets persisted failure columns
      observerStore.clearExtractionFailure('sess-wm', 'anthropic')
      const cleared = observerStore.loadSession('sess-wm', 'anthropic')!
      expect(cleared.retryCount).toBe(0)
      expect(cleared.firstFailureAt).toBeNull()
      expect(cleared.nextRetryAt).toBeNull()
    } finally {
      pool.closeAll()
    }
  })

  it('preserves extraction backoff on appendEvents, persists ingestCursor atomically, preserves suppression on idle prune, and purges pruned rows after 24h (Bugs #1, #4, #8)', () => {
    const root = makeTempDir()
    const HOUR_MS = 60 * 60 * 1000
    let now = 50_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    const vectorCache = new VectorIndexCache({ dim: DIM, clock })
    const repo = createSqliteSessionInjectionRepo()

    try {
      const { sessionStore } = createNamespaceAdapters({
        namespace: 'bugs_1_4_8_ns',
        dbPool: pool,
        vectorCache,
        clock
      })
      const observerStore = new SqliteSessionObserverStore({
        namespace: 'bugs_1_4_8_ns',
        dbPool: pool,
        clock
      })
      const db = pool.getDb('bugs_1_4_8_ns')

      // 1. Seed suppression state, prompt embedding, compaction epoch, cwd, project
      const prevEmbed = unitBasis(19)
      repo.advanceCompactionEpochTx(db, {
        sessionId: 'sess-preserve',
        provider: 'anthropic',
        cwd: '/srv/app',
        project: 'repo:app',
        progressBytes: 1024,
        nowMs: now
      })
      sessionStore.updateRetrievalState('sess-preserve', {
        recentlyInjectedIds: ['mem-a', 'mem-b'],
        previousPromptEmbedding: prevEmbed,
        lastPromptAt: '2026-11-25T00:00:00Z'
      })
      const preAppendSup = sessionStore.load('sess-preserve')!
      expect(preAppendSup.recentlyInjectedIds).toEqual(['mem-a', 'mem-b'])
      expect(preAppendSup.retrievalStateVersion).toBe(2)

      // 2. Append events with ingestCursor persisted atomically
      const afterAppend1 = observerStore.appendEvents({
        sessionId: 'sess-preserve',
        provider: 'anthropic',
        project: 'repo:app',
        cwd: '/srv/app',
        events: [{ type: 'user', text: 'turn 1', timestampMs: now }],
        ingestCursor: { msgCount: 4, tailHash: 'hash-turn-1' },
        nowMs: now
      })
      expect(afterAppend1.lastIngestedMsgCount).toBe(4)
      expect(afterAppend1.lastIngestedTailHash).toBe('hash-turn-1')

      // Subsequent append without ingestCursor preserves cursor
      now += 1_000
      const afterAppend2 = observerStore.appendEvents({
        sessionId: 'sess-preserve',
        provider: 'anthropic',
        events: [{ type: 'assistant', text: 'reply 1', timestampMs: now }],
        nowMs: now
      })
      expect(afterAppend2.lastIngestedMsgCount).toBe(4)
      expect(afterAppend2.lastIngestedTailHash).toBe('hash-turn-1')

      // 3. Bug #1: Record extraction failure backoff, then appendEvents -> MUST NOT reset backoff!
      now += 1_000
      const failure = observerStore.recordExtractionFailureWithBackoff('sess-preserve', 'anthropic', {
        nowMs: now,
        baseBackoffMs: 60_000,
        maxBackoffMs: 600_000
      })!
      expect(failure.retryCount).toBe(1)

      now += 5_000
      const afterAppendWithBackoff = observerStore.appendEvents({
        sessionId: 'sess-preserve',
        provider: 'anthropic',
        events: [{ type: 'user', text: 'turn 2 while backed off', timestampMs: now }],
        ingestCursor: { msgCount: 6, tailHash: 'hash-turn-2' },
        nowMs: now
      })
      expect(afterAppendWithBackoff.retryCount).toBe(1)
      expect(afterAppendWithBackoff.firstFailureAt).toBe(failure.firstFailureAt)
      expect(afterAppendWithBackoff.nextRetryAt).toBe(failure.nextRetryAt)
      expect(afterAppendWithBackoff.lastIngestedMsgCount).toBe(6)
      expect(afterAppendWithBackoff.lastIngestedTailHash).toBe('hash-turn-2')

      // Reload from DB confirms backoff persisted across append
      const reloaded = observerStore.loadSession('sess-preserve', 'anthropic')!
      expect(reloaded.retryCount).toBe(1)
      expect(reloaded.firstFailureAt).toBe(failure.firstFailureAt)
      expect(reloaded.nextRetryAt).toBe(failure.nextRetryAt)

      // 4. Bug #8: 15m idle prune clears ONLY events/cursors/backoff & preserves suppression/epoch/cwd/project
      const lastSeenBeforePrune = reloaded.lastSeenAt
      now += 16 * 60_000
      expect(
        observerStore.pruneIdleSessionRetainingWatermark('sess-preserve', lastSeenBeforePrune, 'anthropic')
      ).toBe(true)
      // Re-pruning an already-pruned row is a no-op
      expect(
        observerStore.pruneIdleSessionRetainingWatermark('sess-preserve', lastSeenBeforePrune, 'anthropic')
      ).toBe(false)

      // listIdleSessions skips already-pruned rows
      expect(observerStore.listIdleSessions(now)).toEqual([])
      expect(observerStore.loadSession('sess-preserve', 'anthropic')).toBeNull()

      // Raw active_sessions row STILL exists with cleared transcript/cursors/backoff & preserved suppression!
      const rawRow = db
        .query<{
          events_json: string
          last_extracted_event_idx: number
          last_ingested_msg_count: number
          last_ingested_tail_hash: string
          next_retry_at: number | null
          retry_count: number
          first_failure_at: number | null
          pruned_at: number | null
          compaction_epoch: number
          cwd: string | null
          project: string | null
        }, [string, string]>(
          `SELECT events_json, last_extracted_event_idx, last_ingested_msg_count, last_ingested_tail_hash,
                  next_retry_at, retry_count, first_failure_at, pruned_at, compaction_epoch, cwd, project
           FROM active_sessions WHERE session_id = ? AND provider = ?`
        )
        .get('sess-preserve', 'anthropic')!
      expect(rawRow).toEqual({
        events_json: '[]',
        last_extracted_event_idx: 0,
        last_ingested_msg_count: 0,
        last_ingested_tail_hash: '',
        next_retry_at: null,
        retry_count: 0,
        first_failure_at: null,
        pruned_at: now,
        compaction_epoch: 1,
        cwd: '/srv/app',
        project: 'repo:app'
      })

      // SqliteSessionSuppressionStore.load STILL sees full suppression state after 15m idle prune!
      const supAfterPrune = sessionStore.load('sess-preserve')!
      expect(supAfterPrune).not.toBeNull()
      expect(supAfterPrune.recentlyInjectedIds).toEqual(['mem-a', 'mem-b'])
      expect(supAfterPrune.previousPromptEmbedding).toHaveLength(DIM)
      expect(supAfterPrune.previousPromptEmbedding![19]).toBeCloseTo(1, 5)
      expect(supAfterPrune.retrievalStateVersion).toBe(2)
      expect(supAfterPrune.lastPromptAt).toBe('2026-11-25T00:00:00Z')
      expect(supAfterPrune.cwd).toBe('/srv/app')
      expect(observerStore.getActiveSessionProject('sess-preserve', 'anthropic')).toEqual({
        project: 'repo:app',
        cwd: '/srv/app'
      })

      // 5. pruneRetentionData keeps pruned row within 24h and deletes it past 24h
      const res12h = pruneRetentionData(db, lastSeenBeforePrune + 12 * HOUR_MS)
      expect(res12h.prunedSessionsDeleted).toBe(0)
      expect(sessionStore.load('sess-preserve')).not.toBeNull()

      const res25h = pruneRetentionData(db, lastSeenBeforePrune + 25 * HOUR_MS)
      expect(res25h.prunedSessionsDeleted).toBe(1)
      expect(sessionStore.load('sess-preserve')).toBeNull()
    } finally {
      pool.closeAll()
    }
  })

  it('iterates active records with keyset pagination (seq > ?) across >500 rows without skipping or duplicating under concurrent mutations (Bug #2)', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const db = pool.getDb('keyset_iter_ns')
      const total = 620
      const batch = Array.from({ length: total }, (_, i) => ({
        record: {
          id: `ks-${String(i).padStart(4, '0')}`,
          type: 'discovery' as const,
          what: `Keyset record ${i}`,
          where: 'src/ks.ts',
          evidence: 'test',
          confidence: 'verified' as const,
          scope: 'project' as const,
          project: 'repo:ks',
          timestamp: 1000 + i,
          embedding: unitBasis(i % 64)
        }
      }))
      insertPreparedMemoryBatch(db, batch, { embeddingDim: DIM, nowMs: 2000 })

      const { store } = createNamespaceAdapters({
        namespace: 'keyset_iter_ns',
        dbPool: pool,
        vectorCache
      })

      const seen: string[] = []
      let mutated = false
      for await (const rec of store.iterate({ filter: { excludeDeprecated: true } })) {
        seen.push(rec.id)
        // Mid-first-page, deprecate 10 already-yielded early records!
        // With OFFSET pagination this shifts page 2 backward and skips 10 records;
        // with keyset pagination (`seq > lastSeq`) all remaining records are yielded with zero skips/duplicates!
        if (!mutated && seen.length === 100) {
          mutated = true
          await store.patchMany(seen.slice(0, 10), { deprecated: true, deprecatedAt: 5000 })
        }
      }

      expect(seen).toHaveLength(total)
      expect(new Set(seen).size).toBe(total)
      expect(seen[0]).toBe('ks-0000')
      expect(seen[total - 1]).toBe(`ks-${String(total - 1).padStart(4, '0')}`)
    } finally {
      pool.closeAll()
    }
  })
})
