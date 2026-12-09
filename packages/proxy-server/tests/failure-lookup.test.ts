import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'bun:test'
import type {
  CommandRecord,
  ErrorRecord,
  WarningRecord
} from '@claude-memory/core'
import { NamespaceDbPool } from '../src/db.js'
import { runFailedBashLookup } from '../src/failure-lookup.js'
import { createNamespaceAdapters } from '../src/store-adapter.js'
import { VectorIndexCache } from '../src/vector-index.js'

const DIM = 1024
const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cm-proxy-failure-test-'))
  tempDirs.push(dir)
  return dir
}

function unitBasis(index: number): number[] {
  const vec = new Array<number>(DIM).fill(0)
  vec[index % DIM] = 1
  return vec
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

describe('failure-lookup.ts — deterministic <50ms failed-Bash lookup', () => {
  it('matches error, warning, and resolved command records in <50ms with 0 embedder/LLM calls, capped at 2', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })
    let embedCalls = 0

    try {
      const adapters = createNamespaceAdapters({
        namespace: 'fail_ns',
        dbPool: pool,
        vectorCache,
        embedder: {
          dimensions: DIM,
          async embed() {
            embedCalls += 1
            return []
          }
        }
      })

      const errRec: ErrorRecord = {
        id: 'err-sqlite-lock-1',
        type: 'error',
        errorText: 'SQLITE_BUSY: database is locked during concurrent migration',
        errorType: 'sqlite',
        resolution: 'Enable WAL mode and busy_timeout=5000',
        context: { project: 'repo:myapp' },
        scope: 'project',
        project: 'repo:myapp',
        timestamp: 1000,
        embedding: unitBasis(1)
      }
      const warnRec: WarningRecord = {
        id: 'warn-sqlite-lock-2',
        type: 'warning',
        avoid: 'running concurrent sqlite migrations without busy_timeout',
        useInstead: 'set PRAGMA busy_timeout = 5000 before migration',
        reason: 'prevents SQLITE_BUSY database is locked failures',
        severity: 'warning',
        scope: 'project',
        project: 'repo:myapp',
        timestamp: 2000,
        embedding: unitBasis(2)
      }
      const cmdWithRes: CommandRecord = {
        id: 'cmd-sqlite-lock-3',
        type: 'command',
        command: 'sqlite3 app.db "PRAGMA busy_timeout=5000;"',
        exitCode: 1,
        outcome: 'failure',
        resolution: 'Fix SQLITE_BUSY database is locked during concurrent migration',
        context: { project: 'repo:myapp', cwd: '/srv/myapp', intent: 'unlock sqlite' },
        scope: 'project',
        project: 'repo:myapp',
        timestamp: 3000,
        embedding: unitBasis(3)
      }
      const cmdNoRes: CommandRecord = {
        id: 'cmd-no-res-4',
        type: 'command',
        command: 'sqlite3 app.db "VACUUM;"',
        exitCode: 1,
        outcome: 'failure',
        context: { project: 'repo:myapp', cwd: '/srv/myapp', intent: 'SQLITE_BUSY database locked' },
        scope: 'project',
        project: 'repo:myapp',
        timestamp: 4000,
        embedding: unitBasis(4)
      }

      await adapters.store.insert(errRec)
      await adapters.store.insert(warnRec)
      await adapters.store.insert(cmdWithRes)
      await adapters.store.insert(cmdNoRes)

      const res = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'bun run migrate',
        errorText: 'Exit code 1\nSQLITE_BUSY: database is locked during concurrent migration',
        cwd: '/Users/dev/work/myapp'
      })

      expect(embedCalls).toBe(0)
      expect(res.durationMs).toBeLessThan(50)
      expect(res.matchedIds.length).toBeLessThanOrEqual(2)
      expect(res.matchedIds[0]).toBe('err-sqlite-lock-1')
      expect(res.records.map(r => r.id)).toEqual(res.matchedIds)
      expect(res.settings?.autoInject).toBe(true)
      expect(res.matchedIds).not.toContain('cmd-no-res-4')
      expect(res.context).toContain('<known-failure-matches>')
      expect(res.context).toContain('Enable WAL mode and busy_timeout=5000')
    } finally {
      pool.closeAll()
    }
  })

  it('supports Codex exit payloads, catch-all cwd shared scoping, and weak-hit exclusion', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const adapters = createNamespaceAdapters({
        namespace: 'fail_codex_ns',
        dbPool: pool,
        vectorCache
      })

      await adapters.store.insert({
        id: 'global-eacces-1',
        type: 'error',
        errorText: 'EACCES: permission denied opening /var/run/docker.sock',
        errorType: 'filesystem',
        resolution: 'Add user to docker group or check socket permissions',
        context: { project: '' },
        scope: 'global',
        project: '',
        timestamp: 1000,
        embedding: unitBasis(10)
      })
      await adapters.store.insert({
        id: 'other-proj-eacces-2',
        type: 'error',
        errorText: 'EACCES: permission denied opening /var/run/docker.sock',
        errorType: 'filesystem',
        resolution: 'Project-only fix for private repo',
        context: { project: 'repo:secret' },
        scope: 'project',
        project: 'repo:secret',
        timestamp: 2000,
        embedding: unitBasis(11)
      })
      for (let i = 0; i < 6; i += 1) {
        await adapters.store.insert({
          id: `bg-disc-${i}`,
          type: 'discovery',
          what: `Unrelated background topic number ${i} about nginx upstream buffers`,
          where: `nginx-${i}.conf`,
          evidence: 'ops',
          confidence: 'verified',
          scope: 'project',
          project: 'repo:other',
          timestamp: 2100 + i,
          embedding: unitBasis(50 + i)
        })
      }

      // Catch-all cwd (/tmp/scratch) restricts to shared scopes only
      const codexTextRes = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'shell_command',
        command: 'docker ps',
        errorText: 'Exit code: 1\nEACCES: permission denied opening /var/run/docker.sock',
        cwd: '/tmp/scratch'
      })
      expect(codexTextRes.matchedIds).toEqual(['global-eacces-1'])
      expect(codexTextRes.matchedIds).not.toContain('other-proj-eacces-2')

      // JSON custom_tool_call_output payload
      const codexJsonRes = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'custom_tool',
        command: 'docker ps',
        errorText: JSON.stringify({
          exit_code: 1,
          stderr: 'EACCES: permission denied opening /var/run/docker.sock'
        }),
        cwd: '/Users/alice'
      })
      expect(codexJsonRes.matchedIds).toEqual(['global-eacces-1'])

      // Non-technical denial & benign grep exit 1 return empty
      const denialRes = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'rm -rf /tmp/foo',
        errorText: "The user doesn't want to proceed with this tool use.",
        cwd: '/srv/app'
      })
      expect(denialRes.context).toBe('')
      expect(denialRes.matchedIds).toEqual([])
      expect(denialRes.records).toEqual([])
    } finally {
      pool.closeAll()
    }
  })

  it('suppresses repeat failures via sessionStore, respects autoInject/signal abort, and ignores git URLs in command/stderr', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const adapters = createNamespaceAdapters({
        namespace: 'fail_suppress_ns',
        dbPool: pool,
        vectorCache
      })

      await adapters.store.insert({
        id: 'err-redis-conn-1',
        type: 'error',
        errorText: 'ECONNREFUSED 127.0.0.1:6379 connecting to redis',
        errorType: 'network',
        resolution: 'Start redis-server before running integration tests',
        context: { project: 'repo:webapp' },
        scope: 'project',
        project: 'repo:webapp',
        timestamp: 1000,
        embedding: unitBasis(20)
      })

      // Command containing an unrelated git remote URL must NOT hijack repo:webapp attribution
      const first = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'git clone git@github.com:other/repo.git && bun test',
        errorText: 'Exit code 1\nError: connect ECONNREFUSED 127.0.0.1:6379 connecting to redis',
        cwd: '/srv/webapp',
        sessionId: 'sess-fail-1',
        sessionStore: adapters.sessionStore
      })
      expect(first.matchedIds).toEqual(['err-redis-conn-1'])
      expect(first.records).toHaveLength(1)
      expect(first.settings?.settings.enableTopicSuppression).toBe(true)

      // Record suppression as server does after commitInjection
      adapters.sessionStore.updateRetrievalState('sess-fail-1', {
        recentlyInjectedIds: first.matchedIds
      })

      const second = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'bun test',
        errorText: 'Exit code 1\nError: connect ECONNREFUSED 127.0.0.1:6379 connecting to redis',
        cwd: '/srv/webapp',
        sessionId: 'sess-fail-1',
        sessionStore: adapters.sessionStore
      })
      expect(second.matchedIds).toEqual([])
      expect(second.records).toEqual([])
      expect(second.context).toBe('')

      // Pre-aborted signal short-circuits without calling bm25Search
      let bm25Called = false
      const origBm25 = adapters.store.bm25Search.bind(adapters.store)
      adapters.store.bm25Search = async (...args) => {
        bm25Called = true
        return origBm25(...args)
      }
      const abortedController = new AbortController()
      abortedController.abort()
      const abortedRes = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'bun test',
        errorText: 'Exit code 1\nError: connect ECONNREFUSED 127.0.0.1:6379',
        cwd: '/srv/webapp',
        signal: abortedController.signal
      })
      expect(bm25Called).toBe(false)
      expect(abortedRes.aborted).toBe(true)
      expect(abortedRes.records).toEqual([])

      // autoInject: false short-circuits without calling bm25Search
      adapters.settingsStore.saveSettings({ autoInject: false })
      const disabled = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'bun test',
        errorText: 'Exit code 1\nError: connect ECONNREFUSED 127.0.0.1:6379',
        cwd: '/srv/webapp'
      })
      expect(bm25Called).toBe(false)
      expect(disabled.context).toBe('')
      expect(disabled.matchedIds).toEqual([])
      expect(disabled.records).toEqual([])
      expect(disabled.settings?.autoInject).toBe(false)

      // Arrival-based deadline clamping: exhausted budget skips BM25 cleanly with aborted: true
      adapters.settingsStore.saveSettings({ autoInject: true })
      bm25Called = false
      const nowFixed = 500_000
      const exhaustedFail = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'bun test',
        errorText: 'Exit code 1\nError: connect ECONNREFUSED 127.0.0.1:6379 connecting to redis',
        cwd: '/srv/webapp',
        requestStartMs: nowFixed - 2600,
        retrievalBudgetMs: 2500,
        clock: { now: () => nowFixed }
      })
      expect(exhaustedFail.aborted).toBe(true)
      expect(exhaustedFail.matchedIds).toEqual([])
      expect(bm25Called).toBe(false)

      // Large body parsed in 120ms under a 2500ms proxy budget still runs failure lookup cleanly
      const validBudgetFail = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'bun test',
        errorText: 'Exit code 1\nError: connect ECONNREFUSED 127.0.0.1:6379 connecting to redis',
        cwd: '/srv/webapp',
        requestStartMs: nowFixed - 120,
        retrievalBudgetMs: 2500,
        clock: { now: () => nowFixed }
      })
      expect(validBudgetFail.aborted).toBeUndefined()
      expect(validBudgetFail.matchedIds).toEqual(['err-redis-conn-1'])

      // Cold-DB BM25 taking >50ms (within overall 2500ms arrival budget) MUST NOT discard finished hits!
      let slowNow = 600_000
      adapters.store.bm25Search = async (...args) => {
        const hits = await origBm25(...args)
        slowNow += 60
        return hits
      }
      const coldDbHit = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'bun test',
        errorText: 'Exit code 1\nError: connect ECONNREFUSED 127.0.0.1:6379 connecting to redis',
        cwd: '/srv/webapp',
        requestStartMs: slowNow + 60_000, // future skew clamped to now + 2500ms budget
        retrievalBudgetMs: 2500,
        clock: { now: () => slowNow }
      })
      expect(coldDbHit.aborted).toBeUndefined()
      expect(coldDbHit.matchedIds).toEqual(['err-redis-conn-1'])
      expect(coldDbHit.context).toContain('Start redis-server')

      // Arrival budget expiring BEFORE BM25 starts (e.g. during settings/session load) skips BM25 cleanly
      let preSearchNow = 700_000
      let preSearchBm25Called = false
      adapters.store.bm25Search = async (...args) => {
        preSearchBm25Called = true
        return origBm25(...args)
      }
      const origLoadSettings = adapters.settingsStore.loadSettings.bind(adapters.settingsStore)
      adapters.settingsStore.loadSettings = () => {
        preSearchNow += 3000
        return origLoadSettings()
      }
      const preExpired = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'bun test',
        errorText: 'Exit code 1\nError: connect ECONNREFUSED 127.0.0.1:6379 connecting to redis',
        cwd: '/srv/webapp',
        requestStartMs: preSearchNow,
        retrievalBudgetMs: 2500,
        clock: { now: () => preSearchNow }
      })
      expect(preExpired.aborted).toBe(true)
      expect(preExpired.matchedIds).toEqual([])
      expect(preSearchBm25Called).toBe(false)
      adapters.settingsStore.loadSettings = origLoadSettings

      // Mid-lookup client signal abort still discards results so aborted requests never commit
      const midAbortCtrl = new AbortController()
      adapters.store.bm25Search = async (...args) => {
        const hits = await origBm25(...args)
        midAbortCtrl.abort()
        return hits
      }
      const midAborted = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'bun test',
        errorText: 'Exit code 1\nError: connect ECONNREFUSED 127.0.0.1:6379 connecting to redis',
        cwd: '/srv/webapp',
        signal: midAbortCtrl.signal
      })
      expect(midAborted.aborted).toBe(true)
      expect(midAborted.matchedIds).toEqual([])
    } finally {
      pool.closeAll()
    }
  })

  it('excludes command records and ignores command-head-only token overlap on unrelated failures', async () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const vectorCache = new VectorIndexCache({ dim: DIM })

    try {
      const adapters = createNamespaceAdapters({
        namespace: 'fail_no_cmd_ns',
        dbPool: pool,
        vectorCache
      })

      await adapters.store.insert({
        id: 'cmd-backfill-1',
        type: 'command',
        command: 'ssh cproxy@10.0.6.22 /home/cproxy/.bun/bin/bun run /opt/ai-proxy/scripts/backfill-attribution.ts',
        exitCode: 0,
        outcome: 'success',
        resolution: 'Set DB_PATH when targeting personal DB',
        context: { cwd: '/mnt/Programming/ai-proxy', intent: 'backfill attribution on VPS', project: 'repo:ai-proxy' },
        scope: 'project',
        project: 'repo:ai-proxy',
        timestamp: 1000,
        embedding: unitBasis(1)
      })
      await adapters.store.insert({
        id: 'warn-ssh-1',
        type: 'warning',
        avoid: 'Running ssh cproxy@10.0.6.22 bun scripts without process.exit(0)',
        useInstead: 'End scripts with process.exit(0)',
        reason: 'Event loop timer hangs SSH session',
        severity: 'warning',
        scope: 'project',
        project: 'repo:ai-proxy',
        timestamp: 2000,
        embedding: unitBasis(2)
      })

      const res = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'ssh cproxy@10.0.6.22 /home/cproxy/.bun/bin/bun -e "SELECT active FROM users"',
        errorText: 'Exit code 1\nSQLiteError: no such column: active',
        cwd: '/mnt/Programming/ai-proxy'
      })
      expect(res.matchedIds).toEqual([])

      // Excludes warnings, alreadyInjectedIds, and self-session errors while matching genuine error recurrences
      await adapters.store.insert({
        id: 'err-self-1',
        type: 'error',
        errorText: 'SQLiteError: no such column: is_memory_account',
        errorType: 'sqlite',
        resolution: 'Use migrated snapshot',
        context: { project: 'repo:ai-proxy' },
        scope: 'project',
        project: 'repo:ai-proxy',
        sourceSessionId: 'sess-origin',
        timestamp: 3000,
        embedding: unitBasis(3)
      })
      const selfRes = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'bun test',
        errorText: 'Exit code 1\nSQLiteError: no such column: is_memory_account',
        cwd: '/mnt/Programming/ai-proxy',
        sessionId: 'sess-origin'
      })
      expect(selfRes.matchedIds).toEqual([])

      const otherRes = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'bun test',
        errorText: 'Exit code 1\nSQLiteError: no such column: is_memory_account',
        cwd: '/mnt/Programming/ai-proxy',
        sessionId: 'sess-other'
      })
      expect(otherRes.matchedIds).toEqual(['err-self-1'])

      const alreadyInjectedRes = await runFailedBashLookup({
        store: adapters.store,
        settingsStore: adapters.settingsStore,
        toolName: 'Bash',
        command: 'bun test',
        errorText: 'Exit code 1\nSQLiteError: no such column: is_memory_account',
        cwd: '/mnt/Programming/ai-proxy',
        sessionId: 'sess-other',
        alreadyInjectedIds: ['err-self-1']
      })
      expect(alreadyInjectedRes.matchedIds).toEqual([])
    } finally {
      pool.closeAll()
    }
  })
})
