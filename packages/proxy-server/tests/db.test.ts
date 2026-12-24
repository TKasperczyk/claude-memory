import { spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { Database } from 'bun:sqlite'
import { afterEach, describe, expect, it } from 'bun:test'
import { DAY_MS } from '@claude-memory/core'
import {
  DatabasePoolClosedError,
  EmbeddingDimensionMismatchError,
  InvalidNamespaceError,
  NamespaceDbPool,
  SCHEMA_VERSION,
  SchemaVersionMismatchError,
  UnsafeDatabasePathError,
  discoverNamespaces,
  initializeNamespaceSchema,
  openNamespaceDatabase,
  resolveNamespaceDbPath,
  validateNamespace
} from '../src/db.js'
import { NamespaceApiKeyRegistry } from '../src/http-utils.js'
import {
  CONFLICTED_NOTICE_USER_ID,
  ackHelpfulNotice,
  enqueueHelpfulNotice,
  getDeliveredHelpfulNoticeCount,
  helpfulSummaryStyleForUser,
  peekPendingHelpfulNotice,
  retireSessionHelpfulNotices
} from '../src/sqlite-helpful-notices.js'

const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cm-proxy-db-test-'))
  tempDirs.push(dir)
  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

describe('db.ts — namespace validation, security, schema & pool', () => {
  it('validates allowed namespaces and rejects path traversal / invalid characters', () => {
    expect(validateNamespace('user_1')).toBe('user_1')
    expect(validateNamespace('personal-prod_01')).toBe('personal-prod_01')
    expect(validateNamespace('a'.repeat(64))).toBe('a'.repeat(64))

    const invalid = [
      '',
      '.',
      '..',
      '../evil',
      '..\\evil',
      'a/b',
      'a\\b',
      'ns\0bad',
      'has space',
      'user.1',
      'user:1',
      'a'.repeat(65)
    ]
    for (const ns of invalid) {
      expect(() => validateNamespace(ns)).toThrow(InvalidNamespaceError)
    }
  })

  it('rejects symlinked dataDir and symlinked database files', () => {
    const root = makeTempDir()
    const realTarget = path.join(root, 'target')
    fs.mkdirSync(realTarget, { recursive: true })
    const symlinkDir = path.join(root, 'link-dir')
    fs.symlinkSync(realTarget, symlinkDir)

    expect(() => resolveNamespaceDbPath(symlinkDir, 'user_1')).toThrow(UnsafeDatabasePathError)

    const cleanDir = path.join(root, 'clean-data')
    fs.mkdirSync(cleanDir, { recursive: true, mode: 0o700 })
    const outsideFile = path.join(root, 'outside.db')
    fs.writeFileSync(outsideFile, '')
    const symlinkDb = path.join(cleanDir, 'user_2.db')
    fs.symlinkSync(outsideFile, symlinkDb)

    expect(() => resolveNamespaceDbPath(cleanDir, 'user_2')).toThrow(UnsafeDatabasePathError)
  })

  it('enforces 0o700 dataDir and 0o600 DB permissions, WAL mode, PRAGMAs, and full schema', () => {
    const root = makeTempDir()
    const dataDir = path.join(root, 'data')
    const { db, dbPath } = openNamespaceDatabase(dataDir, 'user_42')

    try {
      const dirMode = fs.statSync(dataDir).mode & 0o777
      const dbMode = fs.statSync(dbPath).mode & 0o777
      expect(dirMode).toBe(0o700)
      expect(dbMode).toBe(0o600)

      const walMode = db.query<{ journal_mode: string }, []>('PRAGMA journal_mode').get()
      expect(walMode?.journal_mode?.toLowerCase()).toBe('wal')

      const busyTimeout = db.query<{ timeout: number }, []>('PRAGMA busy_timeout').get()
      expect(busyTimeout?.timeout).toBe(5000)

      const syncMode = db.query<{ synchronous: number }, []>('PRAGMA synchronous').get()
      expect(syncMode?.synchronous).toBe(1) // NORMAL

      const fkMode = db.query<{ foreign_keys: number }, []>('PRAGMA foreign_keys').get()
      expect(fkMode?.foreign_keys).toBe(1)

      const tables = db
        .query<{ name: string }, []>(
          `SELECT name FROM sqlite_master WHERE type IN ('table', 'virtual table')`
        )
        .all()
        .map(r => r.name)

      for (const expectedTable of [
        'memories',
        'memories_fts',
        'session_injections',
        'active_sessions',
        'session_epochs',
        'session_extraction_watermarks',
        'extraction_runs',
        'maintenance_runs',
        'verdict_cache',
        'retrieval_telemetry',
        'retrieval_events',
        'token_usage_events',
        'user_settings',
        'schema_meta',
        'session_history',
        'session_injection_events',
        'session_memory_verdicts',
        'daily_stats_snapshots'
      ]) {
        expect(tables).toContain(expectedTable)
      }

      const memCols = db
        .query<{ name: string; pk: number }, []>('PRAGMA table_info(memories)')
        .all()
      expect(memCols.find(c => c.name === 'seq')?.pk).toBe(1)
      const memColNames = memCols.map(c => c.name)
      for (const expectedCol of [
        'seq',
        'id',
        'generalized',
        'last_generalization_check',
        'last_global_check',
        'last_conflict_check',
        'volatility',
        'ttl_days',
        'embedding',
        'embedding_dim'
      ]) {
        expect(memColNames).toContain(expectedCol)
      }

      const sessionColNames = db
        .query<{ name: string }, []>('PRAGMA table_info(active_sessions)')
        .all()
        .map(c => c.name)
      for (const deadCol of ['prompts_json', 'prompt_count', 'injection_count', 'last_status']) {
        expect(sessionColNames).not.toContain(deadCol)
      }
      for (const bug3Col of [
        'extracted_high_water',
        'last_ingested_msg_count',
        'last_ingested_tail_hash',
        'next_retry_at',
        'retry_count',
        'first_failure_at',
        'pruned_at'
      ]) {
        expect(sessionColNames).toContain(bug3Col)
      }

      const dimMeta = db
        .query<{ value: string }, []>(`SELECT value FROM schema_meta WHERE key = 'embedding_dim'`)
        .get()
      expect(dimMeta?.value).toBe('1024')
    } finally {
      db.close(false)
    }
  })

  it('keeps memories_fts synchronized on INSERT, UPDATE, and DELETE triggers', () => {
    const root = makeTempDir()
    const { db } = openNamespaceDatabase(root, 'fts_ns')
    try {
      db.run(
        `INSERT INTO memories (id, type, content_json, exact_text, search_text, timestamp)
         VALUES ('id-1', 'discovery', '{}', 'alpha beta', 'alpha beta', 1000)`
      )

      const hit1 = db
        .query<{ id: string }, []>(`SELECT id FROM memories_fts WHERE memories_fts MATCH '"alpha"'`)
        .all()
      expect(hit1.map(r => r.id)).toEqual(['id-1'])

      db.run(
        `UPDATE memories SET search_text = 'gamma delta' WHERE id = 'id-1'`
      )

      const oldHit = db
        .query<{ id: string }, []>(`SELECT id FROM memories_fts WHERE memories_fts MATCH '"alpha"'`)
        .all()
      expect(oldHit).toEqual([])

      const newHit = db
        .query<{ id: string }, []>(`SELECT id FROM memories_fts WHERE memories_fts MATCH '"gamma"'`)
        .all()
      expect(newHit.map(r => r.id)).toEqual(['id-1'])

      db.run(`DELETE FROM memories WHERE id = 'id-1'`)
      const afterDelete = db
        .query<{ id: string }, []>(`SELECT id FROM memories_fts WHERE memories_fts MATCH '"gamma"'`)
        .all()
      expect(afterDelete).toEqual([])
    } finally {
      db.close(false)
    }
  })

  it('evicts LRU and idle database handles and closes evicted handles', () => {
    const root = makeTempDir()
    let now = 10_000
    const evicted: string[] = []
    const pool = new NamespaceDbPool({
      dataDir: root,
      maxOpenDbs: 2,
      idleTtlMs: 5_000,
      clock: { now: () => now },
      onEvict: ns => evicted.push(ns)
    })

    const dbA = pool.getDb('ns_a')
    now += 100
    const dbB = pool.getDb('ns_b')
    expect(pool.listOpenNamespaces()).toHaveLength(2)

    // Touch ns_a so ns_b becomes LRU
    now += 100
    expect(pool.getDb('ns_a')).toBe(dbA)

    // Opening ns_c evicts ns_b and closes dbB
    now += 100
    pool.getDb('ns_c')
    expect(pool.listOpenNamespaces()).toHaveLength(2)
    expect(pool.hasOpenDb('ns_b')).toBe(false)
    expect(pool.hasOpenDb('ns_a')).toBe(true)
    expect(pool.hasOpenDb('ns_c')).toBe(true)
    expect(evicted).toEqual(['ns_b'])
    expect(() => dbB.query('SELECT 1').get()).toThrow()

    // Advance clock past idleTtlMs -> ns_a and ns_c evict
    now += 6_000
    const count = pool.evictIdle()
    expect(count).toBe(2)
    expect(pool.listOpenNamespaces()).toHaveLength(0)
    expect(evicted).toEqual(['ns_b', 'ns_a', 'ns_c'])

    pool.closeAll()
  })

  it('isolates data files strictly per namespace', () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    try {
      const db1 = pool.getDb('tenant_1')
      const db2 = pool.getDb('tenant_2')

      db1.run(
        `INSERT INTO memories (id, type, content_json, exact_text, search_text, timestamp)
         VALUES ('secret-1', 'discovery', '{}', 'tenant 1 secret', 'tenant 1 secret', 1000)`
      )

      const countInTenant2 = db2.query<{ cnt: number }, []>('SELECT COUNT(*) AS cnt FROM memories').get()
      expect(countInTenant2?.cnt).toBe(0)
      expect(fs.existsSync(path.join(root, 'tenant_1.db'))).toBe(true)
      expect(fs.existsSync(path.join(root, 'tenant_2.db'))).toBe(true)
    } finally {
      pool.closeAll()
    }
  })

  it('preserves explicit INTEGER PRIMARY KEY (seq) and FTS5 joins across DELETE + VACUUM (Bug #9b)', () => {
    const root = makeTempDir()
    const { db } = openNamespaceDatabase(root, 'fts_vacuum_ns')
    try {
      const insert = db.prepare(
        `INSERT INTO memories (id, type, content_json, exact_text, search_text, timestamp)
         VALUES (?, 'discovery', '{}', ?, ?, ?)`
      )
      insert.run('mem-1', 'alpha first', 'alpha first', 1000)
      insert.run('mem-2', 'beta second', 'beta second', 2000)
      insert.run('mem-3', 'gamma third', 'gamma third', 3000)
      insert.run('mem-4', 'delta fourth', 'delta fourth', 4000)

      // Delete early/middle rows so an implicit rowid would renumber on VACUUM
      db.run(`DELETE FROM memories WHERE id IN ('mem-1', 'mem-2')`)
      const seqBefore = db
        .query<{ seq: number; id: string }, []>('SELECT seq, id FROM memories ORDER BY seq ASC')
        .all()
      expect(seqBefore).toEqual([
        { seq: 3, id: 'mem-3' },
        { seq: 4, id: 'mem-4' }
      ])

      db.exec('VACUUM;')

      const seqAfter = db
        .query<{ seq: number; id: string }, []>('SELECT seq, id FROM memories ORDER BY seq ASC')
        .all()
      expect(seqAfter).toEqual([
        { seq: 3, id: 'mem-3' },
        { seq: 4, id: 'mem-4' }
      ])

      const gammaHits = db
        .query<{ seq: number; id: string; search_text: string }, []>(
          `SELECT m.seq, m.id, m.search_text
           FROM memories_fts
           JOIN memories m ON m.seq = memories_fts.rowid
           WHERE memories_fts MATCH '"gamma"'`
        )
        .all()
      expect(gammaHits).toEqual([{ seq: 3, id: 'mem-3', search_text: 'gamma third' }])

      const deltaHits = db
        .query<{ seq: number; id: string; search_text: string }, []>(
          `SELECT m.seq, m.id, m.search_text
           FROM memories_fts
           JOIN memories m ON m.seq = memories_fts.rowid
           WHERE memories_fts MATCH '"delta"'`
        )
        .all()
      expect(deltaHits).toEqual([{ seq: 4, id: 'mem-4', search_text: 'delta fourth' }])

      // Updating after VACUUM still triggers FTS delete+insert on the exact seq rowid
      db.run(`UPDATE memories SET search_text = 'omega updated' WHERE id = 'mem-4'`)
      const omegaHits = db
        .query<{ id: string }, []>(
          `SELECT m.id FROM memories_fts JOIN memories m ON m.seq = memories_fts.rowid WHERE memories_fts MATCH '"omega"'`
        )
        .all()
      expect(omegaHits).toEqual([{ id: 'mem-4' }])
    } finally {
      db.close(false)
    }
  })

  it('NamespaceDbPool.listOpenNamespaces() is read-only and never opens idle DBs or refreshes LRU/idle timestamps (Bug #8)', () => {
    const root = makeTempDir()
    let now = 10_000
    const pool = new NamespaceDbPool({
      dataDir: root,
      maxOpenDbs: 2,
      idleTtlMs: 5_000,
      clock: { now: () => now }
    })

    try {
      // Seed an idle namespace on disk and close it before opening it in pool
      const seeded = openNamespaceDatabase(root, 'disk_only_ns')
      seeded.db.close(false)
      expect(pool.listOpenNamespaces()).toEqual([])

      pool.getDb('open_ns_1')
      now += 1_000
      pool.getDb('open_ns_2')
      expect(pool.listOpenNamespaces().sort()).toEqual(['open_ns_1', 'open_ns_2'])
      expect(pool.hasOpenDb('disk_only_ns')).toBe(false)

      // Advance clock close to idle TTL for open_ns_1; calling listOpenNamespaces() and peekOpenDb() must NOT refresh LRU/idle timestamps
      now += 4_500 // open_ns_1 age = 5_500 >= 5_000; open_ns_2 age = 4_500 < 5_000
      expect(pool.listOpenNamespaces().sort()).toEqual(['open_ns_1', 'open_ns_2'])
      expect(pool.peekOpenDb('disk_only_ns')).toBeNull()
      const peeked1 = pool.peekOpenDb('open_ns_1')
      expect(peeked1).not.toBeNull()
      expect(
        peeked1!.query<{ c: number }, []>('SELECT COUNT(*) AS c FROM active_sessions').get()?.c
      ).toBe(0)
      expect(pool.hasOpenDb('disk_only_ns')).toBe(false)
      expect(pool.evictIdle()).toBe(1)
      expect(pool.listOpenNamespaces()).toEqual(['open_ns_2'])
      expect(pool.peekOpenDb('open_ns_1')).toBeNull()
      expect(pool.hasOpenDb('disk_only_ns')).toBe(false)
    } finally {
      pool.closeAll()
    }
    expect(pool.peekOpenDb('open_ns_2')).toBeNull()
  })

  it('creates fresh active_sessions with composite PRIMARY KEY (session_id, provider)', () => {
    const root = makeTempDir()
    const { db } = openNamespaceDatabase(root, 'fresh_pk_ns')
    try {
      const pkCols = db
        .query<{ name: string; pk: number }, []>('PRAGMA table_info(active_sessions)')
        .all()
        .filter(c => c.pk > 0)
        .sort((a, b) => a.pk - b.pk)
        .map(c => ({ name: c.name, pk: c.pk }))
      expect(pkCols).toEqual([
        { name: 'session_id', pk: 1 },
        { name: 'provider', pk: 2 }
      ])

      db.run(`INSERT INTO active_sessions (session_id, provider, compaction_epoch) VALUES ('shared-sid', 'anthropic', 1)`)
      db.run(`INSERT INTO active_sessions (session_id, provider, compaction_epoch) VALUES ('shared-sid', 'openai', 0)`)

      const rows = db
        .query<{ provider: string; compaction_epoch: number }, []>(
          `SELECT provider, compaction_epoch FROM active_sessions WHERE session_id = 'shared-sid' ORDER BY provider ASC`
        )
        .all()
      expect(rows).toEqual([
        { provider: 'anthropic', compaction_epoch: 1 },
        { provider: 'openai', compaction_epoch: 0 }
      ])
    } finally {
      db.close(false)
    }
  })

  it('sets busy_timeout = 5000 before journal_mode = WAL and handles concurrent readonly WAL recovery after db.transaction()', async () => {
    const root = makeTempDir()
    const dbPath = resolveNamespaceDbPath(root, 'wal_recovery_ns')
    const rawDb = new Database(dbPath, { create: true, readwrite: true })

    const execOrder: string[] = []
    let busyTimeoutWhenWalRan: number | undefined
    const origExec = rawDb.exec.bind(rawDb)
    rawDb.exec = ((sql: string) => {
      const trimmed = sql.trim()
      if (trimmed.startsWith('PRAGMA busy_timeout') || trimmed.startsWith('PRAGMA journal_mode')) {
        execOrder.push(trimmed)
        if (trimmed.startsWith('PRAGMA journal_mode')) {
          busyTimeoutWhenWalRan = rawDb.query<{ timeout: number }, []>('PRAGMA busy_timeout').get()?.timeout
        }
      }
      return origExec(sql)
    }) as typeof rawDb.exec

    try {
      initializeNamespaceSchema(rawDb)
      const busyIdx = execOrder.findIndex(s => s.includes('PRAGMA busy_timeout = 5000'))
      const walIdx = execOrder.findIndex(s => s.includes('PRAGMA journal_mode = WAL'))
      expect(busyIdx).toBe(0)
      expect(walIdx).toBe(1)
      expect(busyTimeoutWhenWalRan).toBe(5000)

      // Commit inside db.transaction() and close(false) without checkpointing to leave dirty -wal
      const writeTx = rawDb.transaction(() => {
        rawDb.run(
          `INSERT INTO memories (id, type, content_json, exact_text, search_text, timestamp)
           VALUES ('tx-row-1', 'discovery', '{}', 'wal recovery fact', 'wal recovery fact', 1000)`
        )
      })
      writeTx()
    } finally {
      rawDb.close(false)
    }

    // Spawn a concurrent process repeatedly opening the DB readonly while openNamespaceDatabase recovers WAL
    const readerScript = `
      const { Database } = require('bun:sqlite');
      const dbPath = process.argv[1];
      const end = Date.now() + 300;
      process.stdout.write('READY\\n');
      while (Date.now() < end) {
        let ro;
        try {
          ro = new Database(dbPath, { readonly: true });
          ro.exec('PRAGMA busy_timeout = 1000;');
          ro.query('SELECT COUNT(*) AS cnt FROM memories').get();
        } catch {
          // transient lock during recovery
        } finally {
          try { ro?.close(false); } catch {}
        }
      }
    `
    const child = spawn(process.execPath, ['-e', readerScript, dbPath], {
      stdio: ['ignore', 'pipe', 'pipe']
    })

    try {
      await new Promise<void>((resolveReady, rejectReady) => {
        const timer = setTimeout(() => rejectReady(new Error('Concurrent reader did not become ready')), 3000)
        child.stdout.on('data', (chunk: Buffer) => {
          if (chunk.toString('utf8').includes('READY')) {
            clearTimeout(timer)
            resolveReady()
          }
        })
        child.on('error', (err) => {
          clearTimeout(timer)
          rejectReady(err)
        })
      })

      for (let i = 0; i < 5; i++) {
        const { db } = openNamespaceDatabase(root, 'wal_recovery_ns')
        try {
          const row = db
            .query<{ id: string }, []>(`SELECT id FROM memories WHERE id = 'tx-row-1'`)
            .get()
          expect(row?.id).toBe('tx-row-1')
        } finally {
          db.close(false)
        }
      }
    } finally {
      await new Promise<void>((resolveExit) => {
        if (child.exitCode !== null || child.signalCode !== null) {
          resolveExit()
          return
        }
        child.once('exit', () => resolveExit())
        setTimeout(() => {
          try { child.kill('SIGKILL') } catch {}
          resolveExit()
        }, 2000)
      })
    }
  })

  it('NamespaceDbPool.closeAll() checkpoints and truncates -wal cleanly even after db.transaction()', () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const db = pool.getDb('wal_truncate_ns')
    const dbPath = resolveNamespaceDbPath(root, 'wal_truncate_ns')
    const walPath = `${dbPath}-wal`

    const insertTx = db.transaction(() => {
      db.run(
        `INSERT INTO memories (id, type, content_json, exact_text, search_text, timestamp)
         VALUES ('wal-tx-1', 'discovery', '{}', 'checkpoint test', 'checkpoint test', 2000)`
      )
    })
    insertTx()

    expect(fs.existsSync(walPath)).toBe(true)
    expect(fs.statSync(walPath).size).toBeGreaterThan(0)

    pool.closeAll()

    const walRemainingSize = fs.existsSync(walPath) ? fs.statSync(walPath).size : 0
    expect(walRemainingSize).toBe(0)

    const verifyDb = new Database(dbPath, { readonly: true })
    try {
      const row = verifyDb
        .query<{ id: string }, []>(`SELECT id FROM memories WHERE id = 'wal-tx-1'`)
        .get()
      expect(row?.id).toBe('wal-tx-1')
    } finally {
      verifyDb.close(false)
    }
  })

  it('discovers valid namespace .db files while skipping symlinks, directories, and invalid filenames', () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    pool.getDb('ns_beta')
    pool.getDb('ns_alpha')
    pool.closeAll()

    // Add symlinked .db, directory ending in .db, invalid namespace filename, and non-.db file
    const outsideFile = path.join(root, 'outside.txt')
    fs.writeFileSync(outsideFile, 'x')
    fs.symlinkSync(outsideFile, path.join(root, 'ns_symlink.db'))
    fs.mkdirSync(path.join(root, 'ns_dir.db'))
    fs.writeFileSync(path.join(root, 'bad.name.db'), '')
    fs.writeFileSync(path.join(root, 'notes.txt'), '')

    expect(discoverNamespaces(root, ['ns_extra', '../ignored'])).toEqual([
      'ns_alpha',
      'ns_beta',
      'ns_extra'
    ])
  })

  it('validates schema_meta.embedding_dim on open and fails fast on dimension mismatch', () => {
    const root = makeTempDir()
    const { db } = openNamespaceDatabase(root, 'dim_check_ns', { embeddingDim: 1024 })
    db.close(false)

    expect(() =>
      openNamespaceDatabase(root, 'dim_check_ns', { embeddingDim: 512 })
    ).toThrow(EmbeddingDimensionMismatchError)

    const mismatchPool = new NamespaceDbPool({ dataDir: root, embeddingDim: 768 })
    try {
      expect(() => mismatchPool.getDb('dim_check_ns')).toThrow(EmbeddingDimensionMismatchError)
    } finally {
      mismatchPool.closeAll()
    }
  })

  it('skips redundant full DDL, PRAGMA table_info, and schema_meta writes on already-initialized DB reopen', () => {
    const root = makeTempDir()
    const { db: initialDb, dbPath } = openNamespaceDatabase(root, 'fast_reopen_ns', { embeddingDim: 1024 })
    initialDb.close(false)

    const reopened = new Database(dbPath, { create: true, readwrite: true })
    const executedSql: string[] = []
    const runSql: string[] = []
    const origExec = reopened.exec.bind(reopened)
    const origRun = reopened.run.bind(reopened)
    reopened.exec = ((sql: string) => {
      executedSql.push(sql)
      return origExec(sql)
    }) as typeof reopened.exec
    reopened.run = ((sql: string, ...args: unknown[]) => {
      runSql.push(sql)
      return origRun(sql, ...(args as []))
    }) as typeof reopened.run

    try {
      initializeNamespaceSchema(reopened, 1024)
      expect(executedSql.some(s => s.includes('CREATE TABLE'))).toBe(false)
      expect(runSql).toEqual([])
    } finally {
      reopened.close(false)
    }
  })

  it('rejects NamespaceDbPool.getDb() after closeAll() for graceful shutdown safety', () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    pool.getDb('before_close')
    expect(pool.isClosed()).toBe(false)

    pool.closeAll()
    expect(pool.isClosed()).toBe(true)
    expect(pool.listOpenNamespaces()).toHaveLength(0)
    expect(() => pool.getDb('after_close')).toThrow(DatabasePoolClosedError)
    expect(() => pool.getDb('before_close')).toThrow(DatabasePoolClosedError)
    expect(pool.listOpenNamespaces()).toHaveLength(0)
  })

  it('adds the helpful-rating cursor and session notice index when reopening an existing database', () => {
    const root = makeTempDir()
    const namespace = 'helpful_notice_upgrade'
    const indexName = 'idx_pending_helpful_notices_session'
    const sessionId = 'existing-session'
    const { db: original } = openNamespaceDatabase(root, namespace)
    expect(original.query(`PRAGMA index_info(${indexName})`).all()).toHaveLength(5)
    original.exec(`DROP INDEX ${indexName}; CREATE INDEX idx_pending_helpful_notices_user ON pending_helpful_notices(user_id, delivered_at, created_at DESC); ALTER TABLE active_sessions DROP COLUMN helpful_rated_through`)
    original.run('INSERT INTO active_sessions (session_id) VALUES (?)', sessionId)
    original.run(
      `INSERT INTO pending_helpful_notices (user_id, session_id, provider, summary, created_at)
       VALUES ('legacy-user', ?, 'anthropic', 'Legacy unowned notice', ?)`,
      sessionId, Date.now()
    )
    original.close(false)

    for (let reopen = 0; reopen < 2; reopen++) {
      const { db } = openNamespaceDatabase(root, namespace)
      try {
        expect(db.query('SELECT helpful_rated_through FROM active_sessions WHERE session_id = ?')
          .get(sessionId)).toEqual({ helpful_rated_through: 0 })
        expect(db.query<{ name: string }, []>(`PRAGMA index_info(${indexName})`).all().map(row => row.name))
          .toEqual(['user_id', 'session_id', 'provider', 'delivered_at', 'created_at'])
        expect(db.query(`SELECT name FROM sqlite_master WHERE type = 'index' AND name = 'idx_pending_helpful_notices_user'`).get()).toBeNull()
        expect(db.query('SELECT delivered_at FROM pending_helpful_notices WHERE session_id = ?').get(sessionId))
          .toEqual({ delivered_at: -1 })
      } finally {
        db.close(false)
      }
    }
  })

  it('backfills acknowledged helpful notices per user when opening an old database', () => {
    const root = makeTempDir()
    const namespace = 'helpful_delivery_count_upgrade'
    const userId = 'legacy-user'
    const otherUserId = 'other-legacy-user'
    const pendingUserId = 'pending-user'
    const nowMs = DAY_MS
    const { db: original } = openNamespaceDatabase(root, namespace)
    try {
      original.exec('DROP TABLE helpful_notice_delivery_counts')
      const insert = original.query(
        `INSERT INTO pending_helpful_notices (user_id, session_id, provider, summary, created_at, delivered_at)
         VALUES (?, 'legacy-session', 'anthropic', 'Legacy notice', ?, ?)`
      )
      for (const [owner, deliveredAt] of [
        [userId, nowMs],
        [userId, nowMs + 1],
        [otherUserId, nowMs],
        [pendingUserId, null],
        [pendingUserId, -1],
        [pendingUserId, 0]
      ] as const) {
        insert.run(owner, nowMs, deliveredAt)
      }
    } finally {
      original.close(false)
    }

    for (let reopen = 0; reopen < 2; reopen++) {
      const { db } = openNamespaceDatabase(root, namespace)
      try {
        expect(getDeliveredHelpfulNoticeCount(db, userId)).toBe(2)
        expect(getDeliveredHelpfulNoticeCount(db, ` ${userId} `)).toBe(2)
        expect(getDeliveredHelpfulNoticeCount(db, otherUserId)).toBe(1)
        expect(getDeliveredHelpfulNoticeCount(db, pendingUserId)).toBe(0)
        expect(helpfulSummaryStyleForUser(db, pendingUserId)).toBe('onboarding')
        expect(helpfulSummaryStyleForUser(db, ` ${userId} `)).toBe('onboarding')
        for (const invalid of [undefined, null, '', '   ', 'anonymous', CONFLICTED_NOTICE_USER_ID]) {
          expect(getDeliveredHelpfulNoticeCount(db, invalid)).toBe(0)
          expect(helpfulSummaryStyleForUser(db, invalid)).toBe('terse')
        }
      } finally {
        db.close(false)
      }
    }
  })

  it('counts each helpful notice acknowledgment once and retains counts after pruning old notices', () => {
    const root = makeTempDir()
    const namespace = 'helpful_delivery_count_retention'
    const { db } = openNamespaceDatabase(root, namespace)
    const scope = { userId: 'owner', sessionId: 'session', provider: 'anthropic' } as const
    const nowMs = DAY_MS
    const helpfulIds = new Set(['helpful-memory'])
    const enqueue = (createdAt: number) => {
      enqueueHelpfulNotice(db, { ...scope, summary: 'Helpful notice', helpfulIds, nowMs: createdAt })
      return peekPendingHelpfulNotice(db, scope, createdAt)!.id
    }
    try {
      db.run('INSERT INTO active_sessions (session_id, provider, user_id) VALUES (?, ?, ?)',
        scope.sessionId, scope.provider, scope.userId)
      const firstId = enqueue(nowMs)
      const otherUserId = 'other-user'
      expect(getDeliveredHelpfulNoticeCount(db, scope.userId)).toBe(0)
      ackHelpfulNotice(db, otherUserId, firstId, nowMs)
      expect(getDeliveredHelpfulNoticeCount(db, otherUserId)).toBe(0)
      ackHelpfulNotice(db, scope.userId, firstId, nowMs)
      ackHelpfulNotice(db, scope.userId, firstId, nowMs + 1)
      const notice = db.query('SELECT delivered_at FROM pending_helpful_notices WHERE id = ?')
      expect(notice.get(firstId)).toEqual({ delivered_at: nowMs })
      expect(getDeliveredHelpfulNoticeCount(db, scope.userId)).toBe(1)

      const later = nowMs + 30 * DAY_MS + 1
      const secondId = enqueue(later)
      expect(notice.get(firstId)).toBeNull()
      ackHelpfulNotice(db, scope.userId, firstId, later)
      expect(getDeliveredHelpfulNoticeCount(db, scope.userId)).toBe(1)
      ackHelpfulNotice(db, scope.userId, secondId, later)
      expect(getDeliveredHelpfulNoticeCount(db, scope.userId)).toBe(2)
    } finally {
      db.close(false)
    }

    const { db: reopened } = openNamespaceDatabase(root, namespace)
    try {
      expect(getDeliveredHelpfulNoticeCount(reopened, scope.userId)).toBe(2)
    } finally {
      reopened.close(false)
    }
  })

  it('scopes notice lookup and superseding by user, session, and provider with a 24-hour TTL', () => {
    const { db } = openNamespaceDatabase(makeTempDir(), 'helpful_notice_scope')
    try {
      const key = { userId: 'owner-a', sessionId: 'session-one', provider: 'anthropic' } as const
      const otherUser = { ...key, userId: 'owner-b' }
      const otherSession = { ...key, sessionId: 'session-two' }
      const otherProvider = { ...key, provider: 'openai' } as const
      const unowned = { userId: 'owner-a', sessionId: 'session-unowned', provider: 'anthropic' } as const
      const nowMs = 2 * DAY_MS
      const helpfulIds = new Set(['helpful-memory'])
      type NoticeScope = Parameters<typeof peekPendingHelpfulNotice>[1]
      const seedOwner = (scope: NoticeScope) =>
        db.run('INSERT INTO active_sessions (session_id, provider, user_id) VALUES (?, ?, ?)',
          scope.sessionId, scope.provider, scope.userId)
      const enqueue = (scope: NoticeScope, summary: string) =>
        enqueueHelpfulNotice(db, { ...scope, summary, helpfulIds, nowMs })
      const peek = (scope: NoticeScope) => peekPendingHelpfulNotice(db, scope, nowMs)

      seedOwner(key)
      seedOwner(otherSession)
      seedOwner(otherProvider)
      db.run('INSERT INTO active_sessions (session_id, provider, user_id) VALUES (?, ?, NULL)',
        unowned.sessionId, unowned.provider)

      enqueue(key, 'old')
      const oldId = peek(key)!.id
      expect(peek(otherUser)).toBeNull()
      expect(peek(otherSession)).toBeNull()
      expect(peek(otherProvider)).toBeNull()
      enqueue(otherUser, 'wrong owner')
      enqueue(unowned, 'null owner')
      enqueue(otherSession, 'other session')
      enqueue(otherProvider, 'other provider')
      enqueue(key, 'replacement')

      expect(peek(key)?.summary).toBe('replacement')
      expect(db.query('SELECT delivered_at FROM pending_helpful_notices WHERE id = ?').get(oldId))
        .toEqual({ delivered_at: -1 })
      expect(peek(otherUser)).toBeNull()
      expect(peek(unowned)).toBeNull()
      expect(peek(otherSession)?.summary).toBe('other session')
      expect(peek(otherProvider)?.summary).toBe('other provider')
      expect(peekPendingHelpfulNotice(db, key, nowMs + DAY_MS)?.summary).toBe('replacement')
      expect(peekPendingHelpfulNotice(db, key, nowMs + DAY_MS + 1)).toBeNull()

      retireSessionHelpfulNotices(db, key.sessionId, key.provider)
      expect(peek(key)).toBeNull()
      expect(peek(otherUser)).toBeNull()
      expect(peek(otherSession)?.summary).toBe('other session')
      expect(peek(otherProvider)?.summary).toBe('other provider')
    } finally {
      db.close(false)
    }
  })

  it('fails fast with SchemaVersionMismatchError when an existing DB has an unsupported schema_version instead of silently restamping', () => {
    const root = makeTempDir()
    const { db, dbPath } = openNamespaceDatabase(root, 'old_schema_ns')
    db.run(`UPDATE schema_meta SET value = '2' WHERE key = 'schema_version'`)
    db.close(false)

    expect(() => openNamespaceDatabase(root, 'old_schema_ns')).toThrow(SchemaVersionMismatchError)

    const pool = new NamespaceDbPool({ dataDir: root })
    try {
      expect(() => pool.getDb('old_schema_ns')).toThrow(SchemaVersionMismatchError)
    } finally {
      pool.closeAll()
    }

    // Verify schema_version was NOT silently overwritten to SCHEMA_VERSION
    const checkDb = new Database(dbPath, { readonly: true })
    try {
      const row = checkDb
        .query<{ value: string }, []>(`SELECT value FROM schema_meta WHERE key = 'schema_version'`)
        .get()
      expect(row?.value).toBe('2')
      expect(SCHEMA_VERSION).not.toBe('2')
    } finally {
      checkDb.close(false)
    }

    // Newer/unknown version also fails fast
    const futureDb = new Database(dbPath, { readwrite: true })
    try {
      futureDb.run(`UPDATE schema_meta SET value = '99' WHERE key = 'schema_version'`)
    } finally {
      futureDb.close(false)
    }
    expect(() => openNamespaceDatabase(root, 'old_schema_ns')).toThrow(SchemaVersionMismatchError)
  })

  it('NamespaceApiKeyRegistry isolates (namespace, userId) keys, tracks recency, and falls back to defaultKey at call time only', () => {
    const registry = new NamespaceApiKeyRegistry()

    expect(registry.hasUserKey('personal')).toBe(false)
    expect(registry.resolveForNamespace('personal', 'sk-default')).toBe('sk-default')
    expect(registry.resolveForNamespace('personal')).toBeUndefined()

    // Shared namespace: claude-code sets a key, keyless codex clears its own userId -> claude-code key survives!
    registry.setUserKey('personal', 'claude-code', 'sk-cc-1')
    registry.clearUserKey('personal', 'codex')
    expect(registry.hasUserKey('personal')).toBe(true)
    expect(registry.resolveForNamespace('personal', 'sk-default')).toBe('sk-cc-1')

    // Most recently updated user key wins
    registry.setUserKey('personal', 'codex', 'sk-codex-1')
    expect(registry.resolveForNamespace('personal', 'sk-default')).toBe('sk-codex-1')
    registry.setUserKey('personal', 'claude-code', 'sk-cc-2')
    expect(registry.resolveForNamespace('personal', 'sk-default')).toBe('sk-cc-2')

    // Clearing claude-code falls back to codex's remaining key
    registry.clearUserKey('personal', 'claude-code')
    expect(registry.hasUserKey('personal')).toBe(true)
    expect(registry.resolveForNamespace('personal', 'sk-default')).toBe('sk-codex-1')

    // Clearing last user falls back to call-time defaultKey (never cached)
    registry.clearUserKey('personal', 'codex')
    expect(registry.hasUserKey('personal')).toBe(false)
    expect(registry.resolveForNamespace('personal', 'sk-default-a')).toBe('sk-default-a')
    expect(registry.resolveForNamespace('personal', 'sk-default-b')).toBe('sk-default-b')
    expect(registry.resolveForNamespace('personal')).toBeUndefined()

    // clearNamespace isolates across namespaces
    registry.setUserKey('ns_a', 'u1', 'sk-a')
    registry.setUserKey('ns_b', 'u1', 'sk-b')
    registry.clearNamespace('ns_a')
    expect(registry.hasUserKey('ns_a')).toBe(false)
    expect(registry.resolveForNamespace('ns_b')).toBe('sk-b')
  })

  it('migrates schema v3 -> v4 in-place transactionally, backfills session_history/verdicts/extraction_runs, preserves active_sessions columns, and hits zero-DDL fast path on reopen', () => {
    const root = makeTempDir()
    const dbPath = resolveNamespaceDbPath(root, 'mig_v3_to_v4')
    const v3Db = new Database(dbPath, { create: true, readwrite: true })

    try {
      // Create an authentic v3 schema (without the 4 v4 tables and without extraction_runs.{provider, project})
      v3Db.exec(`
        PRAGMA journal_mode = WAL;
        CREATE TABLE memories (
          seq INTEGER PRIMARY KEY AUTOINCREMENT,
          id TEXT NOT NULL UNIQUE,
          type TEXT NOT NULL,
          content_json TEXT NOT NULL,
          exact_text TEXT NOT NULL,
          search_text TEXT NOT NULL,
          project TEXT NOT NULL DEFAULT '',
          scope TEXT NOT NULL DEFAULT 'project',
          timestamp INTEGER NOT NULL DEFAULT 0,
          source_session_id TEXT,
          deprecated INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE session_injections (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          session_id TEXT NOT NULL,
          provider TEXT NOT NULL,
          anchor_key TEXT NOT NULL,
          anchor_kind TEXT NOT NULL DEFAULT 'prompt',
          occurrence_idx INTEGER NOT NULL DEFAULT 0,
          injected_text TEXT NOT NULL,
          memory_ids_json TEXT NOT NULL DEFAULT '[]',
          compaction_epoch INTEGER NOT NULL DEFAULT 0,
          previous_response_id TEXT,
          created_at INTEGER NOT NULL,
          UNIQUE(session_id, provider, compaction_epoch, anchor_key, occurrence_idx)
        );
        CREATE TABLE active_sessions (
          session_id TEXT NOT NULL,
          provider TEXT NOT NULL DEFAULT 'anthropic',
          project TEXT,
          cwd TEXT,
          created_at INTEGER NOT NULL DEFAULT 0,
          last_seen_at INTEGER NOT NULL DEFAULT 0,
          last_progress_bytes INTEGER NOT NULL DEFAULT 0,
          last_extracted_event_idx INTEGER NOT NULL DEFAULT 0,
          extracted_high_water INTEGER NOT NULL DEFAULT 0,
          last_ingested_msg_count INTEGER NOT NULL DEFAULT 0,
          last_ingested_tail_hash TEXT NOT NULL DEFAULT '',
          events_json TEXT NOT NULL DEFAULT '[]',
          compaction_epoch INTEGER NOT NULL DEFAULT 0,
          retrieval_state_version INTEGER NOT NULL DEFAULT 0,
          recently_injected_ids_json TEXT NOT NULL DEFAULT '[]',
          previous_prompt_embedding BLOB,
          last_prompt_at TEXT,
          injected_memories_json TEXT NOT NULL DEFAULT '[]',
          rated_memory_ids_json TEXT NOT NULL DEFAULT '[]',
          counted_memory_count INTEGER NOT NULL DEFAULT 0,
          rated_memory_count INTEGER NOT NULL DEFAULT 0,
          next_retry_at INTEGER,
          retry_count INTEGER NOT NULL DEFAULT 0,
          first_failure_at INTEGER,
          pruned_at INTEGER,
          PRIMARY KEY (session_id, provider)
        );
        CREATE TABLE extraction_runs (
          run_id TEXT PRIMARY KEY,
          session_id TEXT NOT NULL,
          timestamp INTEGER NOT NULL,
          record_count INTEGER NOT NULL DEFAULT 0,
          duration_ms INTEGER NOT NULL DEFAULT 0,
          payload_json TEXT NOT NULL
        );
        CREATE TABLE retrieval_telemetry (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          timestamp INTEGER NOT NULL,
          session_id TEXT,
          project TEXT,
          pipeline TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'ok',
          injected_count INTEGER NOT NULL DEFAULT 0,
          total_ms INTEGER NOT NULL DEFAULT 0,
          payload_json TEXT NOT NULL
        );
        CREATE TABLE token_usage_events (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          timestamp INTEGER NOT NULL,
          source TEXT NOT NULL,
          model TEXT NOT NULL,
          session_id TEXT,
          run_id TEXT,
          input_tokens INTEGER NOT NULL,
          output_tokens INTEGER NOT NULL,
          cache_creation_input_tokens INTEGER NOT NULL,
          cache_read_input_tokens INTEGER NOT NULL
        );
        CREATE TABLE schema_meta (
          key TEXT PRIMARY KEY,
          value TEXT NOT NULL
        );
      `)
      v3Db.run(`INSERT INTO schema_meta(key, value) VALUES ('schema_version', '3')`)
      v3Db.run(`INSERT INTO schema_meta(key, value) VALUES ('embedding_dim', '1024')`)

      // Seed memories
      v3Db.run(
        `INSERT INTO memories (id, type, content_json, exact_text, search_text, project, timestamp, source_session_id)
         VALUES ('m-1', 'discovery', '{}', 'WAL busy timeout before WAL mode', 'wal busy timeout', 'claude-memory', 1000, 'sess-active')`
      )
      v3Db.run(
        `INSERT INTO memories (id, type, content_json, exact_text, search_text, project, timestamp, source_session_id)
         VALUES ('m-2', 'error', '{}', 'Fix SQLITE_BUSY on reopen', 'sqlite busy', 'ai-proxy', 1500, 'sess-ext-only')`
      )

      // Seed active session (anthropic) with events + injected memory + compaction_epoch = 2
      v3Db.run(
        `INSERT INTO active_sessions (
          session_id, provider, project, cwd, created_at, last_seen_at,
          compaction_epoch, events_json, injected_memories_json
        ) VALUES (?, 'anthropic', 'claude-memory', '/repo/cm', 1000, 5000, 2, ?, ?)`,
        'sess-active',
        JSON.stringify([
          { type: 'user', text: 'First active prompt   with spaces' },
          { type: 'assistant', text: 'Sure!' },
          { type: 'user', text: 'Second turn' }
        ]),
        JSON.stringify([
          {
            id: 'm-1',
            type: 'discovery',
            snippet: 'WAL busy timeout',
            injectedAt: 1200,
            similarity: 0.84,
            score: 0.89,
            keywordMatch: true
          }
        ])
      )

      // Seed session_injections (openai session already aged out of active_sessions)
      v3Db.run(
        `INSERT INTO session_injections (
          session_id, provider, anchor_key, anchor_kind, occurrence_idx,
          injected_text, memory_ids_json, compaction_epoch, created_at
        ) VALUES ('sess-inj-only', 'openai', 'p1', 'prompt', 0, 'ctx', '["m-1"]', 0, 2000)`
      )
      v3Db.run(
        `INSERT INTO session_injections (
          session_id, provider, anchor_key, anchor_kind, occurrence_idx,
          injected_text, memory_ids_json, compaction_epoch, created_at
        ) VALUES ('sess-inj-only', 'openai', 'f1', 'failure', 0, 'ctx2', '["m-2"]', 1, 3000)`
      )

      // Seed extraction_runs (one for sess-active, one for sess-ext-only with project from memories)
      v3Db.run(
        `INSERT INTO extraction_runs (run_id, session_id, timestamp, record_count, duration_ms, payload_json)
         VALUES ('run-1', 'sess-active', 4500, 2, 1200, ?)`,
        JSON.stringify({
          runId: 'run-1',
          sessionId: 'sess-active',
          timestamp: 4500,
          recordCount: 2,
          extractedRecordIds: ['m-1'],
          updatedRecordIds: ['m-2'],
          skippedRecordCount: 1,
          tokenUsage: {
            inputTokens: 1000,
            outputTokens: 250,
            cacheCreationInputTokens: 400,
            cacheReadInputTokens: 500
          },
          firstPrompt: 'Fallback prompt'
        })
      )
      v3Db.run(
        `INSERT INTO extraction_runs (run_id, session_id, timestamp, record_count, duration_ms, payload_json)
         VALUES ('run-2', 'sess-ext-only', 6000, 1, 800, ?)`,
        JSON.stringify({
          runId: 'run-2',
          sessionId: 'sess-ext-only',
          timestamp: 6000,
          recordCount: 1,
          extractedRecordIds: ['m-2'],
          firstPrompt: 'Extracted only session'
        })
      )
    } finally {
      v3Db.close(false)
    }

    // Mismatched embedding_dim fails fast without migrating v3 -> v4
    expect(() =>
      openNamespaceDatabase(root, 'mig_v3_to_v4', { embeddingDim: 512 })
    ).toThrow(EmbeddingDimensionMismatchError)
    const checkUnchanged = new Database(dbPath, { readonly: true })
    expect(
      checkUnchanged.query<{ value: string }, []>(`SELECT value FROM schema_meta WHERE key = 'schema_version'`).get()?.value
    ).toBe('3')
    checkUnchanged.close(false)

    // Matching embedding_dim performs all pending migrations and backfills.
    const { db } = openNamespaceDatabase(root, 'mig_v3_to_v4', { embeddingDim: 1024 })
    try {
      const ver = db
        .query<{ value: string }, []>(`SELECT value FROM schema_meta WHERE key = 'schema_version'`)
        .get()?.value
      expect(ver).toBe(SCHEMA_VERSION)

      // active_sessions untouched (no legacy columns)
      const activeCols = db.query<{ name: string }, []>('PRAGMA table_info(active_sessions)').all().map(c => c.name)
      for (const deadCol of ['prompts_json', 'prompt_count', 'injection_count', 'last_status']) {
        expect(activeCols).not.toContain(deadCol)
      }

      // P1-5 & P1-2a: extraction_runs gained provider/project/denorm columns;
      // provider is stamped ONLY when an existing session is known (NULL for orphaned sess-ext-only)
      const extRuns = db
        .query<{
          run_id: string
          provider: string | null
          project: string | null
          status: string | null
          created_count: number
          updated_count: number
          skipped_count: number
          total_tokens: number
        }, []>(
          `SELECT run_id, provider, project, status, created_count, updated_count, skipped_count, total_tokens
           FROM extraction_runs ORDER BY run_id ASC`
        )
        .all()
      expect(extRuns).toEqual([
        {
          run_id: 'run-1',
          provider: 'anthropic',
          project: 'claude-memory',
          status: 'completed',
          created_count: 1,
          updated_count: 1,
          skipped_count: 1,
          total_tokens: 1250
        },
        {
          run_id: 'run-2',
          provider: null,
          project: 'ai-proxy',
          status: 'completed',
          created_count: 1,
          updated_count: 0,
          skipped_count: 0,
          total_tokens: 0
        }
      ])

      // session_history backfilled from active_sessions & session_injections (NO phantom row for orphaned extraction run!)
      const activeHist = db
        .query<Record<string, unknown>, []>(
          `SELECT * FROM session_history WHERE session_id = 'sess-active' AND provider = 'anthropic'`
        )
        .get()
      expect(activeHist?.project).toBe('claude-memory')
      expect(activeHist?.cwd).toBe('/repo/cm')
      expect(activeHist?.first_prompt).toBe('First active prompt with spaces')
      expect(activeHist?.turn_count).toBe(2)
      expect(activeHist?.unique_injected_count).toBe(1)
      expect(activeHist?.compaction_count).toBe(2)
      expect(activeHist?.extraction_run_count).toBe(1)
      expect(activeHist?.extracted_count).toBe(2)
      expect(activeHist?.last_extracted_at).toBe(4500)

      const injHist = db
        .query<Record<string, unknown>, []>(
          `SELECT * FROM session_history WHERE session_id = 'sess-inj-only' AND provider = 'openai'`
        )
        .get()
      expect(injHist?.injection_event_count).toBe(2)
      expect(injHist?.prompt_injection_count).toBe(1)
      expect(injHist?.failure_injection_count).toBe(1)
      expect(injHist?.unique_injected_count).toBe(2)
      expect(injHist?.compaction_count).toBe(1)

      const extOnlyHist = db
        .query<Record<string, unknown>, []>(
          `SELECT * FROM session_history WHERE session_id = 'sess-ext-only'`
        )
        .get()
      expect(extOnlyHist).toBeNull()

      // session_memory_verdicts backfilled with scores from active_sessions and metadata from memories
      const verdicts = db
        .query<{ session_id: string; provider: string; memory_id: string; similarity: number | null; keyword_match: number }, []>(
          `SELECT session_id, provider, memory_id, similarity, keyword_match
           FROM session_memory_verdicts
           ORDER BY session_id ASC, memory_id ASC`
        )
        .all()
      expect(verdicts).toEqual([
        { session_id: 'sess-active', provider: 'anthropic', memory_id: 'm-1', similarity: 0.84, keyword_match: 1 },
        { session_id: 'sess-inj-only', provider: 'openai', memory_id: 'm-1', similarity: null, keyword_match: 0 },
        { session_id: 'sess-inj-only', provider: 'openai', memory_id: 'm-2', similarity: null, keyword_match: 1 }
      ])
    } finally {
      db.close(false)
    }

    // Reopening the migrated v4 DB hits fast path with ZERO DDL & ZERO writes
    const reopened = new Database(dbPath, { create: true, readwrite: true })
    const execSql: string[] = []
    const runSql: string[] = []
    const origExec = reopened.exec.bind(reopened)
    const origRun = reopened.run.bind(reopened)
    reopened.exec = ((sql: string) => {
      execSql.push(sql)
      return origExec(sql)
    }) as typeof reopened.exec
    reopened.run = ((sql: string, ...args: unknown[]) => {
      runSql.push(sql)
      return origRun(sql, ...(args as []))
    }) as typeof reopened.run
    try {
      initializeNamespaceSchema(reopened, 1024)
      expect(execSql.some(s => s.includes('CREATE TABLE') || s.includes('ALTER TABLE'))).toBe(false)
      expect(runSql).toEqual([])
    } finally {
      reopened.close(false)
    }
  })

  it('v3 -> v4 backfill skips already-rated memory IDs, strips injected tags from first_prompt, and stamps openai provider accurately', () => {
    const root = makeTempDir()
    const dbPath = resolveNamespaceDbPath(root, 'mig_v4_p1_5')
    const v3Db = new Database(dbPath, { create: true, readwrite: true })

    try {
      v3Db.exec(`
        PRAGMA journal_mode = WAL;
        CREATE TABLE memories (
          seq INTEGER PRIMARY KEY AUTOINCREMENT,
          id TEXT NOT NULL UNIQUE,
          type TEXT NOT NULL,
          content_json TEXT NOT NULL,
          exact_text TEXT NOT NULL,
          search_text TEXT NOT NULL,
          project TEXT NOT NULL DEFAULT '',
          scope TEXT NOT NULL DEFAULT 'project',
          timestamp INTEGER NOT NULL DEFAULT 0,
          source_session_id TEXT,
          deprecated INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE session_injections (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          session_id TEXT NOT NULL,
          provider TEXT NOT NULL,
          anchor_key TEXT NOT NULL,
          anchor_kind TEXT NOT NULL DEFAULT 'prompt',
          occurrence_idx INTEGER NOT NULL DEFAULT 0,
          injected_text TEXT NOT NULL,
          memory_ids_json TEXT NOT NULL DEFAULT '[]',
          compaction_epoch INTEGER NOT NULL DEFAULT 0,
          previous_response_id TEXT,
          created_at INTEGER NOT NULL,
          UNIQUE(session_id, provider, compaction_epoch, anchor_key, occurrence_idx)
        );
        CREATE TABLE active_sessions (
          session_id TEXT NOT NULL,
          provider TEXT NOT NULL DEFAULT 'anthropic',
          project TEXT,
          cwd TEXT,
          created_at INTEGER NOT NULL DEFAULT 0,
          last_seen_at INTEGER NOT NULL DEFAULT 0,
          compaction_epoch INTEGER NOT NULL DEFAULT 0,
          events_json TEXT NOT NULL DEFAULT '[]',
          injected_memories_json TEXT NOT NULL DEFAULT '[]',
          rated_memory_ids_json TEXT NOT NULL DEFAULT '[]',
          PRIMARY KEY (session_id, provider)
        );
        CREATE TABLE extraction_runs (
          run_id TEXT PRIMARY KEY,
          session_id TEXT NOT NULL,
          timestamp INTEGER NOT NULL,
          record_count INTEGER NOT NULL DEFAULT 0,
          duration_ms INTEGER NOT NULL DEFAULT 0,
          payload_json TEXT NOT NULL
        );
        CREATE TABLE retrieval_telemetry (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          timestamp INTEGER NOT NULL,
          session_id TEXT,
          project TEXT,
          pipeline TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'ok',
          injected_count INTEGER NOT NULL DEFAULT 0,
          total_ms INTEGER NOT NULL DEFAULT 0,
          payload_json TEXT NOT NULL
        );
        CREATE TABLE token_usage_events (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          timestamp INTEGER NOT NULL,
          source TEXT NOT NULL,
          model TEXT NOT NULL,
          session_id TEXT,
          run_id TEXT,
          input_tokens INTEGER NOT NULL,
          output_tokens INTEGER NOT NULL,
          cache_creation_input_tokens INTEGER NOT NULL,
          cache_read_input_tokens INTEGER NOT NULL
        );
        CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
      `)
      v3Db.run(`INSERT INTO schema_meta(key, value) VALUES ('schema_version', '3')`)
      v3Db.run(`INSERT INTO schema_meta(key, value) VALUES ('embedding_dim', '1024')`)

      v3Db.run(
        `INSERT INTO active_sessions (
          session_id, provider, project, created_at, last_seen_at,
          events_json, injected_memories_json, rated_memory_ids_json
        ) VALUES ('sess-rated', 'openai', 'repo-cx', 1000, 2000, ?, ?, ?)`,
        JSON.stringify([
          { type: 'user', text: '<prior-knowledge>injected block</prior-knowledge>  <system-reminder>sys</system-reminder> Real Codex question' }
        ]),
        JSON.stringify([
          { id: 'mem-already-rated', type: 'discovery', snippet: 'already rated', injectedAt: 1100 },
          { id: 'mem-unrated', type: 'command', snippet: 'still unrated', injectedAt: 1200 }
        ]),
        JSON.stringify(['mem-already-rated'])
      )

      // Also reference mem-already-rated in session_injections -> MUST STILL be skipped!
      v3Db.run(
        `INSERT INTO session_injections (
          session_id, provider, anchor_key, anchor_kind, occurrence_idx,
          injected_text, memory_ids_json, compaction_epoch, created_at
        ) VALUES ('sess-rated', 'openai', 'a1', 'prompt', 0, 'ctx', '["mem-already-rated","mem-unrated"]', 0, 1100)`
      )

      // Known openai extraction run + orphaned unknown-provider run
      v3Db.run(
        `INSERT INTO extraction_runs (run_id, session_id, timestamp, record_count, duration_ms, payload_json)
         VALUES ('run-cx', 'sess-rated', 2100, 0, 200, ?)`,
        JSON.stringify({ runId: 'run-cx', sessionId: 'sess-rated', timestamp: 2100, recordCount: 0, skipReason: 'no_records' })
      )
      v3Db.run(
        `INSERT INTO extraction_runs (run_id, session_id, timestamp, record_count, duration_ms, payload_json)
         VALUES ('run-orphan', 'sess-gone', 2200, 0, 150, ?)`,
        JSON.stringify({
          runId: 'run-orphan',
          sessionId: 'sess-gone',
          timestamp: 2200,
          recordCount: 0,
          error: { kind: 'api_error', status: 429, message: 'rate limited' }
        })
      )
    } finally {
      v3Db.close(false)
    }

    const { db } = openNamespaceDatabase(root, 'mig_v4_p1_5', { embeddingDim: 1024 })
    try {
      // Only mem-unrated should be in session_memory_verdicts (mem-already-rated skipped across both sources!)
      const verdicts = db
        .query<{ memory_id: string }, []>(`SELECT memory_id FROM session_memory_verdicts ORDER BY memory_id ASC`)
        .all()
      expect(verdicts).toEqual([{ memory_id: 'mem-unrated' }])

      // first_prompt sanitized via sanitizePreviewText
      const hist = db
        .query<{ first_prompt: string | null; unique_injected_count: number }, []>(
          `SELECT first_prompt, unique_injected_count FROM session_history WHERE session_id = 'sess-rated' AND provider = 'openai'`
        )
        .get()
      expect(hist).toEqual({ first_prompt: 'Real Codex question', unique_injected_count: 1 })

      // Known openai session gets provider='openai', orphaned run keeps provider=NULL & no phantom history row
      const runs = db
        .query<{ run_id: string; provider: string | null; status: string | null }, []>(
          `SELECT run_id, provider, status FROM extraction_runs ORDER BY run_id ASC`
        )
        .all()
      expect(runs).toEqual([
        { run_id: 'run-cx', provider: 'openai', status: 'skipped' },
        { run_id: 'run-orphan', provider: null, status: 'failed' }
      ])
      expect(
        db.query<{ cnt: number }, []>(`SELECT COUNT(*) AS cnt FROM session_history WHERE session_id = 'sess-gone'`).get()?.cnt
      ).toBe(0)
    } finally {
      db.close(false)
    }
  })

  it('ensures extraction_runs v4 columns even when existing pre-v4 tables lack a schema_version row', () => {
    const root = makeTempDir()
    const dbPath = resolveNamespaceDbPath(root, 'mig_missing_ver')
    const rawDb = new Database(dbPath, { create: true, readwrite: true })
    try {
      rawDb.exec(`
        CREATE TABLE extraction_runs (
          run_id TEXT PRIMARY KEY,
          session_id TEXT NOT NULL,
          timestamp INTEGER NOT NULL,
          record_count INTEGER NOT NULL DEFAULT 0,
          duration_ms INTEGER NOT NULL DEFAULT 0,
          payload_json TEXT NOT NULL
        );
        CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
      `)
    } finally {
      rawDb.close(false)
    }

    const { db } = openNamespaceDatabase(root, 'mig_missing_ver', { embeddingDim: 1024 })
    try {
      const cols = new Set(
        db.query<{ name: string }, []>('PRAGMA table_info(extraction_runs)').all().map(c => c.name)
      )
      for (const required of ['provider', 'project', 'status', 'created_count', 'updated_count', 'skipped_count', 'total_tokens']) {
        expect(cols.has(required)).toBe(true)
      }
      expect(
        db.query<{ value: string }, []>(`SELECT value FROM schema_meta WHERE key = 'schema_version'`).get()?.value
      ).toBe(SCHEMA_VERSION)
    } finally {
      db.close(false)
    }
  })

  it('backfills clean first_prompt during v3->v4 migration by skipping pure Codex AGENTS.md/<INSTRUCTIONS> turns', () => {
    const root = makeTempDir()
    const dbPath = resolveNamespaceDbPath(root, 'mig_codex_prompt')
    const v3Db = new Database(dbPath, { create: true, readwrite: true })
    try {
      v3Db.exec(`
        CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE memories (
          id TEXT PRIMARY KEY,
          type TEXT NOT NULL,
          content_json TEXT NOT NULL,
          exact_text TEXT NOT NULL,
          search_text TEXT NOT NULL,
          project TEXT NOT NULL DEFAULT '',
          scope TEXT NOT NULL DEFAULT 'project',
          timestamp INTEGER NOT NULL DEFAULT 0,
          source_session_id TEXT
        );
        CREATE TABLE active_sessions (
          session_id TEXT NOT NULL,
          provider TEXT NOT NULL DEFAULT 'anthropic',
          project TEXT,
          cwd TEXT,
          created_at INTEGER NOT NULL,
          last_seen_at INTEGER NOT NULL,
          compaction_epoch INTEGER NOT NULL DEFAULT 0,
          events_json TEXT NOT NULL DEFAULT '[]',
          injected_memories_json TEXT NOT NULL DEFAULT '[]',
          rated_memory_ids_json TEXT NOT NULL DEFAULT '[]',
          pruned_at INTEGER,
          PRIMARY KEY (session_id, provider)
        );
        CREATE TABLE session_injections (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          session_id TEXT NOT NULL,
          provider TEXT NOT NULL,
          anchor_key TEXT NOT NULL,
          anchor_kind TEXT NOT NULL,
          occurrence_idx INTEGER NOT NULL DEFAULT 0,
          injected_text TEXT NOT NULL,
          memory_ids_json TEXT NOT NULL DEFAULT '[]',
          compaction_epoch INTEGER NOT NULL DEFAULT 0,
          created_at INTEGER NOT NULL
        );
        CREATE TABLE extraction_runs (
          run_id TEXT PRIMARY KEY,
          session_id TEXT NOT NULL,
          timestamp INTEGER NOT NULL,
          record_count INTEGER NOT NULL DEFAULT 0,
          duration_ms INTEGER NOT NULL DEFAULT 0,
          payload_json TEXT NOT NULL
        );
        CREATE TABLE retrieval_telemetry (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          timestamp INTEGER NOT NULL,
          session_id TEXT,
          project TEXT,
          pipeline TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'ok',
          injected_count INTEGER NOT NULL DEFAULT 0,
          total_ms INTEGER NOT NULL DEFAULT 0,
          payload_json TEXT NOT NULL
        );
        CREATE TABLE token_usage_events (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          timestamp INTEGER NOT NULL,
          source TEXT NOT NULL,
          model TEXT NOT NULL,
          session_id TEXT,
          run_id TEXT,
          input_tokens INTEGER NOT NULL,
          output_tokens INTEGER NOT NULL,
          cache_creation_input_tokens INTEGER NOT NULL,
          cache_read_input_tokens INTEGER NOT NULL
        );
      `)
      v3Db.run(`INSERT INTO schema_meta(key, value) VALUES ('schema_version', '3')`)
      v3Db.run(`INSERT INTO schema_meta(key, value) VALUES ('embedding_dim', '1024')`)
      v3Db.run(
        `INSERT INTO active_sessions (
          session_id, provider, project, cwd, created_at, last_seen_at, events_json
        ) VALUES ('sess-codex-mig', 'openai', 'repo:codex', '/repo/codex', 1000, 2000, ?)`,
        JSON.stringify([
          {
            type: 'user',
            text: '# AGENTS.md instructions for /repo/codex\n\n<INSTRUCTIONS>\nSkills list...\n</INSTRUCTIONS>'
          },
          {
            type: 'user',
            text: '<environment_context><cwd>/repo/codex</cwd></environment_context>\nFix the SQLite busy timeout'
          }
        ])
      )
    } finally {
      v3Db.close(false)
    }

    const { db } = openNamespaceDatabase(root, 'mig_codex_prompt', { embeddingDim: 1024 })
    try {
      const row = db
        .query<{ first_prompt: string | null }, []>(
          `SELECT first_prompt FROM session_history WHERE session_id = 'sess-codex-mig' AND provider = 'openai'`
        )
        .get()
      expect(row?.first_prompt).toBe('Fix the SQLite busy timeout')
    } finally {
      db.close(false)
    }
  })

  it('cleans v4 prompt previews while migrating to the current schema', () => {
    const root = makeTempDir()
    const ns = 'mig_v4_to_v5'
    // Bootstrap a schema DB, then downgrade schema_version to '4' and inject legacy polluted rows
    const { db: seedDb, dbPath } = openNamespaceDatabase(root, ns, { embeddingDim: 1024 })
    try {
      seedDb.run(`UPDATE schema_meta SET value = '4' WHERE key = 'schema_version'`)

      // 1. Pure boilerplate (no active_sessions) -> must become NULL so subsequent turns can fill it and ?q= won't match
      seedDb.run(
        `INSERT INTO session_history (session_id, provider, project, first_prompt, created_at, last_activity_at)
         VALUES ('sess-pure-v4', 'openai', 'repo:app', ?, 1000, 1000)`,
        '# AGENTS.md instructions for /repo/app <INSTRUCTIONS> ## Skills secret boilerplate'
      )
      // 2. Mixed boilerplate + human text -> must be cleaned in place
      seedDb.run(
        `INSERT INTO session_history (session_id, provider, project, first_prompt, created_at, last_activity_at)
         VALUES ('sess-mixed-v4', 'openai', 'repo:app', ?, 2000, 2000)`,
        '<user_instructions>internal</user_instructions> Fix sidebar layout overflow'
      )
      // 3. Polluted session still present in active_sessions with real turn 2 -> must recover turn 2
      seedDb.run(
        `INSERT INTO session_history (session_id, provider, project, first_prompt, created_at, last_activity_at)
         VALUES ('sess-recover-v4', 'openai', 'repo:app', ?, 3000, 3000)`,
        '# AGENTS.md instructions for /repo/app <INSTRUCTIONS> truncated'
      )
      seedDb.run(
        `INSERT INTO active_sessions (session_id, provider, project, created_at, last_seen_at, events_json)
         VALUES ('sess-recover-v4', 'openai', 'repo:app', 3000, 3500, ?)`,
        JSON.stringify([
          { type: 'user', text: '# AGENTS.md instructions for /repo/app\n<INSTRUCTIONS>rules</INSTRUCTIONS>' },
          { type: 'user', text: 'Investigate Wayland capture latency' }
        ])
      )
      // 4. Polluted extraction_runs payload_json firstPrompt + session_injection_events trigger_preview
      seedDb.run(
        `INSERT INTO extraction_runs (run_id, session_id, timestamp, record_count, duration_ms, payload_json, status)
         VALUES ('run-v4-pure', 'sess-pure-v4', 1500, 0, 100, ?, 'skipped')`,
        JSON.stringify({
          runId: 'run-v4-pure',
          sessionId: 'sess-pure-v4',
          timestamp: 1500,
          recordCount: 0,
          extractedRecordIds: [],
          duration: 100,
          firstPrompt: '# AGENTS.md instructions for /repo/app\n<INSTRUCTIONS>rules</INSTRUCTIONS>'
        })
      )
      seedDb.run(
        `INSERT INTO extraction_runs (run_id, session_id, timestamp, record_count, duration_ms, payload_json, status)
         VALUES ('run-v4-mixed', 'sess-mixed-v4', 2500, 0, 100, ?, 'skipped')`,
        JSON.stringify({
          runId: 'run-v4-mixed',
          sessionId: 'sess-mixed-v4',
          timestamp: 2500,
          recordCount: 0,
          extractedRecordIds: [],
          duration: 100,
          firstPrompt: '<collaboration_mode>default</collaboration_mode>\nClean extraction prompt'
        })
      )
      seedDb.run(
        `INSERT INTO session_injection_events (
          session_id, provider, compaction_epoch, kind, status, pipeline, trigger_preview, created_at
        ) VALUES ('sess-pure-v4', 'openai', 0, 'prompt', 'no_matches', 'legacy', ?, 1100)`,
        '# AGENTS.md instructions for /repo/app <INSTRUCTIONS> leaked trigger'
      )
    } finally {
      seedDb.close(false)
    }

    const { db } = openNamespaceDatabase(root, ns, { embeddingDim: 1024 })
    try {
      expect(
        db.query<{ value: string }, []>(`SELECT value FROM schema_meta WHERE key = 'schema_version'`).get()?.value
      ).toBe(SCHEMA_VERSION)

      const rows = db
        .query<{ session_id: string; first_prompt: string | null }, []>(
          `SELECT session_id, first_prompt FROM session_history ORDER BY session_id ASC`
        )
        .all()
      expect(rows).toEqual([
        { session_id: 'sess-mixed-v4', first_prompt: 'Fix sidebar layout overflow' },
        { session_id: 'sess-pure-v4', first_prompt: null },
        { session_id: 'sess-recover-v4', first_prompt: 'Investigate Wayland capture latency' }
      ])

      // Direct SQL LIKE search (used by listSessions ?q=) must NOT match invisible boilerplate anymore
      const boilerMatches = db
        .query<{ cnt: number }, []>(
          `SELECT COUNT(*) AS cnt FROM session_history WHERE lower(COALESCE(first_prompt, '')) LIKE '%agents.md%' OR lower(COALESCE(first_prompt, '')) LIKE '%skills%'`
        )
        .get()
      expect(boilerMatches?.cnt).toBe(0)

      const runPure = JSON.parse(
        db.query<{ payload_json: string }, []>(`SELECT payload_json FROM extraction_runs WHERE run_id = 'run-v4-pure'`).get()!.payload_json
      ) as Record<string, unknown>
      expect(runPure.firstPrompt).toBeUndefined()

      const runMixed = JSON.parse(
        db.query<{ payload_json: string }, []>(`SELECT payload_json FROM extraction_runs WHERE run_id = 'run-v4-mixed'`).get()!.payload_json
      ) as Record<string, unknown>
      expect(runMixed.firstPrompt).toBe('Clean extraction prompt')

      const evTrigger = db
        .query<{ trigger_preview: string }, []>(
          `SELECT trigger_preview FROM session_injection_events WHERE session_id = 'sess-pure-v4'`
        )
        .get()
      expect(evTrigger?.trigger_preview).toBe('')
    } finally {
      db.close(false)
    }

    const verify = new Database(dbPath, { readonly: true })
    expect(
      verify.query<{ value: string }, []>(`SELECT value FROM schema_meta WHERE key = 'schema_version'`).get()?.value
    ).toBe(SCHEMA_VERSION)
    verify.close(false)
  })

  it('migrates v5 provider checks while preserving rows, indexes and the event ID sequence across reopen', () => {
    const root = makeTempDir()
    const namespace = 'provider_migration'
    const { db: legacy } = openNamespaceDatabase(root, namespace)
    const tables = ['session_history', 'session_injection_events', 'session_memory_verdicts']
    const v5Providers = "('anthropic', 'openai')"
    const v6Providers = "('anthropic', 'openai', 'google')"
    const schema = legacy.query<{ name: string; type: string; sql: string }, [string]>(
      'SELECT name, type, sql FROM sqlite_schema WHERE tbl_name = ? AND sql IS NOT NULL ORDER BY name'
    )
    const indexes = (db: Database) => db.query<{ name: string; sql: string }, []>(
      "SELECT name, sql FROM sqlite_schema WHERE type = 'index' AND name LIKE 'idx_session_%' ORDER BY name"
    ).all()
    const indexedBefore = indexes(legacy)
    const insertHistory = 'INSERT INTO session_history (session_id, provider, first_prompt, created_at, last_activity_at) VALUES (?, ?, ?, 1, 2)'
    const insertEvent = "INSERT INTO session_injection_events (id, session_id, provider, kind, status, created_at) VALUES (?, ?, ?, 'prompt', 'injected', 3)"
    const insertVerdict = "INSERT INTO session_memory_verdicts (session_id, provider, memory_id, first_injected_at, last_injected_at, auto_verdict) VALUES (?, ?, 'memory', 3, 4, 'helpful')"
    const selectRows = (db: Database) => tables.map(table => db.query(`SELECT * FROM ${table} ORDER BY provider`).all())
    const sessionId = 'same-id'
    const previousId = 77
    let before: unknown
    try {
      for (const table of tables) {
        const schemaRows = schema.all(table)
        const ddl = schemaRows.find(row => row.type === 'table')!.sql
        legacy.exec(`DROP TABLE ${table}`)
        legacy.exec(ddl.replace(v6Providers, v5Providers))
        for (const index of schemaRows.filter(row => row.type === 'index')) legacy.exec(index.sql)
      }
      legacy.run("UPDATE schema_meta SET value = '5' WHERE key = 'schema_version'")
      for (const [provider, id] of [['anthropic', 10], ['openai', 31]] as const) {
        legacy.run(insertHistory, sessionId, provider, `Prompt by ${provider}`)
        legacy.run(insertEvent, id, sessionId, provider)
        legacy.run(insertVerdict, sessionId, provider)
      }
      legacy.run(insertEvent, previousId, sessionId, 'openai')
      legacy.run('DELETE FROM session_injection_events WHERE id = ?', previousId)
      expect(() => legacy.run(insertHistory, sessionId, 'google', 'Google prompt')).toThrow()
      before = selectRows(legacy)
    } finally {
      legacy.close(false)
    }

    const { db } = openNamespaceDatabase(root, namespace)
    let after: unknown
    try {
      expect(selectRows(db)).toEqual(before)
      expect(indexes(db)).toEqual(indexedBefore)
      db.run(insertHistory, sessionId, 'google', 'Google prompt')
      const event = db.run(insertEvent, null, sessionId, 'google')
      expect(Number(event.lastInsertRowid)).toBe(previousId + 1)
      db.run(insertVerdict, sessionId, 'google')
      expect(() => db.run(insertHistory, sessionId, 'other-provider', 'Other prompt')).toThrow()
      after = selectRows(db)
    } finally {
      db.close(false)
    }
    const reopened = openNamespaceDatabase(root, namespace)
    try {
      expect(selectRows(reopened.db)).toEqual(after)
      expect(indexes(reopened.db)).toEqual(indexedBefore)
    } finally {
      reopened.db.close(false)
    }
  })
})
