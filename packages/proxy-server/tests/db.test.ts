import { spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { Database } from 'bun:sqlite'
import { afterEach, describe, expect, it } from 'bun:test'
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
        'schema_meta'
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
})
