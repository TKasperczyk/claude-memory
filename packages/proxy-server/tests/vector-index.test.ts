import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { Database } from 'bun:sqlite'
import { afterEach, describe, expect, it } from 'bun:test'
import { cosineSimilarity } from '@claude-memory/core'
import { NamespaceDbPool, resolveNamespaceDbPath } from '../src/db.js'
import {
  VectorIndexCache,
  decodeFloat32Blob,
  encodeFloat32Blob,
  selectBoundedVectorCandidates
} from '../src/vector-index.js'

const DIM = 1024
const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cm-proxy-vec-test-'))
  tempDirs.push(dir)
  return dir
}

function makeBasisVector(primaryIdx: number, secondaryIdx?: number, secondaryWeight = 0.2): number[] {
  const vec = new Array<number>(DIM).fill(0)
  vec[primaryIdx % DIM] = 1
  if (secondaryIdx !== undefined) {
    vec[secondaryIdx % DIM] += secondaryWeight
  }
  return vec
}

function makeRichVector(seed: number): number[] {
  const vec = new Array<number>(DIM)
  for (let i = 0; i < DIM; i += 1) {
    vec[i] = Math.sin((seed + 1) * (i + 1) * 0.13) + Math.cos((seed + 3) * (i + 2) * 0.07)
  }
  return vec
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

describe('vector-index.ts — contiguous Float32Array LRU vector index', () => {
  it('decodes both aligned and unaligned Float32 BLOBs without corruption', () => {
    const raw = makeRichVector(7)
    const blob = encodeFloat32Blob(raw, DIM)
    expect(blob.byteLength).toBe(DIM * 4)

    // Simulate unaligned offset (byteOffset = 3)
    const unalignedBacking = new Uint8Array(blob.byteLength + 5)
    unalignedBacking.set(blob, 3)
    const unalignedView = unalignedBacking.subarray(3, 3 + blob.byteLength)
    expect(unalignedView.byteOffset % 4).toBe(3)

    const decodedAligned = decodeFloat32Blob(blob, DIM)!
    const decodedUnaligned = decodeFloat32Blob(unalignedView, DIM)!
    expect(decodedAligned).toBeInstanceOf(Float32Array)
    expect(decodedUnaligned).toBeInstanceOf(Float32Array)
    expect(cosineSimilarity(decodedAligned, decodedUnaligned)).toBeCloseTo(1, 5)
    expect(cosineSimilarity(decodedUnaligned, raw)).toBeCloseTo(1, 5)
  })

  it('computes exact cosine similarity parity with @claude-memory/core', () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const cache = new VectorIndexCache({ dim: DIM })

    try {
      const db = pool.getDb('vec_parity')
      const vecA = makeRichVector(1)
      const vecB = makeRichVector(2)
      const vecC = makeRichVector(3)
      const query = makeRichVector(1)
      query[10] += 0.5

      const insertStmt = db.query(
        `INSERT INTO memories (id, type, content_json, exact_text, search_text, project, scope, timestamp, deprecated, embedding, embedding_dim)
         VALUES (?, 'discovery', '{}', ?, ?, '/repo/a', 'project', 1000, 0, ?, ?)`
      )
      insertStmt.run('a', 'a', 'a', encodeFloat32Blob(vecA, DIM), DIM)
      insertStmt.run('b', 'b', 'b', encodeFloat32Blob(vecB, DIM), DIM)
      insertStmt.run('c', 'c', 'c', encodeFloat32Blob(vecC, DIM), DIM)

      const hits = cache.searchDiagnostic('vec_parity', db, {
        queryVector: query,
        limit: 10,
        similarityThreshold: -1
      }).hits
      expect(hits.length).toBe(3)

      const expected = new Map([
        ['a', cosineSimilarity(query, vecA)],
        ['b', cosineSimilarity(query, vecB)],
        ['c', cosineSimilarity(query, vecC)]
      ])
      for (const hit of hits) {
        expect(hit.similarity).toBeCloseTo(expected.get(hit.id)!, 5)
      }
      expect(hits[0].id).toBe('a')
    } finally {
      pool.closeAll()
    }
  })

  it('supports O(1) swap-with-last remove (deprecate) and immediate restore re-indexing', () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const cache = new VectorIndexCache({ dim: DIM })

    try {
      const db = pool.getDb('swap_ns')
      const vec0 = makeBasisVector(0)
      const vec1 = makeBasisVector(1)
      const vec2 = makeBasisVector(2)
      const vec3 = makeBasisVector(3)

      const insert = (id: string, vec: number[], deprecated = 0) => {
        db.run(
          `INSERT INTO memories (id, type, content_json, exact_text, search_text, project, scope, timestamp, deprecated, embedding, embedding_dim)
           VALUES (?, 'command', '{}', ?, ?, '/p', 'project', 1000, ?, ?, ?)`,
          id,
          id,
          id,
          deprecated,
          encodeFloat32Blob(vec, DIM),
          DIM
        )
      }

      insert('m0', vec0)
      insert('m1', vec1)
      insert('m2', vec2)
      insert('m3', vec3)

      // Lazy load excludes deprecated; loads all 4 active
      expect(cache.searchDiagnostic('swap_ns', db, { queryVector: vec0, limit: 10, similarityThreshold: 0.9 }).hits.map(h => h.id)).toEqual(['m0'])
      expect(cache.ensureLoaded('swap_ns', db).count).toBe(4)

      // Remove slot 0 ('m0') -> swaps last ('m3') into slot 0
      expect(cache.remove('swap_ns', 'm0')).toBe(true)
      expect(cache.ensureLoaded('swap_ns', db).count).toBe(3)
      // Remove middle ('m1') -> swaps 'm2'
      expect(cache.remove('swap_ns', 'm1')).toBe(true)
      expect(cache.ensureLoaded('swap_ns', db).count).toBe(2)

      expect(cache.searchDiagnostic('swap_ns', db, { queryVector: vec0, limit: 10, similarityThreshold: 0.9 }).hits).toEqual([])
      expect(cache.searchDiagnostic('swap_ns', db, { queryVector: vec3, limit: 10, similarityThreshold: 0.9 }).hits.map(h => h.id)).toEqual(['m3'])
      expect(cache.searchDiagnostic('swap_ns', db, { queryVector: vec2, limit: 10, similarityThreshold: 0.9 }).hits.map(h => h.id)).toEqual(['m2'])

      // Re-index m0 via upsert -> immediately searchable again
      cache.upsert('swap_ns', { id: 'm0', project: '/p', scope: 'project', type: 'command', timestamp: 1000 }, vec0)
      expect(cache.ensureLoaded('swap_ns', db).count).toBe(3)
      expect(cache.searchDiagnostic('swap_ns', db, { queryVector: vec0, limit: 10, similarityThreshold: 0.9 }).hits.map(h => h.id)).toEqual(['m0'])
    } finally {
      pool.closeAll()
    }
  })

  it('enforces 15m idle TTL and global maxBytes LRU eviction across namespaces', () => {
    const root = makeTempDir()
    let now = 1_000_000
    const clock = { now: () => now }
    const pool = new NamespaceDbPool({ dataDir: root, clock })
    // Each vector = 1024 * 4 = 4096 bytes. Cap at 9000 bytes -> holds at most 2 single-vector namespaces.
    const cache = new VectorIndexCache({
      dim: DIM,
      maxBytes: 9_000,
      idleTtlMs: 15 * 60 * 1000,
      initialCapacity: 1,
      clock
    })

    try {
      const seedNs = (ns: string, basis: number) => {
        const db = pool.getDb(ns)
        db.run(
          `INSERT INTO memories (id, type, content_json, exact_text, search_text, project, scope, timestamp, deprecated, embedding, embedding_dim)
           VALUES ('r1', 'discovery', '{}', 't', 't', '/p', 'project', 1000, 0, ?, ?)`,
          encodeFloat32Blob(makeBasisVector(basis), DIM),
          DIM
        )
        cache.searchDiagnostic(ns, db, { queryVector: makeBasisVector(basis), limit: 5 })
      }

      seedNs('ns_1', 1)
      now += 1000
      seedNs('ns_2', 2)
      expect(cache.listLoadedNamespaces()).toHaveLength(2)
      expect(cache.totalBytes()).toBeLessThanOrEqual(9_000)

      // Touch ns_1 so ns_2 becomes LRU
      now += 1000
      cache.searchDiagnostic('ns_1', pool.getDb('ns_1'), { queryVector: makeBasisVector(1), limit: 5 })

      // Loading ns_3 exceeds 9000 bytes -> evicts ns_2 (LRU), keeps ns_1 & ns_3
      now += 1000
      seedNs('ns_3', 3)
      expect(cache.isLoaded('ns_2')).toBe(false)
      expect(cache.isLoaded('ns_1')).toBe(true)
      expect(cache.isLoaded('ns_3')).toBe(true)
      expect(cache.totalBytes()).toBeLessThanOrEqual(9_000)

      // Advance 15 minutes -> idle eviction clears remaining namespaces
      now += 15 * 60 * 1000
      expect(cache.evictIdle()).toBe(2)
      expect(cache.listLoadedNamespaces()).toHaveLength(0)
      expect(cache.totalBytes()).toBe(0)
    } finally {
      pool.closeAll()
    }
  })

  it('loads retrieval/usage utility from SQLite and preserves high-utility ties & margin candidates under bounded expansion', () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const cache = new VectorIndexCache({ dim: DIM })

    try {
      const db = pool.getDb('utility_tie_ns')
      const baseVec = makeBasisVector(0)
      const insert = (id: string, vec: number[], retrievalCount: number, usageCount: number) => {
        db.run(
          `INSERT INTO memories (
            id, type, content_json, exact_text, search_text, project, scope, timestamp,
            retrieval_count, usage_count, deprecated, embedding, embedding_dim
          ) VALUES (?, 'discovery', '{}', ?, ?, '/p', 'project', 1000, ?, ?, 0, ?, ?)`,
          id,
          id,
          id,
          retrievalCount,
          usageCount,
          encodeFloat32Blob(vec, DIM),
          DIM
        )
      }

      // Insert 5 unused equal-cosine records first, then 1 high-utility equal-cosine record last
      for (let i = 0; i < 5; i += 1) {
        insert(`unused-${i}`, baseVec, 0, 0)
      }
      insert('helpful-last', baseVec, 5, 5)

      // 1. Exact tie breaks by utility loaded from SQLite even with default options and limit: 1
      const tieHits = cache.searchDiagnostic('utility_tie_ns', db, {
        queryVector: baseVec,
        limit: 1,
        similarityThreshold: 0.5
      }).hits
      expect(tieHits.map(h => h.id)).toEqual(['helpful-last'])

      // 2. Lower-cosine high-utility record within scoreMargin is retained when maxResults caps overflow
      const nearOrthogonalQuery = makeBasisVector(0)
      const lowerCosVec = makeBasisVector(0, 1, 0.45) // cos ~ 0.912
      const midVec = makeBasisVector(0, 2, 0.25) // cos ~ 0.970
      insert('mid-unused-1', midVec, 0, 0)
      insert('mid-unused-2', midVec, 0, 0)
      insert('lower-helpful', lowerCosVec, 10, 10)
      cache.invalidate('utility_tie_ns')

      // Without scoreMargin -> limit 1 returns exact cosine 1.0 record only (still helpful-last over unused-0..4)
      expect(
        cache.searchDiagnostic('utility_tie_ns', db, { queryVector: nearOrthogonalQuery, limit: 1 }).hits.map(h => h.id)
      ).toEqual(['helpful-last'])

      // With scoreMargin + maxResults cap = 3 -> retains top-1 + overflow prioritized by utility/score
      const marginHits = cache.searchDiagnostic('utility_tie_ns', db, {
        queryVector: nearOrthogonalQuery,
        limit: 1,
        scoreMargin: 0.2,
        maxResults: 3,
        vectorWeight: 0.7,
        usageRatioWeight: 0.2
      }).hits
      expect(marginHits).toHaveLength(3)
      expect(marginHits.map(h => h.id)).toContain('helpful-last')
      expect(marginHits.map(h => h.id)).toContain('lower-helpful')

      // 3. updateMetadata refreshes utility and remove() compacts utilities slot cleanly
      expect(
        cache.updateMetadata('utility_tie_ns', {
          id: 'unused-0',
          project: '/p',
          scope: 'project',
          type: 'discovery',
          timestamp: 1000,
          utility: 0.99
        })
      ).toBe(true)
      expect(
        cache.searchDiagnostic('utility_tie_ns', db, { queryVector: baseVec, limit: 1 }).hits.map(h => h.id)
      ).toEqual(['unused-0'])
      expect(cache.remove('utility_tie_ns', 'unused-0')).toBe(true)
      expect(
        cache.searchDiagnostic('utility_tie_ns', db, { queryVector: baseVec, limit: 1 }).hits.map(h => h.id)
      ).toEqual(['helpful-last'])
    } finally {
      pool.closeAll()
    }
  })

  it('guards selectBoundedVectorCandidates and VectorIndexCache.searchDiagnostic against NaN, Infinity, 0, and negative limits with scoreMargin and tieEpsilon', () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const cache = new VectorIndexCache({ dim: DIM })

    try {
      const db = pool.getDb('vec_bounds_ns')
      const baseVec = makeBasisVector(0)
      const insert = (id: string, vec: number[]) => {
        db.run(
          `INSERT INTO memories (id, type, content_json, exact_text, search_text, project, scope, timestamp, deprecated, embedding, embedding_dim)
           VALUES (?, 'discovery', '{}', ?, ?, '/p', 'project', 1000, 0, ?, ?)`,
          id,
          id,
          id,
          encodeFloat32Blob(vec, DIM),
          DIM
        )
      }
      insert('vb-1', baseVec)
      insert('vb-2', makeBasisVector(0, 1, 0.2))
      insert('vb-3', makeBasisVector(1))

      const candidates = [
        { id: 'vb-1', similarity: 1.0, utility: 0.8 },
        { id: 'vb-2', similarity: 0.98, utility: 0.5 },
        { id: 'vb-3', similarity: 0.2, utility: 0.1 }
      ]

      for (const badLimit of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 0, -1, 0.5]) {
        expect(
          selectBoundedVectorCandidates(candidates, {
            limit: badLimit,
            scoreMargin: 0.2,
            tieEpsilon: 1e-6,
            maxResults: 5
          })
        ).toEqual([])

        expect(
          cache.searchDiagnostic('vec_bounds_ns', db, {
            queryVector: baseVec,
            limit: badLimit,
            similarityThreshold: 0.5,
            scoreMargin: 0.2,
            tieEpsilon: 1e-6,
            maxResults: 5
          })
        ).toEqual({ hits: [], belowThreshold: [] })
      }
    } finally {
      pool.closeAll()
    }
  })

  it('transparently reloads namespace index when external SQLite writes increment PRAGMA data_version (Bug #9)', () => {
    const root = makeTempDir()
    const pool = new NamespaceDbPool({ dataDir: root })
    const cache = new VectorIndexCache({ dim: DIM })

    try {
      const db = pool.getDb('external_write_ns')
      const dbPath = resolveNamespaceDbPath(root, 'external_write_ns')
      const vec1 = makeBasisVector(10)
      const vec2 = makeBasisVector(20)

      db.run(
        `INSERT INTO memories (id, type, content_json, exact_text, search_text, project, scope, timestamp, deprecated, embedding, embedding_dim)
         VALUES ('existing-1', 'discovery', '{}', 'existing', 'existing', 'repo:app', 'project', 1000, 0, ?, ?)`,
        encodeFloat32Blob(vec1, DIM),
        DIM
      )

      // Prime in-memory vector cache on db handle
      expect(
        cache.searchDiagnostic('external_write_ns', db, { queryVector: vec1, limit: 5, similarityThreshold: 0.9 }).hits.map(h => h.id)
      ).toEqual(['existing-1'])
      expect(
        cache.searchDiagnostic('external_write_ns', db, { queryVector: vec2, limit: 5, similarityThreshold: 0.9 }).hits
      ).toEqual([])

      // External process/connection (e.g. import CLI) writes a new record directly into SQLite
      const externalDb = new Database(dbPath, { readwrite: true })
      try {
        externalDb.exec('PRAGMA busy_timeout = 5000;')
        externalDb.run(
          `INSERT INTO memories (id, type, content_json, exact_text, search_text, project, scope, timestamp, deprecated, embedding, embedding_dim)
           VALUES ('imported-ext-2', 'discovery', '{}', 'imported', 'imported', 'repo:app', 'project', 2000, 0, ?, ?)`,
          encodeFloat32Blob(vec2, DIM),
          DIM
        )
      } finally {
        externalDb.close(false)
      }

      // Without invalidate(), VectorIndexCache detects PRAGMA data_version change and reloads transparently!
      expect(
        cache.searchDiagnostic('external_write_ns', db, { queryVector: vec2, limit: 5, similarityThreshold: 0.9 }).hits.map(h => h.id)
      ).toEqual(['imported-ext-2'])
      expect(
        cache.searchDiagnostic('external_write_ns', db, { queryVector: vec1, limit: 5, similarityThreshold: 0.9 }).hits.map(h => h.id)
      ).toEqual(['existing-1'])

      // External deprecation also reloads transparently
      const externalDb2 = new Database(dbPath, { readwrite: true })
      try {
        externalDb2.exec('PRAGMA busy_timeout = 5000;')
        externalDb2.run(`UPDATE memories SET deprecated = 1 WHERE id = 'existing-1'`)
      } finally {
        externalDb2.close(false)
      }

      expect(
        cache.searchDiagnostic('external_write_ns', db, { queryVector: vec1, limit: 5, similarityThreshold: 0.9 }).hits
      ).toEqual([])
      expect(
        cache.searchDiagnostic('external_write_ns', db, { queryVector: vec2, limit: 5, similarityThreshold: 0.9 }).hits.map(h => h.id)
      ).toEqual(['imported-ext-2'])
    } finally {
      pool.closeAll()
    }
  })
})
