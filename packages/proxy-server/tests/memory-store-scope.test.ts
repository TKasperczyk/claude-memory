import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'bun:test'
import { DEFAULT_MAINTENANCE_SETTINGS, findNewConflictsCore, type DiscoveryRecord, type EmbeddingClient, type MemoryRecord } from '@claude-memory/core'
import { NamespaceDbPool } from '../src/db.js'
import { createNamespaceAdapters } from '../src/store-adapter.js'
import { VectorIndexCache } from '../src/vector-index.js'

const DIM = 1024
const NAMESPACE = 'scope_ns'
const tempDirs: string[] = []

/** Unit vector whose cosine similarity to axis 0 is exactly `similarity`. */
function vectorAt(similarity: number): number[] {
  const vec = new Array<number>(DIM).fill(0)
  vec[0] = similarity
  vec[1] = Math.sqrt(1 - similarity * similarity)
  return vec
}

const embedder: EmbeddingClient = {
  dimensions: DIM,
  async embed(texts) {
    return texts.map(() => new Float32Array(vectorAt(0.5)))
  }
}

function discovery(id: string, extra: Partial<DiscoveryRecord> = {}): DiscoveryRecord {
  return {
    id,
    type: 'discovery',
    what: `Fact ${id}`,
    where: 'w',
    evidence: 'e',
    confidence: 'verified',
    scope: 'project',
    project: 'repo:alpha',
    timestamp: 1000,
    embedding: vectorAt(1),
    ...extra
  }
}

function withStore<T>(fn: (store: ReturnType<typeof createNamespaceAdapters>['store']) => Promise<T>): Promise<T> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cm-proxy-scope-test-'))
  tempDirs.push(dir)
  const pool = new NamespaceDbPool({ dataDir: dir })
  const { store } = createNamespaceAdapters({
    namespace: NAMESPACE,
    dbPool: pool,
    vectorCache: new VectorIndexCache({ dim: DIM }),
    embedder,
    clock: { now: () => 50_000 }
  })
  return fn(store).finally(() => pool.closeAll())
}

afterEach(() => {
  while (tempDirs.length > 0) fs.rmSync(tempDirs.pop()!, { recursive: true, force: true })
})

describe('SqliteMemoryStore.update maintenance check reset (RC2)', () => {
  const CHECKS = {
    lastConsolidationCheck: 1001,
    lastCrossTypeConsolidationCheck: 1002,
    lastConflictCheck: 1003,
    lastCurrentnessCheck: 1004,
    lastWarningSynthesisCheck: 1005,
    lastGlobalCheck: 1006
  }

  it('resets content-dependent checks on a content edit but keeps warning-synthesis and global checks', async () => {
    await withStore(async store => {
      await store.insert(discovery('rec', CHECKS))
      expect(await store.update('rec', { what: 'Rewritten fact text' })).toBe(true)
      const updated = await store.getById('rec')
      expect(updated).toMatchObject({
        what: 'Rewritten fact text',
        timestamp: 50_000,
        lastConsolidationCheck: 0,
        lastCrossTypeConsolidationCheck: 0,
        lastConflictCheck: 0,
        lastCurrentnessCheck: 0,
        lastWarningSynthesisCheck: 1005,
        lastGlobalCheck: 1006
      })
    })
  })

  it('honors check fields passed explicitly alongside a content edit', async () => {
    await withStore(async store => {
      await store.insert(discovery('rec', CHECKS))
      await store.update('rec', { what: 'Rewritten fact text', lastConflictCheck: 7777 })
      expect(await store.getById('rec')).toMatchObject({ lastConsolidationCheck: 0, lastConflictCheck: 7777 })
    })
  })

  it('keeps all checks on metadata-only updates', async () => {
    await withStore(async store => {
      await store.insert(discovery('rec', CHECKS))
      await store.update('rec', { usageCount: 3 })
      expect(await store.getById('rec')).toMatchObject({ ...CHECKS, usageCount: 3, timestamp: 1000 })
    })
  })
})

describe('SqliteMemoryStore.findSimilarToRecord cross-scope neighbors (RC1)', () => {
  const neighbors: MemoryRecord[] = [
    discovery('proj-alpha-near', { project: 'repo:alpha', embedding: vectorAt(0.85) }),
    discovery('proj-beta-mid', { project: 'repo:beta', embedding: vectorAt(0.75) }),
    discovery('proj-beta-top', { project: 'repo:beta', embedding: vectorAt(0.95) }),
    discovery('env-near', { scope: 'environment', project: '', embedding: vectorAt(0.72) }),
    discovery('global-near', { scope: 'global', project: '', embedding: vectorAt(0.71) }),
    discovery('env-far', { scope: 'environment', project: '', embedding: vectorAt(0.4) })
  ]
  const envIncoming = discovery('incoming', { scope: 'environment', project: '', embedding: vectorAt(1) })

  async function similarIds(incoming: MemoryRecord, limit: number, options: { includeSharedScopes?: boolean; crossScopeThreshold?: number }) {
    return withStore(async store => {
      for (const record of neighbors) await store.insert(record)
      const matches = await store.findSimilarToRecord(incoming, 0.7, limit, { crossType: true, ...options })
      return matches.map(m => m.record.id)
    })
  }

  it('adds project-scoped neighbors from any project at the stricter 0.80 floor, sorted by similarity', async () => {
    expect(await similarIds(envIncoming, 10, { includeSharedScopes: true })).toEqual([
      'proj-beta-top',
      'proj-alpha-near',
      'env-near',
      'global-near'
    ])
  })

  it('accepts a custom cross-scope threshold and caps the merged list at the limit', async () => {
    expect(await similarIds(envIncoming, 10, { includeSharedScopes: true, crossScopeThreshold: 0.7 })).toContain('proj-beta-mid')
    expect(await similarIds(envIncoming, 2, { includeSharedScopes: true })).toEqual(['proj-beta-top', 'proj-alpha-near'])
  })

  it('keeps a project record isolated from other projects while including shared scopes', async () => {
    const alphaIncoming = discovery('incoming', { project: 'repo:alpha', embedding: vectorAt(1) })
    expect(await similarIds(alphaIncoming, 10, { includeSharedScopes: true })).toEqual([
      'proj-alpha-near',
      'env-near',
      'global-near'
    ])
  })

  it('finds a compatible conflict even when five incompatible neighbors have higher similarity', async () => {
    await withStore(async store => {
      for (let i = 0; i < 5; i += 1) await store.insert(discovery(`nearer-project-${i}`))
      const eligible = 'eligible-environment'
      await store.insert(discovery(eligible, { scope: 'environment', project: '', embedding: vectorAt(0.9) }))
      const pairs = await findNewConflictsCore([envIncoming], store, {
        ...DEFAULT_MAINTENANCE_SETTINGS,
        conflictSimilarityThreshold: 0.8
      })
      expect(pairs.map(pair => pair.existingRecord.id)).toEqual([eligible])
    })
  })
})

describe('SqliteMemoryStore.listActiveRepoProjects', () => {
  it('lists distinct repo projects that still have an active memory', async () => {
    await withStore(async store => {
      await store.insert(discovery('a1', { project: 'repo:zeta' }))
      await store.insert(discovery('a2', { project: 'repo:alpha' }))
      await store.insert(discovery('a3', { project: 'repo:alpha' }))
      await store.insert(discovery('dep', { project: 'repo:gone', deprecated: true }))
      await store.insert(discovery('git', { project: 'git:github.com/acme/widget' }))
      await store.insert(discovery('env', { scope: 'environment', project: '' }))
      expect(store.listActiveRepoProjects()).toEqual(['repo:alpha', 'repo:zeta'])
    })
  })
})
