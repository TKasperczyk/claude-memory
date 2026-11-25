import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'bun:test'
import {
  DEFAULT_SERVER_EMBEDDING_DIM,
  type DiscoveryRecord,
  type EmbeddingClient
} from '@claude-memory/core'
import { NamespaceDbPool } from '../src/db.js'
import { handleMeRoute } from '../src/me-handler.js'
import { createOpenRouterEmbedder } from '../src/openrouter-embed.js'
import { createNamespaceAdapters } from '../src/store-adapter.js'
import { VectorIndexCache } from '../src/vector-index.js'

const tempDirs: string[] = []
const pools: NamespaceDbPool[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cm-proxy-me-test-'))
  tempDirs.push(dir)
  return dir
}

function unitBasis(index: number): number[] {
  const vec = new Array<number>(DEFAULT_SERVER_EMBEDDING_DIM).fill(0)
  vec[index % DEFAULT_SERVER_EMBEDDING_DIM] = 1
  return vec
}

afterEach(() => {
  while (pools.length > 0) {
    pools.pop()!.closeAll()
  }
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

describe('me-handler.ts — namespace-scoped /v1/memory/me/* routes', () => {
  it('supports stats, records filtering/pagination, Porter-stemmed & adversarial ?q=, and ignores ?namespace=/?user_id=', async () => {
    const dir = makeTempDir()
    const dbPool = new NamespaceDbPool({ dataDir: dir })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM })
    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        return texts.map(() => new Float32Array(unitBasis(3)))
      }
    }

    const nsA = createNamespaceAdapters({
      namespace: 'user_alpha',
      dbPool,
      vectorCache,
      embedder: baseEmbedder
    })
    const nsB = createNamespaceAdapters({
      namespace: 'user_beta',
      dbPool,
      vectorCache,
      embedder: baseEmbedder
    })

    await nsA.store.insert({
      id: 'rec-1',
      type: 'discovery',
      scope: 'project',
      project: 'repo:app',
      what: 'Configuring sqlite WAL checkpointing',
      where: 'src/db.ts',
      evidence: 'Measured zero lock contention',
      confidence: 'verified',
      timestamp: 1000
    })
    await nsA.store.insert({
      id: 'rec-2',
      type: 'command',
      scope: 'global',
      project: '',
      command: 'bun test --bail',
      exitCode: 0,
      outcome: 'success',
      resolution: 'Fast routing check for bun tests',
      context: { project: '', cwd: '', intent: 'verify' },
      timestamp: 2000
    })
    await nsA.store.insert({
      id: 'rec-3',
      type: 'warning',
      scope: 'environment',
      project: '',
      avoid: 'Skipping typecheck before push',
      useInstead: 'Run bunx tsc --noEmit first',
      reason: 'Catches import drift early',
      severity: 'warning',
      deprecated: true,
      deprecatedAt: 2500,
      deprecatedReason: 'Old policy replaced by CI check',
      timestamp: 3000
    })
    await nsB.store.insert({
      id: 'rec-beta',
      type: 'discovery',
      scope: 'project',
      project: 'repo:secret',
      what: 'Configuring secret beta tenant',
      where: 'beta.ts',
      evidence: 'Should never leak to alpha',
      confidence: 'verified',
      timestamp: 4000
    })

    const callMe = (reqPath: string, init?: RequestInit) =>
      handleMeRoute({
        req: new Request(`http://127.0.0.1${reqPath}`, init),
        url: new URL(`http://127.0.0.1${reqPath}`),
        namespace: 'user_alpha',
        dbPool,
        vectorCache,
        baseEmbedder,
        clock: { now: () => 99_999 }
      })

    // Stats returns both standard & dashboard aliases + namespace
    const statsRes = await callMe('/v1/memory/me/stats')
    expect(statsRes.status).toBe(200)
    const stats = (await statsRes.json()) as Record<string, unknown>
    expect(stats.namespace).toBe('user_alpha')
    expect(stats.active).toBe(2)
    expect(stats.activeCount).toBe(2)
    expect(stats.deprecated).toBe(1)
    expect(stats.deprecatedCount).toBe(1)
    expect(stats.totalCount).toBe(3)
    expect(stats.total).toBe(2)

    // Records list ignores ?namespace=user_beta&user_id=999
    const allRes = await callMe('/v1/memory/me/records?namespace=user_beta&user_id=999&limit=2&offset=0')
    expect(allRes.status).toBe(200)
    const allBody = (await allRes.json()) as {
      records: Array<Record<string, unknown>>
      total: number
      namespace: string
    }
    expect(allBody.namespace).toBe('user_alpha')
    expect(allBody.total).toBe(3)
    expect(allBody.records.length).toBe(2)
    expect(JSON.stringify(allBody)).not.toContain('rec-beta')
    expect(allBody.records[0]!.embedding).toBeUndefined()
    expect(allBody.records[0]!.createdAt).toBe(allBody.records[0]!.timestamp)
    expect(allBody.records[0]!.updatedAt).toBe(allBody.records[0]!.timestamp)

    // Filters: deprecated=0, deprecated=1, type, scope
    const activeOnly = (await (await callMe('/v1/memory/me/records?deprecated=0')).json()) as {
      records: Array<{ id: string }>
      total: number
    }
    expect(activeOnly.total).toBe(2)
    expect(activeOnly.records.map(r => r.id)).toEqual(['rec-2', 'rec-1'])

    const depOnly = (await (await callMe('/v1/memory/me/records?deprecated=1')).json()) as {
      records: Array<{ id: string }>
      total: number
    }
    expect(depOnly.total).toBe(1)
    expect(depOnly.records[0]!.id).toBe('rec-3')

    const cmdOnly = (await (await callMe('/v1/memory/me/records?type=command&scope=global')).json()) as {
      records: Array<{ id: string }>
      total: number
    }
    expect(cmdOnly.total).toBe(1)
    expect(cmdOnly.records[0]!.id).toBe('rec-2')

    // Porter-stemmed ?q=
    const stemConfigure = (await (await callMe('/v1/memory/me/records?q=configure')).json()) as {
      records: Array<{ id: string }>
      total: number
    }
    expect(stemConfigure.total).toBe(1)
    expect(stemConfigure.records[0]!.id).toBe('rec-1')

    const stemRouted = (await (await callMe('/v1/memory/me/records?q=routed')).json()) as {
      records: Array<{ id: string }>
      total: number
    }
    expect(stemRouted.total).toBe(1)
    expect(stemRouted.records[0]!.id).toBe('rec-2')

    // Adversarial FTS5 syntax returns 200 without throwing
    for (const badQ of [
      'OR NOT "sqlite:wal" () * ^ -',
      'NEAR(a, b) AND OR',
      '"""""(((((',
      'sqlite* NOT column:foo'
    ]) {
      const advRes = await callMe(`/v1/memory/me/records?q=${encodeURIComponent(badQ)}`)
      expect(advRes.status).toBe(200)
    }

    // Export
    const exportRes = await callMe('/v1/memory/me/export')
    expect(exportRes.status).toBe(200)
    const exported = (await exportRes.json()) as {
      namespace: string
      exportedAt: number
      records: Array<Record<string, unknown>>
    }
    expect(exported.namespace).toBe('user_alpha')
    expect(exported.exportedAt).toBe(99_999)
    expect(exported.records.length).toBe(3)
    expect(exported.records.every(r => r.embedding === undefined)).toBe(true)
  })

  it('enforces PATCH 400/404/422/502 with BLOB preservation, deprecate/restore 0-embedder, and settings OpenRouter key stripping', async () => {
    const dir = makeTempDir()
    const dbPool = new NamespaceDbPool({ dataDir: dir })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM })

    let mode: 'ok' | 'zero-norm' | 'undersized' | '503' | 'network' = 'ok'
    let basisIndex = 12
    let embedCallCount = 0
    const captured = {
      authHeader: null as string | null,
      providerConfig: null as unknown
    }

    const baseEmbedder = createOpenRouterEmbedder({
      baseUrl: 'https://openrouter.mock/api/v1',
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      fetchFn: async (_url, init) => {
        embedCallCount += 1
        const headers = new Headers(init?.headers)
        captured.authHeader = headers.get('authorization')
        const parsed = JSON.parse(String(init?.body ?? '{}')) as { provider?: unknown }
        captured.providerConfig = parsed.provider

        if (mode === 'network') {
          throw new Error('ECONNREFUSED upstream')
        }
        if (mode === '503') {
          return Response.json({ error: { message: 'Service unavailable' } }, { status: 503 })
        }
        if (mode === 'zero-norm') {
          return Response.json({
            data: [{ index: 0, embedding: new Array<number>(DEFAULT_SERVER_EMBEDDING_DIM).fill(0) }]
          })
        }
        if (mode === 'undersized') {
          return Response.json({
            data: [{ index: 0, embedding: [1, 0, 0] }]
          })
        }
        return Response.json({
          data: [{ index: 0, embedding: unitBasis(basisIndex) }]
        })
      }
    })

    const adapters = createNamespaceAdapters({
      namespace: 'user_patch',
      dbPool,
      vectorCache,
      embedder: baseEmbedder,
      openRouterApiKey: 'sk-seed'
    })

    await adapters.store.insert({
      id: 'rec-patch-1',
      type: 'discovery',
      scope: 'project',
      project: 'repo:p1',
      what: 'Initial discovery fact',
      where: 'src/a.ts',
      evidence: 'Observed initial output',
      confidence: 'verified',
      timestamp: 5000
    })

    const getBlobHex = (): string => {
      const db = dbPool.getDb('user_patch')
      const row = db
        .query<{ embedding: Uint8Array }, [string]>('SELECT embedding FROM memories WHERE id = ?')
        .get('rec-patch-1')
      return Buffer.from(row!.embedding).toString('hex')
    }

    const originalHex = getBlobHex()
    expect(originalHex.length).toBe(DEFAULT_SERVER_EMBEDDING_DIM * 4 * 2)
    embedCallCount = 0

    const callMe = (reqPath: string, init?: RequestInit, apiKey?: string) =>
      handleMeRoute({
        req: new Request(`http://127.0.0.1${reqPath}`, init),
        url: new URL(`http://127.0.0.1${reqPath}`),
        namespace: 'user_patch',
        openRouterApiKey: apiKey,
        dbPool,
        vectorCache,
        baseEmbedder
      })

    // GET single record + invalid id + 404
    const getOk = await callMe('/v1/memory/me/records/rec-patch-1')
    expect(getOk.status).toBe(200)
    const getBadId = await callMe('/v1/memory/me/records/bad%2fid')
    expect(getBadId.status).toBe(400)
    const getBadNullId = await callMe('/v1/memory/me/records/bad%00id')
    expect(getBadNullId.status).toBe(400)
    const getMissing = await callMe('/v1/memory/me/records/nonexistent')
    expect(getMissing.status).toBe(404)

    // Invalid patches -> 400
    const badPatchEmpty = await callMe('/v1/memory/me/records/rec-patch-1', {
      method: 'PATCH',
      body: '{}'
    })
    expect(badPatchEmpty.status).toBe(400)

    const badPatchTypeChange = await callMe('/v1/memory/me/records/rec-patch-1', {
      method: 'PATCH',
      body: JSON.stringify({ type: 'warning', avoid: 'x' })
    })
    expect(badPatchTypeChange.status).toBe(400)

    // Missing OpenRouter key -> 422, BLOB preserved
    const patchNoKey = await callMe(
      '/v1/memory/me/records/rec-patch-1',
      { method: 'PATCH', body: JSON.stringify({ what: 'Changed without key' }) },
      undefined
    )
    expect(patchNoKey.status).toBe(422)
    expect(getBlobHex()).toBe(originalHex)

    // Zero-norm vector -> 422, BLOB preserved
    mode = 'zero-norm'
    const patchZero = await callMe(
      '/v1/memory/me/records/rec-patch-1',
      { method: 'PATCH', body: JSON.stringify({ what: 'Changed zero norm' }) },
      'sk-user-patch'
    )
    expect(patchZero.status).toBe(422)
    expect(getBlobHex()).toBe(originalHex)

    // Undersized vector -> 422, BLOB preserved
    mode = 'undersized'
    const patchSmall = await callMe(
      '/v1/memory/me/records/rec-patch-1',
      { method: 'PATCH', body: JSON.stringify({ what: 'Changed undersized' }) },
      'sk-user-patch'
    )
    expect(patchSmall.status).toBe(422)
    expect(getBlobHex()).toBe(originalHex)

    // Upstream 503 -> 502, BLOB preserved
    mode = '503'
    const patch503 = await callMe(
      '/v1/memory/me/records/rec-patch-1',
      { method: 'PATCH', body: JSON.stringify({ what: 'Changed upstream 503' }) },
      'sk-user-patch'
    )
    expect(patch503.status).toBe(502)
    expect(getBlobHex()).toBe(originalHex)

    // Network failure -> 502, BLOB preserved
    mode = 'network'
    const patchNet = await callMe(
      '/v1/memory/me/records/rec-patch-1',
      { method: 'PATCH', body: JSON.stringify({ what: 'Changed network err' }) },
      'sk-user-patch'
    )
    expect(patchNet.status).toBe(502)
    expect(getBlobHex()).toBe(originalHex)
    expect(((await adapters.store.getById('rec-patch-1')) as DiscoveryRecord).what).toBe(
      'Initial discovery fact'
    )

    // Valid PATCH -> 200, re-embeds with data_collection: deny & per-request key
    mode = 'ok'
    basisIndex = 13
    const patchOk = await callMe(
      '/v1/memory/me/records/rec-patch-1',
      { method: 'PATCH', body: JSON.stringify({ what: 'Updated valid discovery fact' }) },
      'sk-user-patch-live'
    )
    expect(patchOk.status).toBe(200)
    expect(captured.authHeader).toBe('Bearer sk-user-patch-live')
    expect((captured.providerConfig as Record<string, unknown>)?.data_collection).toBe('deny')
    const patchedJson = (await patchOk.json()) as Record<string, unknown>
    expect(patchedJson.what).toBe('Updated valid discovery fact')
    expect(patchedJson.embedding).toBeUndefined()
    expect(getBlobHex()).not.toBe(originalHex)

    // Deprecate validation & 0 OpenRouter calls
    const callsBeforeDep = embedCallCount
    const badReason = await callMe('/v1/memory/me/records/rec-patch-1/deprecate', {
      method: 'POST',
      body: JSON.stringify({ reason: 'too short' })
    })
    expect(badReason.status).toBe(400)

    const depOk = await callMe('/v1/memory/me/records/rec-patch-1/deprecate', {
      method: 'POST',
      body: JSON.stringify({ reason: 'Superseded by verified documentation' })
    })
    expect(depOk.status).toBe(200)
    expect(((await depOk.json()) as { deprecated: boolean }).deprecated).toBe(true)
    expect(embedCallCount).toBe(callsBeforeDep)

    // Restore -> 0 OpenRouter calls
    const restOk = await callMe('/v1/memory/me/records/rec-patch-1/restore', {
      method: 'POST',
      body: '{}'
    })
    expect(restOk.status).toBe(200)
    expect(((await restOk.json()) as { deprecated: boolean }).deprecated).toBe(false)
    expect(embedCallCount).toBe(callsBeforeDep)

    // Settings GET / PUT & rejection of API keys in settings body
    const putWithKey = await callMe('/v1/memory/me/settings', {
      method: 'PUT',
      body: JSON.stringify({
        topK: 7,
        openrouter_api_key: 'sk-should-be-rejected',
        openRouterApiKey: 'sk-should-also-reject'
      })
    })
    expect(putWithKey.status).toBe(400)

    const putSettings = await callMe('/v1/memory/me/settings', {
      method: 'PUT',
      body: JSON.stringify({
        topK: 7,
        autoExtract: false
      })
    })
    expect(putSettings.status).toBe(200)
    const settingsJson = (await putSettings.json()) as Record<string, unknown>
    expect(settingsJson.topK).toBe(7)
    expect(settingsJson.maxRecords).toBe(7)
    expect(settingsJson.autoExtract).toBe(false)
    expect(settingsJson.autoInject).toBe(true)
    expect(settingsJson.openrouter_api_key).toBeUndefined()
    expect(settingsJson.openRouterApiKey).toBeUndefined()

    const badSettings = await callMe('/v1/memory/me/settings', {
      method: 'PUT',
      body: JSON.stringify({ maxRecords: 9999 })
    })
    expect(badSettings.status).toBe(400)
  })

  it('clears and reassigns project on command and procedure via PATCH /v1/memory/me/records/:id and updates stats', async () => {
    const dir = makeTempDir()
    const dbPool = new NamespaceDbPool({ dataDir: dir })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM })

    let embedCalls = 0
    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        embedCalls += 1
        return texts.map(() => new Float32Array(unitBasis(7)))
      }
    }

    const adapters = createNamespaceAdapters({
      namespace: 'user_ctx_patch',
      dbPool,
      vectorCache,
      embedder: baseEmbedder
    })

    await adapters.store.insert({
      id: 'cmd-ctx-1',
      type: 'command',
      scope: 'project',
      project: 'repo:alpha',
      command: 'bun run build',
      exitCode: 0,
      outcome: 'success',
      resolution: 'Builds bundle',
      context: { project: 'repo:alpha', cwd: '/work/alpha', intent: 'build app' },
      timestamp: 1000,
      embedding: unitBasis(1)
    })

    await adapters.store.insert({
      id: 'proc-ctx-1',
      type: 'procedure',
      scope: 'project',
      project: 'repo:alpha',
      name: 'restart service',
      steps: ['systemctl restart app'],
      verification: 'curl /health',
      context: { project: 'repo:alpha' },
      timestamp: 2000,
      embedding: unitBasis(2)
    })

    const callMe = (reqPath: string, init?: RequestInit) =>
      handleMeRoute({
        req: new Request(`http://127.0.0.1${reqPath}`, init),
        url: new URL(`http://127.0.0.1${reqPath}`),
        namespace: 'user_ctx_patch',
        openRouterApiKey: 'sk-user-ctx',
        dbPool,
        vectorCache,
        baseEmbedder
      })

    embedCalls = 0

    // 1. Clear project on command while keeping cwd & intent (0 OpenRouter calls when text unchanged)
    const patchCmdClear = await callMe('/v1/memory/me/records/cmd-ctx-1', {
      method: 'PATCH',
      body: JSON.stringify({
        scope: 'environment',
        context: { cwd: '/work/alpha', intent: 'build app', project: '' },
        command: 'bun run build',
        resolution: 'Builds bundle'
      })
    })
    expect(patchCmdClear.status).toBe(200)
    const cmdJson = (await patchCmdClear.json()) as Record<string, unknown>
    expect(cmdJson.scope).toBe('environment')
    expect(cmdJson.project).toBe('')
    expect(cmdJson.context).toEqual({ cwd: '/work/alpha', intent: 'build app', project: '' })
    expect(embedCalls).toBe(0)

    // 2. Empty context: {} is rejected with 400 (Bug #6b); explicit clearProject: true clears project on shared scope (0 OpenRouter calls)
    const rejectEmptyCtx = await callMe('/v1/memory/me/records/proc-ctx-1', {
      method: 'PATCH',
      body: JSON.stringify({
        scope: 'environment',
        context: {}
      })
    })
    expect(rejectEmptyCtx.status).toBe(400)

    const patchProcClear = await callMe('/v1/memory/me/records/proc-ctx-1', {
      method: 'PATCH',
      body: JSON.stringify({
        scope: 'environment',
        clearProject: true,
        project: '',
        name: 'restart service',
        verification: 'curl /health'
      })
    })
    expect(patchProcClear.status).toBe(200)
    const procClearedJson = (await patchProcClear.json()) as Record<string, unknown>
    expect(procClearedJson.scope).toBe('environment')
    expect(procClearedJson.project).toBe('')
    expect(procClearedJson.context).toEqual({})
    expect(embedCalls).toBe(0)

    // 3. Reassign procedure project to repo:beta -> updates SQLite memories.project and getStats().byProject
    const patchProcBeta = await callMe('/v1/memory/me/records/proc-ctx-1', {
      method: 'PATCH',
      body: JSON.stringify({
        scope: 'project',
        context: { project: 'repo:beta' }
      })
    })
    expect(patchProcBeta.status).toBe(200)
    const procBetaJson = (await patchProcBeta.json()) as Record<string, unknown>
    expect(procBetaJson.scope).toBe('project')
    expect(procBetaJson.project).toBe('repo:beta')
    expect(procBetaJson.context).toEqual({ project: 'repo:beta' })

    const dbRow = dbPool
      .getDb('user_ctx_patch')
      .query<{ project: string; scope: string }, [string]>('SELECT project, scope FROM memories WHERE id = ?')
      .get('proc-ctx-1')
    expect(dbRow).toEqual({ project: 'repo:beta', scope: 'project' })

    const statsRes = await callMe('/v1/memory/me/stats')
    expect(statsRes.status).toBe(200)
    const statsJson = (await statsRes.json()) as { byProject: Record<string, number> }
    expect(statsJson.byProject['repo:beta']).toBe(1)
    expect(statsJson.byProject['repo:alpha']).toBeUndefined()
    expect(embedCalls).toBe(0)

    // 4. Invalid context shapes still return 400
    for (const badCtx of ['bad', { unknown: 'x' }, { project: 123 }]) {
      const badRes = await callMe('/v1/memory/me/records/proc-ctx-1', {
        method: 'PATCH',
        body: JSON.stringify({ context: badCtx })
      })
      expect(badRes.status).toBe(400)
    }
  })

  it('safely clamps huge integer offset/limit query params (>= 2^63 / Infinity) without SQLITE_MISMATCH', async () => {
    const dir = makeTempDir()
    const dbPool = new NamespaceDbPool({ dataDir: dir })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM })
    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        return texts.map(() => new Float32Array(unitBasis(1)))
      }
    }

    const adapters = createNamespaceAdapters({
      namespace: 'user_huge_page',
      dbPool,
      vectorCache,
      embedder: baseEmbedder
    })

    await adapters.store.insert({
      id: 'huge-page-1',
      type: 'discovery',
      scope: 'project',
      project: 'repo:huge',
      what: 'SQLite WAL checkpointing ___exact_like_marker___',
      where: 'src/db.ts',
      evidence: 'Observed',
      confidence: 'verified',
      timestamp: 1000,
      embedding: unitBasis(1)
    })

    const callMe = (reqPath: string) =>
      handleMeRoute({
        req: new Request(`http://127.0.0.1${reqPath}`),
        url: new URL(`http://127.0.0.1${reqPath}`),
        namespace: 'user_huge_page',
        dbPool,
        vectorCache,
        baseEmbedder
      })

    // Huge integer offsets (>= 2^63 and > IEEE-754 finite range) clamp to MAX_SAFE_INTEGER and return 200 empty page
    for (const hugeOffset of ['9999999999999999999999999', '9'.repeat(400)]) {
      for (const path of [
        `/v1/memory/me/records?offset=${hugeOffset}`,
        `/v1/memory/me/records?limit=9999999999999999999999999&offset=${hugeOffset}`,
        `/v1/memory/me/records?q=checkpointing&offset=${hugeOffset}`,
        `/v1/memory/me/records?q=___&offset=${hugeOffset}`
      ]) {
        const res = await callMe(path)
        expect(res.status).toBe(200)
        const body = (await res.json()) as { records: unknown[]; total: number; namespace: string }
        expect(body.namespace).toBe('user_huge_page')
        expect(body.total).toBe(1)
        expect(body.records).toEqual([])
      }
    }

    // Negative huge offsets clamp to 0 and negative/overflow huge limits clamp to [1, 100]
    const negRes = await callMe(`/v1/memory/me/records?limit=-${'9'.repeat(400)}&offset=-${'9'.repeat(400)}`)
    expect(negRes.status).toBe(200)
    const negBody = (await negRes.json()) as { records: Array<{ id: string }>; total: number }
    expect(negBody.total).toBe(1)
    expect(negBody.records.map(r => r.id)).toEqual(['huge-page-1'])

    const hugePosLimitRes = await callMe(`/v1/memory/me/records?limit=${'9'.repeat(400)}&offset=0`)
    expect(hugePosLimitRes.status).toBe(200)
    const hugePosLimitBody = (await hugePosLimitRes.json()) as { records: Array<{ id: string }>; total: number }
    expect(hugePosLimitBody.total).toBe(1)
    expect(hugePosLimitBody.records.map(r => r.id)).toEqual(['huge-page-1'])

    // Non-integer syntax still returns 400
    for (const badParam of ['1e25', 'Infinity', 'NaN', '1.5', 'abc']) {
      expect((await callMe(`/v1/memory/me/records?offset=${badParam}`)).status).toBe(400)
      expect((await callMe(`/v1/memory/me/records?limit=${badParam}`)).status).toBe(400)
    }
  })

  it('enforces SERVER_USER_EDITABLE_SETTING_KEYS allowlist, rejects editing/re-deprecating deprecated records, sanitizes errors, and rejects OpenRouter keys in settings body', async () => {
    const dir = makeTempDir()
    const dbPool = new NamespaceDbPool({ dataDir: dir })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM })

    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed() {
        throw new Error('upstream failed with sk-secret-user-key-999 at /home/cproxy/secret.db')
      }
    }

    const adapters = createNamespaceAdapters({
      namespace: 'user_sec_me',
      dbPool,
      vectorCache,
      embedder: baseEmbedder
    })

    await adapters.store.insert({
      id: 'sec-rec-1',
      type: 'discovery',
      scope: 'project',
      project: 'repo:app',
      what: 'Initial security test fact',
      where: 'src/auth.ts',
      evidence: 'verified',
      confidence: 'verified',
      timestamp: 1000,
      embedding: unitBasis(1)
    })

    const callMe = (reqPath: string, init?: RequestInit, apiKey?: string) =>
      handleMeRoute({
        req: new Request(`http://127.0.0.1${reqPath}`, init),
        url: new URL(`http://127.0.0.1${reqPath}`),
        namespace: 'user_sec_me',
        openRouterApiKey: apiKey,
        dbPool,
        vectorCache,
        baseEmbedder,
        clock: { now: () => 50_000 }
      })

    // 1. Disallowed model / maintenance / batch / unbounded timeout / key settings rejected with 400
    for (const disallowedPayload of [
      { extractionModel: 'claude-opus-5-5' },
      { maintenanceModel: 'claude-opus-5-5' },
      { autoMaintenanceIntervalHours: 1 },
      { enableHaikuRetrieval: true },
      { maxTranscriptChars: 10_000_000 },
      { globalPromotionBatchSize: 500 },
      { prePromptTimeoutMs: 60_000 },
      { openrouter_api_key: null, topK: 8 },
      { openRouterApiKey: 'sk-disallowed' }
    ]) {
      const res = await callMe('/v1/memory/me/settings', {
        method: 'PUT',
        body: JSON.stringify(disallowedPayload)
      })
      expect(res.status).toBe(400)
    }

    // Persisted settings remain untouched at defaults
    const currentSettings = adapters.settingsStore.loadSettings().settings
    expect(currentSettings.extractionModel).toBe('claude-sonnet-5-5')
    expect(currentSettings.enableHaikuRetrieval).toBe(false)
    expect(currentSettings.autoMaintenanceIntervalHours).toBe(24)

    // 2. PATCH error responses redact secrets and filesystem paths
    const errPatch = await callMe(
      '/v1/memory/me/records/sec-rec-1',
      { method: 'PATCH', body: JSON.stringify({ what: 'Trigger embed error' }) },
      'sk-secret-user-key-999'
    )
    expect(errPatch.status).toBe(502)
    const errText = JSON.stringify(await errPatch.json())
    expect(errText).not.toContain('sk-secret-user-key-999')
    expect(errText).not.toContain('/home/cproxy')

    // 3. Deprecate preserves metadata and rejects duplicate deprecate / PATCH on deprecated with 409
    const dep1 = await callMe('/v1/memory/me/records/sec-rec-1/deprecate', {
      method: 'POST',
      body: JSON.stringify({ reason: 'Original verified deprecation reason' })
    })
    expect(dep1.status).toBe(200)

    const dep2 = await callMe('/v1/memory/me/records/sec-rec-1/deprecate', {
      method: 'POST',
      body: JSON.stringify({ reason: 'Should not overwrite original reason' })
    })
    expect(dep2.status).toBe(409)
    expect((await adapters.store.getById('sec-rec-1'))?.deprecatedReason).toBe(
      'Original verified deprecation reason'
    )

    const patchDep = await callMe('/v1/memory/me/records/sec-rec-1', {
      method: 'PATCH',
      body: JSON.stringify({ scope: 'global' })
    })
    expect(patchDep.status).toBe(409)
  })

  it('normalizes project edits via normalizePortableProject and rejects empty project on scope: project (Bug #6)', async () => {
    const dir = makeTempDir()
    const dbPool = new NamespaceDbPool({ dataDir: dir })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM })

    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        return texts.map(() => new Float32Array(unitBasis(9)))
      }
    }

    const adapters = createNamespaceAdapters({
      namespace: 'user_norm_me',
      dbPool,
      vectorCache,
      embedder: baseEmbedder
    })

    await adapters.store.insert({
      id: 'norm-rec-1',
      type: 'discovery',
      scope: 'project',
      project: 'repo:orig',
      what: 'Project normalization discovery',
      where: 'src/app.ts',
      evidence: 'verified',
      confidence: 'verified',
      timestamp: 1000,
      embedding: unitBasis(9)
    })
    await adapters.store.insert({
      id: 'norm-global-1',
      type: 'discovery',
      scope: 'global',
      project: '',
      what: 'Global record without project',
      where: 'docs/global.md',
      evidence: 'verified',
      confidence: 'verified',
      timestamp: 2000,
      embedding: unitBasis(10)
    })

    const callMe = (reqPath: string, init?: RequestInit) =>
      handleMeRoute({
        req: new Request(`http://127.0.0.1${reqPath}`, init),
        url: new URL(`http://127.0.0.1${reqPath}`),
        namespace: 'user_norm_me',
        openRouterApiKey: 'sk-norm',
        dbPool,
        vectorCache,
        baseEmbedder
      })

    // 1. Filesystem path "/home/me/app" normalizes to "repo:app"
    const patchPath = await callMe('/v1/memory/me/records/norm-rec-1', {
      method: 'PATCH',
      body: JSON.stringify({ project: '/home/me/app' })
    })
    expect(patchPath.status).toBe(200)
    expect(((await patchPath.json()) as Record<string, unknown>).project).toBe('repo:app')
    expect((await adapters.store.getById('norm-rec-1'))?.project).toBe('repo:app')

    // 2. Bare name "app" normalizes to "repo:app"
    const patchBare = await callMe('/v1/memory/me/records/norm-rec-1', {
      method: 'PATCH',
      body: JSON.stringify({ project: 'dashboard' })
    })
    expect(patchBare.status).toBe(200)
    expect(((await patchBare.json()) as Record<string, unknown>).project).toBe('repo:dashboard')
    expect((await adapters.store.getById('norm-rec-1'))?.project).toBe('repo:dashboard')

    // 3. Reject empty or catch-all project when scope is 'project'
    const rejectEmptyScope = await callMe('/v1/memory/me/records/norm-global-1', {
      method: 'PATCH',
      body: JSON.stringify({ scope: 'project' })
    })
    expect(rejectEmptyScope.status).toBe(400)

    const rejectEmptyProj = await callMe('/v1/memory/me/records/norm-rec-1', {
      method: 'PATCH',
      body: JSON.stringify({ scope: 'project', project: '' })
    })
    expect(rejectEmptyProj.status).toBe(400)

    const rejectCatchAll = await callMe('/v1/memory/me/records/norm-rec-1', {
      method: 'PATCH',
      body: JSON.stringify({ scope: 'project', project: '/home/me' })
    })
    expect(rejectCatchAll.status).toBe(400)
    expect((await adapters.store.getById('norm-rec-1'))?.project).toBe('repo:dashboard')
  })
})
