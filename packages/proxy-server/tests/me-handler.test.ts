import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'bun:test'
import {
  DAY_MS,
  DEFAULT_SERVER_EMBEDDING_DIM,
  type CommandRecord,
  type DiscoveryRecord,
  type EmbeddingClient,
  type ErrorRecord,
  type ExtractionRun,
  type LlmCompletionRequest,
  type LlmCompletionResponse,
  type LlmTransport,
  type MaintenanceRun
} from '@claude-memory/core'
import { loadProxyServerConfig } from '../src/config.js'
import { NamespaceDbPool } from '../src/db.js'
import { handleMeRoute } from '../src/me-handler.js'
import { createOpenRouterEmbedder } from '../src/openrouter-embed.js'
import { createSidecarServer, type MemorySidecarServer } from '../src/server.js'
import {
  applyAutoSessionVerdicts,
  recordExtractionInSessionHistory,
  recordObservedSessionActivity,
  recordSessionInjectionEvent
} from '../src/sqlite-analytics.js'
import {
  SqliteExtractionRunStore,
  SqliteMaintenanceRunStore,
  createNamespaceAdapters
} from '../src/store-adapter.js'
import { VectorIndexCache } from '../src/vector-index.js'

const tempDirs: string[] = []
const pools: NamespaceDbPool[] = []
const runningServers: MemorySidecarServer[] = []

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

afterEach(async () => {
  while (runningServers.length > 0) {
    await runningServers.pop()!.stop()
  }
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
    expect(patchedJson.createdAt).toBe(5000)
    expect(patchedJson.observedAt).toBe(5000)
    expect(typeof patchedJson.updatedAt).toBe('number')
    expect(patchedJson.updatedAt as number).toBeGreaterThan(5000)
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
      { extractionModel: 'claude-opus-5-6' },
      { maintenanceModel: 'claude-opus-5-6' },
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
    expect(currentSettings.extractionModel).toBe('claude-sonnet-5-6')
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

  it('upgrades GET /v1/memory/me/records with project filter, sort (recent|helpful|retrieved), and projects[]', async () => {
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
      namespace: 'user_rec_upgrade',
      dbPool,
      vectorCache,
      embedder: baseEmbedder
    })

    await adapters.store.insert({
      id: 'r-helpful',
      type: 'discovery',
      scope: 'project',
      project: 'repo:alpha',
      what: 'Alpha highest helpfulness ratio',
      where: 'a.ts',
      evidence: 'verified',
      confidence: 'verified',
      timestamp: 1000,
      retrievalCount: 10,
      usageCount: 9,
      embedding: unitBasis(1)
    })
    await adapters.store.insert({
      id: 'r-retrieved',
      type: 'discovery',
      scope: 'project',
      project: 'repo:beta',
      what: 'Beta most retrieved record',
      where: 'b.ts',
      evidence: 'verified',
      confidence: 'verified',
      timestamp: 2000,
      retrievalCount: 30,
      usageCount: 3,
      embedding: unitBasis(2)
    })
    await adapters.store.insert({
      id: 'r-newest',
      type: 'command',
      scope: 'global',
      project: '',
      command: 'bun test',
      exitCode: 0,
      outcome: 'success',
      context: { project: '', cwd: '', intent: 'test' },
      timestamp: 3000,
      retrievalCount: 0,
      usageCount: 0,
      embedding: unitBasis(3)
    })

    const callMe = (reqPath: string) =>
      handleMeRoute({
        req: new Request(`http://127.0.0.1${reqPath}`),
        url: new URL(`http://127.0.0.1${reqPath}`),
        namespace: 'user_rec_upgrade',
        dbPool,
        vectorCache,
        baseEmbedder
      })

    const recentRes = await callMe('/v1/memory/me/records?sort=recent')
    expect(recentRes.status).toBe(200)
    expect(recentRes.headers.get('cache-control')).toBe('no-store')
    const recentBody = (await recentRes.json()) as {
      records: Array<Record<string, unknown>>
      total: number
      namespace: string
      projects: string[]
    }
    expect(recentBody.namespace).toBe('user_rec_upgrade')
    expect(recentBody.total).toBe(3)
    expect(recentBody.projects).toEqual(['repo:alpha', 'repo:beta'])
    expect(recentBody.records.map(r => r.id)).toEqual(['r-newest', 'r-retrieved', 'r-helpful'])
    expect(recentBody.records.every(r => r.embedding === undefined)).toBe(true)

    const helpfulBody = (await (await callMe('/v1/memory/me/records?sort=helpful')).json()) as {
      records: Array<{ id: string }>
    }
    expect(helpfulBody.records.map(r => r.id)).toEqual(['r-helpful', 'r-retrieved', 'r-newest'])

    const retrievedBody = (await (await callMe('/v1/memory/me/records?sort=retrieved')).json()) as {
      records: Array<{ id: string }>
    }
    expect(retrievedBody.records.map(r => r.id)).toEqual(['r-retrieved', 'r-helpful', 'r-newest'])

    const projBody = (await (await callMe('/v1/memory/me/records?project=repo:alpha')).json()) as {
      records: Array<{ id: string }>
      total: number
      projects: string[]
    }
    expect(projBody.total).toBe(1)
    expect(projBody.records.map(r => r.id)).toEqual(['r-helpful'])
    expect(projBody.projects).toEqual(['repo:alpha', 'repo:beta'])

    const badSort = await callMe('/v1/memory/me/records?sort=invalid_sort')
    expect(badSort.status).toBe(400)
    expect(badSort.headers.get('cache-control')).toBe('no-store')
  })

  it('serves GET /v1/memory/me/overview with days clamping, KPIs, strict input+output tokens, and health callbacks', async () => {
    const dir = makeTempDir()
    const now = Date.UTC(2026, 10, 25, 14, 0, 0)
    const clock = { now: () => now }
    const dbPool = new NamespaceDbPool({ dataDir: dir, clock })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM, clock })
    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        return texts.map(() => new Float32Array(unitBasis(2)))
      }
    }

    const nsA = createNamespaceAdapters({
      namespace: 'user_ov_a',
      dbPool,
      vectorCache,
      embedder: baseEmbedder,
      clock
    })
    const nsB = createNamespaceAdapters({
      namespace: 'user_ov_b',
      dbPool,
      vectorCache,
      embedder: baseEmbedder,
      clock
    })

    await nsA.store.insert({
      id: 'ov-mem-1',
      type: 'discovery',
      scope: 'project',
      project: 'repo:app',
      what: 'Enable WAL mode for concurrency',
      where: 'db.ts',
      evidence: 'verified',
      confidence: 'verified',
      timestamp: now - 2 * DAY_MS,
      retrievalCount: 5,
      usageCount: 4,
      lastUsed: now - 1000,
      embedding: unitBasis(2)
    })
    await nsB.store.insert({
      id: 'ov-mem-secret-b',
      type: 'discovery',
      scope: 'project',
      project: 'repo:secret',
      what: 'Tenant B secret discovery',
      where: 'b.ts',
      evidence: 'verified',
      confidence: 'verified',
      timestamp: now - 1000,
      embedding: unitBasis(2)
    })

    const dbA = dbPool.getDb('user_ov_a')
    recordSessionInjectionEvent(dbA, {
      sessionId: 'sess-ov-1',
      provider: 'anthropic',
      compactionEpoch: 0,
      project: 'repo:app',
      kind: 'prompt',
      status: 'injected',
      pipeline: 'stage2-rerank',
      triggerPreview: 'How does WAL concurrency work?',
      injectedCount: 1,
      contextChars: 180,
      totalMs: 210,
      matches: [{ id: 'ov-mem-1', type: 'discovery', snippet: 'Enable WAL mode', similarity: 0.88, score: 0.9 }],
      nowMs: now - 60_000
    })
    nsA.tokenUsage.record({
      timestamp: now - 30_000,
      source: 'extraction',
      model: 'claude-sonnet-5-5',
      sessionId: 'sess-ov-1',
      inputTokens: 10_000,
      outputTokens: 2_000,
      cacheCreationInputTokens: 3_000,
      cacheReadInputTokens: 6_000
    })

    const callMe = (reqPath: string) =>
      handleMeRoute({
        req: new Request(`http://127.0.0.1${reqPath}`),
        url: new URL(`http://127.0.0.1${reqPath}`),
        namespace: 'user_ov_a',
        dbPool,
        vectorCache,
        baseEmbedder,
        getInProgressExtractionCount: (ns) => (ns === 'user_ov_a' ? 2 : 99),
        isMaintenanceRunning: (ns) => ns === 'user_ov_a',
        clock
      })

    // Default days=30
    const resDefault = await callMe('/v1/memory/me/overview')
    expect(resDefault.status).toBe(200)
    expect(resDefault.headers.get('cache-control')).toBe('no-store')
    const body = (await resDefault.json()) as {
      namespace: string
      days: number
      kpis: {
        activeMemories: number
        injectionsInWindow: number
        tokensInWindow: {
          inputTokens: number
          outputTokens: number
          totalTokens: number
          cacheReadInputTokens: number
          cacheCreationInputTokens: number
        }
      }
      timeseries: unknown[]
      health: {
        inProgressExtractions: number
        maintenanceRunning: boolean
        autoInject: boolean
        autoExtract: boolean
      }
    }
    expect(body.namespace).toBe('user_ov_a')
    expect(body.days).toBe(30)
    expect(body.timeseries.length).toBe(30)
    expect(body.kpis.activeMemories).toBe(1)
    expect(body.kpis.injectionsInWindow).toBe(1)
    // Strict input + output ONLY (never double-counting cache tokens)
    expect(body.kpis.tokensInWindow).toEqual({
      inputTokens: 10_000,
      outputTokens: 2_000,
      totalTokens: 12_000,
      cacheReadInputTokens: 6_000,
      cacheCreationInputTokens: 3_000
    })
    expect(body.health.inProgressExtractions).toBe(2)
    expect(body.health.maintenanceRunning).toBe(true)
    expect(JSON.stringify(body)).not.toContain('ov-mem-secret-b')

    // Days clamping: 2 -> 7, 180 -> 90, non-int -> 400
    const resMin = await callMe('/v1/memory/me/overview?days=2')
    expect(resMin.status).toBe(200)
    expect(((await resMin.json()) as { days: number }).days).toBe(7)

    const resMax = await callMe('/v1/memory/me/overview?days=180')
    expect(resMax.status).toBe(200)
    expect(((await resMax.json()) as { days: number }).days).toBe(90)

    const resBadDays = await callMe('/v1/memory/me/overview?days=abc')
    expect(resBadDays.status).toBe(400)
    expect(resBadDays.headers.get('cache-control')).toBe('no-store')
  })

  it('serves /sessions, /sessions/:sessionId, and POST /sessions/:sessionId/verdicts roundtrip (helpful -> unhelpful -> null clear, ambiguity, 404/400)', async () => {
    const dir = makeTempDir()
    const now = 1_764_000_000_000
    const clock = { now: () => now }
    const dbPool = new NamespaceDbPool({ dataDir: dir, clock })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM, clock })
    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        return texts.map(() => new Float32Array(unitBasis(4)))
      }
    }

    const adapters = createNamespaceAdapters({
      namespace: 'user_sess',
      dbPool,
      vectorCache,
      embedder: baseEmbedder,
      clock
    })
    const db = dbPool.getDb('user_sess')

    await adapters.store.insert({
      id: 'mem-s1',
      type: 'discovery',
      scope: 'project',
      project: 'repo:alpha',
      what: 'SQLite WAL checkpointing discovery',
      where: 'db.ts',
      evidence: 'verified',
      confidence: 'verified',
      timestamp: now - 10_000,
      retrievalCount: 2,
      usageCount: 0,
      sourceSessionId: 'sess-cc-1',
      embedding: unitBasis(4)
    })

    // Seed Anthropic active session with injection + extraction
    recordObservedSessionActivity(db, {
      sessionId: 'sess-cc-1',
      provider: 'anthropic',
      project: 'repo:alpha',
      cwd: '/work/alpha',
      userTurnDelta: 4,
      firstPromptCandidate: 'Debug WAL locking in alpha',
      nowMs: now - 5_000
    })
    recordSessionInjectionEvent(db, {
      sessionId: 'sess-cc-1',
      provider: 'anthropic',
      compactionEpoch: 0,
      project: 'repo:alpha',
      cwd: '/work/alpha',
      kind: 'prompt',
      status: 'injected',
      pipeline: 'stage2-rerank',
      triggerPreview: 'Debug WAL locking in alpha',
      injectedCount: 1,
      contextChars: 140,
      totalMs: 110,
      matches: [{ id: 'mem-s1', type: 'discovery', snippet: 'SQLite WAL checkpointing', similarity: 0.91, score: 0.93, keywordMatch: true }],
      nowMs: now - 4_000
    })
    recordExtractionInSessionHistory(db, {
      sessionId: 'sess-cc-1',
      provider: 'anthropic',
      project: 'repo:alpha',
      extractedCountDelta: 1,
      timestamp: now - 3_000,
      succeeded: true
    })
    // Set automated autoVerdict='helpful' so we can verify null-clear fallback!
    applyAutoSessionVerdicts({
      db,
      store: adapters.store,
      sessionId: 'sess-cc-1',
      provider: 'anthropic',
      project: 'repo:alpha',
      memories: [{ id: 'mem-s1', snippet: 'SQLite WAL checkpointing', injectedAt: now - 4_000 }],
      helpfulIds: new Set(['mem-s1']),
      ratedAt: now - 3_000
    })
    db.run(
      `INSERT INTO active_sessions (session_id, provider, project, created_at, last_seen_at)
       VALUES ('sess-cc-1', 'anthropic', 'repo:alpha', ?, ?)`,
      now - 5_000,
      now - 2_000
    )

    // Seed Codex idle session (no injections, older)
    recordObservedSessionActivity(db, {
      sessionId: 'sess-cx-1',
      provider: 'openai',
      project: 'repo:beta',
      cwd: '/work/beta',
      userTurnDelta: 2,
      firstPromptCandidate: 'Review beta deployment script',
      nowMs: now - 10 * DAY_MS
    })

    const callMe = (reqPath: string, init?: RequestInit) =>
      handleMeRoute({
        req: new Request(`http://127.0.0.1${reqPath}`, init),
        url: new URL(`http://127.0.0.1${reqPath}`),
        namespace: 'user_sess',
        dbPool,
        vectorCache,
        baseEmbedder,
        clock
      })

    // 1. List sessions with various filters
    const listAllRes = await callMe('/v1/memory/me/sessions')
    expect(listAllRes.status).toBe(200)
    expect(listAllRes.headers.get('cache-control')).toBe('no-store')
    const listAll = (await listAllRes.json()) as {
      namespace: string
      total: number
      projects: string[]
      sessions: Array<{ sessionId: string; client: string; isActive: boolean }>
    }
    expect(listAll.namespace).toBe('user_sess')
    expect(listAll.total).toBe(2)
    expect(listAll.projects).toEqual(['repo:alpha', 'repo:beta'])
    expect(listAll.sessions.map(s => s.sessionId)).toEqual(['sess-cc-1', 'sess-cx-1'])

    const codexOnly = (await (await callMe('/v1/memory/me/sessions?client=codex&status=idle')).json()) as {
      total: number
      sessions: Array<{ sessionId: string; client: string }>
    }
    expect(codexOnly.total).toBe(1)
    expect(codexOnly.sessions[0]!.sessionId).toBe('sess-cx-1')
    expect(codexOnly.sessions[0]!.client).toBe('codex')

    const activeInjected = (await (await callMe(
      '/v1/memory/me/sessions?status=active&hasInjections=1&hasExtractions=1&days=7&project=repo:alpha&sort=helpful&q=WAL'
    )).json()) as { total: number; sessions: Array<{ sessionId: string }> }
    expect(activeInjected.total).toBe(1)
    expect(activeInjected.sessions[0]!.sessionId).toBe('sess-cc-1')

    // Invalid session list query params -> 400
    for (const badQs of [
      '?client=invalid',
      '?status=invalid',
      '?sort=invalid',
      '?days=0',
      '?days=-3',
      '?days=nope',
      '?hasInjections=maybe',
      '?hasExtractions=maybe',
      '?limit=abc',
      '?offset=1.5'
    ]) {
      const badRes = await callMe(`/v1/memory/me/sessions${badQs}`)
      expect(badRes.status).toBe(400)
      expect(badRes.headers.get('cache-control')).toBe('no-store')
    }

    // 2. Session detail
    const detailRes = await callMe('/v1/memory/me/sessions/sess-cc-1?provider=anthropic')
    expect(detailRes.status).toBe(200)
    expect(detailRes.headers.get('cache-control')).toBe('no-store')
    const detail = (await detailRes.json()) as {
      namespace: string
      session: { sessionId: string; helpfulCount: number; unhelpfulCount: number }
      injectedMemories: Array<{ memoryId: string; autoVerdict: string | null; userVerdict: string | null; effectiveVerdict: string | null }>
      extractedRecords: Array<{ relation: string; record: Record<string, unknown> }>
    }
    expect(detail.namespace).toBe('user_sess')
    expect(detail.session.sessionId).toBe('sess-cc-1')
    expect(detail.injectedMemories[0]!.autoVerdict).toBe('helpful')
    expect(detail.injectedMemories[0]!.effectiveVerdict).toBe('helpful')
    expect(detail.extractedRecords.length).toBe(1)
    expect(detail.extractedRecords[0]!.record.embedding).toBeUndefined()

    // Missing session -> 404, invalid provider/sessionId -> 400
    expect((await callMe('/v1/memory/me/sessions/nonexistent')).status).toBe(404)
    expect((await callMe('/v1/memory/me/sessions/sess-cc-1?provider=openai')).status).toBe(404)
    expect((await callMe('/v1/memory/me/sessions/sess-cc-1?provider=bogus')).status).toBe(400)
    expect((await callMe('/v1/memory/me/sessions/bad%2fsess')).status).toBe(400)

    // 3. Manual verdict roundtrip: starts with auto='helpful' (usageCount=1)
    //    a) Explicit helpful -> idempotent (usageCount stays 1)
    const vHelpful = await callMe('/v1/memory/me/sessions/sess-cc-1/verdicts', {
      method: 'POST',
      body: JSON.stringify({ memoryId: 'mem-s1', verdict: 'helpful' })
    })
    expect(vHelpful.status).toBe(200)
    expect(vHelpful.headers.get('cache-control')).toBe('no-store')
    const vhJson = (await vHelpful.json()) as {
      ok: boolean
      autoVerdict: string | null
      userVerdict: string | null
      effectiveVerdict: string | null
      sessionCounts: { helpfulCount: number; unhelpfulCount: number; ratedCount: number }
      recordStats: { usageCount: number } | null
    }
    expect(vhJson.ok).toBe(true)
    expect(vhJson.autoVerdict).toBe('helpful')
    expect(vhJson.userVerdict).toBe('helpful')
    expect(vhJson.effectiveVerdict).toBe('helpful')
    expect(vhJson.recordStats?.usageCount).toBe(1)

    //    b) Flip to unhelpful -> decrements usageCount to 0 and updates sessionCounts
    const vUnhelpful = await callMe('/v1/memory/me/sessions/sess-cc-1/verdicts', {
      method: 'POST',
      body: JSON.stringify({ memoryId: 'mem-s1', verdict: 'unhelpful' })
    })
    expect(vUnhelpful.status).toBe(200)
    const vuJson = (await vUnhelpful.json()) as typeof vhJson
    expect(vuJson.userVerdict).toBe('unhelpful')
    expect(vuJson.effectiveVerdict).toBe('unhelpful')
    expect(vuJson.recordStats?.usageCount).toBe(0)
    expect(vuJson.sessionCounts).toEqual({ helpfulCount: 0, unhelpfulCount: 1, ratedCount: 1 })

    //    c) Clear with verdict: null -> falls back to autoVerdict='helpful', increments usageCount back to 1
    const vClear = await callMe('/v1/memory/me/sessions/sess-cc-1/verdicts', {
      method: 'POST',
      body: JSON.stringify({ memoryId: 'mem-s1', verdict: null })
    })
    expect(vClear.status).toBe(200)
    const vcJson = (await vClear.json()) as typeof vhJson
    expect(vcJson.autoVerdict).toBe('helpful')
    expect(vcJson.userVerdict).toBeNull()
    expect(vcJson.effectiveVerdict).toBe('helpful')
    expect(vcJson.recordStats?.usageCount).toBe(1)
    expect(vcJson.sessionCounts).toEqual({ helpfulCount: 1, unhelpfulCount: 0, ratedCount: 1 })

    //    d) Validation & error mapping (400 invalid inputs, 404 not_found, 400 ambiguous_provider)
    for (const badBody of [
      { memoryId: '', verdict: 'helpful' },
      { memoryId: 'mem-s1', verdict: 'invalid' },
      { memoryId: 'mem-s1' },
      { memoryId: 'mem-s1', verdict: 'helpful', provider: 'bogus' },
      { verdict: 'helpful' }
    ]) {
      const r = await callMe('/v1/memory/me/sessions/sess-cc-1/verdicts', {
        method: 'POST',
        body: JSON.stringify(badBody)
      })
      expect(r.status).toBe(400)
      expect(r.headers.get('cache-control')).toBe('no-store')
    }

    const notFoundVerdict = await callMe('/v1/memory/me/sessions/sess-cc-1/verdicts', {
      method: 'POST',
      body: JSON.stringify({ memoryId: 'nonexistent-mem', verdict: 'helpful' })
    })
    expect(notFoundVerdict.status).toBe(404)

    // Add same sessionId + memoryId under openai to trigger ambiguous_provider -> 400
    recordSessionInjectionEvent(db, {
      sessionId: 'sess-cc-1',
      provider: 'openai',
      compactionEpoch: 0,
      project: 'repo:alpha',
      kind: 'prompt',
      status: 'injected',
      pipeline: 'legacy',
      triggerPreview: 'Codex overlap turn',
      injectedCount: 1,
      contextChars: 80,
      totalMs: 40,
      matches: [{ id: 'mem-s1', type: 'discovery', snippet: 'SQLite WAL', similarity: 0.85, score: 0.86 }],
      nowMs: now - 100
    })
    const ambigRes = await callMe('/v1/memory/me/sessions/sess-cc-1/verdicts', {
      method: 'POST',
      body: JSON.stringify({ memoryId: 'mem-s1', verdict: 'helpful' })
    })
    expect(ambigRes.status).toBe(400)

    const disambigRes = await callMe('/v1/memory/me/sessions/sess-cc-1/verdicts', {
      method: 'POST',
      body: JSON.stringify({ memoryId: 'mem-s1', provider: 'openai', verdict: 'helpful' })
    })
    expect(disambigRes.status).toBe(200)
    expect(((await disambigRes.json()) as { provider: string }).provider).toBe('openai')
  })

  it('serves /extractions, /extractions/:runId, and /maintenance with filters, callbacks, and 400/404 checks', async () => {
    const dir = makeTempDir()
    const now = 1_764_000_000_000
    const clock = { now: () => now }
    const dbPool = new NamespaceDbPool({ dataDir: dir, clock })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM, clock })
    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        return texts.map(() => new Float32Array(unitBasis(5)))
      }
    }

    const adapters = createNamespaceAdapters({
      namespace: 'user_act',
      dbPool,
      vectorCache,
      embedder: baseEmbedder,
      clock
    })
    await adapters.store.insert({
      id: 'ext-rec-1',
      type: 'discovery',
      scope: 'project',
      project: 'repo:app',
      what: 'Extracted durable fact',
      where: 'src/app.ts',
      evidence: 'verified',
      confidence: 'verified',
      timestamp: now - 1000,
      embedding: unitBasis(5)
    })

    const extStore = new SqliteExtractionRunStore({ namespace: 'user_act', dbPool, clock })
    const runCompleted: ExtractionRun = {
      runId: 'run-ok-1',
      sessionId: 'sess-act-1',
      transcriptPath: '',
      timestamp: now - 2_000,
      recordCount: 1,
      parseErrorCount: 0,
      extractedRecordIds: ['ext-rec-1'],
      duration: 600,
      firstPrompt: 'Build activity panel',
      tokenUsage: {
        inputTokens: 5_000,
        outputTokens: 600,
        cacheCreationInputTokens: 1_000,
        cacheReadInputTokens: 2_500
      }
    }
    const runFailed: ExtractionRun = {
      runId: 'run-fail-1',
      sessionId: 'sess-act-2',
      transcriptPath: '',
      timestamp: now - 20 * DAY_MS,
      recordCount: 0,
      parseErrorCount: 0,
      extractedRecordIds: [],
      duration: 250,
      error: { kind: 'api_error', status: 500, message: 'upstream error' }
    }
    extStore.saveRun(runCompleted, { provider: 'anthropic', project: 'repo:app' })
    extStore.saveRun(runFailed, { provider: 'openai', project: 'repo:beta' })

    const maintStore = new SqliteMaintenanceRunStore({ namespace: 'user_act', dbPool, clock })
    const maintRun: MaintenanceRun = {
      runId: 'maint-act-1',
      timestamp: now - 5_000,
      dryRun: false,
      trigger: 'auto',
      operations: ['stale-check'],
      results: [
        {
          operation: 'stale-check',
          dryRun: false,
          actions: [],
          summary: { checked: 1 },
          candidates: [],
          duration: 42
        }
      ],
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
      duration: 42,
      hasErrors: false
    }
    maintStore.saveRun(maintRun)

    const callMe = (reqPath: string, overrides: Partial<{ autoMaintenanceIntervalHours: number }> = {}) =>
      handleMeRoute({
        req: new Request(`http://127.0.0.1${reqPath}`),
        url: new URL(`http://127.0.0.1${reqPath}`),
        namespace: 'user_act',
        dbPool,
        vectorCache,
        baseEmbedder,
        getInProgressExtractionCount: () => 3,
        isMaintenanceRunning: () => true,
        ...overrides,
        clock
      })

    // 1. Extractions list + filters
    const extListRes = await callMe('/v1/memory/me/extractions')
    expect(extListRes.status).toBe(200)
    expect(extListRes.headers.get('cache-control')).toBe('no-store')
    const extList = (await extListRes.json()) as {
      namespace: string
      total: number
      inProgressCount: number
      summary: { totalTokens: number }
      runs: Array<{ runId: string; status: string }>
    }
    expect(extList.namespace).toBe('user_act')
    expect(extList.total).toBe(2)
    expect(extList.inProgressCount).toBe(3)
    expect(extList.summary.totalTokens).toBe(5_600) // input + output only

    const extFiltered = (await (await callMe('/v1/memory/me/extractions?sessionId=sess-act-1&status=completed&days=7')).json()) as {
      total: number
      runs: Array<{ runId: string }>
    }
    expect(extFiltered.total).toBe(1)
    expect(extFiltered.runs[0]!.runId).toBe('run-ok-1')

    expect((await callMe('/v1/memory/me/extractions?status=bogus')).status).toBe(400)
    expect((await callMe('/v1/memory/me/extractions?days=-1')).status).toBe(400)

    // 2. Extraction detail + sanitized records + 404/400
    const extDetailRes = await callMe('/v1/memory/me/extractions/run-ok-1')
    expect(extDetailRes.status).toBe(200)
    expect(extDetailRes.headers.get('cache-control')).toBe('no-store')
    const extDetail = (await extDetailRes.json()) as {
      namespace: string
      run: { runId: string; extractedRecordIds: string[] }
      records: Array<Record<string, unknown>>
    }
    expect(extDetail.run.runId).toBe('run-ok-1')
    expect(extDetail.records.length).toBe(1)
    expect(extDetail.records[0]!.id).toBe('ext-rec-1')
    expect(extDetail.records[0]!.embedding).toBeUndefined()

    expect((await callMe('/v1/memory/me/extractions/missing-run')).status).toBe(404)
    expect((await callMe('/v1/memory/me/extractions/bad%2frun')).status).toBe(400)

    // 3. Maintenance list + limit clamping + autoMaintenanceIntervalHours default & override
    const maintRes = await callMe('/v1/memory/me/maintenance?limit=999&offset=0')
    expect(maintRes.status).toBe(200)
    expect(maintRes.headers.get('cache-control')).toBe('no-store')
    const maintBody = (await maintRes.json()) as {
      namespace: string
      total: number
      limit: number
      running: boolean
      autoMaintenanceIntervalHours: number
      lastRunAt: number | null
      runs: Array<{ runId: string }>
    }
    expect(maintBody.namespace).toBe('user_act')
    expect(maintBody.total).toBe(1)
    expect(maintBody.limit).toBe(50)
    expect(maintBody.running).toBe(true)
    expect(maintBody.autoMaintenanceIntervalHours).toBe(24)
    expect(maintBody.lastRunAt).toBe(now - 5_000)
    expect(maintBody.runs.map(r => r.runId)).toEqual(['maint-act-1'])

    const maintOverride = (await (await callMe('/v1/memory/me/maintenance', { autoMaintenanceIntervalHours: 6 })).json()) as {
      autoMaintenanceIntervalHours: number
    }
    expect(maintOverride.autoMaintenanceIntervalHours).toBe(6)
    expect((await callMe('/v1/memory/me/maintenance?limit=nope')).status).toBe(400)
  })

  it('runs read-only dry-run POST /v1/memory/me/simulate (422 without key, zero DB writes, settings allowlist, near-misses, sanitized records)', async () => {
    const dir = makeTempDir()
    const now = 1_764_000_000_000
    const clock = { now: () => now }
    const dbPool = new NamespaceDbPool({ dataDir: dir, clock })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM, clock })

    // Vector embedder: returns basis 10 (exact match to rec-sim-hit, orthogonal to rec-sim-miss)
    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        return texts.map(() => new Float32Array(unitBasis(10)))
      }
    }

    // Reranker selects only candidate 0, making candidate 1 a rerank_abstained near-miss!
    let llmCalls = 0
    const mockLlm: LlmTransport = {
      async complete(request: LlmCompletionRequest): Promise<LlmCompletionResponse> {
        llmCalls += 1
        const toolName = request.tools?.[0]?.name
        if (toolName === 'emit_reranked_memories') {
          return {
            toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [0] } },
            usage: { inputTokens: 120, outputTokens: 20, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
          }
        }
        return {
          text: 'ok',
          usage: { inputTokens: 5, outputTokens: 2, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
        }
      }
    }

    const adapters = createNamespaceAdapters({
      namespace: 'user_sim',
      dbPool,
      vectorCache,
      embedder: baseEmbedder,
      clock
    })
    const recHit: DiscoveryRecord = {
      id: 'rec-sim-hit',
      type: 'discovery',
      scope: 'project',
      project: 'repo:simapp',
      what: 'Configure SQLITE_BUSY busy_timeout=5000 for bun:sqlite writers',
      where: 'src/db.ts',
      evidence: 'Measured zero lock errors under concurrency',
      confidence: 'verified',
      timestamp: now - 10_000,
      embedding: unitBasis(10)
    }
    const recNearMiss: ErrorRecord = {
      id: 'rec-sim-nearmiss',
      type: 'error',
      scope: 'project',
      project: 'repo:simapp',
      errorText: 'SQLITE_BUSY secondary lock warning in bun:sqlite WAL',
      errorType: 'SQLITE_BUSY',
      resolution: 'Increase busy_timeout and keep transactions short',
      context: { project: 'repo:simapp', tool: 'bun' },
      timestamp: now - 9_000,
      embedding: unitBasis(10)
    }
    const recOtherProj: CommandRecord = {
      id: 'rec-sim-otherproj',
      type: 'command',
      scope: 'project',
      project: 'repo:unrelated',
      command: 'cargo build --release',
      exitCode: 0,
      outcome: 'success',
      context: { project: 'repo:unrelated', cwd: '/work/other', intent: 'build' },
      timestamp: now - 8_000,
      embedding: unitBasis(10)
    }
    await adapters.store.insert(recHit)
    await adapters.store.insert(recNearMiss)
    await adapters.store.insert(recOtherProj)

    const callSim = (body: unknown, apiKey?: string, llm: LlmTransport | null = mockLlm) =>
      handleMeRoute({
        req: new Request('http://127.0.0.1/v1/memory/me/simulate', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify(body)
        }),
        url: new URL('http://127.0.0.1/v1/memory/me/simulate'),
        namespace: 'user_sim',
        openRouterApiKey: apiKey,
        dbPool,
        vectorCache,
        baseEmbedder,
        llm: llm ?? undefined,
        clock
      })

    // 1. Missing OpenRouter key -> 422
    const noKeyRes = await callSim({ prompt: 'SQLITE_BUSY busy_timeout in bun:sqlite' }, undefined)
    expect(noKeyRes.status).toBe(422)
    expect(noKeyRes.headers.get('cache-control')).toBe('no-store')

    // 2. Prompt & settings validation -> 400
    expect((await callSim({ prompt: '' }, 'sk-sim')).status).toBe(400)
    expect((await callSim({ prompt: '   ' }, 'sk-sim')).status).toBe(400)
    expect((await callSim({ prompt: 'a'.repeat(4001) }, 'sk-sim')).status).toBe(400)
    expect((await callSim({ prompt: 'valid prompt', project: 123 }, 'sk-sim')).status).toBe(400)
    expect((await callSim({ prompt: 'valid prompt', diagnostic: 'yes' }, 'sk-sim')).status).toBe(400)
    expect((await callSim({ prompt: 'valid prompt', settings: 'bad' }, 'sk-sim')).status).toBe(400)

    // Disallowed settings rejected strictly via filterServerUserEditableSettings
    for (const badSettings of [
      { extractionModel: 'claude-opus-5-5' },
      { enableHaikuRetrieval: true },
      { prePromptTimeoutMs: 60_000 },
      { openRouterApiKey: 'sk-leak' },
      { minSemanticSimilarity: 2.5 },
      { topK: 999 }
    ]) {
      const badSetRes = await callSim(
        { prompt: 'SQLITE_BUSY busy_timeout', settings: badSettings },
        'sk-sim'
      )
      expect(badSetRes.status).toBe(400)
      expect(badSetRes.headers.get('cache-control')).toBe('no-store')
    }

    // 3. Valid dry-run simulation with project + topK + minSemanticSimilarity overrides
    const simRes = await callSim(
      {
        prompt: 'Getting SQLITE_BUSY error when running bun test on bun:sqlite',
        project: 'repo:simapp',
        diagnostic: true,
        settings: { topK: 3, minSemanticSimilarity: 0.5 }
      },
      'sk-sim-secret-key'
    )
    expect(simRes.status).toBe(200)
    expect(simRes.headers.get('cache-control')).toBe('no-store')
    expect(llmCalls).toBe(1)

    const simBody = (await simRes.json()) as {
      namespace: string
      durationMs: number
      timedOut: boolean
      pipeline: string
      signals: { errors: string[]; commands: string[] }
      queryInfo: { semanticQuery: string; keywordQueries: string[]; effectivePrompt: string; haikuUsed: boolean } | null
      telemetry: Record<string, unknown> | null
      results: Array<{ record: Record<string, unknown>; score: number; similarity: number; keywordMatch: boolean }>
      injectedRecords: Array<Record<string, unknown>>
      nearMisses: Array<{ record: Record<string, unknown>; score: number; similarity: number; keywordMatch: boolean; exclusionReasons: Array<{ reason: string }> }>
      context: string | null
    }
    expect(simBody.namespace).toBe('user_sim')
    expect(typeof simBody.durationMs).toBe('number')
    expect(simBody.timedOut).toBe(false)
    expect(simBody.pipeline).toBe('stage2-rerank')
    expect(Array.isArray(simBody.signals.errors)).toBe(true)
    expect(Array.isArray(simBody.signals.commands)).toBe(true)
    expect(simBody.queryInfo).not.toBeNull()
    expect(simBody.queryInfo?.haikuUsed).toBe(true)
    expect(simBody.telemetry).not.toBeNull()
    expect(simBody.results.length).toBe(1)
    expect(simBody.injectedRecords.length).toBe(1)
    expect(simBody.nearMisses.length).toBe(1)
    expect(simBody.nearMisses[0]!.exclusionReasons.some(r => r.reason === 'rerank_abstained')).toBe(true)
    expect(simBody.context).toContain('<prior-knowledge>')

    // Project scoping excluded repo:unrelated, zero embedding blobs & zero API keys in payload
    const rawSimJson = JSON.stringify(simBody)
    expect(rawSimJson).not.toContain('rec-sim-otherproj')
    expect(rawSimJson).not.toContain('sk-sim-secret-key')
    expect(simBody.results.every(r => r.record.embedding === undefined)).toBe(true)
    expect(simBody.injectedRecords.every(r => r.embedding === undefined)).toBe(true)
    expect(simBody.nearMisses.every(nm => nm.record.embedding === undefined)).toBe(true)

    // 4. Verify ZERO DB / telemetry / event / token / settings writes occurred!
    const db = dbPool.getDb('user_sim')
    const countOf = (table: string): number =>
      db.query<{ c: number }, []>(`SELECT COUNT(*) AS c FROM ${table}`).get()!.c
    expect(countOf('retrieval_telemetry')).toBe(0)
    expect(countOf('retrieval_events')).toBe(0)
    expect(countOf('token_usage_events')).toBe(0)
    expect(countOf('session_history')).toBe(0)
    expect(countOf('session_injection_events')).toBe(0)
    expect(countOf('session_memory_verdicts')).toBe(0)
    expect(countOf('active_sessions')).toBe(0)
    expect(countOf('user_settings')).toBe(0)
    expect(adapters.settingsStore.loadSettings().topK).toBe(8) // unchanged default

    // 5. Stage-2 fallback without LLM works cleanly & respects topK/maxTokens budget
    const fallbackSimRes = await callSim(
      {
        prompt: 'SQLITE_BUSY busy_timeout',
        project: 'repo:simapp',
        settings: { topK: 1, maxTokens: 20 }
      },
      'sk-sim',
      null
    )
    expect(fallbackSimRes.status).toBe(200)
    expect(llmCalls).toBe(1)
    const fallbackSim = (await fallbackSimRes.json()) as {
      pipeline: string
      telemetry: { rerankerCalled: boolean; rerankerFallback: boolean } | null
      results: Array<unknown>
      injectedRecords: Array<unknown>
      nearMisses: Array<{ exclusionReasons: Array<{ reason: string }> }>
    }
    expect(fallbackSim.pipeline).toBe('stage2-rerank')
    expect(fallbackSim.telemetry?.rerankerCalled).toBe(false)
    expect(fallbackSim.telemetry?.rerankerFallback).toBe(true)
    expect(fallbackSim.results.length).toBeGreaterThanOrEqual(1)
    expect(fallbackSim.injectedRecords.length).toBe(0)
    expect(fallbackSim.nearMisses.length).toBeGreaterThanOrEqual(1)
    expect(
      fallbackSim.nearMisses.some(nm =>
        nm.exclusionReasons.some(r => r.reason === 'exceeded_token_budget')
      )
    ).toBe(true)
  })

  it('enforces 405 Method Not Allowed with Allow & Cache-Control: no-store across all /me/* routes and wires server.ts end-to-end', async () => {
    const dir = makeTempDir()
    const dataDir = path.join(dir, 'data')

    const mockLlm: LlmTransport = {
      async complete(request: LlmCompletionRequest): Promise<LlmCompletionResponse> {
        if (request.tools?.[0]?.name === 'emit_reranked_memories') {
          return {
            toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [0] } },
            usage: { inputTokens: 40, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
          }
        }
        return {
          text: 'ok',
          usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
        }
      }
    }

    const cfg = {
      ...loadProxyServerConfig({
        MEMORY_DATA_DIR: dataDir,
        MEMORY_HOST: '127.0.0.1',
        MEMORY_INTERNAL_SECRET: 'srv-me-routes-secret',
        MEMORY_MAINTENANCE_INTERVAL_MS: String(6 * 60 * 60 * 1000)
      }),
      port: 0
    }

    const server = createSidecarServer(cfg, {
      llm: mockLlm,
      fetchFn: async () =>
        Response.json({
          data: [{ index: 0, embedding: unitBasis(15) }]
        })
    })
    runningServers.push(server)
    await server.start()

    const baseUrl = `http://127.0.0.1:${server.port}`
    const authHeaders = (ns: string, extra: Record<string, string> = {}): Record<string, string> => ({
      'X-Memory-Internal-Secret': 'srv-me-routes-secret',
      'X-Memory-Namespace': ns,
      ...extra
    })

    // Seed one memory in ns_srv_me
    const adapters = createNamespaceAdapters({
      namespace: 'ns_srv_me',
      dbPool: server.dbPool,
      vectorCache: server.vectorCache,
      embedder: {
        dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
        async embed(texts) {
          return texts.map(() => new Float32Array(unitBasis(15)))
        }
      }
    })
    await adapters.store.insert({
      id: 'srv-mem-1',
      type: 'discovery',
      scope: 'project',
      project: 'repo:wired',
      what: 'Server wired simulate discovery',
      where: 'server.ts',
      evidence: 'verified',
      confidence: 'verified',
      timestamp: 10_000,
      embedding: unitBasis(15)
    })

    // 405 Method Not Allowed matrix + Cache-Control: no-store (driven by declarative route table)
    const methodChecks: Array<{ path: string; method: string; expectedAllow: string }> = [
      { path: '/v1/memory/me/stats', method: 'POST', expectedAllow: 'GET' },
      { path: '/v1/memory/me/overview', method: 'POST', expectedAllow: 'GET' },
      { path: '/v1/memory/me/sessions', method: 'POST', expectedAllow: 'GET' },
      { path: '/v1/memory/me/sessions/sess-1', method: 'POST', expectedAllow: 'GET' },
      { path: '/v1/memory/me/sessions/sess-1/verdicts', method: 'GET', expectedAllow: 'POST' },
      { path: '/v1/memory/me/extractions', method: 'POST', expectedAllow: 'GET' },
      { path: '/v1/memory/me/extractions/run-1', method: 'DELETE', expectedAllow: 'GET' },
      { path: '/v1/memory/me/maintenance', method: 'POST', expectedAllow: 'GET' },
      { path: '/v1/memory/me/simulate', method: 'GET', expectedAllow: 'POST' },
      { path: '/v1/memory/me/records', method: 'POST', expectedAllow: 'GET' },
      { path: '/v1/memory/me/records/srv-mem-1', method: 'DELETE', expectedAllow: 'GET, PATCH' },
      { path: '/v1/memory/me/records/srv-mem-1/deprecate', method: 'GET', expectedAllow: 'POST' },
      { path: '/v1/memory/me/records/srv-mem-1/restore', method: 'GET', expectedAllow: 'POST' },
      { path: '/v1/memory/me/export', method: 'POST', expectedAllow: 'GET' },
      { path: '/v1/memory/me/settings', method: 'DELETE', expectedAllow: 'GET, PUT' }
    ]
    for (const check of methodChecks) {
      const res = await fetch(`${baseUrl}${check.path}`, {
        method: check.method,
        headers: authHeaders('ns_srv_me')
      })
      expect(res.status).toBe(405)
      expect(res.headers.get('allow')).toBe(check.expectedAllow)
      expect(res.headers.get('cache-control')).toBe('no-store')
    }

    // End-to-end GET /maintenance reflects explicit MEMORY_MAINTENANCE_INTERVAL_MS (6h) & running=false
    const maintRes = await fetch(`${baseUrl}/v1/memory/me/maintenance`, {
      headers: authHeaders('ns_srv_me')
    })
    expect(maintRes.status).toBe(200)
    expect(maintRes.headers.get('cache-control')).toBe('no-store')
    const maintBody = (await maintRes.json()) as {
      namespace: string
      running: boolean
      autoMaintenanceIntervalHours: number
    }
    expect(maintBody.namespace).toBe('ns_srv_me')
    expect(maintBody.running).toBe(false)
    expect(maintBody.autoMaintenanceIntervalHours).toBe(6)

    // End-to-end GET /overview returns 200 with Cache-Control: no-store
    const ovRes = await fetch(`${baseUrl}/v1/memory/me/overview?days=14`, {
      headers: authHeaders('ns_srv_me')
    })
    expect(ovRes.status).toBe(200)
    expect(ovRes.headers.get('cache-control')).toBe('no-store')
    expect(((await ovRes.json()) as { days: number; health: { inProgressExtractions: number } }).days).toBe(14)

    // End-to-end POST /simulate without user/server OpenRouter key -> 422
    const sim422 = await fetch(`${baseUrl}/v1/memory/me/simulate`, {
      method: 'POST',
      headers: authHeaders('ns_srv_me', {
        'content-type': 'application/json',
        'X-Memory-Has-OpenRouter-Key': '0'
      }),
      body: JSON.stringify({ prompt: 'Server wired simulate discovery', project: 'repo:wired' })
    })
    expect(sim422.status).toBe(422)
    expect(sim422.headers.get('cache-control')).toBe('no-store')

    // End-to-end POST /simulate with X-Memory-OpenRouter-Key -> 200 using wired llm + embedder
    const sim200 = await fetch(`${baseUrl}/v1/memory/me/simulate`, {
      method: 'POST',
      headers: authHeaders('ns_srv_me', {
        'content-type': 'application/json',
        'X-Memory-OpenRouter-Key': 'sk-user-wired-live'
      }),
      body: JSON.stringify({ prompt: 'Server wired simulate discovery', project: 'repo:wired' })
    })
    expect(sim200.status).toBe(200)
    expect(sim200.headers.get('cache-control')).toBe('no-store')
    const simData = (await sim200.json()) as {
      namespace: string
      results: Array<{ record: { id: string } }>
      context: string | null
    }
    expect(simData.namespace).toBe('ns_srv_me')
    expect(simData.results.map(r => r.record.id)).toEqual(['srv-mem-1'])
    expect(simData.context).toContain('<prior-knowledge>')
    expect(JSON.stringify(simData)).not.toContain('sk-user-wired-live')
  })

  it('enforces query length caps (q<=256, project<=128, sessionId<=200), memoryId dot-rejection, and sanitizes simulate telemetry.abstainReason', async () => {
    const dir = makeTempDir()
    const now = 1_764_100_000_000
    const clock = { now: () => now }
    const dbPool = new NamespaceDbPool({ dataDir: dir, clock })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM, clock })
    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        return texts.map(() => new Float32Array(unitBasis(7)))
      }
    }

    const adapters = createNamespaceAdapters({
      namespace: 'user_caps',
      dbPool,
      vectorCache,
      embedder: baseEmbedder,
      clock
    })
    await adapters.store.insert({
      id: 'cap-rec-1',
      type: 'discovery',
      scope: 'project',
      project: 'repo:caps',
      what: 'SQLite WAL tuning discovery for caps test',
      where: 'src/db.ts',
      evidence: 'verified',
      confidence: 'verified',
      timestamp: now - 5_000,
      embedding: unitBasis(7)
    })

    // Mock LLM returning an abstainReason carrying secrets & an absolute host path
    const dirtyLlm: LlmTransport = {
      async complete(request: LlmCompletionRequest): Promise<LlmCompletionResponse> {
        const toolName = request.tools?.[0]?.name
        if (toolName === 'emit_reranked_memories') {
          const userContent = request.messages[0]?.content ?? ''
          if (userContent.includes('Non-diagnostic selection test')) {
            return {
              toolUse: {
                name: 'emit_reranked_memories',
                input: {
                  briefCheck: 'Matches SQLite WAL discovery',
                  selectedIndices: [0]
                }
              },
              servingToken: '6:Tom',
              usage: { inputTokens: 20, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
            }
          }
          return {
            toolUse: {
              name: 'emit_reranked_memories',
              input: {
                selectedIndices: [],
                abstainReason:
                  'Failed auth Bearer my-secret-bearer with sk-user-sim-secret-9999 at /home/luthriel/data/ns.sqlite'
              }
            },
            servingToken: '6:Tom',
            usage: { inputTokens: 20, outputTokens: 10, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
          }
        }
        return {
          text: 'ok',
          usage: { inputTokens: 5, outputTokens: 2, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
        }
      }
    }

    const callMe = (reqPath: string, init?: RequestInit, apiKey?: string) =>
      handleMeRoute({
        req: new Request(`http://127.0.0.1${reqPath}`, init),
        url: new URL(`http://127.0.0.1${reqPath}`),
        namespace: 'user_caps',
        openRouterApiKey: apiKey,
        dbPool,
        vectorCache,
        baseEmbedder,
        llm: dirtyLlm,
        clock
      })

    // Exact boundary lengths pass (200)
    expect((await callMe(`/v1/memory/me/records?q=${'a'.repeat(256)}`)).status).toBe(200)
    expect((await callMe(`/v1/memory/me/records?project=${'p'.repeat(128)}`)).status).toBe(200)
    expect((await callMe(`/v1/memory/me/sessions?q=${'a'.repeat(256)}&project=${'p'.repeat(128)}`)).status).toBe(200)
    expect((await callMe(`/v1/memory/me/extractions?sessionId=${'s'.repeat(200)}`)).status).toBe(200)

    // Exceeding length caps returns 400 with Cache-Control: no-store
    for (const overPath of [
      `/v1/memory/me/records?q=${'a'.repeat(257)}`,
      `/v1/memory/me/records?project=${'p'.repeat(129)}`,
      `/v1/memory/me/sessions?q=${'a'.repeat(257)}`,
      `/v1/memory/me/sessions?project=${'p'.repeat(129)}`,
      `/v1/memory/me/extractions?sessionId=${'s'.repeat(201)}`
    ]) {
      const res = await callMe(overPath)
      expect(res.status).toBe(400)
      expect(res.headers.get('cache-control')).toBe('no-store')
    }

    // Oversized project in /simulate body also rejected with 400
    const simLongProj = await callMe(
      '/v1/memory/me/simulate',
      {
        method: 'POST',
        body: JSON.stringify({ prompt: 'SQLite WAL tuning', project: 'p'.repeat(129) })
      },
      'sk-user-sim-secret-9999'
    )
    expect(simLongProj.status).toBe(400)

    // Reused validatePathIdParam rejects "." and ".." as body.memoryId
    for (const badMemId of ['.', '..', 'a/b', 'x'.repeat(201)]) {
      const res = await callMe('/v1/memory/me/sessions/sess-1/verdicts', {
        method: 'POST',
        body: JSON.stringify({ memoryId: badMemId, verdict: 'helpful' })
      })
      expect(res.status).toBe(400)
    }

    // P1-3: /simulate sanitizes telemetry.abstainReason (redacting keys, Bearer tokens, and host paths)
    const simRes = await callMe(
      '/v1/memory/me/simulate',
      {
        method: 'POST',
        body: JSON.stringify({
          prompt: 'SQLite WAL tuning discovery for caps test',
          project: 'repo:caps',
          diagnostic: true
        })
      },
      'sk-user-sim-secret-9999'
    )
    expect(simRes.status).toBe(200)
    expect(simRes.headers.get('cache-control')).toBe('no-store')
    const simJson = (await simRes.json()) as {
      telemetry: { abstainReason?: string; servingToken?: string } | null
    }
    expect(simJson.telemetry?.abstainReason).toBeDefined()
    expect(simJson.telemetry?.servingToken).toBeUndefined()
    const rawText = JSON.stringify(simJson)
    expect(rawText).not.toContain('sk-user-sim-secret-9999')
    expect(rawText).not.toContain('my-secret-bearer')
    expect(rawText).not.toContain('/home/luthriel/data/ns.sqlite')
    expect(rawText).not.toContain('6:Tom')
    expect(simJson.telemetry?.abstainReason).toContain('[REDACTED]')
    expect(simJson.telemetry?.abstainReason).toContain('[path]')

    // Non-diagnostic /simulate without abstainReason also strips internal servingToken
    const simNonDiagRes = await callMe(
      '/v1/memory/me/simulate',
      {
        method: 'POST',
        body: JSON.stringify({
          prompt: 'Non-diagnostic selection test for SQLite WAL tuning',
          project: 'repo:caps',
          diagnostic: false
        })
      },
      'sk-user-sim-secret-9999'
    )
    expect(simNonDiagRes.status).toBe(200)
    const simNonDiagJson = (await simNonDiagRes.json()) as {
      telemetry: { servingToken?: string; rerankOutcome?: string } | null
    }
    expect(simNonDiagJson.telemetry?.rerankOutcome).toBe('ok')
    expect(simNonDiagJson.telemetry?.servingToken).toBeUndefined()
    expect(JSON.stringify(simNonDiagJson)).not.toContain('6:Tom')
  })

  it('supports GET /v1/memory/me/sessions?hasActivity=1|0, recentMemories in /overview, and serverHasOpenRouterKey in /stats without leaking secrets', async () => {
    const dir = makeTempDir()
    const now = 1_764_000_000_000
    const secretServerKey = 'sk-or-v1-server-super-secret-do-not-leak'
    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        return texts.map(() => new Float32Array(unitBasis(7)))
      }
    }

    // 1. Server WITH fallback OpenRouter key configured -> serverHasOpenRouterKey === true, key NEVER leaked
    const configWithKey = loadProxyServerConfig({
      MEMORY_DATA_DIR: dir,
      MEMORY_INTERNAL_SECRET: 'test-internal-secret',
      OPENROUTER_API_KEY: secretServerKey,
      MEMORY_HOST: '127.0.0.1',
      MEMORY_PORT: '18090'
    })
    const serverWithKey = createSidecarServer(configWithKey, {
      baseEmbedder,
      clock: { now: () => now }
    })
    runningServers.push(serverWithKey)

    const headers = {
      'x-memory-internal-secret': 'test-internal-secret',
      'x-memory-namespace': 'user_simple'
    }
    const statsWithKeyRes = await serverWithKey.handleRequest(
      new Request('http://127.0.0.1/v1/memory/me/stats', {
        headers: { ...headers, 'x-memory-has-openrouter-key': '0' }
      })
    )
    expect(statsWithKeyRes.status).toBe(200)
    const statsWithKeyText = await statsWithKeyRes.text()
    expect(statsWithKeyText).not.toContain(secretServerKey)
    const statsWithKey = JSON.parse(statsWithKeyText) as { serverHasOpenRouterKey?: boolean }
    expect(statsWithKey.serverHasOpenRouterKey).toBe(true)

    // Seed sessions & memories in this server's DB to verify ?hasActivity=1|0 and /overview recentMemories over HTTP
    const db = serverWithKey.dbPool.getDb('user_simple')
    const adapters = createNamespaceAdapters({
      namespace: 'user_simple',
      dbPool: serverWithKey.dbPool,
      vectorCache: serverWithKey.vectorCache,
      embedder: baseEmbedder,
      clock: { now: () => now }
    })
    await adapters.store.insert({
      id: 'simple-rec-1',
      type: 'discovery',
      scope: 'project',
      project: 'repo:simple',
      what: 'Use hasActivity=1 to hide empty chats in Simple Mode',
      where: 'me-handler.ts',
      evidence: 'Keeps chat list focused',
      confidence: 'verified',
      sourceSessionId: 'sess-active-1',
      timestamp: now - 1_000,
      embedding: unitBasis(7)
    })
    recordSessionInjectionEvent(db, {
      sessionId: 'sess-active-1',
      provider: 'anthropic',
      compactionEpoch: 0,
      project: 'repo:simple',
      kind: 'prompt',
      status: 'injected',
      pipeline: 'legacy',
      triggerPreview: 'Show me active chats',
      injectedCount: 1,
      contextChars: 120,
      totalMs: 45,
      matches: [{ id: 'simple-rec-1', type: 'discovery', snippet: 'discovery: Use hasActivity=1' }],
      nowMs: now - 2_000
    })
    recordObservedSessionActivity(db, {
      sessionId: 'sess-empty-1',
      provider: 'openai',
      project: 'repo:simple',
      userTurnDelta: 1,
      firstPromptCandidate: '# AGENTS.md instructions for /repo/simple\n<INSTRUCTIONS>rules</INSTRUCTIONS>',
      nowMs: now - 1_000
    })

    const hasAct1Res = await serverWithKey.handleRequest(
      new Request('http://127.0.0.1/v1/memory/me/sessions?hasActivity=1', { headers })
    )
    expect(hasAct1Res.status).toBe(200)
    const hasAct1 = (await hasAct1Res.json()) as {
      total: number
      sessions: Array<{ sessionId: string }>
    }
    expect(hasAct1.total).toBe(1)
    expect(hasAct1.sessions.map(s => s.sessionId)).toEqual(['sess-active-1'])

    const hasAct0Res = await serverWithKey.handleRequest(
      new Request('http://127.0.0.1/v1/memory/me/sessions?hasActivity=0', { headers })
    )
    expect(hasAct0Res.status).toBe(200)
    const hasAct0 = (await hasAct0Res.json()) as {
      total: number
      sessions: Array<{ sessionId: string; firstPrompt: string | null }>
    }
    expect(hasAct0.total).toBe(1)
    expect(hasAct0.sessions[0]!.sessionId).toBe('sess-empty-1')
    expect(hasAct0.sessions[0]!.firstPrompt).toBeNull()

    const badHasActRes = await serverWithKey.handleRequest(
      new Request('http://127.0.0.1/v1/memory/me/sessions?hasActivity=maybe', { headers })
    )
    expect(badHasActRes.status).toBe(400)

    const ovRes = await serverWithKey.handleRequest(
      new Request('http://127.0.0.1/v1/memory/me/overview', { headers })
    )
    expect(ovRes.status).toBe(200)
    const ov = (await ovRes.json()) as {
      kpis: { sessionsInWindow: number; helpedSessionsInWindow: number }
      recentMemories: Array<{ id: string; title: string; details: string | null; sourceSessionId: string | null }>
      recentSessions: Array<{ sessionId: string }>
      recentActiveSessions: Array<{ sessionId: string }>
    }
    expect(ov.kpis.sessionsInWindow).toBe(2)
    expect(ov.kpis.helpedSessionsInWindow).toBe(1)
    expect(ov.recentMemories).toHaveLength(1)
    expect(ov.recentMemories[0]!.id).toBe('simple-rec-1')
    expect(ov.recentMemories[0]!.title).toBe('Use hasActivity=1 to hide empty chats in Simple Mode')
    expect(ov.recentMemories[0]!.sourceSessionId).toBe('sess-active-1')
    expect(ov.recentSessions.map(s => s.sessionId)).toEqual(['sess-empty-1', 'sess-active-1'])
    expect(ov.recentActiveSessions.map(s => s.sessionId)).toEqual(['sess-active-1'])

    // GET /v1/memory/me/records/:id exposes clean title + details (P1-4)
    const recDetailRes = await serverWithKey.handleRequest(
      new Request('http://127.0.0.1/v1/memory/me/records/simple-rec-1', { headers })
    )
    expect(recDetailRes.status).toBe(200)
    const recDetail = (await recDetailRes.json()) as { title?: string; details?: string | null }
    expect(recDetail.title).toBe('Use hasActivity=1 to hide empty chats in Simple Mode')
    expect(recDetail.details).toBe('Keeps chat list focused · Where: me-handler.ts')

    // 2. Server WITHOUT fallback OpenRouter key -> serverHasOpenRouterKey === false (even if caller sends a personal key!)
    const dirNoKey = makeTempDir()
    const configNoKey = loadProxyServerConfig({
      MEMORY_DATA_DIR: dirNoKey,
      MEMORY_INTERNAL_SECRET: 'test-internal-secret',
      OPENROUTER_API_KEY: '   ',
      MEMORY_HOST: '127.0.0.1',
      MEMORY_PORT: '18091'
    })
    const serverNoKey = createSidecarServer(configNoKey, {
      baseEmbedder,
      clock: { now: () => now }
    })
    runningServers.push(serverNoKey)

    const statsNoKeyRes = await serverNoKey.handleRequest(
      new Request('http://127.0.0.1/v1/memory/me/stats', {
        headers: {
          ...headers,
          'x-memory-openrouter-key': 'sk-or-v1-personal-user-key'
        }
      })
    )
    expect(statsNoKeyRes.status).toBe(200)
    const statsNoKeyText = await statsNoKeyRes.text()
    expect(statsNoKeyText).not.toContain('sk-or-v1-personal-user-key')
    const statsNoKey = JSON.parse(statsNoKeyText) as { serverHasOpenRouterKey?: boolean }
    expect(statsNoKey.serverHasOpenRouterKey).toBe(false)
  })
})
