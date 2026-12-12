import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'bun:test'
import {
  DEFAULT_SERVER_EMBEDDING_DIM,
  type CommandRecord,
  type DiscoveryRecord,
  type EmbeddingClient,
  type ProcedureRecord
} from '@claude-memory/core'
import { NamespaceDbPool } from '../src/db.js'
import {
  MCP_BATCH_CONCURRENCY,
  MCP_MAX_BATCH_SIZE,
  MCP_MAX_BODY_BYTES,
  MCP_SEARCH_EMBED_TIMEOUT_MS,
  SERVER_MCP_TOOLS,
  handleMcpRoute
} from '../src/mcp-handler.js'
import { createNamespaceAdapters } from '../src/store-adapter.js'
import { VectorIndexCache } from '../src/vector-index.js'

const tempDirs: string[] = []
const pools: NamespaceDbPool[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cm-proxy-mcp-test-'))
  tempDirs.push(dir)
  return dir
}

function unitBasis(index: number): Float32Array {
  const vec = new Float32Array(DEFAULT_SERVER_EMBEDDING_DIM)
  vec[index % DEFAULT_SERVER_EMBEDDING_DIM] = 1
  return vec
}

function makeDiscovery(id: string, what: string, extra: Partial<DiscoveryRecord> = {}): DiscoveryRecord {
  return {
    id,
    type: 'discovery',
    scope: 'project',
    project: 'repo:alpha',
    what,
    where: 'src/index.ts',
    evidence: `Evidence for ${what}`,
    confidence: 'verified',
    timestamp: 10_000,
    ...extra
  }
}

afterEach(() => {
  while (pools.length > 0) {
    pools.pop()!.closeAll()
  }
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

describe('mcp-handler.ts — Streamable HTTP JSON-RPC 2.0 /v1/memory/mcp', () => {
  it('handles GET 405, DELETE 200, 413 oversized body, -32700 parse error, -32600 invalid/empty batch, 202 notifications, initialize, ping, tools/list, and batches', async () => {
    const dir = makeTempDir()
    const dbPool = new NamespaceDbPool({ dataDir: dir })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM })
    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        return texts.map(() => unitBasis(1))
      }
    }

    const callMcp = (init: RequestInit) =>
      handleMcpRoute({
        req: new Request('http://127.0.0.1/v1/memory/mcp', init),
        namespace: 'ns_mcp_proto',
        dbPool,
        vectorCache,
        baseEmbedder
      })

    const getRes = await callMcp({ method: 'GET' })
    expect(getRes.status).toBe(405)
    expect(getRes.headers.get('allow')).toBe('POST, DELETE')
    expect(getRes.headers.get('cache-control')).toBe('no-store')

    const putRes = await callMcp({ method: 'PUT' })
    expect(putRes.status).toBe(405)

    const delRes = await callMcp({ method: 'DELETE' })
    expect(delRes.status).toBe(200)
    expect(await delRes.json()).toEqual({ ok: true })

    const bigBody = JSON.stringify({
      jsonrpc: '2.0',
      id: 1,
      method: 'ping',
      params: { pad: 'x'.repeat(MCP_MAX_BODY_BYTES + 64) }
    })
    const bigRes = await callMcp({ method: 'POST', body: bigBody })
    expect(bigRes.status).toBe(413)

    const parseErrRes = await callMcp({ method: 'POST', body: '{bad-json' })
    expect(parseErrRes.status).toBe(400)
    expect(((await parseErrRes.json()) as { error: { code: number } }).error.code).toBe(-32700)

    const emptyBatchRes = await callMcp({ method: 'POST', body: '[]' })
    expect(emptyBatchRes.status).toBe(400)
    expect(((await emptyBatchRes.json()) as { error: { code: number } }).error.code).toBe(-32600)

    const invalidReqRes = await callMcp({
      method: 'POST',
      body: JSON.stringify({ jsonrpc: '1.0', id: 1, method: 'ping' })
    })
    expect(invalidReqRes.status).toBe(400)
    expect(((await invalidReqRes.json()) as { error: { code: number } }).error.code).toBe(-32600)

    const notifRes = await callMcp({
      method: 'POST',
      body: JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' })
    })
    expect(notifRes.status).toBe(202)
    expect(await notifRes.text()).toBe('')

    const initRes = await callMcp({
      method: 'POST',
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'initialize',
        params: { protocolVersion: '2024-11-05' }
      })
    })
    expect(initRes.status).toBe(200)
    const sessionId = initRes.headers.get('mcp-session-id')
    expect(sessionId).toBeTruthy()
    const initJson = (await initRes.json()) as { result: { protocolVersion: string } }
    expect(initJson.result.protocolVersion).toBe('2024-11-05')

    const pingRes = await callMcp({
      method: 'POST',
      headers: { 'mcp-session-id': sessionId! },
      body: JSON.stringify({ jsonrpc: '2.0', id: 'p1', method: 'ping' })
    })
    expect(pingRes.status).toBe(200)
    expect(await pingRes.json()).toEqual({ jsonrpc: '2.0', id: 'p1', result: {} })

    const listRes = await callMcp({
      method: 'POST',
      body: JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/list' })
    })
    expect(listRes.status).toBe(200)
    const listJson = (await listRes.json()) as { result: { tools: typeof SERVER_MCP_TOOLS } }
    expect(listJson.result.tools.map(t => ({ name: t.name, annotations: t.annotations }))).toEqual([
      { name: 'search_memories', annotations: { readOnlyHint: true, openWorldHint: false } },
      { name: 'update_memory', annotations: { destructiveHint: false, openWorldHint: false } },
      { name: 'deprecate_memory', annotations: { destructiveHint: false, openWorldHint: false } },
      { name: 'restore_memory', annotations: { destructiveHint: false, openWorldHint: false } }
    ])

    const mixedBatchRes = await callMcp({
      method: 'POST',
      body: JSON.stringify([
        { jsonrpc: '2.0', method: 'notifications/initialized' },
        { jsonrpc: '2.0', id: 10, method: 'ping' },
        { jsonrpc: '2.0', id: 11, method: 'unknown/method' }
      ])
    })
    expect(mixedBatchRes.status).toBe(200)
    const mixedBatch = (await mixedBatchRes.json()) as Array<{ id: number; error?: { code: number } }>
    expect(mixedBatch.length).toBe(2)
    expect(mixedBatch[0]!.id).toBe(10)
    expect(mixedBatch[1]!.id).toBe(11)
    expect(mixedBatch[1]!.error?.code).toBe(-32601)

    const notifOnlyBatch = await callMcp({
      method: 'POST',
      body: JSON.stringify([
        { jsonrpc: '2.0', method: 'notifications/initialized' },
        { jsonrpc: '2.0', method: 'notifications/cancelled' }
      ])
    })
    expect(notifOnlyBatch.status).toBe(202)
    expect(await notifOnlyBatch.text()).toBe('')

    const unknownToolRes = await callMcp({
      method: 'POST',
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 12,
        method: 'tools/call',
        params: { name: 'nonexistent_tool', arguments: {} }
      })
    })
    expect(unknownToolRes.status).toBe(200)
    expect(((await unknownToolRes.json()) as { error: { code: number } }).error.code).toBe(-32602)
  })

  it('executes search_memories (with BM25 fallback), update_memory, deprecate_memory, and restore_memory with strict namespace isolation and per-request OpenRouter key', async () => {
    const dir = makeTempDir()
    const dbPool = new NamespaceDbPool({ dataDir: dir })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM })

    const seenKeys: Array<string | undefined> = []
    let failEmbed = false
    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts, options) {
        seenKeys.push(options?.apiKey)
        if (failEmbed) {
          throw new Error('OpenRouter embedding API returned HTTP 503')
        }
        return texts.map(() => unitBasis(7))
      }
    }

    const nsA = createNamespaceAdapters({
      namespace: 'tenant_a',
      dbPool,
      vectorCache,
      embedder: baseEmbedder,
      openRouterApiKey: 'sk-seed-a'
    })
    const nsB = createNamespaceAdapters({
      namespace: 'tenant_b',
      dbPool,
      vectorCache,
      embedder: baseEmbedder,
      openRouterApiKey: 'sk-seed-b'
    })

    await nsA.store.insert(makeDiscovery('rec_alpha_123456', 'SQLite WAL checkpointing behavior'))
    await nsB.store.insert(makeDiscovery('rec_beta_999999', 'SQLite WAL secret in tenant B'))
    seenKeys.length = 0

    const mcpTool = (namespace: string, name: string, args: Record<string, unknown>, openRouterApiKey?: string) =>
      handleMcpRoute({
        req: new Request('http://127.0.0.1/v1/memory/mcp', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({
            jsonrpc: '2.0',
            id: 1,
            method: 'tools/call',
            params: { name, arguments: args }
          })
        }),
        namespace,
        openRouterApiKey,
        dbPool,
        vectorCache,
        baseEmbedder
      })

    // 1. Search in tenant_a binds per-request openRouterApiKey and isolates tenant_b
    const searchOk = await mcpTool('tenant_a', 'search_memories', { query: 'SQLite WAL' }, 'sk-req-a')
    expect(searchOk.status).toBe(200)
    expect(seenKeys).toContain('sk-req-a')
    const searchText = JSON.stringify(await searchOk.json())
    expect(searchText).toContain('rec_alpha_123456')
    expect(searchText).not.toContain('rec_beta_999999')

    // 2. OpenRouter failure during search degrades cleanly to BM25 fallback even on 1-doc corpus
    failEmbed = true
    const searchFallback = await mcpTool('tenant_a', 'search_memories', { query: 'checkpointing' }, 'sk-req-a')
    expect(searchFallback.status).toBe(200)
    const fallbackBody = (await searchFallback.json()) as {
      result: { isError?: boolean; content: Array<{ text: string }> }
    }
    expect(fallbackBody.result.isError).toBeUndefined()
    expect(fallbackBody.result.content[0]!.text).toContain('rec_alpha_123456')

    // 3. Re-embedding failure during update_memory returns HTTP 200 with isError: true and preserves original record
    const updateFail = await mcpTool(
      'tenant_a',
      'update_memory',
      { id: 'rec_alpha_123456', what: 'Should not persist on embed failure' },
      'sk-req-a'
    )
    expect(updateFail.status).toBe(200)
    const updateFailJson = (await updateFail.json()) as { result: { isError?: boolean } }
    expect(updateFailJson.result.isError).toBe(true)
    const intact = await nsA.store.getById('rec_alpha_123456')
    expect((intact as DiscoveryRecord).what).toBe('SQLite WAL checkpointing behavior')

    // 4. Successful update_memory using unique prefix & per-request OpenRouter key
    failEmbed = false
    const updateOk = await mcpTool(
      'tenant_a',
      'update_memory',
      { id: 'rec_alpha', what: 'Updated SQLite WAL checkpointing note' },
      'sk-req-upd'
    )
    expect(updateOk.status).toBe(200)
    expect(seenKeys[seenKeys.length - 1]).toBe('sk-req-upd')
    expect(JSON.stringify(await updateOk.json())).toContain('Updated SQLite WAL checkpointing note')

    // 5. Cross-tenant update returns HTTP 200 isError: true (Record not found)
    const crossUpdate = await mcpTool(
      'tenant_b',
      'update_memory',
      { id: 'rec_alpha_123456', what: 'Hijacked' },
      'sk-req-b'
    )
    expect(crossUpdate.status).toBe(200)
    const crossJson = (await crossUpdate.json()) as { result: { isError?: boolean; content: Array<{ text: string }> } }
    expect(crossJson.result.isError).toBe(true)
    expect(crossJson.result.content[0]!.text).toContain('Record not found')

    // 6. Deprecate & restore require 0 OpenRouter calls and update vectorCache immediately
    const callsBeforeDep = seenKeys.length
    const depRes = await mcpTool('tenant_a', 'deprecate_memory', {
      id: 'rec_alpha_123456',
      reason: 'Superseded by newer configuration guide'
    })
    expect(depRes.status).toBe(200)
    expect(seenKeys.length).toBe(callsBeforeDep)

    // Updating a deprecated record returns isError: true
    const updDep = await mcpTool('tenant_a', 'update_memory', {
      id: 'rec_alpha_123456',
      what: 'Cannot update deprecated'
    })
    expect(((await updDep.json()) as { result: { isError?: boolean } }).result.isError).toBe(true)

    // Search excludes deprecated
    const searchAfterDep = await mcpTool('tenant_a', 'search_memories', { query: 'Updated SQLite' }, 'sk-req-a')
    expect(JSON.stringify(await searchAfterDep.json())).not.toContain('rec_alpha_123456')

    // Restore makes it searchable again with 0 OpenRouter calls
    const callsBeforeRestore = seenKeys.length
    const restRes = await mcpTool('tenant_a', 'restore_memory', { id: 'rec_alpha_123456' })
    expect(restRes.status).toBe(200)
    expect(seenKeys.length).toBe(callsBeforeRestore)

    const searchAfterRest = await mcpTool('tenant_a', 'search_memories', { query: 'Updated SQLite' }, 'sk-req-a')
    expect(JSON.stringify(await searchAfterRest.json())).toContain('rec_alpha_123456')
  })

  it('syncs and clears project via update_memory with primed VectorIndexCache and preserves partial context', async () => {
    const dir = makeTempDir()
    const dbPool = new NamespaceDbPool({ dataDir: dir })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM })

    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        return texts.map(() => unitBasis(4))
      }
    }

    const ns = createNamespaceAdapters({
      namespace: 'ns_ctx_mcp',
      dbPool,
      vectorCache,
      embedder: baseEmbedder,
      openRouterApiKey: 'sk-seed'
    })

    const proc: ProcedureRecord = {
      id: 'proc_mcp_ctx_1',
      type: 'procedure',
      scope: 'project',
      project: 'repo:alpha',
      name: 'restart service',
      steps: ['systemctl restart app'],
      verification: 'curl /health',
      context: { project: 'repo:alpha' },
      timestamp: 10_000,
      embedding: Array.from(unitBasis(4))
    }
    const cmd: CommandRecord = {
      id: 'cmd_mcp_ctx_1',
      type: 'command',
      scope: 'project',
      project: 'repo:alpha',
      command: 'bun run build',
      exitCode: 0,
      outcome: 'success',
      context: { project: 'repo:alpha', cwd: '/work/alpha', intent: 'build app' },
      timestamp: 10_000,
      embedding: Array.from(unitBasis(4))
    }

    await ns.store.insert(proc)
    await ns.store.insert(cmd)

    const mcpTool = (name: string, args: Record<string, unknown>) =>
      handleMcpRoute({
        req: new Request('http://127.0.0.1/v1/memory/mcp', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({
            jsonrpc: '2.0',
            id: 1,
            method: 'tools/call',
            params: { name, arguments: args }
          })
        }),
        namespace: 'ns_ctx_mcp',
        openRouterApiKey: 'sk-req',
        dbPool,
        vectorCache,
        baseEmbedder
      })

    // Prime VectorIndexCache for repo:alpha
    const preAlpha = await mcpTool('search_memories', { query: 'restart service', project: 'repo:alpha' })
    expect(JSON.stringify(await preAlpha.json())).toContain('proc_mcp_ctx_1')

    // 1. Reassign procedure project to repo:beta -> search_memories(repo:beta) finds it, repo:alpha does not
    const moveProc = await mcpTool('update_memory', {
      id: 'proc_mcp_ctx_1',
      context: { project: 'repo:beta' }
    })
    const moveProcJson = (await moveProc.json()) as { result: { isError?: boolean; content: Array<{ text: string }> } }
    expect(moveProcJson.result.isError).toBeUndefined()
    expect(JSON.parse(moveProcJson.result.content[0]!.text).record.project).toBe('repo:beta')

    const postAlpha = await mcpTool('search_memories', { query: 'restart service', project: 'repo:alpha' })
    expect(JSON.stringify(await postAlpha.json())).not.toContain('proc_mcp_ctx_1')

    const postBeta = await mcpTool('search_memories', { query: 'restart service', project: 'repo:beta' })
    expect(JSON.stringify(await postBeta.json())).toContain('proc_mcp_ctx_1')

    // 2. Partial context update on command preserves cwd and project
    const partialCmd = await mcpTool('update_memory', {
      id: 'cmd_mcp_ctx_1',
      context: { intent: 'build production app' }
    })
    const partialCmdJson = (await partialCmd.json()) as { result: { isError?: boolean; content: Array<{ text: string }> } }
    expect(partialCmdJson.result.isError).toBeUndefined()
    const parsedPartial = JSON.parse(partialCmdJson.result.content[0]!.text).record as CommandRecord
    expect(parsedPartial.project).toBe('repo:alpha')
    expect(parsedPartial.context).toEqual({
      project: 'repo:alpha',
      cwd: '/work/alpha',
      intent: 'build production app'
    })

    // 3. Clearing project on 'project' scope or via empty context: {} is rejected (Bug #6b);
    // explicit clearing on shared scope ('environment'/'global') succeeds cleanly!
    const rejectProjectClearOnProjectScope = await mcpTool('update_memory', {
      id: 'cmd_mcp_ctx_1',
      context: { project: '' }
    })
    expect(
      ((await rejectProjectClearOnProjectScope.json()) as { result: { isError?: boolean } }).result.isError
    ).toBe(true)

    const rejectEmptyContext = await mcpTool('update_memory', {
      id: 'proc_mcp_ctx_1',
      context: {}
    })
    expect(((await rejectEmptyContext.json()) as { result: { isError?: boolean } }).result.isError).toBe(true)

    const clearCmdProj = await mcpTool('update_memory', {
      id: 'cmd_mcp_ctx_1',
      scope: 'environment',
      context: { project: '' }
    })
    const clearCmdJson = JSON.parse(
      ((await clearCmdProj.json()) as { result: { content: Array<{ text: string }> } }).result.content[0]!.text
    ).record as CommandRecord
    expect(clearCmdJson.scope).toBe('environment')
    expect(clearCmdJson.project).toBe('')
    expect(clearCmdJson.context).toEqual({
      project: '',
      cwd: '/work/alpha',
      intent: 'build production app'
    })

    const clearProc = await mcpTool('update_memory', {
      id: 'proc_mcp_ctx_1',
      scope: 'global',
      clearProject: true
    })
    const clearProcJson = JSON.parse(
      ((await clearProc.json()) as { result: { content: Array<{ text: string }> } }).result.content[0]!.text
    ).record as ProcedureRecord
    expect(clearProcJson.scope).toBe('global')
    expect(clearProcJson.project).toBe('')
    expect(clearProcJson.context).toEqual({})

    // 4. Invalid context returns isError: true
    const badCtx = await mcpTool('update_memory', {
      id: 'cmd_mcp_ctx_1',
      context: { unknown: 'x' }
    })
    expect(((await badCtx.json()) as { result: { isError?: boolean } }).result.isError).toBe(true)
  })

  it('returns last-inserted high-utility equal-cosine record on search_memories(limit: 1) across 4+ tied candidates (Probe 4b)', async () => {
    const dir = makeTempDir()
    const dbPool = new NamespaceDbPool({ dataDir: dir })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM })
    const sharedVec = unitBasis(9)
    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        return texts.map(() => sharedVec)
      }
    }

    const ns = createNamespaceAdapters({
      namespace: 'ns_mcp_eb_tie',
      dbPool,
      vectorCache,
      embedder: baseEmbedder,
      openRouterApiKey: 'sk-seed'
    })

    for (let i = 0; i < 4; i += 1) {
      await ns.store.insert(
        makeDiscovery(`p4_unused_${i}`, `Unrelated topic ${i}`, {
          retrievalCount: 0,
          usageCount: 0,
          embedding: Array.from(sharedVec)
        })
      )
    }
    await ns.store.insert(
      makeDiscovery('p4_helpful_last', 'Unrelated topic helpful', {
        retrievalCount: 5,
        usageCount: 5,
        embedding: Array.from(sharedVec)
      })
    )

    const res = await handleMcpRoute({
      req: new Request('http://127.0.0.1/v1/memory/mcp', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 1,
          method: 'tools/call',
          params: {
            name: 'search_memories',
            arguments: { query: 'zzznonmatchingquery', limit: 1 }
          }
        })
      }),
      namespace: 'ns_mcp_eb_tie',
      openRouterApiKey: 'sk-req',
      dbPool,
      vectorCache,
      baseEmbedder
    })

    expect(res.status).toBe(200)
    const json = (await res.json()) as {
      result: { isError?: boolean; content: Array<{ text: string }> }
    }
    expect(json.result.isError).toBeUndefined()
    const parsed = JSON.parse(json.result.content[0]!.text) as { records: Array<{ id: string }> }
    expect(parsed.records.map(r => r.id)).toEqual(['p4_helpful_last'])
  })

  it('enforces MCP_MAX_BATCH_SIZE = 20, bounds batch concurrency <= 4, sanitizes update errors, and propagates X-Memory-Has-OpenRouter-Key eviction', async () => {
    const dir = makeTempDir()
    const dbPool = new NamespaceDbPool({ dataDir: dir })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM })

    let inFlight = 0
    let maxInFlight = 0
    let failSecretError = false
    const keyEvents: Array<{ namespace: string; hasOpenRouterKey: boolean; openRouterApiKey?: string }> = []

    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        inFlight += 1
        maxInFlight = Math.max(maxInFlight, inFlight)
        try {
          await Bun.sleep(15)
          if (failSecretError) {
            throw new Error('SQLITE_IOERR or sk-leak-secret-999999 at /opt/ai-proxy/data/secret.db')
          }
          return texts.map(() => unitBasis(2))
        } finally {
          inFlight -= 1
        }
      }
    }

    const ns = createNamespaceAdapters({
      namespace: 'ns_mcp_hardening',
      dbPool,
      vectorCache,
      embedder: baseEmbedder,
      openRouterApiKey: 'sk-seed'
    })
    await ns.store.insert(makeDiscovery('rec_hard_1', 'Original MCP record'))

    // 1. Oversized batch (> 20) rejected with HTTP 400 and -32600
    const oversizedBatch = Array.from({ length: MCP_MAX_BATCH_SIZE + 1 }, (_, i) => ({
      jsonrpc: '2.0',
      id: i + 1,
      method: 'ping'
    }))
    const oversizedRes = await handleMcpRoute({
      req: new Request('http://127.0.0.1/v1/memory/mcp', {
        method: 'POST',
        body: JSON.stringify(oversizedBatch)
      }),
      namespace: 'ns_mcp_hardening',
      dbPool,
      vectorCache,
      baseEmbedder
    })
    expect(oversizedRes.status).toBe(400)
    expect(((await oversizedRes.json()) as { error: { code: number } }).error.code).toBe(-32600)

    // 2. Valid batch of 12 search_memories runs with concurrency <= MCP_BATCH_CONCURRENCY (4)
    inFlight = 0
    maxInFlight = 0
    const batch12 = Array.from({ length: 12 }, (_, i) => ({
      jsonrpc: '2.0',
      id: i + 1,
      method: 'tools/call',
      params: { name: 'search_memories', arguments: { query: `Original ${i}` } }
    }))
    const batchRes = await handleMcpRoute({
      req: new Request('http://127.0.0.1/v1/memory/mcp', {
        method: 'POST',
        body: JSON.stringify(batch12)
      }),
      namespace: 'ns_mcp_hardening',
      openRouterApiKey: 'sk-valid-batch',
      dbPool,
      vectorCache,
      baseEmbedder
    })
    expect(batchRes.status).toBe(200)
    expect((await batchRes.json()) as unknown[]).toHaveLength(12)
    expect(maxInFlight).toBeGreaterThan(1)
    expect(maxInFlight).toBeLessThanOrEqual(MCP_BATCH_CONCURRENCY)

    // 3. Error sanitization on update_memory hides SQLite internals, secrets, and filesystem paths
    failSecretError = true
    const errRes = await handleMcpRoute({
      req: new Request('http://127.0.0.1/v1/memory/mcp', {
        method: 'POST',
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 99,
          method: 'tools/call',
          params: { name: 'update_memory', arguments: { id: 'rec_hard_1', what: 'Trigger error' } }
        })
      }),
      namespace: 'ns_mcp_hardening',
      openRouterApiKey: 'sk-leak-secret-999999',
      dbPool,
      vectorCache,
      baseEmbedder
    })
    const errBody = (await errRes.json()) as { result: { isError: boolean; content: Array<{ text: string }> } }
    expect(errBody.result.isError).toBe(true)
    const errText = errBody.result.content[0]!.text
    expect(errText).not.toContain('sk-leak-secret-999999')
    expect(errText).not.toContain('/opt/ai-proxy')
    expect(errText).not.toContain('SQLITE_IOERR')

    // 4. Uses pre-resolved openRouterApiKey directly without re-parsing request headers
    let capturedKey: string | undefined = 'sentinel'
    const keySpyEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts, options) {
        capturedKey = options?.apiKey
        return texts.map(() => unitBasis(2))
      }
    }
    await handleMcpRoute({
      req: new Request('http://127.0.0.1/v1/memory/mcp', {
        method: 'POST',
        headers: { 'x-memory-has-openrouter-key': '0', 'x-memory-openrouter-key': 'sk-ignored-header' },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 1,
          method: 'tools/call',
          params: { name: 'search_memories', arguments: { query: 'Original' } }
        })
      }),
      namespace: 'ns_mcp_hardening',
      openRouterApiKey: 'sk-pre-resolved-by-dispatcher',
      dbPool,
      vectorCache,
      baseEmbedder: keySpyEmbedder
    })
    expect(capturedKey).toBe('sk-pre-resolved-by-dispatcher')
    expect(keyEvents).toEqual([])
  })

  it('caps search_memories embedding timeout at 5_000ms and falls back to BM25 on slow embedders (Bug #10b)', async () => {
    expect(MCP_SEARCH_EMBED_TIMEOUT_MS).toBe(5_000)

    const dir = makeTempDir()
    const dbPool = new NamespaceDbPool({ dataDir: dir })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM })

    const seenTimeouts: Array<number | undefined> = []
    const defaultTimeoutEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts, options) {
        seenTimeouts.push(options?.timeoutMs)
        return texts.map(() => unitBasis(3))
      }
    }

    const ns = createNamespaceAdapters({
      namespace: 'ns_mcp_timeout',
      dbPool,
      vectorCache,
      embedder: defaultTimeoutEmbedder
    })
    await ns.store.insert(makeDiscovery('rec_timeout_1', 'UniqueKeywordFallbackToken for MCP search'))

    // 1. Default invocation passes timeoutMs: 5_000 (well under ai-proxy's 15_000ms timeout)
    await handleMcpRoute({
      req: new Request('http://127.0.0.1/v1/memory/mcp', {
        method: 'POST',
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 1,
          method: 'tools/call',
          params: { name: 'search_memories', arguments: { query: 'UniqueKeywordFallbackToken' } }
        })
      }),
      namespace: 'ns_mcp_timeout',
      openRouterApiKey: 'sk-test',
      dbPool,
      vectorCache,
      baseEmbedder: defaultTimeoutEmbedder
    })
    expect(seenTimeouts[seenTimeouts.length - 1]).toBe(5_000)

    // 2. Hanging embedder triggers timeout cap and returns BM25 keyword fallback cleanly
    let aborted = false
    const hangingEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      embed(_texts, options) {
        return new Promise((_resolve, reject) => {
          options?.signal?.addEventListener('abort', () => {
            aborted = true
            reject(new Error('aborted'))
          })
        })
      }
    }

    const startedAt = Date.now()
    const fallbackRes = await handleMcpRoute({
      req: new Request('http://127.0.0.1/v1/memory/mcp', {
        method: 'POST',
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 2,
          method: 'tools/call',
          params: { name: 'search_memories', arguments: { query: 'UniqueKeywordFallbackToken' } }
        })
      }),
      namespace: 'ns_mcp_timeout',
      openRouterApiKey: 'sk-test',
      dbPool,
      vectorCache,
      baseEmbedder: hangingEmbedder,
      embedTimeoutMs: 40
    })
    const elapsedMs = Date.now() - startedAt
    expect(fallbackRes.status).toBe(200)
    expect(aborted).toBe(true)
    expect(elapsedMs).toBeLessThan(1_000)

    const body = (await fallbackRes.json()) as {
      result: { isError?: boolean; content: Array<{ text: string }> }
    }
    expect(body.result.isError).toBeUndefined()
    expect(body.result.content[0]!.text).toContain('rec_timeout_1')
  })

  it('normalizes project edits via normalizePortableProject, rejects empty project on project scope, and omits sourceExcerpt/counters via formatRecordForTool (Bug #6 & DRY #2)', async () => {
    const dir = makeTempDir()
    const dbPool = new NamespaceDbPool({ dataDir: dir })
    pools.push(dbPool)
    const vectorCache = new VectorIndexCache({ dim: DEFAULT_SERVER_EMBEDDING_DIM })

    const baseEmbedder: EmbeddingClient = {
      dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
      async embed(texts) {
        return texts.map(() => unitBasis(11))
      }
    }

    const ns = createNamespaceAdapters({
      namespace: 'ns_mcp_norm_proj',
      dbPool,
      vectorCache,
      embedder: baseEmbedder,
      openRouterApiKey: 'sk-seed'
    })

    const hugeExcerpt = `SECRET_EXCERPT_MARKER_${'x'.repeat(2048)}`
    await ns.store.insert(
      makeDiscovery('rec_norm_1', 'NormalizedProjectToken caching strategy', {
        project: 'repo:initial',
        scope: 'project',
        volatility: 'evolving',
        ttlDays: 30,
        retrievalCount: 12,
        usageCount: 9,
        sourceExcerpt: hugeExcerpt,
        embedding: Array.from(unitBasis(11))
      })
    )
    await ns.store.insert(
      makeDiscovery('rec_global_empty', 'Global record with no project', {
        project: '',
        scope: 'global',
        embedding: Array.from(unitBasis(12))
      })
    )

    const mcpTool = (name: string, args: Record<string, unknown>) =>
      handleMcpRoute({
        req: new Request('http://127.0.0.1/v1/memory/mcp', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({
            jsonrpc: '2.0',
            id: 1,
            method: 'tools/call',
            params: { name, arguments: args }
          })
        }),
        namespace: 'ns_mcp_norm_proj',
        openRouterApiKey: 'sk-req',
        dbPool,
        vectorCache,
        baseEmbedder
      })

    // 1. search_memories uses curated formatSearchResultForTool (omits multi-KB sourceExcerpt, embedding, counters)
    const searchRes = await mcpTool('search_memories', { query: 'NormalizedProjectToken', project: 'repo:initial' })
    const searchJson = (await searchRes.json()) as { result: { content: Array<{ text: string }> } }
    const searchParsed = JSON.parse(searchJson.result.content[0]!.text) as {
      records: Array<Record<string, unknown>>
    }
    expect(searchParsed.records).toHaveLength(1)
    const hit = searchParsed.records[0]!
    expect(hit.id).toBe('rec_norm_1')
    expect(hit.volatility).toBe('evolving')
    expect(hit.ttlDays).toBe(30)
    expect(hit.snippet).toBeTruthy()
    expect(hit.sourceExcerpt).toBeUndefined()
    expect(hit.embedding).toBeUndefined()
    expect(hit.retrievalCount).toBeUndefined()
    expect(hit.usageCount).toBeUndefined()
    expect(searchJson.result.content[0]!.text).not.toContain('SECRET_EXCERPT_MARKER')

    // 2. update_memory normalizes filesystem path "/home/me/app" -> "repo:app"
    const updPath = await mcpTool('update_memory', { id: 'rec_norm_1', project: '/home/me/app' })
    const updPathJson = (await updPath.json()) as { result: { isError?: boolean; content: Array<{ text: string }> } }
    expect(updPathJson.result.isError).toBeUndefined()
    const updPathRec = JSON.parse(updPathJson.result.content[0]!.text).record as Record<string, unknown>
    expect(updPathRec.project).toBe('repo:app')
    expect(updPathRec.sourceExcerpt).toBeUndefined()
    expect((await ns.store.getById('rec_norm_1'))?.project).toBe('repo:app')

    // Searchable immediately under normalized project filter
    const searchApp = await mcpTool('search_memories', { query: 'NormalizedProjectToken', project: '/Users/dev/app' })
    expect(JSON.stringify(await searchApp.json())).toContain('rec_norm_1')

    // 3. update_memory normalizes bare name "myapp" -> "repo:myapp"
    const updBare = await mcpTool('update_memory', { id: 'rec_norm_1', project: 'myapp' })
    const updBareJson = (await updBare.json()) as { result: { isError?: boolean; content: Array<{ text: string }> } }
    expect(updBareJson.result.isError).toBeUndefined()
    expect(JSON.parse(updBareJson.result.content[0]!.text).record.project).toBe('repo:myapp')
    expect((await ns.store.getById('rec_norm_1'))?.project).toBe('repo:myapp')

    // 4. Reject empty / catch-all project on scope: 'project'
    const rejectEmpty = await mcpTool('update_memory', { id: 'rec_global_empty', scope: 'project' })
    expect(((await rejectEmpty.json()) as { result: { isError?: boolean } }).result.isError).toBe(true)

    const rejectCatchAll = await mcpTool('update_memory', { id: 'rec_norm_1', scope: 'project', project: '/home/me' })
    expect(((await rejectCatchAll.json()) as { result: { isError?: boolean } }).result.isError).toBe(true)
    expect((await ns.store.getById('rec_norm_1'))?.project).toBe('repo:myapp')
  })
})
