import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { Database } from 'bun:sqlite'
import { afterEach, describe, expect, it } from 'bun:test'
import {
  emptyTokenUsage,
  type DiscoveryRecord,
  type EmbeddingClient,
  type LlmCompletionRequest,
  type LlmTransport
} from '@claude-memory/core'
import { CompositeRetrievalStore } from '../src/composite-store.js'
import { loadProxyServerConfig } from '../src/config.js'
import { discoverNamespaces, NamespaceDbPool } from '../src/db.js'
import { normalizeDocument } from '../src/html-extract.js'
import { MaintenanceScheduler } from '../src/maintenance-scheduler.js'
import { runPromptRetrieval } from '../src/retrieval-service.js'
import { createSidecarServer, type MemorySidecarServer } from '../src/server.js'
import { TEAM_MAX_BODY_BYTES } from '../src/team-handler.js'
import { TeamKnowledgeStore } from '../src/team-store.js'
import { createNamespaceAdapters, createSqliteSessionInjectionRepo, SqliteSessionObserverStore } from '../src/store-adapter.js'
import { VectorIndexCache } from '../src/vector-index.js'

const DIM = 4
const EMBEDDING = [1, 0, 0, 0]
const OTHER_VECTOR = [0, 1, 0, 0]
const PROJECT = 'repo:payments'
const NAMESPACE = 'userA'
const OTHER_NAMESPACE = 'userB'
const SECRET = 'team-test-internal-secret'
const PERSONAL_ID = 'personal-discovery'
const SOURCE_TITLE = 'Payments guide'
const EXCERPT = 'Check the vault certificate with the readiness probe before a payments rollout.'
const UPDATED_EXCERPT = 'Use the readiness probe in staging before rotating a payments certificate.'
const SOURCE_TEXT = `# ${SOURCE_TITLE}\n## Certificate rollout\n${EXCERPT}`
const PROMPT = 'How do I validate the payments vault certificate before rolling out?'
const NOW = 1_800_000_000_000
const clock = { now: () => NOW }
const tempDirs: string[] = []
const closeables: Array<() => void | Promise<void>> = []

afterEach(async () => {
  for (const close of closeables.splice(0).reverse()) await close()
  for (const dir of tempDirs.splice(0)) fs.rmSync(dir, { recursive: true, force: true })
})

function tempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'memory-team-test-'))
  tempDirs.push(dir)
  return dir
}

function embedder(onEmbed?: (texts: string[]) => void): EmbeddingClient {
  return {
    dimensions: DIM,
    async embed(texts) {
      onEmbed?.(texts)
      return texts.map(() => EMBEDDING)
    }
  }
}

function discovery(what = EXCERPT, id = PERSONAL_ID): DiscoveryRecord {
  return { id, type: 'discovery', what, where: 'payments readiness probe', evidence: what,
    project: PROJECT, scope: 'project', confidence: 'verified', timestamp: NOW }
}

function documentReply(request: LlmCompletionRequest) {
  const { document, adminHints } = JSON.parse(request.messages[0]!.content)
  return {
    toolUse: { name: request.tools![0]!.name, input: { records: [{
      ...discovery(document.text), scope: adminHints.scope ?? 'environment', project: adminHints.project,
      section: document.section, sourceExcerpt: document.text
    }] } },
    usage: { ...emptyTokenUsage(), inputTokens: 15, outputTokens: 5 }
  }
}

function makeLlm(): LlmTransport {
  return {
    async complete(request) {
      const tool = request.tools?.[0]?.name
      if (tool === 'emit_document_records') return documentReply(request)
      if (tool === 'emit_reranked_memories') {
        return { toolUse: { name: tool, input: { selectedIndices: [0] } }, usage: emptyTokenUsage() }
      }
      if (tool) return { toolUse: { name: tool, input: { records: [] } }, usage: emptyTokenUsage() }
      return { text: JSON.stringify({ shouldPromote: false, confidence: 'high', reason: 'Payments-specific' }), usage: emptyTokenUsage() }
    }
  }
}

async function until<T>(read: () => T | Promise<T>, matches: (value: T) => boolean): Promise<T> {
  const deadline = Date.now() + 2000
  do {
    const value = await read()
    if (matches(value)) return value
    await Bun.sleep(5)
  } while (Date.now() < deadline)
  throw new Error('Timed out waiting for team test state')
}

function makeStores(options: { baseEmbedder?: EmbeddingClient; llm?: LlmTransport; dataDir?: string } = {}) {
  const root = options.dataDir ?? tempDir()
  const baseEmbedder = options.baseEmbedder ?? embedder()
  const llm = options.llm ?? makeLlm()
  const dbPool = new NamespaceDbPool({ dataDir: root, embeddingDim: DIM, clock })
  const vectorCache = new VectorIndexCache({ dim: DIM, clock })
  const teamStore = new TeamKnowledgeStore({ dataDir: root, baseEmbedder, llm, clock })
  closeables.push(async () => { await teamStore.stopExtraction(); teamStore.close(); dbPool.closeAll() })
  const personal = createNamespaceAdapters({ namespace: NAMESPACE, dbPool, vectorCache, clock, embedder: baseEmbedder })
  return { root, teamStore, personal, dbPool, vectorCache, baseEmbedder, llm }
}

function makeServer(enabled = true, llm = makeLlm()) {
  const root = tempDir()
  const server = createSidecarServer(loadProxyServerConfig({
    MEMORY_DATA_DIR: root, MEMORY_INTERNAL_SECRET: SECRET, OPENROUTER_API_KEY: 'test-embedding-key',
    MEMORY_TEAM_ENABLED: enabled ? 'true' : 'false'
  }), { baseEmbedder: embedder(), llm, clock })
  closeables.push(() => server.stop())
  return { server, root }
}

function request(server: MemorySidecarServer, route: string, method = 'GET', body?: unknown, headers?: Record<string, string>) {
  return server.handleRequest(new Request(`http://localhost/v1/memory/${route}`, {
    method,
    headers: { 'X-Memory-Internal-Secret': SECRET, 'Content-Type': 'application/json', ...headers },
    body: body === undefined ? undefined : JSON.stringify(body)
  }))
}

async function uploadAndPublish(server: MemorySidecarServer, content = SOURCE_TEXT) {
  const upload = await request(server, 'team/sources', 'POST', { content, scope: 'project', project: PROJECT })
  expect(upload.status).toBe(202)
  const { source: queued } = await upload.json()
  const route = `team/sources/${queued.id}`
  const draft = await until(async () => (await (await request(server, route)).json()).source, s => s.status === 'draft')
  const publish = await request(server, `${route}/publish`, 'POST', { records: draft.draftRecords })
  expect(publish.status).toBe(200)
  const list = await (await request(server, `team/records?sourceId=${queued.id}&deprecated=false`)).json()
  return { route, source: (await publish.json()).source, record: list.records[0] }
}

describe('HTML document normalization', () => {
  it('strips Confluence chrome and keeps links, entities, lists, tables, panels, and indented code', async () => {
    const html = `<!DOCTYPE html><html><head><title>Payments &amp; Vault &#x1F512;</title><style>should vanish</style></head>
      <body><div class="aui-header">Outside header</div><article>Alternate body</article>
      <div id="main-content"><h1>Rotation &lt;guide&gt;</h1>
      <div id="navigation">hidden navigation</div><div class="ia-splitter-left">hidden sidebar</div>
      <div class="page-metadata">hidden metadata</div><div id="comments-section">hidden comments</div>
      <div id="breadcrumbs">hidden crumbs</div><div id="likes-and-labels-container">hidden labels</div>
      <nav>hidden nav</nav><header>hidden header</header><footer>hidden footer</footer><aside>hidden aside</aside>
      <script>hidden script</script><noscript>hidden noscript</noscript><svg><text>hidden svg</text></svg>
      <h2>Checklist</h2><ol><li>First<li>Second</ol>
      <ul><li>Keep the key</li></ul>
      <table><tr><th>Operation<th>Endpoint<tr><td>Check<td>/api/vault</table>
      <pre><code>if ok:\n    run(&quot;x&quot;, &#39;y&#39;)\n\n\n    next</code></pre>
      <div class="confluence-information-macro confluence-information-macro-warning">
        <span class="confluence-information-macro-icon">hidden icon</span>
        <p>Verify&nbsp;UTC &#65; &#x42; &mdash; before retrying.</p>
      </div>
      <p><a href="https://wiki.example/?a=1&amp;b=2">Runbook</a>
      <a href="java&#x09;script:alert(1)">Unsafe label</a></p></div></body></html>`
    const document = await normalizeDocument({ content: html, filename: 'wiki.html' })
    expect(document.format).toBe('html')
    expect(document.title).toBe('Payments & Vault 🔒')
    expect(document.cleanedText).not.toMatch(/hidden|Alternate body|Outside header|alert\(/)
    expect(document.cleanedText).toContain('# Rotation <guide>\n\n## Checklist')
    expect(document.cleanedText).toContain('1. First\n2. Second')
    expect(document.cleanedText).toContain('- Keep the key')
    expect(document.cleanedText).toContain('| Operation | Endpoint |\n| --- | --- |\n| Check | /api/vault |')
    expect(document.cleanedText).toContain('if ok:\n    run("x", \'y\')\n\n\n    next')
    expect(document.cleanedText).toContain('**WARNING**\n\nVerify UTC A B — before retrying.')
    expect(document.cleanedText).toContain('[Runbook](<https://wiki.example/?a=1&b=2>) Unsafe label')
    const withoutChromeChange = await normalizeDocument({ content: html.replace('hidden navigation', 'hidden actions') })
    expect(withoutChromeChange.contentHash).toBe(document.contentHash)
    expect(document.contentHash).toMatch(/^[a-f0-9]{64}$/)
  })

  it('detects formats, uses the body or first heading, and accepts a supplied title', async () => {
    expect(await normalizeDocument({ content: '<body><h1>Body title</h1><p>Paragraph</p></body>' }))
      .toMatchObject({ title: 'Body title', format: 'html', cleanedText: '# Body title\n\nParagraph' })
    expect(await normalizeDocument({ content: '# Markdown title\r\n\r\nRun it.' }))
      .toMatchObject({ title: 'Markdown title', format: 'markdown', cleanedText: '# Markdown title\n\nRun it.' })
    expect(await normalizeDocument({ content: '# Text', format: 'text', title: 'Admin title' }))
      .toMatchObject({ title: 'Admin title', format: 'text', cleanedText: '# Text' })
  })
})

describe('TeamKnowledgeStore and composite retrieval', () => {
  it('publishes atomically into a warm index and retires superseded records while preserving explicitly approved IDs', async () => {
    let failEmbeddings = false
    const baseEmbedder = embedder(() => { if (failEmbeddings) throw new Error('Embedding unavailable') })
    const { teamStore } = makeStores({ baseEmbedder })
    const sourceUrl = 'https://wiki.example/payments'
    const initial = teamStore.uploadSource({ ...await normalizeDocument({ content: SOURCE_TEXT }), sourceUrl })
    const id = initial.source.id
    const draft = await until(() => teamStore.getSource(id)!, item => item.status === 'draft')
    const vectorParams = { query: '', embedding: EMBEDDING, vectorWeight: 1, keywordWeight: 0, minScore: 0 }
    expect(await teamStore.store.hybridSearch(vectorParams)).toEqual([])
    await expect(teamStore.publishSource(id, [{ ...draft.draftRecords[0], section: 43 }])).rejects.toThrow(/must be strings/)
    expect(await teamStore.publishSource(id, draft.draftRecords)).toMatchObject({
      publishedCount: 1, deprecatedCount: 0, source: { draftCount: 0, publishedCount: 1, publishedRecords: [{ kind: 'team' }] }
    })
    const [first] = await teamStore.store.hybridSearch(vectorParams)
    expect(first?.record).toMatchObject({ kind: 'team', teamSource: { id, revision: 1, url: sourceUrl } })
    const keptId = first!.record.id

    const unchanged = teamStore.uploadSource({ ...await normalizeDocument({ content: SOURCE_TEXT }), sourceId: id })
    expect(unchanged).toMatchObject({ unchanged: true, source: { status: 'published', revision: 1 } })
    teamStore.uploadSource({ ...await normalizeDocument({ content: SOURCE_TEXT.replace(EXCERPT, UPDATED_EXCERPT) }), sourceId: id })
    const edited = await until(() => teamStore.getSource(id)!, item => item.status === 'draft')
    failEmbeddings = true
    await expect(teamStore.publishSource(id, edited.draftRecords)).rejects.toThrow('Embedding unavailable')
    expect((await teamStore.store.hybridSearch(vectorParams)).map(h => h.record.id)).toEqual([keptId])
    expect(teamStore.getSource(id)?.status).toBe('draft')
    failEmbeddings = false
    const preserve = { id: keptId, preserve: true }
    expect(await teamStore.publishSource(id, [...edited.draftRecords, preserve])).toMatchObject({
      publishedCount: 1, deprecatedCount: 0, source: { revision: 2 }
    })
    const both = await teamStore.store.hybridSearch(vectorParams)
    expect(both).toHaveLength(2)
    const changed = both.find(hit => hit.record.id !== keptId)!
    expect(changed.record).toMatchObject({ teamSource: { id, revision: 2 }, sourceExcerpt: UPDATED_EXCERPT })

    expect(await teamStore.publishSource(id, [preserve], false)).toMatchObject({ publishedCount: 0, deprecatedCount: 0 })
    expect(await teamStore.store.hybridSearch(vectorParams)).toHaveLength(2)
    expect(await teamStore.publishSource(id, [preserve])).toMatchObject({ publishedCount: 0, deprecatedCount: 1 })
    expect(await teamStore.store.getById(changed.record.id)).toMatchObject({
      deprecated: true, deprecatedReason: 'Superseded by source revision 4'
    })
    expect((await teamStore.store.hybridSearch(vectorParams)).map(hit => hit.record.id)).toEqual([keptId])
    expect(teamStore.deleteSource(id)).toBe(1)
    expect(await teamStore.store.hybridSearch(vectorParams)).toEqual([])
    expect(teamStore.getSource(id)).toBeNull()
  })

  it('promotes only personal content, reuses its vector, and keeps team data outside the maintenance sweep', async () => {
    let embeds = 0
    const { personal, teamStore, baseEmbedder, dbPool, vectorCache, root, llm } = makeStores({ baseEmbedder: embedder(() => { embeds++ }) })
    await personal.store.insert({
      ...discovery(), embedding: EMBEDDING, sourceSessionId: 'private-session', sourceCompactionEpoch: 5,
      retrievalCount: 7, usageCount: 3, successCount: 4, failureCount: 2
    })
    const promoted = await teamStore.promotePersonalRecord(personal.store, PERSONAL_ID)
    expect(embeds).toBe(0)
    expect(promoted.id).toMatch(/^t_/)
    expect(promoted).toMatchObject({ kind: 'team', what: EXCERPT, retrievalCount: 0, usageCount: 0, successCount: 0, failureCount: 0 })
    expect(promoted.sourceSessionId).toBeUndefined()
    expect(promoted.sourceCompactionEpoch).toBeUndefined()
    expect(await personal.store.getById(PERSONAL_ID)).toMatchObject({ usageCount: 3, sourceSessionId: 'private-session' })
    expect(discoverNamespaces(root)).toEqual([NAMESPACE])
    expect(fs.existsSync(path.join(root, 'team', 'knowledge.db'))).toBe(true)
    const scheduler = new MaintenanceScheduler({
      dbPool, vectorCache, baseEmbedder, llm, clock, initialDelayMs: 0, intervalMs: 50,
      resolveOpenRouterApiKey: () => 'test-embedding-key'
    })
    closeables.push(() => scheduler.stop())
    scheduler.start()
    await until(() => dbPool.getDb(NAMESPACE).query('SELECT run_id FROM maintenance_runs').all(), rows => rows.length > 0)
    expect(dbPool.listOpenNamespaces()).toEqual([NAMESPACE])
    const teamDb = new Database(path.join(root, 'team', 'knowledge.db'), { readonly: true })
    try { expect(teamDb.query('SELECT run_id FROM maintenance_runs').all()).toEqual([]) } finally { teamDb.close() }
  })

  it('retrieves team-only repo records from catch-all paths and ranks each index independently across the BM25 cliff', async () => {
    const { teamStore, personal, dbPool, vectorCache, baseEmbedder, llm } = makeStores()
    const team = await teamStore.createRecord(discovery())
    const composite = new CompositeRetrievalStore(personal.store, teamStore.store)
    expect(composite.hasActiveRecords()).toBe(true)
    expect(composite.listActiveRepoProjects()).toEqual([PROJECT])
    expect(personal.store.hasActiveRecords()).toBe(false)
    const promptResult = await runPromptRetrieval({
      namespace: NAMESPACE, dbPool, vectorCache, baseEmbedder, llm, teamStore, clock,
      prompt: `In repo:payments, ${PROMPT}`, cwd: '/home/user', sessionId: 'retrieval-test', turns: []
    })
    expect(promptResult.injectedIds).toEqual([team.id])

    for (let index = 0; index < 26; index++) {
      const what = index < 2 ? 'certificate rollout readiness' : 'certificate permissions overview'
      await personal.store.insert({ ...discovery(what, `personal-${index}`), where: 'operations', embedding: EMBEDDING })
    }
    const query = { query: 'certificate rollout', limit: 2 }
    const bm25 = await composite.bm25Search(query)
    expect(bm25).toHaveLength(2)
    expect(bm25.map(hit => hit.bm25Rank)).toEqual([0, 0])
    expect(bm25.map(hit => hit.record.id)).toContain(team.id)
    expect(bm25[0]?.bm25Score).not.toBe(bm25[1]?.bm25Score)
    const keywordOnly = await composite.hybridSearch({ ...query, vectorWeight: 0, keywordWeight: 1 })
    expect(keywordOnly.map(hit => hit.record.id)).toEqual(bm25.map(hit => hit.record.id))
    const combined = await composite.hybridSearch({ ...query, embedding: EMBEDDING, minScore: 0, diagnostic: true })
    expect(combined.qualified.map(hit => hit.record.id)).toContain(team.id)
    const misses = await composite.hybridSearch({ query: '', embedding: OTHER_VECTOR, vectorWeight: 1,
      keywordWeight: 0, minSimilarity: 0.9, diagnostic: true })
    expect(misses.nearMisses.map(miss => miss.record.record.id)).toContain(team.id)
    await teamStore.stopExtraction()
    teamStore.close()
    expect((await composite.bm25Search(query)).every(hit => !hit.record.kind)).toBe(true)
  })

  it('runs document extraction serially, aborts on shutdown, and fails orphaned jobs on startup', async () => {
    const started: string[] = []
    const release = Promise.withResolvers<void>()
    let aborted = false
    const llm: LlmTransport = {
      async complete(req) {
        const { document } = JSON.parse(req.messages[0]!.content)
        started.push(document.text)
        if (document.text === EXCERPT) {
          await release.promise
        } else {
          await new Promise<void>((_, reject) => {
            req.signal?.addEventListener('abort', () => { aborted = true; reject(req.signal?.reason) }, { once: true })
          })
        }
        return documentReply(req)
      }
    }
    const root = tempDir()
    const teamStore = new TeamKnowledgeStore({ dataDir: root, baseEmbedder: embedder(), llm, clock })
    closeables.push(async () => { release.resolve(); await teamStore.stopExtraction(); teamStore.close() })
    const first = teamStore.uploadSource(await normalizeDocument({ content: EXCERPT })).source
    const second = teamStore.uploadSource(await normalizeDocument({ content: UPDATED_EXCERPT })).source
    await until(() => started.length, count => count === 1)
    expect(teamStore.getSource(first.id)?.status).toBe('extracting')
    expect(teamStore.getSource(second.id)?.status).toBe('extracting')
    release.resolve()
    await until(() => started.length, count => count === 2)
    expect(teamStore.getSource(first.id)?.status).toBe('draft')
    await teamStore.stopExtraction()
    expect(aborted).toBe(true)
    expect(teamStore.getSource(second.id)).toMatchObject({ status: 'failed' })
    const db = new Database(path.join(root, 'team', 'knowledge.db'))
    try { db.run("UPDATE team_sources SET status = 'extracting' WHERE id = ?", second.id) } finally { db.close() }
    teamStore.close()
    const restarted = new TeamKnowledgeStore({ dataDir: root, baseEmbedder: embedder(), clock })
    closeables.push(() => restarted.close())
    expect(restarted.getSource(second.id)).toMatchObject({ status: 'failed', errorMessage: 'Interrupted by server restart' })
  })
})

describe('Team Knowledge sidecar routes', () => {
  it('requires activation and valid namespaces only when relevant, with audit headers and a bounded upload', async () => {
    expect(loadProxyServerConfig({}).teamEnabled).toBe(false)
    expect(() => loadProxyServerConfig({ MEMORY_TEAM_ENABLED: 'sometimes' })).toThrow(/MEMORY_TEAM_ENABLED/)
    const disabled = makeServer(false)
    expect((await request(disabled.server, 'team/records')).status).toBe(404)
    expect(fs.existsSync(path.join(disabled.root, 'team'))).toBe(false)
    const { server } = makeServer()
    expect((await request(server, 'team/records', 'GET', undefined, { 'X-Memory-Namespace': '../team' })).status).toBe(400)
    expect((await request(server, 'team/records/promote', 'POST', { recordId: PERSONAL_ID })).status).toBe(400)
    expect((await request(server, 'team/sources', 'POST', { content: 'x' }, {
      'Content-Length': String(TEAM_MAX_BODY_BYTES + 1)
    })).status).toBe(413)
    const actor = { 'X-Memory-User-Id': 'operator%2F123', 'X-Memory-User-Name': encodeURIComponent('Łukasz Ops') }
    const upload = await request(server, 'team/sources', 'POST', { content: SOURCE_TEXT }, actor)
    expect(upload.status).toBe(202)
    const body = await upload.json()
    expect(body.source).toMatchObject({ title: SOURCE_TITLE, createdByUserId: 'operator/123', createdByName: 'Łukasz Ops' })
    expect(await (await request(server, 'team/sources')).json()).toMatchObject({ total: 1, sources: [{ id: body.source.id }] })
    const unchanged = await request(server, 'team/sources', 'POST', { content: SOURCE_TEXT, sourceId: body.source.id })
    expect(unchanged.status).toBe(200)
    expect(await unchanged.json()).toMatchObject({ unchanged: true })
    const forced = await request(server, 'team/sources', 'POST', {
      content: SOURCE_TEXT, sourceId: body.source.id, forceReextract: true
    }, actor)
    expect(forced.status).toBe(202)
    const sourcePath = `team/sources/${body.source.id}`
    await until(async () => (await (await request(server, sourcePath)).json()).source, s => s.status === 'draft')
    expect(await (await request(server, 'team/sources?status=draft&limit=1&offset=0')).json())
      .toMatchObject({ total: 1, sources: [{ id: body.source.id, draftCount: 1, publishedCount: 0 }] })
    expect(await (await request(server, 'team/sources?status=failed')).json()).toEqual({ total: 0, sources: [] })
    const manual = { ...discovery(), sourceExcerpt: 'Edited excerpt' }
    const published = await request(server, `${sourcePath}/publish`, 'POST', { records: [manual] }, actor)
    expect(published.status).toBe(200)
    expect(await published.json()).toMatchObject({
      source: { draftCount: 0, publishedCount: 1, publishedRecords: [{ kind: 'team', sourceExcerpt: manual.sourceExcerpt }] }
    })
    expect(await (await request(server, sourcePath, 'DELETE')).json()).toMatchObject({ deprecatedCount: 1 })
    expect((await request(server, `team/sources/${body.source.id}`)).status).toBe(404)
  })

  it('creates, lists, updates, deprecates, restores, and promotes records through admin routes', async () => {
    const { server } = makeServer()
    const nsHeader = { 'X-Memory-Namespace': NAMESPACE }
    const personalStore = createNamespaceAdapters({ namespace: NAMESPACE, dbPool: server.dbPool, vectorCache: server.vectorCache }).store
    await personalStore.insert({ ...discovery(), embedding: EMBEDDING })
    const promoted = await request(server, 'team/records/promote', 'POST', { recordId: PERSONAL_ID }, nsHeader)
    expect(promoted.status).toBe(201)
    const response = await request(server, 'team/records', 'POST', discovery())
    expect(response.status).toBe(201)
    const { record } = await response.json()
    expect(record).toMatchObject({ kind: 'team', scope: 'project' })
    const route = `team/records/${record.id}`
    expect((await request(server, route, 'PATCH', { kind: 'personal' })).status).toBe(400)
    expect(await (await request(server, route, 'PATCH', { evidence: 'Updated grounding for the readiness check.' })).json())
      .toMatchObject({ ok: true, record: { evidence: 'Updated grounding for the readiness check.' } })
    expect(await (await request(server, route)).json()).toMatchObject({ record: { id: record.id } })
    expect(await (await request(server, `${route}/deprecate`, 'POST', { reason: 'Archived by operations' })).json())
      .toMatchObject({ record: { deprecated: true } })
    const list = await (await request(server, 'team/records?q=certificate&deprecated=true&type=discovery&scope=project&project=repo%3Apayments&sort=recent&limit=1&offset=0')).json()
    expect(list).toMatchObject({ records: [{ id: record.id }], total: 1, limit: 1, offset: 0, stats: { activeCount: 1 } })
    expect(await (await request(server, `${route}/restore`, 'POST')).json()).toMatchObject({ record: { deprecated: false } })
    expect((await request(server, `me/records/${record.id}`, 'GET', undefined, { 'X-Memory-Namespace': 'knowledge' })).status).toBe(404)
  })

  it('filters MCP searches by kind and keeps all team mutations read-only', async () => {
    const { server } = makeServer()
    const { record } = await uploadAndPublish(server)
    const personalStore = createNamespaceAdapters({ namespace: NAMESPACE, dbPool: server.dbPool, vectorCache: server.vectorCache }).store
    await personalStore.insert({ ...discovery(), embedding: EMBEDDING })
    const callTool = async (name: string, args: Record<string, unknown>, namespace = NAMESPACE) => (await (await request(server, 'mcp', 'POST', {
      jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name, arguments: args }
    }, { 'X-Memory-Namespace': namespace })).json())
    const search = async (kind?: string, namespace?: string) => {
      const wire = await callTool('search_memories', { query: PROMPT, kind, project: PROJECT }, namespace)
      return JSON.parse(wire.result.content[0].text).records
    }
    const all = await search()
    expect(all.map((candidate: { id: string }) => candidate.id).sort()).toEqual([PERSONAL_ID, record.id].sort())
    expect(await search('personal')).toMatchObject([{ id: PERSONAL_ID }])
    expect(await search('team', OTHER_NAMESPACE)).toMatchObject([{ id: record.id, kind: 'team', readOnly: true, source: { title: SOURCE_TITLE } }])
    expect(await callTool('search_memories', { query: PROMPT, kind: 'bad' })).toMatchObject({ error: { code: -32602 } })
    for (const tool of ['update_memory', 'deprecate_memory', 'restore_memory']) {
      const output = await callTool(tool, { id: record.id.slice(0, 8), evidence: 'changed', reason: 'Admin test' })
      expect(output.result).toMatchObject({ isError: true, content: [{ text: 'Team Knowledge records are read-only through MCP.' }] })
    }
    expect(await (await request(server, `team/records/${record.id}`)).json()).toMatchObject({ record: { evidence: EXCERPT, deprecated: false } })
  })

  it('injects matching team fixes into raw failed Bash turns without calling retrieval models', async () => {
    let calls = 0
    const { server } = makeServer(true, {
      async complete() { calls++; return { usage: emptyTokenUsage() } }
    })
    const failure = 'SQLITE_BUSY: database is locked during cargo test --package payments'
    const resolution = 'Set PAYMENTS_SQLITE_LOCK=1 before testing.'
    const created = await request(server, 'team/records', 'POST', {
      type: 'error', project: PROJECT, scope: 'project', errorText: failure, errorType: 'SQLITE_BUSY',
      resolution, context: { tool: 'cargo' }
    })
    expect(created.status).toBe(201)
    const { record } = await created.json()
    const prepare = await request(server, 'prepare', 'POST', {
      model: 'claude-sonnet-5-6', stream: true,
      tools: [{ name: 'Bash', description: 'Run shell commands', input_schema: { type: 'object' } }],
      system: [{ type: 'text', text: 'System prompt\n<env>\nPrimary working directory: /srv/code/payments\n</env>' }],
      messages: [
        { role: 'user', content: 'Test the payments repo' },
        { role: 'assistant', content: [{
          type: 'tool_use', id: 'toolu_test', name: 'Bash', input: { command: 'cargo test --package payments' }
        }] },
        { role: 'user', content: [{
          type: 'tool_result', tool_use_id: 'toolu_test', is_error: true, content: failure
        }] }
      ]
    }, {
      'X-Memory-Wire-Format': 'raw', 'X-Memory-Namespace': NAMESPACE,
      'X-Memory-Provider': 'anthropic', 'X-Memory-Path': '/v1/messages', 'X-Memory-Session-Id': 'team-error-session',
      'X-Memory-Headers': JSON.stringify({ 'x-app': 'cli', 'user-agent': 'claude-cli/2.1.330' })
    })
    expect(prepare.headers.get('x-memory-kind')).toBe('failure')
    expect(JSON.parse(prepare.headers.get('x-memory-injected-ids') ?? '[]')).toEqual([record.id])
    const body = await prepare.json()
    const injected = body.messages[2].content[0].content
    expect(injected).toContain('[Team | repo:payments | just now]')
    expect(injected).toContain(resolution)
    expect(calls).toBe(0)
  })

  it('includes team provenance in simulator and session detail and routes retrieval and verdict counters safely', async () => {
    let helpfulId: string | undefined
    let visibleToExtractor = false
    const { server } = makeServer(true, {
      async complete(req) {
        const tool = req.tools?.[0]?.name
        if (tool === 'emit_document_records') return documentReply(req)
        if (tool === 'emit_reranked_memories') return makeLlm().complete(req)
        visibleToExtractor ||= !!helpfulId && req.messages[0]!.content.includes(helpfulId)
        const helpfulSummary = 'The certificate readiness check helped with rollout validation.'
        return {
          toolUse: { name: tool ?? '', input: {
            records: [], helpfulMemoryIds: [helpfulId], helpfulIds: [helpfulId], helpfulSummary
          } }, usage: emptyTokenUsage()
        }
      }
    })
    const { record } = await uploadAndPublish(server)
    helpfulId = record.id
    const namespace = OTHER_NAMESPACE
    const nsHeader = { 'X-Memory-Namespace': namespace }
    expect(await (await request(server, 'me/stats', 'GET', undefined, nsHeader)).json())
      .toMatchObject({ activeCount: 0, teamEnabled: true, teamActiveCount: 1 })
    const simulate = await request(server, 'me/simulate', 'POST', { prompt: PROMPT, project: PROJECT }, nsHeader)
    expect(simulate.status).toBe(200)
    const provenance = { kind: 'team', teamSource: { title: SOURCE_TITLE, revision: 1 } }
    expect(await simulate.json()).toMatchObject({ results: [{ record: provenance }], injectedRecords: [provenance] })

    const sessionId = 'team-session'
    const provider = 'anthropic'
    const userId = 'team-user'
    const db = server.dbPool.getDb(namespace)
    const observerStore = new SqliteSessionObserverStore({ namespace, dbPool: server.dbPool, clock })
    createNamespaceAdapters({ namespace, dbPool: server.dbPool, vectorCache: server.vectorCache })
      .settingsStore.saveSettings({ extractionMinTokens: 0 })
    const events = [
      { type: 'user' as const, text: PROMPT, timestampMs: NOW - 10 },
      { type: 'assistant' as const, text: EXCERPT, timestampMs: NOW }
    ]
    observerStore.appendEvents({ sessionId, provider, userId, project: PROJECT, events })
    createSqliteSessionInjectionRepo().commitInjectionTx(db, {
      sessionId, provider, userId, epoch: 0, anchorKey: 'prompt', anchorKind: 'prompt', occurrenceIdx: 0,
      injectedText: EXCERPT, memoryIds: [record.id], nowMs: NOW - 10,
      injectedMemories: [{ id: record.id, type: 'discovery', snippet: EXCERPT, injectedAt: NOW - 10 }],
      project: PROJECT
    })
    await server.observer.flushSession(namespace, sessionId, 'idle', { provider })
    expect(visibleToExtractor).toBe(true)
    expect(db.query('SELECT id FROM pending_helpful_notices').all()).toEqual([])
    expect(db.query('SELECT id FROM memories').all()).toEqual([])
    const detailRoute = `me/sessions/${sessionId}`
    const detail = await request(server, detailRoute, 'GET', undefined, nsHeader)
    expect(await detail.json()).toMatchObject({ injectedMemories: [{
      ...provenance, memoryId: record.id, exists: true, effectiveVerdict: 'helpful', recordStats: { retrievalCount: 1, usageCount: 1 }
    }] })
    const verdict = await request(server, `${detailRoute}/verdicts`, 'POST', { memoryId: record.id, verdict: 'unhelpful', provider }, nsHeader)
    expect(await verdict.json()).toMatchObject({ usageDelta: -1, recordStats: { retrievalCount: 1, usageCount: 0 } })
  })
})
