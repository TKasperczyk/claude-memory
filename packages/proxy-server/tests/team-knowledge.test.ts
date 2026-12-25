import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { Database } from 'bun:sqlite'
import { afterEach, describe, expect, it } from 'bun:test'
import {
  DEFAULT_RETRIEVAL_SETTINGS,
  MAX_PROCEDURE_STEPS,
  emptyTokenUsage,
  searchRankedCandidates,
  type DiscoveryRecord,
  type EmbeddingClient,
  type LlmCompletionRequest,
  type LlmTransport,
  type MemoryRecord
} from '@claude-memory/core'
import { CompositeRetrievalStore } from '../src/composite-store.js'
import { loadProxyServerConfig } from '../src/config.js'
import { discoverNamespaces, NamespaceDbPool } from '../src/db.js'
import { normalizeDocument } from '../src/html-extract.js'
import { MaintenanceScheduler } from '../src/maintenance-scheduler.js'
import { runPromptRetrieval } from '../src/retrieval-service.js'
import { extractSessionDelta, writeSessionUsefulness } from '../src/session-extractor.js'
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
const HISTORY_PREVIEW = { topic: 'Certificate check', detail: 'Check the certificate before rolling out.' }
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

function embedder(onEmbed?: (texts: string[], apiKey?: string) => void): EmbeddingClient {
  return {
    dimensions: DIM,
    async embed(texts, options) {
      onEmbed?.(texts, options?.apiKey)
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
      section: document.section, sourceExcerpt: document.text, historyPreview: HISTORY_PREVIEW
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

function makeServer(
  enabled = true, llm = makeLlm(), baseEmbedder = embedder(), env: Record<string, string> = {}
) {
  const root = tempDir()
  const server = createSidecarServer(loadProxyServerConfig({
    MEMORY_DATA_DIR: root, MEMORY_INTERNAL_SECRET: SECRET, OPENROUTER_API_KEY: 'test-embedding-key',
    MEMORY_TEAM_ENABLED: enabled ? 'true' : 'false', ...env
  }), { baseEmbedder, llm, clock })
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
      <body><div class="aui-header">Outside header</div><header>hidden header</header><article>Alternate body</article>
      <div id="main-content"><h1>Rotation &lt;guide&gt;</h1>
      <div id="navigation">hidden navigation</div><div class="ia-splitter-left">hidden sidebar</div>
      <div class="page-metadata">hidden metadata</div><div id="comments-section">hidden comments</div>
      <div id="breadcrumbs">hidden crumbs</div><div id="likes-and-labels-container">hidden labels</div>
      <nav>hidden nav</nav><footer>hidden footer</footer><aside>hidden aside</aside>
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

  it('handles saved-page prologs, omitted table endings, self-closing anchors, and hidden content', async () => {
    const content = `<!-- Saved by browser -->
      <?xml version="1.0"?><!-- export -->
      <html><body><header><h1>Page chrome</h1></header>
      <article><header><h1>Document heading</h1><p>Document intro</p></header>
      <a href="/unused"/><p>Standalone section</p>
      <template><div>Invisible template</div></template><p hidden>Invisible attribute</p>
      <p aria-hidden=" TRUE ">Invisible ARIA</p><p style="color: red; Display : none !important">Invisible display</p>
      <p style="visibility: hidden;">Invisible visibility</p><p aria-hidden="false">Visible ARIA</p>
      <table><thead><tr><th>Operation<th>Endpoint<tbody><tr><td>Run<td>/health<tfoot><tr><td>API<td>v1</table>
      </article></body></html>`
    const document = await normalizeDocument({ content })
    expect(document.format).toBe('html')
    expect(document.title).toBe('Document heading')
    expect(document.cleanedText).toContain('# Document heading\n\nDocument intro')
    expect(document.cleanedText).toContain('Standalone section\n\nVisible ARIA')
    expect(document.cleanedText).not.toMatch(/Page chrome|Invisible|\[Standalone section\]/)
    expect(document.cleanedText).toContain('| Operation | Endpoint |\n| --- | --- |\n| Run | /health |\n| API | v1 |')
    const fallback = '<body><header><h1>Chrome</h1></header><section><header><h1>Body title</h1></header></section></body>'
    expect((await normalizeDocument({ content: fallback })).title).toBe('Body title')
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
  it('publishes atomically into a warm index and supports both appending and replacing records', async () => {
    let failEmbeddings = false
    const baseEmbedder = embedder(() => { if (failEmbeddings) throw new Error('Embedding unavailable') })
    const { teamStore } = makeStores({ baseEmbedder })
    const sourceUrl = 'https://wiki.example/payments'
    const initial = teamStore.uploadSource({ ...await normalizeDocument({ content: SOURCE_TEXT }), sourceUrl })
    const id = initial.source.id
    const draft = await until(() => teamStore.getSource(id)!, item => item.status === 'draft')
    expect(draft.draftRecords[0]?.historyPreview).toEqual(HISTORY_PREVIEW)
    const vectorParams = { query: '', embedding: EMBEDDING, vectorWeight: 1, keywordWeight: 0, minScore: 0 }
    expect(await teamStore.store.hybridSearch(vectorParams)).toEqual([])
    await expect(teamStore.publishSource(id, [{ ...draft.draftRecords[0], section: 43 }])).rejects.toThrow(/must be strings/)
    expect(await teamStore.publishSource(id, draft.draftRecords)).toMatchObject({
      publishedCount: 1, deprecatedCount: 0,
      source: { draftCount: 0, publishedCount: 1, publishedRecords: [{ kind: 'team', historyPreview: HISTORY_PREVIEW }] }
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
    expect(await teamStore.publishSource(id, edited.draftRecords, { replaceExisting: false })).toMatchObject({
      publishedCount: 1, deprecatedCount: 0, source: { revision: 2 }
    })
    const both = await teamStore.store.hybridSearch(vectorParams)
    expect(both).toHaveLength(2)
    const changed = both.find(hit => hit.record.id !== keptId)!
    expect(changed.record).toMatchObject({ teamSource: { id, revision: 2 }, sourceExcerpt: UPDATED_EXCERPT })

    expect(await teamStore.publishSource(id, [edited.draftRecords[0]])).toMatchObject({ publishedCount: 1, deprecatedCount: 2 })
    expect(await teamStore.store.getById(changed.record.id)).toMatchObject({
      deprecated: true, deprecatedReason: 'Superseded by source revision 3'
    })
    expect((await teamStore.store.hybridSearch(vectorParams)).map(hit => hit.record.id)).not.toContain(keptId)
    expect(teamStore.deleteSource(id)).toBe(1)
    expect(await teamStore.store.hybridSearch(vectorParams)).toEqual([])
    expect(teamStore.getSource(id)).toBeNull()
  })

  it('allows only publishable promotion fields and rejects deprecated or overlong personal records', async () => {
    const { personal, teamStore } = makeStores()
    const privateText = 'personal-only details'
    const sourcePath = '/workspace/payments'
    const procedure = { name: 'Roll out safely', steps: ['  Verify backup  '], prerequisites: ['Have credentials'], verification: 'Read logs' }
    const records: MemoryRecord[] = [{
      ...discovery(), id: 'command-to-promote', scope: 'environment', project: sourcePath,
      type: 'command', command: 'deploy --dry-run', exitCode: 0, outcome: 'success',
      truncatedOutput: privateText, context: { project: sourcePath, cwd: '/home/private', intent: 'Deploy safely' },
      resolution: 'Verified plan.'
    }, {
      id: 'error-to-promote', type: 'error', scope: 'project', context: { project: sourcePath, file: 'service.ts', tool: 'bun' },
      errorText: 'Persistent failure', errorType: 'Error', cause: 'Bad config', resolution: 'Fix config'
    }, {
      id: 'procedure-to-promote', type: 'procedure', project: sourcePath, context: { project: sourcePath }, ...procedure
    }, {
      id: 'warning-to-promote', type: 'warning', scope: 'global', project: sourcePath,
      avoid: 'Skip the backup', useInstead: 'Back up before deployment', reason: 'Changes are destructive', severity: 'critical',
      sourceRecordIds: ['private-id'], synthesizedAt: NOW - 5
    }, discovery()]
    const metadata = { volatility: 'stable' as const, ttlDays: 60, entities: ['vault.example'] }
    const promoted: MemoryRecord[] = []
    for (const record of records) {
      const decorated: MemoryRecord = {
        ...record, ...metadata, sourceSessionId: 'private-id', sourceCompactionEpoch: 5, sourceExcerpt: privateText,
        observedAt: NOW - 500, usageCount: 17, lastConflictCheck: NOW - 8, generalized: true, supersedes: 'private-id'
      }
      Object.assign(decorated, { privateFutureField: privateText })
      await personal.store.insert(decorated)
      const result = await teamStore.promotePersonalRecord(personal.store, record.id)
      promoted.push(result)
      expect(result).toMatchObject({ ...metadata, kind: 'team', usageCount: 0, lastConflictCheck: 0, generalized: false })
      expect(JSON.stringify(result)).not.toMatch(/private-id|privateFutureField|personal-only details|\/home\/private/)
      expect(result.observedAt).toBeUndefined()
    }
    expect(promoted[0]).toMatchObject({ type: 'command', project: '', context: { project: '', cwd: '', intent: 'Deploy safely' } })
    expect(promoted[1]).toMatchObject({ type: 'error', project: PROJECT, context: { project: PROJECT, file: 'service.ts', tool: 'bun' } })
    expect(promoted[2]).toMatchObject({ type: 'procedure', project: PROJECT, ...procedure, steps: ['Verify backup'], context: { project: PROJECT } })
    expect(promoted[3]).toMatchObject({ type: 'warning', project: '' })
    expect(promoted[3]).not.toHaveProperty('synthesizedAt')
    expect(promoted[4]).toMatchObject({ type: 'discovery', what: EXCERPT })
    await personal.store.patchMany([PERSONAL_ID], { deprecated: true })
    await expect(teamStore.promotePersonalRecord(personal.store, PERSONAL_ID)).rejects.toThrow('Deprecated personal records cannot be promoted')
    const longId = 'long-personal-procedure'
    await personal.store.insert({
      id: longId, type: 'procedure', scope: 'project', project: PROJECT, context: { project: PROJECT },
      ...procedure, steps: Array(MAX_PROCEDURE_STEPS + 1).fill('Run a check')
    })
    await expect(teamStore.promotePersonalRecord(personal.store, longId)).rejects.toThrow(/at most 5 steps/)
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

  it('uses exact ranks and relevance scores for native FTS5 and retains vector utility weighting', async () => {
    const { teamStore, personal } = makeStores()
    const corpusRows = 26
    for (let index = 0; index < corpusRows; index++) {
      const row = discovery(index === 0 ? 'certificate certificate certificate' : 'certificate matters', `fts-${index}`)
      await personal.store.insert({ ...row, where: 'payments', evidence: 'runbook', embedding: EMBEDDING })
    }
    const query = { query: 'certificate', limit: 3, project: PROJECT }
    const composite = new CompositeRetrievalStore(personal.store, teamStore.store)
    const native = await composite.bm25Search(query)
    expect(native.map(hit => hit.bm25Rank)).toEqual([0, 1, 1])
    const scoreDifference = native[0]!.bm25Score! - native[1]!.bm25Score!
    expect(scoreDifference).toBeGreaterThan(0)
    expect(scoreDifference).toBeLessThan(1e-6)
    const keywordParams = { ...query, keywordWeight: 1, vectorWeight: 0 }
    const keyword = await composite.hybridSearch(keywordParams)
    expect(keyword.map(hit => hit.bm25Rank)).toEqual(native.map(hit => hit.bm25Rank))
    expect(keyword.map(hit => hit.bm25Score)).toEqual(native.map(hit => hit.bm25Score))
    expect(keyword.every(hit => hit.score >= 1)).toBe(true)
    const ranked = await searchRankedCandidates({
      rawKeywordQueries: [query.query], settings: DEFAULT_RETRIEVAL_SETTINGS,
      project: PROJECT, sourceLimit: 3, resultLimit: 3
    }, composite)
    expect(ranked.results).toHaveLength(3)

    const teamId = 't_utility'
    await teamStore.store.insert({
      ...discovery('Runbook for common changes', teamId),
      retrievalCount: 100, usageCount: 90, embedding: [0.98, 0.2, 0, 0]
    })
    const vectorParams = { query: '', embedding: EMBEDDING, limit: 1, keywordWeight: 0, vectorWeight: 1 }
    const vector = await composite.hybridSearch({ ...vectorParams, usageRatioWeight: 0.2 })
    expect(vector[0]?.record.id).toBe(teamId)
    expect(vector[0]?.similarity).toBeLessThan(1)
    const unweighted = await composite.hybridSearch({ ...vectorParams, usageRatioWeight: 0 })
    expect(unweighted[0]?.record.id).not.toBe(teamId)
  })

  it('keeps incrementally maintained indexes warm until their idle sweep', async () => {
    let now = NOW
    const baseEmbedder = embedder()
    const teamStore = new TeamKnowledgeStore({
      dataDir: tempDir(), baseEmbedder, clock: { now: () => now }, vectorIdleTtlMs: 20, dbIdleTtlMs: 0
    })
    closeables.push(() => teamStore.close())
    const record = await teamStore.createRecord(discovery())
    const vectorParams = { query: '', embedding: EMBEDDING, keywordWeight: 0, vectorWeight: 1 }
    const search = () => teamStore.store.hybridSearch(vectorParams)
    expect((await search())[0]?.record.id).toBe(record.id)
    await teamStore.store.incrementCounters([{ id: record.id, retrievalDelta: 1, usageDelta: 1 }])
    await teamStore.store.update(record.id, { evidence: 'Updated grounding' })
    await teamStore.store.patchMany([record.id], { deprecated: true })
    await teamStore.store.patchMany([record.id], { deprecated: false })
    expect(teamStore.evictIdle()).toBe(0)
    now += 20
    expect(teamStore.evictIdle()).toBe(1)
    expect(teamStore.evictIdle()).toBe(0)
    expect((await search())[0]?.record).toMatchObject({ evidence: 'Updated grounding', usageCount: 1 })
  })

  it('aborts superseded and deleted extraction jobs before starting the next source', async () => {
    const started: string[] = []
    const aborted: string[] = []
    const llm: LlmTransport = {
      async complete(req) {
        const { document } = JSON.parse(req.messages[0]!.content)
        const text = document.text as string
        started.push(text)
        if (text !== 'Final source') {
          await new Promise<void>((_, reject) => {
            req.signal?.addEventListener('abort', () => { aborted.push(text); reject(req.signal?.reason) }, { once: true })
          })
        }
        return documentReply(req)
      }
    }
    const { teamStore } = makeStores({ llm })
    const source = teamStore.uploadSource(await normalizeDocument({ content: EXCERPT })).source
    await until(() => started.length, count => count === 1)
    teamStore.uploadSource({ ...await normalizeDocument({ content: UPDATED_EXCERPT }), sourceId: source.id })
    await until(() => started.length, count => count === 2)
    expect(aborted).toEqual([EXCERPT])
    expect(teamStore.getSource(source.id)?.status).toBe('extracting')
    const next = teamStore.uploadSource(await normalizeDocument({ content: 'Final source' })).source
    teamStore.deleteSource(source.id)
    await until(() => teamStore.getSource(next.id)!, item => item.status === 'draft')
    expect(aborted).toEqual([EXCERPT, UPDATED_EXCERPT])
    expect(teamStore.getSource(source.id)).toBeNull()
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
    await personalStore.insert({ ...discovery(), embedding: EMBEDDING, historyPreview: HISTORY_PREVIEW })
    const personalFilters = { q: 'certificate', sourceId: 'unused-for-personal' }
    expect(personalStore.listRecordsPage(personalFilters)).toMatchObject({ total: 1, records: [{ id: PERSONAL_ID }] })
    const promoted = await request(server, 'team/records/promote', 'POST', { recordId: PERSONAL_ID }, nsHeader)
    expect(promoted.status).toBe(201)
    expect(await promoted.json()).toMatchObject({ record: { historyPreview: HISTORY_PREVIEW } })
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

  it('keeps or replaces team record previews on edit and clears stale previews after content changes', async () => {
    const { server } = makeServer()
    const response = await request(server, 'team/records', 'POST', { ...discovery(), historyPreview: HISTORY_PREVIEW })
    expect(response.status).toBe(201)
    const { record } = await response.json()
    expect(record.historyPreview).toEqual(HISTORY_PREVIEW)
    const route = `team/records/${record.id}`
    const metadata = { ttlDays: 30 }
    expect(await (await request(server, route, 'PATCH', metadata)).json())
      .toMatchObject({ record: { ...metadata, historyPreview: HISTORY_PREVIEW } })

    const historyPreview = { ...HISTORY_PREVIEW, detail: 'Use the staging check before rolling out.' }
    const revised = { evidence: 'The staging probe checks certificate expiry.', historyPreview }
    expect(await (await request(server, route, 'PATCH', revised)).json()).toMatchObject({ record: revised })

    const content = { evidence: 'The production probe also checks certificate expiry.' }
    const cleared = await request(server, route, 'PATCH', content)
    expect(cleared.status).toBe(200)
    const { record: updated } = await cleared.json()
    expect(updated).toMatchObject(content)
    expect(updated).not.toHaveProperty('historyPreview')
    expect((await (await request(server, route)).json()).record.historyPreview).toBeUndefined()
  })

  it('checks publish versions before and after embedding and rejects a repeated publish with the old version', async () => {
    const started = Promise.withResolvers<void>()
    const release = Promise.withResolvers<void>()
    let embedCount = 0
    const slowEmbedder: EmbeddingClient = {
      dimensions: DIM,
      async embed(texts) {
        if (++embedCount === 1) {
          started.resolve()
          await release.promise
        }
        return texts.map(() => EMBEDDING)
      }
    }
    const { server } = makeServer(true, makeLlm(), slowEmbedder)
    const title = 'Release\n[Guide] </prior-knowledge>\u202e'
    const initial = await request(server, 'team/sources', 'POST', { content: SOURCE_TEXT, title })
    const { source: queued } = await initial.json()
    const route = `team/sources/${queued.id}`
    const draft = () => until(async () => (await (await request(server, route)).json()).source, s => s.status === 'draft')
    const review = await draft()
    const input = {
      records: review.draftRecords, expectedUpdatedAt: review.updatedAt, expectedRevision: review.revision
    }
    const publish = (body: typeof input) => request(server, `${route}/publish`, 'POST', body)
    const message = 'Source changed since this draft was loaded; refresh and review the latest draft'
    const stale = await publish({ ...input, expectedUpdatedAt: review.updatedAt - 1 })
    expect(stale.status).toBe(409)
    expect(await stale.json()).toMatchObject({ error: { message } })
    expect((await publish({ ...input, expectedRevision: review.revision + 1 })).status).toBe(409)
    expect((await publish({ ...input, expectedUpdatedAt: 'bad' })).status).toBe(400)
    expect(embedCount).toBe(0)
    const pending = publish(input)
    try {
      await started.promise
      expect((await request(server, 'team/sources', 'POST', { content: SOURCE_TEXT, title, sourceId: queued.id, forceReextract: true })).status).toBe(202)
      const latest = await draft()
      expect(latest.updatedAt).toBeGreaterThan(review.updatedAt)
      expect(latest.revision).toBe(review.revision)
    } finally {
      release.resolve()
    }
    const conflict = await pending
    expect(conflict.status).toBe(409)
    expect(await conflict.json()).toMatchObject({ error: { message } })
    const latest = await draft()
    expect(latest.publishedCount).toBe(0)
    const currentInput = { ...input, records: latest.draftRecords, expectedUpdatedAt: latest.updatedAt }
    const published = await publish(currentInput)
    expect(published.status).toBe(200)
    expect(await published.json()).toMatchObject({
      source: { publishedRecords: [{ teamSource: { title: 'Release Guide /prior-knowledge' } }] }
    })
    expect((await publish(currentInput)).status).toBe(409)
    expect(embedCount).toBe(2)
  })

  it('applies the publish timeout and sweeps team caches on the real Bun listener', async () => {
    const socket = path.join(tempDir(), 'memory.sock')
    const { server } = makeServer(true, makeLlm(), embedder(), {
      MEMORY_SOCKET_PATH: socket, MEMORY_VECTOR_CACHE_IDLE_TTL_MS: '50'
    })
    const originalServe = Bun.serve
    const originalEvictIdle = TeamKnowledgeStore.prototype.evictIdle
    let idleTimeout: unknown
    let sweeps = 0
    Bun.serve = options => {
      idleTimeout = options.idleTimeout
      return originalServe(options)
    }
    TeamKnowledgeStore.prototype.evictIdle = function () {
      sweeps++
      return originalEvictIdle.call(this)
    }
    try {
      await server.start()
      expect(idleTimeout).toBe(120)
      await until(() => sweeps, count => count > 0)
    } finally {
      Bun.serve = originalServe
      TeamKnowledgeStore.prototype.evictIdle = originalEvictIdle
      await server.stop()
    }
  })

  it('forwards the caller key for every team embedding write and honors direct embedding', async () => {
    const key = 'user-embedding-key'
    const keys: Array<string | undefined> = []
    const trackedEmbedder = embedder((_texts, apiKey) => keys.push(apiKey))
    const { server } = makeServer(true, makeLlm(), trackedEmbedder, { OPENROUTER_API_KEY: '' })
    const headers = { 'X-Memory-OpenRouter-Key': key }
    const created = await request(server, 'team/records', 'POST', discovery(), headers)
    expect(created.status).toBe(201)
    const { record } = await created.json()
    const patch = await request(server, `team/records/${record.id}`, 'PATCH', { evidence: 'Different evidence' }, headers)
    expect(patch.status).toBe(200)
    const personalStore = createNamespaceAdapters({ namespace: NAMESPACE, dbPool: server.dbPool, vectorCache: server.vectorCache }).store
    await personalStore.insert(discovery())
    const promotionHeaders = { ...headers, 'X-Memory-Namespace': NAMESPACE }
    expect((await request(server, 'team/records/promote', 'POST', { recordId: PERSONAL_ID }, promotionHeaders)).status).toBe(201)
    await personalStore.patchMany([PERSONAL_ID], { deprecated: true })
    const archived = await request(server, 'team/records/promote', 'POST', { recordId: PERSONAL_ID }, promotionHeaders)
    expect(archived.status).toBe(409)
    expect(await archived.json()).toMatchObject({ error: { message: 'Deprecated personal records cannot be promoted' } })
    const { source } = await (await request(server, 'team/sources', 'POST', { content: SOURCE_TEXT })).json()
    const route = `team/sources/${source.id}`
    const draft = await until(async () => (await (await request(server, route)).json()).source, s => s.status === 'draft')
    expect((await request(server, `${route}/publish`, 'POST', { records: draft.draftRecords }, headers)).status).toBe(200)
    expect(keys).toEqual([key, key, key, key])

    const directKey = 'direct-embedding-key'
    const direct = makeServer(true, makeLlm(), trackedEmbedder, {
      EMBEDDING_DIRECT: 'true', EMBEDDING_BASE_URL: 'http://localhost:10347/v1', EMBEDDING_API_KEY: directKey
    })
    expect((await request(direct.server, 'team/records', 'POST', discovery(), headers)).status).toBe(201)
    expect(keys.at(-1)).toBe(directKey)
  })

  it('clears optional team fields and project context while retaining update validation', async () => {
    const { server } = makeServer()
    const create = async (input: Record<string, unknown>) => {
      const response = await request(server, 'team/records', 'POST', input)
      expect(response.status).toBe(201)
      const { record } = await response.json()
      return `team/records/${record.id}`
    }
    const route = await create({
      type: 'procedure', name: 'Rotate the certificate', steps: ['Check backup'], scope: 'project', project: PROJECT,
      prerequisites: ['Stop traffic'], verification: 'Read logs', sourceExcerpt: EXCERPT
    })
    const tooManySteps = await request(server, route, 'PATCH', { steps: Array(MAX_PROCEDURE_STEPS + 1).fill('Run check') })
    expect(tooManySteps.status).toBe(400)
    expect(await tooManySteps.json()).toMatchObject({ error: { message: 'Invalid update field(s): steps (maximum 5)' } })
    const clearing = await request(server, route, 'PATCH', {
      scope: 'global', prerequisites: [], verification: null, sourceExcerpt: ''
    })
    expect(clearing.status).toBe(200)
    const { record } = await clearing.json()
    expect(record).toMatchObject({ project: '', scope: 'global', context: {}, steps: ['Check backup'] })
    for (const field of ['prerequisites', 'verification', 'sourceExcerpt']) expect(record).not.toHaveProperty(field)
    expect(record.context).not.toHaveProperty('project')
    const commandRoute = await create({ type: 'command', command: 'bun test', exitCode: 0, outcome: 'success', resolution: 'Worked' })
    expect((await (await request(server, commandRoute, 'PATCH', { resolution: '' })).json()).record).not.toHaveProperty('resolution')
    const errorRoute = await create({
      type: 'error', errorText: 'Persistent failure', errorType: 'Error', cause: 'Bad config', resolution: 'Fix config',
      scope: 'environment', project: PROJECT
    })
    const error = await request(server, errorRoute, 'PATCH', { cause: null, clearProject: true })
    expect(error.status).toBe(200)
    const { record: errorRecord } = await error.json()
    expect(errorRecord).not.toHaveProperty('cause')
    expect(errorRecord).toMatchObject({ project: '', resolution: 'Fix config' })
    expect((await request(server, errorRoute, 'PATCH', { resolution: null })).status).toBe(400)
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

  it('suppresses mixed Casper summaries and retries team retrieval counts before advancing the cursor', async () => {
    const { teamStore, personal, dbPool, vectorCache, baseEmbedder, llm } = makeStores()
    const db = dbPool.getDb(NAMESPACE)
    await personal.store.insert(discovery())
    const team = await teamStore.createRecord(discovery(UPDATED_EXCERPT))
    const observerStore = new SqliteSessionObserverStore({ namespace: NAMESPACE, dbPool, clock })
    const sessionId = 'mixed-session'
    const provider = 'anthropic'
    const userId = 'notices-user'
    const session = observerStore.appendEvents({ sessionId, provider, userId, project: PROJECT, events: [] })
    const candidates = [PERSONAL_ID, team.id].map(id => ({
      id, type: 'discovery' as const, snippet: EXCERPT, injectedAt: NOW
    }))
    createSqliteSessionInjectionRepo().commitInjectionTx(db, {
      sessionId, provider, userId, epoch: 0, anchorKey: 'prompt', anchorKind: 'prompt', occurrenceIdx: 0,
      injectedText: EXCERPT, memoryIds: candidates.map(candidate => candidate.id), nowMs: NOW, injectedMemories: candidates
    })
    const warnings: string[] = []
    const logger = { info() {}, warn(message: string) { warnings.push(message) }, error() {} }
    await writeSessionUsefulness({
      db, store: personal.store, observerStore, teamStore, session, candidates,
      helpfulIds: new Set(candidates.map(candidate => candidate.id)),
      helpfulSummary: 'Personal notes and the team runbook both helped.', ratedAt: NOW, logger
    })
    expect(db.query('SELECT id FROM pending_helpful_notices').all()).toEqual([])
    expect(await personal.store.getById(PERSONAL_ID)).toMatchObject({ usageCount: 1 })
    expect(await teamStore.store.getById(team.id)).toMatchObject({ usageCount: 1 })

    const incrementCounters = teamStore.incrementCounters.bind(teamStore)
    teamStore.incrementCounters = async () => { throw new Error('test counter failure') }
    const extract = () => extractSessionDelta({
      namespace: NAMESPACE, sessionId, provider, reason: 'idle', dbPool, vectorCache, teamStore,
      embedder: baseEmbedder, llm, clock, logger, ids: { nextId: () => 'run-id' }, isAborted: () => false
    })
    expect(await extract()).toMatchObject({ ok: true, retrievalCountsPending: true })
    expect(warnings).toContain('Failed to update retrieval count: test counter failure')
    expect(observerStore.loadSession(sessionId, provider)?.countedMemoryCount).toBe(0)
    expect(await personal.store.getById(PERSONAL_ID)).toMatchObject({ retrievalCount: 0 })
    teamStore.incrementCounters = incrementCounters
    expect(await extract()).toEqual({ ok: true, skipped: true })
    expect(observerStore.loadSession(sessionId, provider)?.countedMemoryCount).toBe(candidates.length)
    expect(await personal.store.getById(PERSONAL_ID)).toMatchObject({ retrievalCount: 1 })
    expect(await teamStore.store.getById(team.id)).toMatchObject({ retrievalCount: 1 })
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
