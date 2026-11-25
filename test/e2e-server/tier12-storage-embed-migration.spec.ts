import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'bun:test'
import { connect } from '@lancedb/lancedb'
import { Bool, Field, FixedSizeList, Float32, Int64, Schema, Utf8 } from 'apache-arrow'
import {
  DEFAULT_EMBEDDING_DIM,
  LOCAL_EMBEDDING_DIM,
  REAL_USER_MEMORY_DIR,
  REPO_ROOT,
  buildAnthropicFailedBashTurn,
  buildAnthropicMessagesPayload,
  cleanupAllEphemeralDirs,
  createEphemeralDataDir,
  inspectDbFilePermissions,
  inspectEmbeddingBlob,
  inspectFts5Table,
  inspectSqliteStructure,
  loadCorePackage,
  openMemoryDbReadOnly,
  spawnSidecar,
  startMockAnthropicProxyServer,
  startMockOpenRouterServer,
  type CapturedAnthropicRequest,
  type EphemeralDataDir,
  type MockAnthropicProxyServer,
  type MockOpenRouterServer,
  type SidecarHandle,
} from './_harness.ts'

// ---------------------------------------------------------------------------
// Tracking & Teardown
// ---------------------------------------------------------------------------

const activeSidecars: SidecarHandle[] = []
const activeOpenRouters: MockOpenRouterServer[] = []
const activeAnthropics: MockAnthropicProxyServer[] = []
const activeDirs: EphemeralDataDir[] = []

function trackDir(dir: EphemeralDataDir): EphemeralDataDir {
  activeDirs.push(dir)
  return dir
}

function trackOpenRouter(srv: MockOpenRouterServer): MockOpenRouterServer {
  activeOpenRouters.push(srv)
  return srv
}

function trackAnthropic(srv: MockAnthropicProxyServer): MockAnthropicProxyServer {
  activeAnthropics.push(srv)
  return srv
}

function trackSidecar(handle: SidecarHandle): SidecarHandle {
  activeSidecars.push(handle)
  return handle
}

afterEach(async () => {
  while (activeSidecars.length > 0) {
    await activeSidecars.pop()!.stop()
  }
  while (activeOpenRouters.length > 0) {
    activeOpenRouters.pop()!.stop()
  }
  while (activeAnthropics.length > 0) {
    activeAnthropics.pop()!.stop()
  }
  while (activeDirs.length > 0) {
    activeDirs.pop()!.cleanup()
  }
  cleanupAllEphemeralDirs()
})

// ---------------------------------------------------------------------------
// Local Opaque-Box Helpers (F13 / F14 / F19 CLI)
// ---------------------------------------------------------------------------

async function waitForCondition<T>(
  fn: () => T | null | undefined | false | Promise<T | null | undefined | false>,
  timeoutMs = 3000,
  intervalMs = 25
): Promise<T> {
  const deadline = Date.now() + timeoutMs
  let lastErr: unknown = null
  while (Date.now() < deadline) {
    try {
      const value = await fn()
      if (value) return value
    } catch (err) {
      lastErr = err
    }
    await Bun.sleep(intervalMs)
  }
  const suffix = lastErr ? ` (lastErr=${String(lastErr)})` : ''
  throw new Error(`waitForCondition timed out after ${timeoutMs}ms${suffix}`)
}

function sidecarMeHeaders(opts: {
  namespace: string
  userId?: number
  openRouterApiKey?: string
  secret?: string
}): Record<string, string> {
  const headers: Record<string, string> = {
    'content-type': 'application/json',
    'X-Memory-Namespace': opts.namespace,
    'X-Memory-User-Id': String(opts.userId ?? 101),
    'X-Memory-Enabled': '1',
    'X-Memory-Has-OpenRouter-Key': opts.openRouterApiKey ? '1' : '0',
  }
  if (opts.openRouterApiKey) {
    headers['X-Memory-OpenRouter-Key'] = opts.openRouterApiKey
  }
  if (opts.secret) {
    headers['X-Memory-Internal-Secret'] = opts.secret
  }
  return headers
}

function makeOpaqueSeedToolHandler(
  recordsToEmit: Array<Record<string, unknown>>
): (req: CapturedAnthropicRequest) => {
  toolUse?: { id?: string; name: string; input: unknown }
  text?: string
} {
  return (req) => {
    const tools = Array.isArray(req.tools) ? (req.tools as Array<{ name?: string }>) : []
    const toolNames = new Set(tools.map((t) => String(t.name ?? '').toLowerCase()))

    if (toolNames.has('emit_records')) {
      return {
        toolUse: {
          name: 'Emit_records',
          input: { records: recordsToEmit },
        },
      }
    }
    if (toolNames.has('emit_usefulness')) {
      return {
        toolUse: {
          name: 'Emit_usefulness',
          input: { ratings: [] },
        },
      }
    }
    if (toolNames.has('emit_reconciliation_decision')) {
      return {
        toolUse: {
          name: 'Emit_reconciliation_decision',
          input: { action: 'ADD', reason: 'Novel technical memory for E2E test.' },
        },
      }
    }
    if (toolNames.has('emit_reranked_memories')) {
      return {
        toolUse: {
          name: 'Emit_reranked_memories',
          input: {
            selectedIndices: recordsToEmit.map((_, idx) => idx),
          },
        },
      }
    }
    return { text: 'ok' }
  }
}

interface SeedRecordSpec {
  id?: string
  type?: 'command' | 'error' | 'discovery' | 'procedure' | 'warning'
  scope?: 'project' | 'environment' | 'global'
  project?: string
  what?: string
  where?: string
  evidence?: string
  sourceExcerpt?: string
  command?: string
  resolution?: string
  errorText?: string
  errorType?: string
  name?: string
  steps?: string[]
  avoid?: string
  useInstead?: string
  reason?: string
}

function buildEmitRecordInput(spec: SeedRecordSpec): Record<string, unknown> {
  const type = spec.type ?? 'discovery'
  const scope = spec.scope ?? 'project'
  const project = spec.project ?? 'repo:sample-project'

  if (type === 'command') {
    return {
      type: 'command',
      scope,
      command: spec.command ?? 'bun test test/e2e-server',
      exitCode: 0,
      outcome: 'success',
      resolution: spec.resolution ?? 'Runs the isolated E2E test runner under Bun.',
      sourceExcerpt: spec.sourceExcerpt ?? (spec.command ?? 'bun test test/e2e-server'),
      context: {
        project,
        cwd: '/home/dev/workspace/sample-project',
        intent: 'Verify sidecar storage and retrieval behavior',
      },
    }
  }
  if (type === 'error') {
    return {
      type: 'error',
      scope,
      errorText: spec.errorText ?? 'SQLITE_BUSY: database is locked',
      errorType: spec.errorType ?? 'sqlite_lock',
      resolution: spec.resolution ?? 'Enable WAL mode and busy_timeout=5000 on SQLite connections.',
      sourceExcerpt: spec.sourceExcerpt ?? (spec.errorText ?? 'SQLITE_BUSY: database is locked'),
      context: { project, tool: 'Bash' },
    }
  }
  if (type === 'procedure') {
    return {
      type: 'procedure',
      scope,
      name: spec.name ?? 'Configure SQLite WAL checkpointing',
      steps: spec.steps ?? ['PRAGMA journal_mode=WAL', 'PRAGMA busy_timeout=5000'],
      sourceExcerpt: spec.sourceExcerpt ?? (spec.name ?? 'Configure SQLite WAL checkpointing'),
      context: { project },
      verification: spec.resolution ?? 'PRAGMA journal_mode returns wal',
    }
  }
  if (type === 'warning') {
    return {
      type: 'warning',
      scope,
      avoid: spec.avoid ?? 'Editing production ~/.claude-memory directly',
      useInstead: spec.useInstead ?? 'Use isolated createEphemeralDataDir() temp folders',
      reason: spec.reason ?? 'Prevents corrupting live user knowledge stores',
      sourceExcerpt: spec.sourceExcerpt ?? (spec.avoid ?? 'Editing production ~/.claude-memory directly'),
      severity: 'critical',
    }
  }
  return {
    type: 'discovery',
    scope,
    what: spec.what ?? 'SQLite WAL checkpointing enables concurrent readers and writers safely.',
    where: spec.where ?? 'packages/proxy-server/src/db.ts',
    evidence: spec.evidence ?? 'Verified WAL journal mode with FTS5 porter unicode61 triggers.',
    sourceExcerpt:
      spec.sourceExcerpt ??
      (spec.what ?? 'SQLite WAL checkpointing enables concurrent readers and writers safely.'),
    confidence: 'verified',
    project,
  }
}

async function seedNamespaceViaObserve(opts: {
  sidecar: SidecarHandle
  anthropic: MockAnthropicProxyServer
  namespace: string
  userId?: number
  openRouterApiKey?: string
  records: SeedRecordSpec[]
  cwd?: string
  secret?: string
}): Promise<Array<Record<string, unknown>>> {
  const sessionId = `sess-seed-${crypto.randomUUID()}`
  const emitInputs = opts.records.map(buildEmitRecordInput)
  opts.anthropic.setResponse({
    handler: makeOpaqueSeedToolHandler(emitInputs),
  })

  const longTranscript = [
    'We investigated SQLite WAL mode, FTS5 porter unicode61 tokenization, and 1024-dim MRL embeddings.',
    'Every namespace gets its own 0o600 SQLite database file with busy_timeout=5000 and synchronous=NORMAL.',
    'We also confirmed OpenRouter embedding requests unconditionally set provider.data_collection = "deny".',
    'Please persist the technical discoveries and commands from this debugging session for future recall.',
  ].join(' ')

  const reqPayload = buildAnthropicMessagesPayload({
    sessionId,
    cwd: opts.cwd ?? '/home/dev/workspace/sample-project',
    prompt: longTranscript,
    messages: [
      { role: 'user', content: [{ type: 'text', text: longTranscript }] },
      {
        role: 'assistant',
        content: [
          {
            type: 'text',
            text:
              'Confirmed: WAL mode, FTS5 porter triggers, 1024-dim Float32 MRL vectors, and OpenRouter data_collection deny are all verified. ' +
              longTranscript,
          },
        ],
      },
      {
        role: 'user',
        content: [{ type: 'text', text: 'Summarize the storage invariants we just verified.' }],
      },
    ],
  })

  const observeHeaders: Record<string, string> = {
    'content-type': 'application/json',
    'X-Memory-Namespace': opts.namespace,
    'X-Memory-User-Id': String(opts.userId ?? 101),
    'X-Memory-Provider': 'anthropic',
    'X-Memory-Session-Id': sessionId,
  }
  if (opts.openRouterApiKey) {
    observeHeaders['X-Memory-OpenRouter-Key'] = opts.openRouterApiKey
  }
  if (opts.secret) {
    observeHeaders['X-Memory-Internal-Secret'] = opts.secret
  }

  const meHeaders = sidecarMeHeaders({
    namespace: opts.namespace,
    userId: opts.userId,
    openRouterApiKey: opts.openRouterApiKey,
    secret: opts.secret,
  })
  const baselineRes = await opts.sidecar.request('/v1/memory/me/records?limit=50', {
    method: 'GET',
    headers: meHeaders,
  })
  const baselineData = baselineRes.ok
    ? ((await baselineRes.json()) as { records?: Array<Record<string, unknown>> })
    : { records: [] }
  const baselineCount = Array.isArray(baselineData.records) ? baselineData.records.length : 0

  const obsRes = await opts.sidecar.request('/v1/memory/observe', {
    method: 'POST',
    headers: observeHeaders,
    body: JSON.stringify({
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId,
      userId: opts.userId ?? 101,
      namespace: opts.namespace,
      openRouterApiKey: opts.openRouterApiKey,
      requestBody: reqPayload.rawBody,
      assistantText: 'Recorded storage and embedding invariants for future sessions.',
      toolCalls: [],
      usage: { input_tokens: 450, output_tokens: 180 },
    }),
  })
  if (obsRes.status !== 202) {
    throw new Error(`Expected /v1/memory/observe 202, got ${obsRes.status}: ${await obsRes.text()}`)
  }

  // Trigger deterministic extraction via compaction request on the same session
  const compactPrep = await opts.sidecar.prepareRaw({
    namespace: opts.namespace,
    provider: 'anthropic',
    path: '/v1/messages',
    mode: 'compaction',
    headers: { ...reqPayload.headers, 'x-cc-compaction-request': '1' },
    sessionId,
    userId: opts.userId ?? 101,
    openRouterApiKey: opts.openRouterApiKey,
    internalSecret: opts.secret,
    rawBody: reqPayload.rawBody,
  })
  if (!compactPrep.ok) {
    throw new Error(`Compaction /prepare failed: ${compactPrep.status} ${compactPrep.raw}`)
  }

  const persisted = await waitForCondition(async () => {
    const res = await opts.sidecar.request('/v1/memory/me/records?limit=50', {
      method: 'GET',
      headers: meHeaders,
    })
    if (!res.ok) return null
    const data = (await res.json()) as { records?: Array<Record<string, unknown>> }
    const recs = Array.isArray(data.records) ? data.records : []
    return recs.length >= baselineCount + opts.records.length ? recs : null
  }, 4000)

  return persisted
}

async function mcpCall(
  sidecar: SidecarHandle,
  opts: {
    namespace: string
    userId?: number
    openRouterApiKey?: string
    secret?: string
    name: 'search_memories' | 'update_memory' | 'deprecate_memory' | 'restore_memory'
    arguments: Record<string, unknown>
    id?: number | string
  }
): Promise<{ status: number; payload: Record<string, unknown> }> {
  const res = await sidecar.request('/v1/memory/mcp', {
    method: 'POST',
    headers: sidecarMeHeaders({
      namespace: opts.namespace,
      userId: opts.userId,
      openRouterApiKey: opts.openRouterApiKey,
      secret: opts.secret,
    }),
    body: JSON.stringify({
      jsonrpc: '2.0',
      id: opts.id ?? 1,
      method: 'tools/call',
      params: { name: opts.name, arguments: opts.arguments },
    }),
  })
  const payload = (await res.json()) as Record<string, unknown>
  return { status: res.status, payload }
}

function makeBasisVector1024(index: number): number[] {
  const vec = new Array<number>(DEFAULT_EMBEDDING_DIM).fill(0)
  vec[index % DEFAULT_EMBEDDING_DIM] = 1
  return vec
}

function makeBasisVector4096(
  head: number[],
  tailFill = 0
): number[] {
  const vec = new Array<number>(LOCAL_EMBEDDING_DIM).fill(0)
  if (tailFill !== 0) {
    vec.fill(tailFill, DEFAULT_EMBEDDING_DIM)
  }
  for (let i = 0; i < head.length; i += 1) {
    vec[i] = head[i]!
  }
  return vec
}

function makeUnitVector4096(seed: number): number[] {
  const vec = new Array<number>(LOCAL_EMBEDDING_DIM)
  let normSq = 0
  let state = (seed >>> 0) || 1
  for (let i = 0; i < LOCAL_EMBEDDING_DIM; i += 1) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    const v = (state / 0xffffffff) * 2 - 1
    vec[i] = v
    normSq += v * v
  }
  const norm = Math.sqrt(normSq) || 1
  for (let i = 0; i < LOCAL_EMBEDDING_DIM; i += 1) {
    vec[i] /= norm
  }
  return vec
}

// ---------------------------------------------------------------------------
// F19 CLI Fixture Builder & Centralized CLI Contract
// ---------------------------------------------------------------------------

const IMPORT_SCRIPT_PATH = path.join(REPO_ROOT, 'scripts/import-lancedb-to-sqlite.ts')

const IMPORT_CLI_CONTRACT = {
  scriptPath: IMPORT_SCRIPT_PATH,
  flags: {
    source: '--source',
    table: '--table',
    output: '--output',
    dryRun: '--dry-run',
    help: '--help',
  },
} as const

function buildLanceArrowSchema(embeddingDim = LOCAL_EMBEDDING_DIM): Schema {
  return new Schema([
    new Field('id', new Utf8(), false),
    new Field('type', new Utf8(), false),
    new Field('content', new Utf8(), false),
    new Field('exact_text', new Utf8(), false),
    new Field('search_text', new Utf8(), false),
    new Field('project', new Utf8(), false),
    new Field('scope', new Utf8(), false),
    new Field('timestamp', new Int64(), false),
    new Field('success_count', new Int64(), false),
    new Field('failure_count', new Int64(), false),
    new Field('retrieval_count', new Int64(), false),
    new Field('usage_count', new Int64(), false),
    new Field('last_retrieved_at', new Int64(), false),
    new Field('last_used', new Int64(), false),
    new Field('deprecated', new Bool(), false),
    new Field('deprecated_at', new Int64(), true),
    new Field('deprecated_reason', new Utf8(), true),
    new Field('superseding_record_id', new Utf8(), true),
    new Field('generalized', new Bool(), false),
    new Field('last_generalization_check', new Int64(), false),
    new Field('last_global_check', new Int64(), false),
    new Field('last_consolidation_check', new Int64(), false),
    new Field('last_cross_type_consolidation_check', new Int64(), false),
    new Field('last_conflict_check', new Int64(), false),
    new Field('last_currentness_check', new Int64(), false),
    new Field('last_warning_synthesis_check', new Int64(), false),
    new Field('source_session_id', new Utf8(), true),
    new Field('source_excerpt', new Utf8(), true),
    new Field(
      'embedding',
      new FixedSizeList(embeddingDim, new Field('item', new Float32(), true)),
      false
    ),
  ])
}

interface LanceFixtureRowInput {
  id: string
  type: 'command' | 'error' | 'discovery' | 'procedure' | 'warning'
  contentObj: Record<string, unknown>
  exactText: string
  searchText: string
  project: string
  scope: 'global' | 'environment' | 'project'
  embedding?: number[]
  deprecated?: boolean
  deprecatedAt?: number | null
  deprecatedReason?: string | null
  supersedingRecordId?: string | null
  sourceSessionId?: string | null
  sourceExcerpt?: string | null
  timestamp?: number
}

function makeLanceRow(input: LanceFixtureRowInput): Record<string, unknown> {
  const ts = input.timestamp ?? 1_760_000_000_000
  const serialized = JSON.stringify({
    id: input.id,
    type: input.type,
    scope: input.scope,
    project: input.project,
    timestamp: ts,
    ...input.contentObj,
  })
  return {
    id: input.id,
    type: input.type,
    content: serialized,
    exact_text: input.exactText,
    search_text: input.searchText,
    project: input.project,
    scope: input.scope,
    timestamp: ts,
    success_count: 2,
    failure_count: 0,
    retrieval_count: 3,
    usage_count: 2,
    last_retrieved_at: ts,
    last_used: ts,
    deprecated: Boolean(input.deprecated),
    deprecated_at: input.deprecatedAt ?? null,
    deprecated_reason: input.deprecatedReason ?? null,
    superseding_record_id: input.supersedingRecordId ?? null,
    generalized: false,
    last_generalization_check: 0,
    last_global_check: 0,
    last_consolidation_check: 0,
    last_cross_type_consolidation_check: 0,
    last_conflict_check: 0,
    last_currentness_check: 0,
    last_warning_synthesis_check: 0,
    source_session_id: input.sourceSessionId ?? null,
    source_excerpt: input.sourceExcerpt ?? null,
    embedding: input.embedding ?? makeUnitVector4096(input.id.length * 97 + 13),
  }
}

async function createLanceFixtureDir(
  dir: string,
  tableName: string,
  rows: Array<Record<string, unknown>>
): Promise<string> {
  fs.mkdirSync(dir, { recursive: true })
  const conn = await connect(dir)
  try {
    const schema = buildLanceArrowSchema(LOCAL_EMBEDDING_DIM)
    await conn.createEmptyTable(tableName, schema, { mode: 'create', existOk: true })
    if (rows.length > 0) {
      const table = await conn.openTable(tableName)
      try {
        await table.add(rows)
      } finally {
        table.close()
      }
    }
  } finally {
    conn.close()
  }
  return dir
}

function resolveImportCliCommand(args: string[]): string[] {
  const tsxBin = path.join(REPO_ROOT, 'node_modules/.bin/tsx')
  if (fs.existsSync(IMPORT_SCRIPT_PATH)) {
    const firstLine = fs.readFileSync(IMPORT_SCRIPT_PATH, 'utf8').split('\n', 1)[0] ?? ''
    if (firstLine.includes('bun')) {
      return ['bun', 'run', IMPORT_SCRIPT_PATH, ...args]
    }
  }
  if (fs.existsSync(tsxBin)) {
    return [tsxBin, IMPORT_SCRIPT_PATH, ...args]
  }
  return ['bun', 'run', IMPORT_SCRIPT_PATH, ...args]
}

async function runImportCli(
  args: string[],
  homeDir: string
): Promise<{ exitCode: number; stdout: string; stderr: string }> {
  if (!fs.existsSync(IMPORT_SCRIPT_PATH)) {
    return {
      exitCode: 127,
      stdout: '',
      stderr: `Import CLI script not found: ${IMPORT_SCRIPT_PATH}`,
    }
  }

  const env: Record<string, string> = {}
  for (const key of ['PATH', 'TMPDIR', 'LANG', 'LC_ALL', 'TZ']) {
    if (process.env[key]) env[key] = process.env[key]!
  }
  env.HOME = homeDir

  const effectiveArgs =
    args.includes('--help')
    || args.includes('-h')
    || args.includes('--dry-run')
    || args.includes('--re-embed')
    || args.includes('--verify-parity')
    || args.includes('--skip-parity-check')
      ? args
      : [...args, '--skip-parity-check']

  const proc = Bun.spawn(resolveImportCliCommand(effectiveArgs), {
    cwd: REPO_ROOT,
    env,
    stdout: 'pipe',
    stderr: 'pipe',
  })
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ])
  return { exitCode, stdout, stderr }
}

// ===========================================================================
// Feature 13: Per-Namespace bun:sqlite WAL + FTS5 + Vector Cache (12 tests)
// ===========================================================================

describe('Feature 13: Per-Namespace bun:sqlite WAL + FTS5 + Vector Cache', () => {
  it('T1-F13-01: creates 0o600 per-namespace WAL SQLite DB with all required schema tables', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f13-t1-01-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f13-01',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '1'.repeat(48),
      })
    )

    await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_schema',
      records: [{ type: 'discovery', what: 'Schema verification memory' }],
    })

    const dbPath = dir.dbPath('ns_schema')
    const perms = inspectDbFilePermissions(dbPath)
    expect(perms.exists).toBe(true)
    expect(perms.is0600).toBe(true)

    const structure = inspectSqliteStructure(dbPath)
    expect(structure.journalMode).toBe('wal')
    for (const requiredTable of [
      'memories',
      'memories_fts',
      'session_injections',
      'active_sessions',
      'extraction_runs',
      'maintenance_runs',
      'verdict_cache',
      'retrieval_telemetry',
      'user_settings',
    ]) {
      expect(structure.tables).toContain(requiredTable)
    }
    expect(structure.ftsTables).toContain('memories_fts')
  })

  it('T1-F13-02: syncs memories_fts (porter unicode61) triggers across insert, PATCH update, deprecate, and restore', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f13-t1-02-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f13-02',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '2'.repeat(48),
      })
    )

    const seeded = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_fts',
      records: [
        {
          type: 'discovery',
          what: 'Initial zebra_alpha discovery',
          evidence: 'Observed zebra_alpha token in storage logs',
        },
      ],
    })
    const recordId = String(seeded[0]!.id)
    const dbPath = dir.dbPath('ns_fts')

    const ftsInfo = inspectFts5Table(dbPath, 'memories_fts')
    expect(ftsInfo.exists).toBe(true)
    expect(ftsInfo.rowCount).toBe(1)
    expect(ftsInfo.triggers.length).toBeGreaterThanOrEqual(3)

    // PATCH updates text -> FTS matches new keyword and drops old keyword
    const headers = sidecarMeHeaders({ namespace: 'ns_fts' })
    const patchRes = await sidecar.request(`/v1/memory/me/records/${encodeURIComponent(recordId)}`, {
      method: 'PATCH',
      headers,
      body: JSON.stringify({
        what: 'Updated giraffe_beta discovery',
        evidence: 'Confirmed giraffe_beta token after update',
      }),
    })
    expect(patchRes.status).toBe(200)

    const db = openMemoryDbReadOnly(dbPath)
    let oldMatches = 0
    let newMatches = 0
    try {
      oldMatches =
        db
          .query<{ c: number }>(`SELECT COUNT(*) AS c FROM memories_fts WHERE memories_fts MATCH 'zebra_alpha'`)
          .get()?.c ?? 0
      newMatches =
        db
          .query<{ c: number }>(`SELECT COUNT(*) AS c FROM memories_fts WHERE memories_fts MATCH 'giraffe_beta'`)
          .get()?.c ?? 0
    } finally {
      db.close()
    }
    expect(oldMatches).toBe(0)
    expect(newMatches).toBe(1)

    // Deprecate & Restore preserve FTS row sync while toggling active search visibility
    const depRes = await sidecar.request(
      `/v1/memory/me/records/${encodeURIComponent(recordId)}/deprecate`,
      { method: 'POST', headers, body: JSON.stringify({ reason: 'Superseded during FTS test' }) }
    )
    expect(depRes.status).toBe(200)
    expect(inspectFts5Table(dbPath, 'memories_fts').rowCount).toBe(1)

    const restRes = await sidecar.request(
      `/v1/memory/me/records/${encodeURIComponent(recordId)}/restore`,
      { method: 'POST', headers, body: JSON.stringify({}) }
    )
    expect(restRes.status).toBe(200)
    expect(inspectFts5Table(dbPath, 'memories_fts').rowCount).toBe(1)
  })

  it('T1-F13-03: persists 1024-dim unit-normalized Float32 BLOBs (4096 bytes) and reports loadedNamespaces + vectorCacheBytes in /health', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f13-t1-03-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f13-03',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '3'.repeat(48),
      })
    )

    await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_vec',
      records: [
        { type: 'discovery', what: 'Vector entry one for Float32 check' },
        { type: 'command', command: 'bun run build:core', resolution: 'Builds core package' },
        { type: 'error', errorText: 'ENOENT missing db', resolution: 'Create directory first' },
      ],
    })

    const dbPath = dir.dbPath('ns_vec')
    const db = openMemoryDbReadOnly(dbPath)
    let rows: Array<{ id: string; embedding: Uint8Array }> = []
    try {
      rows = db.query<{ id: string; embedding: Uint8Array }>(`SELECT id, embedding FROM memories`).all()
    } finally {
      db.close()
    }

    expect(rows.length).toBe(3)
    for (const row of rows) {
      const inspected = inspectEmbeddingBlob(row.embedding, DEFAULT_EMBEDDING_DIM)
      expect(inspected.byteLength).toBe(DEFAULT_EMBEDDING_DIM * 4)
      expect(inspected.dim).toBe(DEFAULT_EMBEDDING_DIM)
      expect(inspected.finite).toBe(true)
      expect(inspected.isUnitNormalized).toBe(true)
    }

    // Trigger retrieval so vector cache is guaranteed loaded for ns_vec
    await mcpCall(sidecar, {
      namespace: 'ns_vec',
      name: 'search_memories',
      arguments: { query: 'Vector entry Float32' },
    })

    const health = await sidecar.health()
    expect(health.status).toBe(200)
    expect(health.body.ok).toBe(true)
    expect(Array.isArray(health.body.loadedNamespaces)).toBe(true)
    expect(health.body.loadedNamespaces as string[]).toContain('ns_vec')
    expect(Number(health.body.vectorCacheBytes)).toBeGreaterThanOrEqual(3 * 4096)
  })

  it('T1-F13-04: enforces strict per-namespace storage and API isolation across ns_alpha and ns_beta', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f13-t1-04-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f13-04',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '4'.repeat(48),
      })
    )

    const alphaRecords = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_alpha',
      userId: 11,
      records: [{ type: 'discovery', what: 'Secret alpha_only_token invariant' }],
    })
    const betaRecords = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_beta',
      userId: 22,
      records: [{ type: 'discovery', what: 'Secret beta_only_token invariant' }],
    })

    const idAlpha = String(alphaRecords[0]!.id)
    const idBeta = String(betaRecords[0]!.id)
    expect(idAlpha).not.toBe(idBeta)
    expect(fs.existsSync(dir.dbPath('ns_alpha'))).toBe(true)
    expect(fs.existsSync(dir.dbPath('ns_beta'))).toBe(true)

    const betaHeaders = sidecarMeHeaders({ namespace: 'ns_beta', userId: 22 })

    // GET /records & /export in ns_beta must never include idAlpha
    const betaList = await sidecar.requestJson<{ records: Array<{ id: string }> }>(
      '/v1/memory/me/records?limit=50',
      { method: 'GET', headers: betaHeaders }
    )
    expect(betaList.status).toBe(200)
    expect(betaList.data.records.some((r) => r.id === idAlpha)).toBe(false)

    const betaExport = await sidecar.request('/v1/memory/me/export', {
      method: 'GET',
      headers: betaHeaders,
    })
    expect(betaExport.status).toBe(200)
    expect(await betaExport.text()).not.toContain('alpha_only_token')

    // MCP search_memories in ns_beta never returns alpha
    const mcpSearch = await mcpCall(sidecar, {
      namespace: 'ns_beta',
      userId: 22,
      name: 'search_memories',
      arguments: { query: 'alpha_only_token' },
    })
    expect(mcpSearch.status).toBe(200)
    expect(JSON.stringify(mcpSearch.payload)).not.toContain(idAlpha)

    // Cross-namespace get / PATCH / deprecate / restore by idAlpha from ns_beta fails cleanly
    const crossGet = await sidecar.request(`/v1/memory/me/records/${encodeURIComponent(idAlpha)}`, {
      method: 'GET',
      headers: betaHeaders,
    })
    expect(crossGet.status).toBe(404)

    const crossPatch = await sidecar.request(
      `/v1/memory/me/records/${encodeURIComponent(idAlpha)}`,
      {
        method: 'PATCH',
        headers: betaHeaders,
        body: JSON.stringify({ what: 'Tampered from ns_beta' }),
      }
    )
    expect(crossPatch.status).toBe(404)

    const crossDep = await sidecar.request(
      `/v1/memory/me/records/${encodeURIComponent(idAlpha)}/deprecate`,
      { method: 'POST', headers: betaHeaders, body: JSON.stringify({ reason: 'Cross-tenant attempt' }) }
    )
    expect(crossDep.status).toBe(404)

    // Verify ns_alpha record remained completely untouched
    const alphaGet = await sidecar.requestJson<Record<string, unknown>>(
      `/v1/memory/me/records/${encodeURIComponent(idAlpha)}`,
      { method: 'GET', headers: sidecarMeHeaders({ namespace: 'ns_alpha', userId: 11 }) }
    )
    expect(alphaGet.status).toBe(200)
    expect(JSON.stringify(alphaGet.data)).toContain('alpha_only_token')
  })

  it('T1-F13-05: invalidates in-memory vector cache immediately on deprecate_memory and re-indexes on restore_memory', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f13-t1-05-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f13-05',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '5'.repeat(48),
      })
    )

    const seeded = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_cache_inv',
      records: [
        {
          type: 'discovery',
          what: 'Cache invalidation canary phoenix_memory_99',
          evidence: 'Verified phoenix_memory_99 vector recall behavior',
        },
      ],
    })
    const recordId = String(seeded[0]!.id)

    // Confirm recall before deprecation
    const searchBefore = await mcpCall(sidecar, {
      namespace: 'ns_cache_inv',
      name: 'search_memories',
      arguments: { query: 'phoenix_memory_99' },
    })
    expect(searchBefore.status).toBe(200)
    expect(JSON.stringify(searchBefore.payload)).toContain(recordId)

    // Deprecate via MCP without restarting sidecar
    const depCall = await mcpCall(sidecar, {
      namespace: 'ns_cache_inv',
      name: 'deprecate_memory',
      arguments: { id: recordId, reason: 'Testing immediate vector cache invalidation' },
    })
    expect(depCall.status).toBe(200)
    expect((depCall.payload as { error?: unknown }).error).toBeUndefined()

    const searchAfterDep = await mcpCall(sidecar, {
      namespace: 'ns_cache_inv',
      name: 'search_memories',
      arguments: { query: 'phoenix_memory_99' },
    })
    expect(searchAfterDep.status).toBe(200)
    expect(JSON.stringify(searchAfterDep.payload)).not.toContain(recordId)

    const payload = buildAnthropicMessagesPayload({
      prompt: 'Tell me about phoenix_memory_99 cache invalidation',
    })
    const prepAfterDep = await sidecar.prepareRaw({
      namespace: 'ns_cache_inv',
      provider: 'anthropic',
      path: '/v1/messages',
      headers: payload.headers,
      sessionId: payload.sessionId,
      userId: 101,
      rawBody: payload.rawBody,
    })
    expect([200, 204]).toContain(prepAfterDep.status)
    expect(prepAfterDep.injectedIds ?? []).not.toContain(recordId)

    // Restore via MCP without restarting sidecar -> recalled again
    const restoreCall = await mcpCall(sidecar, {
      namespace: 'ns_cache_inv',
      name: 'restore_memory',
      arguments: { id: recordId },
    })
    expect(restoreCall.status).toBe(200)
    expect((restoreCall.payload as { error?: unknown }).error).toBeUndefined()

    const searchAfterRestore = await mcpCall(sidecar, {
      namespace: 'ns_cache_inv',
      name: 'search_memories',
      arguments: { query: 'phoenix_memory_99' },
    })
    expect(searchAfterRestore.status).toBe(200)
    expect(JSON.stringify(searchAfterRestore.payload)).toContain(recordId)
  })

  it('T1-F13-06: persists records across sidecar SIGTERM restart and reloads vector cache on demand', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f13-t1-06-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const firstSidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f13-06',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '6'.repeat(48),
      })
    )

    const seeded = await seedNamespaceViaObserve({
      sidecar: firstSidecar,
      anthropic,
      namespace: 'ns_persist',
      records: [
        {
          type: 'discovery',
          what: 'Durable restart persistence check orion_774',
          evidence: 'Survives SIGTERM and sidecar respawn cleanly',
        },
      ],
    })
    const recordId = String(seeded[0]!.id)
    await firstSidecar.stop()

    const secondSidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f13-06',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '6'.repeat(48),
      })
    )

    const listRes = await secondSidecar.requestJson<{ records: Array<{ id: string }> }>(
      '/v1/memory/me/records?limit=20',
      { method: 'GET', headers: sidecarMeHeaders({ namespace: 'ns_persist' }) }
    )
    expect(listRes.status).toBe(200)
    expect(listRes.data.records.some((r) => r.id === recordId)).toBe(true)

    const mcpRes = await mcpCall(secondSidecar, {
      namespace: 'ns_persist',
      name: 'search_memories',
      arguments: { query: 'orion_774 restart persistence' },
    })
    expect(mcpRes.status).toBe(200)
    expect(JSON.stringify(mcpRes.payload)).toContain(recordId)
  })

  it('T2-F13-01: rejects path traversal and invalid namespace strings across all routes without creating DB files', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f13-t2-01-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f13-t2-01',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '7'.repeat(48),
      })
    )

    const badNamespaces = ['', '../escape', 'a/b', 'a\\b', 'a b', '.', '..', 'x'.repeat(65)]
    const payload = buildAnthropicMessagesPayload({ prompt: 'Inspect WAL checkpointing' })

    for (const badNs of badNamespaces) {
      const headers = {
        'content-type': 'application/json',
        'X-Memory-Namespace': badNs,
        'X-Memory-User-Id': '101',
        'X-Memory-Enabled': '1',
      }

      const prepRes = await sidecar.request('/v1/memory/prepare', {
        method: 'POST',
        headers: {
          ...headers,
          'X-Memory-Wire-Format': 'raw',
          'X-Memory-Provider': 'anthropic',
          'X-Memory-Path': '/v1/messages',
          'X-Memory-Session-Id': payload.sessionId,
          'X-Memory-Headers': JSON.stringify(payload.headers),
        },
        body: payload.rawBody,
      })
      expect([400, 403]).toContain(prepRes.status)

      const obsRes = await sidecar.request('/v1/memory/observe', {
        method: 'POST',
        headers: { ...headers, 'X-Memory-Provider': 'anthropic', 'X-Memory-Session-Id': payload.sessionId },
        body: JSON.stringify({
          provider: 'anthropic',
          path: '/v1/messages',
          sessionId: payload.sessionId,
          userId: 101,
          namespace: badNs,
          requestBody: payload.rawBody,
          assistantText: 'ok',
          toolCalls: [],
          usage: {},
        }),
      })
      expect([400, 403]).toContain(obsRes.status)

      const mcpRes = await sidecar.request('/v1/memory/mcp', {
        method: 'POST',
        headers,
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 1,
          method: 'tools/call',
          params: { name: 'search_memories', arguments: { query: 'test' } },
        }),
      })
      expect([400, 403]).toContain(mcpRes.status)

      for (const meRoute of [
        '/v1/memory/me/stats',
        '/v1/memory/me/records',
        '/v1/memory/me/export',
        '/v1/memory/me/settings',
      ]) {
        const meRes = await sidecar.request(meRoute, { method: 'GET', headers })
        expect([400, 403]).toContain(meRes.status)
      }
    }

    const entries = fs.readdirSync(dir.dir)
    expect(entries.filter((e) => e.endsWith('.db'))).toEqual([])
    expect(fs.existsSync(path.join(path.dirname(dir.dir), 'escape.db'))).toBe(false)
  })

  it('T2-F13-02: lazily loads per-namespace vector caches on cold restart and tracks loadedNamespaces per query', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f13-t2-02-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const firstSidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f13-t2-02',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '8'.repeat(48),
      })
    )

    await seedNamespaceViaObserve({
      sidecar: firstSidecar,
      anthropic,
      namespace: 'ns_lru_1',
      records: [{ type: 'discovery', what: 'LRU namespace one record' }],
    })
    await seedNamespaceViaObserve({
      sidecar: firstSidecar,
      anthropic,
      namespace: 'ns_lru_2',
      records: [{ type: 'discovery', what: 'LRU namespace two record' }],
    })
    await seedNamespaceViaObserve({
      sidecar: firstSidecar,
      anthropic,
      namespace: 'ns_lru_3',
      records: [{ type: 'discovery', what: 'LRU namespace three record' }],
    })
    await firstSidecar.stop()

    const coldSidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f13-t2-02',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '8'.repeat(48),
      })
    )

    const coldHealth = await coldSidecar.health()
    expect(coldHealth.status).toBe(200)
    expect(coldHealth.body.loadedNamespaces).toEqual([])
    expect(coldHealth.body.vectorCacheBytes).toBe(0)

    await mcpCall(coldSidecar, {
      namespace: 'ns_lru_2',
      name: 'search_memories',
      arguments: { query: 'LRU namespace two' },
    })

    const warmHealth = await coldSidecar.health()
    expect(warmHealth.status).toBe(200)
    expect(warmHealth.body.loadedNamespaces).toEqual(['ns_lru_2'])
    expect(Number(warmHealth.body.vectorCacheBytes)).toBeGreaterThanOrEqual(4096)
  })

  it('T2-F13-03: supports Porter stemming and safely sanitizes adversarial FTS5 syntax queries without 500 errors', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f13-t2-03-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f13-t2-03',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '9'.repeat(48),
      })
    )

    const seeded = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_fts_adv',
      records: [
        {
          type: 'discovery',
          what: 'Configuring sqlite checkpointing for concurrent writers',
          evidence: 'Porter stemmer matches configuring and configure',
        },
      ],
    })
    const recordId = String(seeded[0]!.id)

    // Stemmed search via GET /me/memory/records and MCP search_memories
    const stemmedList = await sidecar.requestJson<{ records: Array<{ id: string }> }>(
      '/v1/memory/me/records?q=configure',
      { method: 'GET', headers: sidecarMeHeaders({ namespace: 'ns_fts_adv' }) }
    )
    expect(stemmedList.status).toBe(200)
    expect(stemmedList.data.records.some((r) => r.id === recordId)).toBe(true)

    const adversarialQueries = [
      'OR NOT "sqlite:wal" () * ^ -',
      'NEAR(a, b) AND OR',
      '"""""(((((',
      'sqlite* NOT column:foo',
    ]
    for (const q of adversarialQueries) {
      const listRes = await sidecar.request(
        `/v1/memory/me/records?q=${encodeURIComponent(q)}`,
        { method: 'GET', headers: sidecarMeHeaders({ namespace: 'ns_fts_adv' }) }
      )
      expect(listRes.status).toBe(200)

      const mcpRes = await mcpCall(sidecar, {
        namespace: 'ns_fts_adv',
        name: 'search_memories',
        arguments: { query: q },
      })
      expect(mcpRes.status).toBe(200)
    }
  })

  it('T2-F13-04: handles concurrent WAL reads and writes across 3 namespaces with zero 500 or SQLITE_BUSY errors', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f13-t2-04-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f13-t2-04',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + 'a'.repeat(48),
      })
    )

    const namespaces = ['ns_conc_1', 'ns_conc_2', 'ns_conc_3']
    const seededIds: string[] = []
    for (let i = 0; i < namespaces.length; i += 1) {
      const recs = await seedNamespaceViaObserve({
        sidecar,
        anthropic,
        namespace: namespaces[i]!,
        userId: 200 + i,
        records: [{ type: 'discovery', what: `Concurrent WAL record ${namespaces[i]}` }],
      })
      seededIds.push(String(recs[0]!.id))
    }

    const ops: Array<Promise<{ status: number }>> = []
    for (let round = 0; round < 5; round += 1) {
      for (let i = 0; i < namespaces.length; i += 1) {
        const ns = namespaces[i]!
        const recId = seededIds[i]!
        const headers = sidecarMeHeaders({ namespace: ns, userId: 200 + i })
        const p = buildAnthropicMessagesPayload({ prompt: `Concurrent query ${round} for ${ns}` })

        ops.push(sidecar.request('/v1/memory/me/records?limit=10', { method: 'GET', headers }))
        ops.push(
          sidecar.request(`/v1/memory/me/records/${encodeURIComponent(recId)}`, {
            method: 'PATCH',
            headers,
            body: JSON.stringify({ evidence: `Updated round ${round} in ${ns}` }),
          })
        )
        ops.push(
          sidecar.request('/v1/memory/mcp', {
            method: 'POST',
            headers,
            body: JSON.stringify({
              jsonrpc: '2.0',
              id: round,
              method: 'tools/call',
              params: { name: 'search_memories', arguments: { query: `Concurrent WAL ${ns}` } },
            }),
          })
        )
        ops.push(
          sidecar.request('/v1/memory/prepare', {
            method: 'POST',
            headers: {
              ...headers,
              'X-Memory-Wire-Format': 'raw',
              'X-Memory-Provider': 'anthropic',
              'X-Memory-Path': '/v1/messages',
              'X-Memory-Session-Id': p.sessionId,
              'X-Memory-Headers': JSON.stringify(p.headers),
            },
            body: p.rawBody,
          })
        )
      }
    }

    const results = await Promise.all(ops)
    for (const r of results) {
      expect([200, 204]).toContain(r.status)
    }
    const logs = sidecar.getLogs()
    expect(logs.stderr).not.toContain('SQLITE_BUSY')
    expect(logs.stdout).not.toContain('SQLITE_BUSY')

    // Post-stress isolation check: each namespace contains only its own seeded/updated content
    for (let i = 0; i < namespaces.length; i += 1) {
      const ns = namespaces[i]!
      const recId = seededIds[i]!
      const listRes = await sidecar.requestJson<{ records: Array<Record<string, unknown>> }>(
        '/v1/memory/me/records?limit=50',
        { method: 'GET', headers: sidecarMeHeaders({ namespace: ns, userId: 200 + i }) }
      )
      expect(listRes.status).toBe(200)
      expect(listRes.data.records.length).toBe(1)
      expect(String(listRes.data.records[0]!.id)).toBe(recId)
      const serialized = JSON.stringify(listRes.data.records)
      expect(serialized).toContain(ns)
      expect(serialized).toContain('Updated round ')
      for (let j = 0; j < namespaces.length; j += 1) {
        if (j === i) continue
        expect(serialized).not.toContain(namespaces[j]!)
        expect(serialized).not.toContain(seededIds[j]!)
      }
    }
  })

  it('T2-F13-05: preserves existing 1024-dim SQLite BLOB when PATCH re-embedding fails (503 / zeroNorm)', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f13-t2-05-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f13-t2-05',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + 'b'.repeat(48),
      })
    )

    const seeded = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_patch_fail',
      records: [{ type: 'discovery', what: 'Original intact embedding record' }],
    })
    const recordId = String(seeded[0]!.id)
    const dbPath = dir.dbPath('ns_patch_fail')

    const readBlobHex = (): string => {
      const db = openMemoryDbReadOnly(dbPath)
      try {
        const row = db
          .query<{ embedding: Uint8Array }>(`SELECT embedding FROM memories WHERE id = ?`)
          .get(recordId)
        return Buffer.from(row!.embedding).toString('hex')
      } finally {
        db.close()
      }
    }

    const beforeHex = readBlobHex()
    expect(beforeHex.length).toBe(4096 * 2)

    openRouter.setBehavior({ status: 503 })
    const patch503 = await sidecar.request(`/v1/memory/me/records/${encodeURIComponent(recordId)}`, {
      method: 'PATCH',
      headers: sidecarMeHeaders({ namespace: 'ns_patch_fail' }),
      body: JSON.stringify({ what: 'Failed 503 update text' }),
    })
    expect(patch503.status).toBeGreaterThanOrEqual(400)
    expect(readBlobHex()).toBe(beforeHex)

    openRouter.setBehavior({ zeroNorm: true, dimensions: 1024 })
    const patchZero = await sidecar.request(
      `/v1/memory/me/records/${encodeURIComponent(recordId)}`,
      {
        method: 'PATCH',
        headers: sidecarMeHeaders({ namespace: 'ns_patch_fail' }),
        body: JSON.stringify({ what: 'Failed zeroNorm update text' }),
      }
    )
    expect(patchZero.status).toBeGreaterThanOrEqual(400)
    expect(readBlobHex()).toBe(beforeHex)

    // Sidecar recovers cleanly once OpenRouter returns 200 again
    openRouter.setBehavior({ status: 200, zeroNorm: false })
    const mcpRes = await mcpCall(sidecar, {
      namespace: 'ns_patch_fail',
      name: 'search_memories',
      arguments: { query: 'Original intact embedding' },
    })
    expect(mcpRes.status).toBe(200)
    expect(JSON.stringify(mcpRes.payload)).toContain(recordId)
  })

  it('T2-F13-06: handles empty namespace queries, pagination boundaries, and missing record IDs cleanly', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f13-t2-06-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f13-t2-06',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + 'c'.repeat(48),
      })
    )

    const headers = sidecarMeHeaders({ namespace: 'ns_empty' })

    const statsRes = await sidecar.requestJson<Record<string, unknown>>('/v1/memory/me/stats', {
      method: 'GET',
      headers,
    })
    expect(statsRes.status).toBe(200)
    expect(Number(statsRes.data.total ?? statsRes.data.active ?? 0)).toBe(0)

    const listEmpty = await sidecar.requestJson<{ records: unknown[] }>(
      '/v1/memory/me/records?limit=1&offset=100',
      { method: 'GET', headers }
    )
    expect(listEmpty.status).toBe(200)
    expect(listEmpty.data.records).toEqual([])

    const exportEmpty = await sidecar.request('/v1/memory/me/export', {
      method: 'GET',
      headers,
    })
    expect(exportEmpty.status).toBe(200)

    const missingGet = await sidecar.request('/v1/memory/me/records/nonexistent-id-999', {
      method: 'GET',
      headers,
    })
    expect(missingGet.status).toBe(404)

    const mcpEmpty = await mcpCall(sidecar, {
      namespace: 'ns_empty',
      name: 'search_memories',
      arguments: { query: 'anything' },
    })
    expect(mcpEmpty.status).toBe(200)
    expect((mcpEmpty.payload as { error?: unknown }).error).toBeUndefined()
  })
})

// ===========================================================================
// Feature 14: 1024-Dim MRL Float32 via OpenRouter (data_collection: deny) (12 tests)
// ===========================================================================

describe('Feature 14: 1024-Dim MRL Float32 via OpenRouter (data_collection: deny)', () => {
  it('T1-F14-01: unconditionally sets provider.data_collection=deny, qwen3-embedding-8b, and dimensions=1024 on ingest and retrieval', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f14-t1-01-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f14-01',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + 'd'.repeat(48),
      })
    )

    await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_or_deny',
      records: [{ type: 'discovery', what: 'OpenRouter data_collection deny verification' }],
    })

    const prepPayload = buildAnthropicMessagesPayload({
      prompt: 'Retrieve OpenRouter data_collection deny verification record',
    })
    const prepRes = await sidecar.prepareRaw({
      namespace: 'ns_or_deny',
      provider: 'anthropic',
      path: '/v1/messages',
      headers: prepPayload.headers,
      sessionId: prepPayload.sessionId,
      userId: 101,
      rawBody: prepPayload.rawBody,
    })
    expect([200, 204]).toContain(prepRes.status)

    await mcpCall(sidecar, {
      namespace: 'ns_or_deny',
      name: 'search_memories',
      arguments: { query: 'OpenRouter data_collection' },
    })

    expect(openRouter.requests.length).toBeGreaterThanOrEqual(2)
    for (const req of openRouter.requests) {
      expect(req.body?.model).toBe('qwen/qwen3-embedding-8b')
      expect(req.body?.dimensions).toBe(1024)
      expect((req.body?.provider as Record<string, unknown> | undefined)?.data_collection).toBe(
        'deny'
      )
    }
  })

  it('T1-F14-02: uses X-Memory-OpenRouter-Key header when provided and falls back to OPENROUTER_API_KEY env', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f14-t1-02-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-fallback',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + 'e'.repeat(48),
      })
    )

    // With per-user header override
    await mcpCall(sidecar, {
      namespace: 'ns_key_override',
      openRouterApiKey: 'sk-or-user-99',
      name: 'search_memories',
      arguments: { query: 'User override OpenRouter key query' },
    })
    expect(openRouter.requests.length).toBe(1)
    expect(openRouter.requests[0]!.authorization).toBe('Bearer sk-or-user-99')

    // Without override -> server fallback
    openRouter.reset()
    await mcpCall(sidecar, {
      namespace: 'ns_key_override',
      name: 'search_memories',
      arguments: { query: 'Fallback OpenRouter key query' },
    })
    expect(openRouter.requests.length).toBe(1)
    expect(openRouter.requests[0]!.authorization).toBe('Bearer sk-or-fallback')
  })

  it('T1-F14-03: slices 4096-dim upstream OpenRouter response to 1024 MRL prefix and L2-normalizes cleanly', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f14-t1-03-'))
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        dimensions: 4096,
        vectorGenerator: () => makeBasisVector4096([3, 4], 999),
      })
    )
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f14-03',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + 'f'.repeat(48),
      })
    )

    const seeded = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_mrl_4096',
      records: [{ type: 'discovery', what: 'MRL 4096 to 1024 truncation verification' }],
    })
    const recordId = String(seeded[0]!.id)

    const db = openMemoryDbReadOnly(dir.dbPath('ns_mrl_4096'))
    let blob: Uint8Array | null = null
    try {
      const row = db
        .query<{ embedding: Uint8Array }>(`SELECT embedding FROM memories WHERE id = ?`)
        .get(recordId)
      blob = row?.embedding ?? null
    } finally {
      db.close()
    }

    expect(blob).not.toBeNull()
    const inspected = inspectEmbeddingBlob(blob!, DEFAULT_EMBEDDING_DIM)
    expect(inspected.byteLength).toBe(4096)
    expect(inspected.dim).toBe(1024)
    expect(inspected.isUnitNormalized).toBe(true)
    expect(Math.abs(inspected.values[0]! - 0.6)).toBeLessThan(1e-5)
    expect(Math.abs(inspected.values[1]! - 0.8)).toBeLessThan(1e-5)
    expect(Math.abs(inspected.values[2]!)).toBeLessThan(1e-6)
  })

  it('T1-F14-04: L2-normalizes unnormalized 1024-dim upstream vectors and preserves cosine similarity ranking', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f14-t1-04-'))
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        dimensions: 1024,
        vectorGenerator: (text) => {
          const vec = new Array<number>(1024).fill(0)
          if (text.includes('aligned_target')) {
            vec[0] = 5
            vec[1] = 12
          } else {
            vec[2] = 7
          }
          return vec
        },
      })
    )
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f14-04',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '0'.repeat(48),
      })
    )

    const recA = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_cosine',
      records: [{ type: 'discovery', what: 'aligned_target unnormalized 5-12-13 triangle' }],
    })
    const recB = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_cosine',
      records: [{ type: 'discovery', what: 'orthogonal_decoy unrelated entry' }],
    })
    const alignedRec = recB.find((r) => String(r.what ?? '').includes('aligned_target')) ?? recA[0]
    const orthoRec = recB.find((r) => String(r.what ?? '').includes('orthogonal_decoy'))
    expect(alignedRec).toBeDefined()
    expect(orthoRec).toBeDefined()
    const idAligned = String(alignedRec!.id)
    const idOrtho = String(orthoRec!.id)

    const db = openMemoryDbReadOnly(dir.dbPath('ns_cosine'))
    let alignedBlob: Uint8Array | null = null
    try {
      alignedBlob =
        db
          .query<{ embedding: Uint8Array }>(`SELECT embedding FROM memories WHERE id = ?`)
          .get(idAligned)?.embedding ?? null
    } finally {
      db.close()
    }
    const inspected = inspectEmbeddingBlob(alignedBlob!, 1024)
    expect(inspected.isUnitNormalized).toBe(true)
    expect(Math.abs(inspected.values[0]! - 5 / 13)).toBeLessThan(1e-5)
    expect(Math.abs(inspected.values[1]! - 12 / 13)).toBeLessThan(1e-5)

    // Query aligned with [5, 12, 0...] -> aligned record ranks first
    const searchRes = await mcpCall(sidecar, {
      namespace: 'ns_cosine',
      name: 'search_memories',
      arguments: { query: 'aligned_target cosine query' },
    })
    expect(searchRes.status).toBe(200)
    const text = JSON.stringify(searchRes.payload)
    const idxAligned = text.indexOf(idAligned)
    const idxOrtho = text.indexOf(idOrtho)
    expect(idxAligned).toBeGreaterThan(-1)
    if (idxOrtho !== -1) {
      expect(idxAligned).toBeLessThan(idxOrtho)
    }
  })

  it('T1-F14-05: re-embeds on PATCH/update_memory while deprecate and restore emit zero OpenRouter calls', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f14-t1-05-'))
    let vectorPhase = 1
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        dimensions: 1024,
        vectorGenerator: () => {
          const v = new Array<number>(1024).fill(0)
          if (vectorPhase === 1) v[0] = 1
          else v[1] = 1
          return v
        },
      })
    )
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f14-05',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '1'.repeat(48),
      })
    )

    const seeded = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_reembed',
      records: [{ type: 'discovery', what: 'Initial phase 1 text' }],
    })
    const recordId = String(seeded[0]!.id)

    openRouter.reset()
    vectorPhase = 2
    const updateCall = await mcpCall(sidecar, {
      namespace: 'ns_reembed',
      name: 'update_memory',
      arguments: { id: recordId, what: 'Updated phase 2 text' },
    })
    expect(updateCall.status).toBe(200)
    expect(openRouter.requests.length).toBe(1)
    expect((openRouter.requests[0]!.body?.provider as Record<string, unknown>)?.data_collection).toBe(
      'deny'
    )

    const db = openMemoryDbReadOnly(dir.dbPath('ns_reembed'))
    let updatedBlob: Uint8Array | null = null
    try {
      updatedBlob =
        db
          .query<{ embedding: Uint8Array }>(`SELECT embedding FROM memories WHERE id = ?`)
          .get(recordId)?.embedding ?? null
    } finally {
      db.close()
    }
    const inspected = inspectEmbeddingBlob(updatedBlob!, 1024)
    expect(Math.abs(inspected.values[0]!)).toBeLessThan(1e-6)
    expect(Math.abs(inspected.values[1]! - 1)).toBeLessThan(1e-5)

    // Deprecate and restore must NOT call OpenRouter
    openRouter.reset()
    const depRes = await mcpCall(sidecar, {
      namespace: 'ns_reembed',
      name: 'deprecate_memory',
      arguments: { id: recordId, reason: 'Checking zero OpenRouter calls' },
    })
    expect(depRes.status).toBe(200)
    const restRes = await mcpCall(sidecar, {
      namespace: 'ns_reembed',
      name: 'restore_memory',
      arguments: { id: recordId },
    })
    expect(restRes.status).toBe(200)
    expect(openRouter.requests.length).toBe(0)
  })

  it('T1-F14-06: matches @claude-memory/core truncateAndNormalizeMrl(vec4096, 1024) byte-for-byte with sidecar SQLite BLOB', async () => {
    const core = await loadCorePackage()
    expect(core.DEFAULT_LOCAL_EMBEDDING_DIM).toBe(4096)
    expect(core.DEFAULT_SERVER_EMBEDDING_DIM).toBe(1024)

    const sample4096 = makeUnitVector4096(424242)
    const expectedFloat32 = core.truncateAndNormalizeMrl(sample4096, 1024)
    const expectedBytes = Buffer.from(
      expectedFloat32.buffer,
      expectedFloat32.byteOffset,
      expectedFloat32.byteLength
    )

    const dir = trackDir(createEphemeralDataDir('cm-f14-t1-06-'))
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        dimensions: 4096,
        vectorGenerator: () => sample4096,
      })
    )
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f14-06',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '2'.repeat(48),
      })
    )

    const seeded = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_parity',
      records: [{ type: 'discovery', what: 'Core MRL parity record' }],
    })
    const recordId = String(seeded[0]!.id)

    const db = openMemoryDbReadOnly(dir.dbPath('ns_parity'))
    let actualBytes: Buffer | null = null
    try {
      const row = db
        .query<{ embedding: Uint8Array }>(`SELECT embedding FROM memories WHERE id = ?`)
        .get(recordId)
      actualBytes = row ? Buffer.from(row.embedding) : null
    } finally {
      db.close()
    }

    expect(actualBytes).not.toBeNull()
    expect(actualBytes!.byteLength).toBe(4096)
    expect(actualBytes!.equals(expectedBytes)).toBe(true)
  })

  it('T2-F14-01: rejects undersized (<1024-dim) OpenRouter embedding responses without persisting bad BLOBs', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f14-t2-01-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f14-t2-01',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '3'.repeat(48),
      })
    )

    const seeded = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_short_vec',
      records: [
        {
          type: 'discovery',
          what: 'Initial intact 1024-dim discovery before 512-dim fault',
          evidence: 'Seeded cleanly before undersized OpenRouter embedding response',
        },
      ],
    })
    const initialId = String(seeded[0]!.id)
    const dbPath = dir.dbPath('ns_short_vec')

    const dbBefore = openMemoryDbReadOnly(dbPath)
    let beforeRows: Array<{ id: string; embedding: Uint8Array | null }> = []
    try {
      beforeRows = dbBefore
        .query<{ id: string; embedding: Uint8Array | null }>(`SELECT id, embedding FROM memories`)
        .all()
    } finally {
      dbBefore.close()
    }
    expect(beforeRows.length).toBe(1)
    expect(beforeRows[0]!.embedding).not.toBeNull()
    const beforeInspected = inspectEmbeddingBlob(beforeRows[0]!.embedding!, 1024)
    expect(beforeInspected.byteLength).toBe(4096)
    expect(beforeInspected.isUnitNormalized).toBe(true)
    const initialBlobHex = Buffer.from(beforeRows[0]!.embedding!).toString('hex')

    // Switch OpenRouter mock to undersized 512-dim responses
    openRouter.setBehavior({ dimensions: 512 })

    // Read path (MCP search_memories & /prepare) handles undersized vectors cleanly without 500
    const searchRes = await mcpCall(sidecar, {
      namespace: 'ns_short_vec',
      name: 'search_memories',
      arguments: { query: 'Short vector test' },
    })
    expect([200, 422, 502]).toContain(searchRes.status)

    const payload = buildAnthropicMessagesPayload({ prompt: 'Trigger prepare with 512-dim embed' })
    const prepRes = await sidecar.prepareRaw({
      namespace: 'ns_short_vec',
      provider: 'anthropic',
      path: '/v1/messages',
      headers: payload.headers,
      sessionId: payload.sessionId,
      userId: 101,
      rawBody: payload.rawBody,
    })
    expect([200, 204]).toContain(prepRes.status)

    // Write path 1: PATCH update must fail/reject without corrupting or replacing the 4096-byte BLOB
    const patchRes = await sidecar.request(`/v1/memory/me/records/${encodeURIComponent(initialId)}`, {
      method: 'PATCH',
      headers: sidecarMeHeaders({ namespace: 'ns_short_vec' }),
      body: JSON.stringify({ what: 'Corrupted 512-dim update attempt' }),
    })
    expect(patchRes.status).not.toBe(200)
    expect(patchRes.status).toBeGreaterThanOrEqual(400)

    // Write path 2: /observe + compaction extraction must not persist a 512-dim record
    const obsSessionId = `sess-short-write-${crypto.randomUUID()}`
    anthropic.setResponse({
      handler: makeOpaqueSeedToolHandler([
        buildEmitRecordInput({
          type: 'discovery',
          what: 'Undersized 512-dim discovery should never be persisted',
        }),
      ]),
    })
    const obsReqPayload = buildAnthropicMessagesPayload({
      sessionId: obsSessionId,
      prompt: 'Persist undersized 512-dim discovery in storage test',
    })
    const obsRes = await sidecar.request('/v1/memory/observe', {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'X-Memory-Namespace': 'ns_short_vec',
        'X-Memory-User-Id': '101',
        'X-Memory-Provider': 'anthropic',
        'X-Memory-Session-Id': obsSessionId,
      },
      body: JSON.stringify({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: obsSessionId,
        userId: 101,
        namespace: 'ns_short_vec',
        requestBody: obsReqPayload.rawBody,
        assistantText: 'Attempting extraction while OpenRouter returns 512 dims.',
        toolCalls: [],
        usage: { input_tokens: 300, output_tokens: 120 },
      }),
    })
    expect(obsRes.status).toBe(202)

    const compactRes = await sidecar.prepareRaw({
      namespace: 'ns_short_vec',
      provider: 'anthropic',
      path: '/v1/messages',
      mode: 'compaction',
      headers: { ...obsReqPayload.headers, 'x-cc-compaction-request': '1' },
      sessionId: obsSessionId,
      userId: 101,
      rawBody: obsReqPayload.rawBody,
    })
    expect([200, 204]).toContain(compactRes.status)
    await Bun.sleep(250)

    const dbAfter = openMemoryDbReadOnly(dbPath)
    let afterRows: Array<{ id: string; content: string; embedding: Uint8Array | null }> = []
    try {
      afterRows = dbAfter
        .query<{ id: string; content: string; embedding: Uint8Array | null }>(
          `SELECT id, content_json AS content, embedding FROM memories`
        )
        .all()
    } finally {
      dbAfter.close()
    }
    expect(afterRows.length).toBe(1)
    expect(afterRows[0]!.id).toBe(initialId)
    expect(afterRows[0]!.content).not.toContain('Corrupted 512-dim update attempt')
    expect(afterRows[0]!.embedding).not.toBeNull()
    const afterInspected = inspectEmbeddingBlob(afterRows[0]!.embedding!, 1024)
    expect(afterInspected.byteLength).toBe(4096)
    expect(afterInspected.isUnitNormalized).toBe(true)
    expect(Buffer.from(afterRows[0]!.embedding!).toString('hex')).toBe(initialBlobHex)

    const health = await sidecar.health()
    expect(health.status).toBe(200)
    expect(health.body.ok).toBe(true)
  })

  it('T2-F14-02: rejects zero-norm and malformed JSON OpenRouter payloads without NaN BLOBs or crashes', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f14-t2-02-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f14-t2-02',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '4'.repeat(48),
      })
    )

    const seeded = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_bad_embed',
      records: [
        {
          type: 'discovery',
          what: 'Initial intact 1024-dim discovery before zero-norm and malformed JSON faults',
          evidence: 'Seeded cleanly before corrupt OpenRouter payloads',
        },
      ],
    })
    const initialId = String(seeded[0]!.id)
    const dbPath = dir.dbPath('ns_bad_embed')

    const dbBefore = openMemoryDbReadOnly(dbPath)
    let beforeRows: Array<{ id: string; embedding: Uint8Array | null }> = []
    try {
      beforeRows = dbBefore
        .query<{ id: string; embedding: Uint8Array | null }>(`SELECT id, embedding FROM memories`)
        .all()
    } finally {
      dbBefore.close()
    }
    expect(beforeRows.length).toBe(1)
    expect(beforeRows[0]!.embedding).not.toBeNull()
    expect(inspectEmbeddingBlob(beforeRows[0]!.embedding!, 1024).isUnitNormalized).toBe(true)
    const initialBlobHex = Buffer.from(beforeRows[0]!.embedding!).toString('hex')

    // Phase 1: zero-norm OpenRouter response on /prepare, PATCH write, and /observe+compaction
    openRouter.setBehavior({ zeroNorm: true, dimensions: 1024 })

    const p1 = buildAnthropicMessagesPayload({ prompt: 'Zero norm embedding probe' })
    const r1 = await sidecar.prepareRaw({
      namespace: 'ns_bad_embed',
      provider: 'anthropic',
      path: '/v1/messages',
      headers: p1.headers,
      sessionId: p1.sessionId,
      userId: 101,
      rawBody: p1.rawBody,
    })
    expect([200, 204]).toContain(r1.status)

    const patchZero = await sidecar.request(
      `/v1/memory/me/records/${encodeURIComponent(initialId)}`,
      {
        method: 'PATCH',
        headers: sidecarMeHeaders({ namespace: 'ns_bad_embed' }),
        body: JSON.stringify({ what: 'Zero norm update attempt' }),
      }
    )
    expect(patchZero.status).not.toBe(200)
    expect(patchZero.status).toBeGreaterThanOrEqual(400)

    const obsZeroSession = `sess-zero-write-${crypto.randomUUID()}`
    anthropic.setResponse({
      handler: makeOpaqueSeedToolHandler([
        buildEmitRecordInput({ type: 'discovery', what: 'Should never persist zero-norm BLOB' }),
      ]),
    })
    const obsZeroPayload = buildAnthropicMessagesPayload({
      sessionId: obsZeroSession,
      prompt: 'Zero norm extraction probe',
    })
    const obsZeroRes = await sidecar.request('/v1/memory/observe', {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'X-Memory-Namespace': 'ns_bad_embed',
        'X-Memory-User-Id': '101',
        'X-Memory-Provider': 'anthropic',
        'X-Memory-Session-Id': obsZeroSession,
      },
      body: JSON.stringify({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: obsZeroSession,
        userId: 101,
        namespace: 'ns_bad_embed',
        requestBody: obsZeroPayload.rawBody,
        assistantText: 'Zero norm extraction response.',
        toolCalls: [],
        usage: { input_tokens: 300, output_tokens: 120 },
      }),
    })
    expect(obsZeroRes.status).toBe(202)
    const compactZeroRes = await sidecar.prepareRaw({
      namespace: 'ns_bad_embed',
      provider: 'anthropic',
      path: '/v1/messages',
      mode: 'compaction',
      headers: { ...obsZeroPayload.headers, 'x-cc-compaction-request': '1' },
      sessionId: obsZeroSession,
      userId: 101,
      rawBody: obsZeroPayload.rawBody,
    })
    expect([200, 204]).toContain(compactZeroRes.status)

    // Phase 2: malformed JSON OpenRouter response on /prepare, PATCH write, and /observe+compaction
    openRouter.setBehavior({ malformedJson: true })

    const p2 = buildAnthropicMessagesPayload({ prompt: 'Malformed json embedding probe' })
    const r2 = await sidecar.prepareRaw({
      namespace: 'ns_bad_embed',
      provider: 'anthropic',
      path: '/v1/messages',
      headers: p2.headers,
      sessionId: p2.sessionId,
      userId: 101,
      rawBody: p2.rawBody,
    })
    expect([200, 204]).toContain(r2.status)

    const patchMalformed = await sidecar.request(
      `/v1/memory/me/records/${encodeURIComponent(initialId)}`,
      {
        method: 'PATCH',
        headers: sidecarMeHeaders({ namespace: 'ns_bad_embed' }),
        body: JSON.stringify({ what: 'Malformed JSON update attempt' }),
      }
    )
    expect(patchMalformed.status).not.toBe(200)
    expect(patchMalformed.status).toBeGreaterThanOrEqual(400)

    const obsMalformedSession = `sess-malformed-write-${crypto.randomUUID()}`
    anthropic.setResponse({
      handler: makeOpaqueSeedToolHandler([
        buildEmitRecordInput({ type: 'discovery', what: 'Should never persist malformed JSON BLOB' }),
      ]),
    })
    const obsMalformedPayload = buildAnthropicMessagesPayload({
      sessionId: obsMalformedSession,
      prompt: 'Malformed JSON extraction probe',
    })
    const obsMalformedRes = await sidecar.request('/v1/memory/observe', {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'X-Memory-Namespace': 'ns_bad_embed',
        'X-Memory-User-Id': '101',
        'X-Memory-Provider': 'anthropic',
        'X-Memory-Session-Id': obsMalformedSession,
      },
      body: JSON.stringify({
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: obsMalformedSession,
        userId: 101,
        namespace: 'ns_bad_embed',
        requestBody: obsMalformedPayload.rawBody,
        assistantText: 'Malformed JSON extraction response.',
        toolCalls: [],
        usage: { input_tokens: 300, output_tokens: 120 },
      }),
    })
    expect(obsMalformedRes.status).toBe(202)
    const compactMalformedRes = await sidecar.prepareRaw({
      namespace: 'ns_bad_embed',
      provider: 'anthropic',
      path: '/v1/messages',
      mode: 'compaction',
      headers: { ...obsMalformedPayload.headers, 'x-cc-compaction-request': '1' },
      sessionId: obsMalformedSession,
      userId: 101,
      rawBody: obsMalformedPayload.rawBody,
    })
    expect([200, 204]).toContain(compactMalformedRes.status)
    await Bun.sleep(250)

    const dbAfter = openMemoryDbReadOnly(dbPath)
    let afterRows: Array<{ id: string; content: string; embedding: Uint8Array | null }> = []
    try {
      afterRows = dbAfter
        .query<{ id: string; content: string; embedding: Uint8Array | null }>(
          `SELECT id, content_json AS content, embedding FROM memories`
        )
        .all()
    } finally {
      dbAfter.close()
    }
    expect(afterRows.length).toBe(1)
    expect(afterRows[0]!.id).toBe(initialId)
    expect(afterRows[0]!.content).not.toContain('Zero norm update attempt')
    expect(afterRows[0]!.content).not.toContain('Malformed JSON update attempt')
    expect(afterRows[0]!.embedding).not.toBeNull()
    const afterInspected = inspectEmbeddingBlob(afterRows[0]!.embedding!, 1024)
    expect(afterInspected.byteLength).toBe(4096)
    expect(afterInspected.finite).toBe(true)
    expect(afterInspected.isUnitNormalized).toBe(true)
    expect(Buffer.from(afterRows[0]!.embedding!).toString('hex')).toBe(initialBlobHex)

    const health = await sidecar.health()
    expect(health.status).toBe(200)
    expect(health.body.ok).toBe(true)
  })

  it('T2-F14-03: fails open on OpenRouter 401/429/503 errors during /prepare and recovers when OpenRouter returns 200', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f14-t2-03-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f14-t2-03',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '5'.repeat(48),
      })
    )

    const seeded = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_or_err',
      records: [{ type: 'discovery', what: 'Recoverable FTS5 memory keyword delta_recover_88' }],
    })
    expect(seeded.length).toBeGreaterThanOrEqual(1)

    openRouter.enqueueBehavior({ status: 401 }, { status: 429 }, { status: 503 })

    for (const code of [401, 429, 503]) {
      const p = buildAnthropicMessagesPayload({
        prompt: `How does delta_recover_88 behave under ${code}?`,
      })
      const res = await sidecar.prepareRaw({
        namespace: 'ns_or_err',
        provider: 'anthropic',
        path: '/v1/messages',
        headers: p.headers,
        sessionId: p.sessionId,
        userId: 101,
        rawBody: p.rawBody,
      })
      expect([200, 204]).toContain(res.status)
    }

    // OpenRouter returns 200 again -> retrieval succeeds cleanly
    const searchAfter = await mcpCall(sidecar, {
      namespace: 'ns_or_err',
      name: 'search_memories',
      arguments: { query: 'delta_recover_88' },
    })
    expect(searchAfter.status).toBe(200)
    expect(JSON.stringify(searchAfter.payload)).toContain('delta_recover_88')
  })

  it('T2-F14-04: boots without OpenRouter API key, executes failed-Bash lookup with 0 OpenRouter calls, and never sends empty Bearer headers', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f14-t2-04-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer())
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    // First seed a failure record with a per-request key so the DB has a known failure
    const seederSidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '6'.repeat(48),
      })
    )
    await seedNamespaceViaObserve({
      sidecar: seederSidecar,
      anthropic,
      namespace: 'ns_nokey',
      openRouterApiKey: 'sk-or-seed-only',
      records: [
        {
          type: 'error',
          errorText: 'Cannot find module "@claude-memory/core"',
          errorType: 'module_not_found',
          resolution: 'Run pnpm run build:core before executing tests.',
        },
      ],
    })
    await seederSidecar.stop()

    // Now start sidecar WITHOUT OPENROUTER_API_KEY env and call WITHOUT X-Memory-OpenRouter-Key
    openRouter.reset()
    const noKeySidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '6'.repeat(48),
      })
    )

    const health = await noKeySidecar.health()
    expect(health.status).toBe(200)
    expect(health.body.ok).toBe(true)

    const failedBashMsgs = buildAnthropicFailedBashTurn({
      command: 'bun test packages/core',
      errorOutput: 'Exit code 1\nerror: Cannot find module "@claude-memory/core"',
    })
    const failedPayload = buildAnthropicMessagesPayload({ messages: failedBashMsgs })
    const failedPrep = await noKeySidecar.prepareRaw({
      namespace: 'ns_nokey',
      provider: 'anthropic',
      path: '/v1/messages',
      headers: failedPayload.headers,
      sessionId: failedPayload.sessionId,
      userId: 101,
      rawBody: failedPayload.rawBody,
    })
    expect(failedPrep.status).toBe(200)
    expect(failedPrep.modified).toBe(true)
    expect(failedPrep.body ?? '').toContain('known-failure-matches')
    expect(openRouter.requests.length).toBe(0)

    // Regular prompt without OpenRouter key degrades gracefully and never sends empty Bearer
    const regPayload = buildAnthropicMessagesPayload({
      prompt: 'How do we fix module_not_found in packages/core?',
    })
    const regPrep = await noKeySidecar.prepareRaw({
      namespace: 'ns_nokey',
      provider: 'anthropic',
      path: '/v1/messages',
      headers: regPayload.headers,
      sessionId: regPayload.sessionId,
      userId: 101,
      rawBody: regPayload.rawBody,
    })
    expect([200, 204]).toContain(regPrep.status)
    for (const r of openRouter.requests) {
      expect(r.authorization).not.toBe('Bearer ')
      expect(r.authorization).not.toBe('Bearer')
    }
  })

  it('T2-F14-05: handles high OpenRouter latency and client abort cleanly without hanging subsequent requests', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f14-t2-05-'))
    const vectorGenerator = (text: string): number[] =>
      text.includes('zephyr_timeout_44') ? makeBasisVector1024(7) : makeBasisVector1024(8)
    const openRouter = trackOpenRouter(startMockOpenRouterServer({ latencyMs: 0, vectorGenerator }))
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-f14-t2-05',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '7'.repeat(48),
      })
    )

    const seeded = await seedNamespaceViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_slow_or',
      records: [
        {
          type: 'discovery',
          what: 'Latency abort recovery discovery zephyr_timeout_44',
          evidence: 'Verified clean abort propagation and subsequent <memory-context> retrieval',
        },
      ],
    })
    const seededId = String(seeded[0]!.id)

    openRouter.setBehavior({ latencyMs: 3500, vectorGenerator })

    const slowPayload = buildAnthropicMessagesPayload({
      prompt: 'How does zephyr_timeout_44 behave under OpenRouter latency?',
    })
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), 400)
    let aborted = false
    let slowStatus: number | null = null
    try {
      const res = await sidecar.prepareRaw({
        namespace: 'ns_slow_or',
        provider: 'anthropic',
        path: '/v1/messages',
        headers: slowPayload.headers,
        sessionId: slowPayload.sessionId,
        userId: 101,
        rawBody: slowPayload.rawBody,
        signal: controller.signal,
      })
      slowStatus = res.status
    } catch {
      aborted = true
    } finally {
      clearTimeout(timer)
    }
    expect(aborted || slowStatus === 200 || slowStatus === 204).toBe(true)
    if (slowStatus !== null) {
      expect(slowStatus).not.toBe(500)
    }

    // Restore fast OpenRouter and verify subsequent /prepare succeeds and injects <prior-knowledge> cleanly
    openRouter.setBehavior({ latencyMs: 0, vectorGenerator })
    anthropic.setResponse({
      handler: makeOpaqueSeedToolHandler([{ id: seededId }]),
    })
    const recoveryPayload = buildAnthropicMessagesPayload({
      prompt: 'Explain zephyr_timeout_44 abort recovery and <memory-context> injection',
    })
    const recoveryRes = await sidecar.prepareRaw({
      namespace: 'ns_slow_or',
      provider: 'anthropic',
      path: '/v1/messages',
      headers: recoveryPayload.headers,
      sessionId: recoveryPayload.sessionId,
      userId: 101,
      rawBody: recoveryPayload.rawBody,
    })
    expect(recoveryRes.status).toBe(200)
    expect(recoveryRes.modified).toBe(true)
    expect(recoveryRes.body ?? '').toContain('<prior-knowledge>')
    expect(recoveryRes.injectedIds ?? []).toContain(seededId)

    const health = await sidecar.health()
    expect(health.status).toBe(200)
    expect(health.body.ok).toBe(true)
  })

  it('T2-F14-06: isolates concurrent per-user X-Memory-OpenRouter-Key headers across parallel requests', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f14-t2-06-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer({ latencyMs: 25 }))
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-server-default',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '8'.repeat(48),
      })
    )

    const calls: Array<Promise<{ status: number }>> = []
    for (let i = 0; i < 6; i += 1) {
      calls.push(
        mcpCall(sidecar, {
          namespace: 'ns_user_a',
          userId: 1,
          openRouterApiKey: 'sk-or-key-ALPHA',
          name: 'search_memories',
          arguments: { query: `marker_ALPHA_${i}` },
        })
      )
      calls.push(
        mcpCall(sidecar, {
          namespace: 'ns_user_b',
          userId: 2,
          openRouterApiKey: 'sk-or-key-BETA',
          name: 'search_memories',
          arguments: { query: `marker_BETA_${i}` },
        })
      )
    }

    const responses = await Promise.all(calls)
    for (const r of responses) {
      expect(r.status).toBe(200)
    }

    expect(openRouter.requests.length).toBe(12)
    for (const req of openRouter.requests) {
      const inputStr = JSON.stringify(req.body?.input ?? '')
      if (inputStr.includes('marker_ALPHA_')) {
        expect(req.authorization).toBe('Bearer sk-or-key-ALPHA')
      } else if (inputStr.includes('marker_BETA_')) {
        expect(req.authorization).toBe('Bearer sk-or-key-BETA')
      }
    }
  })
})

// ===========================================================================
// Feature 19 (CLI): scripts/import-lancedb-to-sqlite.ts (12 tests)
// ===========================================================================

describe('Feature 19 (CLI): scripts/import-lancedb-to-sqlite.ts', () => {
  it('T1-F19C-01: script exists, compiles under tsconfig.scripts.json, and --help exits 0 documenting --dry-run without touching ~/.claude-memory', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f19c-t1-01-'))
    expect(fs.existsSync(IMPORT_CLI_CONTRACT.scriptPath)).toBe(true)

    const tscProc = Bun.spawn(
      ['bunx', 'tsc', '--noEmit', '-p', path.join(REPO_ROOT, 'tsconfig.scripts.json')],
      { cwd: REPO_ROOT, stdout: 'pipe', stderr: 'pipe' }
    )
    const [tscOut, tscErr, tscCode] = await Promise.all([
      new Response(tscProc.stdout).text(),
      new Response(tscProc.stderr).text(),
      tscProc.exited,
    ])
    expect({ tscCode, tscOut, tscErr }.tscCode).toBe(0)

    const helpRes = await runImportCli([IMPORT_CLI_CONTRACT.flags.help], dir.dir)
    expect(helpRes.exitCode).toBe(0)
    const combined = `${helpRes.stdout}\n${helpRes.stderr}`
    expect(combined).toContain('--dry-run')
    expect(combined).not.toContain(REAL_USER_MEMORY_DIR)
  })

  it('T1-F19C-02: --dry-run on multi-host LanceDB fixtures prints summary and creates zero SQLite .db files', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f19c-t1-02-'))
    const lanceSilwen = await createLanceFixtureDir(
      path.join(dir.dir, 'lance-silwen'),
      'memories',
      [
        makeLanceRow({
          id: 'dry-1',
          type: 'discovery',
          contentObj: { what: 'Silwen dry run record', where: 'src/a.ts', evidence: 'ok', confidence: 'verified' },
          exactText: 'Silwen dry run record',
          searchText: 'Silwen dry run record',
          project: '/home/luthriel/Programming/claude-memory',
          scope: 'project',
        }),
      ]
    )
    const lanceIvory = await createLanceFixtureDir(
      path.join(dir.dir, 'lance-ivory'),
      'memories',
      [
        makeLanceRow({
          id: 'dry-2',
          type: 'command',
          contentObj: {
            command: 'pnpm test',
            exitCode: 0,
            outcome: 'success',
            context: { project: '/Users/tom/Code/claude-memory', cwd: '/Users/tom/Code/claude-memory', intent: 'test' },
          },
          exactText: 'pnpm test',
          searchText: 'pnpm test',
          project: '/Users/tom/Code/claude-memory',
          scope: 'project',
        }),
      ]
    )

    const targetDb = dir.dbPath('dry_ns')
    const res = await runImportCli(
      [
        IMPORT_CLI_CONTRACT.flags.source,
        lanceSilwen,
        IMPORT_CLI_CONTRACT.flags.source,
        lanceIvory,
        IMPORT_CLI_CONTRACT.flags.table,
        'memories',
        IMPORT_CLI_CONTRACT.flags.output,
        targetDb,
        IMPORT_CLI_CONTRACT.flags.dryRun,
      ],
      dir.dir
    )
    expect(res.exitCode).toBe(0)
    expect(res.stdout.length).toBeGreaterThan(0)
    expect(fs.existsSync(targetDb)).toBe(false)
  })

  it('T1-F19C-03: imports all 5 record types into a 0o600 WAL SQLite DB with synced memories_fts', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f19c-t1-03-'))
    const lanceDir = await createLanceFixtureDir(path.join(dir.dir, 'lance-all5'), 'memories', [
      makeLanceRow({
        id: 'rec-cmd',
        type: 'command',
        contentObj: {
          command: 'bun test test/e2e-server',
          exitCode: 0,
          outcome: 'success',
          resolution: 'Runs server E2E tests',
          context: { project: '/home/luthriel/Programming/claude-memory', cwd: '/home/luthriel/Programming/claude-memory', intent: 'test' },
        },
        exactText: 'bun test test/e2e-server',
        searchText: 'bun test test/e2e-server Runs server E2E tests',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
      }),
      makeLanceRow({
        id: 'rec-err',
        type: 'error',
        contentObj: {
          errorText: 'FTS5 syntax error near OR',
          errorType: 'sqlite_fts',
          resolution: 'Quote query tokens for FTS5 MATCH',
          context: { project: '/home/luthriel/Programming/claude-memory', tool: 'Bash' },
        },
        exactText: 'FTS5 syntax error near OR',
        searchText: 'FTS5 syntax error near OR Quote query tokens',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
      }),
      makeLanceRow({
        id: 'rec-disc',
        type: 'discovery',
        contentObj: {
          what: 'LanceDB 4096 vectors slice to 1024 MRL',
          where: 'scripts/import-lancedb-to-sqlite.ts',
          evidence: 'Unit-normalized Float32Array BLOBs',
          confidence: 'verified',
        },
        exactText: 'LanceDB 4096 vectors slice to 1024 MRL',
        searchText: 'LanceDB 4096 vectors slice to 1024 MRL',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
      }),
      makeLanceRow({
        id: 'rec-proc',
        type: 'procedure',
        contentObj: {
          name: 'Migrate LanceDB corpus to SQLite',
          steps: ['Run dry-run', 'Verify counts', 'Run real import'],
          context: { project: '/home/luthriel/Programming/claude-memory' },
        },
        exactText: 'Migrate LanceDB corpus to SQLite',
        searchText: 'Migrate LanceDB corpus to SQLite Run dry-run',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
      }),
      makeLanceRow({
        id: 'rec-warn',
        type: 'warning',
        contentObj: {
          avoid: 'Running live VPS migration in tests',
          useInstead: 'Ephemeral tmpdir fixtures',
          reason: 'Protects production data',
          severity: 'critical',
        },
        exactText: 'Running live VPS migration in tests',
        searchText: 'Running live VPS migration in tests Ephemeral tmpdir fixtures',
        project: '',
        scope: 'global',
      }),
    ])

    const targetDb = dir.dbPath('imported_all5')
    const res = await runImportCli(
      [
        IMPORT_CLI_CONTRACT.flags.source,
        lanceDir,
        IMPORT_CLI_CONTRACT.flags.table,
        'memories',
        IMPORT_CLI_CONTRACT.flags.output,
        targetDb,
      ],
      dir.dir
    )
    expect(res.exitCode).toBe(0)

    const perms = inspectDbFilePermissions(targetDb)
    expect(perms.exists).toBe(true)
    expect(perms.is0600).toBe(true)

    const structure = inspectSqliteStructure(targetDb)
    expect(structure.journalMode).toBe('wal')
    expect(structure.tables).toContain('memories')
    expect(structure.ftsTables).toContain('memories_fts')

    const ftsInfo = inspectFts5Table(targetDb, 'memories_fts')
    expect(ftsInfo.rowCount).toBe(5)

    const db = openMemoryDbReadOnly(targetDb)
    let types: string[] = []
    let ftsHits = 0
    try {
      types = db
        .query<{ type: string }>(`SELECT type FROM memories ORDER BY id`)
        .all()
        .map((r) => r.type)
      ftsHits =
        db
          .query<{ c: number }>(`SELECT COUNT(*) AS c FROM memories_fts WHERE memories_fts MATCH 'MRL'`)
          .get()?.c ?? 0
    } finally {
      db.close()
    }
    expect(types.sort()).toEqual(['command', 'discovery', 'error', 'procedure', 'warning'])
    expect(ftsHits).toBe(1)
  })

  it('T1-F19C-04: slices 4096-dim LanceDB embeddings to 1024-dim MRL prefix and L2-normalizes regardless of tail [1024..4095]', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f19c-t1-04-'))
    const lanceDir = await createLanceFixtureDir(path.join(dir.dir, 'lance-mrl'), 'memories', [
      makeLanceRow({
        id: 'mrl-tail-a',
        type: 'discovery',
        contentObj: { what: 'Tail 777 vector', where: 'a.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Tail 777 vector',
        searchText: 'Tail 777 vector',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
        embedding: makeBasisVector4096([3, 4], 777),
      }),
      makeLanceRow({
        id: 'mrl-tail-b',
        type: 'discovery',
        contentObj: { what: 'Tail 999 vector', where: 'b.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Tail 999 vector',
        searchText: 'Tail 999 vector',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
        embedding: makeBasisVector4096([3, 4], 999),
      }),
    ])

    const targetDb = dir.dbPath('mrl_import')
    const res = await runImportCli(
      [
        IMPORT_CLI_CONTRACT.flags.source,
        lanceDir,
        IMPORT_CLI_CONTRACT.flags.table,
        'memories',
        IMPORT_CLI_CONTRACT.flags.output,
        targetDb,
      ],
      dir.dir
    )
    expect(res.exitCode).toBe(0)

    const db = openMemoryDbReadOnly(targetDb)
    let blobs: Array<{ id: string; embedding: Uint8Array }> = []
    try {
      blobs = db
        .query<{ id: string; embedding: Uint8Array }>(`SELECT id, embedding FROM memories ORDER BY id`)
        .all()
    } finally {
      db.close()
    }
    expect(blobs.length).toBe(2)

    const first = inspectEmbeddingBlob(blobs[0]!.embedding, 1024)
    const second = inspectEmbeddingBlob(blobs[1]!.embedding, 1024)
    expect(first.byteLength).toBe(4096)
    expect(first.isUnitNormalized).toBe(true)
    expect(Math.abs(first.values[0]! - 0.6)).toBeLessThan(1e-5)
    expect(Math.abs(first.values[1]! - 0.8)).toBeLessThan(1e-5)
    expect(Buffer.from(blobs[0]!.embedding).equals(Buffer.from(blobs[1]!.embedding))).toBe(true)
    expect(second.dim).toBe(1024)
  })

  it('T1-F19C-05: normalizes cross-machine repo paths to portable project IDs and catch-all dirs to environment scope', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f19c-t1-05-'))
    const lanceDir = await createLanceFixtureDir(path.join(dir.dir, 'lance-paths'), 'memories', [
      makeLanceRow({
        id: 'path-linux',
        type: 'discovery',
        contentObj: { what: 'Linux path', where: 'a.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Linux path',
        searchText: 'Linux path',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
      }),
      makeLanceRow({
        id: 'path-mac',
        type: 'discovery',
        contentObj: { what: 'Mac path', where: 'b.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Mac path',
        searchText: 'Mac path',
        project: '/Users/tom/Code/claude-memory',
        scope: 'project',
      }),
      makeLanceRow({
        id: 'path-home',
        type: 'discovery',
        contentObj: { what: 'Home catch-all', where: 'c.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Home catch-all',
        searchText: 'Home catch-all',
        project: '/home/luthriel',
        scope: 'project',
      }),
      makeLanceRow({
        id: 'path-tmp',
        type: 'discovery',
        contentObj: { what: 'Tmp catch-all', where: 'd.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Tmp catch-all',
        searchText: 'Tmp catch-all',
        project: '/tmp/scratch',
        scope: 'project',
      }),
      makeLanceRow({
        id: 'path-downloads',
        type: 'discovery',
        contentObj: { what: 'Downloads catch-all', where: 'e.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Downloads catch-all',
        searchText: 'Downloads catch-all',
        project: '/home/luthriel/Downloads',
        scope: 'project',
      }),
      makeLanceRow({
        id: 'path-global',
        type: 'warning',
        contentObj: { avoid: 'x', useInstead: 'y', reason: 'z', severity: 'caution' },
        exactText: 'Global warning',
        searchText: 'Global warning',
        project: '',
        scope: 'global',
      }),
    ])

    const targetDb = dir.dbPath('portable_paths')
    const res = await runImportCli(
      [
        IMPORT_CLI_CONTRACT.flags.source,
        lanceDir,
        IMPORT_CLI_CONTRACT.flags.table,
        'memories',
        IMPORT_CLI_CONTRACT.flags.output,
        targetDb,
      ],
      dir.dir
    )
    expect(res.exitCode).toBe(0)

    const db = openMemoryDbReadOnly(targetDb)
    let rows: Array<{ id: string; project: string; scope: string }> = []
    try {
      rows = db.query<{ id: string; project: string; scope: string }>(`SELECT id, project, scope FROM memories`).all()
    } finally {
      db.close()
    }

    const byId = new Map(rows.map((r) => [r.id, r]))
    expect(byId.get('path-linux')?.project).not.toContain('/home/luthriel')
    expect(byId.get('path-linux')?.project).toContain('claude-memory')
    expect(byId.get('path-mac')?.project).not.toContain('/Users/tom')
    expect(byId.get('path-mac')?.project).toContain('claude-memory')
    expect(byId.get('path-linux')?.project).toBe(byId.get('path-mac')?.project)

    for (const catchAllId of ['path-home', 'path-tmp', 'path-downloads']) {
      expect(byId.get(catchAllId)?.scope).toBe('environment')
      expect(byId.get(catchAllId)?.project).toBe('')
    }
    expect(byId.get('path-global')?.scope).toBe('global')
  })

  it('T1-F19C-06: merges silwen, ivory, and p4-vm LanceDB sources and deduplicates overlapping IDs and content', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f19c-t1-06-'))
    const silwenDir = await createLanceFixtureDir(path.join(dir.dir, 'silwen'), 'memories', [
      makeLanceRow({
        id: 'shared-id-1',
        type: 'discovery',
        contentObj: { what: 'Shared ID record', where: 'a.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Shared ID record',
        searchText: 'Shared ID record',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
        timestamp: 1_760_000_000_000,
      }),
      makeLanceRow({
        id: 'silwen-unique',
        type: 'discovery',
        contentObj: { what: 'Silwen unique memory', where: 's.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Silwen unique memory',
        searchText: 'Silwen unique memory',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
      }),
    ])
    const ivoryDir = await createLanceFixtureDir(path.join(dir.dir, 'ivory'), 'memories', [
      makeLanceRow({
        id: 'shared-id-1',
        type: 'discovery',
        contentObj: { what: 'Shared ID record', where: 'a.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Shared ID record',
        searchText: 'Shared ID record',
        project: '/Users/tom/Code/claude-memory',
        scope: 'project',
        timestamp: 1_760_000_010_000,
      }),
      makeLanceRow({
        id: 'ivory-unique',
        type: 'command',
        contentObj: {
          command: 'pnpm build',
          exitCode: 0,
          outcome: 'success',
          context: { project: '/Users/tom/Code/claude-memory', cwd: '/Users/tom/Code/claude-memory', intent: 'build' },
        },
        exactText: 'pnpm build',
        searchText: 'pnpm build',
        project: '/Users/tom/Code/claude-memory',
        scope: 'project',
      }),
    ])
    const p4Dir = await createLanceFixtureDir(path.join(dir.dir, 'p4-vm'), 'memories', [
      makeLanceRow({
        id: 'different-id-same-content',
        type: 'discovery',
        contentObj: { what: 'Silwen unique memory', where: 's.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Silwen unique memory',
        searchText: 'Silwen unique memory',
        project: '/home/dev/Programming/claude-memory',
        scope: 'project',
      }),
    ])

    const targetDb = dir.dbPath('merged_hosts')
    const res = await runImportCli(
      [
        IMPORT_CLI_CONTRACT.flags.source,
        silwenDir,
        IMPORT_CLI_CONTRACT.flags.source,
        ivoryDir,
        IMPORT_CLI_CONTRACT.flags.source,
        p4Dir,
        IMPORT_CLI_CONTRACT.flags.table,
        'memories',
        IMPORT_CLI_CONTRACT.flags.output,
        targetDb,
      ],
      dir.dir
    )
    expect(res.exitCode).toBe(0)

    const db = openMemoryDbReadOnly(targetDb)
    let ids: string[] = []
    try {
      ids = db
        .query<{ id: string }>(`SELECT id FROM memories`)
        .all()
        .map((r) => r.id)
    } finally {
      db.close()
    }
    // Exactly 3 distinct memories: shared-id-1 + ivory-unique + 1 surviving copy of the content-duplicate pair
    expect(ids.length).toBe(3)
    expect(ids).toContain('shared-id-1')
    expect(ids).toContain('ivory-unique')
    expect(ids.includes('silwen-unique') || ids.includes('different-id-same-content')).toBe(true)
    expect(ids.includes('silwen-unique') && ids.includes('different-id-same-content')).toBe(false)
  })

  it('T2-F19C-01: re-importing the same sources into an existing SQLite DB is idempotent', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f19c-t2-01-'))
    const lanceDir = await createLanceFixtureDir(path.join(dir.dir, 'lance-idemp'), 'memories', [
      makeLanceRow({
        id: 'idemp-1',
        type: 'discovery',
        contentObj: { what: 'Idempotent row one', where: 'a.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Idempotent row one',
        searchText: 'Idempotent row one',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
      }),
    ])

    const targetDb = dir.dbPath('idemp_ns')
    const args = [
      IMPORT_CLI_CONTRACT.flags.source,
      lanceDir,
      IMPORT_CLI_CONTRACT.flags.table,
      'memories',
      IMPORT_CLI_CONTRACT.flags.output,
      targetDb,
    ]

    const first = await runImportCli(args, dir.dir)
    expect(first.exitCode).toBe(0)

    const second = await runImportCli(args, dir.dir)
    expect(second.exitCode).toBe(0)

    const db = openMemoryDbReadOnly(targetDb)
    let count = 0
    try {
      count = db.query<{ c: number }>(`SELECT COUNT(*) AS c FROM memories`).get()?.c ?? 0
    } finally {
      db.close()
    }
    expect(count).toBe(1)
  })

  it('T2-F19C-02: preserves deprecated metadata, relations, entities, volatility, ttlDays, and provenance fields', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f19c-t2-02-'))
    const lanceDir = await createLanceFixtureDir(path.join(dir.dir, 'lance-meta'), 'memories', [
      makeLanceRow({
        id: 'meta-dep-1',
        type: 'discovery',
        contentObj: {
          what: 'Legacy deprecated discovery',
          where: 'src/old.ts',
          evidence: 'Replaced by SQLite sidecar',
          confidence: 'verified',
          entities: ['bun:sqlite', 'memories_fts'],
          relations: [
            {
              targetId: 'other-1',
              kind: 'supersedes',
              weight: 0.9,
              createdAt: '2026-10-01T00:00:00Z',
              lastReinforcedAt: '2026-10-02T00:00:00Z',
              reinforcementCount: 1,
            },
          ],
          volatility: 'evolving',
          ttlDays: 30,
        },
        exactText: 'Legacy deprecated discovery',
        searchText: 'Legacy deprecated discovery',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
        deprecated: true,
        deprecatedAt: 1_760_000_050_000,
        deprecatedReason: 'Replaced by SQLite implementation',
        supersedingRecordId: 'rec-new-99',
        sourceSessionId: 'sess-origin-77',
        sourceExcerpt: 'Original conversation excerpt',
      }),
    ])

    const targetDb = dir.dbPath('meta_ns')
    const res = await runImportCli(
      [
        IMPORT_CLI_CONTRACT.flags.source,
        lanceDir,
        IMPORT_CLI_CONTRACT.flags.table,
        'memories',
        IMPORT_CLI_CONTRACT.flags.output,
        targetDb,
      ],
      dir.dir
    )
    expect(res.exitCode).toBe(0)

    const db = openMemoryDbReadOnly(targetDb)
    let row: Record<string, unknown> | null = null
    try {
      row = db
        .query<Record<string, unknown>>(`SELECT * FROM memories WHERE id = ?`)
        .get('meta-dep-1')
    } finally {
      db.close()
    }

    expect(row).not.toBeNull()
    expect(row!.deprecated).toBe(1)
    expect(row!.deprecated_reason).toBe('Replaced by SQLite implementation')
    expect(row!.superseding_record_id).toBe('rec-new-99')
    expect(row!.source_session_id).toBe('sess-origin-77')
    const serializedRow = JSON.stringify(row)
    expect(serializedRow).toContain('memories_fts')
    expect(serializedRow).toContain('evolving')
  })

  it('T2-F19C-03: skips corrupt zero-norm or NaN embedding rows while importing valid rows cleanly', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f19c-t2-03-'))
    const nanVec = new Array<number>(LOCAL_EMBEDDING_DIM).fill(0)
    nanVec[0] = Number.NaN

    const lanceDir = await createLanceFixtureDir(path.join(dir.dir, 'lance-corrupt'), 'memories', [
      makeLanceRow({
        id: 'valid-row-1',
        type: 'discovery',
        contentObj: { what: 'Valid row', where: 'v.ts', evidence: 'ok', confidence: 'verified' },
        exactText: 'Valid row',
        searchText: 'Valid row',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
        embedding: makeBasisVector4096([1, 0], 0),
      }),
      makeLanceRow({
        id: 'corrupt-zero',
        type: 'discovery',
        contentObj: { what: 'Zero norm row', where: 'z.ts', evidence: 'bad', confidence: 'tentative' },
        exactText: 'Zero norm row',
        searchText: 'Zero norm row',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
        embedding: new Array<number>(LOCAL_EMBEDDING_DIM).fill(0),
      }),
      makeLanceRow({
        id: 'corrupt-nan',
        type: 'discovery',
        contentObj: { what: 'NaN row', where: 'n.ts', evidence: 'bad', confidence: 'tentative' },
        exactText: 'NaN row',
        searchText: 'NaN row',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
        embedding: nanVec,
      }),
    ])

    const targetDb = dir.dbPath('corrupt_ns')
    const res = await runImportCli(
      [
        IMPORT_CLI_CONTRACT.flags.source,
        lanceDir,
        IMPORT_CLI_CONTRACT.flags.table,
        'memories',
        IMPORT_CLI_CONTRACT.flags.output,
        targetDb,
      ],
      dir.dir
    )
    expect(res.exitCode).toBe(0)

    const db = openMemoryDbReadOnly(targetDb)
    let rows: Array<{ id: string; embedding: Uint8Array | null }> = []
    try {
      rows = db.query<{ id: string; embedding: Uint8Array | null }>(`SELECT id, embedding FROM memories`).all()
    } finally {
      db.close()
    }

    expect(rows.map((r) => r.id)).toEqual(['valid-row-1'])
    expect(rows[0]!.embedding).not.toBeNull()
    const inspected = inspectEmbeddingBlob(rows[0]!.embedding!, 1024)
    expect(inspected.byteLength).toBe(4096)
    expect(inspected.isUnitNormalized).toBe(true)
  })

  it('T2-F19C-04: fails fast with non-zero exit code on missing source, missing table, or traversal output path', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f19c-t2-04-'))
    expect(fs.existsSync(IMPORT_CLI_CONTRACT.scriptPath)).toBe(true)

    const validLanceDir = await createLanceFixtureDir(path.join(dir.dir, 'lance-valid-neg'), 'memories', [
      makeLanceRow({
        id: 'neg-row-1',
        type: 'discovery',
        contentObj: {
          what: 'Valid fixture for negative CLI validation',
          where: 'a.ts',
          evidence: 'ok',
          confidence: 'verified',
        },
        exactText: 'Valid fixture for negative CLI validation',
        searchText: 'Valid fixture for negative CLI validation',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
      }),
    ])

    // (a) Nonexistent --source directory
    const missingSrcOut = dir.dbPath('never_created_missing_src')
    const missingSrcRes = await runImportCli(
      [
        IMPORT_CLI_CONTRACT.flags.source,
        path.join(dir.dir, 'does-not-exist'),
        IMPORT_CLI_CONTRACT.flags.table,
        'memories',
        IMPORT_CLI_CONTRACT.flags.output,
        missingSrcOut,
      ],
      dir.dir
    )
    expect(missingSrcRes.exitCode).not.toBe(0)
    expect(missingSrcRes.stderr.trim().length).toBeGreaterThan(0)
    expect(fs.existsSync(missingSrcOut)).toBe(false)

    // (b) Valid --source + nonexistent --table
    const missingTblOut = dir.dbPath('never_created_missing_tbl')
    const missingTblRes = await runImportCli(
      [
        IMPORT_CLI_CONTRACT.flags.source,
        validLanceDir,
        IMPORT_CLI_CONTRACT.flags.table,
        'missing_tbl',
        IMPORT_CLI_CONTRACT.flags.output,
        missingTblOut,
      ],
      dir.dir
    )
    expect(missingTblRes.exitCode).not.toBe(0)
    expect(missingTblRes.stderr.trim().length).toBeGreaterThan(0)
    expect(fs.existsSync(missingTblOut)).toBe(false)

    // (c) Valid --source + --table memories + literal '..' traversal in --output (no path.join normalization)
    const traversalOutput = `${dir.dir}/../escape-import.db`
    expect(traversalOutput).toContain('..')
    const traversalRes = await runImportCli(
      [
        IMPORT_CLI_CONTRACT.flags.source,
        validLanceDir,
        IMPORT_CLI_CONTRACT.flags.table,
        'memories',
        IMPORT_CLI_CONTRACT.flags.output,
        traversalOutput,
      ],
      dir.dir
    )
    expect(traversalRes.exitCode).not.toBe(0)
    expect(traversalRes.stderr.trim().length).toBeGreaterThan(0)
    expect(fs.existsSync(path.join(path.dirname(dir.dir), 'escape-import.db'))).toBe(false)
    expect(fs.readdirSync(dir.dir).filter((f) => f.endsWith('.db'))).toEqual([])
  })

  it('T2-F19C-05: handles empty LanceDB table (0 rows) cleanly producing a valid 0o600 WAL SQLite DB', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f19c-t2-05-'))
    const lanceDir = await createLanceFixtureDir(path.join(dir.dir, 'lance-empty'), 'memories', [])
    const targetDb = dir.dbPath('empty_import')

    const res = await runImportCli(
      [
        IMPORT_CLI_CONTRACT.flags.source,
        lanceDir,
        IMPORT_CLI_CONTRACT.flags.table,
        'memories',
        IMPORT_CLI_CONTRACT.flags.output,
        targetDb,
      ],
      dir.dir
    )
    expect(res.exitCode).toBe(0)
    expect(inspectDbFilePermissions(targetDb).is0600).toBe(true)
    expect(inspectSqliteStructure(targetDb).journalMode).toBe('wal')
    expect(inspectFts5Table(targetDb, 'memories_fts').rowCount).toBe(0)
  })

  it('T2-F19C-06: spawns live proxy-server sidecar over CLI-imported SQLite DB and serves stats, records, MCP search, and /prepare', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-f19c-t2-06-'))
    const queryUnitVec = makeUnitVector4096(9001)
    const lanceDir = await createLanceFixtureDir(path.join(dir.dir, 'lance-live'), 'memories', [
      makeLanceRow({
        id: 'imported-live-1',
        type: 'discovery',
        contentObj: {
          what: 'Imported LanceDB discovery quantum_bridge_42',
          where: 'packages/proxy-server/src/vector-index.ts',
          evidence: 'Imported 1024-dim MRL Float32 vector works immediately in sidecar',
          confidence: 'verified',
        },
        exactText: 'Imported LanceDB discovery quantum_bridge_42',
        searchText: 'Imported LanceDB discovery quantum_bridge_42 vector-index',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
        embedding: queryUnitVec,
      }),
    ])

    const targetDb = dir.dbPath('live_ns')
    const cliRes = await runImportCli(
      [
        IMPORT_CLI_CONTRACT.flags.source,
        lanceDir,
        IMPORT_CLI_CONTRACT.flags.table,
        'memories',
        IMPORT_CLI_CONTRACT.flags.output,
        targetDb,
      ],
      dir.dir
    )
    expect(cliRes.exitCode).toBe(0)

    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        dimensions: 1024,
        vectorGenerator: () => queryUnitVec.slice(0, 1024),
      })
    )
    const anthropic = trackAnthropic(
      startMockAnthropicProxyServer({
        handler: makeOpaqueSeedToolHandler([{ id: 'imported-live-1' }]),
      })
    )

    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-live-import',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-' + '9'.repeat(48),
      })
    )

    const headers = sidecarMeHeaders({ namespace: 'live_ns' })
    const stats = await sidecar.requestJson<Record<string, unknown>>('/v1/memory/me/stats', {
      method: 'GET',
      headers,
    })
    expect(stats.status).toBe(200)
    expect(Number(stats.data.total ?? stats.data.active ?? 0)).toBe(1)

    const recs = await sidecar.requestJson<{ records: Array<{ id: string }> }>(
      '/v1/memory/me/records?limit=10',
      { method: 'GET', headers }
    )
    expect(recs.status).toBe(200)
    expect(recs.data.records.some((r) => r.id === 'imported-live-1')).toBe(true)

    const mcpSearch = await mcpCall(sidecar, {
      namespace: 'live_ns',
      name: 'search_memories',
      arguments: { query: 'quantum_bridge_42' },
    })
    expect(mcpSearch.status).toBe(200)
    expect(JSON.stringify(mcpSearch.payload)).toContain('imported-live-1')

    const prepPayload = buildAnthropicMessagesPayload({
      cwd: '/home/luthriel/Programming/claude-memory',
      prompt: 'Explain quantum_bridge_42 imported memory recall',
    })
    const prep = await sidecar.prepareRaw({
      namespace: 'live_ns',
      provider: 'anthropic',
      path: '/v1/messages',
      headers: prepPayload.headers,
      sessionId: prepPayload.sessionId,
      userId: 101,
      rawBody: prepPayload.rawBody,
    })
    expect(prep.status).toBe(200)
    expect(prep.modified).toBe(true)
    expect(prep.injectedIds).toContain('imported-live-1')
  })
})
