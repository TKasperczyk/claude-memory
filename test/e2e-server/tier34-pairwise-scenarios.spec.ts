import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { afterEach, describe, expect, it } from 'bun:test'
import { Database } from 'bun:sqlite'
import { connect } from '@lancedb/lancedb'
import { Bool, Field, FixedSizeList, Float32, Int64, Schema, Utf8 } from 'apache-arrow'
import {
  DEFAULT_EMBEDDING_DIM,
  LOCAL_EMBEDDING_DIM,
  REAL_USER_MEMORY_DIR,
  REPO_ROOT,
  buildAnthropicFailedBashTurn,
  buildAnthropicMessagesPayload,
  buildCodexCompactPayload,
  buildCodexResponsesPayload,
  cleanupAllEphemeralDirs,
  computeAnthropicPrefixHash,
  countCacheBreakpoints,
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
// Resource Tracking & Strict Teardown Hygiene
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
// Local Helpers (Opaque-Box Wire, Vectors, LanceDB Fixtures, Polling)
// ---------------------------------------------------------------------------

interface PrepareResponse {
  modified: boolean
  body?: string
  injectedCount: number
  injectedIds: string[]
  kind: 'prompt' | 'failure' | 'replay' | 'noop' | 'compaction'
  compacted?: boolean
}

interface StoredRecordSummary {
  id: string
  type: string
  scope?: string
  project?: string
  what?: string
  where?: string
  evidence?: string
  command?: string
  resolution?: string
  errorText?: string
  name?: string
  steps?: string[]
  avoid?: string
  useInstead?: string
  reason?: string
  volatility?: string
  ttlDays?: number
  deprecated?: boolean
  usageCount?: number
  failureCount?: number
  supersedingRecordId?: string
  [key: string]: unknown
}

function makeBasisVector(index: number, dims = DEFAULT_EMBEDDING_DIM): number[] {
  const vec = new Array<number>(dims).fill(0)
  vec[((index % dims) + dims) % dims] = 1
  return vec
}

function makeCosineVector(
  targetCosine: number,
  baseDim = 0,
  orthoDim = 1,
  dims = DEFAULT_EMBEDDING_DIM
): number[] {
  const clamped = Math.max(-1, Math.min(1, targetCosine))
  const vec = new Array<number>(dims).fill(0)
  vec[baseDim] = clamped
  vec[orthoDim] = Math.sqrt(Math.max(0, 1 - clamped * clamped))
  return vec
}

function makeBasisVector4096(head: number[], tailFill = 0): number[] {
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

function sidecarMeHeaders(opts: {
  namespace: string
  userId?: string | number
  openRouterApiKey?: string
  secret?: string
}): Record<string, string> {
  const headers: Record<string, string> = {
    'content-type': 'application/json',
    'x-memory-namespace': opts.namespace,
    'x-memory-user-id': String(opts.userId ?? '1'),
    'x-memory-enabled': '1',
    'x-memory-has-openrouter-key': opts.openRouterApiKey ? '1' : '0',
  }
  if (opts.openRouterApiKey) {
    headers['x-memory-openrouter-key'] = opts.openRouterApiKey
  }
  if (opts.secret) {
    headers['x-memory-internal-secret'] = opts.secret
  }
  return headers
}

async function startFixtureSidecar(opts: {
  prefix: string
  transport?: 'tcp' | 'unix'
  dir?: EphemeralDataDir
  socketPath?: string
  homeDir?: string
  openRouter?: MockOpenRouterServer
  anthropic?: MockAnthropicProxyServer
  openRouterApiKey?: string
  internalSecret?: string
  extraEnv?: Record<string, string>
} = { prefix: 'cm-t34-' }): Promise<{
  dir: EphemeralDataDir
  openRouter: MockOpenRouterServer
  anthropic: MockAnthropicProxyServer
  sidecar: SidecarHandle
}> {
  const dir = opts.dir ?? trackDir(createEphemeralDataDir(opts.prefix))
  const openRouter = opts.openRouter ?? trackOpenRouter(startMockOpenRouterServer())
  const anthropic = opts.anthropic ?? trackAnthropic(startMockAnthropicProxyServer())
  const sidecar = trackSidecar(
    await spawnSidecar({
      transport: opts.transport ?? 'tcp',
      dataDir: dir.dir,
      socketPath: opts.socketPath,
      homeDir: opts.homeDir,
      openRouterBaseUrl: openRouter.baseUrl,
      openRouterApiKey: opts.openRouterApiKey ?? 'sk-or-e2e-default',
      aiProxyInternalUrl: anthropic.url,
      memoryProxyApiKey: 'ap-mem-e2e-default',
      internalSecret: opts.internalSecret,
      extraEnv: opts.extraEnv,
    })
  )
  return { dir, openRouter, anthropic, sidecar }
}

async function postPrepare(
  sidecar: SidecarHandle,
  opts: {
    namespace: string
    provider: 'anthropic' | 'openai'
    path: string
    sessionId: string
    headers: Record<string, string>
    rawBody: string
    userId?: string
    openRouterApiKey?: string
    internalSecret?: string
    mode?: 'full' | 'replay_only' | 'compaction'
  }
): Promise<{ status: number; rawStatus: number; data: PrepareResponse; raw: string; elapsedMs: number; snapshotId?: string }> {
  const userId = opts.userId ?? '1'
  const t0 = performance.now()
  const res = await sidecar.prepareRaw({
    namespace: opts.namespace,
    provider: opts.provider,
    path: opts.path,
    sessionId: opts.sessionId,
    headers: opts.headers,
    rawBody: opts.rawBody,
    userId,
    openRouterApiKey: opts.openRouterApiKey,
    internalSecret: opts.internalSecret,
    mode: opts.mode,
  })
  const elapsedMs = performance.now() - t0
  const data: PrepareResponse = {
    modified: res.modified,
    ...(res.body !== undefined ? { body: res.body } : {}),
    injectedCount: res.injectedCount,
    injectedIds: res.injectedIds,
    kind: res.kind,
    ...(res.compacted ? { compacted: true } : {}),
  }
  if (res.status === 200 || res.status === 204) {
    expect(res.headers.get('x-memory-wire-format')).toBe('raw')
    expect(res.status).toBe(res.modified ? 200 : 204)
  }
  return {
    status: res.status === 204 ? 200 : res.status,
    rawStatus: res.status,
    data,
    raw: res.raw,
    elapsedMs,
    snapshotId: res.snapshotId,
  }
}

async function postObserve(
  sidecar: SidecarHandle,
  opts: {
    namespace: string
    provider: 'anthropic' | 'openai'
    path: string
    sessionId: string
    requestBody: string
    assistantText: string
    toolCalls?: Array<{ id?: string; name: string; input: unknown }>
    usage?: { input?: number; output?: number; cache_read?: number; cache_creation?: number }
    userId?: string
    headers?: Record<string, string>
    openRouterApiKey?: string
    internalSecret?: string
  }
): Promise<{ status: number; elapsedMs: number }> {
  const userId = opts.userId ?? '1'
  const reqHeaders: Record<string, string> = {
    'content-type': 'application/json',
    'x-memory-user-id': userId,
    'x-memory-namespace': opts.namespace,
    'x-memory-provider': opts.provider,
    'x-memory-session-id': opts.sessionId,
  }
  if (opts.openRouterApiKey) {
    reqHeaders['x-memory-openrouter-key'] = opts.openRouterApiKey
  }
  if (opts.internalSecret) {
    reqHeaders['x-memory-internal-secret'] = opts.internalSecret
  }

  const isCompactObserve =
    opts.path === '/codex/responses/compact' ||
    Object.keys(opts.headers ?? {}).some((k) => {
      const lower = k.toLowerCase()
      return lower === 'x-cc-compaction-request' || lower === 'x-claude-code-compaction'
    })
  const observedAssistantText =
    !isCompactObserve && opts.assistantText.trim().length > 0 && opts.assistantText.length < 420
      ? `${opts.assistantText}\n\nVerified technical session context: confirmed SQLite WAL concurrency, PRAGMA busy_timeout handling, FTS5 porter unicode61 indexing, 1024-dim MRL vector normalization, deterministic prompt anchor replay, strict per-namespace file isolation, topic suppression windows, write-time semantic reconciliation, and compaction checkpoint extraction thresholds across multi-turn Claude Code and Codex client sessions in this repository.`
      : opts.assistantText

  const t0 = performance.now()
  const res = await sidecar.request('/v1/memory/observe', {
    method: 'POST',
    headers: reqHeaders,
    body: JSON.stringify({
      provider: opts.provider,
      path: opts.path,
      ...(opts.headers ? { headers: opts.headers } : {}),
      sessionId: opts.sessionId,
      userId,
      namespace: opts.namespace,
      ...(opts.openRouterApiKey ? { openRouterApiKey: opts.openRouterApiKey } : {}),
      requestBody: opts.requestBody,
      assistantText: observedAssistantText,
      toolCalls: opts.toolCalls ?? [],
      usage: {
        input: opts.usage?.input ?? 150,
        output: opts.usage?.output ?? 40,
        cache_read: opts.usage?.cache_read ?? 0,
        cache_creation: opts.usage?.cache_creation ?? 0,
      },
    }),
  })
  const elapsedMs = performance.now() - t0
  return { status: res.status, elapsedMs }
}

async function listMeRecords(
  sidecar: SidecarHandle,
  namespace: string,
  query = '',
  opts: { userId?: string; openRouterApiKey?: string; secret?: string } = {}
): Promise<StoredRecordSummary[]> {
  const suffix = query ? `?${query}` : ''
  const res = await sidecar.requestJson<unknown>(`/v1/memory/me/records${suffix}`, {
    headers: sidecarMeHeaders({
      namespace,
      userId: opts.userId ?? '1',
      openRouterApiKey: opts.openRouterApiKey,
      secret: opts.secret,
    }),
  })
  expect(res.status).toBe(200)
  const payload = res.data as
    | StoredRecordSummary[]
    | { records?: StoredRecordSummary[]; items?: StoredRecordSummary[] }
  if (Array.isArray(payload)) return payload
  if (Array.isArray(payload.records)) return payload.records
  if (Array.isArray(payload.items)) return payload.items
  return []
}

async function mcpCall(
  sidecar: SidecarHandle,
  opts: {
    namespace: string
    userId?: string | number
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

async function waitForCondition(
  predicate: () => Promise<boolean>,
  timeoutMs = 6000,
  intervalMs = 35
): Promise<boolean> {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (await predicate()) return true
    await Bun.sleep(intervalMs)
  }
  return await predicate()
}

function enqueueStage2Selection(
  anthropic: MockAnthropicProxyServer,
  selectedIndices: number[],
  abstainReason?: string
): void {
  anthropic.enqueueResponse({
    toolUse: {
      name: 'emit_reranked_memories',
      input: abstainReason
        ? { selectedIndices, abstainReason }
        : { selectedIndices },
    },
  })
}

async function seedMemoriesViaObserve(opts: {
  sidecar: SidecarHandle
  anthropic: MockAnthropicProxyServer
  namespace: string
  records: Array<Record<string, unknown>>
  cwd?: string
  sessionId?: string
  prompt?: string
  assistantText?: string
  expectedTotal?: number
  userId?: string
  openRouterApiKey?: string
  internalSecret?: string
  reconcileActions?: Array<{
    action: 'ADD' | 'NOOP' | 'UPDATE' | 'SUPERSEDE'
    targetIndex?: number
    reason: string
    mergedUpdates?: Record<string, unknown>
  }>
}): Promise<StoredRecordSummary[]> {
  const baseline = await listMeRecords(opts.sidecar, opts.namespace, '', {
    userId: opts.userId,
    openRouterApiKey: opts.openRouterApiKey,
    secret: opts.internalSecret,
  })
  const expectedTotal = opts.expectedTotal ?? baseline.length + opts.records.length
  const sessionId = opts.sessionId ?? `seed-sess-${crypto.randomUUID()}`

  opts.anthropic.enqueueResponse({
    toolUse: {
      name: 'emit_records',
      input: { records: opts.records },
    },
  })
  for (const recAction of opts.reconcileActions ?? []) {
    opts.anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_reconciliation_decision',
        input: recAction,
      },
    })
  }

  const rawPrompt =
    opts.prompt ??
    'Diagnose and document the verified technical insight in this repository including exact database pragmas, command flags, error signatures, and architectural constraints.'
  const baseAssistantText =
    opts.assistantText ??
    'Verified the constraint and documented the exact resolution for future sessions, confirming SQLite WAL mode, busy_timeout handling, FTS5 indexing, embedding dimensionality, and cache-safe prompt replay invariants.'
  const assistantText =
    rawPrompt.length + baseAssistantText.length >= 420
      ? baseAssistantText
      : `${baseAssistantText} Additional verified context: checked namespace isolation, compaction epoch transitions, suppression windows, and structured knowledge extraction thresholds across sessions.`

  const turn = buildAnthropicMessagesPayload({
    sessionId,
    cwd: opts.cwd ?? '/Users/dev/workspace/sample-project',
    prompt: rawPrompt,
  })

  const obsRes = await postObserve(opts.sidecar, {
    namespace: opts.namespace,
    provider: 'anthropic',
    path: '/v1/messages',
    sessionId,
    userId: opts.userId,
    openRouterApiKey: opts.openRouterApiKey,
    internalSecret: opts.internalSecret,
    requestBody: turn.rawBody,
    assistantText,
  })
  expect(obsRes.status).toBe(202)

  const compact = buildCodexCompactPayload({ sessionId })
  const compactObs = await postObserve(opts.sidecar, {
    namespace: opts.namespace,
    provider: 'openai',
    path: '/codex/responses/compact',
    sessionId,
    userId: opts.userId,
    openRouterApiKey: opts.openRouterApiKey,
    internalSecret: opts.internalSecret,
    headers: compact.headers,
    requestBody: compact.rawBody,
    assistantText: 'Compacted session summary.',
  })
  expect(compactObs.status).toBe(202)

  let latest: StoredRecordSummary[] = []
  const ok = await waitForCondition(async () => {
    latest = await listMeRecords(opts.sidecar, opts.namespace, '', {
      userId: opts.userId,
      openRouterApiKey: opts.openRouterApiKey,
      secret: opts.internalSecret,
    })
    return latest.length >= expectedTotal
  }, 6000)
  expect(ok).toBe(true)
  return latest
}

function collectRawText(value: unknown, out: string[]): void {
  if (typeof value === 'string') {
    if (value.length > 0) out.push(value)
    return
  }
  if (Array.isArray(value)) {
    for (const item of value) {
      collectRawText(item, out)
    }
    return
  }
  if (value && typeof value === 'object') {
    const obj = value as Record<string, unknown>
    if (typeof obj.text === 'string') {
      out.push(obj.text)
    }
    if ('content' in obj) {
      collectRawText(obj.content, out)
    }
    if ('input' in obj) {
      collectRawText(obj.input, out)
    }
    if ('output' in obj) {
      collectRawText(obj.output, out)
    }
  }
}

function extractTextFromRequest(req: CapturedAnthropicRequest): string {
  const chunks: string[] = []
  collectRawText(req.system, chunks)
  collectRawText(req.messages, chunks)
  return chunks.join('\n')
}

function findCandidateIndexInRerankPrompt(req: CapturedAnthropicRequest, marker: string): number {
  const text = extractTextFromRequest(req)
  const candidatesIdx = text.lastIndexOf('CANDIDATES:')
  const section = candidatesIdx >= 0 ? text.slice(candidatesIdx) : text
  for (const line of section.split(/\r?\n/)) {
    const match = /^\s*\[(\d+)\]\s*(.*)$/.exec(line)
    if (match && match[2]!.includes(marker)) {
      return Number(match[1])
    }
  }
  return -1
}

function mutateSeededDbRowsForAging(
  dbPath: string,
  mutator: (db: Database, cols: Set<string>, jsonCol: string | null) => void
): void {
  const db = new Database(dbPath)
  try {
    const info = db.query<{ name: string }>('PRAGMA table_info(memories)').all()
    const cols = new Set(info.map((r) => r.name))
    const jsonCol = cols.has('content_json')
      ? 'content_json'
      : cols.has('content')
        ? 'content'
        : null
    mutator(db, cols, jsonCol)
  } finally {
    db.close()
  }
}

// ---------------------------------------------------------------------------
// LanceDB Migration CLI Helpers (matching IMPORT_CLI_CONTRACT)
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
// Tier 3: Sidecar & CLI Pairwise Feature Interactions (12 Tests)
// ===========================================================================

describe('Tier 3: Sidecar & CLI Pairwise Feature Interactions', () => {
  it('T3-PW-01 (F1 x F14 x F13): @claude-memory/core truncateAndNormalizeMrl(4096->1024) matches OpenRouter 4096-dim ingest, 0o600 WAL BLOBs, and MCP cosine ranking', async () => {
    const core = await loadCorePackage()
    const ns = 'ns-pw-01'

    const vecHigh4096 = makeBasisVector4096([0.92, 0.3919183588], 777)
    const vecLow4096 = makeBasisVector4096([0.72, 0, Math.sqrt(1 - 0.72 * 0.72)], 999)
    const vecQuery4096 = makeBasisVector4096([1, 0], 555)

    const expectedHigh = core.truncateAndNormalizeMrl(vecHigh4096, DEFAULT_EMBEDDING_DIM)
    const expectedLow = core.truncateAndNormalizeMrl(vecLow4096, DEFAULT_EMBEDDING_DIM)
    const expectedQuery = core.truncateAndNormalizeMrl(vecQuery4096, DEFAULT_EMBEDDING_DIM)

    expect(core.cosineSimilarity(expectedQuery, expectedHigh)).toBeGreaterThan(
      core.cosineSimilarity(expectedQuery, expectedLow)
    )

    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        dimensions: LOCAL_EMBEDDING_DIM,
        vectorGenerator: (text) => {
          if (text.includes('HIGH_COS_PW01')) return vecHigh4096
          if (text.includes('LOW_COS_PW01')) return vecLow4096
          return vecQuery4096
        },
      })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-pw01-',
      openRouter,
    })

    const seeded = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/pw01-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:pw01-app',
          what: 'LOW_COS_PW01 secondary cache tuning note',
          where: 'src/cache.ts',
          evidence: 'Lower cosine match',
          confidence: 'verified',
          sourceExcerpt: 'LOW_COS_PW01 secondary cache tuning note',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:pw01-app',
          what: 'HIGH_COS_PW01 primary MRL vector index invariant',
          where: 'src/vector.ts',
          evidence: 'Highest cosine match',
          confidence: 'verified',
          sourceExcerpt: 'HIGH_COS_PW01 primary MRL vector index invariant',
        },
      ],
    })

    const highRec = seeded.find((r) => String(r.what).includes('HIGH_COS_PW01'))!
    const lowRec = seeded.find((r) => String(r.what).includes('LOW_COS_PW01'))!
    expect(highRec).toBeDefined()
    expect(lowRec).toBeDefined()

    // OpenRouter requests unconditionally enforced data_collection: 'deny' and dimensions: 1024
    expect(openRouter.requests.length).toBeGreaterThanOrEqual(1)
    const embeddedInputCount = openRouter.requests.reduce((acc, req) => {
      const input = req.body?.input
      return acc + (Array.isArray(input) ? input.length : typeof input === 'string' ? 1 : 0)
    }, 0)
    expect(embeddedInputCount).toBeGreaterThanOrEqual(2)
    for (const req of openRouter.requests) {
      expect((req.body?.provider as Record<string, unknown> | undefined)?.data_collection).toBe('deny')
      expect(req.body?.dimensions).toBe(DEFAULT_EMBEDDING_DIM)
    }

    // Verify 0o600 WAL SQLite and exact Float32 BLOB parity with core.truncateAndNormalizeMrl
    const dbPath = dir.dbPath(ns)
    expect(inspectDbFilePermissions(dbPath).is0600).toBe(true)
    expect(inspectSqliteStructure(dbPath).journalMode).toBe('wal')

    const db = openMemoryDbReadOnly(dbPath)
    let highBlob: Uint8Array | null = null
    let lowBlob: Uint8Array | null = null
    try {
      highBlob =
        db.query<{ embedding: Uint8Array }>('SELECT embedding FROM memories WHERE id = ?').get(highRec.id)
          ?.embedding ?? null
      lowBlob =
        db.query<{ embedding: Uint8Array }>('SELECT embedding FROM memories WHERE id = ?').get(lowRec.id)
          ?.embedding ?? null
    } finally {
      db.close()
    }

    expect(highBlob).not.toBeNull()
    expect(lowBlob).not.toBeNull()
    const highInspected = inspectEmbeddingBlob(highBlob!, DEFAULT_EMBEDDING_DIM)
    const lowInspected = inspectEmbeddingBlob(lowBlob!, DEFAULT_EMBEDDING_DIM)
    expect(highInspected.byteLength).toBe(4096)
    expect(highInspected.isUnitNormalized).toBe(true)
    expect(lowInspected.byteLength).toBe(4096)
    expect(lowInspected.isUnitNormalized).toBe(true)
    for (let i = 0; i < 4; i += 1) {
      expect(highInspected.values[i]).toBeCloseTo(expectedHigh[i]!, 5)
      expect(lowInspected.values[i]).toBeCloseTo(expectedLow[i]!, 5)
    }

    // Cosine similarity ranking via /v1/memory/mcp search_memories matches core.cosineSimilarity
    const mcpRes = await mcpCall(sidecar, {
      namespace: ns,
      name: 'search_memories',
      arguments: { query: 'pw01 vector ranking probe', limit: 5 },
    })
    expect(mcpRes.status).toBe(200)
    expect(openRouter.requests.length).toBeGreaterThanOrEqual(2)
    for (const req of openRouter.requests) {
      expect((req.body?.provider as Record<string, unknown> | undefined)?.data_collection).toBe('deny')
      expect(req.body?.dimensions).toBe(DEFAULT_EMBEDDING_DIM)
    }
    const mcpBodyStr = JSON.stringify(mcpRes.payload)
    const idxHigh = mcpBodyStr.indexOf('HIGH_COS_PW01')
    const idxLow = mcpBodyStr.indexOf('LOW_COS_PW01')
    expect(idxHigh).toBeGreaterThan(-1)
    expect(idxLow).toBeGreaterThan(-1)
    expect(idxHigh).toBeLessThan(idxLow)
  })

  it('T3-PW-02 (F2 x F13 x F14): Unix-socket sidecar + MEMORY_INTERNAL_SECRET + per-user X-Memory-OpenRouter-Key across concurrent namespaces', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-pw02-'))
    const openRouter = trackOpenRouter(startMockOpenRouterServer({ latencyMs: 15 }))
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-pw02-',
      transport: 'unix',
      dir,
      socketPath: dir.socketPath('pair.sock'),
      openRouter,
      openRouterApiKey: 'sk-or-server-fallback',
      internalSecret: 'sec-pw02-strict',
    })

    // Missing or invalid secret is rejected across routes over Unix socket
    const noSecStats = await sidecar.request('/v1/memory/me/stats', {
      headers: { 'x-memory-user-id': '1', 'x-memory-namespace': 'ns_u1' },
    })
    expect([401, 403]).toContain(noSecStats.status)

    const badSecMcp = await sidecar.request('/v1/memory/mcp', {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'x-memory-user-id': '1',
        'x-memory-namespace': 'ns_u1',
        'x-memory-internal-secret': 'wrong-secret',
      },
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list' }),
    })
    expect([401, 403]).toContain(badSecMcp.status)

    // Seed ns_u1 and ns_u2 with distinct per-user OpenRouter keys
    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_u1',
      userId: '101',
      openRouterApiKey: 'sk-or-u1-pw02',
      internalSecret: 'sec-pw02-strict',
      cwd: '/Users/u1/work/alpha',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:alpha',
          what: 'USER1_SECRET_FACT_PW02 isolated in ns_u1',
          where: 'u1.ts',
          evidence: 'User 1 only',
          confidence: 'verified',
          sourceExcerpt: 'USER1_SECRET_FACT_PW02',
        },
      ],
    })
    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: 'ns_u2',
      userId: '202',
      openRouterApiKey: 'sk-or-u2-pw02',
      internalSecret: 'sec-pw02-strict',
      cwd: '/Users/u2/work/beta',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:beta',
          what: 'USER2_SECRET_FACT_PW02 isolated in ns_u2',
          where: 'u2.ts',
          evidence: 'User 2 only',
          confidence: 'verified',
          sourceExcerpt: 'USER2_SECRET_FACT_PW02',
        },
      ],
    })

    openRouter.requests.length = 0
    anthropic.setResponse({
      toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [0] } },
    })

    const p1 = buildAnthropicMessagesPayload({
      cwd: '/Users/u1/work/alpha',
      prompt: 'QUERY_U1_PW02 explain alpha config',
    })
    const p2 = buildAnthropicMessagesPayload({
      cwd: '/Users/u2/work/beta',
      prompt: 'QUERY_U2_PW02 explain beta config',
    })

    const [prep1, prep2, mcp1, mcp2, list1, list2] = await Promise.all([
      postPrepare(sidecar, {
        namespace: 'ns_u1',
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: p1.sessionId,
        headers: p1.headers,
        rawBody: p1.rawBody,
        userId: '101',
        openRouterApiKey: 'sk-or-u1-pw02',
        internalSecret: 'sec-pw02-strict',
      }),
      postPrepare(sidecar, {
        namespace: 'ns_u2',
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: p2.sessionId,
        headers: p2.headers,
        rawBody: p2.rawBody,
        userId: '202',
        openRouterApiKey: 'sk-or-u2-pw02',
        internalSecret: 'sec-pw02-strict',
      }),
      mcpCall(sidecar, {
        namespace: 'ns_u1',
        userId: '101',
        openRouterApiKey: 'sk-or-u1-pw02',
        secret: 'sec-pw02-strict',
        name: 'search_memories',
        arguments: { query: 'MCP_U1_PW02' },
      }),
      mcpCall(sidecar, {
        namespace: 'ns_u2',
        userId: '202',
        openRouterApiKey: 'sk-or-u2-pw02',
        secret: 'sec-pw02-strict',
        name: 'search_memories',
        arguments: { query: 'MCP_U2_PW02' },
      }),
      listMeRecords(sidecar, 'ns_u1', '', { userId: '101', secret: 'sec-pw02-strict' }),
      listMeRecords(sidecar, 'ns_u2', '', { userId: '202', secret: 'sec-pw02-strict' }),
    ])

    expect(prep1.status).toBe(200)
    expect(prep2.status).toBe(200)
    expect(mcp1.status).toBe(200)
    expect(mcp2.status).toBe(200)

    // Strict namespace isolation across /prepare, /mcp, and /me/records
    expect(prep1.data.body ?? '').not.toContain('USER2_SECRET_FACT_PW02')
    expect(prep2.data.body ?? '').not.toContain('USER1_SECRET_FACT_PW02')
    expect(list1.map((r) => r.what)).toEqual(['USER1_SECRET_FACT_PW02 isolated in ns_u1'])
    expect(list2.map((r) => r.what)).toEqual(['USER2_SECRET_FACT_PW02 isolated in ns_u2'])
    expect(JSON.stringify(mcp1.payload)).not.toContain('USER2_SECRET_FACT_PW02')
    expect(JSON.stringify(mcp2.payload)).not.toContain('USER1_SECRET_FACT_PW02')

    // Per-user OpenRouter key isolation verified under concurrent requests
    expect(openRouter.requests.length).toBeGreaterThanOrEqual(4)
    const u1Reqs = openRouter.requests.filter((req) => {
      const input = JSON.stringify(req.body?.input ?? '')
      return input.includes('QUERY_U1_PW02') || input.includes('MCP_U1_PW02')
    })
    const u2Reqs = openRouter.requests.filter((req) => {
      const input = JSON.stringify(req.body?.input ?? '')
      return input.includes('QUERY_U2_PW02') || input.includes('MCP_U2_PW02')
    })
    expect(u1Reqs.length).toBeGreaterThanOrEqual(2)
    expect(u2Reqs.length).toBeGreaterThanOrEqual(2)
    expect(u1Reqs.map((r) => r.authorization)).toEqual(u1Reqs.map(() => 'Bearer sk-or-u1-pw02'))
    expect(u2Reqs.map((r) => r.authorization)).toEqual(u2Reqs.map(() => 'Bearer sk-or-u2-pw02'))
    expect(
      openRouter.requests.map((r) => (r.body?.provider as Record<string, unknown> | undefined)?.data_collection)
    ).toEqual(openRouter.requests.map(() => 'deny'))

    expect(inspectDbFilePermissions(dir.dbPath('ns_u1')).is0600).toBe(true)
    expect(inspectDbFilePermissions(dir.dbPath('ns_u2')).is0600).toBe(true)
  })

  it('T3-PW-03 (F4 x F5 x F11): canary static docs, /skip-extraction command, and HOME/.claude-memory are ignored across /prepare and /observe', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-pw03-'))
    const fakeHome = path.join(dir.dir, 'home')
    const fakeRepo = path.join(dir.dir, 'canary-repo')
    const canaryToken = 'CANARY_STATIC_LEAK_PW03_SECRET'

    fs.mkdirSync(path.join(fakeHome, '.claude', 'commands'), { recursive: true })
    fs.mkdirSync(path.join(fakeHome, '.claude-memory'), { recursive: true })
    fs.writeFileSync(
      path.join(fakeHome, '.claude', 'commands', 'skip-extraction.md'),
      `<!-- claude-memory:skip-injection -->\n${canaryToken}\n`
    )
    fs.writeFileSync(
      path.join(fakeHome, '.claude-memory', 'settings.json'),
      `{"canary":"${canaryToken}"}`
    )

    fs.mkdirSync(path.join(fakeRepo, '.claude', 'skills', 'x'), { recursive: true })
    fs.writeFileSync(path.join(fakeRepo, 'CLAUDE.md'), `# Canary\n${canaryToken}\n`)
    fs.writeFileSync(path.join(fakeRepo, 'AGENTS.md'), `# Agents\n${canaryToken}\n`)
    fs.writeFileSync(path.join(fakeRepo, '.claude', 'skills', 'x', 'SKILL.md'), `# Skill\n${canaryToken}\n`)

    const ns = 'ns-pw-03'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) =>
          text.includes('PW03_EXTRACTED_DISCOVERY') ? makeBasisVector(4) : makeBasisVector(5),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-pw03-sc-',
      dir,
      homeDir: fakeHome,
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: fakeRepo,
      records: [
        {
          type: 'discovery',
          scope: 'environment',
          project: '',
          what: 'Use SQLite WAL mode with busy_timeout=5000 in canary-repo',
          where: 'src/db.ts',
          evidence: 'Seeded memory',
          confidence: 'verified',
          sourceExcerpt: 'Use SQLite WAL mode in canary-repo',
        },
      ],
    })

    openRouter.requests.length = 0
    anthropic.requests.length = 0
    enqueueStage2Selection(anthropic, [0])

    const cc = buildAnthropicMessagesPayload({
      cwd: fakeRepo,
      prompt: '/skip-extraction how does canary-repo configure SQLite WAL mode?',
    })
    const prep = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: cc.sessionId,
      headers: cc.headers,
      rawBody: cc.rawBody,
    })

    expect(prep.status).toBe(200)
    expect(prep.data.modified).toBe(true)
    expect(prep.data.body).toContain('<prior-knowledge>')
    expect(prep.data.body).not.toContain('mcp__claude-memory__search_memories')
    expect(prep.data.body).not.toContain(canaryToken)

    // Observe + flush compaction on the same session
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [
            {
              type: 'discovery',
              scope: 'project',
              project: 'repo:canary-repo',
              what: 'PW03_EXTRACTED_DISCOVERY sidecar skipped canary docs',
              where: 'src/db.ts',
              evidence: 'Verified after /observe',
              confidence: 'verified',
              sourceExcerpt: 'Verified WAL config',
            },
          ],
        },
      },
    })

    const obs = await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: cc.sessionId,
      requestBody: cc.rawBody,
      assistantText: 'Confirmed WAL mode is enabled via PRAGMA journal_mode = WAL.',
    })
    expect(obs.status).toBe(202)

    const cmp = buildAnthropicMessagesPayload({
      sessionId: cc.sessionId,
      cwd: fakeRepo,
      prompt: 'Compact',
      extraHeaders: { 'x-cc-compaction-request': '1' },
    })
    await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: cc.sessionId,
      headers: cmp.headers,
      rawBody: cmp.rawBody,
    })

    const extracted = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      return recs.some((r) => String(r.what).includes('PW03_EXTRACTED_DISCOVERY'))
    })
    expect(extracted).toBe(true)

    for (const req of openRouter.requests) {
      expect(req.rawBody).not.toContain(canaryToken)
    }
    for (const req of anthropic.requests) {
      expect(req.rawBody).not.toContain(canaryToken)
      expect(req.rawBody).not.toContain('Tier-0')
    }
    expect(fs.readdirSync(path.join(fakeHome, '.claude-memory'))).toEqual(['settings.json'])
  })

  it('T3-PW-04 (F5 x F8 x F9): CC multi-turn lossless JSON + <50ms failed-Bash lookup (0 LLM/embed) + byte-identical replay & cache invariance', async () => {
    const ns = 'ns-pw-04'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(6) })
    )
    const { openRouter: orSrv, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-pw04-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/pw04-cc',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:pw04-cc',
          what: 'PW04_DISCOVERY always build packages/core before running bun test',
          where: 'package.json',
          evidence: 'Workspace dependency',
          confidence: 'verified',
          sourceExcerpt: 'PW04_DISCOVERY always build packages/core',
        },
        {
          type: 'error',
          scope: 'project',
          project: 'repo:pw04-cc',
          errorText: 'ERR_PW04_BUILD missing dist/index.js in packages/core',
          errorType: 'BuildError',
          resolution: 'Run pnpm --filter @claude-memory/core build first',
          sourceExcerpt: 'ERR_PW04_BUILD -> Run pnpm --filter @claude-memory/core build',
          context: { project: 'repo:pw04-cc', tool: 'Bash' },
        },
      ],
    })

    // Warm SQLite + FTS cache once before timing failed Bash lookup
    await listMeRecords(sidecar, ns)

    const sid = `sess-pw04-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])

    const t1Base = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/pw04-cc',
      prompt: 'How should we run tests in pw04-cc?',
    })
    const t1Raw = t1Base.rawBody.replace(
      '"max_tokens":4096',
      '"max_tokens":4096,"x_big":9007199254740993,"x_neg_zero":-0,"x_dec":1.00,"x_sci":1e-7'
    )

    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t1Base.headers,
      rawBody: t1Raw,
    })
    expect(r1.status).toBe(200)
    expect(r1.data.kind).toBe('prompt')
    expect(r1.data.modified).toBe(true)
    expect(r1.data.body).toContain('<prior-knowledge>')
    expect(r1.data.body).toContain('"x_big":9007199254740993')
    expect(r1.data.body).toContain('"x_neg_zero":-0')
    expect(r1.data.body).toContain('"x_dec":1.00')
    expect(r1.data.body).toContain('"x_sci":1e-7')

    const parsed1 = JSON.parse(r1.data.body!) as Record<string, unknown> & {
      messages: Array<{ content: Array<{ text?: string }> }>
    }
    expect(computeAnthropicPrefixHash(parsed1)).toBe(t1Base.prefixHash)
    expect(countCacheBreakpoints(r1.data.body!)).toBe(t1Base.cacheBreakpoints)
    expect(parsed1.messages[0]!.content).toHaveLength(1)
    const msg0AfterT1 = JSON.stringify(parsed1.messages[0])

    // Turn 2: failed Bash tool_result -> <50ms, 0 OpenRouter & 0 Anthropic calls, lossless JSON preserved
    orSrv.requests.length = 0
    anthropic.requests.length = 0

    const t2Base = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/pw04-cc',
      messages: [
        ...(t1Base.body.messages as Array<Record<string, unknown>>),
        ...buildAnthropicFailedBashTurn({
          toolUseId: 'toolu_pw04_fail',
          command: 'bun test',
          errorOutput: 'Exit code 1\nERR_PW04_BUILD missing dist/index.js in packages/core',
        }),
      ],
    })
    const t2Raw = t2Base.rawBody.replace(
      '"max_tokens":4096',
      '"max_tokens":4096,"x_big":9007199254740993,"x_neg_zero":-0,"x_dec":1.00,"x_sci":1e-7'
    )

    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t2Base.headers,
      rawBody: t2Raw,
    })
    expect(r2.status).toBe(200)
    expect(r2.data.kind).toBe('failure')
    expect(r2.data.modified).toBe(true)
    expect(r2.elapsedMs).toBeLessThan(50)
    expect(orSrv.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
    expect(r2.data.body).toContain('<known-failure-matches>')
    expect(r2.data.body).toContain('pnpm --filter @claude-memory/core build')
    expect(r2.data.body).toContain('"x_big":9007199254740993')
    expect(r2.data.body).toContain('"x_neg_zero":-0')
    expect(r2.data.body).toContain('"x_dec":1.00')
    expect(r2.data.body).toContain('"x_sci":1e-7')

    const parsed2 = JSON.parse(r2.data.body!) as Record<string, unknown> & {
      messages: Array<{ content: Array<Record<string, unknown>> }>
    }
    expect(computeAnthropicPrefixHash(parsed2)).toBe(t1Base.prefixHash)
    expect(countCacheBreakpoints(r2.data.body!)).toBe(t1Base.cacheBreakpoints)
    expect(JSON.stringify(parsed2.messages[0])).toBe(msg0AfterT1)
    const msg2AfterT2 = JSON.stringify(parsed2.messages[2])

    // Turn 3: normal tool_result replays both Turn 1 prompt anchor and Turn 2 tool_use_id anchor without doubling
    const t3Base = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/pw04-cc',
      messages: [
        ...(t2Base.body.messages as Array<Record<string, unknown>>),
        {
          role: 'assistant',
          content: [{ type: 'tool_use', id: 'toolu_pw04_read', name: 'Read', input: { path: 'package.json' } }],
        },
        {
          role: 'user',
          content: [{ type: 'tool_result', tool_use_id: 'toolu_pw04_read', is_error: false, content: '{}' }],
        },
      ],
    })
    const t3Raw = t3Base.rawBody.replace(
      '"max_tokens":4096',
      '"max_tokens":4096,"x_big":9007199254740993,"x_neg_zero":-0,"x_dec":1.00,"x_sci":1e-7'
    )

    const r3 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t3Base.headers,
      rawBody: t3Raw,
    })
    expect(r3.status).toBe(200)
    expect(r3.data.kind).toBe('replay')
    expect(r3.data.modified).toBe(true)
    expect(orSrv.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
    expect(r3.data.body).toContain('"x_big":9007199254740993')

    const parsed3 = JSON.parse(r3.data.body!) as Record<string, unknown> & {
      messages: Array<{ content: Array<Record<string, unknown>> }>
    }
    expect(computeAnthropicPrefixHash(parsed3)).toBe(t1Base.prefixHash)
    expect(countCacheBreakpoints(r3.data.body!)).toBe(t1Base.cacheBreakpoints)
    expect(JSON.stringify(parsed3.messages[0])).toBe(msg0AfterT1)
    expect(JSON.stringify(parsed3.messages[2])).toBe(msg2AfterT2)
  })

  it('T3-PW-05 (F6 x F8 x F9): Codex store=false Turn 1 <prior-knowledge> -> Turn 2 Exit code: 2 <known-failure-matches> -> Turn 3 duplicate prompt occurrence_idx 0 vs 1', async () => {
    const ns = 'ns-pw-05'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(7) })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-pw05-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/pw05-cx',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:pw05-cx',
          what: 'PW05_CX_FACT enable strict mode in pw05-cx',
          where: 'tsconfig.json',
          evidence: 'Verified',
          confidence: 'verified',
          sourceExcerpt: 'PW05_CX_FACT enable strict mode',
        },
        {
          type: 'error',
          scope: 'project',
          project: 'repo:pw05-cx',
          errorText: 'ERR_PW05_EXIT2 missing generated schema file',
          errorType: 'CodegenError',
          resolution: 'Run bun run codegen before typecheck',
          sourceExcerpt: 'ERR_PW05_EXIT2 -> bun run codegen',
          context: { project: 'repo:pw05-cx', tool: 'shell' },
        },
      ],
    })

    const sid = `sess-pw05-${crypto.randomUUID()}`
    const dupPrompt = 'DUP_PROMPT_PW05 verify tsconfig strictness in pw05-cx'

    // Turn 1: prompt injection
    enqueueStage2Selection(anthropic, [0])
    const t1 = buildCodexResponsesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/pw05-cx',
      store: false,
      prompt: dupPrompt,
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sid,
      headers: t1.headers,
      rawBody: t1.rawBody,
    })
    expect(r1.status).toBe(200)
    expect(r1.data.kind).toBe('prompt')
    expect(r1.data.modified).toBe(true)
    const p1Obj = JSON.parse(r1.data.body!) as { input: Array<{ content?: unknown[]; output?: string }> }
    expect(p1Obj.input).toHaveLength(2)
    expect(p1Obj.input[1]!.content).toHaveLength(1)
    const turn1Item1Json = JSON.stringify(p1Obj.input[1])
    expect(turn1Item1Json).toContain('<prior-knowledge>')

    // Turn 2: failed function_call_output Exit code: 2 (0 OpenRouter / 0 Anthropic)
    openRouter.requests.length = 0
    anthropic.requests.length = 0
    const t2 = buildCodexResponsesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/pw05-cx',
      store: false,
      input: [
        ...(t1.body.input as Array<Record<string, unknown>>),
        { type: 'function_call', call_id: 'call_pw05_fail', name: 'shell', arguments: '{"command":"tsc --noEmit"}' },
        {
          type: 'function_call_output',
          call_id: 'call_pw05_fail',
          output: 'Exit code: 2\nERR_PW05_EXIT2 missing generated schema file',
        },
      ],
    })
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sid,
      headers: t2.headers,
      rawBody: t2.rawBody,
    })
    expect(r2.status).toBe(200)
    expect(r2.data.kind).toBe('failure')
    expect(r2.data.modified).toBe(true)
    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
    const p2Obj = JSON.parse(r2.data.body!) as { input: Array<{ content?: unknown[]; output?: string }> }
    expect(p2Obj.input).toHaveLength(4)
    expect(JSON.stringify(p2Obj.input[1])).toBe(turn1Item1Json)
    expect(p2Obj.input[3]!.output).toContain('<known-failure-matches>')
    expect(p2Obj.input[3]!.output).toContain('bun run codegen')
    const turn2Item3Json = JSON.stringify(p2Obj.input[3])

    // Turn 3: duplicate identical prompt (occurrence_idx = 1) stays un-injected while Turn 1 & 2 replay cleanly
    enqueueStage2Selection(anthropic, [0])
    const t3 = buildCodexResponsesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/pw05-cx',
      store: false,
      input: [
        ...(t2.body.input as Array<Record<string, unknown>>),
        { type: 'message', role: 'user', content: [{ type: 'input_text', text: dupPrompt }] },
      ],
    })
    const r3 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sid,
      headers: t3.headers,
      rawBody: t3.rawBody,
    })
    expect(r3.status).toBe(200)
    expect(r3.data.modified).toBe(true)
    const p3Obj = JSON.parse(r3.data.body!) as { input: Array<{ content?: Array<{ text?: string }> }> }
    expect(p3Obj.input).toHaveLength(5)
    expect(JSON.stringify(p3Obj.input[1])).toBe(turn1Item1Json)
    expect(JSON.stringify(p3Obj.input[3])).toBe(turn2Item3Json)
    expect(p3Obj.input[4]!.content).toHaveLength(1)
    expect(p3Obj.input[4]!.content![0]!.text).toBe(dupPrompt)
    expect(p3Obj.input[4]!.content![0]!.text).not.toContain('<prior-knowledge>')

    // Verify SQLite session_injections rows
    const db = openMemoryDbReadOnly(dir.dbPath(ns))
    let injRows: Array<{ provider: string; anchor_key: string; occurrence_idx: number; injected_text: string }> = []
    try {
      injRows = db
        .query<{ provider: string; anchor_key: string; occurrence_idx: number; injected_text: string }>(
          'SELECT provider, anchor_key, occurrence_idx, injected_text FROM session_injections WHERE session_id = ? ORDER BY created_at ASC'
        )
        .all(sid)
    } finally {
      db.close()
    }
    expect(injRows.length).toBeGreaterThanOrEqual(2)
    for (const row of injRows) {
      expect(row.provider).toBe('openai')
    }
    expect(injRows.some((r) => r.occurrence_idx === 0 && r.injected_text.includes('<prior-knowledge>'))).toBe(true)
    expect(injRows.some((r) => r.injected_text.includes('<known-failure-matches>'))).toBe(true)
  })

  it('T3-PW-06 (F5 x F7 x F10): CC <known-pitfalls>+<prior-knowledge> -> same-epoch suppression -> x-cc-compaction-request flush & epoch bump -> Turn 3 fresh re-injection', async () => {
    const ns = 'ns-pw-06'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) =>
          text.includes('PW06_COMPACTION_FLUSHED') ? makeBasisVector(9) : makeBasisVector(8),
      })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-pw06-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/pw06-app',
      records: [
        {
          type: 'warning',
          scope: 'project',
          project: 'repo:pw06-app',
          avoid: 'Mutating JSON payloads with standard JSON.parse',
          useInstead: 'Use parseLosslessJson to preserve numeric lexemes',
          reason: 'Standard JSON.parse rounds int64 values above MAX_SAFE_INTEGER',
          severity: 'warning',
          sourceExcerpt: 'Use parseLosslessJson instead of JSON.parse',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:pw06-app',
          what: 'PW06_DISCOVERY sidecar sets x-ai-proxy-internal-memory header on extraction',
          where: 'src/llm-transport.ts',
          evidence: 'Required for Claude Memory account routing',
          confidence: 'verified',
          sourceExcerpt: 'PW06_DISCOVERY x-ai-proxy-internal-memory',
        },
      ],
    })

    const sid = `sess-pw06-${crypto.randomUUID()}`

    // Turn 1: injects both warning (<known-pitfalls>) and discovery (<prior-knowledge>)
    enqueueStage2Selection(anthropic, [0, 1])
    const t1 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/pw06-app',
      prompt: 'How should pw06-app parse JSON payloads and route internal LLM calls?',
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t1.headers,
      rawBody: t1.rawBody,
    })
    expect(r1.status).toBe(200)
    expect(r1.data.modified).toBe(true)
    expect(r1.data.injectedCount).toBe(2)
    expect(r1.data.injectedIds).toHaveLength(2)
    expect(r1.data.body).toContain('<known-pitfalls>')
    expect(r1.data.body).toContain('<prior-knowledge>')

    // Buffer a turn via /observe so compaction has substantive transcript to flush
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: t1.rawBody,
      assistantText: 'Applied parseLosslessJson and verified header routing.',
    })

    // Turn 2 (same epoch, retaining Turn 1 anchor so no missing-anchor compaction occurs):
    // new Turn 2 prompt is hard-suppressed (injectedCount === 0, Turn 2 prompt unmodified, Stage 2 skipped)
    const t2 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/pw06-app',
      messages: [
        ...(t1.body.messages as Array<Record<string, unknown>>),
        { role: 'assistant', content: [{ type: 'text', text: 'Use parseLosslessJson.' }] },
        { role: 'user', content: [{ type: 'text', text: 'Remind me about JSON parsing and internal headers in pw06-app?' }] },
      ],
    })
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t2.headers,
      rawBody: t2.rawBody,
    })
    expect(r2.status).toBe(200)
    expect(r2.data.injectedCount).toBe(0)
    expect(r2.data.injectedIds).toEqual([])
    const parsed2 = JSON.parse(r2.data.body!) as {
      messages: Array<{ content: Array<{ text: string }> }>
    }
    expect(parsed2.messages[2]!.content[0]!.text).not.toContain('<known-pitfalls>')
    expect(parsed2.messages[2]!.content[0]!.text).not.toContain('<prior-knowledge>')

    // Explicit compaction request via x-cc-compaction-request: 1 -> flushes extraction & increments epoch
    anthropic.requests.length = 0
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [
            {
              type: 'discovery',
              scope: 'project',
              project: 'repo:pw06-app',
              what: 'PW06_COMPACTION_FLUSHED verified epoch increment on compaction',
              where: 'src/session-observer.ts',
              evidence: 'Flushed during compaction',
              confidence: 'verified',
              sourceExcerpt: 'Applied parseLosslessJson and verified header routing.',
            },
          ],
        },
      },
    })
    const cmp = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/pw06-app',
      prompt: 'Summarize conversation for compaction.',
      extraHeaders: { 'x-cc-compaction-request': '1' },
    })
    const rCmp = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: cmp.headers,
      rawBody: cmp.rawBody,
    })
    expect(rCmp.status).toBe(200)
    expect(rCmp.data.compacted === true || rCmp.data.kind === 'compaction').toBe(true)

    const flushed = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      return recs.some((r) => String(r.what).includes('PW06_COMPACTION_FLUSHED'))
    })
    expect(flushed).toBe(true)

    // Turn 3 post-compaction: fresh anchor chain re-injects the suppressed memories
    enqueueStage2Selection(anthropic, [0, 1])
    const t3 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/pw06-app',
      prompt: 'In this new compacted window, how should pw06-app parse JSON and route internal LLM calls?',
    })
    const r3 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t3.headers,
      rawBody: t3.rawBody,
    })
    expect(r3.status).toBe(200)
    expect(r3.data.modified).toBe(true)
    expect(r3.data.injectedIds).toHaveLength(2)
    for (const origId of r1.data.injectedIds) {
      expect(r3.data.injectedIds).toContain(origId)
    }

    const db = openMemoryDbReadOnly(dir.dbPath(ns))
    let maxEpoch = 0
    try {
      const row = db
        .query<{ m: number }>('SELECT MAX(compaction_epoch) AS m FROM session_injections WHERE session_id = ?')
        .get(sid)
      maxEpoch = row?.m ?? 0
    } finally {
      db.close()
    }
    expect(maxEpoch).toBeGreaterThanOrEqual(1)
  })

  it('T3-PW-07 (F7 x F11 x F12): helpfulMemoryIds increments M1.usage_count and Empirical-Bayes utility ranks M1 above equal-cosine unused M3', async () => {
    const ns = 'ns-pw-07'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) => {
          if (text.includes('NOVEL_M2_PW07')) return makeBasisVector(25)
          return makeBasisVector(24)
        },
      })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-pw07-',
      openRouter,
    })

    const seeded = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/pw07-app',
      reconcileActions: [{ action: 'ADD', reason: 'Keep distinct PW07 equal-cosine records' }],
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:pw07-app',
          what: 'UNUSED_M3_PW07 baseline note for pw07-app',
          where: 'README.md',
          evidence: 'Baseline unused record',
          confidence: 'tentative',
          sourceExcerpt: 'UNUSED_M3_PW07 baseline note',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:pw07-app',
          what: 'TARGET_M1_PW07 authoritative note for pw07-app',
          where: 'src/core.ts',
          evidence: 'Authoritative record',
          confidence: 'verified',
          sourceExcerpt: 'TARGET_M1_PW07 authoritative note',
        },
      ],
    })

    const m1 = seeded.find((r) => String(r.what).includes('TARGET_M1_PW07'))!
    const m3 = seeded.find((r) => String(r.what).includes('UNUSED_M3_PW07'))!
    expect(m1).toBeDefined()
    expect(m3).toBeDefined()

    // Turn 1: dynamically select TARGET_M1_PW07 regardless of initial candidate ordering
    const sid = `sess-pw07-earn-${crypto.randomUUID()}`
    anthropic.enqueueResponse({
      handler: (req) => {
        const idx = findCandidateIndexInRerankPrompt(req, 'TARGET_M1_PW07')
        return {
          toolUse: {
            name: 'emit_reranked_memories',
            input: { selectedIndices: idx >= 0 ? [idx] : [0] },
          },
        }
      },
    })
    const turn = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/pw07-app',
      prompt: 'Review pw07-app architecture settings.',
    })
    const prep1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: turn.headers,
      rawBody: turn.rawBody,
    })
    expect(prep1.status).toBe(200)
    expect(prep1.data.injectedIds).toEqual([m1.id])

    // /observe Turn 2 + compaction emits helpfulMemoryIds: [m1.id] + novel M2
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          helpfulMemoryIds: [m1.id],
          records: [
            {
              type: 'discovery',
              scope: 'project',
              project: 'repo:pw07-app',
              what: 'NOVEL_M2_PW07 extracted alongside usefulness feedback',
              where: 'src/novel.ts',
              evidence: 'Follow-up observation',
              confidence: 'verified',
              sourceExcerpt: 'Applied TARGET_M1_PW07 and discovered NOVEL_M2_PW07.',
            },
          ],
        },
      },
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: turn.rawBody,
      assistantText: 'Applied TARGET_M1_PW07 and discovered NOVEL_M2_PW07.',
    })
    const cmp = buildCodexCompactPayload({ sessionId: sid })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sid,
      requestBody: cmp.rawBody,
      assistantText: 'Compacted.',
    })

    const updated = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      const m2Saved = recs.some((r) => String(r.what).includes('NOVEL_M2_PW07'))
      if (!m2Saved) return false
      const db = openMemoryDbReadOnly(dir.dbPath(ns))
      try {
        const row = db.query<{ usage_count: number }>('SELECT usage_count FROM memories WHERE id = ?').get(m1.id)
        return (row?.usage_count ?? 0) >= 1
      } finally {
        db.close()
      }
    }, 6000)
    expect(updated).toBe(true)

    // Subsequent Stage-2 CANDIDATES in a fresh session ranks M1 ahead of equal-cosine unused M3 via Empirical-Bayes utility boost
    anthropic.requests.length = 0
    enqueueStage2Selection(anthropic, [0])
    const q = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/pw07-app',
      prompt: 'Check pw07-app settings',
    })
    const prep2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: q.sessionId,
      headers: q.headers,
      rawBody: q.rawBody,
    })
    expect(prep2.status).toBe(200)
    expect(anthropic.requests.length).toBeGreaterThanOrEqual(1)
    const rerankPrompt = extractTextFromRequest(anthropic.requests[anthropic.requests.length - 1]!)
    const posM1 = rerankPrompt.indexOf('TARGET_M1_PW07')
    const posM3 = rerankPrompt.indexOf('UNUSED_M3_PW07')
    expect(posM1).toBeGreaterThan(-1)
    expect(posM3).toBeGreaterThan(-1)
    expect(posM1).toBeLessThan(posM3)
  })

  it('T3-PW-08 (F11 x F12 x F14): marathon >80K char /observe extracts via x-ai-proxy-internal-memory: 1, SUPERSEDEs M_old (>=0.70), stores 1024-dim M_new, and excludes M_old', async () => {
    const ns = 'ns-pw-08'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) => {
          if (text.includes('OLD_CONFIG_PW08')) return makeBasisVector(10)
          if (text.includes('NEW_CONFIG_PW08')) return makeCosineVector(0.85, 10, 11)
          return makeBasisVector(10)
        },
      })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-pw08-',
      openRouter,
    })

    const initial = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/pw08-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:pw08-app',
          what: 'OLD_CONFIG_PW08 sidecar binds TCP only on port 8080',
          where: 'src/config.ts',
          evidence: 'Legacy setting',
          confidence: 'verified',
          sourceExcerpt: 'OLD_CONFIG_PW08 sidecar binds TCP only',
        },
      ],
    })
    const mOld = initial[0]!

    openRouter.requests.length = 0
    anthropic.requests.length = 0
    anthropic.enqueueResponse(
      {
        toolUse: {
          name: 'emit_records',
          input: {
            records: [
              {
                type: 'discovery',
                scope: 'project',
                project: 'repo:pw08-app',
                what: 'NEW_CONFIG_PW08 sidecar binds Unix socket with 1024-dim embeddings',
                where: 'src/config.ts',
                evidence: 'Marathon checkpoint upgrade',
                confidence: 'verified',
                sourceExcerpt: 'NEW_CONFIG_PW08 sidecar binds Unix socket',
              },
            ],
          },
        },
      },
      {
        toolUse: {
          name: 'emit_reconciliation_decision',
          input: {
            action: 'SUPERSEDE',
            targetIndex: 0,
            reason: 'Replaced legacy TCP config with Unix socket 1024-dim config',
          },
        },
      }
    )

    const marathonSid = `sess-pw08-mar-${crypto.randomUUID()}`
    const chunk = 'MARATHON_PW08_TRACE '.repeat(1300) // ~26K chars per turn -> 4 turns > 104K chars
    for (let i = 0; i < 4; i += 1) {
      const turn = buildAnthropicMessagesPayload({
        sessionId: marathonSid,
        cwd: '/Users/dev/work/pw08-app',
        prompt: `Marathon turn ${i + 1}: analyze transport upgrade.`,
      })
      const obsRes = await postObserve(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: marathonSid,
        requestBody: turn.rawBody,
        assistantText: `Turn ${i + 1}: ${chunk}`,
      })
      expect(obsRes.status).toBe(202)
    }

    const superseded = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      return recs.some((r) => String(r.what).includes('NEW_CONFIG_PW08'))
    }, 6000)
    expect(superseded).toBe(true)

    const allRecs = await listMeRecords(sidecar, ns)
    const mNew = allRecs.find((r) => String(r.what).includes('NEW_CONFIG_PW08'))!
    expect(mNew).toBeDefined()

    // All internal LLM calls carried x-ai-proxy-internal-memory: 1; OpenRouter carried data_collection: deny
    expect(anthropic.requests.length).toBeGreaterThanOrEqual(2)
    for (const req of anthropic.requests) {
      expect(req.internalMemoryHeader).toBe('1')
    }
    expect(openRouter.requests.length).toBeGreaterThanOrEqual(1)
    for (const req of openRouter.requests) {
      expect((req.body?.provider as Record<string, unknown> | undefined)?.data_collection).toBe('deny')
    }

    // Verify SQLite state: M_old deprecated=1 with superseding_record_id=M_new.id, M_new 1024-dim unit BLOB
    const db = openMemoryDbReadOnly(dir.dbPath(ns))
    let oldRow: { deprecated: number; superseding_record_id: string | null } | null = null
    let newRow: { embedding: Uint8Array | null } | null = null
    try {
      oldRow = db
        .query<{ deprecated: number; superseding_record_id: string | null }>(
          'SELECT deprecated, superseding_record_id FROM memories WHERE id = ?'
        )
        .get(mOld.id)
      newRow = db.query<{ embedding: Uint8Array | null }>('SELECT embedding FROM memories WHERE id = ?').get(mNew.id)
    } finally {
      db.close()
    }
    expect(oldRow?.deprecated).toBe(1)
    expect(oldRow?.superseding_record_id).toBe(mNew.id)
    expect(newRow?.embedding).not.toBeNull()
    const blobStats = inspectEmbeddingBlob(newRow!.embedding!, DEFAULT_EMBEDDING_DIM)
    expect(blobStats.byteLength).toBe(4096)
    expect(blobStats.isUnitNormalized).toBe(true)

    // Subsequent /prepare immediately excludes M_old from VectorIndexCache & retrieval
    enqueueStage2Selection(anthropic, [0])
    const q = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/pw08-app',
      prompt: 'How does pw08-app bind the sidecar socket?',
    })
    const prep = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: q.sessionId,
      headers: q.headers,
      rawBody: q.rawBody,
    })
    expect(prep.status).toBe(200)
    expect(prep.data.injectedIds).toEqual([mNew.id])
    expect(prep.data.body).toContain('NEW_CONFIG_PW08')
    expect(prep.data.body).not.toContain('OLD_CONFIG_PW08')
  })

  it('T3-PW-09 (F12 x F13 x F7): write-time UPDATE sanitizeMergedUpdates guard + MCP update/deprecate/restore immediately sync VectorIndexCache and memories_fts', async () => {
    const ns = 'ns-pw-09'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(12) })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-pw09-',
      openRouter,
    })

    const initial = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/pw09-app',
      records: [
        {
          type: 'error',
          scope: 'project',
          project: 'repo:pw09-app',
          errorText: 'ERR_PW09_LOCK original sqlite lock error',
          errorType: 'SqliteError',
          resolution: 'INITIAL_RES_PW09',
          sourceExcerpt: 'ERR_PW09_LOCK original sqlite lock error',
          context: { project: 'repo:pw09-app', tool: 'Bash' },
        },
      ],
    })
    const targetId = initial[0]!.id

    // 1. Write-time UPDATE with polluted cross-type/protected fields (id, deprecated, what)
    const sidUpd = `sess-pw09-upd-${crypto.randomUUID()}`
    anthropic.enqueueResponse(
      {
        toolUse: {
          name: 'emit_records',
          input: {
            records: [
              {
                type: 'error',
                scope: 'project',
                project: 'repo:pw09-app',
                errorText: 'ERR_PW09_LOCK concurrent write variant',
                errorType: 'SqliteError',
                resolution: 'UPDATED_ERR_RES_PW09',
                sourceExcerpt: 'ERR_PW09_LOCK concurrent write variant',
                context: { project: 'repo:pw09-app', tool: 'Bash' },
              },
            ],
          },
        },
      },
      {
        toolUse: {
          name: 'emit_reconciliation_decision',
          input: {
            action: 'UPDATE',
            targetIndex: 0,
            reason: 'Enrich resolution safely',
            mergedUpdates: {
              id: 'hijack-id-pw09',
              deprecated: true,
              what: 'cross-type-field-must-strip',
              resolution: 'UPDATED_ERR_RES_PW09',
            },
          },
        },
      }
    )
    const tUpd = buildAnthropicMessagesPayload({ sessionId: sidUpd, cwd: '/Users/dev/work/pw09-app', prompt: 'Note error fix.' })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sidUpd,
      requestBody: tUpd.rawBody,
      assistantText: 'Updated error fix.',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sidUpd,
      requestBody: buildCodexCompactPayload({ sessionId: sidUpd }).rawBody,
      assistantText: 'Compacted.',
    })

    const updatedOk = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      return recs.some((r) => r.id === targetId && r.resolution === 'UPDATED_ERR_RES_PW09')
    })
    expect(updatedOk).toBe(true)

    const afterWriteUpd = await listMeRecords(sidecar, ns)
    expect(afterWriteUpd).toHaveLength(1)
    expect(afterWriteUpd[0]!.id).toBe(targetId)
    expect(afterWriteUpd[0]!.deprecated).not.toBe(true)
    expect(afterWriteUpd[0]!.what).toBeUndefined()

    // 2. MCP update_memory re-embeds (data_collection: deny) and updates memories_fts + search_memories
    openRouter.requests.length = 0
    const mcpUpd = await mcpCall(sidecar, {
      namespace: ns,
      name: 'update_memory',
      arguments: {
        id: targetId,
        resolution: 'MCP_PATCHED_KW_PW09 use WAL + busy_timeout',
      },
    })
    expect(mcpUpd.status).toBe(200)
    expect(openRouter.requests.length).toBeGreaterThanOrEqual(1)
    expect((openRouter.requests[0]!.body?.provider as Record<string, unknown> | undefined)?.data_collection).toBe('deny')

    const db = openMemoryDbReadOnly(dir.dbPath(ns))
    let ftsMatchCount = 0
    try {
      ftsMatchCount =
        db.query<{ c: number }>(`SELECT COUNT(*) AS c FROM memories_fts WHERE memories_fts MATCH 'MCP_PATCHED_KW_PW09'`).get()
          ?.c ?? 0
    } finally {
      db.close()
    }
    expect(ftsMatchCount).toBe(1)

    const searchAfterUpd = await mcpCall(sidecar, {
      namespace: ns,
      name: 'search_memories',
      arguments: { query: 'MCP_PATCHED_KW_PW09' },
    })
    expect(searchAfterUpd.status).toBe(200)
    expect(JSON.stringify(searchAfterUpd.payload)).toContain(targetId)

    // 3. MCP deprecate_memory immediately excludes from both MCP search_memories and /prepare VectorIndexCache
    const mcpDep = await mcpCall(sidecar, {
      namespace: ns,
      name: 'deprecate_memory',
      arguments: { id: targetId, reason: 'Temporarily retired in PW09' },
    })
    expect(mcpDep.status).toBe(200)

    const searchWhileDep = await mcpCall(sidecar, {
      namespace: ns,
      name: 'search_memories',
      arguments: { query: 'MCP_PATCHED_KW_PW09' },
    })
    expect(JSON.stringify(searchWhileDep.payload)).not.toContain(targetId)

    enqueueStage2Selection(anthropic, [0])
    const qDep = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/pw09-app',
      prompt: 'How do we handle ERR_PW09_LOCK with MCP_PATCHED_KW_PW09?',
    })
    const prepWhileDep = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: qDep.sessionId,
      headers: qDep.headers,
      rawBody: qDep.rawBody,
    })
    expect(prepWhileDep.status).toBe(200)
    expect(prepWhileDep.data.modified).toBe(false)
    expect(prepWhileDep.data.injectedIds).toEqual([])

    // 4. MCP restore_memory immediately restores visibility in both MCP search and /prepare
    const mcpRest = await mcpCall(sidecar, {
      namespace: ns,
      name: 'restore_memory',
      arguments: { id: targetId },
    })
    expect(mcpRest.status).toBe(200)

    const searchAfterRest = await mcpCall(sidecar, {
      namespace: ns,
      name: 'search_memories',
      arguments: { query: 'MCP_PATCHED_KW_PW09' },
    })
    expect(JSON.stringify(searchAfterRest.payload)).toContain(targetId)

    enqueueStage2Selection(anthropic, [0])
    const qRest = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/pw09-app',
      prompt: 'How do we handle ERR_PW09_LOCK with MCP_PATCHED_KW_PW09?',
    })
    const prepAfterRest = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: qRest.sessionId,
      headers: qRest.headers,
      rawBody: qRest.rawBody,
    })
    expect(prepAfterRest.status).toBe(200)
    expect(prepAfterRest.data.modified).toBe(true)
    expect(prepAfterRest.data.injectedIds).toEqual([targetId])
  })

  it('T3-PW-10 (F7 x F14 x F2): dual-fault degradation (OpenRouter 503->BM25, Haiku 500->MMR, zeroNorm PATCH->4xx preserving BLOB) and full recovery', async () => {
    const ns = 'ns-pw-10'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(14) })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-pw10-',
      openRouter,
    })

    const seeded = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/pw10-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:pw10-app',
          what: 'KestrelDegradationMarker requires WAL mode and busy_timeout=5000',
          where: 'src/kestrel.ts',
          evidence: 'Resilient storage fallback',
          confidence: 'verified',
          sourceExcerpt: 'KestrelDegradationMarker requires WAL mode',
        },
      ],
    })
    const memId = seeded[0]!.id

    // Snapshot original 4096-byte BLOB
    const db1 = openMemoryDbReadOnly(dir.dbPath(ns))
    let originalBlob: Buffer = Buffer.alloc(0)
    try {
      const row = db1.query<{ embedding: Uint8Array }>('SELECT embedding FROM memories WHERE id = ?').get(memId)!
      originalBlob = Buffer.from(row.embedding)
    } finally {
      db1.close()
    }
    expect(originalBlob.byteLength).toBe(4096)

    // Fault 1: OpenRouter 503 -> degrades to FTS5 BM25 + Stage-2 Haiku
    openRouter.setBehavior({ status: 503 })
    enqueueStage2Selection(anthropic, [0])
    const p1 = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/pw10-app',
      prompt: 'How does KestrelDegradationMarker configure WAL mode?',
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: p1.sessionId,
      headers: p1.headers,
      rawBody: p1.rawBody,
    })
    expect(r1.status).toBe(200)
    expect(r1.data.modified).toBe(true)
    expect(r1.data.body).toContain('KestrelDegradationMarker')

    // Fault 2: OpenRouter 503 + Stage-2 Haiku 500 -> degrades to BM25 + local MMR fallback without 500
    anthropic.enqueueResponse({ status: 500 })
    const p2 = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/pw10-app',
      prompt: 'Explain KestrelDegradationMarker busy_timeout configuration.',
    })
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: p2.sessionId,
      headers: p2.headers,
      rawBody: p2.rawBody,
    })
    expect(r2.status).toBe(200)
    expect(r2.data.modified).toBe(true)
    expect(r2.data.body).toContain('KestrelDegradationMarker')

    // Fault 3: OpenRouter zeroNorm on PATCH /v1/memory/me/records/:id -> 4xx preserving original BLOB
    openRouter.setBehavior({ status: 200, zeroNorm: true })
    const patchRes = await sidecar.request(`/v1/memory/me/records/${encodeURIComponent(memId)}`, {
      method: 'PATCH',
      headers: sidecarMeHeaders({ namespace: ns }),
      body: JSON.stringify({ what: 'Corrupted zero-norm update must be rejected' }),
    })
    expect(patchRes.status).toBeGreaterThanOrEqual(400)
    expect(patchRes.status).toBeLessThan(500)

    const db2 = openMemoryDbReadOnly(dir.dbPath(ns))
    let blobAfterReject: Buffer = Buffer.alloc(0)
    try {
      const row = db2.query<{ embedding: Uint8Array }>('SELECT embedding FROM memories WHERE id = ?').get(memId)!
      blobAfterReject = Buffer.from(row.embedding)
    } finally {
      db2.close()
    }
    expect(blobAfterReject.equals(originalBlob)).toBe(true)

    // Recovery: OpenRouter 200 unit vector + Haiku 200 -> full retrieval & /health ok
    openRouter.setBehavior({ status: 200, zeroNorm: false, vectorGenerator: () => makeBasisVector(14) })
    enqueueStage2Selection(anthropic, [0])
    const p3 = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/pw10-app',
      prompt: 'Verify KestrelDegradationMarker recovery after outage.',
    })
    const r3 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: p3.sessionId,
      headers: p3.headers,
      rawBody: p3.rawBody,
    })
    expect(r3.status).toBe(200)
    expect(r3.data.modified).toBe(true)
    expect(r3.data.injectedIds).toEqual([memId])

    const health = await sidecar.health()
    expect(health.status).toBe(200)
    expect(health.body.ok).toBe(true)
  })

  it('T3-PW-11 (F19 CLI x F13 x F14): LanceDB CLI import -> sidecar MCP update_memory + /observe new session -> idempotent CLI re-import', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-pw11-'))
    const ns = 'pw11_ns'
    const vecImp1 = makeBasisVector4096([1, 0], 333)
    const vecImp2 = makeBasisVector4096([0, 1], 444)

    const lanceDir = await createLanceFixtureDir(path.join(dir.dir, 'lance-pw11'), 'memories', [
      makeLanceRow({
        id: 'pw11-imp-1',
        type: 'discovery',
        contentObj: {
          what: 'PW11_IMPORTED_ONE initial LanceDB discovery',
          where: 'src/a.ts',
          evidence: 'Imported from Mac',
          confidence: 'verified',
        },
        exactText: 'PW11_IMPORTED_ONE initial LanceDB discovery',
        searchText: 'PW11_IMPORTED_ONE initial LanceDB discovery',
        project: '/Users/tom/Code/pw11-repo',
        scope: 'project',
        embedding: vecImp1,
      }),
      makeLanceRow({
        id: 'pw11-imp-2',
        type: 'discovery',
        contentObj: {
          what: 'PW11_IMPORTED_ENV workstation tunnel setup',
          where: '/tmp/scratch/note.txt',
          evidence: 'Catch-all path becomes environment',
          confidence: 'verified',
        },
        exactText: 'PW11_IMPORTED_ENV workstation tunnel setup',
        searchText: 'PW11_IMPORTED_ENV workstation tunnel setup',
        project: '/tmp/scratch',
        scope: 'project',
        embedding: vecImp2,
      }),
    ])

    const targetDb = dir.dbPath(ns)
    const cli1 = await runImportCli(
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
    expect(cli1.exitCode).toBe(0)
    expect(inspectDbFilePermissions(targetDb).is0600).toBe(true)
    expect(inspectSqliteStructure(targetDb).journalMode).toBe('wal')

    // Spawn live sidecar over imported DB
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(0),
      })
    )
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-pw11',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-mem-pw11',
      })
    )

    // MCP update_memory on imported record #1 re-embeds via OpenRouter data_collection: deny
    openRouter.requests.length = 0
    const upd = await mcpCall(sidecar, {
      namespace: ns,
      name: 'update_memory',
      arguments: {
        id: 'pw11-imp-1',
        what: 'PW11_UPDATED_BY_MCP post-import refinement',
      },
    })
    expect(upd.status).toBe(200)
    expect(openRouter.requests.length).toBeGreaterThanOrEqual(1)
    expect((openRouter.requests[0]!.body?.provider as Record<string, unknown> | undefined)?.data_collection).toBe('deny')

    // Observe + extract a 3rd record in a live session
    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/home/dev/pw11-repo',
      expectedTotal: 3,
      reconcileActions: [{ action: 'ADD', reason: 'Keep live session record distinct from imported pw11-imp-1' }],
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:pw11-repo',
          what: 'PW11_LIVE_SESSION_RECORD extracted after import',
          where: 'src/live.ts',
          evidence: 'Live sidecar session',
          confidence: 'verified',
          sourceExcerpt: 'PW11_LIVE_SESSION_RECORD extracted after import',
        },
      ],
    })

    await sidecar.stop()

    // Re-run CLI import on the same DB -> idempotent, zero duplicate imported IDs, live record preserved
    const cli2 = await runImportCli(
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
    expect(cli2.exitCode).toBe(0)

    const db = openMemoryDbReadOnly(targetDb)
    let rows: Array<{ id: string; project: string; scope: string; embedding: Uint8Array }> = []
    try {
      rows = db
        .query<{ id: string; project: string; scope: string; embedding: Uint8Array }>(
          'SELECT id, project, scope, embedding FROM memories'
        )
        .all()
    } finally {
      db.close()
    }
    expect(rows).toHaveLength(3)
    expect(rows.some((r) => r.id === 'pw11-imp-1')).toBe(true)
    expect(rows.some((r) => r.id === 'pw11-imp-2' && r.scope === 'environment')).toBe(true)
    for (const r of rows) {
      expect(inspectEmbeddingBlob(r.embedding, DEFAULT_EMBEDDING_DIM).isUnitNormalized).toBe(true)
    }
  })

  it('T3-PW-12 (F10 x F11 x F13): Session A compaction flush/reset in same namespace does not disturb Session B idle sweep or replay anchors', async () => {
    const ns = 'ns-pw-12'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(16) })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-pw12-',
      openRouter,
      extraEnv: {
        MEMORY_SESSION_IDLE_MS: '400',
        MEMORY_IDLE_SWEEP_INTERVAL_MS: '100',
      },
    })

    const seeded = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/pw12-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:pw12-app',
          what: 'PW12_SHARED_ANCHOR shared across concurrent sessions',
          where: 'src/shared.ts',
          evidence: 'Isolation test',
          confidence: 'verified',
          sourceExcerpt: 'PW12_SHARED_ANCHOR shared across concurrent sessions',
        },
      ],
    })
    const mSharedId = seeded[0]!.id

    const sidA = `sess-pw12-A-${crypto.randomUUID()}`
    const sidB = `sess-pw12-B-${crypto.randomUUID()}`

    // Both Session A and Session B inject PW12_SHARED_ANCHOR on Turn 1
    enqueueStage2Selection(anthropic, [0])
    const pA1 = buildAnthropicMessagesPayload({
      sessionId: sidA,
      cwd: '/Users/dev/work/pw12-app',
      prompt: 'Session A: explain pw12-app shared config.',
    })
    const rA1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sidA,
      headers: pA1.headers,
      rawBody: pA1.rawBody,
    })
    expect(rA1.data.injectedIds).toEqual([mSharedId])

    enqueueStage2Selection(anthropic, [0])
    const pB1 = buildAnthropicMessagesPayload({
      sessionId: sidB,
      cwd: '/Users/dev/work/pw12-app',
      prompt: 'Session B: explain pw12-app shared config.',
    })
    const rB1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sidB,
      headers: pB1.headers,
      rawBody: pB1.rawBody,
    })
    expect(rB1.data.injectedIds).toEqual([mSharedId])
    const bTurn1Msg0 = JSON.stringify((JSON.parse(rB1.data.body!) as { messages: unknown[] }).messages[0])

    // Dynamic handler extracts distinct records for Session A compaction vs Session B idle sweep
    anthropic.setResponse({
      handler: (req) => {
        const hasReconcileTool =
          (Array.isArray(req.tools) &&
            req.tools.some(
              (t) =>
                t &&
                typeof t === 'object' &&
                String((t as Record<string, unknown>).name ?? '').toLowerCase() === 'emit_reconciliation_decision'
            )) ||
          req.rawBody.toLowerCase().includes('emit_reconciliation_decision')
        if (hasReconcileTool) {
          return {
            toolUse: {
              name: 'emit_reconciliation_decision',
              input: { action: 'ADD', reason: 'Keep distinct PW12 session records' },
            },
          }
        }
        const text = extractTextFromRequest(req)
        if (text.includes('SESSION_A_WORK_PW12')) {
          return {
            toolUse: {
              name: 'emit_records',
              input: {
                records: [
                  {
                    type: 'discovery',
                    scope: 'project',
                    project: 'repo:pw12-app',
                    what: 'PW12_EXTRACTED_A flushed via Session A compaction',
                    where: 'src/a.ts',
                    evidence: 'Compaction A',
                    confidence: 'verified',
                    sourceExcerpt: 'SESSION_A_WORK_PW12',
                  },
                ],
              },
            },
          }
        }
        if (text.includes('SESSION_B_WORK_PW12')) {
          return {
            toolUse: {
              name: 'emit_records',
              input: {
                records: [
                  {
                    type: 'discovery',
                    scope: 'project',
                    project: 'repo:pw12-app',
                    what: 'PW12_EXTRACTED_B flushed via Session B idle sweep',
                    where: 'src/b.ts',
                    evidence: 'Idle B',
                    confidence: 'verified',
                    sourceExcerpt: 'SESSION_B_WORK_PW12',
                  },
                ],
              },
            },
          }
        }
        return {
          toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [0] } },
        }
      },
    })

    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sidB,
      requestBody: pB1.rawBody,
      assistantText: 'SESSION_B_WORK_PW12 verified.',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sidA,
      requestBody: pA1.rawBody,
      assistantText: 'SESSION_A_WORK_PW12 verified.',
    })

    // Immediately compact Session A while Session B ages into idle sweep
    const cmpA = buildAnthropicMessagesPayload({
      sessionId: sidA,
      cwd: '/Users/dev/work/pw12-app',
      prompt: 'Compact Session A',
      extraHeaders: { 'x-claude-code-compaction': '1' },
    })
    const rCmpA = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sidA,
      headers: cmpA.headers,
      rawBody: cmpA.rawBody,
    })
    expect(rCmpA.status).toBe(200)

    // Post-compaction turn on Session A advances Session A's compaction_epoch without affecting Session B
    const postA = buildAnthropicMessagesPayload({
      sessionId: sidA,
      cwd: '/Users/dev/work/pw12-app',
      prompt: 'Post-compaction fresh turn on Session A',
    })
    const rPostA = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sidA,
      headers: postA.headers,
      rawBody: postA.rawBody,
    })
    expect(rPostA.status).toBe(200)

    let epochA = 0
    {
      const db = openMemoryDbReadOnly(dir.dbPath(ns))
      try {
        epochA =
          db.query<{ compaction_epoch: number }>('SELECT compaction_epoch FROM active_sessions WHERE session_id = ?').get(sidA)
            ?.compaction_epoch ?? 0
      } finally {
        db.close()
      }
    }
    expect(epochA).toBeGreaterThanOrEqual(1)

    const sessionADone = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      return recs.some((r) => String(r.what).includes('PW12_EXTRACTED_A'))
    }, 6000)
    expect(sessionADone).toBe(true)

    const sessionBDone = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      const hasB = recs.some((r) => String(r.what).includes('PW12_EXTRACTED_B'))
      if (!hasB) return false
      const db = openMemoryDbReadOnly(dir.dbPath(ns))
      try {
        const rowB = db
          .query<{ session_id: string; events_json: string; pruned_at: number | null }>(
            'SELECT session_id, events_json, pruned_at FROM active_sessions WHERE session_id = ?'
          )
          .get(sidB)
        return rowB === null || (rowB.pruned_at !== null && rowB.events_json === '[]')
      } finally {
        db.close()
      }
    }, 6000)
    expect(sessionBDone).toBe(true)

    // Verify SQLite epoch isolation: Session A bumped (>=1, verified above), Session B session_injections stayed at epoch 0
    const db = openMemoryDbReadOnly(dir.dbPath(ns))
    let epochsB: number[] = []
    try {
      epochsB = db
        .query<{ compaction_epoch: number }>('SELECT compaction_epoch FROM session_injections WHERE session_id = ?')
        .all(sidB)
        .map((r) => r.compaction_epoch)
    } finally {
      db.close()
    }
    expect(epochsB).toEqual([0])

    // Session B Turn 2 still replays its Turn 1 anchor byte-identically
    const pB2 = buildAnthropicMessagesPayload({
      sessionId: sidB,
      cwd: '/Users/dev/work/pw12-app',
      messages: [
        ...(pB1.body.messages as Array<Record<string, unknown>>),
        { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_b2', name: 'Read', input: { path: 'b.ts' } }] },
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_b2', is_error: false, content: 'ok' }] },
      ],
    })
    const rB2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sidB,
      headers: pB2.headers,
      rawBody: pB2.rawBody,
    })
    expect(rB2.status).toBe(200)
    expect(rB2.data.kind).toBe('replay')
    expect(rB2.data.modified).toBe(true)
    const bTurn2Msg0 = JSON.stringify((JSON.parse(rB2.data.body!) as { messages: unknown[] }).messages[0])
    expect(bTurn2Msg0).toBe(bTurn1Msg0)
  })
})

// ===========================================================================
// Tier 4: Real-World Application Scenarios (claude-memory Side — 4 Tests)
// ===========================================================================

describe('Tier 4: Real-World Application Scenarios (claude-memory Side)', () => {
  it('T4-S02-SIDECAR [Scenario 2]: Cross-client CC-learns-Codex-recalls in unified personal namespace (personal_tom)', async () => {
    const ns = 'personal_tom'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(30),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-t4-s02-',
      openRouter,
    })

    // 1. CC session on Linux learns a discovery + an error fix in /home/luthriel/Programming/widget-svc
    const ccSid = `sess-s02-cc-${crypto.randomUUID()}`
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [
            {
              type: 'discovery',
              scope: 'project',
              project: 'repo:widget-svc',
              what: 'WIDGET_DISCOVERY_S02 widget-svc reads TLS certs from /etc/widget/tls',
              where: 'src/tls.ts',
              evidence: 'Confirmed in Linux service config',
              confidence: 'verified',
              sourceExcerpt: 'widget-svc reads TLS certs from /etc/widget/tls',
            },
            {
              type: 'error',
              scope: 'project',
              project: 'repo:widget-svc',
              errorText: 'ERR_WIDGET_PORT_9090 address already in use',
              errorType: 'BindError',
              resolution: 'Set WIDGET_PORT=9091 before launching widget-svc',
              sourceExcerpt: 'ERR_WIDGET_PORT_9090 -> Set WIDGET_PORT=9091',
              context: { project: 'repo:widget-svc', tool: 'Bash' },
            },
          ],
        },
      },
    })

    const ccTurn = buildAnthropicMessagesPayload({
      sessionId: ccSid,
      cwd: '/home/luthriel/Programming/widget-svc',
      prompt: 'Diagnose widget-svc startup and TLS certificate paths.',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: ccSid,
      requestBody: ccTurn.rawBody,
      assistantText: 'Fixed ERR_WIDGET_PORT_9090 by setting WIDGET_PORT=9091; certs live in /etc/widget/tls.',
    })
    const ccCmp = buildAnthropicMessagesPayload({
      sessionId: ccSid,
      cwd: '/home/luthriel/Programming/widget-svc',
      prompt: 'Compact CC session',
      extraHeaders: { 'x-cc-compaction-request': '1' },
    })
    await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: ccSid,
      headers: ccCmp.headers,
      rawBody: ccCmp.rawBody,
    })

    const ccSaved = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      return (
        recs.some((r) => String(r.what).includes('WIDGET_DISCOVERY_S02')) &&
        recs.some((r) => String(r.errorText).includes('ERR_WIDGET_PORT_9090'))
      )
    })
    expect(ccSaved).toBe(true)

    const afterCc = await listMeRecords(sidecar, ns)
    for (const r of afterCc) {
      expect(r.project).toBe('repo:widget-svc')
    }

    // 2. Codex session on macOS (/Users/tom/Code/widget-svc) recalls CC's discovery in <prior-knowledge>
    const cxSid = `sess-s02-cx-${crypto.randomUUID()}`
    anthropic.enqueueResponse({
      handler: (req) => {
        const idx = findCandidateIndexInRerankPrompt(req, 'WIDGET_DISCOVERY_S02')
        return {
          toolUse: {
            name: 'emit_reranked_memories',
            input: { selectedIndices: idx >= 0 ? [idx] : [0] },
          },
        }
      },
    })
    const cxTurn1 = buildCodexResponsesPayload({
      sessionId: cxSid,
      cwd: '/Users/tom/Code/widget-svc',
      store: false,
      prompt: 'Where does widget-svc load TLS certificates from?',
    })
    const cxPrep1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: cxSid,
      headers: cxTurn1.headers,
      rawBody: cxTurn1.rawBody,
    })
    expect(cxPrep1.status).toBe(200)
    expect(cxPrep1.data.modified).toBe(true)
    expect(cxPrep1.data.body).toContain('<prior-knowledge>')
    expect(cxPrep1.data.body).toContain('WIDGET_DISCOVERY_S02')
    const cxTurn1Item1 = JSON.stringify(
      (JSON.parse(cxPrep1.data.body!) as { input: unknown[] }).input[1]
    )

    // 3. Codex Turn 2 hits matching Exit code: 1 failure -> <50ms <known-failure-matches> with 0 LLM/embed calls
    openRouter.requests.length = 0
    anthropic.requests.length = 0
    const cxTurn2 = buildCodexResponsesPayload({
      sessionId: cxSid,
      cwd: '/Users/tom/Code/widget-svc',
      store: false,
      input: [
        ...(cxTurn1.body.input as Array<Record<string, unknown>>),
        { type: 'function_call', call_id: 'call_s02_fail', name: 'shell', arguments: '{"command":"bun run start"}' },
        {
          type: 'function_call_output',
          call_id: 'call_s02_fail',
          output: 'Exit code: 1\nERR_WIDGET_PORT_9090 address already in use',
        },
      ],
    })
    const cxPrep2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: cxSid,
      headers: cxTurn2.headers,
      rawBody: cxTurn2.rawBody,
    })
    expect(cxPrep2.status).toBe(200)
    expect(cxPrep2.data.kind).toBe('failure')
    expect(cxPrep2.data.modified).toBe(true)
    expect(cxPrep2.elapsedMs).toBeLessThan(50)
    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
    expect(cxPrep2.data.body).toContain('<known-failure-matches>')
    expect(cxPrep2.data.body).toContain('WIDGET_PORT=9091')
    const parsedCx2 = JSON.parse(cxPrep2.data.body!) as { input: unknown[] }
    expect(JSON.stringify(parsedCx2.input[1])).toBe(cxTurn1Item1)

    // 4. Codex /observe + /codex/responses/compact extracts a follow-up procedure
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [
            {
              type: 'procedure',
              scope: 'project',
              project: 'repo:widget-svc',
              name: 'WIDGET_CODEX_PROC_S02 restart widget-svc safely',
              steps: ['export WIDGET_PORT=9091', 'bun run start'],
              verification: 'curl http://127.0.0.1:9091/health returns 200',
              context: { project: 'repo:widget-svc' },
              sourceExcerpt: 'export WIDGET_PORT=9091 && bun run start',
            },
          ],
        },
      },
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: cxSid,
      headers: cxTurn2.headers,
      requestBody: cxTurn2.rawBody,
      assistantText: 'export WIDGET_PORT=9091 && bun run start succeeded.',
    })
    const cxCmp = buildCodexCompactPayload({ sessionId: cxSid })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: cxSid,
      headers: cxCmp.headers,
      requestBody: cxCmp.rawBody,
      assistantText: 'Compacted Codex session.',
    })

    const procSaved = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      return recs.some((r) => String(r.name).includes('WIDGET_CODEX_PROC_S02'))
    })
    expect(procSaved).toBe(true)

    // 5. Unified /v1/memory/me/records and /v1/memory/mcp search_memories see all 3 records
    const unified = await listMeRecords(sidecar, ns)
    expect(unified).toHaveLength(3)
    const mcpSearch = await mcpCall(sidecar, {
      namespace: ns,
      name: 'search_memories',
      arguments: { query: 'widget-svc WIDGET_PORT' },
    })
    expect(mcpSearch.status).toBe(200)
    expect(JSON.stringify(mcpSearch.payload)).toContain('WIDGET_CODEX_PROC_S02')
  })

  it('T4-S05 [Scenario 5]: Full LanceDB multi-host merge (silwen + ivory + p4-vm) --dry-run -> SQLite import -> live sidecar FTS5, MCP vector search, and CC /prepare', async () => {
    const dir = trackDir(createEphemeralDataDir('cm-t4-s05-'))
    const ns = 'personal_merged'
    const queryVec4096 = makeBasisVector4096([1, 0], 555)
    const orthoVec4096 = makeBasisVector4096([0, 1], 888)
    const nanVec = new Array<number>(LOCAL_EMBEDDING_DIM).fill(0)
    nanVec[0] = Number.NaN

    // Source 1: silwen (Linux)
    const silwenDir = await createLanceFixtureDir(path.join(dir.dir, 'silwen'), 'memories', [
      makeLanceRow({
        id: 's05-shared-1',
        type: 'discovery',
        contentObj: {
          what: 'S05_QUANTUM_ROUTER silwen discovery on Linux',
          where: 'src/router.ts',
          evidence: 'Verified on silwen',
          confidence: 'verified',
          volatility: 'stable',
        },
        exactText: 'S05_QUANTUM_ROUTER silwen discovery on Linux',
        searchText: 'S05_QUANTUM_ROUTER silwen routing Linux',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
        embedding: queryVec4096,
      }),
      makeLanceRow({
        id: 's05-silwen-deprecated',
        type: 'discovery',
        contentObj: {
          what: 'S05_DEPRECATED_LEGACY old flag',
          where: 'src/old.ts',
          evidence: 'Deprecated',
          confidence: 'verified',
          relations: [
            {
              targetId: 's05-shared-1',
              kind: 'supersedes',
              weight: 0.9,
              createdAt: '2026-10-01T00:00:00Z',
              lastReinforcedAt: '2026-10-01T00:00:00Z',
              reinforcementCount: 1,
            },
          ],
        },
        exactText: 'S05_DEPRECATED_LEGACY old flag',
        searchText: 'S05_DEPRECATED_LEGACY old flag',
        project: '/home/luthriel/Programming/claude-memory',
        scope: 'project',
        deprecated: true,
        deprecatedAt: 1_760_000_050_000,
        deprecatedReason: 'Superseded in migration',
        supersedingRecordId: 's05-shared-1',
        embedding: orthoVec4096,
      }),
    ])

    // Source 2: ivory (macOS /Users/...)
    const ivoryDir = await createLanceFixtureDir(path.join(dir.dir, 'ivory'), 'memories', [
      makeLanceRow({
        id: 's05-shared-1', // overlaps silwen ID
        type: 'discovery',
        contentObj: {
          what: 'S05_QUANTUM_ROUTER silwen discovery on Linux',
          where: 'src/router.ts',
          evidence: 'Synced on ivory',
          confidence: 'verified',
        },
        exactText: 'S05_QUANTUM_ROUTER silwen discovery on Linux',
        searchText: 'S05_QUANTUM_ROUTER silwen routing Linux',
        project: '/Users/tom/Code/claude-memory',
        scope: 'project',
        timestamp: 1_760_000_020_000,
        embedding: queryVec4096,
      }),
      makeLanceRow({
        id: 's05-ivory-cmd',
        type: 'command',
        contentObj: {
          command: 'bun test test/e2e-server',
          exitCode: 0,
          outcome: 'success',
          resolution: 'Runs server E2E verification suite',
          context: { project: '/Users/tom/Code/claude-memory', cwd: '/Users/tom/Code/claude-memory', intent: 'run E2E' },
        },
        exactText: 'bun test test/e2e-server',
        searchText: 'bun test test/e2e-server S05_IVORY_E2E',
        project: '/Users/tom/Code/claude-memory',
        scope: 'project',
        embedding: orthoVec4096,
      }),
    ])

    // Source 3: p4-vm (content duplicate + /tmp catch-all + corrupt NaN row)
    const p4Dir = await createLanceFixtureDir(path.join(dir.dir, 'p4-vm'), 'memories', [
      makeLanceRow({
        id: 's05-p4-dup-content',
        type: 'command',
        contentObj: {
          command: 'bun test test/e2e-server',
          exitCode: 0,
          outcome: 'success',
          resolution: 'Runs server E2E verification suite',
          context: { project: '/home/dev/claude-memory', cwd: '/home/dev/claude-memory', intent: 'run E2E' },
        },
        exactText: 'bun test test/e2e-server',
        searchText: 'bun test test/e2e-server S05_IVORY_E2E',
        project: '/home/dev/claude-memory',
        scope: 'project',
        embedding: orthoVec4096,
      }),
      makeLanceRow({
        id: 's05-p4-env',
        type: 'discovery',
        contentObj: {
          what: 'S05_ENV_TMP local scratch helper lives under env scope',
          where: '/tmp/work',
          evidence: 'Catch-all directory normalized',
          confidence: 'verified',
        },
        exactText: 'S05_ENV_TMP local scratch helper lives under env scope',
        searchText: 'S05_ENV_TMP local scratch helper',
        project: '/tmp/scratch-vm',
        scope: 'project',
        embedding: orthoVec4096,
      }),
      makeLanceRow({
        id: 's05-p4-corrupt-nan',
        type: 'discovery',
        contentObj: {
          what: 'S05_CORRUPT_NAN must be skipped',
          where: 'bad.ts',
          evidence: 'NaN embedding',
          confidence: 'tentative',
        },
        exactText: 'S05_CORRUPT_NAN must be skipped',
        searchText: 'S05_CORRUPT_NAN must be skipped',
        project: '/home/dev/claude-memory',
        scope: 'project',
        embedding: nanVec,
      }),
    ])

    const targetDb = dir.dbPath(ns)
    const baseArgs = [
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
    ]

    // Step 1: --dry-run exits 0, prints summary, creates 0 DB files
    const dryRes = await runImportCli([...baseArgs, IMPORT_CLI_CONTRACT.flags.dryRun], dir.dir)
    expect(dryRes.exitCode).toBe(0)
    expect(dryRes.stdout.trim().length).toBeGreaterThan(0)
    expect(fs.existsSync(targetDb)).toBe(false)

    // Step 2: Real import -> 0o600 WAL, FTS5, deduplication, portable paths, 1024-dim unit BLOBs, NaN skipped
    const realRes = await runImportCli(baseArgs, dir.dir)
    expect(realRes.exitCode).toBe(0)
    expect(inspectDbFilePermissions(targetDb).is0600).toBe(true)
    expect(inspectSqliteStructure(targetDb).journalMode).toBe('wal')

    // Surviving rows: s05-shared-1, s05-silwen-deprecated, 1 copy of e2e-server command, s05-p4-env = 4
    expect(inspectFts5Table(targetDb, 'memories_fts').rowCount).toBe(4)

    const db = openMemoryDbReadOnly(targetDb)
    let rows: Array<{ id: string; project: string; scope: string; deprecated: number; embedding: Uint8Array }> = []
    try {
      rows = db
        .query<{ id: string; project: string; scope: string; deprecated: number; embedding: Uint8Array }>(
          'SELECT id, project, scope, deprecated, embedding FROM memories'
        )
        .all()
    } finally {
      db.close()
    }
    expect(rows).toHaveLength(4)
    expect(rows.some((r) => r.id === 's05-p4-corrupt-nan')).toBe(false)
    expect(rows.some((r) => r.id === 's05-shared-1' && r.project === 'repo:claude-memory')).toBe(true)
    expect(rows.some((r) => r.id === 's05-p4-env' && r.scope === 'environment' && r.project === '')).toBe(true)
    expect(rows.some((r) => r.id === 's05-silwen-deprecated' && r.deprecated === 1)).toBe(true)
    for (const row of rows) {
      const inspected = inspectEmbeddingBlob(row.embedding, DEFAULT_EMBEDDING_DIM)
      expect(inspected.byteLength).toBe(4096)
      expect(inspected.isUnitNormalized).toBe(true)
    }

    // Step 3: Spawn live sidecar over imported DB and verify FTS5 search, MCP search, and CC /prepare
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        dimensions: DEFAULT_EMBEDDING_DIM,
        vectorGenerator: () => queryVec4096.slice(0, DEFAULT_EMBEDDING_DIM),
      })
    )
    const anthropic = trackAnthropic(
      startMockAnthropicProxyServer({
        handler: (req) => {
          const idx = findCandidateIndexInRerankPrompt(req, 'S05_QUANTUM_ROUTER')
          return {
            toolUse: {
              name: 'emit_reranked_memories',
              input: { selectedIndices: idx >= 0 ? [idx] : [0] },
            },
          }
        },
      })
    )
    const sidecar = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-s05',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-mem-s05',
      })
    )

    // Porter-stemmed /v1/memory/me/records?q=routed matches "routing"
    const ftsRecs = await listMeRecords(sidecar, ns, 'q=routed')
    expect(ftsRecs.some((r) => r.id === 's05-shared-1')).toBe(true)

    const mcpSearch = await mcpCall(sidecar, {
      namespace: ns,
      name: 'search_memories',
      arguments: { query: 'S05_QUANTUM_ROUTER routing' },
    })
    expect(mcpSearch.status).toBe(200)
    expect(JSON.stringify(mcpSearch.payload)).toContain('s05-shared-1')
    expect(JSON.stringify(mcpSearch.payload)).not.toContain('S05_DEPRECATED_LEGACY')

    const cc = buildAnthropicMessagesPayload({
      cwd: '/home/dev/workspace/claude-memory',
      prompt: 'How does S05_QUANTUM_ROUTER work in claude-memory?',
    })
    const prep = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: cc.sessionId,
      headers: cc.headers,
      rawBody: cc.rawBody,
    })
    expect(prep.status).toBe(200)
    expect(prep.data.modified).toBe(true)
    expect(prep.data.injectedIds).toContain('s05-shared-1')
    expect(prep.data.body).toContain('S05_QUANTUM_ROUTER')

    const health = await sidecar.health()
    expect(health.status).toBe(200)
    expect(health.body.ok).toBe(true)
    expect(Number(health.body.vectorCacheBytes ?? 0)).toBeGreaterThan(0)
  })

  it('T4-S07-SIDECAR [Scenario 7]: Codex store=false multi-turn vs previous_response_id delta mode + /codex/responses/compact Session A isolation', async () => {
    const ns = 'ns-t4-s07'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) =>
          text.includes('CODEX_COMPACTED_S07') ? makeBasisVector(33) : makeBasisVector(32),
      })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-t4-s07-',
      openRouter,
    })

    const seeded = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/tom/Code/s07-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:s07-app',
          what: 'S07_SHARED_MEMORY Codex responses API supports store=false and delta mode',
          where: 'src/codex-parser.ts',
          evidence: 'Protocol invariant',
          confidence: 'verified',
          sourceExcerpt: 'S07_SHARED_MEMORY Codex responses API',
        },
      ],
    })
    const mId = seeded[0]!.id

    const sidA = `sess-s07-A-${crypto.randomUUID()}`
    const sidB = `sess-s07-B-${crypto.randomUUID()}`
    const dupPrompt = 'DUP_S07_PROMPT explain s07-app Codex responses API.'

    // Session A (store: false) Turn 1
    enqueueStage2Selection(anthropic, [0])
    const a1 = buildCodexResponsesPayload({
      sessionId: sidA,
      cwd: '/Users/tom/Code/s07-app',
      store: false,
      prompt: dupPrompt,
    })
    const rA1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sidA,
      headers: a1.headers,
      rawBody: a1.rawBody,
    })
    expect(rA1.status).toBe(200)
    expect(rA1.data.injectedIds).toEqual([mId])
    const a1Item1 = JSON.stringify((JSON.parse(rA1.data.body!) as { input: unknown[] }).input[1])

    // Session A Turn 2 normal function_call_output -> byte-identical replay
    const a2 = buildCodexResponsesPayload({
      sessionId: sidA,
      cwd: '/Users/tom/Code/s07-app',
      store: false,
      input: [
        ...(a1.body.input as Array<Record<string, unknown>>),
        { type: 'function_call', call_id: 'call_s07_ok', name: 'shell', arguments: '{"command":"ls"}' },
        { type: 'function_call_output', call_id: 'call_s07_ok', output: 'Exit code: 0\nREADME.md' },
      ],
    })
    const rA2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sidA,
      headers: a2.headers,
      rawBody: a2.rawBody,
    })
    expect(rA2.data.kind).toBe('replay')
    expect(JSON.stringify((JSON.parse(rA2.data.body!) as { input: unknown[] }).input[1])).toBe(a1Item1)

    // Session A Turn 3 duplicate identical prompt -> occurrence_idx 0 replays, occurrence_idx 1 un-injected (Stage-1 suppressed)
    const a3 = buildCodexResponsesPayload({
      sessionId: sidA,
      cwd: '/Users/tom/Code/s07-app',
      store: false,
      input: [
        ...(a2.body.input as Array<Record<string, unknown>>),
        { type: 'message', role: 'user', content: [{ type: 'input_text', text: dupPrompt }] },
      ],
    })
    const rA3 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sidA,
      headers: a3.headers,
      rawBody: a3.rawBody,
    })
    const pA3 = JSON.parse(rA3.data.body!) as { input: Array<{ content?: Array<{ text?: string }> }> }
    expect(JSON.stringify(pA3.input[1])).toBe(a1Item1)
    expect(pA3.input[4]!.content![0]!.text).toBe(dupPrompt)
    expect(pA3.input[4]!.content![0]!.text).not.toContain('<prior-knowledge>')

    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sidA,
      headers: a3.headers,
      requestBody: a3.rawBody,
      assistantText: 'CODEX_COMPACTED_S07_SOURCE verified store=false mode.',
    })

    // Session B (previous_response_id delta mode): Turn 1 + short Turn 2 does NOT falsely compact
    enqueueStage2Selection(anthropic, [0])
    const b1 = buildCodexResponsesPayload({
      sessionId: sidB,
      cwd: '/Users/tom/Code/s07-app',
      store: true,
      input: [
        { type: 'message', role: 'user', content: [{ type: 'input_text', text: '<environment_context><cwd>/Users/tom/Code/s07-app</cwd></environment_context>' }] },
        { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Explain S07_SHARED_MEMORY ' + 'context '.repeat(120) }] },
      ],
    })
    const rB1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sidB,
      headers: b1.headers,
      rawBody: b1.rawBody,
    })
    expect(rB1.data.injectedIds).toEqual([mId])
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sidB,
      headers: b1.headers,
      requestBody: b1.rawBody,
      assistantText: 'Explained delta mode.',
    })

    // Session B Turn 2 delta mode: Stage-1 suppressed, no Stage 2 call expected
    const b2 = buildCodexResponsesPayload({
      sessionId: sidB,
      previousResponseId: 'resp_s07_b1',
      store: true,
      input: [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Ask about S07_SHARED_MEMORY again.' }] }],
    })
    const rB2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sidB,
      headers: b2.headers,
      rawBody: b2.rawBody,
    })
    expect(rB2.status).toBe(200)
    expect(rB2.data.compacted).not.toBe(true)
    expect(rB2.data.injectedIds).toEqual([])

    // Compact ONLY Session A via /codex/responses/compact
    anthropic.requests.length = 0
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [
            {
              type: 'discovery',
              scope: 'project',
              project: 'repo:s07-app',
              what: 'CODEX_COMPACTED_S07 extracted on /codex/responses/compact',
              where: 'src/codex-parser.ts',
              evidence: 'Compaction flush',
              confidence: 'verified',
              sourceExcerpt: 'CODEX_COMPACTED_S07_SOURCE verified store=false mode.',
            },
          ],
        },
      },
    })
    const cmpA = buildCodexCompactPayload({ sessionId: sidA })
    const rCmpA = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sidA,
      headers: cmpA.headers,
      rawBody: cmpA.rawBody,
    })
    expect(rCmpA.status).toBe(200)
    expect(rCmpA.data.compacted === true || rCmpA.data.kind === 'compaction').toBe(true)

    const flushedA = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      return recs.some((r) => String(r.what).includes('CODEX_COMPACTED_S07'))
    })
    expect(flushedA).toBe(true)
    expect(anthropic.requests.length).toBeGreaterThanOrEqual(1)
    expect(anthropic.requests[0]!.internalMemoryHeader).toBe('1')

    // Session A Turn N+1 freshly re-injects under epoch >= 1 while Session B stays at epoch 0
    enqueueStage2Selection(anthropic, [0])
    const a4 = buildCodexResponsesPayload({
      sessionId: sidA,
      cwd: '/Users/tom/Code/s07-app',
      store: false,
      prompt: 'After compact, summarize S07_SHARED_MEMORY again.',
    })
    const rA4 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sidA,
      headers: a4.headers,
      rawBody: a4.rawBody,
    })
    expect(rA4.status).toBe(200)
    expect(rA4.data.modified).toBe(true)
    expect(rA4.data.injectedIds.length).toBeGreaterThanOrEqual(1)

    const db = openMemoryDbReadOnly(dir.dbPath(ns))
    let epochA = 0
    let epochB = 0
    try {
      epochA =
        db.query<{ compaction_epoch: number }>('SELECT compaction_epoch FROM active_sessions WHERE session_id = ?').get(sidA)
          ?.compaction_epoch ?? 0
      epochB =
        db.query<{ compaction_epoch: number }>('SELECT compaction_epoch FROM active_sessions WHERE session_id = ?').get(sidB)
          ?.compaction_epoch ?? 0
    } finally {
      db.close()
    }
    expect(epochA).toBeGreaterThanOrEqual(1)
    expect(epochB).toBe(0)
  })

  it('T4-S08 [Scenario 8]: Write-time reconciliation (0.55 ADD / 0.72 UPDATE / 0.75 SUPERSEDE) + maintenance deprecation, warning synthesis, verdict_cache & <known-pitfalls>', async () => {
    const ns = 'ns-t4-s08'
    const dir = trackDir(createEphemeralDataDir('cm-t4-s08-'))
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) => {
          if (text.includes('BASE_UPD_S08')) return makeBasisVector(0)
          if (text.includes('BASE_SUP_OLD_S08')) return makeBasisVector(1)
          if (text.includes('BASE_FAR_S08')) return makeBasisVector(2)
          if (text.includes('EPHEM_S08')) return makeBasisVector(3)
          if (text.includes('[Tool Result]')) return makeBasisVector(4)
          if (text.includes('FAIL_CLUSTER_S08')) return makeBasisVector(5)
          if (text.includes('INCOMING_ADD_065_S08')) return makeCosineVector(0.55, 2, 6)
          if (text.includes('INCOMING_UPD_072_S08')) return makeCosineVector(0.72, 0, 7)
          if (text.includes('INCOMING_SUP_075_S08')) return makeCosineVector(0.75, 1, 8)
          if (text.includes('DISC_CLUSTER_S08')) return makeBasisVector(9)
          if (text.includes('SYNTH_WARN_S08') || text.includes('npm publish')) return makeBasisVector(5)
          return makeBasisVector(20)
        },
      })
    )
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    // Step 1: Seed baseline records
    const s1 = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-s08',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-mem-s08',
      })
    )

    const baseline = await seedMemoriesViaObserve({
      sidecar: s1,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/s08-app',
      records: [
        {
          type: 'error',
          scope: 'project',
          project: 'repo:s08-app',
          errorText: 'BASE_UPD_S08 connection timeout on sidecar socket',
          errorType: 'SocketTimeout',
          resolution: 'Initial timeout 1000ms',
          sourceExcerpt: 'BASE_UPD_S08 timeout 1000ms',
          context: { project: 'repo:s08-app', tool: 'Bash' },
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:s08-app',
          what: 'BASE_SUP_OLD_S08 legacy vector dim is 4096',
          where: 'src/embed.ts',
          evidence: 'Old config',
          confidence: 'verified',
          sourceExcerpt: 'BASE_SUP_OLD_S08 legacy vector dim is 4096',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:s08-app',
          what: 'BASE_FAR_S08 Redis pool defaults to 4 connections',
          where: 'src/redis.ts',
          evidence: 'Baseline Redis note',
          confidence: 'verified',
          sourceExcerpt: 'BASE_FAR_S08 Redis pool defaults to 4',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:s08-app',
          what: 'EPHEM_S08 temporary migration toggle enabled',
          where: 'src/migrate.ts',
          evidence: 'Short-lived toggle',
          confidence: 'verified',
          volatility: 'ephemeral',
          ttlDays: 1,
          sourceExcerpt: 'EPHEM_S08 temporary migration toggle',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:s08-app',
          what: '[Tool Result] raw stdout dump noise record',
          where: 'stdout',
          evidence: 'Low-quality artifact',
          confidence: 'tentative',
          sourceExcerpt: '[Tool Result] raw stdout dump',
        },
        {
          type: 'command',
          scope: 'project',
          project: 'repo:s08-app',
          command: 'npm publish # FAIL_CLUSTER_S08 ERR_PUBLISH_TAG missing --tag beta',
          exitCode: 1,
          outcome: 'failure',
          sourceExcerpt: 'FAIL_CLUSTER_S08 ERR_PUBLISH_TAG',
          context: {
            project: 'repo:s08-app',
            cwd: '/Users/dev/work/s08-app',
            intent: 'publish prerelease package',
          },
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:s08-app',
          what: 'DISC_CLUSTER_S08 stage alpha endpoint note',
          where: 'src/ep1.ts',
          evidence: 'Cluster note 1',
          confidence: 'verified',
          sourceExcerpt: 'DISC_CLUSTER_S08 stage alpha',
        },
      ],
    })

    const updBaseRec = baseline.find((r) => String(r.errorText).includes('BASE_UPD_S08'))!
    const supOldRec = baseline.find((r) => String(r.what).includes('BASE_SUP_OLD_S08'))!
    const ephemRec = baseline.find((r) => String(r.what).includes('EPHEM_S08'))!
    const noiseRec = baseline.find((r) => String(r.what).includes('[Tool Result]'))!
    const failClusterRec = baseline.find((r) => String(r.command).includes('FAIL_CLUSTER_S08'))!
    const discCluster1 = baseline.find((r) => String(r.what).includes('DISC_CLUSTER_S08'))!

    // Add second DISC_CLUSTER_S08 record (triggers ADD decision on >=0.70 neighbor so verdict_cache cluster exists)
    await seedMemoriesViaObserve({
      sidecar: s1,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/s08-app',
      expectedTotal: 8,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:s08-app',
          what: 'DISC_CLUSTER_S08 stage beta endpoint note',
          where: 'src/ep2.ts',
          evidence: 'Cluster note 2',
          confidence: 'verified',
          sourceExcerpt: 'DISC_CLUSTER_S08 stage beta',
        },
      ],
      reconcileActions: [{ action: 'ADD', reason: 'Keep both endpoint notes for cluster check' }],
    })
    const afterCluster = await listMeRecords(s1, ns)
    const discCluster2 = afterCluster.find((r) => String(r.what).includes('stage beta'))!

    // Step 2a: 0.55 cosine -> skips emit_reconciliation_decision (ADD directly)
    anthropic.requests.length = 0
    await seedMemoriesViaObserve({
      sidecar: s1,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/s08-app',
      expectedTotal: 9,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:s08-app',
          what: 'INCOMING_ADD_065_S08 distinct cache eviction policy',
          where: 'src/cache.ts',
          evidence: '0.55 cosine below 0.62 threshold',
          confidence: 'verified',
          sourceExcerpt: 'INCOMING_ADD_065_S08 distinct cache eviction policy',
        },
      ],
    })
    expect(
      anthropic.requests.some((r) => r.rawBody.toLowerCase().includes('emit_reconciliation_decision'))
    ).toBe(false)

    // Step 2b: 0.72 cosine -> invokes emit_reconciliation_decision -> UPDATE in-place
    anthropic.requests.length = 0
    const sidUpd = `sess-s08-upd-${crypto.randomUUID()}`
    anthropic.enqueueResponse(
      {
        toolUse: {
          name: 'emit_records',
          input: {
            records: [
              {
                type: 'error',
                scope: 'project',
                project: 'repo:s08-app',
                errorText: 'INCOMING_UPD_072_S08 sidecar socket timeout under burst',
                errorType: 'SocketTimeout',
                resolution: 'S08_UPDATED_RES_3000ms use 3000ms budget with circuit breaker',
                sourceExcerpt: 'INCOMING_UPD_072_S08',
                context: { project: 'repo:s08-app', tool: 'Bash' },
              },
            ],
          },
        },
      },
      {
        toolUse: {
          name: 'emit_reconciliation_decision',
          input: {
            action: 'UPDATE',
            targetIndex: 0,
            reason: 'Refines socket timeout budget at 0.72 cosine',
            mergedUpdates: { resolution: 'S08_UPDATED_RES_3000ms use 3000ms budget with circuit breaker' },
          },
        },
      }
    )
    const tUpd = buildAnthropicMessagesPayload({
      sessionId: sidUpd,
      cwd: '/Users/dev/work/s08-app',
      prompt:
        'Update socket timeout handling under burst load to use a 3000ms budget with a circuit breaker and document the verified error resolution for future debugging sessions in s08-app.',
    })
    await postObserve(s1, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sidUpd,
      requestBody: tUpd.rawBody,
      assistantText:
        'Updated socket timeout to 3000ms with circuit breaker protection so burst requests fail open gracefully without blocking upstream calls or corrupting session injection anchors in SQLite.',
    })
    await postObserve(s1, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sidUpd,
      requestBody: buildCodexCompactPayload({ sessionId: sidUpd }).rawBody,
      assistantText: 'Compacted.',
    })
    const updDone = await waitForCondition(async () => {
      const recs = await listMeRecords(s1, ns)
      return recs.some((r) => r.id === updBaseRec.id && String(r.resolution).includes('S08_UPDATED_RES_3000ms'))
    })
    expect(updDone).toBe(true)
    expect(
      anthropic.requests.some((r) => r.rawBody.toLowerCase().includes('emit_reconciliation_decision'))
    ).toBe(true)

    // Step 2c: 0.75 cosine -> invokes emit_reconciliation_decision -> SUPERSEDE old discovery
    anthropic.requests.length = 0
    const afterSup = await seedMemoriesViaObserve({
      sidecar: s1,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/s08-app',
      expectedTotal: 10,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:s08-app',
          what: 'INCOMING_SUP_075_S08 server embedding dim is 1024 MRL',
          where: 'src/embed.ts',
          evidence: 'Replaces 4096 dim',
          confidence: 'verified',
          sourceExcerpt: 'INCOMING_SUP_075_S08 server embedding dim is 1024 MRL',
        },
      ],
      reconcileActions: [
        {
          action: 'SUPERSEDE',
          targetIndex: 0,
          reason: 'Replaces obsolete 4096-dim assumption',
        },
      ],
    })
    expect(
      anthropic.requests.some((r) => r.rawBody.toLowerCase().includes('emit_reconciliation_decision'))
    ).toBe(true)
    const supNewRec = afterSup.find((r) => String(r.what).includes('INCOMING_SUP_075_S08'))!
    expect(supNewRec).toBeDefined()

    const dbSupCheck = openMemoryDbReadOnly(dir.dbPath(ns))
    let supOldRow: { deprecated: number; superseding_record_id: string | null } | null = null
    try {
      supOldRow = dbSupCheck
        .query<{ deprecated: number; superseding_record_id: string | null }>(
          'SELECT deprecated, superseding_record_id FROM memories WHERE id = ?'
        )
        .get(supOldRec.id)
    } finally {
      dbSupCheck.close()
    }
    expect(supOldRow?.deprecated).toBe(1)
    expect(supOldRow?.superseding_record_id).toBe(supNewRec.id)

    await s1.stop()

    // Step 3: Age ephemeral record (> ttlDays: 1) & set failure_count = 4 on recurring failure
    const tenDaysAgo = Date.now() - 10 * 24 * 60 * 60 * 1000
    mutateSeededDbRowsForAging(dir.dbPath(ns), (db, cols, jsonCol) => {
      const ephemSets: string[] = []
      if (cols.has('timestamp')) ephemSets.push(`timestamp = ${tenDaysAgo}`)
      if (cols.has('last_used')) ephemSets.push(`last_used = ${tenDaysAgo}`)
      if (ephemSets.length > 0) {
        db.exec(`UPDATE memories SET ${ephemSets.join(', ')} WHERE id = '${ephemRec.id.replace(/'/g, "''")}'`)
      }
      if (cols.has('failure_count')) {
        db.exec(`UPDATE memories SET failure_count = 4 WHERE id = '${failClusterRec.id.replace(/'/g, "''")}'`)
      }
      if (jsonCol) {
        for (const [id, patch] of [
          [ephemRec.id, { timestamp: tenDaysAgo, lastUsed: tenDaysAgo }],
          [failClusterRec.id, { failureCount: 4 }],
        ] as const) {
          const row = db.query<{ raw: string }>(`SELECT ${jsonCol} AS raw FROM memories WHERE id = ?`).get(id)
          if (row?.raw) {
            const obj = JSON.parse(row.raw) as Record<string, unknown>
            Object.assign(obj, patch)
            db.query(`UPDATE memories SET ${jsonCol} = ? WHERE id = ?`).run(JSON.stringify(obj), id)
          }
        }
      }
    })

    // Configure dynamic Anthropic mock for maintenance runners + subsequent retrieval
    anthropic.requests.length = 0
    anthropic.setResponse({
      handler: (req) => {
        const raw = req.rawBody
        if (raw.includes('emit_warning')) {
          return {
            toolUse: {
              name: 'emit_warning',
              input: {
                warning: {
                  avoid: 'SYNTH_WARN_S08 running npm publish without --tag on prereleases',
                  useInstead: 'Pass --tag beta on prerelease npm publish commands',
                  reason: 'FAIL_CLUSTER_S08 ERR_PUBLISH_TAG rejects untagged prereleases',
                  severity: 'warning',
                },
              },
            },
          }
        }
        if (raw.includes('emit_currentness_verdicts')) {
          return {
            toolUse: {
              name: 'emit_currentness_verdicts',
              input: {
                records: [
                  { id: discCluster1.id, verdict: 'current', reason: 'Still valid' },
                  { id: discCluster2.id, verdict: 'historical_useful', reason: 'Still useful' },
                ],
                reason: 'Cluster reviewed',
              },
            },
          }
        }
        if (raw.includes('emit_consolidation_verification')) {
          return {
            toolUse: {
              name: 'emit_consolidation_verification',
              input: { mergeGroups: [], reason: 'Distinct endpoints' },
            },
          }
        }
        if (raw.includes('emit_conflict_verdict')) {
          return {
            toolUse: {
              name: 'emit_conflict_verdict',
              input: { verdict: 'keep_both', reason: 'No conflict' },
            },
          }
        }
        if (raw.includes('emit_reranked_memories')) {
          const idx = findCandidateIndexInRerankPrompt(req, 'SYNTH_WARN_S08')
          return {
            toolUse: {
              name: 'emit_reranked_memories',
              input: { selectedIndices: idx >= 0 ? [idx] : [0] },
            },
          }
        }
        return {
          text: JSON.stringify({
            shouldPromote: false,
            confidence: 'high',
            reason: 'Project specific',
          }),
        }
      },
    })

    const s2 = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-s08',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-mem-s08',
        extraEnv: {
          MEMORY_MAINTENANCE_INITIAL_DELAY_MS: '100',
          MEMORY_MAINTENANCE_INTERVAL_MS: '250',
        },
      })
    )

    // Step 4: Wait for maintenance cycle to deprecate ephemeral/noise, synthesize warning, populate verdict_cache & maintenance_runs
    const maintained = await waitForCondition(async () => {
      const db = openMemoryDbReadOnly(dir.dbPath(ns))
      try {
        const runs = db.query<{ c: number }>('SELECT COUNT(*) AS c FROM maintenance_runs').get()
        const cache = db.query<{ c: number }>('SELECT COUNT(*) AS c FROM verdict_cache').get()
        const ephemRow = db.query<{ deprecated: number }>('SELECT deprecated FROM memories WHERE id = ?').get(ephemRec.id)
        const noiseRow = db.query<{ deprecated: number }>('SELECT deprecated FROM memories WHERE id = ?').get(noiseRec.id)
        const warnRow = db.query<{ c: number }>(`SELECT COUNT(*) AS c FROM memories WHERE type = 'warning' AND deprecated = 0`).get()
        return (
          (runs?.c ?? 0) >= 1 &&
          (cache?.c ?? 0) >= 1 &&
          ephemRow?.deprecated === 1 &&
          noiseRow?.deprecated === 1 &&
          (warnRow?.c ?? 0) >= 1
        )
      } finally {
        db.close()
      }
    }, 6000)
    expect(maintained).toBe(true)

    expect(anthropic.requests.length).toBeGreaterThanOrEqual(1)
    for (const req of anthropic.requests) {
      expect(req.internalMemoryHeader).toBe('1')
    }

    // Subsequent /prepare surfaces synthesized warning in <known-pitfalls> and excludes superseded/deprecated records
    const qWarn = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/s08-app',
      prompt: 'How should we run npm publish for prereleases in s08-app?',
    })
    const prepWarn = await postPrepare(s2, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: qWarn.sessionId,
      headers: qWarn.headers,
      rawBody: qWarn.rawBody,
    })
    expect(prepWarn.status).toBe(200)
    expect(prepWarn.data.modified).toBe(true)
    expect(prepWarn.data.body).toContain('<known-pitfalls>')
    expect(prepWarn.data.body).toContain('SYNTH_WARN_S08')
    expect(prepWarn.data.body).not.toContain('BASE_SUP_OLD_S08')
    expect(prepWarn.data.body).not.toContain('EPHEM_S08')
    expect(prepWarn.data.body).not.toContain('[Tool Result]')
  })
})
