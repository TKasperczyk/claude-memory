import crypto from 'node:crypto'
import { afterEach, describe, expect, it } from 'bun:test'
import { Database } from 'bun:sqlite'
import {
  DEFAULT_EMBEDDING_DIM,
  buildAnthropicFailedBashTurn,
  buildAnthropicMessagesPayload,
  buildCodexCompactPayload,
  buildCodexResponsesPayload,
  cleanupAllEphemeralDirs,
  computeAnthropicPrefixHash,
  countCacheBreakpoints,
  createEphemeralDataDir,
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
    const s = activeSidecars.pop()!
    await s.stop()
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
// Deterministic 1024-dim Normalized Vector Helpers
// ---------------------------------------------------------------------------

function makeBasisVector(index: number, dims = DEFAULT_EMBEDDING_DIM): number[] {
  const vec = new Array<number>(dims).fill(0)
  vec[((index % dims) + dims) % dims] = 1
  return vec
}

/**
 * Produces an exact L2-normalized vector whose cosine similarity with
 * `makeBasisVector(baseDim, dims)` equals `targetCosine` (in [-1, 1]).
 */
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

// ---------------------------------------------------------------------------
// Opaque-Box Sidecar Wire & Seeding Helpers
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

async function startFixtureSidecar(opts: {
  prefix: string
  openRouter?: MockOpenRouterServer
  anthropic?: MockAnthropicProxyServer
  extraEnv?: Record<string, string>
  openRouterApiKey?: string
} = { prefix: 'cm-m2-' }): Promise<{
  dir: EphemeralDataDir
  openRouter: MockOpenRouterServer
  anthropic: MockAnthropicProxyServer
  sidecar: SidecarHandle
}> {
  const dir = trackDir(createEphemeralDataDir(opts.prefix))
  const openRouter = opts.openRouter ?? trackOpenRouter(startMockOpenRouterServer())
  const anthropic = opts.anthropic ?? trackAnthropic(startMockAnthropicProxyServer())
  const sidecar = trackSidecar(
    await spawnSidecar({
      transport: 'tcp',
      dataDir: dir.dir,
      openRouterBaseUrl: openRouter.baseUrl,
      openRouterApiKey: opts.openRouterApiKey ?? 'sk-or-e2e-default',
      aiProxyInternalUrl: anthropic.url,
      memoryProxyApiKey: 'ap-mem-e2e-default',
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
    mode?: 'full' | 'replay_only' | 'compaction'
    requestStartMs?: number
    retrievalBudgetMs?: number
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
    mode: opts.mode,
    requestStartMs: opts.requestStartMs,
    retrievalBudgetMs: opts.retrievalBudgetMs,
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
  // Raw wire protocol returns 200 on modified and 204 on unmodified; assert wire status invariant here.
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
    requestBody?: string
    assistantText?: string
    isCompaction?: boolean
    toolCalls?: Array<{ id?: string; name: string; input: unknown }>
    usage?: { input?: number; output?: number; cache_read?: number; cache_creation?: number }
    userId?: string
    headers?: Record<string, string>
    openRouterApiKey?: string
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

  const assistantText = opts.assistantText ?? ''
  const isCompactObserve =
    opts.isCompaction === true ||
    opts.path === '/codex/responses/compact' ||
    Object.keys(opts.headers ?? {}).some((k) => {
      const lower = k.toLowerCase()
      return lower === 'x-cc-compaction-request' || lower === 'x-claude-code-compaction'
    })
  const observedAssistantText =
    !isCompactObserve && assistantText.trim().length > 0 && assistantText.length < 420
      ? `${assistantText}\n\nVerified technical session context: confirmed SQLite WAL concurrency, PRAGMA busy_timeout handling, FTS5 porter unicode61 indexing, 1024-dim MRL vector normalization, deterministic prompt anchor replay, strict per-namespace file isolation, topic suppression windows, write-time semantic reconciliation, and compaction checkpoint extraction thresholds across multi-turn Claude Code and Codex client sessions in this repository.`
      : assistantText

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
      ...(opts.isCompaction !== undefined ? { isCompaction: opts.isCompaction } : {}),
      ...(opts.requestBody !== undefined ? { requestBody: opts.requestBody } : {}),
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
  userId = '1'
): Promise<StoredRecordSummary[]> {
  const suffix = query ? `?${query}` : ''
  const res = await sidecar.requestJson<unknown>(`/v1/memory/me/records${suffix}`, {
    headers: {
      'x-memory-user-id': userId,
      'x-memory-namespace': namespace,
      'x-memory-enabled': '1',
    },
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

async function waitForCondition(
  predicate: () => Promise<boolean>,
  timeoutMs = 5000,
  intervalMs = 40
): Promise<boolean> {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (await predicate()) return true
    await Bun.sleep(intervalMs)
  }
  return await predicate()
}

/**
 * Seeds memories into a namespace exclusively via opaque-box HTTP endpoints:
 * POST /v1/memory/observe + compaction flush, polling GET /v1/memory/me/records
 * until at least `expectedTotal` records exist.
 */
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
  reconcileActions?: Array<{ action: 'ADD' | 'NOOP' | 'UPDATE' | 'SUPERSEDE'; targetIndex?: number; reason: string; mergedUpdates?: Record<string, unknown> }>
}): Promise<StoredRecordSummary[]> {
  const baseline = await listMeRecords(opts.sidecar, opts.namespace)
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
    'Diagnose and document the solution we just verified in this repository including exact database pragmas, command flags, error signatures, and architectural constraints.'
  const baseAssistantText =
    opts.assistantText ??
    'Verified the fix and recorded the technical constraint for future sessions, confirming SQLite WAL mode, busy_timeout handling, FTS5 indexing, embedding dimensionality, and cache-safe prompt replay invariants across multi-turn conversations.'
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
    requestBody: turn.rawBody,
    assistantText,
  })
  expect(obsRes.status).toBe(202)

  // Flush extraction deterministically via Codex compact signal on a separate or same session
  const compact = buildCodexCompactPayload({ sessionId })
  const compactObs = await postObserve(opts.sidecar, {
    namespace: opts.namespace,
    provider: 'openai',
    path: '/codex/responses/compact',
    sessionId,
    headers: compact.headers,
    requestBody: compact.rawBody,
    assistantText: 'Compacted session summary.',
  })
  expect(compactObs.status).toBe(202)

  let latest: StoredRecordSummary[] = []
  const ok = await waitForCondition(async () => {
    latest = await listMeRecords(opts.sidecar, opts.namespace)
    return latest.length >= expectedTotal
  }, 6000)
  expect(ok).toBe(true)
  return latest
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

function extractTextFromRequest(req: CapturedAnthropicRequest): string {
  return JSON.stringify({
    system: req.system,
    messages: req.messages,
  })
}

/**
 * Helper used solely in F12 aged-maintenance tests after seeding rows via
 * opaque-box /v1/memory/observe, allowing deterministic back-dating of timestamps
 * and counters without waiting 14–90 days in real time.
 */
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

// ===========================================================================
// F5: Claude Code (/v1/messages) Request-Body Analysis (10 tests: 5 T1 + 5 T2)
// ===========================================================================

describe('F5: Claude Code (/v1/messages) Request-Body Analysis', () => {
  it('F5-T1-01: main CC /v1/messages with x-app=cli, user-agent=claude-cli/*, stream=true, tools[] classifies as prompt and injects <prior-knowledge>', async () => {
    const ns = 'ns-f5-t1-01'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(0),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f5-101-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/alice/code/my-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:my-app',
          what: 'Use WAL journal mode with busy_timeout=5000 for SQLite concurrency',
          where: 'src/db.ts',
          evidence: 'Verified under concurrent worker requests',
          confidence: 'verified',
          sourceExcerpt: 'WAL journal mode with busy_timeout=5000 prevents lock errors',
        },
      ],
    })

    openRouter.requests.length = 0
    anthropic.requests.length = 0
    enqueueStage2Selection(anthropic, [0])

    const payload = buildAnthropicMessagesPayload({
      cwd: '/Users/alice/code/my-app',
      prompt: 'How should we configure SQLite concurrency in src/db.ts?',
    })

    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: payload.sessionId,
      headers: payload.headers,
      rawBody: payload.rawBody,
    })

    expect(res.status).toBe(200)
    expect(res.data.kind).toBe('prompt')
    expect(res.data.modified).toBe(true)
    expect(res.data.injectedCount).toBe(1)
    expect(res.data.injectedIds).toHaveLength(1)
    expect(res.data.body).toBeDefined()
    expect(res.data.body!).toContain('<prior-knowledge>')
    expect(res.data.body!).toContain('WAL journal mode')
  })

  it('F5-T1-02: extracts session ID solely from body.metadata.user_id JSON string when x-claude-code-session-id header is absent and replays Turn 2', async () => {
    const ns = 'ns-f5-t1-02'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(1),
      })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f5-102-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/alice/code/meta-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:meta-app',
          what: 'Always pass --frozen-lockfile in CI builds for meta-app',
          where: '.github/workflows/ci.yml',
          evidence: 'CI fails otherwise',
          confidence: 'verified',
          sourceExcerpt: 'Always pass --frozen-lockfile in CI builds',
        },
      ],
    })

    enqueueStage2Selection(anthropic, [0])
    const metaSessionId = `sess-meta-only-${crypto.randomUUID()}`
    const turn1 = buildAnthropicMessagesPayload({
      sessionId: metaSessionId,
      cwd: '/Users/alice/code/meta-app',
      prompt: 'Which pnpm flag does meta-app require in CI builds?',
    })
    const headersWithoutSession = { ...turn1.headers }
    delete headersWithoutSession['x-claude-code-session-id']

    const res1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: metaSessionId,
      headers: headersWithoutSession,
      rawBody: turn1.rawBody,
    })

    expect(res1.status).toBe(200)
    expect(res1.data.kind).toBe('prompt')
    expect(res1.data.modified).toBe(true)
    expect(res1.data.body).toContain('<prior-knowledge>')

    // Verify session_injections persisted with metaSessionId
    const db = openMemoryDbReadOnly(dir.dbPath(ns))
    try {
      const rows = db
        .query<{ session_id: string }>('SELECT session_id FROM session_injections WHERE session_id = ?')
        .all(metaSessionId)
      expect(rows.length).toBeGreaterThanOrEqual(1)
    } finally {
      db.close()
    }

    // Turn 2 tool continuation without x-claude-code-session-id header replays Turn 1's injection
    const turn2 = buildAnthropicMessagesPayload({
      sessionId: metaSessionId,
      cwd: '/Users/alice/code/meta-app',
      messages: [
        ...(turn1.body.messages as Array<Record<string, unknown>>),
        {
          role: 'assistant',
          content: [{ type: 'tool_use', id: 'toolu_read_1', name: 'Read', input: { path: 'ci.yml' } }],
        },
        {
          role: 'user',
          content: [{ type: 'tool_result', tool_use_id: 'toolu_read_1', is_error: false, content: 'ok' }],
        },
      ],
    })
    const res2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: metaSessionId,
      headers: headersWithoutSession,
      rawBody: turn2.rawBody,
    })
    expect(res2.status).toBe(200)
    expect(res2.data.kind).toBe('replay')
    expect(res2.data.modified).toBe(true)
    const parsed2 = JSON.parse(res2.data.body!) as { messages: Array<{ content: Array<{ text?: string }> }> }
    expect(parsed2.messages[0].content[0].text).toContain('<prior-knowledge>')
  })

  it('F5-T1-03: classifies human prompt as prompt, normal tool_result as replay (0 LLM/embed), and failed Bash tool_result as failure', async () => {
    const ns = 'ns-f5-t1-03'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(2),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f5-103-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/alice/code/cls-app',
      records: [
        {
          type: 'error',
          scope: 'project',
          project: 'repo:cls-app',
          errorText: 'SQLITE_BUSY: database is locked during migration',
          errorType: 'SQLITE_BUSY',
          resolution: 'Set PRAGMA busy_timeout = 5000 before opening transaction',
          sourceExcerpt: 'SQLITE_BUSY: database is locked -> Set PRAGMA busy_timeout = 5000',
          context: { project: 'repo:cls-app', tool: 'Bash' },
        },
      ],
    })

    // 1. Human prompt -> 'prompt'
    enqueueStage2Selection(anthropic, [0])
    const sid = `sess-cls-${crypto.randomUUID()}`
    const p1 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/alice/code/cls-app',
      prompt: 'How do we prevent database lock issues during migration?',
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: p1.headers,
      rawBody: p1.rawBody,
    })
    expect(r1.status).toBe(200)
    expect(r1.data.kind).toBe('prompt')

    // 2. Normal tool_result -> 'replay' with 0 OpenRouter & 0 Anthropic calls
    const orBeforeReplay = openRouter.requests.length
    const antBeforeReplay = anthropic.requests.length
    const p2 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/alice/code/cls-app',
      messages: [
        ...(p1.body.messages as Array<Record<string, unknown>>),
        {
          role: 'assistant',
          content: [{ type: 'tool_use', id: 'toolu_ok_1', name: 'Bash', input: { command: 'ls' } }],
        },
        {
          role: 'user',
          content: [{ type: 'tool_result', tool_use_id: 'toolu_ok_1', is_error: false, content: 'README.md' }],
        },
      ],
    })
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: p2.headers,
      rawBody: p2.rawBody,
    })
    expect(r2.status).toBe(200)
    expect(r2.data.kind).toBe('replay')
    expect(openRouter.requests.length).toBe(orBeforeReplay)
    expect(anthropic.requests.length).toBe(antBeforeReplay)

    // 3. Failed Bash tool_result -> 'failure' with 0 OpenRouter & 0 Anthropic calls
    const p3 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/alice/code/cls-app',
      messages: [
        ...(p2.body.messages as Array<Record<string, unknown>>),
        ...buildAnthropicFailedBashTurn({
          toolUseId: 'toolu_fail_1',
          command: 'bun run migrate',
          errorOutput: 'Exit code 1\nSQLITE_BUSY: database is locked during migration',
        }),
      ],
    })
    const r3 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: p3.headers,
      rawBody: p3.rawBody,
    })
    expect(r3.status).toBe(200)
    expect(r3.data.kind).toBe('failure')
    expect(openRouter.requests.length).toBe(orBeforeReplay)
    expect(anthropic.requests.length).toBe(antBeforeReplay)
  })

  it('F5-T1-04: 6-turn CC conversation extracts at most the last 4 turns into Stage-2 Haiku RECENT_CONTEXT, omitting turns 1-2', async () => {
    const ns = 'ns-f5-t1-04'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(3),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f5-104-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/alice/code/ctx-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:ctx-app',
          what: 'Use bun test --filter for targeted runs in ctx-app',
          where: 'package.json',
          evidence: 'Faster than full suite',
          confidence: 'verified',
          sourceExcerpt: 'Use bun test --filter for targeted runs',
        },
      ],
    })

    anthropic.requests.length = 0
    enqueueStage2Selection(anthropic, [0])

    const messages: Array<Record<string, unknown>> = [
      { role: 'user', content: [{ type: 'text', text: 'TURN_ONE_UNIQUE_MARKER' }] },
      { role: 'assistant', content: [{ type: 'text', text: 'Reply one' }] },
      { role: 'user', content: [{ type: 'text', text: 'TURN_TWO_UNIQUE_MARKER' }] },
      { role: 'assistant', content: [{ type: 'text', text: 'Reply two' }] },
      { role: 'user', content: [{ type: 'text', text: 'TURN_THREE_UNIQUE_MARKER' }] },
      { role: 'assistant', content: [{ type: 'text', text: 'Reply three' }] },
      { role: 'user', content: [{ type: 'text', text: 'TURN_FOUR_UNIQUE_MARKER' }] },
      { role: 'assistant', content: [{ type: 'text', text: 'Reply four' }] },
      { role: 'user', content: [{ type: 'text', text: 'TURN_FIVE_UNIQUE_MARKER' }] },
      { role: 'assistant', content: [{ type: 'text', text: 'Reply five' }] },
      { role: 'user', content: [{ type: 'text', text: 'How do we run targeted tests in ctx-app?' }] },
    ]

    const payload = buildAnthropicMessagesPayload({
      cwd: '/Users/alice/code/ctx-app',
      messages,
    })

    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: payload.sessionId,
      headers: payload.headers,
      rawBody: payload.rawBody,
    })

    expect(res.status).toBe(200)
    expect(anthropic.requests.length).toBeGreaterThanOrEqual(1)
    const rerankText = extractTextFromRequest(anthropic.requests[anthropic.requests.length - 1]!)
    expect(rerankText).toContain('RECENT_CONTEXT:')
    expect(rerankText).toContain('TURN_FIVE_UNIQUE_MARKER')
    expect(rerankText).toContain('TURN_FOUR_UNIQUE_MARKER')
    expect(rerankText).not.toContain('TURN_ONE_UNIQUE_MARKER')
  })

  it('F5-T1-05: <env> Primary working directory maps non-catch-all dirs to portable repo:<basename> and catch-all dirs (/home/u, /tmp/*, ~/Downloads) to environment', async () => {
    const ns = 'ns-f5-t1-05'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(4),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f5-105-',
      openRouter,
    })

    // Seed from Alice's macOS path
    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/alice/code/my-app',
      records: [
        {
          type: 'discovery',
          what: 'my-app builds via pnpm build:server exclusively',
          where: 'package.json',
          evidence: 'Configured in workspace scripts',
          confidence: 'verified',
          sourceExcerpt: 'my-app builds via pnpm build:server',
        },
      ],
    })

    // Seed from catch-all /tmp/scratch without explicit scope -> should become environment
    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/tmp/scratch',
      expectedTotal: 2,
      records: [
        {
          type: 'discovery',
          what: 'Workstation proxy listens on port 8080',
          where: '~/.config/proxy',
          evidence: 'Observed in /tmp/scratch check',
          confidence: 'verified',
          sourceExcerpt: 'Workstation proxy listens on port 8080',
        },
      ],
    })

    const stored = await listMeRecords(sidecar, ns)
    const repoRec = stored.find((r) => String(r.what).includes('build:server'))
    const envRec = stored.find((r) => String(r.what).includes('port 8080'))
    expect(repoRec).toBeDefined()
    expect(repoRec!.project).toBe('repo:my-app')
    expect(envRec).toBeDefined()
    expect(envRec!.scope).toBe('environment')

    // Recall from Bob's Linux path for the same repo basename my-app
    enqueueStage2Selection(anthropic, [0])
    const bobReq = buildAnthropicMessagesPayload({
      cwd: '/home/bob/src/my-app',
      prompt: 'How do we build my-app on this machine?',
    })
    const prep = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: bobReq.sessionId,
      headers: bobReq.headers,
      rawBody: bobReq.rawBody,
    })
    expect(prep.status).toBe(200)
    expect(prep.data.modified).toBe(true)
    expect(prep.data.body).toContain('build:server')
  })

  it('F5-T2-01: non-main CC headers (agent-id, parent-agent-id, agent-type, request-class=background) return modified=false kind=noop with 0 LLM/embed calls', async () => {
    const ns = 'ns-f5-t2-01'
    const { openRouter, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f5-201-',
    })

    const variants: Array<Record<string, string>> = [
      { 'x-claude-code-agent-id': 'agent-sub-1' },
      { 'x-claude-code-parent-agent-id': 'agent-main-0' },
      { 'x-claude-code-agent-type': 'Explore' },
      { 'x-claude-code-request-class': 'background' },
    ]

    for (const extraHeaders of variants) {
      const p = buildAnthropicMessagesPayload({
        prompt: 'Inspect the database layer for connection pooling bugs.',
        extraHeaders,
      })
      const res = await postPrepare(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: p.sessionId,
        headers: p.headers,
        rawBody: p.rawBody,
      })
      expect(res.status).toBe(200)
      expect(res.data.modified).toBe(false)
      expect(res.data.kind).toBe('noop')
      expect(res.data.injectedCount).toBe(0)
    }

    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
  })

  it('F5-T2-02: subagent billing header in system, output_config.format, output_format, stream=false, empty tools[], and count_tokens return noop with 0 calls', async () => {
    const ns = 'ns-f5-t2-02'
    const { openRouter, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f5-202-',
    })

    // 1. Subagent billing header in system
    const subBilling = buildAnthropicMessagesPayload({
      prompt: 'Analyze repo architecture in detail.',
    })
    ;(subBilling.body.system as Array<Record<string, unknown>>).unshift({
      type: 'text',
      text: 'x-anthropic-billing-header: cc_version=2.1.316; cc_is_subagent=true',
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: subBilling.sessionId,
      headers: subBilling.headers,
      rawBody: JSON.stringify(subBilling.body),
    })
    expect(r1.status).toBe(200)
    expect(r1.data.modified).toBe(false)
    expect(r1.data.kind).toBe('noop')

    // 2. output_config.format
    const outCfg = buildAnthropicMessagesPayload({ prompt: 'Return JSON schema.' })
    outCfg.body.output_config = { format: { type: 'json_schema', schema: {} } }
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: outCfg.sessionId,
      headers: outCfg.headers,
      rawBody: JSON.stringify(outCfg.body),
    })
    expect(r2.data.kind).toBe('noop')
    expect(r2.data.modified).toBe(false)

    // 3. stream: false
    const nonStream = buildAnthropicMessagesPayload({ prompt: 'Why is sqlite locked?' })
    nonStream.body.stream = false
    const r3 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: nonStream.sessionId,
      headers: nonStream.headers,
      rawBody: JSON.stringify(nonStream.body),
    })
    expect(r3.data.kind).toBe('noop')

    // 4. empty tools: []
    const noTools = buildAnthropicMessagesPayload({ prompt: 'Why is sqlite locked?' })
    noTools.body.tools = []
    const r4 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: noTools.sessionId,
      headers: noTools.headers,
      rawBody: JSON.stringify(noTools.body),
    })
    expect(r4.data.kind).toBe('noop')

    // 5. /v1/messages/count_tokens path
    const countTok = buildAnthropicMessagesPayload({ prompt: 'Count tokens please.' })
    const r5 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages/count_tokens',
      sessionId: countTok.sessionId,
      headers: countTok.headers,
      rawBody: countTok.rawBody,
    })
    expect(r5.data.kind).toBe('noop')
    expect(r5.data.modified).toBe(false)

    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
  })

  it('F5-T2-03: contradictory header vs metadata session_id, whitespace/control-char, and >200 char session ID return modified=false kind=noop', async () => {
    const ns = 'ns-f5-t2-03'
    const { openRouter, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f5-203-',
    })

    // 1. Contradictory header vs metadata.user_id.session_id
    const mismatch = buildAnthropicMessagesPayload({
      sessionId: 'sess-metadata-A',
      prompt: 'How do we configure database pooling?',
      extraHeaders: { 'x-claude-code-session-id': 'sess-header-B' },
    })
    const rMismatch = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: 'sess-header-B',
      headers: mismatch.headers,
      rawBody: mismatch.rawBody,
    })
    expect(rMismatch.status).toBe(200)
    expect(rMismatch.data.modified).toBe(false)
    expect(rMismatch.data.kind).toBe('noop')

    // 2. Whitespace / control char / oversized (>200 chars)
    const badIds = ['sess with space', 'sess\tctrl', 's'.repeat(201)]
    for (const badId of badIds) {
      const p = buildAnthropicMessagesPayload({
        sessionId: badId,
        prompt: 'How do we configure database pooling?',
      })
      const res = await postPrepare(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: badId,
        headers: p.headers,
        rawBody: p.rawBody,
      })
      expect(res.status).toBe(200)
      expect(res.data.modified).toBe(false)
      expect(res.data.kind).toBe('noop')
    }

    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
  })

  it('F5-T2-04: strips <system-reminder> machine tags from multi-block user content and uses only human text for retrieval', async () => {
    const ns = 'ns-f5-t2-04'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(5),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f5-204-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:sample-project',
          what: 'Use PRAGMA synchronous=NORMAL in WAL mode',
          where: 'src/db.ts',
          evidence: 'Benchmarked on SSD',
          confidence: 'verified',
          sourceExcerpt: 'Use PRAGMA synchronous=NORMAL in WAL mode',
        },
      ],
    })

    openRouter.requests.length = 0
    anthropic.requests.length = 0
    enqueueStage2Selection(anthropic, [0])

    const canaryTagText = 'CANARY_MACHINE_REMINDER_SECRET_XYZ'
    const multiBlock = buildAnthropicMessagesPayload({
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: `<system-reminder>${canaryTagText}</system-reminder>` },
            { type: 'text', text: 'What PRAGMA synchronous setting should SQLite WAL use?' },
          ],
        },
      ],
    })

    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: multiBlock.sessionId,
      headers: multiBlock.headers,
      rawBody: multiBlock.rawBody,
    })

    expect(res.status).toBe(200)
    expect(res.data.kind).toBe('prompt')
    expect(openRouter.requests.length).toBeGreaterThanOrEqual(1)
    for (const req of openRouter.requests) {
      expect(req.rawBody).not.toContain(canaryTagText)
      expect(req.rawBody).toContain('PRAGMA synchronous')
    }
    for (const req of anthropic.requests) {
      expect(req.rawBody).not.toContain(canaryTagText)
    }

    // Also test plain string content on user message
    openRouter.requests.length = 0
    enqueueStage2Selection(anthropic, [0])
    const plainString = buildAnthropicMessagesPayload({
      messages: [
        {
          role: 'user',
          content: 'What PRAGMA synchronous setting should SQLite WAL use?',
        },
      ],
    })
    const resPlain = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: plainString.sessionId,
      headers: plainString.headers,
      rawBody: plainString.rawBody,
    })
    expect(resPlain.status).toBe(200)
    expect(resPlain.data.kind).toBe('prompt')
    expect(resPlain.data.modified).toBe(true)
    expect(resPlain.data.body).toContain('<prior-knowledge>')
  })

  it('F5-T2-05: missing <env> block or nonexistent path with trailing slashes falls back cleanly without FS access or crash', async () => {
    const ns = 'ns-f5-t2-05'
    const { sidecar } = await startFixtureSidecar({ prefix: 'cm-f5-205-' })

    const noEnv = buildAnthropicMessagesPayload({
      prompt: 'How do we configure TypeScript moduleResolution?',
    })
    noEnv.body.system = [{ type: 'text', text: 'You are Claude Code.' }]
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: noEnv.sessionId,
      headers: noEnv.headers,
      rawBody: JSON.stringify(noEnv.body),
    })
    expect(r1.status).toBe(200)

    const trailingSlash = buildAnthropicMessagesPayload({
      cwd: '/var/nonexistent-builds/repo-x///',
      prompt: 'How do we configure TypeScript moduleResolution?',
    })
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: trailingSlash.sessionId,
      headers: trailingSlash.headers,
      rawBody: trailingSlash.rawBody,
    })
    expect(r2.status).toBe(200)
  })
})

// ===========================================================================
// F6: Codex (/codex/responses) Request-Body Analysis (10 tests: 5 T1 + 5 T2)
// ===========================================================================

describe('F6: Codex (/codex/responses) Request-Body Analysis', () => {
  it('F6-T1-01: main Codex POST /codex/responses classifies as prompt and injects <prior-knowledge> into last user input_text', async () => {
    const ns = 'ns-f6-t1-01'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(6),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f6-101-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/alice/work/codex-repo',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:codex-repo',
          what: 'Codex adapter must preserve store=false full input history',
          where: 'src/codex.ts',
          evidence: 'Required for prefix cache hits',
          confidence: 'verified',
          sourceExcerpt: 'Codex adapter must preserve store=false full input history',
        },
      ],
    })

    enqueueStage2Selection(anthropic, [0])
    const cx = buildCodexResponsesPayload({
      cwd: '/Users/alice/work/codex-repo',
      prompt: 'How does codex-repo handle store=false full input history?',
    })

    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: cx.sessionId,
      headers: cx.headers,
      rawBody: cx.rawBody,
    })

    expect(res.status).toBe(200)
    expect(res.data.kind).toBe('prompt')
    expect(res.data.modified).toBe(true)
    expect(res.data.injectedCount).toBe(1)
    const parsed = JSON.parse(res.data.body!) as {
      input: Array<{ role?: string; content: Array<{ type: string; text: string }> }>
    }
    expect(parsed.input[1].content[0].text).toContain('<prior-knowledge>')
    expect(parsed.input[1].content[0].text).toContain('store=false')
  })

  it('F6-T1-02: session ID resolves cleanly across session-id, thread-id, and body.prompt_cache_key priority fallback', async () => {
    const ns = 'ns-f6-t1-02'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(7),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f6-102-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/alice/work/fb-repo',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:fb-repo',
          what: 'Use thread-id fallback when session-id header is omitted',
          where: 'src/session.ts',
          evidence: 'Verified fallback',
          confidence: 'verified',
          sourceExcerpt: 'Use thread-id fallback when session-id header is omitted',
        },
      ],
    })

    // Turn 1 uses thread-id only (no session-id header)
    const sharedSid = `sess-cx-fb-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])
    const turn1 = buildCodexResponsesPayload({
      sessionId: sharedSid,
      cwd: '/Users/alice/work/fb-repo',
      prompt: 'How does fb-repo resolve thread-id session keys?',
    })
    const hThreadOnly = { ...turn1.headers }
    delete hThreadOnly['session-id']
    hThreadOnly['thread-id'] = sharedSid

    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sharedSid,
      headers: hThreadOnly,
      rawBody: turn1.rawBody,
    })
    expect(r1.status).toBe(200)
    expect(r1.data.kind).toBe('prompt')
    expect(r1.data.modified).toBe(true)

    // Turn 2 uses only prompt_cache_key in body (neither session-id nor thread-id header)
    const hBodyKeyOnly = { ...turn1.headers }
    delete hBodyKeyOnly['session-id']
    const turn2 = buildCodexResponsesPayload({
      sessionId: sharedSid,
      cwd: '/Users/alice/work/fb-repo',
      input: [
        ...(turn1.body.input as Array<Record<string, unknown>>),
        {
          type: 'function_call',
          call_id: 'call_ok_1',
          name: 'shell',
          arguments: '{"command":"pwd"}',
        },
        {
          type: 'function_call_output',
          call_id: 'call_ok_1',
          output: 'Exit code: 0\n/Users/alice/work/fb-repo',
        },
      ],
    })
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sharedSid,
      headers: hBodyKeyOnly,
      rawBody: turn2.rawBody,
    })
    expect(r2.status).toBe(200)
    expect(r2.data.kind).toBe('replay')
    expect(r2.data.modified).toBe(true)
    const parsed2 = JSON.parse(r2.data.body!) as {
      input: Array<{ content?: Array<{ text: string }> }>
    }
    expect(parsed2.input[1].content![0].text).toContain('<prior-knowledge>')
  })

  it('F6-T1-03: store=false full input[] multi-turn session classifies prompt, function_call_output failure, and normal replay', async () => {
    const ns = 'ns-f6-t1-03'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(8),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f6-103-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/alice/work/cx-multi',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:cx-multi',
          what: 'Run bun test with --timeout=10000 in cx-multi',
          where: 'package.json',
          evidence: 'Prevents flaky timeouts',
          confidence: 'verified',
          sourceExcerpt: 'Run bun test with --timeout=10000 in cx-multi',
        },
        {
          type: 'error',
          scope: 'project',
          project: 'repo:cx-multi',
          errorText: 'EADDRINUSE: address already in use 127.0.0.1:8090',
          errorType: 'EADDRINUSE',
          resolution: 'Pass port: 0 to allocate an ephemeral free TCP port',
          sourceExcerpt: 'EADDRINUSE 8090 -> Pass port: 0',
          context: { project: 'repo:cx-multi', tool: 'shell' },
        },
      ],
    })

    const sid = `sess-cx-multi-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])

    // Turn 1: prompt
    const t1 = buildCodexResponsesPayload({
      sessionId: sid,
      cwd: '/Users/alice/work/cx-multi',
      prompt: 'How should we run bun test in cx-multi?',
      store: false,
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sid,
      headers: t1.headers,
      rawBody: t1.rawBody,
    })
    expect(r1.data.kind).toBe('prompt')
    expect(r1.data.modified).toBe(true)

    // Turn 2: normal function_call_output -> replay
    const t2 = buildCodexResponsesPayload({
      sessionId: sid,
      cwd: '/Users/alice/work/cx-multi',
      store: false,
      input: [
        ...(t1.body.input as Array<Record<string, unknown>>),
        { type: 'function_call', call_id: 'call_ls', name: 'shell', arguments: '{"command":"ls"}' },
        { type: 'function_call_output', call_id: 'call_ls', output: 'Exit code: 0\nsrc' },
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
    expect(r2.data.kind).toBe('replay')
    expect(r2.data.modified).toBe(true)

    // Turn 3: failed function_call_output -> failure
    const t3 = buildCodexResponsesPayload({
      sessionId: sid,
      cwd: '/Users/alice/work/cx-multi',
      store: false,
      input: [
        ...(t2.body.input as Array<Record<string, unknown>>),
        {
          type: 'function_call',
          call_id: 'call_srv',
          name: 'shell',
          arguments: '{"command":"bun run dev"}',
        },
        {
          type: 'function_call_output',
          call_id: 'call_srv',
          is_error: true,
          output: 'Exit code: 1\nEADDRINUSE: address already in use 127.0.0.1:8090',
        },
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
    expect(r3.data.kind).toBe('failure')
    expect(r3.data.modified).toBe(true)
    expect(r3.data.body).toContain('<known-failure-matches>')
    expect(r3.data.body).toContain('EADDRINUSE')
  })

  it('F6-T1-04: previous_response_id delta mode injects Turn 2 cleanly without failing on missing Turn 1 anchor or triggering compaction', async () => {
    const ns = 'ns-f6-t1-04'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) =>
          text.includes('SQLite') ? makeBasisVector(9) : makeBasisVector(10),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f6-104-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/alice/work/delta-repo',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:delta-repo',
          what: 'SQLite FTS5 requires porter unicode61 tokenizer',
          where: 'src/db.ts',
          evidence: 'Schema spec',
          confidence: 'verified',
          sourceExcerpt: 'SQLite FTS5 requires porter unicode61 tokenizer',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:delta-repo',
          what: 'OpenRouter embedder always sets data_collection deny',
          where: 'src/embed.ts',
          evidence: 'Privacy policy',
          confidence: 'verified',
          sourceExcerpt: 'OpenRouter embedder always sets data_collection deny',
        },
      ],
    })

    const sid = `sess-cx-delta-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])
    const t1 = buildCodexResponsesPayload({
      sessionId: sid,
      cwd: '/Users/alice/work/delta-repo',
      prompt: 'How is SQLite FTS5 configured in delta-repo?',
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sid,
      headers: t1.headers,
      rawBody: t1.rawBody,
    })
    expect(r1.data.modified).toBe(true)
    const m1Id = r1.data.injectedIds[0]!

    // Turn 2 sends ONLY the new delta item with previous_response_id
    enqueueStage2Selection(anthropic, [0])
    const t2 = buildCodexResponsesPayload({
      sessionId: sid,
      previousResponseId: 'resp_prev_1',
      input: [
        {
          type: 'message',
          role: 'user',
          content: [{ type: 'input_text', text: 'What header does OpenRouter embedder require?' }],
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
    expect(r2.data.compacted).not.toBe(true)
    expect(r2.data.kind).toBe('prompt')
    expect(r2.data.modified).toBe(true)
    expect(r2.data.injectedIds).not.toContain(m1Id)
    expect(r2.data.body).toContain('data_collection deny')
  })

  it('F6-T1-05: <environment_context><cwd> normalizes to repo:<basename> (cross-client recall with CC) and /tmp/demo maps to environment', async () => {
    const ns = 'ns-f6-t1-05'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(11),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f6-105-',
      openRouter,
    })

    // Seed from CC at /home/tom/varde
    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/home/tom/varde',
      records: [
        {
          type: 'discovery',
          what: 'varde uses structured turn metadata headers for Codex classification',
          where: 'src/codex.ts',
          evidence: 'Captured live fixture',
          confidence: 'verified',
          sourceExcerpt: 'varde uses structured turn metadata headers',
        },
      ],
    })

    // Seed from Codex at /tmp/demo -> environment scope
    const cxTmp = buildCodexResponsesPayload({
      cwd: '/tmp/demo',
      prompt: 'Document local endpoint.',
    })
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [
            {
              type: 'discovery',
              what: 'Local Ollama runs on 127.0.0.1:11434',
              where: 'localhost',
              evidence: 'Checked in /tmp/demo',
              confidence: 'verified',
              sourceExcerpt: 'Local Ollama runs on 127.0.0.1:11434',
            },
          ],
        },
      },
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: cxTmp.sessionId,
      requestBody: cxTmp.rawBody,
      assistantText: 'Recorded local endpoint.',
    })
    const compact = buildCodexCompactPayload({ sessionId: cxTmp.sessionId })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: cxTmp.sessionId,
      requestBody: compact.rawBody,
      assistantText: 'Compacted.',
    })
    await waitForCondition(async () => (await listMeRecords(sidecar, ns)).length >= 2)
    const stored = await listMeRecords(sidecar, ns)
    const tmpRec = stored.find((r) => String(r.what).includes('11434'))
    expect(tmpRec?.scope).toBe('environment')

    // Recall from Codex at /Users/alice/work/varde -> matches repo:varde from CC
    enqueueStage2Selection(anthropic, [0])
    const cxVarde = buildCodexResponsesPayload({
      cwd: '/Users/alice/work/varde',
      prompt: 'How does varde classify Codex turns?',
    })
    const prep = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: cxVarde.sessionId,
      headers: cxVarde.headers,
      rawBody: cxVarde.rawBody,
    })
    expect(prep.status).toBe(200)
    expect(prep.data.modified).toBe(true)
    expect(prep.data.body).toContain('turn metadata headers')
  })

  it('F6-T2-01: Codex subagent (x-openai-subagent: 1 or agent_name: /root/explorer) returns modified=false kind=noop with 0 calls', async () => {
    const ns = 'ns-f6-t2-01'
    const { openRouter, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f6-201-',
    })

    const subHeader = buildCodexResponsesPayload({
      prompt: 'Analyze repo for memory architecture.',
      extraHeaders: { 'x-openai-subagent': '1' },
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: subHeader.sessionId,
      headers: subHeader.headers,
      rawBody: subHeader.rawBody,
    })
    expect(r1.status).toBe(200)
    expect(r1.data.modified).toBe(false)
    expect(r1.data.kind).toBe('noop')

    const subAgentName = buildCodexResponsesPayload({
      prompt: 'Analyze repo for memory architecture.',
      agentName: '/root/explorer',
    })
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: subAgentName.sessionId,
      headers: subAgentName.headers,
      rawBody: subAgentName.rawBody,
    })
    expect(r2.status).toBe(200)
    expect(r2.data.modified).toBe(false)
    expect(r2.data.kind).toBe('noop')

    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
  })

  it('F6-T2-02: structured output (json_schema/json_object), missing/malformed x-codex-turn-metadata, or request_kind=title returns noop', async () => {
    const ns = 'ns-f6-t2-02'
    const { openRouter, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f6-202-',
    })

    const jsonSchema = buildCodexResponsesPayload({ prompt: 'Emit JSON.' })
    jsonSchema.body.text = { format: { type: 'json_schema', name: 'res', schema: {} } }
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: jsonSchema.sessionId,
      headers: jsonSchema.headers,
      rawBody: JSON.stringify(jsonSchema.body),
    })
    expect(r1.data.kind).toBe('noop')
    expect(r1.data.modified).toBe(false)

    const jsonObj = buildCodexResponsesPayload({ prompt: 'Emit JSON.' })
    jsonObj.body.text = { format: { type: 'json_object' } }
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: jsonObj.sessionId,
      headers: jsonObj.headers,
      rawBody: JSON.stringify(jsonObj.body),
    })
    expect(r2.data.kind).toBe('noop')

    const missingMeta = buildCodexResponsesPayload({ prompt: 'Run test.' })
    const hNoMeta = { ...missingMeta.headers }
    delete hNoMeta['x-codex-turn-metadata']
    const r3 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: missingMeta.sessionId,
      headers: hNoMeta,
      rawBody: missingMeta.rawBody,
    })
    expect(r3.data.kind).toBe('noop')

    const badMeta = buildCodexResponsesPayload({
      prompt: 'Run test.',
      extraHeaders: { 'x-codex-turn-metadata': '{not-json' },
    })
    const r4 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: badMeta.sessionId,
      headers: badMeta.headers,
      rawBody: badMeta.rawBody,
    })
    expect(r4.data.kind).toBe('noop')

    const titleMeta = buildCodexResponsesPayload({
      prompt: 'Generate a title.',
      requestKind: 'title',
    })
    const r5 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: titleMeta.sessionId,
      headers: titleMeta.headers,
      rawBody: titleMeta.rawBody,
    })
    expect(r5.data.kind).toBe('noop')

    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
  })

  it('F6-T2-03: /codex/responses/compact path or request_kind=compact triggers compaction handling with 0 retrieval calls', async () => {
    const ns = 'ns-f6-t2-03'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(12) })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f6-203-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/alice/work/cmp-cx',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:cmp-cx',
          what: 'Use bun:sqlite WAL mode for Codex session state',
          where: 'src/db.ts',
          evidence: 'Verified',
          confidence: 'verified',
          sourceExcerpt: 'Use bun:sqlite WAL mode for Codex session state',
        },
      ],
    })

    const sid = `sess-cx-cmp-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])
    const t1 = buildCodexResponsesPayload({
      sessionId: sid,
      cwd: '/Users/alice/work/cmp-cx',
      prompt: 'What SQLite mode does cmp-cx use for session state?',
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sid,
      headers: t1.headers,
      rawBody: t1.rawBody,
    })
    expect(r1.data.modified).toBe(true)

    openRouter.requests.length = 0
    anthropic.requests.length = 0

    const compact = buildCodexCompactPayload({ sessionId: sid })
    const rCompact = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sid,
      headers: compact.headers,
      rawBody: compact.rawBody,
    })
    expect(rCompact.status).toBe(200)
    expect(rCompact.data.modified).toBe(false)
    expect(rCompact.data.kind === 'compaction' || rCompact.data.compacted === true).toBe(true)
    expect(openRouter.requests).toHaveLength(0)

    // After compact, same memory can be freshly retrieved in the new epoch
    enqueueStage2Selection(anthropic, [0])
    const t2 = buildCodexResponsesPayload({
      sessionId: sid,
      cwd: '/Users/alice/work/cmp-cx',
      prompt: 'Remind me what SQLite mode cmp-cx uses for session state?',
    })
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sid,
      headers: t2.headers,
      rawBody: t2.rawBody,
    })
    expect(r2.data.modified).toBe(true)
    expect(r2.data.injectedIds).toEqual(r1.data.injectedIds)
  })

  it('F6-T2-04: function_call_output with Exit code: 2 and custom_tool_call_output with {"exit_code":127} classify as failure', async () => {
    const ns = 'ns-f6-t2-04'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(13) })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f6-204-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/alice/work/cx-exit',
      records: [
        {
          type: 'error',
          scope: 'project',
          project: 'repo:cx-exit',
          errorText: 'ENOENT: no such file or directory dist/server.js',
          errorType: 'ENOENT',
          resolution: 'Run pnpm build before starting dist/server.js',
          sourceExcerpt: 'ENOENT dist/server.js -> Run pnpm build',
          context: { project: 'repo:cx-exit', tool: 'shell' },
        },
        {
          type: 'error',
          scope: 'project',
          project: 'repo:cx-exit',
          errorText: 'ERR_UNKNOWN_BUILTIN_MODULE bun:sqlite under node',
          errorType: 'ERR_UNKNOWN_BUILTIN_MODULE',
          resolution: 'Execute with bun test instead of node',
          sourceExcerpt: 'ERR_UNKNOWN_BUILTIN_MODULE -> Execute with bun test',
          context: { project: 'repo:cx-exit', tool: 'exec_command' },
        },
      ],
      reconcileActions: [{ action: 'ADD', reason: 'Distinct error record for F6-T2-04' }],
    })

    openRouter.requests.length = 0
    anthropic.requests.length = 0

    // 1. function_call_output with "Exit code: 2" (no is_error flag)
    const p1 = buildCodexResponsesPayload({
      cwd: '/Users/alice/work/cx-exit',
      input: [
        {
          type: 'message',
          role: 'user',
          content: [{ type: 'input_text', text: '<environment_context><cwd>/Users/alice/work/cx-exit</cwd></environment_context>' }],
        },
        {
          type: 'function_call',
          call_id: 'call_exit2',
          name: 'shell',
          arguments: '{"command":"node dist/server.js"}',
        },
        {
          type: 'function_call_output',
          call_id: 'call_exit2',
          output: 'Exit code: 2\nENOENT: no such file or directory dist/server.js',
        },
      ],
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: p1.sessionId,
      headers: p1.headers,
      rawBody: p1.rawBody,
    })
    expect(r1.status).toBe(200)
    expect(r1.data.kind).toBe('failure')
    expect(r1.data.modified).toBe(true)
    expect(r1.data.body).toContain('<known-failure-matches>')

    // 2. custom_tool_call_output with {"exit_code": 127}
    const p2 = buildCodexResponsesPayload({
      cwd: '/Users/alice/work/cx-exit',
      input: [
        {
          type: 'message',
          role: 'user',
          content: [{ type: 'input_text', text: '<environment_context><cwd>/Users/alice/work/cx-exit</cwd></environment_context>' }],
        },
        {
          type: 'function_call',
          call_id: 'call_exit127',
          name: 'exec_command',
          arguments: '{"command":"node test.js"}',
        },
        {
          type: 'custom_tool_call_output',
          call_id: 'call_exit127',
          output: JSON.stringify({
            exit_code: 127,
            stderr: 'ERR_UNKNOWN_BUILTIN_MODULE bun:sqlite under node',
          }),
        },
      ],
    })
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: p2.sessionId,
      headers: p2.headers,
      rawBody: p2.rawBody,
    })
    expect(r2.status).toBe(200)
    expect(r2.data.kind).toBe('failure')
    expect(r2.data.modified).toBe(true)
    expect(r2.data.body).toContain('<known-failure-matches>')

    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
  })

  it('F6-T2-05: input[] ending in agent_message, reasoning, input_image, or tag-only <environment_context> never crashes and skips retrieval (0 OpenRouter calls)', async () => {
    const ns = 'ns-f6-t2-05'
    const { openRouter, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f6-205-',
    })

    const shapes: Array<Array<Record<string, unknown>>> = [
      [{ type: 'agent_message', text: 'Thinking about next steps.' }],
      [{ type: 'reasoning', summary: [{ type: 'summary_text', text: 'Plan' }] }],
      [{ type: 'message', role: 'user', content: [{ type: 'input_image', image_url: 'data:image/png;base64,AA==' }] }],
      [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: '<environment_context><cwd>/Users/a/proj</cwd></environment_context>' }] }],
    ]

    for (const input of shapes) {
      const p = buildCodexResponsesPayload({ input })
      const res = await postPrepare(sidecar, {
        namespace: ns,
        provider: 'openai',
        path: '/codex/responses',
        sessionId: p.sessionId,
        headers: p.headers,
        rawBody: p.rawBody,
      })
      expect(res.status).toBe(200)
      expect(res.data.modified).toBe(false)
    }

    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
  })
})

// ===========================================================================
// F7: Stage-0 / Stage-1 / Stage-2 Retrieval Pipeline (12 tests: 6 T1 + 6 T2)
// ===========================================================================

describe('F7: Stage-0 / Stage-1 / Stage-2 Retrieval Pipeline', () => {
  it('F7-T1-01: Stage-0 skips trivial phrases, bare /commands, [Image #N], <task-notification>, and <local-command-stdout> with 0 OpenRouter & 0 Anthropic calls', async () => {
    const ns = 'ns-f7-t1-01'
    const { openRouter, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f7-101-',
    })

    const trivialPrompts = [
      'thanks!',
      'ok go ahead',
      '/compact',
      '[Image #1]',
      '<task-notification><status>completed</status></task-notification>',
      '<local-command-stdout>Exit code 0</local-command-stdout>',
    ]

    for (const prompt of trivialPrompts) {
      const p = buildAnthropicMessagesPayload({ prompt })
      const res = await postPrepare(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: p.sessionId,
        headers: p.headers,
        rawBody: p.rawBody,
      })
      expect(res.status).toBe(200)
      expect(res.data.modified).toBe(false)
      expect(res.data.injectedCount).toBe(0)
    }

    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
  })

  it('F7-T1-02: Stage-0 pass -> Stage-1 hybrid (OpenRouter data_collection=deny + FTS5 + cosine) -> Stage-2 Haiku [0, 1] injects <prior-knowledge> without local MCP preamble', async () => {
    const ns = 'ns-f7-t1-02'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(20),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f7-102-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/hybrid-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:hybrid-app',
          what: 'Hybrid search combines FTS5 BM25 and 1024-dim Float32 cosine',
          where: 'src/retrieval.ts',
          evidence: 'RRF fusion in Stage-1',
          confidence: 'verified',
          sourceExcerpt: 'Hybrid search combines FTS5 BM25 and 1024-dim Float32 cosine',
        },
        {
          type: 'procedure',
          scope: 'project',
          project: 'repo:hybrid-app',
          name: 'Verify hybrid retrieval pipeline',
          steps: ['Run bun test', 'Inspect telemetry counts'],
          sourceExcerpt: 'Verify hybrid retrieval pipeline steps',
          context: { project: 'repo:hybrid-app' },
        },
      ],
    })

    openRouter.requests.length = 0
    anthropic.requests.length = 0
    enqueueStage2Selection(anthropic, [0, 1])

    const p = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/hybrid-app',
      prompt: 'Explain how hybrid search combines FTS5 BM25 and cosine similarity.',
    })
    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: p.sessionId,
      headers: p.headers,
      rawBody: p.rawBody,
    })

    expect(res.status).toBe(200)
    expect(res.data.modified).toBe(true)
    expect(res.data.injectedCount).toBe(2)
    expect(res.data.injectedIds).toHaveLength(2)
    expect(res.data.body).toContain('<prior-knowledge>')
    expect(res.data.body).toContain('Hybrid search combines FTS5 BM25')
    expect(res.data.body).not.toContain('mcp__claude-memory__search_memories')

    expect(openRouter.requests.length).toBeGreaterThanOrEqual(1)
    expect(
      (openRouter.requests[0]!.body?.provider as Record<string, unknown> | undefined)?.data_collection
    ).toBe('deny')
    expect(anthropic.requests.length).toBeGreaterThanOrEqual(1)
    expect(anthropic.requests[0]!.internalMemoryHeader).toBe('1')
  })

  it('F7-T1-03: warning record renders inside <known-pitfalls> alongside <prior-knowledge> for non-warning records', async () => {
    const ns = 'ns-f7-t1-03'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(21),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f7-103-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/pitfall-app',
      records: [
        {
          type: 'warning',
          scope: 'project',
          project: 'repo:pitfall-app',
          avoid: 'Running npm install inside ai-proxy',
          useInstead: 'Keep ai-proxy zero-dependency Bun TypeScript',
          reason: 'deploy.sh excludes node_modules during rsync',
          severity: 'critical',
          sourceExcerpt: 'Avoid npm install in ai-proxy because deploy excludes node_modules',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:pitfall-app',
          what: 'ai-proxy deploys raw TypeScript directly via rsync',
          where: 'deploy/deploy.sh',
          evidence: 'Observed in deploy script',
          confidence: 'verified',
          sourceExcerpt: 'ai-proxy deploys raw TypeScript directly via rsync',
        },
      ],
    })

    enqueueStage2Selection(anthropic, [0, 1])
    const p = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/pitfall-app',
      prompt: 'How should we add packages and deploy ai-proxy?',
    })
    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: p.sessionId,
      headers: p.headers,
      rawBody: p.rawBody,
    })

    expect(res.status).toBe(200)
    expect(res.data.modified).toBe(true)
    expect(res.data.body).toContain('<known-pitfalls>')
    expect(res.data.body).toContain('</known-pitfalls>')
    expect(res.data.body).toContain('<prior-knowledge>')
    expect(res.data.body).toContain('Keep ai-proxy zero-dependency')
  })

  it('F7-T1-04: Stage-2 Haiku abstention (selectedIndices: []) returns modified=false, injectedCount=0 even with Stage-1 candidates', async () => {
    const ns = 'ns-f7-t1-04'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(22),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f7-104-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/abstain-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:abstain-app',
          what: 'Tangential cache config note for Redis cluster',
          where: 'src/redis.ts',
          evidence: 'Historical note',
          confidence: 'verified',
          sourceExcerpt: 'Tangential cache config note for Redis cluster',
        },
      ],
    })

    enqueueStage2Selection(anthropic, [], 'tangential')
    const p = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/abstain-app',
      prompt: 'How do we configure Redis cluster serialization here?',
    })
    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: p.sessionId,
      headers: p.headers,
      rawBody: p.rawBody,
    })

    expect(res.status).toBe(200)
    expect(res.data.modified).toBe(false)
    expect(res.data.injectedCount).toBe(0)
    expect(res.data.injectedIds).toEqual([])
  })

  it('F7-T1-05: Stage-2 rerankMaxRecords caps injected records at <= 3 even when 6 strong Stage-1 candidates exist', async () => {
    const ns = 'ns-f7-t1-05'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(23),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f7-105-',
      openRouter,
    })

    const sixRecords = Array.from({ length: 6 }, (_, i) => ({
      type: 'discovery',
      scope: 'project',
      project: 'repo:cap-app',
      what: `Worker pool tuning invariant #${i + 1} for cap-app queue`,
      where: `src/worker-${i + 1}.ts`,
      evidence: `Measured invariant ${i + 1}`,
      confidence: 'verified',
      sourceExcerpt: `Worker pool tuning invariant #${i + 1} for cap-app`,
    }))

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/cap-app',
      records: sixRecords,
      reconcileActions: Array.from({ length: 5 }, (_, i) => ({
        action: 'ADD',
        reason: `Distinct cap-app invariant #${i + 2}`,
      })),
    })

    // Mock Haiku trying to select 5 indices -> sidecar / core caps at rerankMaxRecords (3)
    enqueueStage2Selection(anthropic, [0, 1, 2, 3, 4])
    const p = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/cap-app',
      prompt: 'What are the worker pool tuning invariants in cap-app?',
    })
    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: p.sessionId,
      headers: p.headers,
      rawBody: p.rawBody,
    })

    expect(res.status).toBe(200)
    expect(res.data.modified).toBe(true)
    expect(res.data.injectedIds.length).toBeGreaterThanOrEqual(1)
    expect(res.data.injectedIds.length).toBeLessThanOrEqual(3)
    expect(res.data.injectedCount).toBeLessThanOrEqual(3)
  })

  it('F7-T1-06: Empirical-Bayes utility boost surfaces high-usage memory ahead of unused noise in Stage-2 CANDIDATES', async () => {
    const ns = 'ns-f7-t1-06'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        // Identical vector for both records and prompt so EB utility breaks the tie cleanly
        vectorGenerator: () => makeBasisVector(24),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f7-106-',
      openRouter,
    })

    const seeded = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/eb-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:eb-app',
          what: 'UNUSED_NOISE_RECORD generic setup hint for eb-app',
          where: 'README.md',
          evidence: 'Untested',
          confidence: 'tentative',
          sourceExcerpt: 'UNUSED_NOISE_RECORD generic setup hint',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:eb-app',
          what: 'HIGH_UTILITY_RECORD authoritative fix for eb-app',
          where: 'src/auth.ts',
          evidence: 'Confirmed repeatedly',
          confidence: 'verified',
          sourceExcerpt: 'HIGH_UTILITY_RECORD authoritative fix',
        },
      ],
      reconcileActions: [{ action: 'ADD', reason: 'Distinct EB utility candidate' }],
    })

    const highUtil = seeded.find((r) => String(r.what).includes('HIGH_UTILITY_RECORD'))!
    expect(highUtil).toBeDefined()

    // Earn real usage_count on highUtil via prepare + observe merged helpfulMemoryIds across 2 sessions
    for (let i = 0; i < 2; i += 1) {
      const s = `sess-eb-earn-${i}-${crypto.randomUUID()}`
      const req = buildAnthropicMessagesPayload({
        sessionId: s,
        cwd: '/Users/dev/work/eb-app',
        prompt: 'Explain the eb-app configuration details.',
      })
      enqueueStage2Selection(anthropic, [0, 1])
      await postPrepare(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: s,
        headers: req.headers,
        rawBody: req.rawBody,
      })

      anthropic.enqueueResponse({
        toolUse: {
          name: 'emit_records',
          input: { records: [], helpfulMemoryIds: [highUtil.id] },
        },
      })
      await postObserve(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: s,
        requestBody: req.rawBody,
        assistantText: 'Applied the authoritative fix.',
      })
      const cmp = buildCodexCompactPayload({ sessionId: s })
      await postObserve(sidecar, {
        namespace: ns,
        provider: 'openai',
        path: '/codex/responses/compact',
        sessionId: s,
        requestBody: cmp.rawBody,
        assistantText: 'Compacted.',
      })
      await waitForCondition(async () => {
        const list = await listMeRecords(sidecar, ns)
        const updated = list.find((r) => r.id === highUtil.id)
        return (updated?.usageCount ?? 0) >= i + 1
      })
    }

    anthropic.requests.length = 0
    enqueueStage2Selection(anthropic, [0])
    const query = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/eb-app',
      prompt: 'Check eb-app settings',
    })
    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: query.sessionId,
      headers: query.headers,
      rawBody: query.rawBody,
    })

    expect(res.status).toBe(200)
    expect(anthropic.requests.length).toBeGreaterThanOrEqual(1)
    const rerankPrompt = extractTextFromRequest(anthropic.requests[anthropic.requests.length - 1]!)
    const idxHigh = rerankPrompt.indexOf('HIGH_UTILITY_RECORD')
    const idxNoise = rerankPrompt.indexOf('UNUSED_NOISE_RECORD')
    expect(idxHigh).toBeGreaterThan(-1)
    expect(idxNoise).toBeGreaterThan(-1)
    expect(idxHigh).toBeLessThan(idxNoise)
  })

  it('F7-T2-01: Stage-0 boundary never skips short technical prompts with ?, backticks, file paths, --flags, or URLs', async () => {
    const ns = 'ns-f7-t2-01'
    const { anthropic, openRouter, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f7-201-',
    })

    // Seed one active record so empty-store short-circuit does not bypass Stage-0
    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/stage0-check',
      records: [
        {
          type: 'discovery',
          scope: 'global',
          project: '',
          what: 'Stage-0 boundary fixture seed record',
          where: 'src/db.ts',
          evidence: 'test seed',
          confidence: 'verified',
          sourceExcerpt: 'Stage-0 boundary fixture seed record',
        },
      ],
    })

    const mustNotSkip = [
      'why?',
      'run `bun test`',
      'check src/db.ts',
      'run --dry-run',
      'open https://example.com/docs',
    ]

    for (const prompt of mustNotSkip) {
      const before = openRouter.requests.length
      const p = buildAnthropicMessagesPayload({ prompt })
      const res = await postPrepare(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: p.sessionId,
        headers: p.headers,
        rawBody: p.rawBody,
      })
      expect(res.status).toBe(200)
      expect(res.data.kind).toBe('prompt')
      expect(openRouter.requests.length).toBe(before + 1)
    }
  })

  it('F7-T2-02: OpenRouter 503/429 failure during Stage-1 degrades gracefully to FTS5 BM25 candidates without 500', async () => {
    const ns = 'ns-f7-t2-02'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(25),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f7-202-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/bm25-fallback',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:bm25-fallback',
          what: 'ZephyrGateway requires disableKeepAlive=true for Unix sockets',
          where: 'src/gateway.ts',
          evidence: 'Prevents socket hangup',
          confidence: 'verified',
          sourceExcerpt: 'ZephyrGateway requires disableKeepAlive=true for Unix sockets',
        },
      ],
    })

    // Simulate OpenRouter outage (503) during retrieval
    openRouter.setBehavior({ status: 503 })
    enqueueStage2Selection(anthropic, [0])

    const p = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/bm25-fallback',
      prompt: 'Why does ZephyrGateway fail on Unix sockets?',
    })
    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: p.sessionId,
      headers: p.headers,
      rawBody: p.rawBody,
    })

    expect(res.status).toBe(200)
    expect(res.data.modified).toBe(true)
    expect(res.data.body).toContain('ZephyrGateway')
  })

  it('F7-T2-03: Stage-2 Haiku 500 error and timeout fail closed cleanly without returning 500 or injecting un-reranked Stage-1 hits', async () => {
    const ns = 'ns-f7-t2-03'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(26),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f7-203-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/mmr-fallback',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:mmr-fallback',
          what: 'QuasarWorker must flush WAL checkpoint before shutdown',
          where: 'src/quasar.ts',
          evidence: 'Prevents stale SHM file',
          confidence: 'verified',
          sourceExcerpt: 'QuasarWorker must flush WAL checkpoint before shutdown',
        },
      ],
    })

    // Case 1: Haiku returns 500 -> fails closed with 200 and zero un-reranked injection
    anthropic.enqueueResponse({ status: 500 })
    const p1 = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/mmr-fallback',
      prompt: 'How should QuasarWorker shut down cleanly with WAL checkpoint?',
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
    expect(r1.data.modified).toBe(false)
    expect(r1.data.injectedCount).toBe(0)

    // Case 2: Haiku stalls past rerank timeout -> sidecar fails closed cleanly without hanging forever
    anthropic.enqueueResponse({ latencyMs: 4500, toolUse: { name: 'emit_reranked_memories', input: { selectedIndices: [0] } } })
    const p2 = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/mmr-fallback',
      prompt: 'How should QuasarWorker shut down cleanly with WAL checkpoint?',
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
    expect(r2.data.modified).toBe(false)
    expect(r2.data.injectedCount).toBe(0)
  })

  it('F7-T2-04: below Stage-1 floor (similarity < 0.45 and weak BM25 < 2.5) abstains at Stage-1 with 0 Stage-2 Haiku calls', async () => {
    const ns = 'ns-f7-t2-04'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) =>
          text.includes('unrelated-noise') ? makeCosineVector(0.2, 0, 1) : makeBasisVector(0),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f7-204-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/floor-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:floor-app',
          what: 'unrelated-noise note about legacy fax modem baud rate',
          where: 'docs/legacy.txt',
          evidence: 'Old note',
          confidence: 'tentative',
          sourceExcerpt: 'unrelated-noise note about legacy fax modem',
        },
      ],
    })

    anthropic.requests.length = 0
    const p = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/floor-app',
      prompt: 'How do we tune Kubernetes horizontal pod autoscaler metrics?',
    })
    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: p.sessionId,
      headers: p.headers,
      rawBody: p.rawBody,
    })

    expect(res.status).toBe(200)
    expect(res.data.modified).toBe(false)
    expect(res.data.injectedCount).toBe(0)
    expect(anthropic.requests).toHaveLength(0)
  })

  it('F7-T2-05: deprecated records are strictly excluded from Stage-1/Stage-2 retrieval', async () => {
    const ns = 'ns-f7-t2-05'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(27),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f7-205-',
      openRouter,
    })

    const seeded = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/dep-excl',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:dep-excl',
          what: 'Deprecated flag --legacy-v1 must no longer appear',
          where: 'cli.ts',
          evidence: 'Removed in v2',
          confidence: 'verified',
          sourceExcerpt: 'Deprecated flag --legacy-v1',
        },
      ],
    })

    const recId = seeded[0]!.id
    const depRes = await sidecar.request(`/v1/memory/me/records/${encodeURIComponent(recId)}/deprecate`, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'x-memory-user-id': '1',
        'x-memory-namespace': ns,
        'x-memory-enabled': '1',
      },
      body: JSON.stringify({ reason: 'Obsolete flag removed in v2' }),
    })
    expect(depRes.status).toBe(200)

    anthropic.requests.length = 0
    enqueueStage2Selection(anthropic, [0])
    const p = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/dep-excl',
      prompt: 'Should we pass --legacy-v1 to cli.ts?',
    })
    const prep = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: p.sessionId,
      headers: p.headers,
      rawBody: p.rawBody,
    })

    expect(prep.status).toBe(200)
    expect(prep.data.modified).toBe(false)
    expect(prep.data.injectedCount).toBe(0)
  })

  it('F7-T2-06: same-session hard suppression prevents re-injecting Turn 1 memory on Turn 2 within the same compaction epoch', async () => {
    const ns = 'ns-f7-t2-06'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: () => makeBasisVector(28),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f7-206-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/supp-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:supp-app',
          what: 'Use bunx tsc --noEmit for strict type verification in supp-app',
          where: 'tsconfig.json',
          evidence: 'CI check',
          confidence: 'verified',
          sourceExcerpt: 'Use bunx tsc --noEmit for strict type verification',
        },
      ],
    })

    const sid = `sess-supp-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])
    const t1 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/supp-app',
      prompt: 'How do we run strict type verification in supp-app?',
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
    expect(r1.data.injectedIds).toHaveLength(1)

    // Turn 2: follow-up query on same topic in same session -> suppressed!
    enqueueStage2Selection(anthropic, [0])
    const t2 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/supp-app',
      messages: [
        ...(t1.body.messages as Array<Record<string, unknown>>),
        { role: 'assistant', content: [{ type: 'text', text: 'Run bunx tsc --noEmit.' }] },
        { role: 'user', content: [{ type: 'text', text: 'Remind me the type verification command in supp-app?' }] },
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
  })
})

// ===========================================================================
// F8: Deterministic Failed-Bash Lookup (10 tests: 5 T1 + 5 T2)
// ===========================================================================

describe('F8: Deterministic Failed-Bash Lookup', () => {
  it('F8-T1-01: Anthropic failed Bash tool_result injects <known-failure-matches> in <50ms warm with 0 OpenRouter & 0 Anthropic calls', async () => {
    const ns = 'ns-f8-t1-01'
    const { openRouter, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f8-101-',
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/rust-app',
      records: [
        {
          type: 'error',
          scope: 'project',
          project: 'repo:rust-app',
          errorText: 'error[E0433]: failed to resolve: use of undeclared crate hyper_util',
          errorType: 'RustCompileError',
          resolution: 'Add hyper-util = "0.1" to Cargo.toml dependencies',
          sourceExcerpt: 'error[E0433]: undeclared crate hyper_util -> Add hyper-util to Cargo.toml',
          context: { project: 'repo:rust-app', tool: 'Bash' },
        },
      ],
    })

    // Warm the namespace SQLite cache once
    await listMeRecords(sidecar, ns)

    openRouter.requests.length = 0
    anthropic.requests.length = 0

    const p = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/rust-app',
      messages: [
        { role: 'user', content: [{ type: 'text', text: 'Build the rust-app crate.' }] },
        ...buildAnthropicFailedBashTurn({
          toolUseId: 'toolu_e0433',
          command: 'cargo build --release',
          errorOutput: 'Exit code 101\nerror[E0433]: failed to resolve: use of undeclared crate hyper_util',
        }),
      ],
    })

    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: p.sessionId,
      headers: p.headers,
      rawBody: p.rawBody,
    })

    expect(res.status).toBe(200)
    expect(res.data.kind).toBe('failure')
    expect(res.data.modified).toBe(true)
    expect(res.data.injectedCount).toBe(1)
    expect(res.data.body).toContain('<known-failure-matches>')
    expect(res.data.body).toContain('hyper-util')
    expect(res.elapsedMs).toBeLessThan(50)
    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
  })

  it('F8-T1-02: Codex failed function_call_output paired with shell/exec_command injects <known-failure-matches> with 0 OpenRouter & 0 LLM calls', async () => {
    const ns = 'ns-f8-t1-02'
    const { openRouter, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f8-102-',
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/cx-bash',
      records: [
        {
          type: 'error',
          scope: 'project',
          project: 'repo:cx-bash',
          errorText: 'EACCES: permission denied, open /opt/ai-proxy-memory/data.db',
          errorType: 'EACCES',
          resolution: 'Point MEMORY_DATA_DIR to a writable temporary directory',
          sourceExcerpt: 'EACCES permission denied /opt/ai-proxy-memory/data.db',
          context: { project: 'repo:cx-bash', tool: 'shell' },
        },
      ],
    })

    openRouter.requests.length = 0
    anthropic.requests.length = 0

    const cx = buildCodexResponsesPayload({
      cwd: '/Users/dev/work/cx-bash',
      input: [
        {
          type: 'message',
          role: 'user',
          content: [{ type: 'input_text', text: '<environment_context><cwd>/Users/dev/work/cx-bash</cwd></environment_context>' }],
        },
        {
          type: 'function_call',
          call_id: 'call_eacces',
          name: 'shell',
          arguments: '{"command":"bun run src/index.ts"}',
        },
        {
          type: 'function_call_output',
          call_id: 'call_eacces',
          output: 'Exit code: 1\nEACCES: permission denied, open /opt/ai-proxy-memory/data.db',
        },
      ],
    })

    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: cx.sessionId,
      headers: cx.headers,
      rawBody: cx.rawBody,
    })

    expect(res.status).toBe(200)
    expect(res.data.kind).toBe('failure')
    expect(res.data.modified).toBe(true)
    expect(res.data.body).toContain('<known-failure-matches>')
    expect(res.data.body).toContain('MEMORY_DATA_DIR')
    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
  })

  it('F8-T1-03: caps at MAX_FAILURE_MATCHES = 2 and prioritizes error > warning > command (with resolution)', async () => {
    const ns = 'ns-f8-t1-03'
    const { openRouter, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f8-103-',
    })

    const seeded = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/prio-app',
      records: [
        {
          type: 'command',
          scope: 'project',
          command: 'cargo test --package quantum_parser',
          exitCode: 1,
          outcome: 'failure',
          resolution: 'CMD_FIX_LOWEST_PRIORITY pass --features sqlite_codec',
          sourceExcerpt: 'cargo test quantum_parser -> pass --features sqlite_codec',
          context: { project: 'repo:prio-app', cwd: '/Users/dev/work/prio-app', intent: 'run quantum_parser tests' },
        },
        {
          type: 'warning',
          scope: 'project',
          project: 'repo:prio-app',
          avoid: 'Running cargo test quantum_parser without sqlite_codec feature',
          useInstead: 'WARN_FIX_SECOND pass --features sqlite_codec',
          reason: 'quantum_parser sqlite_codec linker fails without feature',
          severity: 'warning',
          sourceExcerpt: 'Avoid running cargo test quantum_parser without sqlite_codec',
        },
        {
          type: 'error',
          scope: 'project',
          project: 'repo:prio-app',
          errorText: 'ERR_QUANTUM_CODEC_LINK quantum_parser missing sqlite_codec symbol',
          errorType: 'LinkerError',
          resolution: 'ERR_FIX_HIGHEST_PRIORITY enable sqlite_codec in Cargo features',
          sourceExcerpt: 'ERR_QUANTUM_CODEC_LINK quantum_parser -> enable sqlite_codec',
          context: { project: 'repo:prio-app', tool: 'Bash' },
        },
      ],
    })
    expect(seeded).toHaveLength(3)

    openRouter.requests.length = 0
    anthropic.requests.length = 0

    const p = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/prio-app',
      messages: [
        { role: 'user', content: [{ type: 'text', text: 'Run parser tests' }] },
        ...buildAnthropicFailedBashTurn({
          toolUseId: 'toolu_prio',
          command: 'cargo test --package quantum_parser',
          errorOutput:
            'Exit code 1\nERR_QUANTUM_CODEC_LINK quantum_parser missing sqlite_codec symbol',
        }),
      ],
    })

    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: p.sessionId,
      headers: p.headers,
      rawBody: p.rawBody,
    })

    expect(res.status).toBe(200)
    expect(res.data.kind).toBe('failure')
    expect(res.data.modified).toBe(true)
    expect(res.data.injectedIds.length).toBeLessThanOrEqual(2)
    expect(res.data.body).toContain('ERR_FIX_HIGHEST_PRIORITY')
  })

  it('F8-T1-04: cross-project shared-scope enforces higher BM25 threshold and never injects command records lacking resolution', async () => {
    const ns = 'ns-f8-t1-04'
    const { sidecar, anthropic } = await startFixtureSidecar({
      prefix: 'cm-f8-104-',
    })

    // Seed a command WITHOUT resolution + a weak global error in another project
    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/other-repo',
      records: [
        {
          type: 'command',
          scope: 'project',
          command: 'zig build --target x86_64-linux-musl ERR_ZIG_LINKER_99',
          exitCode: 1,
          outcome: 'failure',
          // NO resolution field!
          sourceExcerpt: 'zig build failed with ERR_ZIG_LINKER_99',
          context: {
            project: 'repo:target-repo',
            cwd: '/Users/dev/work/target-repo',
            intent: 'build zig musl binary',
          },
        },
        {
          type: 'error',
          scope: 'global',
          errorText: 'connection reset by upstream TLS peer',
          errorType: 'NetworkError',
          resolution: 'Retry after DNS flush',
          sourceExcerpt: 'connection reset by upstream TLS peer',
          context: { project: 'repo:other-repo', tool: 'Bash' },
        },
      ],
    })

    // 1. Failed Bash matching only the resolution-less command -> must NOT inject
    const pNoRes = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/target-repo',
      messages: [
        { role: 'user', content: [{ type: 'text', text: 'Build zig binary' }] },
        ...buildAnthropicFailedBashTurn({
          toolUseId: 'toolu_no_res',
          command: 'zig build --target x86_64-linux-musl',
          errorOutput: 'Exit code 1\nERR_ZIG_LINKER_99 failed linking musl target',
        }),
      ],
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: pNoRes.sessionId,
      headers: pNoRes.headers,
      rawBody: pNoRes.rawBody,
    })
    expect(r1.status).toBe(200)
    expect(r1.data.modified).toBe(false)
    expect(r1.data.injectedCount).toBe(0)

    // 2. Weak shared-scope overlap (only 1 token overlap with global error, below shared BM25 >= 3.0 & token overlap >= 2)
    const pWeakGlobal = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/target-repo',
      messages: [
        { role: 'user', content: [{ type: 'text', text: 'Curl service' }] },
        ...buildAnthropicFailedBashTurn({
          toolUseId: 'toolu_weak_global',
          command: 'curl https://api.internal/health',
          errorOutput: 'Exit code 56\nerror: socket peer hangup during curl request',
        }),
      ],
    })
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: pWeakGlobal.sessionId,
      headers: pWeakGlobal.headers,
      rawBody: pWeakGlobal.rawBody,
    })
    expect(r2.status).toBe(200)
    expect(r2.data.modified).toBe(false)
  })

  it('F8-T1-05: failure memory already injected in the same compaction epoch is suppressed on a second identical failed Bash call', async () => {
    const ns = 'ns-f8-t1-05'
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f8-105-',
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/fail-supp',
      records: [
        {
          type: 'error',
          scope: 'project',
          project: 'repo:fail-supp',
          errorText: 'SQLITE_CORRUPT: database disk image is malformed',
          errorType: 'SQLITE_CORRUPT',
          resolution: 'Remove stale .db-wal and restore from backup',
          sourceExcerpt: 'SQLITE_CORRUPT -> Remove stale .db-wal',
          context: { project: 'repo:fail-supp', tool: 'Bash' },
        },
      ],
    })

    const sid = `sess-fsupp-${crypto.randomUUID()}`
    const turn1Messages = [
      { role: 'user', content: [{ type: 'text', text: 'Inspect DB' }] },
      ...buildAnthropicFailedBashTurn({
        toolUseId: 'toolu_fail_a',
        command: 'sqlite3 app.db "PRAGMA integrity_check;"',
        errorOutput: 'Exit code 1\nSQLITE_CORRUPT: database disk image is malformed',
      }),
    ]
    const p1 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/fail-supp',
      messages: turn1Messages,
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: p1.headers,
      rawBody: p1.rawBody,
    })
    expect(r1.status).toBe(200)
    expect(r1.data.modified).toBe(true)
    expect(r1.data.injectedIds).toHaveLength(1)

    // Second failed Bash with a new tool_use_id in the same session/epoch -> suppressed
    const p2 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/fail-supp',
      messages: [
        ...turn1Messages,
        ...buildAnthropicFailedBashTurn({
          toolUseId: 'toolu_fail_b',
          command: 'sqlite3 app.db "SELECT count(*) FROM memories;"',
          errorOutput: 'Exit code 1\nSQLITE_CORRUPT: database disk image is malformed',
        }),
      ],
    })
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: p2.headers,
      rawBody: p2.rawBody,
    })
    expect(r2.status).toBe(200)
    // Turn 1 replays cleanly, but Turn 2's tool_result does NOT get a second <known-failure-matches>
    const parsed2 = JSON.parse(r2.data.body!) as {
      messages: Array<{ content: Array<{ content?: string }> }>
    }
    const lastToolResult = parsed2.messages[parsed2.messages.length - 1]!.content[0]!.content!
    expect(lastToolResult).not.toContain('<known-failure-matches>')
  })

  it('F8-T2-01: non-Bash tool_result (Read, Edit, Grep with is_error: true + ENOENT) is NOT treated as failed Bash', async () => {
    const ns = 'ns-f8-t2-01'
    const { openRouter, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f8-201-',
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/nonbash',
      records: [
        {
          type: 'error',
          scope: 'project',
          project: 'repo:nonbash',
          errorText: 'ENOENT: no such file or directory missing_config.json',
          errorType: 'ENOENT',
          resolution: 'Copy missing_config.example.json to missing_config.json',
          sourceExcerpt: 'ENOENT missing_config.json',
          context: { project: 'repo:nonbash', tool: 'Bash' },
        },
      ],
    })

    openRouter.requests.length = 0
    anthropic.requests.length = 0

    for (const toolName of ['Read', 'Edit', 'Grep']) {
      const p = buildAnthropicMessagesPayload({
        cwd: '/Users/dev/work/nonbash',
        messages: [
          { role: 'user', content: [{ type: 'text', text: 'Check config' }] },
          {
            role: 'assistant',
            content: [{ type: 'tool_use', id: `toolu_${toolName}`, name: toolName, input: { path: 'missing_config.json' } }],
          },
          {
            role: 'user',
            content: [
              {
                type: 'tool_result',
                tool_use_id: `toolu_${toolName}`,
                is_error: true,
                content: 'ENOENT: no such file or directory missing_config.json',
              },
            ],
          },
        ],
      })
      const res = await postPrepare(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: p.sessionId,
        headers: p.headers,
        rawBody: p.rawBody,
      })
      expect(res.status).toBe(200)
      expect(res.data.kind).not.toBe('failure')
      expect(res.data.modified).toBe(false)
    }

    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
  })

  it('F8-T2-02: successful Bash tool_result (is_error: false / Codex Exit code: 0) containing the word "error" classifies as replay with no failure injection', async () => {
    const ns = 'ns-f8-t2-02'
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f8-202-',
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/succ-bash',
      records: [
        {
          type: 'error',
          scope: 'project',
          project: 'repo:succ-bash',
          errorText: 'ECONNREFUSED 127.0.0.1:9999',
          errorType: 'ECONNREFUSED',
          resolution: 'Start mock service first',
          sourceExcerpt: 'ECONNREFUSED 9999',
          context: { project: 'repo:succ-bash', tool: 'Bash' },
        },
      ],
    })

    const pCc = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/succ-bash',
      messages: [
        { role: 'user', content: [{ type: 'text', text: 'Check logs' }] },
        { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_ok', name: 'Bash', input: { command: 'grep ECONNREFUSED test.log' } }] },
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_ok', is_error: false, content: '0 errors, matched ECONNREFUSED in comment' }] },
      ],
    })
    const rCc = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: pCc.sessionId,
      headers: pCc.headers,
      rawBody: pCc.rawBody,
    })
    expect(rCc.status).toBe(200)
    expect(rCc.data.kind).toBe('replay')
    expect(rCc.data.modified).toBe(false)

    const pCx = buildCodexResponsesPayload({
      cwd: '/Users/dev/work/succ-bash',
      input: [
        { type: 'function_call', call_id: 'call_ok0', name: 'shell', arguments: '{"command":"echo error"}' },
        { type: 'function_call_output', call_id: 'call_ok0', output: 'Exit code: 0\nerror test passed' },
      ],
    })
    const rCx = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: pCx.sessionId,
      headers: pCx.headers,
      rawBody: pCx.rawBody,
    })
    expect(rCx.status).toBe(200)
    expect(rCx.data.kind).toBe('replay')
    expect(rCx.data.modified).toBe(false)
  })

  it('F8-T2-03: text-less or image-only failed tool_result returns modified=false with no crash and 0 LLM/embed calls', async () => {
    const ns = 'ns-f8-t2-03'
    const { openRouter, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f8-203-',
    })

    for (const content of [
      '',
      [{ type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'AA==' } }],
    ]) {
      const p = buildAnthropicMessagesPayload({
        messages: [
          { role: 'user', content: [{ type: 'text', text: 'Run command' }] },
          { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_img', name: 'Bash', input: { command: 'screenshot' } }] },
          { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_img', is_error: true, content }] },
        ],
      })
      const res = await postPrepare(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: p.sessionId,
        headers: p.headers,
        rawBody: p.rawBody,
      })
      expect(res.status).toBe(200)
      expect(res.data.modified).toBe(false)
    }

    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
  })

  it('F8-T2-04: non-technical denials and benign no-match (grep exit 1) return modified=false with 0 LLM/embed calls', async () => {
    const ns = 'ns-f8-t2-04'
    const { openRouter, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f8-204-',
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/benign',
      records: [
        {
          type: 'error',
          scope: 'project',
          project: 'repo:benign',
          errorText: 'permission denied writing /etc/hosts',
          errorType: 'EACCES',
          resolution: 'Do not write /etc/hosts in sandbox',
          sourceExcerpt: 'permission denied writing /etc/hosts',
          context: { project: 'repo:benign', tool: 'Bash' },
        },
      ],
    })

    openRouter.requests.length = 0
    anthropic.requests.length = 0

    const cases = [
      { command: 'rm -rf /tmp/x', errorOutput: 'The user denied permission for this command was denied' },
      { command: 'sleep 10', errorOutput: 'Command interrupted by user' },
      { command: 'grep nonexistent_pattern src/index.ts', errorOutput: 'Exit code 1' },
    ]

    for (const c of cases) {
      const p = buildAnthropicMessagesPayload({
        cwd: '/Users/dev/work/benign',
        messages: [
          { role: 'user', content: [{ type: 'text', text: 'Run' }] },
          ...buildAnthropicFailedBashTurn({ command: c.command, errorOutput: c.errorOutput }),
        ],
      })
      const res = await postPrepare(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: p.sessionId,
        headers: p.headers,
        rawBody: p.rawBody,
      })
      expect(res.status).toBe(200)
      expect(res.data.modified).toBe(false)
    }

    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
  })

  it('F8-T2-05: replaying an already-recorded failed tool_use_id on a subsequent turn preserves exact single <known-failure-matches> without doubling', async () => {
    const ns = 'ns-f8-t2-05'
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f8-205-',
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/replay-fail',
      records: [
        {
          type: 'error',
          scope: 'project',
          project: 'repo:replay-fail',
          errorText: 'SQLITE_BUSY: database table is locked in worker',
          errorType: 'SQLITE_BUSY',
          resolution: 'Configure busy_timeout=5000 on SQLite connection',
          sourceExcerpt: 'SQLITE_BUSY -> busy_timeout=5000',
          context: { project: 'repo:replay-fail', tool: 'Bash' },
        },
      ],
    })

    const sid = `sess-rf-${crypto.randomUUID()}`
    const turn1Messages = [
      { role: 'user', content: [{ type: 'text', text: 'Run worker' }] },
      ...buildAnthropicFailedBashTurn({
        toolUseId: 'toolu_same_id',
        command: 'bun run worker.ts',
        errorOutput: 'Exit code 1\nSQLITE_BUSY: database table is locked in worker',
      }),
    ]
    const p1 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/replay-fail',
      messages: turn1Messages,
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: p1.headers,
      rawBody: p1.rawBody,
    })
    expect(r1.status).toBe(200)
    expect(r1.data.modified).toBe(true)

    // Turn 2 continues after assistant ACK with an unrelated tool_result (same historical toolu_same_id still in messages[])
    const p2 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/replay-fail',
      messages: [
        ...turn1Messages,
        { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_next_ok', name: 'Read', input: { path: 'db.ts' } }] },
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_next_ok', is_error: false, content: 'const db = ...' }] },
      ],
    })
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: p2.headers,
      rawBody: p2.rawBody,
    })
    expect(r2.status).toBe(200)
    expect(r2.data.kind).toBe('replay')
    expect(r2.data.modified).toBe(true)

    const parsed1 = JSON.parse(r1.data.body!) as { messages: Array<{ content: unknown }> }
    const parsed2 = JSON.parse(r2.data.body!) as { messages: Array<{ content: unknown }> }
    expect(JSON.stringify(parsed2.messages[2])).toBe(JSON.stringify(parsed1.messages[2]))
    const occurrences = (r2.data.body!.match(/<known-failure-matches>/g) ?? []).length
    expect(occurrences).toBe(1)
  })
})

// ===========================================================================
// F9: Deterministic Turn-Anchored Injection & Replay (12 tests: 6 T1 + 6 T2)
// ===========================================================================

describe('F9: Deterministic Turn-Anchored Injection & Replay', () => {
  it('F9-T1-01: 0 extra content blocks, cache_control ttl=1h preserved, and prefix_hash & cacheBreakpoints invariant', async () => {
    const ns = 'ns-f9-t1-01'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(30) })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f9-101-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/cache-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:cache-app',
          what: 'Preserve cache_control ttl 1h on tools and system blocks',
          where: 'src/proxy.ts',
          evidence: 'Prevents Anthropic cache miss',
          confidence: 'verified',
          sourceExcerpt: 'Preserve cache_control ttl 1h on tools and system blocks',
        },
      ],
    })

    enqueueStage2Selection(anthropic, [0])
    const payload = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/cache-app',
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: '<system-reminder>Context</system-reminder>' },
            {
              type: 'text',
              text: 'How should cache_control ttl=1h be preserved in cache-app?',
              cache_control: { type: 'ephemeral', ttl: '1h' },
            },
          ],
        },
      ],
    })
    const beforeRaw = JSON.stringify(payload.body)
    const beforePrefixHash = computeAnthropicPrefixHash(payload.body)
    const beforeBreakpoints = countCacheBreakpoints(beforeRaw)

    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: payload.sessionId,
      headers: payload.headers,
      rawBody: beforeRaw,
    })

    expect(res.status).toBe(200)
    expect(res.data.modified).toBe(true)
    const afterObj = JSON.parse(res.data.body!) as {
      tools: unknown
      system: unknown
      messages: Array<{ content: Array<{ type: string; text: string; cache_control?: unknown }> }>
    }

    expect(afterObj.messages[0].content).toHaveLength(2)
    expect(afterObj.messages[0].content[1].cache_control).toEqual({
      type: 'ephemeral',
      ttl: '1h',
    })
    expect(afterObj.messages[0].content[1].text).toContain('<prior-knowledge>')
    expect(computeAnthropicPrefixHash(afterObj as unknown as Record<string, unknown>)).toBe(
      beforePrefixHash
    )
    expect(countCacheBreakpoints(res.data.body!)).toBe(beforeBreakpoints)
  })

  it('F9-T1-02: multi-turn byte-identical historical replay in CC across Turn 1 -> Turn 2 (tool continuation) -> Turn 3 without re-calling OpenRouter/Haiku for Turn 1', async () => {
    const ns = 'ns-f9-t1-02'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) =>
          text.includes('Turn 1') || text.includes('SQLite')
            ? makeBasisVector(31)
            : makeBasisVector(32),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f9-102-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/replay-cc',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:replay-cc',
          what: 'SQLite connection opens with WAL mode in replay-cc',
          where: 'src/db.ts',
          evidence: 'Verified in Turn 1',
          confidence: 'verified',
          sourceExcerpt: 'SQLite connection opens with WAL mode in replay-cc',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:replay-cc',
          what: 'MCP server binds on /v1/memory/mcp endpoint',
          where: 'src/mcp.ts',
          evidence: 'Verified in Turn 3',
          confidence: 'verified',
          sourceExcerpt: 'MCP server binds on /v1/memory/mcp endpoint',
        },
      ],
    })

    const sid = `sess-rep-cc-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])
    const t1 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/replay-cc',
      prompt: 'How does SQLite open in replay-cc?',
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t1.headers,
      rawBody: t1.rawBody,
    })
    expect(r1.data.modified).toBe(true)
    const t1Upstream = JSON.parse(r1.data.body!) as { messages: unknown[] }
    const t1Msg0Json = JSON.stringify(t1Upstream.messages[0])

    // Turn 2: tool continuation -> 0 OpenRouter & 0 Anthropic calls; messages[0] byte-identical
    openRouter.requests.length = 0
    anthropic.requests.length = 0
    const t2Msgs = [
      ...(t1.body.messages as Array<Record<string, unknown>>),
      { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_t2', name: 'Read', input: { path: 'src/db.ts' } }] },
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_t2', is_error: false, content: 'wal' }] },
    ]
    const t2 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/replay-cc',
      messages: t2Msgs,
    })
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t2.headers,
      rawBody: t2.rawBody,
    })
    expect(r2.data.kind).toBe('replay')
    expect(r2.data.modified).toBe(true)
    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
    const t2Upstream = JSON.parse(r2.data.body!) as { messages: unknown[] }
    expect(JSON.stringify(t2Upstream.messages[0])).toBe(t1Msg0Json)

    // Turn 3: new human prompt -> messages[0] STILL byte-identical to Turn 1
    enqueueStage2Selection(anthropic, [0])
    const t3Msgs = [
      ...t2Msgs,
      { role: 'assistant', content: [{ type: 'text', text: 'WAL is enabled.' }] },
      { role: 'user', content: [{ type: 'text', text: 'Which route mounts the MCP server in replay-cc?' }] },
    ]
    const t3 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/replay-cc',
      messages: t3Msgs,
    })
    const r3 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t3.headers,
      rawBody: t3.rawBody,
    })
    expect(r3.data.kind).toBe('prompt')
    expect(r3.data.modified).toBe(true)
    const t3Upstream = JSON.parse(r3.data.body!) as { messages: unknown[] }
    expect(JSON.stringify(t3Upstream.messages[0])).toBe(t1Msg0Json)
    expect(JSON.stringify(t3Upstream.messages[4])).toContain('/v1/memory/mcp')
  })

  it('F9-T1-03: multi-turn replay in Codex (store=false) re-splices Turn 1 exact <prior-knowledge> into input[1] with 0 extra items or parts', async () => {
    const ns = 'ns-f9-t1-03'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(33) })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f9-103-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/replay-cx',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:replay-cx',
          what: 'Codex replay keeps input[1] byte-identical across turns',
          where: 'src/turn-injector.ts',
          evidence: 'Prefix caching requirement',
          confidence: 'verified',
          sourceExcerpt: 'Codex replay keeps input[1] byte-identical',
        },
      ],
    })

    const sid = `sess-rep-cx-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])
    const t1 = buildCodexResponsesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/replay-cx',
      prompt: 'How does Codex replay keep prefix cache intact?',
      store: false,
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sid,
      headers: t1.headers,
      rawBody: t1.rawBody,
    })
    expect(r1.data.modified).toBe(true)
    const p1Obj = JSON.parse(r1.data.body!) as { input: Array<{ content: unknown[] }> }

    const t2 = buildCodexResponsesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/replay-cx',
      store: false,
      input: [
        ...(t1.body.input as Array<Record<string, unknown>>),
        { type: 'function_call', call_id: 'call_rep_1', name: 'shell', arguments: '{"command":"ls"}' },
        { type: 'function_call_output', call_id: 'call_rep_1', output: 'Exit code: 0\nok' },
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
    expect(r2.data.kind).toBe('replay')
    expect(r2.data.modified).toBe(true)
    const p2Obj = JSON.parse(r2.data.body!) as { input: Array<{ content: unknown[] }> }
    expect(p2Obj.input).toHaveLength(4)
    expect(p2Obj.input[1].content).toHaveLength(1)
    expect(JSON.stringify(p2Obj.input[1])).toBe(JSON.stringify(p1Obj.input[1]))
  })

  it('F9-T1-04: lossless JSON preserves >MAX_SAFE_INTEGER (9007199254740993), -0, 1.00, and 1e-7 verbatim after injection', async () => {
    const ns = 'ns-f9-t1-04'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(34) })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f9-104-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/lossless-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:lossless-app',
          what: 'Use parseLosslessJson to protect arbitrary numeric lexemes',
          where: 'src/lossless-json.ts',
          evidence: 'Preserves int64 and trailing decimals',
          confidence: 'verified',
          sourceExcerpt: 'Use parseLosslessJson to protect arbitrary numeric lexemes',
        },
      ],
    })

    enqueueStage2Selection(anthropic, [0])
    const base = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/lossless-app',
      prompt: 'How does lossless-app preserve large numeric tokens?',
    })
    // Inject raw lossless numeric lexemes directly into the JSON text
    const rawWithNumerics = base.rawBody.replace(
      '"max_tokens":4096',
      '"max_tokens":4096,"x_big":9007199254740993,"x_neg_zero":-0,"x_dec":1.00,"x_sci":1e-7'
    )

    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: base.sessionId,
      headers: base.headers,
      rawBody: rawWithNumerics,
    })

    expect(res.status).toBe(200)
    expect(res.data.modified).toBe(true)
    expect(res.data.body).toContain('"x_big":9007199254740993')
    expect(res.data.body).toContain('"x_neg_zero":-0')
    expect(res.data.body).toContain('"x_dec":1.00')
    expect(res.data.body).toContain('"x_sci":1e-7')
  })

  it('F9-T1-05: tool_use_id and Codex call_id anchoring replays failed-Bash injection deterministically on subsequent turns', async () => {
    const ns = 'ns-f9-t1-05'
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f9-105-',
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/anchor-tool',
      records: [
        {
          type: 'error',
          scope: 'project',
          project: 'repo:anchor-tool',
          errorText: 'ERR_TLS_CERT_ALTNAME_INVALID hostname mismatch',
          errorType: 'TLSError',
          resolution: 'Pass --tls-server-name matching certificate SAN',
          sourceExcerpt: 'ERR_TLS_CERT_ALTNAME_INVALID -> --tls-server-name',
          context: { project: 'repo:anchor-tool', tool: 'Bash' },
        },
      ],
    })

    // Codex call_id anchoring across turns
    const sid = `sess-call-anchor-${crypto.randomUUID()}`
    const turn1Input = [
      {
        type: 'message',
        role: 'user',
        content: [{ type: 'input_text', text: '<environment_context><cwd>/Users/dev/work/anchor-tool</cwd></environment_context>' }],
      },
      { type: 'function_call', call_id: 'call_tls_1', name: 'shell', arguments: '{"command":"curl https://bad.local"}' },
      { type: 'function_call_output', call_id: 'call_tls_1', output: 'Exit code: 1\nERR_TLS_CERT_ALTNAME_INVALID hostname mismatch' },
    ]
    const cx1 = buildCodexResponsesPayload({ sessionId: sid, input: turn1Input })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sid,
      headers: cx1.headers,
      rawBody: cx1.rawBody,
    })
    expect(r1.data.kind).toBe('failure')
    expect(r1.data.modified).toBe(true)
    const injected1 = JSON.parse(r1.data.body!) as { input: Array<{ output?: string }> }
    expect(injected1.input[2].output).toContain('<known-failure-matches>')

    const cx2 = buildCodexResponsesPayload({
      sessionId: sid,
      input: [
        ...turn1Input,
        { type: 'function_call', call_id: 'call_ok_2', name: 'shell', arguments: '{"command":"echo ok"}' },
        { type: 'function_call_output', call_id: 'call_ok_2', output: 'Exit code: 0\nok' },
      ],
    })
    const r2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sid,
      headers: cx2.headers,
      rawBody: cx2.rawBody,
    })
    expect(r2.data.kind).toBe('replay')
    expect(r2.data.modified).toBe(true)
    const injected2 = JSON.parse(r2.data.body!) as { input: Array<{ output?: string }> }
    expect(injected2.input[2].output).toBe(injected1.input[2].output)
  })

  it('F9-T1-06: session_injections SQLite table persists session_id, provider, anchor_key, anchor_kind, occurrence_idx, injected_text, memory_ids_json', async () => {
    const ns = 'ns-f9-t1-06'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(35) })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f9-106-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/sql-inj',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:sql-inj',
          what: 'session_injections stores anchor_key, anchor_kind, and memory_ids_json',
          where: 'src/db.ts',
          evidence: 'SQLite schema',
          confidence: 'verified',
          sourceExcerpt: 'session_injections stores anchor_key, anchor_kind, and memory_ids_json',
        },
      ],
    })

    enqueueStage2Selection(anthropic, [0])
    const sid = `sess-sql-inj-${crypto.randomUUID()}`
    const p = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/sql-inj',
      prompt: 'How are injection anchors persisted in SQLite?',
    })
    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: p.headers,
      rawBody: p.rawBody,
    })
    expect(res.data.modified).toBe(true)

    const db = openMemoryDbReadOnly(dir.dbPath(ns))
    try {
      const cols = db
        .query<{ name: string }>('PRAGMA table_info(session_injections)')
        .all()
        .map((c) => c.name)
      for (const expectedCol of [
        'session_id',
        'provider',
        'anchor_key',
        'anchor_kind',
        'occurrence_idx',
        'injected_text',
        'memory_ids_json',
      ]) {
        expect(cols).toContain(expectedCol)
      }

      const row = db
        .query<{
          session_id: string
          provider: string
          anchor_key: string
          anchor_kind: string
          occurrence_idx: number
          injected_text: string
          memory_ids_json: string
        }>('SELECT session_id, provider, anchor_key, anchor_kind, occurrence_idx, injected_text, memory_ids_json FROM session_injections WHERE session_id = ?')
        .get(sid)
      expect(row).not.toBeNull()
      expect(row!.provider).toBe('anthropic')
      expect(row!.anchor_key.length).toBeGreaterThan(0)
      expect(row!.anchor_kind).toBe('prompt')
      expect(row!.occurrence_idx).toBe(0)
      expect(row!.injected_text).toContain('<prior-knowledge>')
      expect(JSON.parse(row!.memory_ids_json)).toEqual(res.data.injectedIds)
    } finally {
      db.close()
    }
  })

  it('F9-T2-01: duplicate identical prompts in one session get distinct occurrence_idx (0 vs 1) without cross-turn leakage', async () => {
    const ns = 'ns-f9-t2-01'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(36) })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f9-201-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/dup-prompt',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:dup-prompt',
          what: 'Duplicate prompts disambiguate using occurrence_idx in session_injections',
          where: 'src/turn-injector.ts',
          evidence: 'Prevents Turn 1 injection from drifting to Turn 2',
          confidence: 'verified',
          sourceExcerpt: 'Duplicate prompts disambiguate using occurrence_idx',
        },
      ],
    })

    const sid = `sess-dup-${crypto.randomUUID()}`
    const identicalPrompt = 'check failing tests in src/turn-injector.ts'

    // Turn 1: injects into messages[0] (occurrence_idx = 0)
    enqueueStage2Selection(anthropic, [0])
    const t1 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/dup-prompt',
      prompt: identicalPrompt,
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t1.headers,
      rawBody: t1.rawBody,
    })
    expect(r1.data.modified).toBe(true)

    // Turn 2: exact same human prompt text appears again at messages[2] (occurrence_idx = 1)
    // Memory from Turn 1 is suppressed in same epoch, so Turn 2 gets NO new injection, while Turn 1 replays ONLY in messages[0]!
    enqueueStage2Selection(anthropic, [0])
    const t2 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/dup-prompt',
      messages: [
        { role: 'user', content: [{ type: 'text', text: identicalPrompt }] },
        { role: 'assistant', content: [{ type: 'text', text: 'First check done.' }] },
        { role: 'user', content: [{ type: 'text', text: identicalPrompt }] },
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
    expect(r2.data.modified).toBe(true)

    const p2 = JSON.parse(r2.data.body!) as {
      messages: Array<{ content: Array<{ text: string }> }>
    }
    expect(p2.messages[0].content[0].text).toContain('<prior-knowledge>')
    expect(p2.messages[2].content[0].text).toBe(identicalPrompt)
    expect(p2.messages[2].content[0].text).not.toContain('<prior-knowledge>')

    const db = openMemoryDbReadOnly(dir.dbPath(ns))
    try {
      const rows = db
        .query<{ occurrence_idx: number }>('SELECT occurrence_idx FROM session_injections WHERE session_id = ?')
        .all(sid)
      expect(rows.map((r) => r.occurrence_idx)).toEqual([0])
    } finally {
      db.close()
    }
  })

  it('F9-T2-02: appends inside plain string content or inside only the last text block of multi-block content without altering block count', async () => {
    const ns = 'ns-f9-t2-02'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(37) })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f9-202-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/block-shape',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:block-shape',
          what: 'Block injector handles both string content and array text blocks',
          where: 'src/turn-injector.ts',
          evidence: 'Zero extra blocks invariant',
          confidence: 'verified',
          sourceExcerpt: 'Block injector handles both string content and array text blocks',
        },
      ],
    })

    // 1. Plain string content stays a string
    enqueueStage2Selection(anthropic, [0])
    const strPayload = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/block-shape',
      messages: [{ role: 'user', content: 'How does block injector handle string content?' }],
    })
    const rStr = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: strPayload.sessionId,
      headers: strPayload.headers,
      rawBody: strPayload.rawBody,
    })
    expect(rStr.data.modified).toBe(true)
    const pStr = JSON.parse(rStr.data.body!) as { messages: Array<{ content: unknown }> }
    expect(typeof pStr.messages[0].content).toBe('string')
    expect(pStr.messages[0].content as string).toContain('<prior-knowledge>')

    // 2. Multi-block array appends ONLY to last text block
    enqueueStage2Selection(anthropic, [0])
    const arrPayload = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/block-shape',
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: '<system-reminder>Header note</system-reminder>' },
            {
              type: 'text',
              text: 'How does block injector handle array text blocks?',
              cache_control: { type: 'ephemeral' },
            },
          ],
        },
      ],
    })
    const rArr = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: arrPayload.sessionId,
      headers: arrPayload.headers,
      rawBody: arrPayload.rawBody,
    })
    expect(rArr.data.modified).toBe(true)
    const pArr = JSON.parse(rArr.data.body!) as {
      messages: Array<{ content: Array<{ text: string; cache_control?: unknown }> }>
    }
    expect(pArr.messages[0].content).toHaveLength(2)
    expect(pArr.messages[0].content[0].text).toBe('<system-reminder>Header note</system-reminder>')
    expect(pArr.messages[0].content[1].text).toContain('<prior-knowledge>')
    expect(pArr.messages[0].content[1].cache_control).toEqual({ type: 'ephemeral' })
  })

  it('F9-T2-03: Codex previous_response_id delta mode injects Turn 2 cleanly without re-injecting Turn 1 or resetting epoch', async () => {
    const ns = 'ns-f9-t2-03'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) =>
          text.includes('alpha') ? makeBasisVector(38) : makeBasisVector(39),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f9-203-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/prev-resp',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:prev-resp',
          what: 'alpha service uses port 7001',
          where: 'alpha.ts',
          evidence: 'Config',
          confidence: 'verified',
          sourceExcerpt: 'alpha service uses port 7001',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:prev-resp',
          what: 'beta service uses port 7002',
          where: 'beta.ts',
          evidence: 'Config',
          confidence: 'verified',
          sourceExcerpt: 'beta service uses port 7002',
        },
      ],
    })

    const sid = `sess-prev-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])
    const t1 = buildCodexResponsesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/prev-resp',
      prompt: 'Which port does alpha service use?',
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sid,
      headers: t1.headers,
      rawBody: t1.rawBody,
    })
    expect(r1.data.modified).toBe(true)

    enqueueStage2Selection(anthropic, [0])
    const t2 = buildCodexResponsesPayload({
      sessionId: sid,
      previousResponseId: 'resp_turn_1',
      input: [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Which port does beta service use?' }] }],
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
    expect(r2.data.compacted).not.toBe(true)
    expect(r2.data.modified).toBe(true)
    expect(r2.data.body).toContain('port 7002')
    expect(r2.data.body).not.toContain('port 7001')
  })

  it('F9-T2-04: no-op / abstention returns modified=false with zero body mutation', async () => {
    const ns = 'ns-f9-t2-04'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(40) })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f9-204-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/noop-body',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:noop-body',
          what: 'Some discovery in noop-body',
          where: 'src/a.ts',
          evidence: 'Note',
          confidence: 'verified',
          sourceExcerpt: 'Some discovery in noop-body',
        },
      ],
    })

    enqueueStage2Selection(anthropic, [], 'not relevant')
    const p = buildAnthropicMessagesPayload({
      cwd: '/Users/dev/work/noop-body',
      prompt: 'How do we configure webpack plugins in noop-body?',
    })
    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: p.sessionId,
      headers: p.headers,
      rawBody: p.rawBody,
    })
    expect(res.status).toBe(200)
    expect(res.data.modified).toBe(false)
    expect(res.data.injectedCount).toBe(0)
    expect(res.data.body === undefined || res.data.body === p.rawBody).toBe(true)
  })

  it('F9-T2-05: restart durability — restarting sidecar with same MEMORY_DATA_DIR replays Turn 1 byte-identically from SQLite', async () => {
    const ns = 'ns-f9-t2-05'
    const dir = trackDir(createEphemeralDataDir('cm-f9-205-'))
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(41) })
    )
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const s1 = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-test',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-mem-test',
      })
    )

    await seedMemoriesViaObserve({
      sidecar: s1,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/durability',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:durability',
          what: 'Replay anchors survive sidecar process restart via SQLite',
          where: 'src/db.ts',
          evidence: 'Persisted in session_injections',
          confidence: 'verified',
          sourceExcerpt: 'Replay anchors survive sidecar process restart',
        },
      ],
    })

    const sid = `sess-restart-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])
    const t1 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/durability',
      prompt: 'Do replay anchors survive a sidecar restart?',
    })
    const r1 = await postPrepare(s1, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t1.headers,
      rawBody: t1.rawBody,
    })
    expect(r1.data.modified).toBe(true)
    const t1Msg0 = JSON.stringify((JSON.parse(r1.data.body!) as { messages: unknown[] }).messages[0])

    // Stop sidecar 1 and boot fresh sidecar 2 on same dataDir
    await s1.stop()
    const s2 = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-test',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-mem-test',
      })
    )

    openRouter.requests.length = 0
    anthropic.requests.length = 0
    const t2 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/durability',
      messages: [
        ...(t1.body.messages as Array<Record<string, unknown>>),
        { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_rst', name: 'Read', input: { path: 'a.ts' } }] },
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_rst', is_error: false, content: 'ok' }] },
      ],
    })
    const r2 = await postPrepare(s2, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t2.headers,
      rawBody: t2.rawBody,
    })
    expect(r2.status).toBe(200)
    expect(r2.data.kind).toBe('replay')
    expect(r2.data.modified).toBe(true)
    expect(openRouter.requests).toHaveLength(0)
    expect(anthropic.requests).toHaveLength(0)
    const t2Msg0 = JSON.stringify((JSON.parse(r2.data.body!) as { messages: unknown[] }).messages[0])
    expect(t2Msg0).toBe(t1Msg0)
  })

  it('F9-T2-06: Unicode, newlines, ANSI escapes, quotes, and emojis in prompt/memory preserve valid JSON and deterministic replay anchor hashes', async () => {
    const ns = 'ns-f9-t2-06'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(42) })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f9-206-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/unicode-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:unicode-app',
          what: 'Handle "quoted" paths, emojis 🚀, and \\u001b[31mANSI\\u001b[0m safely',
          where: 'src/escape.ts',
          evidence: 'UTF-8 JSON roundtrip',
          confidence: 'verified',
          sourceExcerpt: 'Handle "quoted" paths and emojis safely',
        },
      ],
    })

    const sid = `sess-uni-${crypto.randomUUID()}`
    const trickyPrompt = 'Why did "esc" 🚀\n\u001b[31mFAIL\u001b[0m in unicode-app?'
    enqueueStage2Selection(anthropic, [0])
    const t1 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/unicode-app',
      prompt: trickyPrompt,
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
    const parsed1 = JSON.parse(r1.data.body!) as { messages: unknown[] }
    const msg0Json = JSON.stringify(parsed1.messages[0])

    const t2 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/unicode-app',
      messages: [
        ...(t1.body.messages as Array<Record<string, unknown>>),
        { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_uni', name: 'Bash', input: { command: 'echo ok' } }] },
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_uni', is_error: false, content: 'ok' }] },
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
    expect(r2.data.kind).toBe('replay')
    expect(r2.data.modified).toBe(true)
    const parsed2 = JSON.parse(r2.data.body!) as { messages: unknown[] }
    expect(JSON.stringify(parsed2.messages[0])).toBe(msg0Json)
  })
})

// ===========================================================================
// F10: Compaction Detection & Ledger Reset (10 tests: 5 T1 + 5 T2)
// ===========================================================================

describe('F10: Compaction Detection & Ledger Reset', () => {
  it('F10-T1-01: CC missing-anchor / messages shrink detection marks compacted=true, increments epoch, and allows re-injecting M1 post-compaction', async () => {
    const ns = 'ns-f10-t1-01'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(50) })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f10-101-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/cmp-cc',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:cmp-cc',
          what: 'Always run drizzle-kit push --force on staging DB',
          where: 'package.json',
          evidence: 'Required after schema change',
          confidence: 'verified',
          sourceExcerpt: 'Always run drizzle-kit push --force on staging DB',
        },
      ],
    })

    const sid = `sess-cc-cmp-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])
    const t1Msgs: Array<Record<string, unknown>> = [
      { role: 'user', content: [{ type: 'text', text: 'How do we push staging schema changes? ' + 'padding '.repeat(120) }] },
    ]
    const t1 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/cmp-cc',
      messages: t1Msgs,
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t1.headers,
      rawBody: t1.rawBody,
    })
    expect(r1.data.modified).toBe(true)
    const m1Id = r1.data.injectedIds[0]!

    // Grow conversation through turns 2-3
    const t3Msgs: Array<Record<string, unknown>> = [
      ...t1Msgs,
      { role: 'assistant', content: [{ type: 'text', text: 'Use drizzle-kit push --force. ' + 'detail '.repeat(150) }] },
      { role: 'user', content: [{ type: 'text', text: 'Checking config files now. ' + 'detail '.repeat(150) }] },
      { role: 'assistant', content: [{ type: 'text', text: 'Checked config files.' }] },
    ]
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: JSON.stringify({ ...t1.body, messages: t3Msgs }),
      assistantText: 'Checked config files.',
    })

    // Turn 4: compacted summary replaces old Turn 1..3 messages (old anchor gone & progressBytes shrunk sharply)
    enqueueStage2Selection(anthropic, [0])
    const t4 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/cmp-cc',
      messages: [
        { role: 'user', content: [{ type: 'text', text: 'Summary of earlier work. How do we push staging schema changes again?' }] },
      ],
    })
    const r4 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t4.headers,
      rawBody: t4.rawBody,
    })

    expect(r4.status).toBe(200)
    expect(r4.data.modified).toBe(true)
    expect(r4.data.injectedIds).toEqual([m1Id])
    const db4 = openMemoryDbReadOnly(dir.dbPath(ns))
    try {
      const row4 = db4
        .query<{ compaction_epoch: number }>('SELECT compaction_epoch FROM active_sessions WHERE session_id = ?')
        .get(sid)
      expect(row4?.compaction_epoch).toBeGreaterThanOrEqual(1)
    } finally {
      db4.close()
    }
  })

  it('F10-T1-02: explicit CC compaction headers (x-cc-compaction-request, x-claude-code-compaction, x-claude-code-context-compacted) trigger compaction reset', async () => {
    const ns = 'ns-f10-t1-02'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(51) })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f10-102-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/cmp-hdr',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:cmp-hdr',
          what: 'Compaction header resets suppression epoch cleanly',
          where: 'src/session.ts',
          evidence: 'Epoch bump',
          confidence: 'verified',
          sourceExcerpt: 'Compaction header resets suppression epoch',
        },
      ],
    })

    for (const hdr of [
      'x-cc-compaction-request',
      'x-claude-code-compaction',
      'x-claude-code-context-compacted',
    ]) {
      const sid = `sess-hdr-${hdr}-${crypto.randomUUID()}`
      enqueueStage2Selection(anthropic, [0])
      const t1 = buildAnthropicMessagesPayload({
        sessionId: sid,
        cwd: '/Users/dev/work/cmp-hdr',
        prompt: 'How does compaction header reset the epoch?',
      })
      const r1 = await postPrepare(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: sid,
        headers: t1.headers,
        rawBody: t1.rawBody,
      })
      expect(r1.data.modified).toBe(true)

      const cmpReq = buildAnthropicMessagesPayload({
        sessionId: sid,
        cwd: '/Users/dev/work/cmp-hdr',
        prompt: 'Compact conversation history.',
        extraHeaders: { [hdr]: '1' },
      })
      const rCmp = await postPrepare(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: sid,
        headers: cmpReq.headers,
        rawBody: cmpReq.rawBody,
      })
      expect(rCmp.status).toBe(200)
      expect(rCmp.data.kind).toBe(hdr === 'x-claude-code-context-compacted' ? 'prompt' : 'compaction')

      enqueueStage2Selection(anthropic, [0])
      const t2 = buildAnthropicMessagesPayload({
        sessionId: sid,
        cwd: '/Users/dev/work/cmp-hdr',
        prompt: 'Explain compaction header epoch reset again.',
      })
      const r2 = await postPrepare(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: sid,
        headers: t2.headers,
        rawBody: t2.rawBody,
      })
      expect(r2.data.modified).toBe(true)
      expect(r2.data.injectedIds).toEqual(r1.data.injectedIds)
    }
  })

  it('F10-T1-03: Codex /codex/responses/compact or request_kind=compact resets Codex session compaction epoch in SQLite', async () => {
    const ns = 'ns-f10-t1-03'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(52) })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f10-103-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/cx-epoch',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:cx-epoch',
          what: 'Codex compact bumps compaction_epoch in active_sessions',
          where: 'src/session.ts',
          evidence: 'Epoch ledger reset',
          confidence: 'verified',
          sourceExcerpt: 'Codex compact bumps compaction_epoch',
        },
      ],
    })

    const sid = `sess-cx-epoch-${crypto.randomUUID()}`
    const t1 = buildCodexResponsesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/cx-epoch',
      prompt: 'How does Codex compact track epochs?',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sid,
      headers: t1.headers,
      requestBody: t1.rawBody,
      assistantText: 'Checking active_sessions.',
    })

    const compact = buildCodexCompactPayload({ sessionId: sid })
    const rCmp = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sid,
      headers: compact.headers,
      rawBody: compact.rawBody,
    })
    expect(rCmp.status).toBe(200)
    expect(rCmp.data.kind).toBe('compaction')

    // Upstream 2xx compaction completion arrives via /v1/memory/observe (isCompaction: true)
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sid,
      isCompaction: true,
    })

    const bumped = await waitForCondition(async () => {
      const db = openMemoryDbReadOnly(dir.dbPath(ns))
      try {
        const row = db
          .query<{ compaction_epoch: number }>('SELECT compaction_epoch FROM active_sessions WHERE session_id = ?')
          .get(sid)
        return (row?.compaction_epoch ?? 0) >= 1
      } finally {
        db.close()
      }
    }, 3000)
    expect(bumped).toBe(true)
  })

  it('F10-T1-04: pre-compaction extraction flush extracts buffered active_sessions turns via Anthropic mock when compaction occurs', async () => {
    const ns = 'ns-f10-t1-04'
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f10-104-',
    })

    const sid = `sess-flush-${crypto.randomUUID()}`
    const turn = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/flush-app',
      prompt: 'Investigate why proxy timeouts happen on large SSE streams.',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: turn.rawBody,
      assistantText: 'SSE streams require idleTimeout: 0 on Bun.serve.',
    })

    anthropic.requests.length = 0
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [
            {
              type: 'discovery',
              scope: 'project',
              project: 'repo:flush-app',
              what: 'Bun.serve SSE endpoints must set idleTimeout: 0',
              where: 'src/server.ts',
              evidence: 'Prevents 10s SSE connection drops',
              confidence: 'verified',
              sourceExcerpt: 'SSE streams require idleTimeout: 0 on Bun.serve',
            },
          ],
        },
      },
    })

    const compact = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/flush-app',
      prompt: 'Compact.',
      extraHeaders: { 'x-cc-compaction-request': '1' },
    })
    await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: compact.headers,
      rawBody: compact.rawBody,
    })

    const extracted = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      return recs.some((r) => String(r.what).includes('idleTimeout: 0'))
    }, 5000)
    expect(extracted).toBe(true)
    expect(anthropic.requests.length).toBeGreaterThanOrEqual(1)
  })

  it('F10-T1-05: post-compaction Turn N+1 starts a fresh replay anchor chain without mixing pre-compaction session_injections rows', async () => {
    const ns = 'ns-f10-t1-05'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) =>
          text.includes('ALPHA') ? makeBasisVector(53) : makeBasisVector(54),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f10-105-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/epoch-chain',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:epoch-chain',
          what: 'ALPHA_EPOCH_FACT pre-compaction memory',
          where: 'a.ts',
          evidence: 'Epoch 0',
          confidence: 'verified',
          sourceExcerpt: 'ALPHA_EPOCH_FACT pre-compaction memory',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:epoch-chain',
          what: 'BETA_EPOCH_FACT post-compaction memory',
          where: 'b.ts',
          evidence: 'Epoch 1',
          confidence: 'verified',
          sourceExcerpt: 'BETA_EPOCH_FACT post-compaction memory',
        },
      ],
    })

    const sid = `sess-chain-${crypto.randomUUID()}`
    const identicalQuestion = 'What is the configuration fact for epoch-chain?'
    enqueueStage2Selection(anthropic, [0])
    const pre = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/epoch-chain',
      prompt: `ALPHA ${identicalQuestion}`,
    })
    const rPre = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: pre.headers,
      rawBody: pre.rawBody,
    })
    expect(rPre.data.body).toContain('ALPHA_EPOCH_FACT')

    // Compact via explicit header
    const cmp = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/epoch-chain',
      prompt: 'Compact',
      extraHeaders: { 'x-claude-code-context-compacted': '1' },
    })
    await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: cmp.headers,
      rawBody: cmp.rawBody,
    })

    // Post-compaction Turn N+1
    enqueueStage2Selection(anthropic, [0])
    const post1 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/epoch-chain',
      prompt: `BETA ${identicalQuestion}`,
    })
    const rPost1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: post1.headers,
      rawBody: post1.rawBody,
    })
    expect(rPost1.data.modified).toBe(true)
    expect(rPost1.data.body).toContain('BETA_EPOCH_FACT')
    expect(rPost1.data.body).not.toContain('ALPHA_EPOCH_FACT')

    // Post-compaction Turn N+2 replay preserves BETA_EPOCH_FACT only
    const post2 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/epoch-chain',
      messages: [
        ...(post1.body.messages as Array<Record<string, unknown>>),
        { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_ep1', name: 'Read', input: { path: 'b.ts' } }] },
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_ep1', is_error: false, content: 'ok' }] },
      ],
    })
    const rPost2 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: post2.headers,
      rawBody: post2.rawBody,
    })
    expect(rPost2.data.kind).toBe('replay')
    expect(rPost2.data.body).toContain('BETA_EPOCH_FACT')
    expect(rPost2.data.body).not.toContain('ALPHA_EPOCH_FACT')
  })

  it('F10-T2-01: Codex previous_response_id delta mode with input.length === 1 after a long Turn 1 does NOT falsely trigger compaction reset', async () => {
    const ns = 'ns-f10-t2-01'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(55) })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f10-201-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/no-false-cmp',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:no-false-cmp',
          what: 'Shared memory X should stay suppressed across delta turns',
          where: 'src/x.ts',
          evidence: 'Same epoch',
          confidence: 'verified',
          sourceExcerpt: 'Shared memory X should stay suppressed',
        },
      ],
    })

    const sid = `sess-nofalse-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])
    const t1 = buildCodexResponsesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/no-false-cmp',
      input: [
        { type: 'message', role: 'user', content: [{ type: 'input_text', text: '<environment_context><cwd>/Users/dev/work/no-false-cmp</cwd></environment_context>' }] },
        { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Tell me about memory X ' + 'long '.repeat(200) }] },
      ],
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sid,
      headers: t1.headers,
      rawBody: t1.rawBody,
    })
    expect(r1.data.modified).toBe(true)

    enqueueStage2Selection(anthropic, [0])
    const t2 = buildCodexResponsesPayload({
      sessionId: sid,
      previousResponseId: 'resp_delta_1',
      input: [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Ask about memory X again' }] }],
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
    expect(r2.data.compacted).not.toBe(true)
    // Memory X was NOT reset so it stays suppressed in Turn 2
    expect(r2.data.injectedIds).toEqual([])
  })

  it('F10-T2-02: repeated back-to-back compaction signals on an already-reset/empty epoch are idempotent without duplicate extraction', async () => {
    const ns = 'ns-f10-t2-02'
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f10-202-',
    })

    const sid = `sess-idem-${crypto.randomUUID()}`
    const turn = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/idem-cmp',
      prompt: 'Set up WAL mode.',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: turn.rawBody,
      assistantText: 'Configured WAL mode.',
    })

    anthropic.requests.length = 0
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [
            {
              type: 'discovery',
              scope: 'project',
              project: 'repo:idem-cmp',
              what: 'Idempotent compaction flushes once',
              where: 'src/obs.ts',
              evidence: 'Single extraction run',
              confidence: 'verified',
              sourceExcerpt: 'Configured WAL mode.',
            },
          ],
        },
      },
    })

    for (let i = 0; i < 3; i += 1) {
      const cmp = buildCodexCompactPayload({ sessionId: sid })
      const res = await postPrepare(sidecar, {
        namespace: ns,
        provider: 'openai',
        path: '/codex/responses/compact',
        sessionId: sid,
        headers: cmp.headers,
        rawBody: cmp.rawBody,
      })
      expect(res.status).toBe(200)
    }

    await waitForCondition(async () => (await listMeRecords(sidecar, ns)).length >= 1)
    await Bun.sleep(150)
    // Extraction LLM called at most once for the buffered turn, not 3 times
    expect(anthropic.requests).toHaveLength(1)
  })

  it('F10-T2-03: compaction when buffered session has zero substantive events skips unnecessary LLM extraction while resetting suppression ledger', async () => {
    const ns = 'ns-f10-t2-03'
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f10-203-',
    })

    const sid = `sess-empty-cmp-${crypto.randomUUID()}`
    anthropic.requests.length = 0

    const cmp = buildCodexCompactPayload({ sessionId: sid })
    const res = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sid,
      headers: cmp.headers,
      rawBody: cmp.rawBody,
    })
    expect(res.status).toBe(200)
    await Bun.sleep(120)
    expect(anthropic.requests).toHaveLength(0)
  })

  it('F10-T2-04: independent sessions in same namespace — compacting Session A does NOT reset Session B suppression ledger or anchors', async () => {
    const ns = 'ns-f10-t2-04'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(56) })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f10-204-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/iso-sess',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:iso-sess',
          what: 'Shared project memory M1 for iso-sess',
          where: 'src/app.ts',
          evidence: 'Shared',
          confidence: 'verified',
          sourceExcerpt: 'Shared project memory M1 for iso-sess',
        },
      ],
    })

    const sidA = `sess-A-${crypto.randomUUID()}`
    const sidB = `sess-B-${crypto.randomUUID()}`

    // Both Session A and Session B inject M1 on Turn 1
    enqueueStage2Selection(anthropic, [0])
    const pA1 = buildAnthropicMessagesPayload({
      sessionId: sidA,
      cwd: '/Users/dev/work/iso-sess',
      prompt: 'How is iso-sess configured?',
    })
    const rA1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sidA,
      headers: pA1.headers,
      rawBody: pA1.rawBody,
    })
    expect(rA1.data.injectedIds).toHaveLength(1)

    enqueueStage2Selection(anthropic, [0])
    const pB1 = buildAnthropicMessagesPayload({
      sessionId: sidB,
      cwd: '/Users/dev/work/iso-sess',
      prompt: 'How is iso-sess configured?',
    })
    const rB1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sidB,
      headers: pB1.headers,
      rawBody: pB1.rawBody,
    })
    expect(rB1.data.injectedIds).toHaveLength(1)

    // Compact ONLY Session A
    const cmpA = buildCodexCompactPayload({ sessionId: sidA })
    await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sidA,
      headers: cmpA.headers,
      rawBody: cmpA.rawBody,
    })

    // Session B Turn 2 still suppresses M1 AND replays Session B's Turn 1 anchor
    enqueueStage2Selection(anthropic, [0])
    const pB2 = buildAnthropicMessagesPayload({
      sessionId: sidB,
      cwd: '/Users/dev/work/iso-sess',
      messages: [
        ...(pB1.body.messages as Array<Record<string, unknown>>),
        { role: 'assistant', content: [{ type: 'text', text: 'Checked.' }] },
        { role: 'user', content: [{ type: 'text', text: 'Tell me iso-sess configuration again?' }] },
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
    expect(rB2.data.compacted).not.toBe(true)
    expect(rB2.data.injectedIds).toEqual([])
    const parsedB2 = JSON.parse(rB2.data.body!) as {
      messages: Array<{ content: Array<{ text: string }> }>
    }
    expect(parsedB2.messages[0].content[0].text).toContain('Shared project memory M1')
  })

  it('F10-T2-05: compaction with failed Anthropic extraction LLM (500) still resets suppression ledger cleanly for Turn N+1', async () => {
    const ns = 'ns-f10-t2-05'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(57) })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f10-205-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/fail-ext-cmp',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:fail-ext-cmp',
          what: 'Memory survives compaction extraction outage',
          where: 'src/ext.ts',
          evidence: 'Resilient epoch reset',
          confidence: 'verified',
          sourceExcerpt: 'Memory survives compaction extraction outage',
        },
      ],
    })

    const sid = `sess-failcmp-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])
    const t1 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/fail-ext-cmp',
      prompt: 'Does memory survive compaction extraction outage?',
    })
    const r1 = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: t1.headers,
      rawBody: t1.rawBody,
    })
    expect(r1.data.modified).toBe(true)

    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: t1.rawBody,
      assistantText: 'Yes it should.',
    })

    // Compaction extraction LLM fails with 500
    anthropic.enqueueResponse({ status: 500 })
    const cmp = buildCodexCompactPayload({ sessionId: sid })
    const rCmp = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sid,
      headers: cmp.headers,
      rawBody: cmp.rawBody,
    })
    expect(rCmp.status).toBe(200)

    // Next turn still retrieves memory cleanly in new epoch
    enqueueStage2Selection(anthropic, [0])
    const t2 = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/fail-ext-cmp',
      prompt: 'Check memory after compaction extraction outage.',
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
    expect(r2.data.modified).toBe(true)
    expect(r2.data.injectedIds).toEqual(r1.data.injectedIds)
  })
})

// ===========================================================================
// F11: Async Session Observer & Triggers (10 tests: 5 T1 + 5 T2)
// ===========================================================================

describe('F11: Async Session Observer & Triggers', () => {
  it('F11-T1-01: POST /v1/memory/observe returns 202 in <500ms even when Anthropic mock has 800ms latency and persists active_sessions', async () => {
    const ns = 'ns-f11-t1-01'
    const anthropic = trackAnthropic(startMockAnthropicProxyServer({ latencyMs: 800 }))
    const { dir, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f11-101-',
      anthropic,
    })

    const sid = `sess-obs-fast-${crypto.randomUUID()}`
    const turn = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/obs-app',
      prompt: 'Verify async observe non-blocking return time.',
    })

    const obs = await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: turn.rawBody,
      assistantText: 'Observe returned immediately.',
    })
    expect(obs.status).toBe(202)
    expect(obs.elapsedMs).toBeLessThan(500)

    const persisted = await waitForCondition(async () => {
      const db = openMemoryDbReadOnly(dir.dbPath(ns))
      try {
        const row = db
          .query<{ session_id: string; provider: string }>('SELECT session_id, provider FROM active_sessions WHERE session_id = ?')
          .get(sid)
        return Boolean(row && row.provider === 'anthropic')
      } finally {
        db.close()
      }
    }, 3000)
    expect(persisted).toBe(true)
  })

  it('F11-T1-02: compaction trigger extracts via AI_PROXY_INTERNAL_URL (x-ai-proxy-internal-memory: 1), embeds via OpenRouter (data_collection: deny), writes memories & extraction_runs', async () => {
    const ns = 'ns-f11-t1-02'
    const { dir, openRouter, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f11-102-',
    })

    const sid = `sess-obs-cmp-${crypto.randomUUID()}`
    const turn = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/ext-run',
      prompt: 'Record the systemd cgroup MemoryMax limit.',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: turn.rawBody,
      assistantText: 'Set MemoryMax=1G and CPUQuota=80% in ai-proxy-memory.service.',
    })

    openRouter.requests.length = 0
    anthropic.requests.length = 0
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [
            {
              type: 'discovery',
              scope: 'project',
              project: 'repo:ext-run',
              what: 'ai-proxy-memory.service enforces MemoryMax=1G and CPUQuota=80%',
              where: 'deploy/ai-proxy-memory.service',
              evidence: 'Systemd unit resource limit',
              confidence: 'verified',
              sourceExcerpt: 'Set MemoryMax=1G and CPUQuota=80%',
            },
          ],
        },
      },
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

    const done = await waitForCondition(async () => (await listMeRecords(sidecar, ns)).length >= 1, 5000)
    expect(done).toBe(true)

    expect(anthropic.requests.length).toBeGreaterThanOrEqual(1)
    expect(anthropic.requests[0]!.internalMemoryHeader).toBe('1')
    expect(openRouter.requests.length).toBeGreaterThanOrEqual(1)
    expect(
      (openRouter.requests[0]!.body?.provider as Record<string, unknown> | undefined)?.data_collection
    ).toBe('deny')

    const db = openMemoryDbReadOnly(dir.dbPath(ns))
    try {
      const memCount = db.query<{ c: number }>('SELECT COUNT(*) AS c FROM memories').get()
      const runCount = db.query<{ c: number }>('SELECT COUNT(*) AS c FROM extraction_runs').get()
      expect(memCount!.c).toBeGreaterThanOrEqual(1)
      expect(runCount!.c).toBeGreaterThanOrEqual(1)
    } finally {
      db.close()
    }
  })

  it('F11-T1-03: marathon checkpoint (>80K new chars without compaction) triggers incremental extraction and advances last_extracted_event_idx', async () => {
    const ns = 'ns-f11-t1-03'
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f11-103-',
    })

    const sid = `sess-marathon-${crypto.randomUUID()}`
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [
            {
              type: 'discovery',
              scope: 'project',
              project: 'repo:marathon',
              what: 'Marathon checkpoint triggers incremental extraction over 80K chars',
              where: 'src/session-observer.ts',
              evidence: 'Extracted mid-session without compaction',
              confidence: 'verified',
              sourceExcerpt: 'Marathon checkpoint triggers incremental extraction',
            },
          ],
        },
      },
    })

    const largeAssistantBlob = 'MARATHON_EVIDENCE '.repeat(1400) // ~25.2K chars per turn
    for (let i = 0; i < 4; i += 1) {
      const turn = buildAnthropicMessagesPayload({
        sessionId: sid,
        cwd: '/Users/dev/work/marathon',
        prompt: `Marathon turn ${i + 1}: analyze subsystem ${i + 1} logs.`,
      })
      const res = await postObserve(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: sid,
        requestBody: turn.rawBody,
        assistantText: `Turn ${i + 1}: ${largeAssistantBlob}`,
      })
      expect(res.status).toBe(202)
    }

    const extracted = await waitForCondition(
      async () => (await listMeRecords(sidecar, ns)).length >= 1,
      6000
    )
    expect(extracted).toBe(true)

    const db = openMemoryDbReadOnly(dir.dbPath(ns))
    try {
      const row = db
        .query<{ last_extracted_event_idx: number }>('SELECT last_extracted_event_idx FROM active_sessions WHERE session_id = ?')
        .get(sid)
      expect(row).not.toBeNull()
      expect(row!.last_extracted_event_idx).toBeGreaterThan(0)
    } finally {
      db.close()
    }
  })

  it('F11-T1-04: merged usefulness rating uses a single emit_records call with helpfulMemoryIds and increments usage_count in SQLite', async () => {
    const ns = 'ns-f11-t1-04'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(60) })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f11-104-',
      openRouter,
    })

    const seeded = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/useful-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:useful-app',
          what: 'Always pass --frozen-lockfile in useful-app CI',
          where: 'ci.yml',
          evidence: 'Prevents lockfile drift',
          confidence: 'verified',
          sourceExcerpt: 'Always pass --frozen-lockfile in useful-app CI',
        },
      ],
    })
    const targetId = seeded[0]!.id

    const sid = `sess-use-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])
    const turn = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/useful-app',
      prompt: 'How do we prevent lockfile drift in useful-app CI?',
    })
    const prep = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: turn.headers,
      rawBody: turn.rawBody,
    })
    expect(prep.data.injectedIds).toEqual([targetId])

    anthropic.requests.length = 0
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [],
          helpfulMemoryIds: [targetId],
        },
      },
    })

    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: turn.rawBody,
      assistantText: 'Added --frozen-lockfile to ci.yml.',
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
      const db = openMemoryDbReadOnly(dir.dbPath(ns))
      try {
        const row = db
          .query<{ usage_count: number }>('SELECT usage_count FROM memories WHERE id = ?')
          .get(targetId)
        return (row?.usage_count ?? 0) >= 1
      } finally {
        db.close()
      }
    }, 5000)
    expect(updated).toBe(true)

    // Merged usefulness rating: exactly 1 Anthropic extraction call (no separate emit_usefulness)
    expect(anthropic.requests).toHaveLength(1)
    expect(anthropic.requests[0]!.rawBody.toLowerCase()).not.toContain('emit_usefulness')
  })

  it('F11-T1-05: idle session trigger (via short MEMORY_SESSION_IDLE_MS + MEMORY_IDLE_SWEEP_INTERVAL_MS) extracts turns and prunes active_sessions', async () => {
    const ns = 'ns-f11-t1-05'
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f11-105-',
      extraEnv: {
        MEMORY_SESSION_IDLE_MS: '250',
        MEMORY_IDLE_SWEEP_INTERVAL_MS: '100',
      },
    })

    const sid = `sess-idle-${crypto.randomUUID()}`
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [
            {
              type: 'discovery',
              scope: 'project',
              project: 'repo:idle-app',
              what: 'Idle sweep extracts and prunes stale active_sessions rows',
              where: 'src/session-observer.ts',
              evidence: 'Triggered after idle threshold',
              confidence: 'verified',
              sourceExcerpt: 'Idle sweep extracts and prunes active_sessions',
            },
          ],
        },
      },
    })

    const turn = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/idle-app',
      prompt: 'Document the idle sweep cleanup behavior.',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: turn.rawBody,
      assistantText: 'Idle sweep extracts remaining turns and prunes active_sessions.',
    })

    const extractedAndPruned = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      if (recs.length === 0) return false
      const db = openMemoryDbReadOnly(dir.dbPath(ns))
      try {
        const row = db
          .query<{ session_id: string; events_json: string; pruned_at: number | null }>(
            'SELECT session_id, events_json, pruned_at FROM active_sessions WHERE session_id = ?'
          )
          .get(sid)
        return row === null || (row.pruned_at !== null && row.events_json === '[]')
      } finally {
        db.close()
      }
    }, 5000)

    expect(extractedAndPruned).toBe(true)
  })

  it('F11-T2-01: bounded queue backpressure — burst of 100 concurrent /observe calls never crashes or returns 500, and /health + /prepare stay <200ms', async () => {
    const ns = 'ns-f11-t2-01'
    const anthropic = trackAnthropic(startMockAnthropicProxyServer({ latencyMs: 100 }))
    const { sidecar } = await startFixtureSidecar({
      prefix: 'cm-f11-201-',
      anthropic,
    })

    const burst = Array.from({ length: 100 }, (_, i) => {
      const p = buildAnthropicMessagesPayload({
        sessionId: `sess-burst-${i}`,
        cwd: '/Users/dev/work/burst-app',
        prompt: `Burst prompt ${i}`,
      })
      return postObserve(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: p.sessionId,
        requestBody: p.rawBody,
        assistantText: `Burst reply ${i}`,
      })
    })

    const results = await Promise.all(burst)
    for (const r of results) {
      expect(r.status).toBeLessThan(500)
      expect([202, 429, 503].includes(r.status)).toBe(true)
    }

    const tHealth0 = performance.now()
    const health = await sidecar.health()
    expect(health.status).toBe(200)
    expect(health.body.ok).toBe(true)
    expect(performance.now() - tHealth0).toBeLessThan(200)

    const trivial = buildAnthropicMessagesPayload({ prompt: 'thanks' })
    const prep = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: trivial.sessionId,
      headers: trivial.headers,
      rawBody: trivial.rawBody,
    })
    expect(prep.status).toBe(200)
    expect(prep.elapsedMs).toBeLessThan(200)
  })

  it('F11-T2-02: hallucinated or non-injected UUID in helpfulMemoryIds is ignored cleanly without corrupting usage_count', async () => {
    const ns = 'ns-f11-t2-02'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(61) })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f11-202-',
      openRouter,
    })

    const seeded = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/hal-app',
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:hal-app',
          what: 'Real memory A injected in Turn 1',
          where: 'a.ts',
          evidence: 'Real',
          confidence: 'verified',
          sourceExcerpt: 'Real memory A',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:hal-app',
          what: 'Uninjected memory B never shown in session',
          where: 'b.ts',
          evidence: 'Uninjected',
          confidence: 'verified',
          sourceExcerpt: 'Uninjected memory B',
        },
      ],
      reconcileActions: [{ action: 'ADD', reason: 'Distinct uninjected memory for F11-T2-02' }],
    })

    const memA = seeded.find((r) => String(r.what).includes('Real memory A'))!
    const memB = seeded.find((r) => String(r.what).includes('Uninjected memory B'))!

    const sid = `sess-hal-${crypto.randomUUID()}`
    enqueueStage2Selection(anthropic, [0])
    const turn = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/hal-app',
      prompt: 'Explain Real memory A in hal-app.',
    })
    const prep = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      headers: turn.headers,
      rawBody: turn.rawBody,
    })
    expect(prep.data.injectedIds).toEqual([memA.id])

    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [],
          helpfulMemoryIds: [
            memA.id,
            memB.id, // exists in DB but NOT injected in this session!
            '00000000-0000-4000-8000-000000000999', // completely hallucinated UUID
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
      assistantText: 'Used Real memory A.',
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
      const db = openMemoryDbReadOnly(dir.dbPath(ns))
      try {
        const a = db.query<{ usage_count: number }>('SELECT usage_count FROM memories WHERE id = ?').get(memA.id)
        return (a?.usage_count ?? 0) === 1
      } finally {
        db.close()
      }
    }, 5000)
    expect(updated).toBe(true)

    const db = openMemoryDbReadOnly(dir.dbPath(ns))
    try {
      const b = db.query<{ usage_count: number }>('SELECT usage_count FROM memories WHERE id = ?').get(memB.id)
      expect(b!.usage_count).toBe(0)
    } finally {
      db.close()
    }
  })

  it('F11-T2-03: Anthropic extraction failure (429/500, stop_reason=refusal, or missing tool_use) logs gracefully in extraction_runs without crashing', async () => {
    const ns = 'ns-f11-t2-03'
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f11-203-',
    })

    const failureModes: Array<Record<string, unknown>> = [
      { status: 429 },
      { stopReason: 'refusal', text: 'Cannot comply' },
      { stopReason: 'end_turn', text: 'Plain text without emit_records tool call' },
    ]

    for (let i = 0; i < failureModes.length; i += 1) {
      const sid = `sess-extfail-${i}-${crypto.randomUUID()}`
      const turn = buildAnthropicMessagesPayload({
        sessionId: sid,
        cwd: '/Users/dev/work/fail-obs',
        prompt: `Failure mode test ${i}`,
      })
      await postObserve(sidecar, {
        namespace: ns,
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: sid,
        requestBody: turn.rawBody,
        assistantText: `Assistant turn ${i}`,
      })
      anthropic.enqueueResponse(failureModes[i]!)
      const cmp = buildCodexCompactPayload({ sessionId: sid })
      await postObserve(sidecar, {
        namespace: ns,
        provider: 'openai',
        path: '/codex/responses/compact',
        sessionId: sid,
        requestBody: cmp.rawBody,
        assistantText: 'Compacted.',
      })
    }

    const runsRecorded = await waitForCondition(async () => {
      const db = openMemoryDbReadOnly(dir.dbPath(ns))
      try {
        const row = db.query<{ c: number }>('SELECT COUNT(*) AS c FROM extraction_runs').get()
        return (row?.c ?? 0) >= 3
      } finally {
        db.close()
      }
    }, 5000)
    expect(runsRecorded).toBe(true)

    const health = await sidecar.health()
    expect(health.status).toBe(200)
    expect(health.body.ok).toBe(true)
  })

  it('F11-T2-04: prompt_too_long error from Anthropic triggers automatic transcript truncation retry and succeeds', async () => {
    const ns = 'ns-f11-t2-04'
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f11-204-',
    })

    const sid = `sess-ptl-${crypto.randomUUID()}`
    const turn = buildAnthropicMessagesPayload({
      sessionId: sid,
      cwd: '/Users/dev/work/ptl-app',
      prompt: 'Analyze large trace log: ' + 'trace_entry '.repeat(600),
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: turn.rawBody,
      assistantText: 'Root cause found: ' + 'stack_frame '.repeat(600),
    })

    anthropic.requests.length = 0
    anthropic.enqueueResponse(
      {
        status: 400,
        errorBody: {
          type: 'error',
          error: {
            type: 'invalid_request_error',
            message: 'prompt is too long: 210000 tokens > 200000 maximum',
          },
        },
      },
      {
        toolUse: {
          name: 'emit_records',
          input: {
            records: [
              {
                type: 'discovery',
                scope: 'project',
                project: 'repo:ptl-app',
                what: 'Truncated transcript retry succeeds after prompt_too_long',
                where: 'src/extract.ts',
                evidence: 'Retry narrowed transcript length',
                confidence: 'verified',
                sourceExcerpt: 'Root cause found',
              },
            ],
          },
        },
      }
    )

    const cmp = buildCodexCompactPayload({ sessionId: sid })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sid,
      requestBody: cmp.rawBody,
      assistantText: 'Compacted.',
    })

    const saved = await waitForCondition(
      async () => (await listMeRecords(sidecar, ns)).length >= 1,
      5000
    )
    expect(saved).toBe(true)
    expect(anthropic.requests.length).toBeGreaterThanOrEqual(2)
    expect(anthropic.requests[1]!.rawBody.length).toBeLessThan(anthropic.requests[0]!.rawBody.length)
  })

  it('F11-T2-05: both Anthropic tool calls and Codex function_call/assistant deltas observed via /observe extract into shared namespace DB', async () => {
    const ns = 'ns-f11-t2-05'
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f11-205-',
    })

    // 1. Anthropic tool call delta
    const sidCc = `sess-shared-cc-${crypto.randomUUID()}`
    const ccTurn = buildAnthropicMessagesPayload({
      sessionId: sidCc,
      cwd: '/Users/dev/work/shared-ns',
      prompt: 'Check migration script.',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sidCc,
      requestBody: ccTurn.rawBody,
      assistantText: 'Ran migration script cleanly.',
      toolCalls: [{ id: 'toolu_sh1', name: 'Bash', input: { command: 'bun run migrate' } }],
    })
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [
            {
              type: 'discovery',
              scope: 'project',
              project: 'repo:shared-ns',
              what: 'CC_OBSERVED_FACT migration script ran cleanly',
              where: 'src/migrate.ts',
              evidence: 'CC observe',
              confidence: 'verified',
              sourceExcerpt: 'Ran migration script cleanly.',
            },
          ],
        },
      },
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sidCc,
      requestBody: buildCodexCompactPayload({ sessionId: sidCc }).rawBody,
      assistantText: 'Compacted.',
    })

    // 2. Codex function_call delta
    const sidCx = `sess-shared-cx-${crypto.randomUUID()}`
    const cxTurn = buildCodexResponsesPayload({
      sessionId: sidCx,
      cwd: '/Users/dev/work/shared-ns',
      prompt: 'Verify rollback script.',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses',
      sessionId: sidCx,
      requestBody: cxTurn.rawBody,
      assistantText: 'Rollback script verified.',
      toolCalls: [{ id: 'call_sh2', name: 'shell', input: { command: 'bun run rollback --dry-run' } }],
    })
    anthropic.enqueueResponse({
      toolUse: {
        name: 'emit_records',
        input: {
          records: [
            {
              type: 'discovery',
              scope: 'project',
              project: 'repo:shared-ns',
              what: 'CODEX_OBSERVED_FACT rollback supports --dry-run',
              where: 'src/rollback.ts',
              evidence: 'Codex observe',
              confidence: 'verified',
              sourceExcerpt: 'Rollback script verified.',
            },
          ],
        },
      },
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sidCx,
      requestBody: buildCodexCompactPayload({ sessionId: sidCx }).rawBody,
      assistantText: 'Compacted.',
    })

    const bothSaved = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      return (
        recs.some((r) => String(r.what).includes('CC_OBSERVED_FACT')) &&
        recs.some((r) => String(r.what).includes('CODEX_OBSERVED_FACT'))
      )
    }, 5000)
    expect(bothSaved).toBe(true)
  })
})

// ===========================================================================
// F12: Write-Time Reconciliation & Maintenance (10 tests: 5 T1 + 5 T2)
// ===========================================================================

describe('F12: Write-Time Reconciliation & Maintenance', () => {
  it('F12-T1-01: write-time ADD — inserts directly without reconciliation LLM when no neighbor >= 0.70, and inserts on ADD decision when neighbor >= 0.70', async () => {
    const ns = 'ns-f12-t1-01'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) =>
          text.includes('SUBSYSTEM_ONE') ? makeBasisVector(0) : makeBasisVector(1), // orthogonal = 0.0 cosine
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f12-101-',
      openRouter,
    })

    // 1. First record -> 0 neighbors -> 1 LLM call (emit_records only, NO emit_reconciliation_decision)
    anthropic.requests.length = 0
    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:sample-project',
          what: 'SUBSYSTEM_ONE uses port 4001',
          where: 'sub1.ts',
          evidence: 'Config',
          confidence: 'verified',
          sourceExcerpt: 'SUBSYSTEM_ONE uses port 4001',
        },
      ],
    })
    expect(anthropic.requests).toHaveLength(1)

    // 2. Second orthogonal record (cosine = 0.0 < 0.70) -> NO reconcile LLM call
    anthropic.requests.length = 0
    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      expectedTotal: 2,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:sample-project',
          what: 'SUBSYSTEM_TWO uses port 4002',
          where: 'sub2.ts',
          evidence: 'Config',
          confidence: 'verified',
          sourceExcerpt: 'SUBSYSTEM_TWO uses port 4002',
        },
      ],
    })
    expect(anthropic.requests).toHaveLength(1)

    // 3. Third record with neighbor >= 0.70 + explicit ADD decision -> invokes reconcile LLM and inserts
    openRouter.setBehavior({
      vectorGenerator: () => makeCosineVector(0.85, 0, 2),
    })
    anthropic.requests.length = 0
    const all = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      expectedTotal: 3,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:sample-project',
          what: 'SUBSYSTEM_THREE distinct component on port 4003',
          where: 'sub3.ts',
          evidence: 'Config',
          confidence: 'verified',
          sourceExcerpt: 'SUBSYSTEM_THREE distinct component on port 4003',
        },
      ],
      reconcileActions: [{ action: 'ADD', reason: 'Distinct subsystem' }],
    })
    expect(all).toHaveLength(3)
    expect(anthropic.requests.length).toBeGreaterThanOrEqual(2)
    expect(
      anthropic.requests.some((r) => r.rawBody.toLowerCase().includes('emit_reconciliation_decision'))
    ).toBe(true)
  })

  it('F12-T1-02: write-time NOOP skips inserting paraphrase when neighbor >= 0.70 and emit_reconciliation_decision returns NOOP', async () => {
    const ns = 'ns-f12-t1-02'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(0) })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f12-102-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:sample-project',
          what: 'Enable WAL mode on SQLite for concurrent readers',
          where: 'src/db.ts',
          evidence: 'Original discovery',
          confidence: 'verified',
          sourceExcerpt: 'Enable WAL mode on SQLite',
        },
      ],
    })

    // Incoming paraphrase (different core statement, similarity 1.0 >= 0.70) + NOOP
    const sid = `sess-noop-${crypto.randomUUID()}`
    anthropic.enqueueResponse(
      {
        toolUse: {
          name: 'emit_records',
          input: {
            records: [
              {
                type: 'discovery',
                scope: 'project',
                project: 'repo:sample-project',
                what: 'Turn on SQLite write-ahead logging to support parallel reads',
                where: 'src/db.ts',
                evidence: 'Paraphrase',
                confidence: 'verified',
                sourceExcerpt: 'Turn on SQLite write-ahead logging',
              },
            ],
          },
        },
      },
      {
        toolUse: {
          name: 'emit_reconciliation_decision',
          input: { action: 'NOOP', targetIndex: 0, reason: 'Duplicate paraphrase' },
        },
      }
    )

    const turn = buildAnthropicMessagesPayload({
      sessionId: sid,
      prompt:
        'Note SQLite WAL configuration for concurrent readers and verify write-time reconciliation detects paraphrases above the 0.70 cosine threshold without creating duplicate discovery records in the namespace database.',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: turn.rawBody,
      assistantText:
        'Noted: turning on SQLite write-ahead logging supports parallel readers across connections and should be reconciled against the existing WAL mode discovery via emit_reconciliation_decision NOOP.',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sid,
      requestBody: buildCodexCompactPayload({ sessionId: sid }).rawBody,
      assistantText: 'Compacted.',
    })

    await waitForCondition(
      async () =>
        anthropic.requests.some((r) => r.rawBody.toLowerCase().includes('emit_reconciliation_decision')),
      5000
    )
    await Bun.sleep(150)
    const after = await listMeRecords(sidecar, ns)
    expect(after).toHaveLength(1)
    expect(after[0]!.what).toBe('Enable WAL mode on SQLite for concurrent readers')
  })

  it('F12-T1-03: write-time UPDATE modifies existing neighbor in-place (same ID, updated resolution, last_used bumped)', async () => {
    const ns = 'ns-f12-t1-03'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(0) })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f12-103-',
      openRouter,
    })

    const initial = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      records: [
        {
          type: 'error',
          scope: 'project',
          errorText: 'SQLITE_BUSY on concurrent writes',
          errorType: 'SQLITE_BUSY',
          resolution: 'initial fix',
          sourceExcerpt: 'SQLITE_BUSY -> initial fix',
          context: { project: 'repo:sample-project', tool: 'Bash' },
        },
      ],
    })
    const origId = initial[0]!.id

    const dbBefore = openMemoryDbReadOnly(dir.dbPath(ns))
    let prevLastUsed = 0
    try {
      prevLastUsed = dbBefore
        .query<{ last_used: number }>('SELECT last_used FROM memories WHERE id = ?')
        .get(origId)!.last_used
    } finally {
      dbBefore.close()
    }
    await Bun.sleep(20)

    const sid = `sess-upd-${crypto.randomUUID()}`
    anthropic.enqueueResponse(
      {
        toolUse: {
          name: 'emit_records',
          input: {
            records: [
              {
                type: 'error',
                scope: 'project',
                errorText: 'SQLITE_BUSY during parallel proxy ingestion',
                errorType: 'SQLITE_BUSY',
                resolution: 'refined fix: set busy_timeout=5000 and WAL',
                sourceExcerpt: 'SQLITE_BUSY -> refined fix',
                context: { project: 'repo:sample-project', tool: 'Bash' },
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
            reason: 'Refines resolution details',
            mergedUpdates: { resolution: 'refined fix: set busy_timeout=5000 and WAL' },
          },
        },
      }
    )

    const turn = buildAnthropicMessagesPayload({ sessionId: sid, prompt: 'Document refined fix.' })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: turn.rawBody,
      assistantText: 'Refined.',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sid,
      requestBody: buildCodexCompactPayload({ sessionId: sid }).rawBody,
      assistantText: 'Compacted.',
    })

    const updated = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      return recs.some((r) => r.id === origId && String(r.resolution).includes('refined fix'))
    }, 5000)
    expect(updated).toBe(true)

    const all = await listMeRecords(sidecar, ns)
    expect(all).toHaveLength(1)

    const dbAfter = openMemoryDbReadOnly(dir.dbPath(ns))
    try {
      const afterLastUsed = dbAfter
        .query<{ last_used: number }>('SELECT last_used FROM memories WHERE id = ?')
        .get(origId)!.last_used
      expect(afterLastUsed).toBeGreaterThanOrEqual(prevLastUsed)
    } finally {
      dbAfter.close()
    }
  })

  it('F12-T1-04: write-time SUPERSEDE inserts new record, marks target deprecated=1 with superseding_record_id, and excludes old from retrieval', async () => {
    const ns = 'ns-f12-t1-04'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(0) })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f12-104-',
      openRouter,
    })

    const initial = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:sample-project',
          what: 'OLD_SETTING embeddingDim defaults to 4096 on proxy server',
          where: 'src/config.ts',
          evidence: 'v0.1 design',
          confidence: 'verified',
          sourceExcerpt: 'OLD_SETTING embeddingDim defaults to 4096',
        },
      ],
    })
    const oldId = initial[0]!.id

    const updated = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      expectedTotal: 2,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:sample-project',
          what: 'NEW_SETTING embeddingDim is 1024-dim MRL Float32 on proxy server',
          where: 'src/config.ts',
          evidence: 'v0.2 MRL migration',
          confidence: 'verified',
          sourceExcerpt: 'NEW_SETTING embeddingDim is 1024-dim MRL Float32',
        },
      ],
      reconcileActions: [
        { action: 'SUPERSEDE', targetIndex: 0, reason: 'Replaced 4096 with 1024 MRL' },
      ],
    })

    const newRec = updated.find((r) => String(r.what).includes('NEW_SETTING'))!
    expect(newRec).toBeDefined()

    const db = openMemoryDbReadOnly(dir.dbPath(ns))
    try {
      const oldRow = db
        .query<{ deprecated: number; superseding_record_id: string | null }>(
          'SELECT deprecated, superseding_record_id FROM memories WHERE id = ?'
        )
        .get(oldId)
      expect(oldRow).not.toBeNull()
      expect(oldRow!.deprecated).toBe(1)
      expect(oldRow!.superseding_record_id).toBe(newRec.id)
    } finally {
      db.close()
    }

    // Subsequent retrieval returns only newRec, never oldId
    enqueueStage2Selection(anthropic, [0])
    const q = buildAnthropicMessagesPayload({
      prompt: 'What is embeddingDim on proxy server?',
    })
    const prep = await postPrepare(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: q.sessionId,
      headers: q.headers,
      rawBody: q.rawBody,
    })
    expect(prep.data.injectedIds).toEqual([newRec.id])
    expect(prep.data.body).not.toContain('OLD_SETTING')
  })

  it('F12-T1-05: volatility (stable/evolving/ephemeral) and ttlDays persist in SQLite and appear in /v1/memory/me/records and /me/export', async () => {
    const ns = 'ns-f12-t1-05'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (_t, i) => makeBasisVector(i + 70),
      })
    )
    const { dir, anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f12-105-',
      openRouter,
    })

    const seeded = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:sample-project',
          what: 'Stable architecture invariant: zero runtime npm dependencies',
          where: 'package.json',
          evidence: 'Deploy design',
          confidence: 'verified',
          volatility: 'stable',
          sourceExcerpt: 'Stable architecture invariant',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:sample-project',
          what: 'Temporary workaround flag --skip-warmup during migration',
          where: 'scripts/migrate.ts',
          evidence: 'Remove next week',
          confidence: 'verified',
          volatility: 'ephemeral',
          ttlDays: 7,
          sourceExcerpt: 'Temporary workaround flag',
        },
      ],
    })

    const stableRec = seeded.find((r) => String(r.what).includes('Stable architecture'))!
    const ephemRec = seeded.find((r) => String(r.what).includes('Temporary workaround'))!
    expect(stableRec.volatility).toBe('stable')
    expect(ephemRec.volatility).toBe('ephemeral')
    expect(ephemRec.ttlDays).toBe(7)

    const db = openMemoryDbReadOnly(dir.dbPath(ns))
    try {
      const row = db
        .query<{ volatility: string | null; ttl_days: number | null }>(
          'SELECT volatility, ttl_days FROM memories WHERE id = ?'
        )
        .get(ephemRec.id)
      expect(row).not.toBeNull()
      expect(row!.volatility).toBe('ephemeral')
      expect(row!.ttl_days).toBe(7)
    } finally {
      db.close()
    }

    const expRes = await sidecar.requestJson<unknown>('/v1/memory/me/export', {
      headers: {
        'x-memory-user-id': '1',
        'x-memory-namespace': ns,
        'x-memory-enabled': '1',
      },
    })
    expect(expRes.status).toBe(200)
    expect(expRes.raw).toContain('ephemeral')
    expect(expRes.raw).toContain('stable')
  })

  it('F12-T2-01: 0.70 cosine boundary — 0.69 neighbor skips emit_reconciliation_decision (ADD directly); 0.71 neighbor invokes it', async () => {
    const ns = 'ns-f12-t2-01'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) => {
          if (text.includes('ANCHOR_BASE')) return makeBasisVector(0)
          if (text.includes('NEAR_069')) return makeCosineVector(0.69, 0, 1)
          if (text.includes('NEAR_071')) return makeCosineVector(0.71, 0, 2)
          return makeBasisVector(5)
        },
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f12-201-',
      openRouter,
    })

    // Seed ANCHOR_BASE at basisVector(0)
    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:sample-project',
          what: 'ANCHOR_BASE database connection pool size is 8',
          where: 'db.ts',
          evidence: 'Baseline',
          confidence: 'verified',
          sourceExcerpt: 'ANCHOR_BASE database connection pool size is 8',
        },
      ],
    })

    // 1. 0.69 cosine neighbor -> must NOT invoke emit_reconciliation_decision
    anthropic.requests.length = 0
    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      expectedTotal: 2,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:sample-project',
          what: 'NEAR_069 Redis connection timeout is 500ms',
          where: 'redis.ts',
          evidence: 'Separate topic',
          confidence: 'verified',
          sourceExcerpt: 'NEAR_069 Redis connection timeout is 500ms',
        },
      ],
    })
    expect(
      anthropic.requests.some((r) => r.rawBody.toLowerCase().includes('emit_reconciliation_decision'))
    ).toBe(false)

    // 2. 0.71 cosine neighbor -> MUST invoke emit_reconciliation_decision
    anthropic.requests.length = 0
    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      expectedTotal: 3,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:sample-project',
          what: 'NEAR_071 SQLite pool uses WAL checkpoints',
          where: 'db.ts',
          evidence: 'Related',
          confidence: 'verified',
          sourceExcerpt: 'NEAR_071 SQLite pool uses WAL checkpoints',
        },
      ],
      reconcileActions: [{ action: 'ADD', reason: 'Distinct fact at 0.71' }],
    })
    expect(
      anthropic.requests.some((r) => r.rawBody.toLowerCase().includes('emit_reconciliation_decision'))
    ).toBe(true)
  })

  it('F12-T2-02: write-time reconciliation LLM error (500) falls back gracefully to threshold dedup (0.85) without dropping valid record at 0.80 cosine', async () => {
    const ns = 'ns-f12-t2-02'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) =>
          text.includes('BASE_EIGHTY') ? makeBasisVector(0) : makeCosineVector(0.8, 0, 1),
      })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f12-202-',
      openRouter,
    })

    await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:sample-project',
          what: 'BASE_EIGHTY service binds to Unix socket',
          where: 'srv.ts',
          evidence: 'Baseline',
          confidence: 'verified',
          sourceExcerpt: 'BASE_EIGHTY service binds to Unix socket',
        },
      ],
    })

    const sid = `sess-rec500-${crypto.randomUUID()}`
    anthropic.enqueueResponse(
      {
        toolUse: {
          name: 'emit_records',
          input: {
            records: [
              {
                type: 'discovery',
                scope: 'project',
                project: 'repo:sample-project',
                what: 'FALLBACK_VALID_KNOWLEDGE sidecar exposes /health over Unix socket',
                where: 'srv.ts',
                evidence: 'Distinct fact at 0.80',
                confidence: 'verified',
                sourceExcerpt: 'FALLBACK_VALID_KNOWLEDGE sidecar exposes /health',
              },
            ],
          },
        },
      },
      { status: 500 } // reconciliation LLM fails -> 0.80 < 0.85 fallback inserts!
    )

    const turn = buildAnthropicMessagesPayload({ sessionId: sid, prompt: 'Document /health endpoint.' })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: turn.rawBody,
      assistantText: 'Documented.',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sid,
      requestBody: buildCodexCompactPayload({ sessionId: sid }).rawBody,
      assistantText: 'Compacted.',
    })

    const saved = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      return recs.some((r) => String(r.what).includes('FALLBACK_VALID_KNOWLEDGE'))
    }, 5000)
    expect(saved).toBe(true)
  })

  it('F12-T2-03: sanitizeMergedUpdates schema guard blocks cross-type or protected fields (what, id, deprecated) on an error record UPDATE', async () => {
    const ns = 'ns-f12-t2-03'
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: () => makeBasisVector(0) })
    )
    const { anthropic, sidecar } = await startFixtureSidecar({
      prefix: 'cm-f12-203-',
      openRouter,
    })

    const seeded = await seedMemoriesViaObserve({
      sidecar,
      anthropic,
      namespace: ns,
      records: [
        {
          type: 'error',
          scope: 'project',
          errorText: 'ERR_SCHEMA_GUARD_TEST original error text',
          errorType: 'TestError',
          resolution: 'original resolution',
          sourceExcerpt: 'ERR_SCHEMA_GUARD_TEST',
          context: { project: 'repo:sample-project', tool: 'Bash' },
        },
      ],
    })
    const targetId = seeded[0]!.id

    const sid = `sess-guard-${crypto.randomUUID()}`
    anthropic.enqueueResponse(
      {
        toolUse: {
          name: 'emit_records',
          input: {
            records: [
              {
                type: 'error',
                scope: 'project',
                errorText: 'ERR_SCHEMA_GUARD_TEST refined error variant',
                errorType: 'TestError',
                resolution: 'clean validated resolution',
                sourceExcerpt: 'ERR_SCHEMA_GUARD_TEST refined',
                context: { project: 'repo:sample-project', tool: 'Bash' },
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
            reason: 'Update with polluted cross-type & protected fields',
            mergedUpdates: {
              id: 'hijacked-id',
              deprecated: true,
              what: 'cross-type discovery field must be stripped',
              resolution: 'clean validated resolution',
            },
          },
        },
      }
    )

    const turn = buildAnthropicMessagesPayload({ sessionId: sid, prompt: 'Refine error.' })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'anthropic',
      path: '/v1/messages',
      sessionId: sid,
      requestBody: turn.rawBody,
      assistantText: 'Refined.',
    })
    await postObserve(sidecar, {
      namespace: ns,
      provider: 'openai',
      path: '/codex/responses/compact',
      sessionId: sid,
      requestBody: buildCodexCompactPayload({ sessionId: sid }).rawBody,
      assistantText: 'Compacted.',
    })

    const updated = await waitForCondition(async () => {
      const recs = await listMeRecords(sidecar, ns)
      return recs.some((r) => r.id === targetId && r.resolution === 'clean validated resolution')
    }, 5000)
    expect(updated).toBe(true)

    const all = await listMeRecords(sidecar, ns)
    expect(all).toHaveLength(1)
    expect(all[0]!.id).toBe(targetId)
    expect(all[0]!.type).toBe('error')
    expect(all[0]!.deprecated).not.toBe(true)
    expect(all[0]!.what).toBeUndefined()
  })

  it('F12-T2-04: scheduled maintenance deprecates expired ephemeral (ttlDays) and low-quality [Tool Result...] records and logs maintenance_runs', async () => {
    const ns = 'ns-f12-t2-04'
    const dir = trackDir(createEphemeralDataDir('cm-f12-204-'))
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({ vectorGenerator: (_t, i) => makeBasisVector(i + 80) })
    )
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    // Step 1: Seed via real sidecar /observe so real DB schema & embeddings are created
    const s1 = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-test',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-mem-test',
      })
    )

    const seeded = await seedMemoriesViaObserve({
      sidecar: s1,
      anthropic,
      namespace: ns,
      records: [
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:maint-app',
          what: '[Tool Result] raw stdout dump from Bash tool',
          where: 'stdout',
          evidence: 'Low-quality artifact',
          confidence: 'tentative',
          sourceExcerpt: '[Tool Result] raw stdout dump',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:maint-app',
          what: 'EPHEMERAL_EXPIRED temporary migration lock flag',
          where: 'migrate.ts',
          evidence: 'Expires after 1 day',
          confidence: 'verified',
          volatility: 'ephemeral',
          ttlDays: 1,
          sourceExcerpt: 'EPHEMERAL_EXPIRED temporary migration lock flag',
        },
      ],
    })
    const qualityId = seeded.find((r) => String(r.what).includes('[Tool Result]'))!.id
    const ttlId = seeded.find((r) => String(r.what).includes('EPHEMERAL_EXPIRED'))!.id
    await s1.stop()

    // Step 2: Back-date the ephemeral record by 10 days (> ttlDays: 1) so TTL expiry triggers naturally
    const tenDaysAgo = Date.now() - 10 * 24 * 60 * 60 * 1000
    mutateSeededDbRowsForAging(dir.dbPath(ns), (db, cols, jsonCol) => {
      const sets: string[] = []
      if (cols.has('timestamp')) sets.push(`timestamp = ${tenDaysAgo}`)
      if (cols.has('last_used')) sets.push(`last_used = ${tenDaysAgo}`)
      if (sets.length > 0) {
        db.exec(`UPDATE memories SET ${sets.join(', ')} WHERE id = '${ttlId.replace(/'/g, "''")}'`)
      }
      if (jsonCol) {
        const row = db
          .query<{ raw: string }>(`SELECT ${jsonCol} AS raw FROM memories WHERE id = ?`)
          .get(ttlId)
        if (row?.raw) {
          const obj = JSON.parse(row.raw) as Record<string, unknown>
          obj.timestamp = tenDaysAgo
          obj.lastUsed = tenDaysAgo
          db.query(`UPDATE memories SET ${jsonCol} = ? WHERE id = ?`).run(JSON.stringify(obj), ttlId)
        }
      }
    })

    // Step 3: Restart sidecar with accelerated maintenance schedule
    const s2 = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-test',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-mem-test',
        extraEnv: {
          MEMORY_MAINTENANCE_INITIAL_DELAY_MS: '100',
          MEMORY_MAINTENANCE_INTERVAL_MS: '200',
        },
      })
    )

    const maintained = await waitForCondition(async () => {
      const db = openMemoryDbReadOnly(dir.dbPath(ns))
      try {
        const runs = db.query<{ c: number }>('SELECT COUNT(*) AS c FROM maintenance_runs').get()
        if ((runs?.c ?? 0) === 0) return false
        const qRow = db.query<{ deprecated: number }>('SELECT deprecated FROM memories WHERE id = ?').get(qualityId)
        const tRow = db.query<{ deprecated: number }>('SELECT deprecated FROM memories WHERE id = ?').get(ttlId)
        return qRow?.deprecated === 1 && tRow?.deprecated === 1
      } finally {
        db.close()
      }
    }, 6000)

    expect(maintained).toBe(true)
  })

  it('F12-T2-05: scheduled maintenance synthesizes warning from failure cluster, promotes high-utility record to global, and populates verdict_cache', async () => {
    const ns = 'ns-f12-t2-05'
    const dir = trackDir(createEphemeralDataDir('cm-f12-205-'))
    const openRouter = trackOpenRouter(
      startMockOpenRouterServer({
        vectorGenerator: (text) => {
          if (text.includes('FAIL_CLUSTER') || text.includes('npm publish')) return makeBasisVector(0)
          if (text.includes('DISC_CLUSTER')) return makeBasisVector(1)
          return makeBasisVector(2)
        },
      })
    )
    const anthropic = trackAnthropic(startMockAnthropicProxyServer())

    const s1 = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-test',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-mem-test',
      })
    )

    const seeded = await seedMemoriesViaObserve({
      sidecar: s1,
      anthropic,
      namespace: ns,
      cwd: '/Users/dev/work/synth-app',
      records: [
        {
          type: 'command',
          scope: 'project',
          command: 'npm publish # FAIL_CLUSTER ERR_NPM_PUBLISH_TAG missing --tag beta',
          exitCode: 1,
          outcome: 'failure',
          sourceExcerpt: 'FAIL_CLUSTER ERR_NPM_PUBLISH_TAG',
          context: {
            project: 'repo:synth-app',
            cwd: '/Users/dev/work/synth-app',
            intent: 'publish prerelease package',
          },
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:synth-app',
          what: 'Always pass --frozen-lockfile in CI to guarantee deterministic installs',
          where: 'ci.yml',
          evidence: 'Universal CI best practice',
          confidence: 'verified',
          sourceExcerpt: 'Always pass --frozen-lockfile in CI',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:synth-app',
          what: 'DISC_CLUSTER stage one state note about endpoint alpha',
          where: 'src/ep1.ts',
          evidence: 'Cluster A',
          confidence: 'verified',
          sourceExcerpt: 'DISC_CLUSTER stage one',
        },
        {
          type: 'discovery',
          scope: 'project',
          project: 'repo:synth-app',
          what: 'DISC_CLUSTER stage two note about endpoint beta',
          where: 'src/ep2.ts',
          evidence: 'Cluster B',
          confidence: 'verified',
          sourceExcerpt: 'DISC_CLUSTER stage two',
        },
      ],
      reconcileActions: [
        { action: 'ADD', reason: 'Keep both cluster discoveries for currentness check' },
      ],
    })

    const failRec = seeded.find((r) => String(r.command).includes('FAIL_CLUSTER'))!
    const promoRec = seeded.find((r) => String(r.what).includes('--frozen-lockfile'))!
    const disc1 = seeded.find((r) => String(r.what).includes('stage one'))!
    const disc2 = seeded.find((r) => String(r.what).includes('stage two'))!
    await s1.stop()

    // Seed failure_count >= 3 for warning synthesis & usage_count >= 5 for global promotion
    mutateSeededDbRowsForAging(dir.dbPath(ns), (db, cols, jsonCol) => {
      const updateCounters = (id: string, fields: Record<string, number>) => {
        const sqlAssigns: string[] = []
        if (cols.has('failure_count') && fields.failureCount !== undefined) {
          sqlAssigns.push(`failure_count = ${fields.failureCount}`)
        }
        if (cols.has('usage_count') && fields.usageCount !== undefined) {
          sqlAssigns.push(`usage_count = ${fields.usageCount}`)
        }
        if (cols.has('success_count') && fields.successCount !== undefined) {
          sqlAssigns.push(`success_count = ${fields.successCount}`)
        }
        if (sqlAssigns.length > 0) {
          db.exec(`UPDATE memories SET ${sqlAssigns.join(', ')} WHERE id = '${id.replace(/'/g, "''")}'`)
        }
        if (jsonCol) {
          const row = db
            .query<{ raw: string }>(`SELECT ${jsonCol} AS raw FROM memories WHERE id = ?`)
            .get(id)
          if (row?.raw) {
            const obj = JSON.parse(row.raw) as Record<string, unknown>
            Object.assign(obj, fields)
            db.query(`UPDATE memories SET ${jsonCol} = ? WHERE id = ?`).run(JSON.stringify(obj), id)
          }
        }
      }

      updateCounters(failRec.id, { failureCount: 4 })
      updateCounters(promoRec.id, { usageCount: 6, successCount: 6 })
    })

    // Dynamic Anthropic mock handler routing each maintenance runner's tool/prompt accurately
    anthropic.setResponse({
      handler: (req) => {
        const raw = req.rawBody
        if (raw.includes('emit_warning')) {
          return {
            toolUse: {
              name: 'emit_warning',
              input: {
                warning: {
                  avoid: 'Running npm publish without --tag on prereleases',
                  useInstead: 'Pass --tag beta on prerelease npm publish commands',
                  reason: 'ERR_NPM_PUBLISH_TAG rejects untagged prerelease publishes',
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
                  { id: disc1.id, verdict: 'current', reason: 'Still active' },
                  { id: disc2.id, verdict: 'historical_useful', reason: 'Useful context' },
                ],
                reason: 'No superseded records in cluster',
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
        // Global promotion expects JSON text
        return {
          text: JSON.stringify({
            shouldPromote: true,
            confidence: 'high',
            reason: 'Universal CI best practice across projects',
          }),
        }
      },
    })

    const s2 = trackSidecar(
      await spawnSidecar({
        transport: 'tcp',
        dataDir: dir.dir,
        openRouterBaseUrl: openRouter.baseUrl,
        openRouterApiKey: 'sk-or-test',
        aiProxyInternalUrl: anthropic.url,
        memoryProxyApiKey: 'ap-mem-test',
        extraEnv: {
          MEMORY_MAINTENANCE_INITIAL_DELAY_MS: '100',
          MEMORY_MAINTENANCE_INTERVAL_MS: '250',
        },
      })
    )

    const completed = await waitForCondition(async () => {
      const db = openMemoryDbReadOnly(dir.dbPath(ns))
      try {
        const promoRow = db.query<{ scope: string }>('SELECT scope FROM memories WHERE id = ?').get(promoRec.id)
        const warnRow = db.query<{ c: number }>(`SELECT COUNT(*) AS c FROM memories WHERE type = 'warning'`).get()
        const cacheRow = db.query<{ c: number }>('SELECT COUNT(*) AS c FROM verdict_cache').get()
        const runsRow = db.query<{ c: number }>('SELECT COUNT(*) AS c FROM maintenance_runs').get()
        return (
          promoRow?.scope === 'global' &&
          (warnRow?.c ?? 0) >= 1 &&
          (cacheRow?.c ?? 0) >= 1 &&
          (runsRow?.c ?? 0) >= 1
        )
      } finally {
        db.close()
      }
    }, 6000)

    expect(completed).toBe(true)
  })
})
