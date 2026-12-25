import { CompositeRetrievalStore } from './composite-store.js'
import type { TeamKnowledgeStore } from './team-store.js'
import {
  applyMemoryUpdateCore,
  asRecordType,
  asScope,
  deprecateMemoryCore,
  extractRepoProjectCandidates,
  extractSignalsFromPrompt,
  filterServerUserEditableSettings,
  isPlainObject,
  isTeamRecord,
  isTeamRecordId,
  mergeNearMisses,
  normalizePortableProject,
  restoreMemoryCore,
  retrieveContextCore,
  systemClock,
  type Clock,
  type EmbeddingClient,
  type ExtractionRunStatus,
  type LlmTransport,
  type MemoryMutationFailure,
  type NearMissRecord,
  type RecordScope,
  type RecordType,
  type RetrievalSettings,
  type RetrievalTelemetry,
  type ScoredRecord
} from '@claude-memory/core'
import { validateNamespace, type NamespaceDbPool } from './db.js'
import {
  BodyTooLargeError,
  errorJson,
  noStoreJson,
  readUtf8WithLimit,
  sanitizeClientErrorMessage
} from './http-utils.js'
import {
  buildRetrievalCoreDeps,
  capSettingsForDeadline,
  createScopedEmbedder
} from './retrieval-service.js'
import {
  formatMeRecordPayload,
  getExtractionRunDetail,
  getMemoryOverview,
  getSessionDetail,
  listExtractionRuns,
  listMaintenanceRuns,
  listSessions,
  setManualSessionVerdict,
  type ClientKind,
  type ListRecordsSort,
  type MemoryVerdict
} from './sqlite-analytics.js'
import {
  SettingsValidationError,
  createNamespaceAdapters,
  type PersistedNamespaceSettings
} from './store-adapter.js'
import type { VectorIndexCache } from './vector-index.js'
import { isWireProvider, type WireProvider } from './wire-types.js'

const ME_MAX_BODY_BYTES = 512 * 1024
const SIMULATE_MAX_PROMPT_CHARS = 4000
const SIMULATE_TIMEOUT_MS = 8_000
const SIMULATE_RERANK_RESERVE_MS = 1_000
const MAX_DAYS_FILTER = 365
const MAX_ENTITY_ID_CHARS = 200
const MAX_QUERY_Q_CHARS = 256
const MAX_QUERY_PROJECT_CHARS = 128
const MAX_QUERY_SESSION_ID_CHARS = 200

type SessionSort = 'recent' | 'injections' | 'helpful' | 'extracted' | 'turns'
type SessionStatusFilter = 'all' | 'active' | 'idle'
type SessionClientFilter = 'all' | ClientKind
type ExtractionStatusFilter = 'all' | ExtractionRunStatus

const SESSION_SORT_VALUES = new Set<SessionSort>([
  'recent',
  'injections',
  'helpful',
  'extracted',
  'turns'
])
const SESSION_STATUS_VALUES = new Set<SessionStatusFilter>(['all', 'active', 'idle'])
const SESSION_CLIENT_VALUES = new Set<SessionClientFilter>(['all', 'claude-code', 'codex', 'antigravity'])
const EXTRACTION_STATUS_VALUES = new Set<ExtractionStatusFilter>([
  'all',
  'completed',
  'partial',
  'skipped',
  'failed'
])
const RECORDS_SORT_VALUES = new Set<ListRecordsSort>(['recent', 'helpful', 'retrieved'])

export interface HandleMeRouteContext {
  teamStore?: TeamKnowledgeStore
  req: Request
  url: URL
  namespace: string
  openRouterApiKey?: string
  serverHasOpenRouterKey?: boolean
  dbPool: NamespaceDbPool
  vectorCache: VectorIndexCache
  baseEmbedder: EmbeddingClient
  llm?: LlmTransport
  getInProgressExtractionCount?: (namespace: string) => number
  isMaintenanceRunning?: (namespace: string) => boolean
  autoMaintenanceIntervalHours?: number
  clock?: Clock
}

type MeHttpMethod = 'GET' | 'POST' | 'PATCH' | 'PUT'

interface MeRouteRuntime {
  ctx: HandleMeRouteContext
  req: Request
  url: URL
  method: MeHttpMethod
  namespace: string
  clock: Clock
  effectiveOpenRouterApiKey: string | undefined
  adapters: ReturnType<typeof createNamespaceAdapters>
  params: readonly string[]
}

type MeRouteHandler = (rt: MeRouteRuntime) => Response | Promise<Response>

interface MeRouteEntry {
  pattern: string | RegExp
  methods: Partial<Record<MeHttpMethod, MeRouteHandler>>
}

function formatMeSettings(
  persisted: PersistedNamespaceSettings,
  namespace: string
): Record<string, unknown> {
  const cleanSettings = { ...(persisted.settings as unknown as Record<string, unknown>) }
  delete cleanSettings.openrouter_api_key
  delete cleanSettings.openRouterApiKey

  const cleanOverrides = { ...(persisted.overrides as unknown as Record<string, unknown>) }
  delete cleanOverrides.openrouter_api_key
  delete cleanOverrides.openRouterApiKey

  return {
    ...cleanSettings,
    topK: persisted.topK,
    autoExtract: persisted.autoExtract,
    autoInject: persisted.autoInject,
    settingsVersion: persisted.settingsVersion,
    overrides: cleanOverrides,
    namespace
  }
}

export function validatePathIdParam(
  rawId: string,
  options: { decode?: boolean } = { decode: true }
): string | null {
  let candidate = rawId
  if (options.decode !== false) {
    try {
      candidate = decodeURIComponent(rawId)
    } catch {
      return null
    }
  } else {
    candidate = rawId.trim()
  }
  if (
    !candidate
    || candidate.length > MAX_ENTITY_ID_CHARS
    || /[/\\\u0000-\u001f\u007f]/u.test(candidate)
    || candidate === '.'
    || candidate === '..'
  ) {
    return null
  }
  return candidate
}

function parseClampedIntQueryParam(
  url: URL,
  name: string,
  options: { defaultValue: number; min: number; max: number }
): { ok: true; value: number } | { ok: false; response: Response } {
  const raw = url.searchParams.get(name)
  if (raw === null || raw.trim() === '') {
    return { ok: true, value: options.defaultValue }
  }
  const trimmed = raw.trim()
  if (!/^-?\d+$/.test(trimmed)) {
    return { ok: false, response: errorJson(400, `Invalid ${name} parameter`) }
  }
  const parsed = Number.parseInt(trimmed, 10)
  const clamped = Number.isFinite(parsed)
    ? Math.max(options.min, Math.min(options.max, parsed))
    : trimmed.startsWith('-')
      ? options.min
      : options.max
  return { ok: true, value: clamped }
}

export function parsePage(
  url: URL,
  options: { defaultLimit: number; maxLimit: number }
): { ok: true; limit: number; offset: number } | { ok: false; response: Response } {
  const limitParam = parseClampedIntQueryParam(url, 'limit', {
    defaultValue: options.defaultLimit,
    min: 1,
    max: options.maxLimit
  })
  if (!limitParam.ok) return limitParam

  const offsetParam = parseClampedIntQueryParam(url, 'offset', {
    defaultValue: 0,
    min: 0,
    max: Number.MAX_SAFE_INTEGER
  })
  if (!offsetParam.ok) return offsetParam

  return { ok: true, limit: limitParam.value, offset: offsetParam.value }
}

function parseEnumParam<T extends string>(
  url: URL,
  name: string,
  allowed: ReadonlySet<T>,
  errorMessage: string
): { ok: true; value: T | undefined } | { ok: false; response: Response } {
  const raw = url.searchParams.get(name)
  if (raw === null || raw.trim() === '') {
    return { ok: true, value: undefined }
  }
  const normalized = raw.trim().toLowerCase()
  if (!allowed.has(normalized as T)) {
    return { ok: false, response: errorJson(400, errorMessage) }
  }
  return { ok: true, value: normalized as T }
}

function parseBoundedTextParam(
  url: URL,
  name: string,
  maxLength: number
): { ok: true; value: string | undefined } | { ok: false; response: Response } {
  const raw = url.searchParams.get(name)
  if (raw === null) {
    return { ok: true, value: undefined }
  }
  const trimmed = raw.trim()
  if (trimmed.length === 0) {
    if (raw.length > maxLength) {
      return {
        ok: false,
        response: errorJson(400, `${name} parameter exceeds maximum length of ${maxLength} characters`)
      }
    }
    return { ok: true, value: undefined }
  }
  if (trimmed.length > maxLength) {
    return {
      ok: false,
      response: errorJson(400, `${name} parameter exceeds maximum length of ${maxLength} characters`)
    }
  }
  return { ok: true, value: trimmed }
}

function parseOptionalBoolQueryParam(
  url: URL,
  name: string
): { ok: true; value: boolean | undefined } | { ok: false; response: Response } {
  const raw = url.searchParams.get(name)
  if (raw === null || raw.trim() === '') {
    return { ok: true, value: undefined }
  }
  const normalized = raw.trim().toLowerCase()
  if (normalized === '1' || normalized === 'true') {
    return { ok: true, value: true }
  }
  if (normalized === '0' || normalized === 'false') {
    return { ok: true, value: false }
  }
  return { ok: false, response: errorJson(400, `Invalid ${name} filter`) }
}

function parseOptionalDaysFilter(
  url: URL
): { ok: true; value: 'all' | number | undefined } | { ok: false; response: Response } {
  const raw = url.searchParams.get('days')
  if (raw === null || raw.trim() === '') {
    return { ok: true, value: undefined }
  }
  const trimmed = raw.trim().toLowerCase()
  if (trimmed === 'all') {
    return { ok: true, value: 'all' }
  }
  if (!/^\d+$/.test(trimmed) || /^0+$/.test(trimmed)) {
    return { ok: false, response: errorJson(400, 'Invalid days parameter') }
  }
  const parsed = Number.parseInt(trimmed, 10)
  const clamped = Number.isFinite(parsed) ? Math.min(MAX_DAYS_FILTER, parsed) : MAX_DAYS_FILTER
  return { ok: true, value: clamped }
}

function parseOptionalWireProvider(
  raw: unknown
): { ok: true; value: WireProvider | undefined } | { ok: false; message: string } {
  if (raw === undefined || raw === null) {
    return { ok: true, value: undefined }
  }
  if (typeof raw !== 'string') {
    return { ok: false, message: 'Invalid provider parameter' }
  }
  const normalized = raw.trim().toLowerCase()
  if (normalized === '') {
    return { ok: true, value: undefined }
  }
  if (isWireProvider(normalized)) {
    return { ok: true, value: normalized }
  }
  return { ok: false, message: 'Invalid provider parameter' }
}

export async function readJsonObjectBody(
  req: Request,
  options: { allowEmpty?: boolean; maxBytes?: number } = {}
): Promise<{ ok: true; value: Record<string, unknown> } | { ok: false; response: Response }> {
  let raw: string
  try {
    raw = await readUtf8WithLimit(req, options.maxBytes ?? ME_MAX_BODY_BYTES)
  } catch (error) {
    if (error instanceof BodyTooLargeError) {
      return { ok: false, response: errorJson(413, error.message) }
    }
    throw error
  }

  if (options.allowEmpty && raw.trim().length === 0) {
    return { ok: true, value: {} }
  }

  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return { ok: false, response: errorJson(400, 'Invalid JSON body') }
  }

  if (!isPlainObject(parsed)) {
    return { ok: false, response: errorJson(400, 'Request body must be a JSON object') }
  }

  return { ok: true, value: parsed }
}

function classifyReembedErrorStatus(error: unknown): 422 | 502 {
  const msg = error instanceof Error ? error.message : String(error)
  if (
    /API key is not configured/i.test(msg)
    || /zero-norm/i.test(msg)
    || /Non-finite embedding/i.test(msg)
    || /Embedding dimension/i.test(msg)
    || /Invalid target embedding/i.test(msg)
    || /Invalid expected embedding/i.test(msg)
    || /Invalid OpenRouter embedding/i.test(msg)
    || /OpenRouter embedding missing vector/i.test(msg)
    || /OpenRouter embedding count mismatch/i.test(msg)
  ) {
    return 422
  }
  return 502
}

export function mapMeMutationFailure(
  failure: MemoryMutationFailure,
  openRouterApiKey: string | undefined,
  fallbackStoreError = 'Failed to update record'
): Response {
  switch (failure.code) {
    case 'not_found':
      return errorJson(404, 'Record not found')
    case 'record_deprecated':
      return errorJson(409, 'Record is deprecated; restore it before updating')
    case 'already_deprecated':
      return errorJson(409, 'Record is already deprecated')
    case 'type_immutable':
      return errorJson(400, 'Record type cannot be changed')
    case 'invalid_fields':
      return errorJson(400, `Invalid update field(s): ${(failure.rejectedFields ?? []).join(', ')}`)
    case 'no_updates':
      return errorJson(400, 'No valid update fields provided')
    case 'validation_failed':
      return errorJson(400, 'Updated fields fail record validation')
    case 'invalid_reason':
      return errorJson(400, failure.message)
    case 'invalid_id':
    case 'prefix_too_short':
    case 'ambiguous_prefix':
      return errorJson(400, failure.message)
    case 'store_error': {
      const status = classifyReembedErrorStatus(failure.cause ?? failure.message)
      const message = sanitizeClientErrorMessage(
        failure.cause ?? failure.message,
        [openRouterApiKey],
        fallbackStoreError
      )
      return errorJson(status, message)
    }
  }
}

function combineNearMisses(...sources: Array<NearMissRecord[] | undefined>): NearMissRecord[] {
  const merged = new Map<string, NearMissRecord>()
  for (const entries of sources) {
    if (!entries) continue
    mergeNearMisses(merged, entries)
  }
  return Array.from(merged.values()).sort((a, b) => b.record.similarity - a.record.similarity)
}

function formatSimulateRecord(record: ScoredRecord['record']) {
  return { ...formatMeRecordPayload(record), kind: isTeamRecord(record) ? 'team' : 'personal' }
}

function formatSimulateResult(item: ScoredRecord): Record<string, unknown> {
  return {
    record: formatSimulateRecord(item.record),
    score: item.score,
    similarity: item.similarity,
    keywordMatch: item.keywordMatch,
    ...(item.bm25Score !== undefined ? { bm25Score: item.bm25Score } : {})
  }
}

function formatSimulateNearMiss(nearMiss: NearMissRecord): Record<string, unknown> {
  const scored = nearMiss.record
  return {
    record: formatSimulateRecord(scored.record),
    score: scored.score,
    similarity: scored.similarity,
    keywordMatch: scored.keywordMatch,
    ...(scored.bm25Score !== undefined ? { bm25Score: scored.bm25Score } : {}),
    exclusionReasons: nearMiss.exclusionReasons
  }
}

function sanitizeSimulateTelemetry(
  telemetry: RetrievalTelemetry | undefined,
  openRouterApiKey: string | undefined
): RetrievalTelemetry | null {
  if (!telemetry) return null
  const { servingToken: _servingToken, ...publicTelemetry } = telemetry
  if (typeof publicTelemetry.abstainReason !== 'string' || publicTelemetry.abstainReason.length === 0) {
    return publicTelemetry
  }
  return {
    ...publicTelemetry,
    abstainReason: sanitizeClientErrorMessage(
      publicTelemetry.abstainReason,
      [openRouterApiKey],
      'Retrieval abstained'
    )
  }
}

// ── Route handlers ──

function handleGetStats(rt: MeRouteRuntime): Response {
  const stats = rt.adapters.store.getStats()
  let teamActiveCount = 0
  try {
    teamActiveCount = rt.ctx.teamStore?.store.getStats().activeCount ?? 0
  } catch (error) {
    console.warn(`[proxy-server:team] Stats failed: ${sanitizeClientErrorMessage(error)}`)
  }
  return noStoreJson(
    {
      ...stats,
      teamEnabled: Boolean(rt.ctx.teamStore),
      teamActiveCount,
      namespace: rt.namespace,
      serverHasOpenRouterKey: Boolean(rt.ctx.serverHasOpenRouterKey)
    },
    200
  )
}

function handleGetOverview(rt: MeRouteRuntime): Response {
  const daysParam = parseClampedIntQueryParam(rt.url, 'days', {
    defaultValue: 30,
    min: 7,
    max: 90
  })
  if (!daysParam.ok) return daysParam.response

  const db = rt.ctx.dbPool.getDb(rt.namespace)
  const persisted = rt.adapters.settingsStore.loadSettings()
  const inProgressExtractions = rt.ctx.getInProgressExtractionCount
    ? rt.ctx.getInProgressExtractionCount(rt.namespace)
    : 0
  const maintenanceRunning = rt.ctx.isMaintenanceRunning
    ? rt.ctx.isMaintenanceRunning(rt.namespace)
    : false

  const overview = getMemoryOverview({
    db,
    namespace: rt.namespace,
    settings: persisted,
    storeStats: rt.adapters.store.getStats(),
    inProgressExtractions,
    maintenanceRunning,
    days: daysParam.value,
    nowMs: rt.clock.now()
  })
  return noStoreJson(overview, 200)
}

function handleListSessions(rt: MeRouteRuntime): Response {
  const qParam = parseBoundedTextParam(rt.url, 'q', MAX_QUERY_Q_CHARS)
  if (!qParam.ok) return qParam.response

  const clientParam = parseEnumParam(rt.url, 'client', SESSION_CLIENT_VALUES, 'Invalid client filter')
  if (!clientParam.ok) return clientParam.response

  const projectParam = parseBoundedTextParam(rt.url, 'project', MAX_QUERY_PROJECT_CHARS)
  if (!projectParam.ok) return projectParam.response

  const daysParam = parseOptionalDaysFilter(rt.url)
  if (!daysParam.ok) return daysParam.response

  const hasActivityParam = parseOptionalBoolQueryParam(rt.url, 'hasActivity')
  if (!hasActivityParam.ok) return hasActivityParam.response

  const hasInjectionsParam = parseOptionalBoolQueryParam(rt.url, 'hasInjections')
  if (!hasInjectionsParam.ok) return hasInjectionsParam.response

  const hasExtractionsParam = parseOptionalBoolQueryParam(rt.url, 'hasExtractions')
  if (!hasExtractionsParam.ok) return hasExtractionsParam.response

  const statusParam = parseEnumParam(rt.url, 'status', SESSION_STATUS_VALUES, 'Invalid status filter')
  if (!statusParam.ok) return statusParam.response

  const sortParam = parseEnumParam(rt.url, 'sort', SESSION_SORT_VALUES, 'Invalid sort parameter')
  if (!sortParam.ok) return sortParam.response

  const pageParam = parsePage(rt.url, { defaultLimit: 25, maxLimit: 100 })
  if (!pageParam.ok) return pageParam.response

  const db = rt.ctx.dbPool.getDb(rt.namespace)
  const result = listSessions(db, rt.namespace, {
    q: qParam.value,
    client: clientParam.value,
    project: projectParam.value,
    days: daysParam.value,
    hasActivity: hasActivityParam.value,
    hasInjections: hasInjectionsParam.value,
    hasExtractions: hasExtractionsParam.value,
    status: statusParam.value,
    sort: sortParam.value,
    limit: pageParam.limit,
    offset: pageParam.offset,
    nowMs: rt.clock.now()
  })
  return noStoreJson(result, 200)
}

function handleGetSessionDetail(rt: MeRouteRuntime): Response {
  const sessionId = validatePathIdParam(rt.params[0]!)
  if (!sessionId) return errorJson(400, 'Invalid session id')

  const providerParam = parseOptionalWireProvider(rt.url.searchParams.get('provider'))
  if (!providerParam.ok) return errorJson(400, providerParam.message)

  const db = rt.ctx.dbPool.getDb(rt.namespace)
  const detail = getSessionDetail({
    teamStore: rt.ctx.teamStore,
    db,
    namespace: rt.namespace,
    sessionId,
    provider: providerParam.value,
    nowMs: rt.clock.now()
  })
  if (!detail) return errorJson(404, 'Session not found')
  return noStoreJson(detail, 200)
}

async function handlePostSessionVerdict(rt: MeRouteRuntime): Promise<Response> {
  const sessionId = validatePathIdParam(rt.params[0]!)
  if (!sessionId) return errorJson(400, 'Invalid session id')

  const parsedBody = await readJsonObjectBody(rt.req)
  if (!parsedBody.ok) return parsedBody.response
  const body = parsedBody.value

  const memoryId =
    typeof body.memoryId === 'string'
      ? validatePathIdParam(body.memoryId, { decode: false })
      : null
  if (!memoryId) return errorJson(400, 'Invalid or missing memoryId')

  const providerParam = parseOptionalWireProvider(body.provider)
  if (!providerParam.ok) return errorJson(400, providerParam.message)

  if (!Object.prototype.hasOwnProperty.call(body, 'verdict')) {
    return errorJson(400, 'Invalid verdict: must be "helpful", "unhelpful", or null')
  }
  const rawVerdict = body.verdict
  let verdict: MemoryVerdict | null
  if (rawVerdict === null) {
    verdict = null
  } else if (rawVerdict === 'helpful' || rawVerdict === 'unhelpful') {
    verdict = rawVerdict
  } else {
    return errorJson(400, 'Invalid verdict: must be "helpful", "unhelpful", or null')
  }

  const db = rt.ctx.dbPool.getDb(rt.namespace)
  const result = setManualSessionVerdict({
    db,
    store: rt.adapters.store,
    sessionId,
    memoryId,
    provider: providerParam.value,
    verdict,
    nowMs: rt.clock.now()
  })

  if (!result.ok) {
    if (result.code === 'not_found') {
      return errorJson(404, result.message)
    }
    return errorJson(400, result.message)
  }

  if (isTeamRecordId(memoryId) && rt.ctx.teamStore) {
    const teamStore = rt.ctx.teamStore
    const now = rt.clock.now()
    if (result.usageDelta) {
      await teamStore.incrementCounters([{
        id: memoryId, usageDelta: result.usageDelta, ...(result.usageDelta > 0 ? { lastUsed: now } : {})
      }]).catch(error => console.warn(`[proxy-server:team] Verdict counter failed: ${sanitizeClientErrorMessage(error)}`))
    }
    const [record] = teamStore.loadSessionRecords([memoryId], now)
    if (record) {
      const retrievalCount = record.retrievalCount ?? 0
      const usageCount = record.usageCount ?? 0
      result.recordStats = { retrievalCount, usageCount, usageRatio: retrievalCount ? usageCount / retrievalCount : 0 }
    }
  }

  return noStoreJson(result, 200)
}

function handleListExtractions(rt: MeRouteRuntime): Response {
  const sessionIdParam = parseBoundedTextParam(rt.url, 'sessionId', MAX_QUERY_SESSION_ID_CHARS)
  if (!sessionIdParam.ok) return sessionIdParam.response

  const statusParam = parseEnumParam(
    rt.url,
    'status',
    EXTRACTION_STATUS_VALUES,
    'Invalid status filter'
  )
  if (!statusParam.ok) return statusParam.response

  const daysParam = parseOptionalDaysFilter(rt.url)
  if (!daysParam.ok) return daysParam.response

  const pageParam = parsePage(rt.url, { defaultLimit: 25, maxLimit: 100 })
  if (!pageParam.ok) return pageParam.response

  const db = rt.ctx.dbPool.getDb(rt.namespace)
  const inProgressCount = rt.ctx.getInProgressExtractionCount
    ? rt.ctx.getInProgressExtractionCount(rt.namespace)
    : 0

  const result = listExtractionRuns(db, rt.namespace, {
    sessionId: sessionIdParam.value,
    status: statusParam.value,
    days: daysParam.value,
    limit: pageParam.limit,
    offset: pageParam.offset,
    inProgressCount,
    nowMs: rt.clock.now()
  })
  return noStoreJson(result, 200)
}

function handleGetExtractionDetail(rt: MeRouteRuntime): Response {
  const runId = validatePathIdParam(rt.params[0]!)
  if (!runId) return errorJson(400, 'Invalid run id')

  const db = rt.ctx.dbPool.getDb(rt.namespace)
  const detail = getExtractionRunDetail(db, rt.namespace, runId, rt.clock.now())
  if (!detail) return errorJson(404, 'Extraction run not found')
  return noStoreJson(detail, 200)
}

function handleListMaintenance(rt: MeRouteRuntime): Response {
  const pageParam = parsePage(rt.url, { defaultLimit: 20, maxLimit: 50 })
  if (!pageParam.ok) return pageParam.response

  const db = rt.ctx.dbPool.getDb(rt.namespace)
  const persisted = rt.adapters.settingsStore.loadSettings()
  const running = rt.ctx.isMaintenanceRunning ? rt.ctx.isMaintenanceRunning(rt.namespace) : false
  const autoMaintenanceIntervalHours =
    persisted.settings.autoMaintenanceIntervalHours <= 0
      ? 0
      : typeof rt.ctx.autoMaintenanceIntervalHours === 'number'
          && Number.isFinite(rt.ctx.autoMaintenanceIntervalHours)
          && rt.ctx.autoMaintenanceIntervalHours >= 0
        ? rt.ctx.autoMaintenanceIntervalHours
        : persisted.settings.autoMaintenanceIntervalHours

  const result = listMaintenanceRuns(db, rt.namespace, {
    limit: pageParam.limit,
    offset: pageParam.offset,
    running,
    autoMaintenanceIntervalHours
  })
  return noStoreJson(result, 200)
}

async function handlePostSimulate(rt: MeRouteRuntime): Promise<Response> {
  const parsedBody = await readJsonObjectBody(rt.req)
  if (!parsedBody.ok) return parsedBody.response
  const body = parsedBody.value

  if (typeof body.prompt !== 'string') {
    return errorJson(400, 'Prompt must be a non-empty string')
  }
  const prompt = body.prompt.trim()
  if (prompt.length === 0 || prompt.length > SIMULATE_MAX_PROMPT_CHARS) {
    return errorJson(400, `Prompt must be between 1 and ${SIMULATE_MAX_PROMPT_CHARS} characters`)
  }

  if (body.project !== undefined && body.project !== null && typeof body.project !== 'string') {
    return errorJson(400, 'Invalid project parameter')
  }
  const rawProject = typeof body.project === 'string' ? body.project.trim() : ''
  if (rawProject.length > MAX_QUERY_PROJECT_CHARS) {
    return errorJson(
      400,
      `project parameter exceeds maximum length of ${MAX_QUERY_PROJECT_CHARS} characters`
    )
  }

  if (body.diagnostic !== undefined && typeof body.diagnostic !== 'boolean') {
    return errorJson(400, 'Invalid diagnostic parameter')
  }
  const diagnostic = body.diagnostic ?? true

  let settingsOverrides: Partial<RetrievalSettings> = {}
  if (body.settings !== undefined && body.settings !== null) {
    if (!isPlainObject(body.settings)) {
      return errorJson(400, 'Settings override must be a JSON object')
    }
    const normalizedPatch: Record<string, unknown> = { ...body.settings }
    if (Object.prototype.hasOwnProperty.call(normalizedPatch, 'topK')) {
      if (!Object.prototype.hasOwnProperty.call(normalizedPatch, 'maxRecords')) {
        normalizedPatch.maxRecords = normalizedPatch.topK
      }
      delete normalizedPatch.topK
    }
    const filtered = filterServerUserEditableSettings(normalizedPatch)
    if (filtered.rejectedKeys.length > 0) {
      return errorJson(400, `Disallowed setting(s): ${filtered.rejectedKeys.join(', ')}`)
    }
    const errorEntries = Object.entries(filtered.errors)
    if (errorEntries.length > 0) {
      const [badKey, badMsg] = errorEntries[0]!
      return errorJson(400, `Invalid ${badKey}: ${badMsg}`)
    }
    settingsOverrides = filtered.allowed as Partial<RetrievalSettings>
  }

  if (!rt.effectiveOpenRouterApiKey) {
    return errorJson(422, 'OpenRouter API key is not configured for embeddings')
  }

  const startedAt = rt.clock.now()
  const deadlineMs = startedAt + SIMULATE_TIMEOUT_MS
  const persisted = rt.adapters.settingsStore.loadSettings()

  const mergedSettings: RetrievalSettings = {
    ...persisted.settings,
    ...settingsOverrides
  }
  const effectiveSettings = capSettingsForDeadline(mergedSettings, deadlineMs, startedAt, {
    rerankReserveMs: SIMULATE_RERANK_RESERVE_MS,
    minRerankBudgetMs: 500
  })

  const composite = rt.ctx.teamStore
    ? new CompositeRetrievalStore(rt.adapters.store, rt.ctx.teamStore.store) : undefined
  let resolvedProject: string | undefined
  let linkedWorkspaces: string[] = []
  let onlySharedScopes = false
  if (rawProject.length > 0) {
    const normalized = normalizePortableProject(rawProject)
    if (normalized.scope === 'project' && normalized.project) {
      const distinctProjects = rt.adapters.store.listDistinctProjects()
      resolvedProject = distinctProjects.includes(rawProject) ? rawProject : normalized.project
    } else {
      onlySharedScopes = true
    }
  }

  if (composite && onlySharedScopes) {
    const mentioned = extractRepoProjectCandidates(prompt, { knownProjects: composite.listActiveRepoProjects() })
    if (mentioned.length) {
      resolvedProject = mentioned[0]
      linkedWorkspaces = mentioned.slice(1)
      onlySharedScopes = false
    }
  }

  const simBaseEmbedder = createScopedEmbedder(
    rt.ctx.baseEmbedder,
    rt.effectiveOpenRouterApiKey,
    { deadlineMs, clock: rt.clock }
  )
  let embedError: unknown = null
  const trackingEmbedder: EmbeddingClient = {
    dimensions: simBaseEmbedder.dimensions,
    async embed(texts, options) {
      try {
        return await simBaseEmbedder.embed(texts, options)
      } catch (error) {
        embedError = error
        throw error
      }
    }
  }

  const signals = extractSignalsFromPrompt(prompt)
  const defaultPipeline = 'stage2-rerank'

  try {
    const result = await retrieveContextCore(
      {
        prompt,
        cwd: '',
        signals,
        settings: effectiveSettings,
        injectionConfig: {
          maxRecords: effectiveSettings.maxRecords,
          maxTokens: effectiveSettings.maxTokens
        },
        project: resolvedProject,
        ancestorProjects: [],
        linkedWorkspaces,
        onlySharedScopes,
        skipSuppressionWriteback: true,
        diagnostic,
        deadlineMs,
        ...(rt.req.signal ? { signal: rt.req.signal } : {})
      },
      buildRetrievalCoreDeps({
        store: composite ?? rt.adapters.store,
        embedder: trackingEmbedder,
        llm: rt.ctx.llm,
        clock: rt.clock
      })
    )

    if (embedError !== null && classifyReembedErrorStatus(embedError) === 422) {
      return errorJson(
        422,
        sanitizeClientErrorMessage(
          embedError,
          [rt.effectiveOpenRouterApiKey],
          'OpenRouter API key is not configured for embeddings'
        )
      )
    }

    const combinedNearMisses = diagnostic && result.diagnostics
      ? combineNearMisses(
          result.diagnostics.search.nearMisses,
          result.diagnostics.context.exclusions
        )
      : []

    const durationMs = Math.max(0, rt.clock.now() - startedAt)

    return noStoreJson(
      {
        namespace: rt.namespace,
        durationMs,
        timedOut: result.timedOut,
        pipeline: result.telemetry?.pipeline ?? defaultPipeline,
        signals: result.signals,
        queryInfo: result.diagnostics?.search.queryInfo ?? null,
        telemetry: sanitizeSimulateTelemetry(result.telemetry, rt.effectiveOpenRouterApiKey),
        results: result.results.map(formatSimulateResult),
        injectedRecords: result.injectedRecords.map(formatSimulateRecord),
        nearMisses: combinedNearMisses.map(formatSimulateNearMiss),
        context: result.context ?? null
      },
      200
    )
  } catch (error) {
    const status = classifyReembedErrorStatus(error)
    return errorJson(
      status,
      sanitizeClientErrorMessage(error, [rt.effectiveOpenRouterApiKey], 'Simulation failed')
    )
  }
}

export function parseRecordListOptions(url: URL) {
  const qParam = parseBoundedTextParam(url, 'q', MAX_QUERY_Q_CHARS)
  if (!qParam.ok) return qParam

  let typeFilter: RecordType | undefined
  const rawType = url.searchParams.get('type')
  if (rawType !== null && rawType.trim() !== '') {
    typeFilter = asRecordType(rawType.trim())
    if (!typeFilter) return { ok: false as const, response: errorJson(400, 'Invalid type filter') }
  }

  let scopeFilter: RecordScope | undefined
  const rawScope = url.searchParams.get('scope')
  if (rawScope !== null && rawScope.trim() !== '') {
    scopeFilter = asScope(rawScope.trim())
    if (!scopeFilter) return { ok: false as const, response: errorJson(400, 'Invalid scope filter') }
  }

  const projectParam = parseBoundedTextParam(url, 'project', MAX_QUERY_PROJECT_CHARS)
  if (!projectParam.ok) return projectParam

  const deprecatedParam = parseOptionalBoolQueryParam(url, 'deprecated')
  if (!deprecatedParam.ok) return deprecatedParam

  const sortParam = parseEnumParam(url, 'sort', RECORDS_SORT_VALUES, 'Invalid sort parameter')
  if (!sortParam.ok) return sortParam

  const pageParam = parsePage(url, { defaultLimit: 25, maxLimit: 100 })
  if (!pageParam.ok) return pageParam

  return {
    ok: true as const,
    options: {
      q: qParam.value,
      type: typeFilter,
      scope: scopeFilter,
      project: projectParam.value,
      deprecated: deprecatedParam.value,
      sort: sortParam.value,
      limit: pageParam.limit,
      offset: pageParam.offset
    }
  }
}


function handleListRecords(rt: MeRouteRuntime): Response {
  const parsed = parseRecordListOptions(rt.url)
  if (!parsed.ok) return parsed.response

  const page = rt.adapters.store.listRecordsPage(parsed.options)
  return noStoreJson(
    {
      records: page.records.map(formatMeRecordPayload),
      total: page.total,
      namespace: rt.namespace,
      projects: page.projects
    },
    200
  )
}

async function handleGetRecord(rt: MeRouteRuntime): Promise<Response> {
  const id = validatePathIdParam(rt.params[0]!)
  if (!id) return errorJson(400, 'Invalid record id')

  const record = await rt.adapters.store.getById(id, { includeEmbedding: false })
  if (!record) return errorJson(404, 'Record not found')
  return noStoreJson(formatMeRecordPayload(record), 200)
}

async function handlePatchRecord(rt: MeRouteRuntime): Promise<Response> {
  const id = validatePathIdParam(rt.params[0]!)
  if (!id) return errorJson(400, 'Invalid record id')

  const parsedBody = await readJsonObjectBody(rt.req)
  if (!parsedBody.ok) return parsedBody.response

  const result = await applyMemoryUpdateCore(
    { id, fields: parsedBody.value },
    {
      store: rt.adapters.store,
      clock: rt.clock,
      normalizeProject: raw => normalizePortableProject(raw).project,
      allowDeprecatedRecords: false,
      allowDeprecatedField: false,
      rejectTypeChange: true,
      rejectInvalidFields: true,
      validateMergedRecord: true
    }
  )

  if (!result.ok) {
    return mapMeMutationFailure(result, rt.effectiveOpenRouterApiKey, 'Failed to update record')
  }
  if (!result.record) return errorJson(404, 'Record not found')
  return noStoreJson(formatMeRecordPayload(result.record), 200)
}

async function handleDeprecateRecord(rt: MeRouteRuntime): Promise<Response> {
  const id = validatePathIdParam(rt.params[0]!)
  if (!id) return errorJson(400, 'Invalid record id')

  const parsedBody = await readJsonObjectBody(rt.req)
  if (!parsedBody.ok) return parsedBody.response
  const reason = typeof parsedBody.value.reason === 'string' ? parsedBody.value.reason : ''

  const result = await deprecateMemoryCore(
    { id, reason },
    {
      store: rt.adapters.store,
      clock: rt.clock,
      minReasonLength: 10,
      allowAlreadyDeprecated: false
    }
  )
  if (!result.ok) {
    return mapMeMutationFailure(result, rt.effectiveOpenRouterApiKey, 'Failed to deprecate record')
  }
  if (!result.record) return errorJson(404, 'Record not found')
  return noStoreJson(formatMeRecordPayload(result.record), 200)
}

async function handleRestoreRecord(rt: MeRouteRuntime): Promise<Response> {
  const id = validatePathIdParam(rt.params[0]!)
  if (!id) return errorJson(400, 'Invalid record id')

  const parsedBody = await readJsonObjectBody(rt.req, { allowEmpty: true })
  if (!parsedBody.ok) return parsedBody.response

  const result = await restoreMemoryCore({ id }, { store: rt.adapters.store })
  if (!result.ok) {
    return mapMeMutationFailure(result, rt.effectiveOpenRouterApiKey, 'Failed to restore record')
  }
  if (!result.record) return errorJson(404, 'Record not found')
  return noStoreJson(formatMeRecordPayload(result.record), 200)
}

async function handleExportRecords(rt: MeRouteRuntime): Promise<Response> {
  const records: Record<string, unknown>[] = []
  for await (const record of rt.adapters.store.iterate({ includeEmbeddings: false })) {
    records.push(formatMeRecordPayload(record))
  }
  return noStoreJson(
    {
      namespace: rt.namespace,
      exportedAt: rt.clock.now(),
      records
    },
    200
  )
}

function handleGetSettings(rt: MeRouteRuntime): Response {
  const persisted = rt.adapters.settingsStore.loadSettings()
  return noStoreJson(formatMeSettings(persisted, rt.namespace), 200)
}

async function handlePutSettings(rt: MeRouteRuntime): Promise<Response> {
  const parsedBody = await readJsonObjectBody(rt.req)
  if (!parsedBody.ok) return parsedBody.response

  try {
    const updated = rt.adapters.settingsStore.saveSettings(
      parsedBody.value as Parameters<typeof rt.adapters.settingsStore.saveSettings>[0],
      { enforceUserAllowlist: true }
    )
    return noStoreJson(formatMeSettings(updated, rt.namespace), 200)
  } catch (error) {
    if (error instanceof SettingsValidationError) {
      return errorJson(400, error.message)
    }
    throw error
  }
}

// ── Declarative route table (single source of truth for dispatch, 405 Allow, and isKnownMeRoute) ──

const ME_ROUTES: readonly MeRouteEntry[] = [
  { pattern: '/v1/memory/me/stats', methods: { GET: handleGetStats } },
  { pattern: '/v1/memory/me/overview', methods: { GET: handleGetOverview } },
  { pattern: '/v1/memory/me/sessions', methods: { GET: handleListSessions } },
  {
    pattern: /^\/v1\/memory\/me\/sessions\/([^/]+)\/verdicts$/,
    methods: { POST: handlePostSessionVerdict }
  },
  {
    pattern: /^\/v1\/memory\/me\/sessions\/([^/]+)$/,
    methods: { GET: handleGetSessionDetail }
  },
  { pattern: '/v1/memory/me/extractions', methods: { GET: handleListExtractions } },
  {
    pattern: /^\/v1\/memory\/me\/extractions\/([^/]+)$/,
    methods: { GET: handleGetExtractionDetail }
  },
  { pattern: '/v1/memory/me/maintenance', methods: { GET: handleListMaintenance } },
  { pattern: '/v1/memory/me/simulate', methods: { POST: handlePostSimulate } },
  { pattern: '/v1/memory/me/records', methods: { GET: handleListRecords } },
  {
    pattern: /^\/v1\/memory\/me\/records\/([^/]+)\/deprecate$/,
    methods: { POST: handleDeprecateRecord }
  },
  {
    pattern: /^\/v1\/memory\/me\/records\/([^/]+)\/restore$/,
    methods: { POST: handleRestoreRecord }
  },
  {
    pattern: /^\/v1\/memory\/me\/records\/([^/]+)$/,
    methods: { GET: handleGetRecord, PATCH: handlePatchRecord }
  },
  { pattern: '/v1/memory/me/export', methods: { GET: handleExportRecords } },
  { pattern: '/v1/memory/me/settings', methods: { GET: handleGetSettings, PUT: handlePutSettings } }
]

function matchMeRoute(pathname: string): { route: MeRouteEntry; params: string[] } | null {
  for (const route of ME_ROUTES) {
    if (typeof route.pattern === 'string') {
      if (pathname === route.pattern) {
        return { route, params: [] }
      }
      continue
    }
    const match = route.pattern.exec(pathname)
    if (match) {
      return { route, params: match.slice(1) }
    }
  }
  return null
}

export function isKnownMeRoute(pathname: string): boolean {
  return matchMeRoute(pathname) !== null
}

export async function handleMeRoute(ctx: HandleMeRouteContext): Promise<Response> {
  const { req, url } = ctx
  const pathname = url.pathname
  const method = req.method
  const clock = ctx.clock ?? systemClock
  const namespace = validateNamespace(ctx.namespace)

  const matched = matchMeRoute(pathname)
  if (!matched) {
    return errorJson(404, 'Not found')
  }

  const handler = matched.route.methods[method as MeHttpMethod]
  if (!handler) {
    const allow = Object.keys(matched.route.methods).join(', ')
    return errorJson(405, 'Method not allowed', { Allow: allow })
  }

  const effectiveOpenRouterApiKey = ctx.openRouterApiKey?.trim() || undefined
  const scopedEmbedder = createScopedEmbedder(ctx.baseEmbedder, effectiveOpenRouterApiKey)
  const adapters = createNamespaceAdapters({
    namespace,
    dbPool: ctx.dbPool,
    vectorCache: ctx.vectorCache,
    embedder: scopedEmbedder,
    openRouterApiKey: effectiveOpenRouterApiKey,
    embeddingDim: ctx.baseEmbedder.dimensions,
    clock
  })

  return handler({
    ctx,
    req,
    url,
    method: method as MeHttpMethod,
    namespace,
    clock,
    effectiveOpenRouterApiKey,
    adapters,
    params: matched.params
  })
}
