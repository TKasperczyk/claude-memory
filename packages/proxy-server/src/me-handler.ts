import {
  applyMemoryUpdateCore,
  asRecordType,
  asScope,
  deprecateMemoryCore,
  isPlainObject,
  normalizePortableProject,
  restoreMemoryCore,
  stripRecordEmbedding,
  systemClock,
  type Clock,
  type EmbeddingClient,
  type MemoryMutationFailure,
  type MemoryRecord,
  type RecordScope,
  type RecordType
} from '@claude-memory/core'
import { validateNamespace, type NamespaceDbPool } from './db.js'
import {
  BodyTooLargeError,
  errorJson,
  noStoreJson,
  readUtf8WithLimit,
  sanitizeClientErrorMessage
} from './http-utils.js'
import { createScopedEmbedder } from './retrieval-service.js'
import {
  SettingsValidationError,
  createNamespaceAdapters,
  type PersistedNamespaceSettings
} from './store-adapter.js'
import type { VectorIndexCache } from './vector-index.js'

const ME_MAX_BODY_BYTES = 512 * 1024

export interface HandleMeRouteContext {
  req: Request
  url: URL
  namespace: string
  openRouterApiKey?: string
  dbPool: NamespaceDbPool
  vectorCache: VectorIndexCache
  baseEmbedder: EmbeddingClient
  clock?: Clock
}

function formatMeRecord(record: MemoryRecord): Record<string, unknown> {
  const clean = stripRecordEmbedding(record)
  return {
    ...clean,
    createdAt: clean.timestamp ?? 0,
    updatedAt: clean.timestamp ?? 0
  }
}

function formatMeSettings(
  persisted: PersistedNamespaceSettings,
  namespace: string
): Record<string, unknown> {
  const cleanSettings = { ...(persisted.settings as unknown as Record<string, unknown>) }
  delete cleanSettings.openrouter_api_key
  delete cleanSettings.openRouterApiKey

  const cleanOverrides = { ...(persisted.overrides as Record<string, unknown>) }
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

function validateRecordIdParam(rawId: string): string | null {
  try {
    const decoded = decodeURIComponent(rawId)
    if (
      !decoded
      || decoded.length > 200
      || /[/\\\u0000-\u001f\u007f]/u.test(decoded)
      || decoded === '.'
      || decoded === '..'
    ) {
      return null
    }
    return decoded
  } catch {
    return null
  }
}

async function readJsonObjectBody(
  req: Request,
  options: { allowEmpty?: boolean } = {}
): Promise<{ ok: true; value: Record<string, unknown> } | { ok: false; response: Response }> {
  let raw: string
  try {
    raw = await readUtf8WithLimit(req, ME_MAX_BODY_BYTES)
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

function mapMeMutationFailure(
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

const ME_RECORD_ITEM_RE = /^\/v1\/memory\/me\/records\/([^/]+)$/
const ME_RECORD_DEPRECATE_RE = /^\/v1\/memory\/me\/records\/([^/]+)\/deprecate$/
const ME_RECORD_RESTORE_RE = /^\/v1\/memory\/me\/records\/([^/]+)\/restore$/

export function isKnownMeRoute(pathname: string): boolean {
  return (
    pathname === '/v1/memory/me/stats'
    || pathname === '/v1/memory/me/records'
    || pathname === '/v1/memory/me/export'
    || pathname === '/v1/memory/me/settings'
    || ME_RECORD_ITEM_RE.test(pathname)
    || ME_RECORD_DEPRECATE_RE.test(pathname)
    || ME_RECORD_RESTORE_RE.test(pathname)
  )
}

export async function handleMeRoute(ctx: HandleMeRouteContext): Promise<Response> {
  const { req, url } = ctx
  const pathname = url.pathname
  const method = req.method
  const clock = ctx.clock ?? systemClock
  const namespace = validateNamespace(ctx.namespace)

  if (!isKnownMeRoute(pathname)) {
    return errorJson(404, 'Not found')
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

  if (pathname === '/v1/memory/me/stats') {
    if (method !== 'GET') {
      return errorJson(405, 'Method not allowed', { Allow: 'GET' })
    }
    const stats = adapters.store.getStats()
    return noStoreJson({ ...stats, namespace }, 200)
  }

  if (pathname === '/v1/memory/me/records') {
    if (method !== 'GET') {
      return errorJson(405, 'Method not allowed', { Allow: 'GET' })
    }

    const q = url.searchParams.get('q') ?? undefined

    let typeFilter: RecordType | undefined
    const rawType = url.searchParams.get('type')
    if (rawType !== null && rawType.trim() !== '') {
      typeFilter = asRecordType(rawType.trim())
      if (!typeFilter) {
        return errorJson(400, 'Invalid type filter')
      }
    }

    let scopeFilter: RecordScope | undefined
    const rawScope = url.searchParams.get('scope')
    if (rawScope !== null && rawScope.trim() !== '') {
      scopeFilter = asScope(rawScope.trim())
      if (!scopeFilter) {
        return errorJson(400, 'Invalid scope filter')
      }
    }

    let deprecatedFilter: boolean | undefined
    const rawDeprecated = url.searchParams.get('deprecated')
    if (rawDeprecated !== null && rawDeprecated.trim() !== '') {
      const normalized = rawDeprecated.trim().toLowerCase()
      if (normalized === '1' || normalized === 'true') {
        deprecatedFilter = true
      } else if (normalized === '0' || normalized === 'false') {
        deprecatedFilter = false
      } else {
        return errorJson(400, 'Invalid deprecated filter')
      }
    }

    let limit = 25
    const rawLimit = url.searchParams.get('limit')
    if (rawLimit !== null && rawLimit.trim() !== '') {
      const trimmedLimit = rawLimit.trim()
      if (!/^-?\d+$/.test(trimmedLimit)) {
        return errorJson(400, 'Invalid limit parameter')
      }
      const parsedLimit = Number.parseInt(trimmedLimit, 10)
      limit = Number.isFinite(parsedLimit)
        ? Math.max(1, Math.min(100, parsedLimit))
        : trimmedLimit.startsWith('-')
          ? 1
          : 100
    }

    let offset = 0
    const rawOffset = url.searchParams.get('offset')
    if (rawOffset !== null && rawOffset.trim() !== '') {
      const trimmedOffset = rawOffset.trim()
      if (!/^-?\d+$/.test(trimmedOffset)) {
        return errorJson(400, 'Invalid offset parameter')
      }
      const parsedOffset = Number.parseInt(trimmedOffset, 10)
      offset = Number.isFinite(parsedOffset)
        ? Math.max(0, Math.min(Number.MAX_SAFE_INTEGER, parsedOffset))
        : trimmedOffset.startsWith('-')
          ? 0
          : Number.MAX_SAFE_INTEGER
    }

    const page = adapters.store.listRecordsPage({
      q,
      type: typeFilter,
      scope: scopeFilter,
      deprecated: deprecatedFilter,
      limit,
      offset
    })

    return noStoreJson(
      {
        records: page.records.map(formatMeRecord),
        total: page.total,
        namespace
      },
      200
    )
  }

  const itemMatch = pathname.match(ME_RECORD_ITEM_RE)
  if (itemMatch) {
    if (method !== 'GET' && method !== 'PATCH') {
      return errorJson(405, 'Method not allowed', { Allow: 'GET, PATCH' })
    }
    const id = validateRecordIdParam(itemMatch[1]!)
    if (!id) {
      return errorJson(400, 'Invalid record id')
    }

    if (method === 'GET') {
      const record = await adapters.store.getById(id, { includeEmbedding: false })
      if (!record) {
        return errorJson(404, 'Record not found')
      }
      return noStoreJson(formatMeRecord(record), 200)
    }

    const parsedBody = await readJsonObjectBody(req)
    if (!parsedBody.ok) {
      return parsedBody.response
    }

    const result = await applyMemoryUpdateCore(
      { id, fields: parsedBody.value },
      {
        store: adapters.store,
        clock,
        normalizeProject: raw => normalizePortableProject(raw).project,
        allowDeprecatedRecords: false,
        allowDeprecatedField: false,
        rejectTypeChange: true,
        rejectInvalidFields: true,
        validateMergedRecord: true
      }
    )

    if (!result.ok) {
      return mapMeMutationFailure(result, effectiveOpenRouterApiKey, 'Failed to update record')
    }
    if (!result.record) {
      return errorJson(404, 'Record not found')
    }
    return noStoreJson(formatMeRecord(result.record), 200)
  }

  const deprecateMatch = pathname.match(ME_RECORD_DEPRECATE_RE)
  if (deprecateMatch) {
    if (method !== 'POST') {
      return errorJson(405, 'Method not allowed', { Allow: 'POST' })
    }
    const id = validateRecordIdParam(deprecateMatch[1]!)
    if (!id) {
      return errorJson(400, 'Invalid record id')
    }

    const parsedBody = await readJsonObjectBody(req)
    if (!parsedBody.ok) {
      return parsedBody.response
    }
    const reason = typeof parsedBody.value.reason === 'string' ? parsedBody.value.reason : ''

    const result = await deprecateMemoryCore(
      { id, reason },
      {
        store: adapters.store,
        clock,
        minReasonLength: 10,
        allowAlreadyDeprecated: false
      }
    )
    if (!result.ok) {
      return mapMeMutationFailure(result, effectiveOpenRouterApiKey, 'Failed to deprecate record')
    }
    if (!result.record) {
      return errorJson(404, 'Record not found')
    }
    return noStoreJson(formatMeRecord(result.record), 200)
  }

  const restoreMatch = pathname.match(ME_RECORD_RESTORE_RE)
  if (restoreMatch) {
    if (method !== 'POST') {
      return errorJson(405, 'Method not allowed', { Allow: 'POST' })
    }
    const id = validateRecordIdParam(restoreMatch[1]!)
    if (!id) {
      return errorJson(400, 'Invalid record id')
    }

    const parsedBody = await readJsonObjectBody(req, { allowEmpty: true })
    if (!parsedBody.ok) {
      return parsedBody.response
    }

    const result = await restoreMemoryCore(
      { id },
      { store: adapters.store }
    )
    if (!result.ok) {
      return mapMeMutationFailure(result, effectiveOpenRouterApiKey, 'Failed to restore record')
    }
    if (!result.record) {
      return errorJson(404, 'Record not found')
    }
    return noStoreJson(formatMeRecord(result.record), 200)
  }

  if (pathname === '/v1/memory/me/export') {
    if (method !== 'GET') {
      return errorJson(405, 'Method not allowed', { Allow: 'GET' })
    }
    const records: Record<string, unknown>[] = []
    for await (const record of adapters.store.iterate({ includeEmbeddings: false })) {
      records.push(formatMeRecord(record))
    }
    return noStoreJson(
      {
        namespace,
        exportedAt: clock.now(),
        records
      },
      200
    )
  }

  if (pathname === '/v1/memory/me/settings') {
    if (method === 'GET') {
      const persisted = adapters.settingsStore.loadSettings()
      return noStoreJson(formatMeSettings(persisted, namespace), 200)
    }

    if (method === 'PUT') {
      const parsedBody = await readJsonObjectBody(req)
      if (!parsedBody.ok) {
        return parsedBody.response
      }

      try {
        const updated = adapters.settingsStore.saveSettings(
          parsedBody.value as Parameters<typeof adapters.settingsStore.saveSettings>[0],
          { enforceUserAllowlist: true }
        )
        return noStoreJson(formatMeSettings(updated, namespace), 200)
      } catch (error) {
        if (error instanceof SettingsValidationError) {
          return errorJson(400, error.message)
        }
        throw error
      }
    }

    return errorJson(405, 'Method not allowed', { Allow: 'GET, PUT' })
  }

  return errorJson(404, 'Not found')
}
