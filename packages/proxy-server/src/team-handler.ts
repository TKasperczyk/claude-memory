import {
  TEAM_SOURCE_KINDS,
  TEAM_SOURCE_STATUSES,
  analyzeDocumentForExtraction,
  applyMemoryUpdateCore,
  asScope,
  deprecateMemoryCore,
  hasTeamKnowledgeInjection,
  isPlainObject,
  isTeamRecordId,
  normalizePortableProject,
  redactSecrets,
  redactSecretValues,
  restoreMemoryCore,
  type Clock
} from '@claude-memory/core'
import type { NamespaceDbPool } from './db.js'
import { normalizeDocument, type DocumentFormatInput } from './html-extract.js'
import { errorJson, noStoreJson, sanitizeClientErrorMessage } from './http-utils.js'
import { mapMeMutationFailure, parsePage, parseRecordListOptions, readJsonObjectBody, validatePathIdParam } from './me-handler.js'
import { formatMeRecordPayload } from './sqlite-analytics.js'
import { SqliteMemoryStore } from './sqlite-memory-store.js'
import { canonicalTeamSourceUrl, TeamKnowledgeError, type TeamKnowledgeStore, type TeamPublishAction } from './team-store.js'
import type { VectorIndexCache } from './vector-index.js'

export const TEAM_ROUTE_PREFIX = '/v1/memory/team/'
export const TEAM_PROMOTE_PATH = TEAM_ROUTE_PREFIX + 'records/promote'
export const TEAM_MAX_BODY_BYTES = 4 * 1024 * 1024

interface TeamRouteContext {
  req: Request
  url: URL
  namespace?: string
  openRouterApiKey?: string
  teamStore: TeamKnowledgeStore
  dbPool: NamespaceDbPool
  vectorCache: VectorIndexCache
  clock: Clock
}

function auditHeader(headers: Headers, name: string): string | undefined {
  const value = headers.get(name)?.trim()
  if (!value) return undefined
  try { return decodeURIComponent(value) } catch { return value }
}

function optionalText(body: Record<string, unknown>, key: string): string | undefined {
  const value = body[key]
  if (value === undefined || value === null) return undefined
  if (typeof value !== 'string') throw new TeamKnowledgeError(400, `${key} must be a string`)
  return value.trim() || undefined
}

function invalidMethod(allowed: string): Response {
  return errorJson(405, 'Method not allowed', { Allow: allowed })
}

function optionalVersion(body: Record<string, unknown>, key: string, min: number): number | undefined {
  const value = body[key]
  if (value === undefined) return undefined
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min) {
    throw new TeamKnowledgeError(400, `${key} must be an integer >= ${min}`)
  }
  return value
}

async function uploadDocument(
  ctx: TeamRouteContext, body: Record<string, unknown>, actor: { userId?: string; name?: string }, preflightOnly = false
) {
  if (typeof body.content !== 'string' || !body.content.trim()) return errorJson(400, 'content must be a non-empty string')
  const format = body.format ?? 'auto'
  if (typeof format !== 'string' || !['html', 'markdown', 'text', 'auto'].includes(format)) {
    return errorJson(400, 'Invalid document format')
  }
  const sourceId = optionalText(body, 'sourceId')
  if (sourceId && !validatePathIdParam(sourceId, { decode: false })) return errorJson(400, 'Invalid source ID')
  const forceReextract = body.forceReextract
  if (forceReextract !== undefined && typeof forceReextract !== 'boolean') {
    return errorJson(400, 'forceReextract must be a boolean')
  }
  const filename = optionalText(body, 'filename')
  const title = optionalText(body, 'title')
  const rawUrl = optionalText(body, 'sourceUrl') ?? optionalText(body, 'url')
  const secrets = [ctx.openRouterApiKey]
  const sourceUrl = rawUrl && redactSecrets(rawUrl, secrets)
  if (sourceUrl) {
    if (!/^https?:\/\/[^\s]+$/i.test(sourceUrl)) return errorJson(400, 'Invalid source URL')
    try { canonicalTeamSourceUrl(sourceUrl) } catch { return errorJson(400, 'Invalid source URL') }
  }
  const sourceUpdatedAt = optionalVersion(body, 'sourceUpdatedAt', 1)
  const sourceKind = TEAM_SOURCE_KINDS.find(kind => kind === body.sourceKind)
  const sourceStatus = TEAM_SOURCE_STATUSES.find(status => status === body.sourceStatus)
  if (body.sourceKind !== undefined && !sourceKind) return errorJson(400, 'Invalid sourceKind')
  if (body.sourceStatus !== undefined && !sourceStatus) return errorJson(400, 'Invalid sourceStatus')
  const scopeHint = optionalText(body, 'scope')
  const scope = asScope(scopeHint)
  if (scopeHint && !scope) return errorJson(400, 'Invalid scope hint')
  const projectHint = optionalText(body, 'project')
  const project = projectHint && redactSecrets(projectHint, secrets)
  if (scope === 'project' && !project) return errorJson(400, 'Project scope requires a project hint')
  const normalized = await normalizeDocument({ content: body.content, format: format as DocumentFormatInput, filename, title, secrets })
  if (hasTeamKnowledgeInjection([normalized.title, filename, sourceUrl, project])) {
    return errorJson(400, 'Invalid document title, source URL, filename or project hint')
  }
  if (!normalized.cleanedText.trim()) return errorJson(400, 'Document contains no extractable text')
  let preflight: ReturnType<typeof analyzeDocumentForExtraction>
  try { preflight = analyzeDocumentForExtraction(normalized.cleanedText) } catch (error) {
    return errorJson(400, sanitizeClientErrorMessage(error, [], 'Document exceeds extraction limits'))
  }
  if (preflightOnly) {
    const match = ctx.teamStore.findMatchingSource(normalized.contentHash, sourceUrl, sourceId)
    return noStoreJson({ ok: true, preflight, match })
  }
  const result = ctx.teamStore.uploadSource({
    ...normalized, ...(sourceId && title === undefined ? { title: undefined } : {}),
    sourceId, sourceUrl, filename, scope, project, actor, forceReextract,
    sourceUpdatedAt, sourceKind, sourceStatus, apiKey: ctx.openRouterApiKey
  })
  return result.unchanged
    ? noStoreJson({ ok: true, ...result, preflight })
    : noStoreJson({ ok: true, queued: true, source: result.source, preflight }, 202)
}

export async function handleTeamRoute(ctx: TeamRouteContext): Promise<Response> {
  const { req, url, teamStore, clock, openRouterApiKey } = ctx
  const path = url.pathname.slice(TEAM_ROUTE_PREFIX.length)
  const parts = path.split('/')
  const [resource, rawId, action] = parts
  if ((resource !== 'records' && resource !== 'sources') || parts.length > 3 || parts.includes('')) {
    return errorJson(404, 'Not found')
  }

  const method = req.method
  const readBody = (allowEmpty = false) => readJsonObjectBody(req, { allowEmpty, maxBytes: TEAM_MAX_BODY_BYTES })
  const actor = {
    userId: auditHeader(req.headers, 'x-memory-user-id'),
    name: auditHeader(req.headers, 'x-memory-user-name')
  }
  const store = teamStore.store

  try {
    if (path === 'records') {
      if (method === 'GET') {
        const parsed = parseRecordListOptions(url)
        if (!parsed.ok) return parsed.response
        const sourceId = url.searchParams.get('sourceId') ?? undefined
        if (sourceId !== undefined && !validatePathIdParam(sourceId, { decode: false })) {
          return errorJson(400, 'Invalid source ID')
        }
        const { limit, offset } = parsed.options
        const page = store.listRecordsPage({ ...parsed.options, sourceId })
        return noStoreJson({ ...page, records: page.records.map(formatMeRecordPayload), limit, offset, stats: store.getStats() })
      }
      if (method !== 'POST') return invalidMethod('GET, POST')
      const body = await readBody()
      if (!body.ok) return body.response
      const record = await teamStore.createRecord(body.value, openRouterApiKey)
      return noStoreJson({ ok: true, record: formatMeRecordPayload(record) }, 201)
    }

    if (path === 'records/promote') {
      if (method !== 'POST') return invalidMethod('POST')
      if (!ctx.namespace) return errorJson(400, 'Missing X-Memory-Namespace')
      const body = await readBody()
      if (!body.ok) return body.response
      const rawRecordId = optionalText(body.value, 'personalRecordId') ?? optionalText(body.value, 'recordId')
      const recordId = rawRecordId && validatePathIdParam(rawRecordId, { decode: false })
      if (!recordId) return errorJson(400, 'Invalid or missing personal record ID')
      const personalStore = new SqliteMemoryStore({
        namespace: ctx.namespace, dbPool: ctx.dbPool, vectorCache: ctx.vectorCache, clock
      })
      const record = await teamStore.promotePersonalRecord(personalStore, recordId, openRouterApiKey)
      return noStoreJson({ ok: true, record: formatMeRecordPayload(record) }, 201)
    }

    if (path === 'sources/preflight') {
      if (method !== 'POST') return invalidMethod('POST')
      const body = await readBody()
      if (!body.ok) return body.response
      return await uploadDocument(ctx, body.value, actor, true)
    }

    if (path === 'sources') {
      if (method === 'GET') {
        const status = url.searchParams.get('status')?.trim() || undefined
        if (status !== undefined && status !== 'extracting' && status !== 'draft'
          && status !== 'published' && status !== 'failed') {
          return errorJson(400, 'Invalid source status filter')
        }
        const page = parsePage(url, { defaultLimit: 25, maxLimit: 100 })
        if (!page.ok) return page.response
        return noStoreJson(teamStore.listSources({ status, limit: page.limit, offset: page.offset }))
      }
      if (method !== 'POST') return invalidMethod('GET, POST')
      const body = await readBody()
      if (!body.ok) return body.response
      return await uploadDocument(ctx, body.value, actor)
    }

    const id = rawId && validatePathIdParam(rawId)
    if (!id) return errorJson(400, 'Invalid ID')
    if (resource === 'sources') {
      if (!action) {
        if (method === 'GET') {
          const source = teamStore.getSource(id)
          return source ? noStoreJson({ source }) : errorJson(404, 'Source not found')
        }
        if (method === 'DELETE') return noStoreJson({ ok: true, deprecatedCount: teamStore.deleteSource(id) })
        return invalidMethod('GET, DELETE')
      }
      if (action !== 'publish' && action !== 'discard') return errorJson(404, 'Not found')
      if (method !== 'POST') return invalidMethod('POST')
      const body = await readBody(action === 'discard')
      if (!body.ok) return body.response
      const version = {
        expectedUpdatedAt: optionalVersion(body.value, 'expectedUpdatedAt', 0),
        expectedRevision: optionalVersion(body.value, 'expectedRevision', 1)
      }
      if (action === 'discard') {
        if (version.expectedUpdatedAt === undefined) return errorJson(400, 'expectedUpdatedAt is required to discard a draft')
        return noStoreJson({ ok: true, source: teamStore.discardDraft(id, { ...version, expectedUpdatedAt: version.expectedUpdatedAt }) })
      }
      if (version.expectedRevision !== undefined && version.expectedUpdatedAt === undefined) {
        return errorJson(400, 'expectedRevision requires expectedUpdatedAt')
      }

      const { records = [], actions: rawActions = [], replaceExisting } = body.value
      if (!Array.isArray(records)) return errorJson(400, 'records must be an array of objects')
      if (!Array.isArray(rawActions)) return errorJson(400, 'actions must be an array of objects')
      if (replaceExisting !== undefined && typeof replaceExisting !== 'boolean') return errorJson(400, 'replaceExisting must be a boolean')
      const actions: TeamPublishAction[] = []
      for (const raw of rawActions) {
        if (!isPlainObject(raw) || typeof raw.draftRecordId !== 'string' || !isTeamRecordId(raw.draftRecordId)
          || (raw.action !== 'update' && raw.action !== 'supersede' && raw.action !== 'link' && raw.action !== 'add')) {
          return errorJson(400, 'Invalid publish action')
        }
        actions.push({ draftRecordId: raw.draftRecordId, action: raw.action })
      }
      const result = await teamStore.publishSource(id, records, {
        ...version, replaceExisting, actions, actor, apiKey: openRouterApiKey, signal: req.signal
      })
      return noStoreJson({ ok: true, ...result })
    }

    if (!isTeamRecordId(id)) return errorJson(404, 'Record not found')
    if (!action && method === 'GET') {
      const record = await store.getById(id)
      return record ? noStoreJson({ record: formatMeRecordPayload(record) }) : errorJson(404, 'Record not found')
    }

    const expectedMethod = action ? 'POST' : 'PATCH'
    if (action && action !== 'deprecate' && action !== 'restore') return errorJson(404, 'Not found')
    if (method !== expectedMethod) return invalidMethod(action ? expectedMethod : 'GET, PATCH')
    const body = await readBody(action === 'restore')
    if (!body.ok) return body.response

    if (hasTeamKnowledgeInjection(body.value)) return errorJson(400, 'Invalid or unsafe team record fields')
    const fields = redactSecretValues(body.value, [openRouterApiKey]) as Record<string, unknown>
    const result = action === 'deprecate'
      ? await deprecateMemoryCore({ id, reason: optionalText(fields, 'reason') ?? '' }, { store, clock })
      : action === 'restore'
        ? await restoreMemoryCore({ id }, { store })
        : await applyMemoryUpdateCore({ id, fields }, {
            store: {
              getById: store.getById.bind(store),
              update: (id, updates) => store.update(id, updates, openRouterApiKey),
              patchMany: store.patchMany.bind(store)
            },
            clock, rejectInvalidFields: true, rejectTypeChange: true,
            sanitizeOptions: { teamRecord: true },
            validateMergedRecord: true, normalizeProject: raw => normalizePortableProject(raw).project
          })
    if (!result.ok) return mapMeMutationFailure(result, openRouterApiKey)
    return result.record
      ? noStoreJson({ ok: true, record: formatMeRecordPayload(result.record) })
      : errorJson(404, 'Record not found')
  } catch (error) {
    if (error instanceof TeamKnowledgeError) return error.details
      ? noStoreJson({ error: { type: 'proxy_error', message: error.message }, ...error.details }, error.status)
      : errorJson(error.status, error.message)
    return errorJson(502, sanitizeClientErrorMessage(error, [openRouterApiKey], 'Team Knowledge operation failed'))
  }
}
