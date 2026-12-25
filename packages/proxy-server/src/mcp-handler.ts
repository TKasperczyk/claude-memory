import { CompositeRetrievalStore } from './composite-store.js'
import type { TeamKnowledgeStore } from './team-store.js'
import {
  applyMemoryUpdateCore,
  asRecordType,
  deprecateMemoryCore,
  extractFallbackKeywords,
  formatRecordForTool,
  formatSearchResultForTool,
  isPlainObject,
  isTeamRecordId,
  normalizePortableProject,
  restoreMemoryCore,
  searchRankedCandidates,
  systemClock,
  withTimeout,
  type Clock,
  type EmbeddingClient,
  type EmbeddingVector,
  type HybridSearchResult,
  type MemoryMutationFailure,
  type RecordType
} from '@claude-memory/core'
import { validateNamespace, type NamespaceDbPool } from './db.js'
import {
  BodyTooLargeError,
  noStoreJson,
  readUtf8WithLimit,
  runWithConcurrencyLimit,
  sanitizeClientErrorMessage
} from './http-utils.js'
import { createScopedEmbedder } from './retrieval-service.js'
import { createNamespaceAdapters } from './store-adapter.js'
import type { VectorIndexCache } from './vector-index.js'

export const MCP_MAX_BODY_BYTES = 256 * 1024
export const MCP_MAX_BATCH_SIZE = 20
export const MCP_BATCH_CONCURRENCY = 4
export const MCP_SEARCH_EMBED_TIMEOUT_MS = 5_000
const SUPPORTED_PROTOCOL_VERSIONS = new Set(['2025-03-26', '2024-11-05'])

// Memory tools operate solely on the user's namespace; soft-delete deprecations are reversible via restore_memory.
// Codex uses these MCP hints to auto-approve calls outside danger-full-access (including -s read-only).
const READ_ONLY_TOOL_ANNOTATIONS = { readOnlyHint: true, openWorldHint: false } as const
const CLOSED_MUTATING_TOOL_ANNOTATIONS = { destructiveHint: false, openWorldHint: false } as const

export const SERVER_MCP_TOOLS = [
  {
    name: 'search_memories',
    description:
      'Search stored technical memories (commands, errors, discoveries, procedures, warnings) in your memory namespace.',
    annotations: READ_ONLY_TOOL_ANNOTATIONS,
    inputSchema: {
      type: 'object',
      properties: {
        kind: {
          type: 'string',
          enum: ['all', 'personal', 'team'],
          default: 'all',
          description: 'Which memory records to search.'
        },
        query: { type: 'string', description: 'Search query text' },
        project: { type: 'string', description: 'Optional portable project identifier filter' },
        type: {
          type: 'string',
          enum: ['command', 'error', 'discovery', 'procedure', 'warning'],
          description: 'Optional record type filter'
        },
        limit: {
          type: 'integer',
          minimum: 1,
          maximum: 50,
          description: 'Maximum number of results to return (default 10)'
        }
      },
      required: ['query']
    }
  },
  {
    name: 'update_memory',
    description: 'Update fields on an existing memory record by ID or unique prefix.',
    annotations: CLOSED_MUTATING_TOOL_ANNOTATIONS,
    inputSchema: {
      type: 'object',
      properties: {
        id: { type: 'string', description: 'Memory record ID or unique short prefix' },
        scope: { type: 'string', enum: ['global', 'environment', 'project'] },
        project: { type: 'string', description: 'Optional portable project identifier (empty string clears on shared scopes)' },
        clearProject: { type: 'boolean', description: 'Explicitly clear project when scope is global or environment' },
        command: { type: 'string' },
        exitCode: { type: 'integer' },
        outcome: { type: 'string', enum: ['success', 'failure', 'partial'] },
        resolution: { type: 'string' },
        truncatedOutput: { type: 'string' },
        context: { type: 'object' },
        errorText: { type: 'string' },
        errorType: { type: 'string' },
        cause: { type: 'string' },
        what: { type: 'string' },
        where: { type: 'string' },
        evidence: { type: 'string' },
        confidence: { type: 'string', enum: ['verified', 'inferred', 'tentative'] },
        name: { type: 'string' },
        steps: { type: 'array', items: { type: 'string' } },
        prerequisites: { type: 'array', items: { type: 'string' } },
        verification: { type: 'string' },
        avoid: { type: 'string' },
        useInstead: { type: 'string' },
        reason: { type: 'string' },
        severity: { type: 'string', enum: ['caution', 'warning', 'critical'] }
      },
      required: ['id']
    }
  },
  {
    name: 'deprecate_memory',
    description: 'Deprecate an outdated or incorrect memory record with a reason.',
    annotations: CLOSED_MUTATING_TOOL_ANNOTATIONS,
    inputSchema: {
      type: 'object',
      properties: {
        id: { type: 'string', description: 'Memory record ID or unique short prefix' },
        reason: {
          type: 'string',
          minLength: 10,
          description: 'Reason for deprecation (at least 10 characters)'
        }
      },
      required: ['id', 'reason']
    }
  },
  {
    name: 'restore_memory',
    description: 'Restore a previously deprecated memory record.',
    annotations: CLOSED_MUTATING_TOOL_ANNOTATIONS,
    inputSchema: {
      type: 'object',
      properties: {
        id: { type: 'string', description: 'Memory record ID or unique short prefix' }
      },
      required: ['id']
    }
  }
] as const

const ALLOWED_TOOL_NAMES = new Set<string>(SERVER_MCP_TOOLS.map(tool => tool.name))

export interface HandleMcpRouteContext {
  teamStore?: TeamKnowledgeStore
  req: Request
  namespace: string
  /** Pre-resolved OpenRouter API key supplied by the caller/dispatcher. */
  openRouterApiKey?: string
  dbPool: NamespaceDbPool
  vectorCache: VectorIndexCache
  baseEmbedder: EmbeddingClient
  embedTimeoutMs?: number
  clock?: Clock
}

type JsonRpcId = string | number | null

function rpcError(id: JsonRpcId, code: number, message: string, data?: unknown): Record<string, unknown> {
  return {
    jsonrpc: '2.0',
    id,
    error: data !== undefined ? { code, message, data } : { code, message }
  }
}

function toolErrorResult(text: string): {
  isError: true
  content: Array<{ type: 'text'; text: string }>
} {
  return {
    isError: true,
    content: [{ type: 'text', text }]
  }
}

function formatMcpMutationError(
  failure: MemoryMutationFailure,
  actionLabel: string,
  openRouterApiKey: string | undefined
): string {
  switch (failure.code) {
    case 'prefix_too_short':
      return failure.resolution?.status === 'prefix_too_short'
        ? `Memory ID prefix "${failure.resolution.identifier}" is too short (minimum ${failure.resolution.minimumLength} characters).`
        : failure.message
    case 'ambiguous_prefix':
      return failure.resolution?.status === 'ambiguous'
        ? `Memory ID prefix "${failure.resolution.identifier}" is ambiguous (${failure.resolution.matchingIds.join(', ')}).`
        : failure.message
    case 'not_found':
      return `Record not found: ${failure.resolution?.status === 'not_found' ? failure.resolution.identifier : (failure.recordId ?? '')}`
    case 'store_error': {
      const sanitized = sanitizeClientErrorMessage(
        failure.cause ?? failure.message,
        [openRouterApiKey],
        `${actionLabel} failed`
      )
      return failure.recordId
        ? `${actionLabel} failed for ${failure.recordId}: ${sanitized}`
        : `${actionLabel} failed: ${sanitized}`
    }
    default:
      return failure.message
  }
}

function extractRpcIdForInvalid(msg: unknown): JsonRpcId {
  if (!isPlainObject(msg)) return null
  if (typeof msg.id === 'string') return msg.id
  if (typeof msg.id === 'number' && Number.isFinite(msg.id)) return msg.id
  return null
}

function isValidRpcIdField(value: unknown): value is JsonRpcId {
  return value === null || typeof value === 'string' || (typeof value === 'number' && Number.isFinite(value))
}

async function handleToolCall(
  id: JsonRpcId,
  params: Record<string, unknown>,
  ctx: HandleMcpRouteContext,
  namespace: string,
  effectiveOpenRouterApiKey: string | undefined,
  clock: Clock
): Promise<Record<string, unknown>> {
  const toolName = params.name
  if (typeof toolName !== 'string' || !ALLOWED_TOOL_NAMES.has(toolName)) {
    return rpcError(id, -32602, 'Invalid params: unknown or missing tool name')
  }
  if (params.arguments !== undefined && !isPlainObject(params.arguments)) {
    return rpcError(id, -32602, 'Invalid params: arguments must be an object')
  }

  const args: Record<string, unknown> = isPlainObject(params.arguments) ? params.arguments : {}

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

  if (toolName !== 'search_memories' && typeof args.id === 'string' && isTeamRecordId(args.id.trim())) {
    return { jsonrpc: '2.0', id, result: toolErrorResult('Team Knowledge records are read-only through MCP.') }
  }

  if (toolName === 'search_memories') {
    if (typeof args.query !== 'string' || args.query.trim().length === 0) {
      return rpcError(id, -32602, 'Invalid params: query must be a non-empty string')
    }
    const query = args.query.trim()
    const kind = args.kind === undefined ? 'all' : args.kind
    if (kind !== 'all' && kind !== 'personal' && kind !== 'team') {
      return rpcError(id, -32602, 'Invalid params: kind must be all, personal, or team')
    }
    const team = ctx.teamStore?.store
    if (kind === 'team' && !team) {
      return { jsonrpc: '2.0', id, result: {
        content: [{ type: 'text', text: JSON.stringify({ records: [], total: 0 }) }]
      } }
    }
    const store = kind === 'team' ? team! : kind === 'all' && team
      ? new CompositeRetrievalStore(adapters.store, team)
      : adapters.store

    let typeFilter: RecordType | undefined
    if (args.type !== undefined) {
      typeFilter = asRecordType(args.type)
      if (!typeFilter) {
        return rpcError(id, -32602, 'Invalid params: invalid memory record type')
      }
    }

    let rawProject: string | undefined
    if (args.project !== undefined) {
      if (typeof args.project !== 'string') {
        return rpcError(id, -32602, 'Invalid params: project must be a string')
      }
      rawProject = args.project.trim() || undefined
    }

    let limit = 10
    if (args.limit !== undefined) {
      if (typeof args.limit !== 'number' || !Number.isFinite(args.limit)) {
        return rpcError(id, -32602, 'Invalid params: limit must be a finite integer')
      }
      limit = Math.max(1, Math.min(50, Math.trunc(args.limit)))
    }

    let projectPath: string | undefined
    let onlySharedScopes = false
    if (rawProject) {
      const normalized = normalizePortableProject(rawProject)
      projectPath = normalized.scope === 'project' ? normalized.project : undefined
      onlySharedScopes = normalized.scope === 'environment'
    }

    const persisted = adapters.settingsStore.loadSettings()
    const extractedKeywords = extractFallbackKeywords(query, persisted.settings.maxKeywordQueries)
    const rawKeywordQueries = extractedKeywords.length > 0 ? extractedKeywords : [query]

    const embedTimeoutMs =
      typeof ctx.embedTimeoutMs === 'number' && Number.isFinite(ctx.embedTimeoutMs) && ctx.embedTimeoutMs > 0
        ? Math.min(MCP_SEARCH_EMBED_TIMEOUT_MS, Math.trunc(ctx.embedTimeoutMs))
        : MCP_SEARCH_EMBED_TIMEOUT_MS

    let embedding: EmbeddingVector | undefined
    try {
      const outcome = await withTimeout(
        signal => scopedEmbedder.embed([query], { signal, timeoutMs: embedTimeoutMs }),
        { timeoutMs: embedTimeoutMs, signal: ctx.req.signal }
      )
      if (outcome.completed) {
        embedding = outcome.value[0]
      }
    } catch {
      // Fall back cleanly to BM25/keyword search when OpenRouter is unavailable, slow, or unconfigured
    }

    const sourceLimit = Math.max(limit * 3, limit)
    const ranked = await searchRankedCandidates(
      {
        rawKeywordQueries,
        settings: persisted.settings,
        project: projectPath,
        semanticProject: projectPath,
        onlySharedScopes,
        type: typeFilter,
        excludeDeprecated: true,
        embeddings: embedding ? [embedding] : [],
        rawPromptEmbedding: embedding,
        sourceLimit,
        resultLimit: limit,
        signal: ctx.req.signal
      },
      store
    )

    let results: HybridSearchResult[] = ranked.results
    if (results.length === 0) {
      results = await store.bm25Search({
        query,
        project: projectPath,
        includeGlobal: Boolean(projectPath),
        onlySharedScopes,
        type: typeFilter,
        excludeDeprecated: true,
        limit,
        signal: ctx.req.signal
      })
    }

    const formatted = results.slice(0, limit).map(formatSearchResultForTool)
    return {
      jsonrpc: '2.0',
      id,
      result: {
        content: [
          {
            type: 'text',
            text: JSON.stringify({ records: formatted, total: formatted.length })
          }
        ]
      }
    }
  }

  if (toolName === 'update_memory') {
    if (typeof args.id !== 'string' || args.id.trim().length === 0) {
      return rpcError(id, -32602, 'Invalid params: id must be a non-empty string')
    }

    const rawFields: Record<string, unknown> = { ...args }
    delete rawFields.id

    const result = await applyMemoryUpdateCore(
      { id: args.id.trim(), fields: rawFields },
      {
        store: adapters.store,
        resolveRecord: identifier => adapters.store.resolveRecordByIdOrPrefix(identifier),
        clock,
        normalizeProject: raw => normalizePortableProject(raw).project,
        allowDeprecatedRecords: false,
        allowDeprecatedField: false,
        rejectInvalidFields: true,
        validateMergedRecord: true
      }
    )

    if (!result.ok) {
      return {
        jsonrpc: '2.0',
        id,
        result: toolErrorResult(formatMcpMutationError(result, 'Update', effectiveOpenRouterApiKey))
      }
    }

    return {
      jsonrpc: '2.0',
      id,
      result: {
        content: [
          {
            type: 'text',
            text: JSON.stringify({
              updated: result.updatedFields,
              record: result.record ? formatRecordForTool(result.record) : null
            })
          }
        ]
      }
    }
  }

  if (toolName === 'deprecate_memory') {
    if (typeof args.id !== 'string' || args.id.trim().length === 0) {
      return rpcError(id, -32602, 'Invalid params: id must be a non-empty string')
    }
    if (typeof args.reason !== 'string' || args.reason.trim().length < 10) {
      return rpcError(id, -32602, 'Invalid params: reason must be at least 10 characters')
    }

    const result = await deprecateMemoryCore(
      { id: args.id.trim(), reason: args.reason.trim() },
      {
        store: adapters.store,
        resolveRecord: identifier => adapters.store.resolveRecordByIdOrPrefix(identifier),
        clock,
        minReasonLength: 10,
        reasonPrefix: 'manual:mcp: ',
        allowAlreadyDeprecated: false
      }
    )

    if (!result.ok) {
      return {
        jsonrpc: '2.0',
        id,
        result: toolErrorResult(formatMcpMutationError(result, 'Deprecation', effectiveOpenRouterApiKey))
      }
    }

    return {
      jsonrpc: '2.0',
      id,
      result: {
        content: [
          {
            type: 'text',
            text: JSON.stringify({
              deprecated: result.id,
              reason: result.reason,
              record: result.record ? formatRecordForTool(result.record) : null
            })
          }
        ]
      }
    }
  }

  if (toolName === 'restore_memory') {
    if (typeof args.id !== 'string' || args.id.trim().length === 0) {
      return rpcError(id, -32602, 'Invalid params: id must be a non-empty string')
    }

    const result = await restoreMemoryCore(
      { id: args.id.trim() },
      {
        store: adapters.store,
        resolveRecord: identifier => adapters.store.resolveRecordByIdOrPrefix(identifier)
      }
    )

    if (!result.ok) {
      return {
        jsonrpc: '2.0',
        id,
        result: toolErrorResult(formatMcpMutationError(result, 'Restore', effectiveOpenRouterApiKey))
      }
    }

    return {
      jsonrpc: '2.0',
      id,
      result: {
        content: [
          {
            type: 'text',
            text: JSON.stringify({
              restored: result.id,
              record: result.record ? formatRecordForTool(result.record) : null
            })
          }
        ]
      }
    }
  }

  return rpcError(id, -32602, `Invalid params: unknown tool ${toolName}`)
}

async function handleSingleRpc(
  msg: unknown,
  sessionHeader: string | null,
  ctx: HandleMcpRouteContext,
  namespace: string,
  effectiveOpenRouterApiKey: string | undefined,
  clock: Clock
): Promise<{ response: Record<string, unknown> | null; status: number; sessionId?: string }> {
  if (!isPlainObject(msg) || msg.jsonrpc !== '2.0' || typeof msg.method !== 'string' || !msg.method) {
    return {
      status: 400,
      response: rpcError(extractRpcIdForInvalid(msg), -32600, 'Invalid Request')
    }
  }

  const hasId = 'id' in msg && msg.id !== undefined
  if (hasId && !isValidRpcIdField(msg.id)) {
    return {
      status: 400,
      response: rpcError(null, -32600, 'Invalid Request')
    }
  }

  if (!hasId) {
    return { status: 202, response: null }
  }

  const id: JsonRpcId = msg.id as JsonRpcId
  const method = msg.method
  const params = isPlainObject(msg.params) ? msg.params : {}

  if (method === 'initialize') {
    const reqVer = typeof params.protocolVersion === 'string' ? params.protocolVersion : ''
    const protocolVersion = SUPPORTED_PROTOCOL_VERSIONS.has(reqVer) ? reqVer : '2025-03-26'
    const sessionId = sessionHeader || crypto.randomUUID()
    return {
      status: 200,
      sessionId,
      response: {
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion,
          capabilities: { tools: {} },
          serverInfo: { name: 'claude-memory-proxy', version: '0.1.0' }
        }
      }
    }
  }

  if (method === 'ping') {
    return {
      status: 200,
      response: { jsonrpc: '2.0', id, result: {} }
    }
  }

  if (method === 'tools/list') {
    return {
      status: 200,
      response: { jsonrpc: '2.0', id, result: { tools: SERVER_MCP_TOOLS } }
    }
  }

  if (method === 'tools/call') {
    if (!isPlainObject(msg.params)) {
      return {
        status: 200,
        response: rpcError(id, -32602, 'Invalid params: params must be an object')
      }
    }
    const response = await handleToolCall(
      id,
      msg.params,
      ctx,
      namespace,
      effectiveOpenRouterApiKey,
      clock
    )
    return { status: 200, response }
  }

  return {
    status: 200,
    response: rpcError(id, -32601, `Method not found: ${method}`)
  }
}

export async function handleMcpRoute(ctx: HandleMcpRouteContext): Promise<Response> {
  const { req } = ctx
  const clock = ctx.clock ?? systemClock
  const namespace = validateNamespace(ctx.namespace)
  const effectiveOpenRouterApiKey = ctx.openRouterApiKey?.trim() || undefined

  if (req.method === 'DELETE') {
    const sessionHeader = req.headers.get('mcp-session-id')
    const extra: Record<string, string> = sessionHeader ? { 'Mcp-Session-Id': sessionHeader } : {}
    return noStoreJson({ ok: true }, 200, extra)
  }

  if (req.method !== 'POST') {
    return noStoreJson(
      { error: { type: 'proxy_error', message: 'Method not allowed' } },
      405,
      { Allow: 'POST, DELETE' }
    )
  }

  let rawBody: string
  try {
    rawBody = await readUtf8WithLimit(req, MCP_MAX_BODY_BYTES)
  } catch (error) {
    if (error instanceof BodyTooLargeError) {
      return noStoreJson(
        { error: { type: 'proxy_error', message: error.message } },
        413
      )
    }
    throw error
  }

  let parsed: unknown
  try {
    parsed = JSON.parse(rawBody)
  } catch {
    return noStoreJson(rpcError(null, -32700, 'Parse error'), 400)
  }

  const sessionHeader = req.headers.get('mcp-session-id')

  if (Array.isArray(parsed)) {
    if (parsed.length === 0) {
      return noStoreJson(rpcError(null, -32600, 'Invalid Request'), 400)
    }
    if (parsed.length > MCP_MAX_BATCH_SIZE) {
      return noStoreJson(
        rpcError(null, -32600, `Invalid Request: batch size exceeds maximum of ${MCP_MAX_BATCH_SIZE}`),
        400
      )
    }
    const results = await runWithConcurrencyLimit(
      parsed,
      MCP_BATCH_CONCURRENCY,
      item => handleSingleRpc(item, sessionHeader, ctx, namespace, effectiveOpenRouterApiKey, clock)
    )
    const responses = results
      .filter((r): r is { response: Record<string, unknown>; status: number; sessionId?: string } => r.response !== null)
      .map(r => r.response)

    if (responses.length === 0) {
      return new Response(null, { status: 202, headers: { 'Cache-Control': 'no-store' } })
    }

    const sessionId = results.find(r => r.sessionId)?.sessionId || sessionHeader
    const extra: Record<string, string> = sessionId ? { 'Mcp-Session-Id': sessionId } : {}
    return noStoreJson(responses, 200, extra)
  }

  const result = await handleSingleRpc(
    parsed,
    sessionHeader,
    ctx,
    namespace,
    effectiveOpenRouterApiKey,
    clock
  )
  if (result.response === null) {
    return new Response(null, { status: 202, headers: { 'Cache-Control': 'no-store' } })
  }

  const extra: Record<string, string> = {}
  const outSessionId = result.sessionId || sessionHeader
  if (outSessionId) {
    extra['Mcp-Session-Id'] = outSessionId
  }
  return noStoreJson(result.response, result.status, extra)
}
