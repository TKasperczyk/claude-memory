import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import {
  DEFAULT_SERVER_EMBEDDING_DIM,
  isPlainObject,
  resolveEmbeddingThresholdDefaults,
  systemClock,
  type Clock,
  type EmbeddingClient,
  type IdGenerator,
  type LlmTransport
} from '@claude-memory/core'
import { ProxyConfigError, type ProxyServerConfig } from './config.js'
import {
  DatabasePoolClosedError,
  InvalidNamespaceError,
  NamespaceDbPool,
  validateNamespace
} from './db.js'
import {
  BodyTooLargeError,
  NamespaceApiKeyRegistry,
  errorJson,
  noStoreJson,
  readUtf8WithLimit
} from './http-utils.js'
import { createProxyOAuthLlmTransport } from './llm-transport.js'
import { MaintenanceScheduler } from './maintenance-scheduler.js'
import { TEAM_PROMOTE_PATH, TEAM_ROUTE_PREFIX, handleTeamRoute } from './team-handler.js'
import { TeamKnowledgeStore } from './team-store.js'
import { handleMcpRoute } from './mcp-handler.js'
import { handleMeRoute, isKnownMeRoute } from './me-handler.js'
import {
  DEFAULT_OPENROUTER_EMBEDDING_MODEL,
  createOpenRouterEmbedder,
  createResilientEmbedder,
  type FetchLike
} from './openrouter-embed.js'
import {
  handlePrepareRoute,
  normalizeHeaderRecord,
  resolveWireProvider
} from './prepare-handler.js'
import { SessionObserver, type ObserveToolCallInput } from './session-observer.js'
import { ackHelpfulNotice, normalizeNoticeUserId } from './sqlite-helpful-notices.js'
import { SessionInjectionStore } from './turn-injector.js'
import { VectorIndexCache } from './vector-index.js'
import { validSessionId } from './wire-utils.js'
import { DEFAULT_WIRE_PATHS } from './wire-types.js'

const OBSERVE_MAX_BODY_BYTES = 16 * 1024 * 1024
const DEFAULT_SHUTDOWN_TIMEOUT_MS = 10_000
const SERVER_IDLE_TIMEOUT_SECONDS = 120

export interface MemorySidecarDeps {
  fetchFn?: FetchLike
  llm?: LlmTransport
  baseEmbedder?: EmbeddingClient
  clock?: Clock
  ids?: IdGenerator
  shutdownTimeoutMs?: number
}

export interface MemorySidecarServer {
  readonly port: number | undefined
  readonly socketPath: string | undefined
  readonly dbPool: NamespaceDbPool
  readonly vectorCache: VectorIndexCache
  readonly observer: SessionObserver
  readonly maintenanceScheduler: MaintenanceScheduler
  start(): Promise<void>
  stop(): Promise<void>
  handleRequest(req: Request): Promise<Response>
}

interface ResolvedOpenRouterKeys {
  userId: string
  userKey: string | undefined
  callTimeKey: string | undefined
  hasKeySignal: boolean | undefined
}

function verifyInternalSecret(
  req: Request,
  expectedSecret: string
): 'ok' | 'missing' | 'mismatch' {
  const provided = req.headers.get('x-memory-internal-secret')
  if (provided === null || provided === '') {
    return 'missing'
  }
  const expectedDigest = crypto.createHash('sha256').update(expectedSecret, 'utf8').digest()
  const providedDigest = crypto.createHash('sha256').update(provided, 'utf8').digest()
  return crypto.timingSafeEqual(expectedDigest, providedDigest) ? 'ok' : 'mismatch'
}

function parseHasOpenRouterKeyHeader(headers: Headers): boolean | undefined {
  const raw = headers.get('x-memory-has-openrouter-key')?.trim().toLowerCase()
  if (raw === '0' || raw === 'false') return false
  if (raw === '1' || raw === 'true') return true
  return undefined
}

function prepareSocketPath(socketPath: string): void {
  const resolved = path.resolve(socketPath)
  if (resolved.includes('\0')) {
    throw new Error('Invalid socketPath: null byte not allowed')
  }
  fs.mkdirSync(path.dirname(resolved), { recursive: true })
  try {
    const stat = fs.lstatSync(resolved)
    if (stat.isSymbolicLink()) {
      throw new Error(`Refusing symlinked socketPath: ${resolved}`)
    }
    if (stat.isDirectory()) {
      throw new Error(`socketPath is a directory: ${resolved}`)
    }
    fs.unlinkSync(resolved)
  } catch (error) {
    const err = error as NodeJS.ErrnoException
    if (err.code !== 'ENOENT') {
      throw error
    }
  }
}

export function sanitizeErrorMessage(err: unknown): string {
  const raw = err instanceof Error ? err.message : String(err)
  return raw
    .replace(/\bBearer\s+[A-Za-z0-9._~+/=-]+/gi, 'Bearer [REDACTED]')
    .replace(/\bsk-[A-Za-z0-9._~+/=-]+/g, 'sk-[REDACTED]')
    .replace(
      /\b(x-api-key|x-memory-internal-secret|x-memory-openrouter-key)(\s*[:=]\s*)\S+/gi,
      '$1$2[REDACTED]'
    )
}

async function waitWithTimeout(promise: Promise<unknown>, timeoutMs: number): Promise<void> {
  if (timeoutMs <= 0) {
    await promise
    return
  }
  let timer: ReturnType<typeof setTimeout> | null = null
  try {
    await Promise.race([
      promise,
      new Promise<void>(resolve => {
        timer = setTimeout(resolve, timeoutMs)
        timer.unref?.()
      })
    ])
  } finally {
    if (timer !== null) {
      clearTimeout(timer)
    }
  }
}

export function createSidecarServer(
  config: ProxyServerConfig,
  deps: MemorySidecarDeps = {}
): MemorySidecarServer {
  const clock = deps.clock ?? systemClock
  const shutdownTimeoutMs = Math.max(
    1,
    Math.trunc(deps.shutdownTimeoutMs ?? DEFAULT_SHUTDOWN_TIMEOUT_MS)
  )

  const directEmbedding = Boolean(config.directEmbedding)
  const serverEmbedApiKey = directEmbedding
    ? config.embeddingApiKey?.trim() || undefined
    : (config.embeddingApiKey ?? config.openRouterApiKey)
  const embedBaseUrl = directEmbedding
    ? config.embeddingBaseUrl?.trim() || undefined
    : (config.embeddingBaseUrl ?? config.openRouterBaseUrl)
  if (directEmbedding && (!embedBaseUrl || !serverEmbedApiKey)) {
    throw new ProxyConfigError(
      'Direct embedding mode requires both embeddingBaseUrl and embeddingApiKey'
    )
  }
  const embedModel = config.embeddingModel

  const primaryEmbedder =
    deps.baseEmbedder
      ? undefined
      : createOpenRouterEmbedder({
          baseUrl: embedBaseUrl!,
          ...(embedModel ? { model: embedModel } : {}),
          defaultApiKey: serverEmbedApiKey,
          includeProvider: !directEmbedding,
          ignoreCallerApiKey: directEmbedding,
          ...(!directEmbedding && config.openRouterProvider ? { provider: config.openRouterProvider } : {}),
          dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
          timeoutMs: config.openRouterTimeoutMs,
          fetchFn: deps.fetchFn
        })

  const fallbackEmbedder =
    !deps.baseEmbedder && config.embeddingFallbackBaseUrl && config.embeddingFallbackApiKey
      ? createOpenRouterEmbedder({
          baseUrl: config.embeddingFallbackBaseUrl,
          ...(config.embeddingFallbackModel ? { model: config.embeddingFallbackModel } : {}),
          defaultApiKey: config.embeddingFallbackApiKey,
          includeProvider: !config.embeddingFallbackDirect,
          ignoreCallerApiKey: true,
          ...(!config.embeddingFallbackDirect && config.embeddingFallbackProvider
            ? { provider: config.embeddingFallbackProvider }
            : {}),
          dimensions: DEFAULT_SERVER_EMBEDDING_DIM,
          timeoutMs: config.openRouterTimeoutMs,
          fetchFn: deps.fetchFn
        })
      : undefined

  const baseEmbedder =
    deps.baseEmbedder
    ?? createResilientEmbedder({
      primary: primaryEmbedder!,
      ...(fallbackEmbedder ? { fallback: fallbackEmbedder } : {}),
      ...(config.embeddingHedgeDelayMs !== undefined
        ? { hedgeDelayMs: config.embeddingHedgeDelayMs }
        : {}),
      onEvent: (event) => {
        if (
          event.kind === 'primary_failed_fallback_started'
          || event.kind === 'fallback_won'
          || event.kind === 'write_retry'
        ) {
          console.warn(
            `[proxy-server:embed] ${event.kind} (attempt=${event.attempt}${event.error ? `, err=${sanitizeErrorMessage(event.error)}` : ''})`
          )
        }
      }
    })

  const embeddingDim = baseEmbedder.dimensions

  const vectorCache = new VectorIndexCache({
    dim: embeddingDim,
    maxBytes: config.vectorMaxBytes,
    idleTtlMs: config.vectorIdleTtlMs,
    clock
  })

  const effectiveEmbedModel = embedModel ?? (deps.baseEmbedder ? undefined : DEFAULT_OPENROUTER_EMBEDDING_MODEL)
  const dbPool = new NamespaceDbPool({
    dataDir: config.dataDir,
    maxOpenDbs: config.maxOpenDbs,
    idleTtlMs: config.dbIdleTtlMs,
    embeddingDim,
    defaultSettingsOverrides: resolveEmbeddingThresholdDefaults(effectiveEmbedModel),
    clock,
    onEvict: (ns) => {
      vectorCache.invalidate(ns)
    }
  })

  const llm =
    deps.llm
    ?? createProxyOAuthLlmTransport({
      internalUrl: config.aiProxyInternalUrl,
      proxyApiKey: config.memoryProxyApiKey,
      internalSecret: config.internalSecret,
      timeoutMs: config.llmTimeoutMs,
      fetchFn: deps.fetchFn
    })
  const retrievalLlm =
    deps.llm || (config.aiProxyInternalUrl.trim() && config.memoryProxyApiKey.trim())
      ? llm
      : undefined

  const teamStore = config.teamEnabled ? new TeamKnowledgeStore({
    dataDir: config.dataDir,
    baseEmbedder,
    llm: retrievalLlm,
    vectorMaxBytes: config.vectorMaxBytes,
    vectorIdleTtlMs: config.vectorIdleTtlMs,
    dbIdleTtlMs: config.dbIdleTtlMs,
    clock
  }) : undefined

  const apiKeyRegistry = new NamespaceApiKeyRegistry()
  let maintenanceScheduler!: MaintenanceScheduler

  const observer = new SessionObserver({
    teamStore,
    dbPool,
    vectorCache,
    baseEmbedder,
    llm,
    defaultOpenRouterApiKey: serverEmbedApiKey,
    apiKeyRegistry,
    idleMs: config.sessionIdleMs,
    sweepIntervalMs: config.idleSweepIntervalMs,
    clock,
    ids: deps.ids,
    onNamespaceDirty: (ns) => {
      maintenanceScheduler.markDirty(ns, apiKeyRegistry.resolveForNamespace(ns))
    }
  })

  maintenanceScheduler = new MaintenanceScheduler({
    dbPool,
    vectorCache,
    baseEmbedder,
    llm,
    defaultOpenRouterApiKey: serverEmbedApiKey,
    apiKeyRegistry,
    resolveOpenRouterApiKey: (ns) =>
      directEmbedding ? serverEmbedApiKey : apiKeyRegistry.resolveForNamespace(ns),
    initialDelayMs: config.maintenanceInitialDelayMs,
    intervalMs: config.maintenanceIntervalMs,
    hasExplicitIntervalOverride: Boolean(config.hasExplicitMaintenanceIntervalOverride),
    embeddingDim,
    clock,
    ids: deps.ids
  })

  const injectionStore = new SessionInjectionStore({ clock })

  let bunServer: ReturnType<typeof Bun.serve> | null = null
  let boundPort: number | undefined
  let createdSocketPath: string | undefined
  let idleTimer: ReturnType<typeof setInterval> | null = null
  let stopPromise: Promise<void> | null = null
  let shuttingDown = false
  const inFlightRequests = new Set<Promise<Response>>()

  function resolveRequestOpenRouterKeys(
    req: Request,
    namespace: string | undefined,
    bodyKey?: string,
    bodyHasKey?: boolean,
    bodyUserId?: string
  ): ResolvedOpenRouterKeys {
    const userId =
      req.headers.get('x-memory-user-id')?.trim()
      || bodyUserId?.trim()
      || 'anonymous'
    if (directEmbedding) {
      return {
        userId,
        userKey: undefined,
        callTimeKey: serverEmbedApiKey,
        hasKeySignal: Boolean(serverEmbedApiKey?.trim())
      }
    }
    const headerHasKey = parseHasOpenRouterKeyHeader(req.headers)
    const hasKeySignal = headerHasKey !== undefined ? headerHasKey : bodyHasKey
    const rawUserKey =
      req.headers.get('x-memory-openrouter-key')?.trim()
      || bodyKey?.trim()
      || undefined

    if (hasKeySignal === false) {
      if (namespace) observer.clearNamespaceApiKey(namespace, userId)
      return {
        userId,
        userKey: undefined,
        callTimeKey: serverEmbedApiKey,
        hasKeySignal: false
      }
    }

    if (rawUserKey) {
      const isUserPersonalKey = rawUserKey !== serverEmbedApiKey?.trim()
      if (namespace && isUserPersonalKey) {
        observer.setNamespaceApiKey(namespace, rawUserKey, userId)
      }
      return {
        userId,
        userKey: isUserPersonalKey ? rawUserKey : undefined,
        callTimeKey: rawUserKey,
        hasKeySignal
      }
    }

    return {
      userId,
      userKey: undefined,
      callTimeKey: serverEmbedApiKey,
      hasKeySignal
    }
  }

  async function handleObserve(req: Request, namespace: string): Promise<Response> {
    if (req.method !== 'POST') {
      return errorJson(405, 'Method not allowed', { Allow: 'POST' })
    }

    let rawOuter: string
    try {
      rawOuter = await readUtf8WithLimit(req, OBSERVE_MAX_BODY_BYTES)
    } catch (error) {
      if (error instanceof BodyTooLargeError) {
        return errorJson(413, error.message)
      }
      return errorJson(400, 'Failed to read request body')
    }

    let outer: unknown
    try {
      outer = JSON.parse(rawOuter)
    } catch {
      return errorJson(400, 'Invalid JSON body')
    }

    if (!isPlainObject(outer)) {
      return errorJson(400, 'Request body must be a JSON object')
    }

    const provider = resolveWireProvider(outer.provider, req.headers.get('x-memory-provider'))
    if (!provider) {
      return errorJson(400, 'Invalid or missing provider')
    }

    const sessionId =
      typeof outer.sessionId === 'string'
        ? outer.sessionId.trim()
        : (req.headers.get('x-memory-session-id')?.trim() ?? '')
    if (!validSessionId(sessionId)) {
      return errorJson(400, 'Invalid or missing sessionId')
    }

    const reqPath =
      typeof outer.path === 'string' && outer.path.trim().length > 0
        ? outer.path.trim()
        : DEFAULT_WIRE_PATHS[provider]

    const bodyKey = typeof outer.openRouterApiKey === 'string' ? outer.openRouterApiKey : undefined
    const bodyHasKey =
      typeof outer.hasOpenRouterKey === 'boolean' ? outer.hasOpenRouterKey : undefined
    const bodyUserId =
      typeof outer.userId === 'string' && outer.userId.trim().length > 0
        ? outer.userId.trim()
        : typeof outer.userId === 'number' && Number.isFinite(outer.userId)
          ? String(outer.userId)
          : undefined
    const { userId, userKey, hasKeySignal } = resolveRequestOpenRouterKeys(
      req,
      namespace,
      bodyKey,
      bodyHasKey,
      bodyUserId
    )

    const headers = normalizeHeaderRecord(outer.headers, req.headers)
    const hasHeaders = Object.keys(headers).length > 0

    const isCompaction = outer.isCompaction === true

    const snapshotId =
      typeof outer.snapshotId === 'string' && outer.snapshotId.trim().length > 0
        ? outer.snapshotId.trim()
        : undefined

    const requestBody =
      typeof outer.requestBody === 'string' || isPlainObject(outer.requestBody)
        ? outer.requestBody
        : undefined

    const assistantText = typeof outer.assistantText === 'string' ? outer.assistantText : undefined

    const toolCalls = Array.isArray(outer.toolCalls)
      ? outer.toolCalls.filter(
          (tc): tc is ObserveToolCallInput => isPlainObject(tc) && typeof tc.name === 'string'
        )
      : undefined

    // Ensure namespace database file/schema is initialized before accepting observe
    dbPool.getDb(namespace)

    const queued = observer.enqueue({
      provider,
      path: reqPath,
      ...(hasHeaders ? { headers } : {}),
      sessionId,
      namespace,
      userId,
      ...(userKey ? { openRouterApiKey: userKey } : {}),
      ...(hasKeySignal !== undefined ? { hasOpenRouterKey: hasKeySignal } : {}),
      ...(isCompaction ? { isCompaction: true } : {}),
      ...(snapshotId ? { snapshotId } : {}),
      ...(requestBody !== undefined ? { requestBody } : {}),
      ...(assistantText !== undefined ? { assistantText } : {}),
      ...(toolCalls !== undefined ? { toolCalls } : {})
    })

    if (!queued) {
      return noStoreJson({ ok: false, error: 'Observe queue full' }, 503)
    }

    return noStoreJson({ ok: true, queued: true }, 202)
  }

  async function dispatchRequest(req: Request): Promise<Response> {
    let url: URL
    try {
      url = new URL(req.url)
    } catch {
      return errorJson(400, 'Invalid request URL')
    }

    const pathname = url.pathname

    if (pathname === '/health') {
      if (req.method !== 'GET') {
        return errorJson(405, 'Method not allowed', { Allow: 'GET' })
      }
      return noStoreJson(
        {
          ok: true,
          loadedNamespaces: vectorCache.listLoadedNamespaces(),
          vectorCacheBytes: vectorCache.totalBytes()
        },
        200
      )
    }

    if (!pathname.startsWith('/v1/memory/')) {
      return errorJson(404, 'Not found')
    }

    // Bug #10c: Fail closed when MEMORY_INTERNAL_SECRET is unset or empty.
    const configuredSecret = config.internalSecret?.trim()
    if (!configuredSecret) {
      return errorJson(403, 'MEMORY_INTERNAL_SECRET is not configured')
    }
    const secretStatus = verifyInternalSecret(req, configuredSecret)
    if (secretStatus === 'missing') {
      return errorJson(401, 'Missing internal secret')
    }
    if (secretStatus === 'mismatch') {
      return errorJson(403, 'Invalid internal secret')
    }

    if (pathname.startsWith(TEAM_ROUTE_PREFIX)) {
      if (!teamStore) return errorJson(404, 'Not found')
      const rawNamespace = req.headers.get('x-memory-namespace')
      let namespace: string | undefined
      if (rawNamespace !== null || pathname === TEAM_PROMOTE_PATH) {
        try {
          namespace = validateNamespace(rawNamespace ?? '')
        } catch (error) {
          return errorJson(400, error instanceof InvalidNamespaceError ? error.message : 'Invalid X-Memory-Namespace')
        }
      }
      const { callTimeKey } = resolveRequestOpenRouterKeys(req, namespace)
      return handleTeamRoute({ req, url, namespace, openRouterApiKey: callTimeKey, teamStore, dbPool, vectorCache, clock })
    }

    const isNoticeAck = pathname === '/v1/memory/notices/ack'
    const isKnownRoute =
      pathname === '/v1/memory/prepare'
      || pathname === '/v1/memory/observe'
      || pathname === '/v1/memory/mcp'
      || isNoticeAck
      || isKnownMeRoute(pathname)

    if (!isKnownRoute) {
      return errorJson(404, 'Not found')
    }

    const rawNamespace = req.headers.get('x-memory-namespace') ?? ''
    let namespace: string
    try {
      namespace = validateNamespace(rawNamespace)
    } catch (error) {
      const msg =
        error instanceof InvalidNamespaceError
          ? error.message
          : 'Invalid or missing X-Memory-Namespace'
      return errorJson(400, msg)
    }

    if (pathname === '/v1/memory/observe') {
      return handleObserve(req, namespace)
    }

    if (isNoticeAck) {
      if (req.method !== 'POST') {
        return errorJson(405, 'Method not allowed', { Allow: 'POST' })
      }
      const userId = normalizeNoticeUserId(req.headers.get('x-memory-user-id'))
      if (!userId) {
        return errorJson(400, 'Invalid or missing X-Memory-User-Id')
      }

      let body: unknown
      try {
        body = await req.json()
      } catch {
        return errorJson(400, 'Invalid JSON body')
      }
      const noticeId = isPlainObject(body) ? body.noticeId : undefined
      if (typeof noticeId !== 'number' || !Number.isSafeInteger(noticeId) || noticeId <= 0) {
        return errorJson(400, 'noticeId must be a positive safe integer')
      }

      ackHelpfulNotice(dbPool.getDb(namespace), userId, noticeId, clock.now())
      return new Response(null, { status: 204, headers: { 'Cache-Control': 'no-store' } })
    }

    const resolvedKeys = resolveRequestOpenRouterKeys(req, namespace)

    if (pathname === '/v1/memory/prepare') {
      return handlePrepareRoute({
        teamStore,
        req,
        namespace,
        userId: resolvedKeys.userId,
        openRouterApiKey: resolvedKeys.callTimeKey,
        userOpenRouterApiKey: resolvedKeys.userKey,
        hasOpenRouterKey: resolvedKeys.hasKeySignal,
        dbPool,
        vectorCache,
        baseEmbedder,
        llm: retrievalLlm,
        injectionStore,
        observer,
        clock
      })
    }

    if (pathname === '/v1/memory/mcp') {
      return handleMcpRoute({
        teamStore,
        req,
        namespace,
        openRouterApiKey: resolvedKeys.callTimeKey,
        dbPool,
        vectorCache,
        baseEmbedder,
        clock
      })
    }

    return handleMeRoute({
      teamStore,
      req,
      url,
      namespace,
      openRouterApiKey: resolvedKeys.callTimeKey,
      serverHasOpenRouterKey: Boolean(serverEmbedApiKey?.trim()),
      dbPool,
      vectorCache,
      baseEmbedder,
      llm: retrievalLlm,
      getInProgressExtractionCount: (ns) => observer.getInProgressExtractionCount(ns),
      isMaintenanceRunning: (ns) => maintenanceScheduler.isRunning(ns),
      ...(config.hasExplicitMaintenanceIntervalOverride
        ? { autoMaintenanceIntervalHours: config.maintenanceIntervalMs / (60 * 60 * 1000) }
        : {}),
      clock
    })
  }

  async function handleRequest(req: Request): Promise<Response> {
    if (shuttingDown || dbPool.isClosed()) {
      return errorJson(503, 'Server shutting down')
    }

    const task = dispatchRequest(req)
    inFlightRequests.add(task)
    try {
      return await task
    } catch (error) {
      if (error instanceof DatabasePoolClosedError) {
        return errorJson(503, 'Server shutting down')
      }
      throw error
    } finally {
      inFlightRequests.delete(task)
    }
  }

  function handleServeError(err: unknown): Response {
    const code =
      err && typeof err === 'object' && 'code' in err && typeof (err as { code?: unknown }).code === 'string'
        ? ` (${(err as { code: string }).code})`
        : ''
    console.error(`[proxy-server] Unhandled request error${code}: ${sanitizeErrorMessage(err)}`)
    return errorJson(500, 'Internal server error')
  }

  async function drainInFlightRequests(): Promise<void> {
    while (inFlightRequests.size > 0) {
      await Promise.allSettled(Array.from(inFlightRequests))
    }
  }

  return {
    get port(): number | undefined {
      return boundPort
    },
    get socketPath(): string | undefined {
      return createdSocketPath
    },
    dbPool,
    vectorCache,
    observer,
    maintenanceScheduler,
    handleRequest,

    async start(): Promise<void> {
      if (bunServer) return

      const serveOptions = { idleTimeout: SERVER_IDLE_TIMEOUT_SECONDS, fetch: handleRequest, error: handleServeError }
      if (config.socketPath) {
        const resolvedSocket = path.resolve(config.socketPath)
        prepareSocketPath(resolvedSocket)
        bunServer = Bun.serve({
          unix: resolvedSocket,
          ...serveOptions
        })
        fs.chmodSync(resolvedSocket, config.socketMode)
        createdSocketPath = resolvedSocket
        boundPort = undefined
      } else {
        bunServer = Bun.serve({
          hostname: config.host,
          port: config.port,
          ...serveOptions
        })
        boundPort = bunServer.port ?? config.port
        createdSocketPath = undefined
      }

      observer.start()
      maintenanceScheduler.start()

      const ttlCandidates = [config.dbIdleTtlMs, config.vectorIdleTtlMs].filter(ms => ms > 0)
      if (ttlCandidates.length > 0 && !idleTimer) {
        const minTtl = Math.min(...ttlCandidates)
        const sweepMs = Math.max(50, Math.min(60_000, Math.floor(minTtl / 2)))
        idleTimer = setInterval(() => {
          dbPool.evictIdle()
          vectorCache.evictIdle()
          teamStore?.evictIdle()
        }, sweepMs)
        idleTimer.unref?.()
      }
    },

    async stop(): Promise<void> {
      if (stopPromise) return stopPromise
      stopPromise = (async () => {
        shuttingDown = true

        if (idleTimer) {
          clearInterval(idleTimer)
          idleTimer = null
        }

        // Stop accepting new connections first without forcibly aborting in-flight handlers
        const activeServer = bunServer
        if (activeServer) {
          try {
            activeServer.stop(false)
          } catch {
            // ignore server stop errors
          }
        }

        await waitWithTimeout(
          Promise.allSettled([
            drainInFlightRequests(),
            observer.stop(),
            maintenanceScheduler.stop(),
            teamStore?.stopExtraction()
          ]),
          shutdownTimeoutMs
        )

        if (activeServer) {
          try {
            activeServer.stop(true)
          } catch {
            // ignore forced stop errors
          }
        }
        bunServer = null

        teamStore?.close()
        vectorCache.clear()
        dbPool.closeAll()

        if (createdSocketPath) {
          const sock = createdSocketPath
          createdSocketPath = undefined
          try {
            const stat = fs.lstatSync(sock)
            if (!stat.isSymbolicLink() && !stat.isDirectory()) {
              fs.unlinkSync(sock)
            }
          } catch {
            // ignore already-removed socket
          }
        }
        boundPort = undefined
      })()
      return stopPromise
    }
  }
}
