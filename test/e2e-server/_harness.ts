import crypto from 'node:crypto'
import fs from 'node:fs'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import { Database } from 'bun:sqlite'

// ---------------------------------------------------------------------------
// 1. Constants & Centralized Config Adapter
// ---------------------------------------------------------------------------

export const REPO_ROOT = path.resolve(import.meta.dir, '../..')
export const REAL_USER_MEMORY_DIR = path.resolve(os.homedir(), '.claude-memory')
export const DEFAULT_EMBEDDING_DIM = 1024
export const LOCAL_EMBEDDING_DIM = 4096
export const DEFAULT_E2E_INTERNAL_SECRET = 'e2e-sidecar-internal-secret'
export const SIDECAR_ENTRYPOINT = path.join(REPO_ROOT, 'packages/proxy-server/src/index.ts')
export const CORE_PACKAGE_DIR = path.join(REPO_ROOT, 'packages/core')

export const SIDECAR_ENV_KEYS = {
  dataDir: 'MEMORY_DATA_DIR',
  socketPath: 'MEMORY_SOCKET_PATH',
  host: 'MEMORY_HOST',
  port: 'MEMORY_PORT',
  openRouterApiKey: 'OPENROUTER_API_KEY',
  openRouterBaseUrl: 'OPENROUTER_BASE_URL',
  aiProxyInternalUrl: 'AI_PROXY_INTERNAL_URL',
  memoryProxyApiKey: 'MEMORY_PROXY_API_KEY',
  internalSecret: 'MEMORY_INTERNAL_SECRET',
} as const

// ---------------------------------------------------------------------------
// 2. Ephemeral MEMORY_DATA_DIR Lifecycle
// ---------------------------------------------------------------------------

export interface EphemeralDataDir {
  dir: string
  dbPath(namespace: string): string
  socketPath(name?: string): string
  cleanup(): void
}

const trackedEphemeralDirs = new Set<string>()

export function createEphemeralDataDir(prefix = 'cm-e2e-'): EphemeralDataDir {
  const tmpRoot = path.resolve(os.tmpdir())
  const dir = path.resolve(fs.mkdtempSync(path.join(tmpRoot, prefix)))
  fs.chmodSync(dir, 0o700)

  if (!dir.startsWith(tmpRoot + path.sep) && dir !== tmpRoot) {
    throw new Error(`Ephemeral dir escaped tmpdir: ${dir}`)
  }
  if (dir === REAL_USER_MEMORY_DIR || dir.startsWith(REAL_USER_MEMORY_DIR + path.sep)) {
    throw new Error(`Ephemeral dir must never overlap ${REAL_USER_MEMORY_DIR}: ${dir}`)
  }

  trackedEphemeralDirs.add(dir)

  return {
    dir,
    dbPath(namespace: string): string {
      return path.join(dir, `${namespace}.db`)
    },
    socketPath(name = 'mem.sock'): string {
      return path.join(dir, name)
    },
    cleanup(): void {
      trackedEphemeralDirs.delete(dir)
      try {
        fs.rmSync(dir, { recursive: true, force: true })
      } catch {
        // Ignore cleanup errors on already-removed dirs
      }
    },
  }
}

export function cleanupAllEphemeralDirs(): void {
  for (const dir of [...trackedEphemeralDirs]) {
    trackedEphemeralDirs.delete(dir)
    try {
      fs.rmSync(dir, { recursive: true, force: true })
    } catch {
      // Best-effort cleanup
    }
  }
}

// ---------------------------------------------------------------------------
// Internal abortable sleep helper (cleans timers when signal aborts)
// ---------------------------------------------------------------------------

function abortableSleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0) return Promise.resolve()
  if (signal?.aborted) {
    return Promise.reject(new Error('Request aborted'))
  }
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer)
      reject(new Error('Request aborted'))
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

function headersToRecord(headers: Headers): Record<string, string> {
  const out: Record<string, string> = {}
  headers.forEach((value, key) => {
    out[key.toLowerCase()] = value
  })
  return out
}

// ---------------------------------------------------------------------------
// 3. Mock OpenRouter HTTP Server
// ---------------------------------------------------------------------------

export interface CapturedOpenRouterRequest {
  method: string
  pathname: string
  headers: Record<string, string>
  authorization: string | null
  rawBody: string
  body: Record<string, unknown> | null
  timestamp: number
}

export interface OpenRouterMockBehavior {
  dimensions?: number
  zeroNorm?: boolean
  status?: number
  errorBody?: unknown
  malformedJson?: boolean
  latencyMs?: number
  rejectMissingDataCollection?: boolean
  vectorGenerator?: (text: string, index: number, dims: number) => number[]
}

export interface MockOpenRouterServer {
  readonly url: string
  readonly baseUrl: string
  readonly embeddingsUrl: string
  readonly requests: CapturedOpenRouterRequest[]
  setBehavior(behavior: OpenRouterMockBehavior): void
  enqueueBehavior(...behaviors: OpenRouterMockBehavior[]): void
  reset(): void
  stop(): void
}

function defaultVectorGenerator(text: string, index: number, dims: number): number[] {
  let hash = 0x811c9dc5 ^ (index * 0x01000193)
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i)
    hash = Math.imul(hash, 0x01000193)
  }
  const vec = new Array<number>(dims)
  let normSq = 0
  let state = hash >>> 0
  for (let i = 0; i < dims; i += 1) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    const val = (state / 0xffffffff) * 2 - 1
    vec[i] = val
    normSq += val * val
  }
  const norm = Math.sqrt(normSq) || 1
  for (let i = 0; i < dims; i += 1) {
    vec[i] /= norm
  }
  return vec
}

export function startMockOpenRouterServer(
  initial: OpenRouterMockBehavior = {}
): MockOpenRouterServer {
  let currentBehavior: OpenRouterMockBehavior = { ...initial }
  const queuedBehaviors: OpenRouterMockBehavior[] = []
  const requests: CapturedOpenRouterRequest[] = []

  const server = Bun.serve({
    hostname: '127.0.0.1',
    port: 0,
    async fetch(req: Request): Promise<Response> {
      const url = new URL(req.url)
      if (
        req.method !== 'POST' ||
        (url.pathname !== '/api/v1/embeddings' && url.pathname !== '/embeddings')
      ) {
        return Response.json({ error: { message: 'Not found' } }, { status: 404 })
      }

      const rawBody = await req.text()
      let parsed: Record<string, unknown> | null = null
      try {
        const candidate = JSON.parse(rawBody)
        if (candidate && typeof candidate === 'object' && !Array.isArray(candidate)) {
          parsed = candidate as Record<string, unknown>
        }
      } catch {
        parsed = null
      }

      const headers = headersToRecord(req.headers)
      requests.push({
        method: req.method,
        pathname: url.pathname,
        headers,
        authorization: req.headers.get('authorization'),
        rawBody,
        body: parsed,
        timestamp: Date.now(),
      })

      const behavior = queuedBehaviors.length > 0 ? queuedBehaviors.shift()! : currentBehavior

      if (behavior.latencyMs && behavior.latencyMs > 0) {
        try {
          await abortableSleep(behavior.latencyMs, req.signal)
        } catch {
          return new Response(null, { status: 499 })
        }
      }

      const rejectMissing = behavior.rejectMissingDataCollection !== false
      const provider = parsed?.provider as Record<string, unknown> | undefined
      if (rejectMissing && provider?.data_collection !== 'deny') {
        return Response.json(
          { error: { message: 'provider.data_collection must be "deny"' } },
          { status: 400 }
        )
      }

      const status = behavior.status ?? 200
      if (status !== 200) {
        return Response.json(
          behavior.errorBody ?? { error: { message: `Mock OpenRouter error ${status}` } },
          { status }
        )
      }

      if (behavior.malformedJson) {
        return new Response('{malformed-openrouter-json', {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      }

      const rawInput = parsed?.input
      const inputs: string[] = Array.isArray(rawInput)
        ? rawInput.map((item) => String(item))
        : typeof rawInput === 'string'
          ? [rawInput]
          : ['']

      const requestedDims =
        typeof parsed?.dimensions === 'number' && Number.isFinite(parsed.dimensions)
          ? parsed.dimensions
          : DEFAULT_EMBEDDING_DIM
      const dims = behavior.dimensions ?? requestedDims
      const generator = behavior.vectorGenerator ?? defaultVectorGenerator

      const data = inputs.map((text, index) => ({
        object: 'embedding',
        index,
        embedding: behavior.zeroNorm
          ? new Array<number>(dims).fill(0)
          : generator(text, index, dims),
      }))

      const promptTokens = inputs.reduce((acc, text) => acc + Math.max(1, Math.ceil(text.length / 4)), 0)
      return Response.json({
        object: 'list',
        data,
        model: typeof parsed?.model === 'string' ? parsed.model : 'qwen/qwen3-embedding-8b',
        usage: {
          prompt_tokens: promptTokens,
          total_tokens: promptTokens,
        },
      })
    },
  })

  const baseUrlOrigin = `http://127.0.0.1:${server.port}`
  return {
    url: baseUrlOrigin,
    baseUrl: `${baseUrlOrigin}/api/v1`,
    embeddingsUrl: `${baseUrlOrigin}/api/v1/embeddings`,
    requests,
    setBehavior(behavior: OpenRouterMockBehavior): void {
      currentBehavior = { ...behavior }
    },
    enqueueBehavior(...behaviors: OpenRouterMockBehavior[]): void {
      queuedBehaviors.push(...behaviors)
    },
    reset(): void {
      requests.length = 0
      queuedBehaviors.length = 0
      currentBehavior = { ...initial }
    },
    stop(): void {
      server.stop(true)
    },
  }
}

// ---------------------------------------------------------------------------
// 4. Mock Anthropic OAuth Proxy HTTP Server
// ---------------------------------------------------------------------------

export interface CapturedAnthropicRequest {
  method: string
  pathname: string
  headers: Record<string, string>
  internalMemoryHeader: string | null
  internalSecretHeader: string | null
  authorization: string | null
  xApiKey: string | null
  anthropicBeta: string | null
  model: string | null
  system: unknown
  cacheControls: Array<{ location: string; cache_control: unknown }>
  messages: unknown
  tools: unknown
  toolChoice: unknown
  maxTokens: number | null
  stream: boolean
  rawBody: string
  body: Record<string, unknown> | null
  timestamp: number
}

export interface AnthropicMockResponseSpec {
  status?: number
  latencyMs?: number
  toolUse?: { id?: string; name: string; input: unknown }
  text?: string
  stopReason?: string
  usage?: {
    input_tokens?: number
    output_tokens?: number
    cache_creation_input_tokens?: number
    cache_read_input_tokens?: number
  }
  sse?: boolean
  errorBody?: unknown
  handler?: (
    req: CapturedAnthropicRequest
  ) => AnthropicMockResponseSpec | Promise<AnthropicMockResponseSpec>
}

export interface MockAnthropicProxyServer {
  readonly url: string
  readonly messagesUrl: string
  readonly requests: CapturedAnthropicRequest[]
  setResponse(spec: AnthropicMockResponseSpec): void
  enqueueResponse(...specs: AnthropicMockResponseSpec[]): void
  reset(): void
  stop(): void
}

function collectCacheControlsFromBody(
  body: Record<string, unknown> | null
): Array<{ location: string; cache_control: unknown }> {
  if (!body) return []
  const out: Array<{ location: string; cache_control: unknown }> = []

  if (Array.isArray(body.system)) {
    body.system.forEach((block, i) => {
      if (block && typeof block === 'object' && 'cache_control' in block) {
        out.push({
          location: `system[${i}]`,
          cache_control: (block as Record<string, unknown>).cache_control,
        })
      }
    })
  }

  if (Array.isArray(body.tools)) {
    body.tools.forEach((tool, i) => {
      if (tool && typeof tool === 'object' && 'cache_control' in tool) {
        out.push({
          location: `tools[${i}]`,
          cache_control: (tool as Record<string, unknown>).cache_control,
        })
      }
    })
  }

  if (Array.isArray(body.messages)) {
    body.messages.forEach((msg, mIdx) => {
      if (!msg || typeof msg !== 'object') return
      const content = (msg as Record<string, unknown>).content
      if (!Array.isArray(content)) return
      content.forEach((block, bIdx) => {
        if (!block || typeof block !== 'object') return
        const blockObj = block as Record<string, unknown>
        if ('cache_control' in blockObj) {
          out.push({
            location: `messages[${mIdx}].content[${bIdx}]`,
            cache_control: blockObj.cache_control,
          })
        }
        if (blockObj.type === 'tool_result' && Array.isArray(blockObj.content)) {
          blockObj.content.forEach((sub, sIdx) => {
            if (sub && typeof sub === 'object' && 'cache_control' in sub) {
              out.push({
                location: `messages[${mIdx}].content[${bIdx}].content[${sIdx}]`,
                cache_control: (sub as Record<string, unknown>).cache_control,
              })
            }
          })
        }
      })
    })
  }

  return out
}

function encodeAnthropicSse(
  model: string,
  spec: AnthropicMockResponseSpec,
  usage: Required<NonNullable<AnthropicMockResponseSpec['usage']>>
): string {
  const events: Array<{ event: string; data: unknown }> = [
    {
      event: 'message_start',
      data: {
        type: 'message_start',
        message: {
          id: 'msg_mock_e2e_1',
          type: 'message',
          role: 'assistant',
          model,
          content: [],
          stop_reason: null,
          stop_sequence: null,
          usage: {
            input_tokens: usage.input_tokens,
            cache_creation_input_tokens: usage.cache_creation_input_tokens,
            cache_read_input_tokens: usage.cache_read_input_tokens,
            output_tokens: 0,
          },
        },
      },
    },
  ]

  let stopReason = spec.stopReason
  if (spec.toolUse) {
    const toolId = spec.toolUse.id ?? 'toolu_mock_e2e_1'
    events.push(
      {
        event: 'content_block_start',
        data: {
          type: 'content_block_start',
          index: 0,
          content_block: {
            type: 'tool_use',
            id: toolId,
            name: spec.toolUse.name,
            input: {},
          },
        },
      },
      {
        event: 'content_block_delta',
        data: {
          type: 'content_block_delta',
          index: 0,
          delta: {
            type: 'input_json_delta',
            partial_json: JSON.stringify(spec.toolUse.input ?? {}),
          },
        },
      },
      {
        event: 'content_block_stop',
        data: { type: 'content_block_stop', index: 0 },
      }
    )
    stopReason = stopReason ?? 'tool_use'
  } else {
    const text = spec.text ?? 'ok'
    events.push(
      {
        event: 'content_block_start',
        data: {
          type: 'content_block_start',
          index: 0,
          content_block: { type: 'text', text: '' },
        },
      },
      {
        event: 'content_block_delta',
        data: {
          type: 'content_block_delta',
          index: 0,
          delta: { type: 'text_delta', text },
        },
      },
      {
        event: 'content_block_stop',
        data: { type: 'content_block_stop', index: 0 },
      }
    )
    stopReason = stopReason ?? 'end_turn'
  }

  events.push(
    {
      event: 'message_delta',
      data: {
        type: 'message_delta',
        delta: { stop_reason: stopReason, stop_sequence: null },
        usage: { output_tokens: usage.output_tokens },
      },
    },
    {
      event: 'message_stop',
      data: { type: 'message_stop' },
    }
  )

  return events.map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e.data)}\n\n`).join('')
}

export function startMockAnthropicProxyServer(
  initial: AnthropicMockResponseSpec = {}
): MockAnthropicProxyServer {
  let currentSpec: AnthropicMockResponseSpec = { ...initial }
  const queuedSpecs: AnthropicMockResponseSpec[] = []
  const requests: CapturedAnthropicRequest[] = []

  const server = Bun.serve({
    hostname: '127.0.0.1',
    port: 0,
    async fetch(req: Request): Promise<Response> {
      const url = new URL(req.url)
      if (
        req.method !== 'POST' ||
        (url.pathname !== '/v1/messages' && url.pathname !== '/v1/messages/count_tokens')
      ) {
        return Response.json({ type: 'error', error: { type: 'not_found_error', message: 'Not found' } }, { status: 404 })
      }

      const rawBody = await req.text()
      let parsed: Record<string, unknown> | null = null
      try {
        const candidate = JSON.parse(rawBody)
        if (candidate && typeof candidate === 'object' && !Array.isArray(candidate)) {
          parsed = candidate as Record<string, unknown>
        }
      } catch {
        parsed = null
      }

      const captured: CapturedAnthropicRequest = {
        method: req.method,
        pathname: url.pathname,
        headers: headersToRecord(req.headers),
        internalMemoryHeader: req.headers.get('x-ai-proxy-internal-memory'),
        internalSecretHeader: req.headers.get('x-ai-proxy-internal-secret'),
        authorization: req.headers.get('authorization'),
        xApiKey: req.headers.get('x-api-key'),
        anthropicBeta: req.headers.get('anthropic-beta'),
        model: typeof parsed?.model === 'string' ? parsed.model : null,
        system: parsed?.system ?? null,
        cacheControls: collectCacheControlsFromBody(parsed),
        messages: parsed?.messages ?? null,
        tools: parsed?.tools ?? null,
        toolChoice: parsed?.tool_choice ?? null,
        maxTokens: typeof parsed?.max_tokens === 'number' ? parsed.max_tokens : null,
        stream: parsed?.stream === true,
        rawBody,
        body: parsed,
        timestamp: Date.now(),
      }
      requests.push(captured)

      if (url.pathname === '/v1/messages/count_tokens') {
        return Response.json({ input_tokens: Math.max(1, Math.ceil(rawBody.length / 4)) })
      }

      const rawSpec = queuedSpecs.length > 0 ? queuedSpecs.shift()! : currentSpec
      const spec = rawSpec.handler ? await rawSpec.handler(captured) : rawSpec

      if (spec.latencyMs && spec.latencyMs > 0) {
        try {
          await abortableSleep(spec.latencyMs, req.signal)
        } catch {
          return new Response(null, { status: 499 })
        }
      }

      const status = spec.status ?? 200
      if (status !== 200) {
        return Response.json(
          spec.errorBody ?? {
            type: 'error',
            error: { type: 'api_error', message: `Mock Anthropic error ${status}` },
          },
          { status }
        )
      }

      const model = captured.model ?? 'claude-haiku-4-5-20251001'
      const usage: Required<NonNullable<AnthropicMockResponseSpec['usage']>> = {
        input_tokens: spec.usage?.input_tokens ?? 120,
        output_tokens: spec.usage?.output_tokens ?? 24,
        cache_creation_input_tokens: spec.usage?.cache_creation_input_tokens ?? 0,
        cache_read_input_tokens: spec.usage?.cache_read_input_tokens ?? 0,
      }

      if (spec.sse) {
        const sseText = encodeAnthropicSse(model, spec, usage)
        return new Response(sseText, {
          status: 200,
          headers: { 'content-type': 'text/event-stream; charset=utf-8' },
        })
      }

      const content = spec.toolUse
        ? [
            {
              type: 'tool_use',
              id: spec.toolUse.id ?? 'toolu_mock_e2e_1',
              name: spec.toolUse.name,
              input: spec.toolUse.input ?? {},
            },
          ]
        : [{ type: 'text', text: spec.text ?? 'ok' }]

      return Response.json({
        id: 'msg_mock_e2e_1',
        type: 'message',
        role: 'assistant',
        model,
        content,
        stop_reason: spec.stopReason ?? (spec.toolUse ? 'tool_use' : 'end_turn'),
        stop_sequence: null,
        usage,
      })
    },
  })

  const baseUrl = `http://127.0.0.1:${server.port}`
  return {
    url: baseUrl,
    messagesUrl: `${baseUrl}/v1/messages`,
    requests,
    setResponse(spec: AnthropicMockResponseSpec): void {
      currentSpec = { ...spec }
    },
    enqueueResponse(...specs: AnthropicMockResponseSpec[]): void {
      queuedSpecs.push(...specs)
    },
    reset(): void {
      requests.length = 0
      queuedSpecs.length = 0
      currentSpec = { ...initial }
    },
    stop(): void {
      server.stop(true)
    },
  }
}

// ---------------------------------------------------------------------------
// 5. Sidecar Subprocess Spawner
// ---------------------------------------------------------------------------

export interface SidecarSpawnOptions {
  transport: 'unix' | 'tcp'
  dataDir: string
  socketPath?: string
  homeDir?: string
  openRouterBaseUrl?: string
  openRouterApiKey?: string
  aiProxyInternalUrl?: string
  memoryProxyApiKey?: string
  internalSecret?: string
  extraEnv?: Record<string, string>
  startupTimeoutMs?: number
}

export interface RawPrepareOptions {
  namespace: string
  provider: 'anthropic' | 'openai'
  path?: string
  sessionId?: string
  headers?: Record<string, string>
  rawBody: string
  userId?: string | number
  mode?: 'full' | 'replay_only' | 'compaction'
  requestStartMs?: number
  retrievalBudgetMs?: number
  openRouterApiKey?: string
  hasOpenRouterKey?: '0' | '1'
  internalSecret?: string
  extraHeaders?: Record<string, string>
  signal?: AbortSignal
}

export type RawPrepareKind = 'prompt' | 'failure' | 'replay' | 'noop' | 'compaction'

export interface RawPrepareResponse {
  status: number
  ok: boolean
  modified: boolean
  body?: string
  injectedCount: number
  injectedIds: string[]
  kind: RawPrepareKind
  compacted?: boolean
  snapshotId?: string
  raw: string
  headers: Headers
}

export interface SidecarHandle {
  readonly transport: 'unix' | 'tcp'
  readonly socketPath?: string
  readonly port?: number
  readonly baseUrl: string
  readonly pid: number
  readonly internalSecret?: string
  request(reqPath: string, init?: RequestInit): Promise<Response>
  requestJson<T = unknown>(reqPath: string, init?: RequestInit): Promise<{ status: number; data: T; raw: string }>
  prepareRaw(opts: RawPrepareOptions): Promise<RawPrepareResponse>
  health(): Promise<{ status: number; body: Record<string, unknown> }>
  getLogs(): { stdout: string; stderr: string }
  waitForExit(timeoutMs?: number): Promise<number>
  stop(): Promise<void>
}

export function buildSidecarEnv(
  opts: SidecarSpawnOptions,
  resolved: { port?: number; socketPath?: string } = {}
): Record<string, string> {
  const env: Record<string, string> = {}
  for (const key of ['PATH', 'TMPDIR', 'LANG', 'LC_ALL', 'TZ', 'USER', 'LOGNAME']) {
    const val = process.env[key]
    if (val !== undefined) env[key] = val
  }

  env.HOME = opts.homeDir ?? opts.dataDir
  env[SIDECAR_ENV_KEYS.dataDir] = opts.dataDir

  if (opts.transport === 'unix') {
    if (resolved.socketPath) env[SIDECAR_ENV_KEYS.socketPath] = resolved.socketPath
  } else {
    env[SIDECAR_ENV_KEYS.host] = '127.0.0.1'
    if (resolved.port !== undefined) env[SIDECAR_ENV_KEYS.port] = String(resolved.port)
  }

  if (opts.openRouterApiKey !== undefined) {
    env[SIDECAR_ENV_KEYS.openRouterApiKey] = opts.openRouterApiKey
  }
  if (opts.openRouterBaseUrl !== undefined) {
    env[SIDECAR_ENV_KEYS.openRouterBaseUrl] = opts.openRouterBaseUrl
  }
  if (opts.aiProxyInternalUrl !== undefined) {
    env[SIDECAR_ENV_KEYS.aiProxyInternalUrl] = opts.aiProxyInternalUrl
  }
  if (opts.memoryProxyApiKey !== undefined) {
    env[SIDECAR_ENV_KEYS.memoryProxyApiKey] = opts.memoryProxyApiKey
  }
  const effectiveSecret =
    opts.internalSecret === undefined
      ? DEFAULT_E2E_INTERNAL_SECRET
      : opts.internalSecret.length > 0
        ? opts.internalSecret
        : undefined
  if (effectiveSecret !== undefined) {
    env[SIDECAR_ENV_KEYS.internalSecret] = effectiveSecret
  }
  if (opts.extraEnv) {
    Object.assign(env, opts.extraEnv)
  }
  return env
}

async function allocateFreeTcpPort(): Promise<number> {
  return new Promise<number>((resolve, reject) => {
    const srv = net.createServer()
    srv.unref()
    srv.on('error', reject)
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address()
      const port = typeof addr === 'object' && addr ? addr.port : 0
      srv.close((err) => {
        if (err) reject(err)
        else resolve(port)
      })
    })
  })
}

async function drainStream(
  stream: ReadableStream<Uint8Array> | null,
  onChunk: (text: string) => void
): Promise<void> {
  if (!stream) return
  const decoder = new TextDecoder()
  const reader = stream.getReader()
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      if (value) onChunk(decoder.decode(value, { stream: true }))
    }
    const tail = decoder.decode()
    if (tail) onChunk(tail)
  } catch {
    // Stream closed on termination
  } finally {
    reader.releaseLock()
  }
}

export async function spawnSidecar(opts: SidecarSpawnOptions): Promise<SidecarHandle> {
  if (!fs.existsSync(SIDECAR_ENTRYPOINT)) {
    throw new Error(`Sidecar entrypoint not found: ${SIDECAR_ENTRYPOINT}`)
  }

  let port: number | undefined
  let socketPath: string | undefined
  if (opts.transport === 'unix') {
    socketPath = opts.socketPath ?? path.join(opts.dataDir, 'mem.sock')
  } else {
    port = await allocateFreeTcpPort()
  }

  const env = buildSidecarEnv(opts, { port, socketPath })
  const proc = Bun.spawn(['bun', 'run', SIDECAR_ENTRYPOINT], {
    cwd: REPO_ROOT,
    env,
    stdout: 'pipe',
    stderr: 'pipe',
  })

  let stdoutBuf = ''
  let stderrBuf = ''
  const stdoutDone = drainStream(proc.stdout, (chunk) => {
    stdoutBuf += chunk
  })
  const stderrDone = drainStream(proc.stderr, (chunk) => {
    stderrBuf += chunk
  })

  const autoAttachDefaultSecret = opts.internalSecret === undefined
  const effectiveSecret = autoAttachDefaultSecret
    ? DEFAULT_E2E_INTERNAL_SECRET
    : opts.internalSecret || undefined

  const baseUrl =
    opts.transport === 'unix' ? 'http://localhost' : `http://127.0.0.1:${port}`

  const doFetch = (reqPath: string, init?: RequestInit): Promise<Response> => {
    const normalizedPath = reqPath.startsWith('/') ? reqPath : `/${reqPath}`
    const targetUrl = `${baseUrl}${normalizedPath}`
    let mergedInit = init
    if (autoAttachDefaultSecret && normalizedPath.startsWith('/v1/memory/')) {
      const mergedHeaders = new Headers(init?.headers)
      if (!mergedHeaders.has('x-memory-internal-secret')) {
        mergedHeaders.set('x-memory-internal-secret', DEFAULT_E2E_INTERNAL_SECRET)
      }
      mergedInit = { ...(init ?? {}), headers: mergedHeaders }
    }
    if (opts.transport === 'unix') {
      return Bun.fetch(targetUrl, { ...mergedInit, unix: socketPath })
    }
    return Bun.fetch(targetUrl, mergedInit)
  }

  let stopped = false
  const stop = async (): Promise<void> => {
    if (stopped) return
    stopped = true
    if (proc.exitCode === null) {
      try {
        proc.kill('SIGTERM')
      } catch {
        // Ignore already exited
      }
      let timer: ReturnType<typeof setTimeout> | undefined
      const exitCode = await Promise.race([
        proc.exited,
        new Promise<null>((resolve) => {
          timer = setTimeout(() => resolve(null), 2000)
        }),
      ])
      if (timer !== undefined) clearTimeout(timer)
      if (exitCode === null && proc.exitCode === null) {
        try {
          proc.kill('SIGKILL')
        } catch {
          // Ignore already exited
        }
        await proc.exited
      }
    }
    await Promise.allSettled([stdoutDone, stderrDone])
  }

  const timeoutMs = opts.startupTimeoutMs ?? 5000
  const deadline = Date.now() + timeoutMs
  let ready = false
  let lastError: unknown = null

  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      await Promise.allSettled([stdoutDone, stderrDone])
      throw new Error(
        `Sidecar exited early with code ${proc.exitCode} before becoming healthy.\nstdout:\n${stdoutBuf}\nstderr:\n${stderrBuf}`
      )
    }

    const probeController = new AbortController()
    const probeTimer = setTimeout(() => probeController.abort(), 250)
    try {
      const res = await doFetch('/health', { signal: probeController.signal })
      if (res.status === 200) {
        const body = (await res.json()) as Record<string, unknown>
        if (body?.ok === true) {
          ready = true
          break
        }
      }
      lastError = new Error(`Unexpected /health status ${res.status}`)
    } catch (err) {
      lastError = err
    } finally {
      clearTimeout(probeTimer)
    }

    await Bun.sleep(25)
  }

  if (!ready) {
    await stop()
    throw new Error(
      `Sidecar failed to become healthy within ${timeoutMs}ms (lastError=${String(lastError)}).\nstdout:\n${stdoutBuf}\nstderr:\n${stderrBuf}`
    )
  }

  return {
    transport: opts.transport,
    socketPath,
    port,
    baseUrl,
    pid: proc.pid,
    internalSecret: effectiveSecret,
    request: doFetch,
    async requestJson<T = unknown>(
      reqPath: string,
      init?: RequestInit
    ): Promise<{ status: number; data: T; raw: string }> {
      const res = await doFetch(reqPath, init)
      const raw = await res.text()
      const data = JSON.parse(raw) as T
      return { status: res.status, data, raw }
    },
    async prepareRaw(prepOpts: RawPrepareOptions): Promise<RawPrepareResponse> {
      const reqHeaders: Record<string, string> = {
        'content-type': 'application/json',
        'x-memory-wire-format': 'raw',
        'x-memory-namespace': prepOpts.namespace,
        'x-memory-provider': prepOpts.provider,
        'x-memory-path':
          prepOpts.path
          ?? (prepOpts.provider === 'anthropic' ? '/v1/messages' : '/codex/responses'),
        ...(prepOpts.extraHeaders ?? {}),
      }
      if (prepOpts.userId !== undefined) {
        reqHeaders['x-memory-user-id'] = String(prepOpts.userId)
      }
      if (prepOpts.sessionId !== undefined) {
        reqHeaders['x-memory-session-id'] = prepOpts.sessionId
      }
      if (prepOpts.headers !== undefined) {
        reqHeaders['x-memory-headers'] = JSON.stringify(prepOpts.headers)
      }
      if (prepOpts.mode !== undefined) {
        reqHeaders['x-memory-mode'] = prepOpts.mode
      }
      if (prepOpts.requestStartMs !== undefined) {
        reqHeaders['x-memory-request-start-ms'] = String(prepOpts.requestStartMs)
      }
      if (prepOpts.retrievalBudgetMs !== undefined) {
        reqHeaders['x-memory-retrieval-budget-ms'] = String(prepOpts.retrievalBudgetMs)
      }
      if (prepOpts.hasOpenRouterKey !== undefined) {
        reqHeaders['x-memory-has-openrouter-key'] = prepOpts.hasOpenRouterKey
      }
      if (prepOpts.openRouterApiKey !== undefined) {
        reqHeaders['x-memory-openrouter-key'] = prepOpts.openRouterApiKey
      }
      if (prepOpts.internalSecret !== undefined) {
        reqHeaders['x-memory-internal-secret'] = prepOpts.internalSecret
      }

      const res = await doFetch('/v1/memory/prepare', {
        method: 'POST',
        headers: reqHeaders,
        body: prepOpts.rawBody,
        ...(prepOpts.signal ? { signal: prepOpts.signal } : {}),
      })
      const raw = res.status === 204 ? '' : await res.text()
      const modified = res.headers.get('x-memory-modified') === '1'
      const idsHeader = res.headers.get('x-memory-injected-ids')
      let injectedIds: string[] = []
      if (idsHeader) {
        try {
          const parsed = JSON.parse(idsHeader)
          if (Array.isArray(parsed)) injectedIds = parsed as string[]
        } catch {
          injectedIds = []
        }
      }
      const snapshotId = res.headers.get('x-memory-snapshot-id') ?? undefined
      return {
        status: res.status,
        ok: res.ok,
        modified,
        ...(modified ? { body: raw } : {}),
        injectedCount: Number(res.headers.get('x-memory-injected-count') ?? '0'),
        injectedIds,
        kind: (res.headers.get('x-memory-kind') ?? 'noop') as RawPrepareKind,
        ...(snapshotId ? { snapshotId } : {}),
        raw,
        headers: res.headers,
      }
    },
    async health(): Promise<{ status: number; body: Record<string, unknown> }> {
      const res = await doFetch('/health')
      const body = (await res.json()) as Record<string, unknown>
      return { status: res.status, body }
    },
    getLogs(): { stdout: string; stderr: string } {
      return { stdout: stdoutBuf, stderr: stderrBuf }
    },
    async waitForExit(waitTimeoutMs = 3000): Promise<number> {
      let timer: ReturnType<typeof setTimeout> | undefined
      try {
        const code = await Promise.race([
          proc.exited,
          new Promise<never>((_, reject) => {
            timer = setTimeout(
              () => reject(new Error(`Sidecar did not exit within ${waitTimeoutMs}ms`)),
              waitTimeoutMs
            )
          }),
        ])
        return code
      } finally {
        if (timer !== undefined) clearTimeout(timer)
      }
    },
    stop,
  }
}

// ---------------------------------------------------------------------------
// 6. Read-Only bun:sqlite DB Inspection Helpers
// ---------------------------------------------------------------------------

export function openMemoryDbReadOnly(dbPath: string): Database {
  return new Database(dbPath, { readonly: true })
}

export function inspectDbFilePermissions(dbPath: string): {
  exists: boolean
  mode: number
  modeOctal: string
  is0600: boolean
} {
  if (!fs.existsSync(dbPath)) {
    return { exists: false, mode: 0, modeOctal: '0000', is0600: false }
  }
  const stat = fs.statSync(dbPath)
  const mode = stat.mode & 0o777
  return {
    exists: true,
    mode,
    modeOctal: `0${mode.toString(8).padStart(3, '0')}`,
    is0600: mode === 0o600,
  }
}

export function inspectSqliteStructure(dbPath: string): {
  journalMode: string
  tables: string[]
  ftsTables: string[]
  triggers: string[]
  indexes: string[]
} {
  const db = openMemoryDbReadOnly(dbPath)
  try {
    const jmRow = db.query<{ journal_mode: string }>('PRAGMA journal_mode').get()
    const rows = db
      .query<{ type: string; name: string; sql: string | null }>(
        `SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY name`
      )
      .all()

    const tables: string[] = []
    const ftsTables: string[] = []
    const triggers: string[] = []
    const indexes: string[] = []

    for (const row of rows) {
      if (row.type === 'table') {
        tables.push(row.name)
        if (row.sql && /USING\s+fts5\b/i.test(row.sql)) {
          ftsTables.push(row.name)
        }
      } else if (row.type === 'trigger') {
        triggers.push(row.name)
      } else if (row.type === 'index') {
        indexes.push(row.name)
      }
    }

    return {
      journalMode: (jmRow?.journal_mode ?? '').toLowerCase(),
      tables,
      ftsTables,
      triggers,
      indexes,
    }
  } finally {
    db.close()
  }
}

export function inspectFts5Table(
  dbPath: string,
  tableName = 'memories_fts'
): { exists: boolean; triggers: string[]; rowCount: number } {
  const db = openMemoryDbReadOnly(dbPath)
  try {
    const ftsRow = db
      .query<{ name: string; sql: string | null }>(
        `SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name = ?`
      )
      .get(tableName)

    const exists = Boolean(ftsRow && ftsRow.sql && /USING\s+fts5\b/i.test(ftsRow.sql))
    const triggerRows = db
      .query<{ name: string; sql: string | null }>(
        `SELECT name, sql FROM sqlite_master WHERE type = 'trigger'`
      )
      .all()

    const triggers = triggerRows
      .filter((t) => t.sql && t.sql.includes(tableName))
      .map((t) => t.name)

    let rowCount = 0
    if (exists) {
      const escaped = tableName.replace(/"/g, '""')
      const countRow = db.query<{ c: number }>(`SELECT COUNT(*) AS c FROM "${escaped}"`).get()
      rowCount = countRow?.c ?? 0
    }

    return { exists, triggers, rowCount }
  } finally {
    db.close()
  }
}

export function inspectEmbeddingBlob(
  blob: Uint8Array | Buffer | ArrayBuffer,
  expectedDim = DEFAULT_EMBEDDING_DIM
): {
  byteLength: number
  dim: number
  finite: boolean
  norm: number
  isUnitNormalized: boolean
  values: Float32Array
} {
  const bytes =
    blob instanceof ArrayBuffer
      ? new Uint8Array(blob)
      : new Uint8Array(blob.buffer, blob.byteOffset, blob.byteLength)

  const copy = new Uint8Array(bytes.byteLength)
  copy.set(bytes)
  const values = new Float32Array(copy.buffer)

  let normSq = 0
  let finite = values.length > 0
  for (let i = 0; i < values.length; i += 1) {
    const v = values[i]
    if (!Number.isFinite(v)) {
      finite = false
      break
    }
    normSq += v * v
  }

  const norm = finite ? Math.sqrt(normSq) : Number.NaN
  return {
    byteLength: bytes.byteLength,
    dim: values.length,
    finite,
    norm,
    isUnitNormalized:
      values.length === expectedDim && finite && Math.abs(norm - 1) < 1e-3,
    values,
  }
}

// ---------------------------------------------------------------------------
// 7. Pure Payload Builders & Cache Fingerprinting
// ---------------------------------------------------------------------------

export function computeAnthropicPrefixHash(bodyObj: Record<string, unknown>): string {
  const toolsJson = JSON.stringify(bodyObj.tools ?? null)
  const systemJson = JSON.stringify(bodyObj.system ?? null)
  return crypto
    .createHash('sha256')
    .update(`${toolsJson}\u0000${systemJson}`)
    .digest('hex')
    .slice(0, 16)
}

export function countCacheBreakpoints(rawBody: string): number {
  const matches = rawBody.match(/"cache_control"/g)
  return matches ? matches.length : 0
}

export interface AnthropicMessagesPayloadOptions {
  sessionId?: string
  cwd?: string
  prompt?: string
  messages?: Array<Record<string, unknown>>
  model?: string
  extraHeaders?: Record<string, string>
}

export function buildAnthropicMessagesPayload(
  opts: AnthropicMessagesPayloadOptions = {}
): {
  headers: Record<string, string>
  body: Record<string, unknown>
  rawBody: string
  sessionId: string
  prefixHash: string
  cacheBreakpoints: number
} {
  const sessionId = opts.sessionId ?? `sess-cc-${crypto.randomUUID()}`
  const cwd = opts.cwd ?? '/home/dev/workspace/sample-project'
  const prompt = opts.prompt ?? 'How do we run the targeted vitest suite for retrieval?'

  const messages = opts.messages ?? [
    {
      role: 'user',
      content: [{ type: 'text', text: prompt }],
    },
  ]

  const body: Record<string, unknown> = {
    model: opts.model ?? 'claude-sonnet-4-5-20250929',
    max_tokens: 4096,
    stream: true,
    metadata: {
      user_id: JSON.stringify({
        device_id: 'dev_e2e_1',
        account_uuid: 'acct_e2e_1',
        session_id: sessionId,
      }),
    },
    tools: [
      {
        name: 'Bash',
        description: 'Execute a shell command',
        input_schema: {
          type: 'object',
          properties: {
            command: { type: 'string' },
          },
          required: ['command'],
        },
        cache_control: { type: 'ephemeral', ttl: '1h' },
      },
    ],
    system: [
      {
        type: 'text',
        text: 'You are Claude Code, Anthropic official CLI.',
      },
      {
        type: 'text',
        text: `<env>\nPrimary working directory: ${cwd}\nPlatform: linux\n</env>`,
        cache_control: { type: 'ephemeral', ttl: '1h' },
      },
    ],
    messages,
  }

  const rawBody = JSON.stringify(body)
  const headers: Record<string, string> = {
    'content-type': 'application/json',
    'x-app': 'cli',
    'user-agent': 'claude-cli/2.1.316 (external, cli)',
    'x-claude-code-session-id': sessionId,
    'x-claude-code-request-class': 'main',
    ...opts.extraHeaders,
  }

  return {
    headers,
    body,
    rawBody,
    sessionId,
    prefixHash: computeAnthropicPrefixHash(body),
    cacheBreakpoints: countCacheBreakpoints(rawBody),
  }
}

export function buildAnthropicFailedBashTurn(opts: {
  toolUseId?: string
  command?: string
  errorOutput?: string
} = {}): Array<Record<string, unknown>> {
  const toolUseId = opts.toolUseId ?? 'toolu_bash_e2e_1'
  const command = opts.command ?? 'bun test packages/core'
  const errorOutput =
    opts.errorOutput ?? 'Exit code 1\nerror: Cannot find module "@claude-memory/core"'

  return [
    {
      role: 'assistant',
      content: [
        {
          type: 'tool_use',
          id: toolUseId,
          name: 'Bash',
          input: { command },
        },
      ],
    },
    {
      role: 'user',
      content: [
        {
          type: 'tool_result',
          tool_use_id: toolUseId,
          is_error: true,
          content: errorOutput,
        },
      ],
    },
  ]
}

export interface CodexResponsesPayloadOptions {
  sessionId?: string
  cwd?: string
  prompt?: string
  input?: Array<Record<string, unknown>>
  previousResponseId?: string
  store?: boolean
  requestKind?: string
  agentName?: string
  extraHeaders?: Record<string, string>
}

export function buildCodexResponsesPayload(
  opts: CodexResponsesPayloadOptions = {}
): {
  headers: Record<string, string>
  body: Record<string, unknown>
  rawBody: string
  sessionId: string
} {
  const sessionId = opts.sessionId ?? `sess-cx-${crypto.randomUUID()}`
  const cwd = opts.cwd ?? '/home/dev/workspace/sample-project'
  const prompt = opts.prompt ?? 'Inspect the SQLite schema migration strategy.'

  const input = opts.input ?? [
    {
      type: 'message',
      role: 'user',
      content: [
        {
          type: 'input_text',
          text: `<environment_context>\n  <cwd>${cwd}</cwd>\n</environment_context>`,
        },
      ],
    },
    {
      type: 'message',
      role: 'user',
      content: [{ type: 'input_text', text: prompt }],
    },
  ]

  const body: Record<string, unknown> = {
    model: 'gpt-5.3-codex',
    stream: true,
    store: opts.store ?? false,
    prompt_cache_key: sessionId,
    text: { format: { type: 'text' } },
    input,
    ...(opts.previousResponseId ? { previous_response_id: opts.previousResponseId } : {}),
  }

  const rawBody = JSON.stringify(body)
  const headers: Record<string, string> = {
    'content-type': 'application/json',
    'session-id': sessionId,
    'x-codex-turn-metadata': JSON.stringify({
      request_kind: opts.requestKind ?? 'turn',
      agent_name: opts.agentName ?? '/root',
    }),
    ...opts.extraHeaders,
  }

  return {
    headers,
    body,
    rawBody,
    sessionId,
  }
}

export function buildCodexCompactPayload(opts: {
  sessionId?: string
  input?: Array<Record<string, unknown>>
} = {}): {
  headers: Record<string, string>
  body: Record<string, unknown>
  rawBody: string
} {
  const sessionId = opts.sessionId ?? `sess-cx-${crypto.randomUUID()}`
  const body: Record<string, unknown> = {
    model: 'gpt-5.3-codex',
    prompt_cache_key: sessionId,
    input: opts.input ?? [
      {
        type: 'message',
        role: 'user',
        content: [{ type: 'input_text', text: 'Earlier turn content to compact.' }],
      },
    ],
  }
  return {
    headers: {
      'content-type': 'application/json',
      'session-id': sessionId,
      'x-codex-turn-metadata': JSON.stringify({
        request_kind: 'compact',
        agent_name: '/root',
      }),
    },
    body,
    rawBody: JSON.stringify(body),
  }
}

// ---------------------------------------------------------------------------
// 8. Dynamic Core Package Loader & Source Scanner Helpers
// ---------------------------------------------------------------------------

export interface CorePackageSurface {
  DEFAULT_LOCAL_EMBEDDING_DIM?: number
  DEFAULT_SERVER_EMBEDDING_DIM?: number
  truncateAndNormalizeMrl: (vec: ArrayLike<number>, targetDim: number) => Float32Array
  isTrivialPrompt: (prompt: string) => boolean
  buildContext: (
    records: unknown[],
    config?: { injection: { maxTokens: number; maxRecords: number } },
    options?: {
      mmrExclusions?: unknown[]
      nowMs?: number
      formatProjectLabel?: (project: string) => string
      preamble?: string
      diagnostic?: false | undefined
    }
  ) => { context: string; records: unknown[] }
  extractFailureSignature: (payload: Record<string, unknown>) => {
    command: string
    errorText: string
    query: string
  } | null
  cosineSimilarity: (a: ArrayLike<number>, b: ArrayLike<number>) => number
  EXTRACTION_SYSTEM_PROMPT?: string
  buildExtractionSystemPrompt?: (opts?: {
    rememberMarker?: string
    includeStaticDocsGuidance?: boolean
    includeWriteHintsGuidance?: boolean
  }) => string
  [key: string]: unknown
}

export async function loadCorePackage(): Promise<CorePackageSurface> {
  const pkgJsonPath = path.join(CORE_PACKAGE_DIR, 'package.json')
  if (!fs.existsSync(pkgJsonPath)) {
    throw new Error(`@claude-memory/core package.json not found at ${pkgJsonPath}`)
  }
  const pkgJson = JSON.parse(fs.readFileSync(pkgJsonPath, 'utf8')) as {
    exports?: Record<string, { bun?: string; import?: string; default?: string }>
  }
  const relEntry =
    pkgJson.exports?.['.']?.bun ??
    pkgJson.exports?.['.']?.import ??
    pkgJson.exports?.['.']?.default ??
    './src/index.ts'
  const entryPath = path.resolve(CORE_PACKAGE_DIR, relEntry)
  if (!fs.existsSync(entryPath)) {
    throw new Error(`@claude-memory/core entrypoint not found at ${entryPath}`)
  }
  const mod = (await import(pathToFileURL(entryPath).href)) as CorePackageSurface
  return mod
}

export function collectTsSourceFiles(dir: string): string[] {
  if (!fs.existsSync(dir)) {
    throw new Error(`Source directory does not exist: ${dir}`)
  }
  const results: string[] = []
  const walk = (current: string) => {
    const entries = fs.readdirSync(current, { withFileTypes: true })
    for (const entry of entries) {
      if (entry.name === 'node_modules' || entry.name === 'dist') continue
      const fullPath = path.join(current, entry.name)
      if (entry.isDirectory()) {
        walk(fullPath)
      } else if (
        entry.isFile() &&
        entry.name.endsWith('.ts') &&
        !entry.name.endsWith('.test.ts') &&
        !entry.name.endsWith('.spec.ts') &&
        !entry.name.endsWith('.d.ts')
      ) {
        results.push(fullPath)
      }
    }
  }
  walk(dir)
  results.sort()
  return results
}

export function stripComments(source: string): string {
  let out = ''
  let i = 0
  const len = source.length
  let state: 'code' | 'line_comment' | 'block_comment' | 'single' | 'double' | 'template' = 'code'

  while (i < len) {
    const ch = source[i]
    const next = i + 1 < len ? source[i + 1] : ''

    if (state === 'line_comment') {
      if (ch === '\n') {
        state = 'code'
        out += ch
      }
      i += 1
      continue
    }

    if (state === 'block_comment') {
      if (ch === '*' && next === '/') {
        state = 'code'
        out += ' '
        i += 2
      } else {
        if (ch === '\n') out += '\n'
        i += 1
      }
      continue
    }

    if (state === 'single' || state === 'double' || state === 'template') {
      out += ch
      if (ch === '\\' && i + 1 < len) {
        out += next
        i += 2
        continue
      }
      if (
        (state === 'single' && ch === "'") ||
        (state === 'double' && ch === '"') ||
        (state === 'template' && ch === '`')
      ) {
        state = 'code'
      }
      i += 1
      continue
    }

    if (ch === '/' && next === '/') {
      state = 'line_comment'
      i += 2
      continue
    }
    if (ch === '/' && next === '*') {
      state = 'block_comment'
      i += 2
      continue
    }
    if (ch === "'") {
      state = 'single'
    } else if (ch === '"') {
      state = 'double'
    } else if (ch === '`') {
      state = 'template'
    }
    out += ch
    i += 1
  }

  return out
}
