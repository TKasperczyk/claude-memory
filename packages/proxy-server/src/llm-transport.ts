import {
  applyToolUseDelta,
  buildCacheControl,
  emptyTokenUsage,
  extractResponseText,
  extractTokenUsage,
  finalizeToolUses,
  isPlainObject,
  isToolUseBlock,
  mutateToolUseNames,
  transformOutboundOAuthToolsBody,
  transformSseEventToolNames,
  type EphemeralCacheControl,
  type LlmCompletionRequest,
  type LlmCompletionResponse,
  type LlmSystemBlock,
  type LlmTransport,
  type PromptCacheTtl,
  type TokenUsage,
  type ToolUseAccumulator
} from '@claude-memory/core'

export const CLAUDE_CODE_SYSTEM_PROMPT = "You are Claude Code, Anthropic's official CLI for Claude."
export const DEFAULT_LLM_TIMEOUT_MS = 120_000
export const DEFAULT_PROXY_CACHE_TTL_OVERRIDE: PromptCacheTtl = '1h'
export const ANTHROPIC_VERSION = '2023-06-01'
export const ANTHROPIC_USER_AGENT = 'claude-cli/2.1.330 (external, cli)'
export const BASE_OAUTH_BETAS = 'oauth-2025-04-20,claude-code-20250219,interleaved-thinking-2025-05-14'
export const EXTENDED_CACHE_TTL_BETA = 'extended-cache-ttl-2025-04-11'
const MAX_ERROR_DETAIL_CHARS = 8192

export type LlmFetchLike = (input: string | URL | Request, init?: RequestInit) => Promise<Response>

export interface ProxyOAuthLlmTransportConfig {
  internalUrl: string
  proxyApiKey: string
  internalSecret?: string
  /**
   * Prompt cache TTL policy applied to all cached system blocks.
   * Defaults to `'1h'` for server-side internal calls; pass `'5m'` to force 5-minute TTL
   * or `''` / `null` to preserve each request block's requested TTL.
   */
  cacheTtlOverride?: PromptCacheTtl | string | null
  timeoutMs?: number
  fetchFn?: LlmFetchLike
}

interface WireSystemBlock {
  type: 'text'
  text: string
  cache_control?: EphemeralCacheControl
}

export const PROXY_SERVING_TOKEN_HEADER = 'x-proxy-serving-token'
const MAX_SERVING_TOKEN_CHARS = 128

interface AnthropicHttpError extends Error {
  status?: number
  error?: { type?: string; message?: string }
  servingToken?: string
}

function readServingTokenHeader(res: Response): string | undefined {
  const raw = res.headers.get(PROXY_SERVING_TOKEN_HEADER)?.trim()
  return raw ? raw.slice(0, MAX_SERVING_TOKEN_CHARS) : undefined
}

interface OAuthToolTransformState {
  renamedTools: ReadonlyMap<string, string>
  trackedRequestTools: boolean
}

function redactSecrets(message: string, secrets: Array<string | undefined>): string {
  let out = message
  for (const secret of secrets) {
    if (!secret) continue
    out = out.split(secret).join('[REDACTED]')
  }
  return out
}

function makeAbortError(signal: AbortSignal): Error {
  const reason = signal.reason
  if (reason instanceof Error) return reason
  if (typeof reason === 'string' && reason.length > 0) return new Error(reason)
  return new Error('Aborted')
}

async function raceWithSignal<T>(
  promise: Promise<T>,
  signal: AbortSignal,
  onAbort?: () => void
): Promise<T> {
  if (signal.aborted) {
    void promise.catch(() => {})
    try {
      onAbort?.()
    } catch {
      // ignore cancel/cleanup errors
    }
    throw makeAbortError(signal)
  }

  return await new Promise<T>((resolve, reject) => {
    let settled = false
    const onAbortEvent = (): void => {
      if (settled) return
      settled = true
      signal.removeEventListener('abort', onAbortEvent)
      try {
        onAbort?.()
      } catch {
        // ignore cancel/cleanup errors
      }
      reject(makeAbortError(signal))
    }

    signal.addEventListener('abort', onAbortEvent, { once: true })

    promise.then(
      value => {
        if (settled) return
        settled = true
        signal.removeEventListener('abort', onAbortEvent)
        resolve(value)
      },
      err => {
        if (settled) return
        settled = true
        signal.removeEventListener('abort', onAbortEvent)
        reject(err)
      }
    )
  })
}

function normalizeSystemBlocks(
  system: string | LlmSystemBlock[],
  cacheTtlOverride?: string
): WireSystemBlock[] {
  const blocks: WireSystemBlock[] = []

  if (typeof system === 'string') {
    if (system.length > 0) {
      blocks.push({ type: 'text', text: system })
    }
  } else if (Array.isArray(system)) {
    for (const block of system) {
      if (!block || typeof block.text !== 'string') continue
      blocks.push({
        type: 'text',
        text: block.text,
        ...(block.cacheControl
          ? {
              cache_control: buildCacheControl(
                block.cacheControl.ttl ?? '5m',
                cacheTtlOverride
              )
            }
          : {})
      })
    }
  }

  if (blocks.length === 0 || blocks[0]?.text !== CLAUDE_CODE_SYSTEM_PROMPT) {
    blocks.unshift({ type: 'text', text: CLAUDE_CODE_SYSTEM_PROMPT })
  }

  return blocks
}

function mergeSseTokenUsage(current: TokenUsage, rawUsage: unknown): TokenUsage {
  if (!isPlainObject(rawUsage)) return current
  const extracted = extractTokenUsage({
    usage: rawUsage as {
      input_tokens?: number | null
      output_tokens?: number | null
      cache_creation_input_tokens?: number | null
      cache_read_input_tokens?: number | null
    }
  })

  return {
    inputTokens: rawUsage.input_tokens != null ? extracted.inputTokens : current.inputTokens,
    outputTokens: rawUsage.output_tokens != null ? extracted.outputTokens : current.outputTokens,
    cacheCreationInputTokens:
      rawUsage.cache_creation_input_tokens != null
        ? extracted.cacheCreationInputTokens
        : current.cacheCreationInputTokens,
    cacheReadInputTokens:
      rawUsage.cache_read_input_tokens != null
        ? extracted.cacheReadInputTokens
        : current.cacheReadInputTokens
  }
}

async function readSseResponse(
  res: Response,
  secrets: Array<string | undefined>,
  signal: AbortSignal,
  toolState: OAuthToolTransformState
): Promise<LlmCompletionResponse> {
  const toolInputs = new Map<number, ToolUseAccumulator>()
  const textParts: string[] = []
  let usage = emptyTokenUsage()
  let stopReason: string | undefined

  const processFrame = (frame: string): void => {
    const trimmedFrame = frame.trim()
    if (!trimmedFrame) return

    const normalizedFrame = trimmedFrame.replace(/\r\n/g, '\n')
    const transformedFrame = normalizedFrame.includes('tool_use')
      ? transformSseEventToolNames(
          normalizedFrame,
          toolState.renamedTools,
          toolState.trackedRequestTools
        )
      : normalizedFrame

    let eventType: string | undefined
    const dataLines: string[] = []
    for (const rawLine of transformedFrame.split('\n')) {
      if (rawLine.startsWith(':')) continue
      if (rawLine.startsWith('event:')) {
        eventType = rawLine.slice('event:'.length).trim()
      } else if (rawLine.startsWith('data:')) {
        dataLines.push(rawLine.slice('data:'.length).trimStart())
      }
    }

    if (dataLines.length === 0) return
    const dataStr = dataLines.join('\n').trim()
    if (!dataStr || dataStr === '[DONE]') return

    let ev: unknown
    try {
      ev = JSON.parse(dataStr)
    } catch {
      return
    }
    if (!isPlainObject(ev)) return

    const evType = typeof ev.type === 'string' ? ev.type : eventType
    if (evType === 'error' || isPlainObject(ev.error)) {
      const errObj = isPlainObject(ev.error) ? ev.error : ev
      const errMsg = typeof errObj.message === 'string' ? errObj.message : dataStr
      const err: AnthropicHttpError = new Error(
        `Anthropic proxy stream error: ${redactSecrets(errMsg, secrets).slice(0, MAX_ERROR_DETAIL_CHARS)}`
      )
      if (isPlainObject(ev.error)) {
        err.error = {
          ...(typeof errObj.type === 'string' ? { type: errObj.type } : {}),
          message: redactSecrets(errMsg, secrets)
        }
      }
      throw err
    }

    if (evType === 'message_start' && isPlainObject(ev.message)) {
      usage = mergeSseTokenUsage(usage, ev.message.usage)
      if (typeof ev.message.stop_reason === 'string') {
        stopReason = ev.message.stop_reason
      }
      return
    }

    if (evType === 'content_block_start') {
      applyToolUseDelta(toolInputs, ev as Parameters<typeof applyToolUseDelta>[1])
      if (
        isPlainObject(ev.content_block)
        && ev.content_block.type === 'text'
        && typeof ev.content_block.text === 'string'
        && ev.content_block.text.length > 0
      ) {
        textParts.push(ev.content_block.text)
      }
      return
    }

    if (evType === 'content_block_delta') {
      applyToolUseDelta(toolInputs, ev as Parameters<typeof applyToolUseDelta>[1])
      if (
        isPlainObject(ev.delta)
        && ev.delta.type === 'text_delta'
        && typeof ev.delta.text === 'string'
      ) {
        textParts.push(ev.delta.text)
      }
      return
    }

    if (evType === 'message_delta') {
      if (isPlainObject(ev.delta) && typeof ev.delta.stop_reason === 'string') {
        stopReason = ev.delta.stop_reason
      }
      if (ev.usage !== undefined) {
        usage = mergeSseTokenUsage(usage, ev.usage)
      }
    }
  }

  if (res.body && typeof res.body.getReader === 'function') {
    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''

    let streamCompleted = false
    try {
      while (true) {
        const { done, value } = await raceWithSignal(
          reader.read(),
          signal,
          () => {
            void reader.cancel().catch(() => {})
          }
        )
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const frames = buffer.split(/\r?\n\r?\n/)
        buffer = frames.pop() ?? ''
        for (const frame of frames) {
          processFrame(frame)
        }
      }
      buffer += decoder.decode()
      if (buffer.trim()) {
        for (const frame of buffer.split(/\r?\n\r?\n/)) {
          processFrame(frame)
        }
      }
      streamCompleted = true
    } finally {
      if (!streamCompleted) {
        void reader.cancel().catch(() => {})
      }
      try {
        reader.releaseLock()
      } catch {
        // ignore release errors
      }
    }
  } else {
    const fullText = await raceWithSignal(res.text(), signal, () => {
      void res.body?.cancel?.().catch(() => {})
    })
    for (const frame of fullText.split(/\r?\n\r?\n/)) {
      processFrame(frame)
    }
  }

  const finalizedTools = finalizeToolUses(toolInputs)
  const firstTool = finalizedTools[0]
  const combinedText = textParts.join('').trim()

  return {
    ...(firstTool ? { toolUse: { name: firstTool.name, input: firstTool.input } } : {}),
    ...(combinedText.length > 0 ? { text: combinedText } : {}),
    usage,
    ...(stopReason ? { stopReason } : {})
  }
}

async function readJsonResponse(
  res: Response,
  secrets: Array<string | undefined>,
  signal: AbortSignal,
  toolState: OAuthToolTransformState
): Promise<LlmCompletionResponse> {
  let parsed: unknown
  try {
    parsed = await raceWithSignal(res.json(), signal, () => {
      void res.body?.cancel?.().catch(() => {})
    })
  } catch (error) {
    if (signal.aborted) {
      throw error
    }
    const msg = error instanceof Error ? error.message : String(error)
    throw new Error(`Anthropic proxy invalid JSON response: ${redactSecrets(msg, secrets)}`)
  }

  if (!isPlainObject(parsed)) {
    throw new Error('Anthropic proxy returned non-object JSON response')
  }

  if (parsed.type === 'error' || (isPlainObject(parsed.error) && !Array.isArray(parsed.content))) {
    const errObj = isPlainObject(parsed.error) ? parsed.error : parsed
    const errMsg = typeof errObj.message === 'string' ? errObj.message : JSON.stringify(parsed)
    const err: AnthropicHttpError = new Error(
      `Anthropic proxy error: ${redactSecrets(errMsg, secrets).slice(0, MAX_ERROR_DETAIL_CHARS)}`
    )
    if (isPlainObject(parsed.error)) {
      err.error = {
        ...(typeof errObj.type === 'string' ? { type: errObj.type } : {}),
        message: redactSecrets(errMsg, secrets)
      }
    }
    throw err
  }

  mutateToolUseNames(parsed, toolState.renamedTools, toolState.trackedRequestTools)

  const content = Array.isArray(parsed.content) ? parsed.content : []
  const toolBlock = content.find(isToolUseBlock)
  const textBlocks = content.filter(
    (block): block is { type: string; text?: string } =>
      isPlainObject(block) && typeof block.type === 'string'
  )
  const text = extractResponseText(textBlocks)
  const usage = extractTokenUsage(parsed as Parameters<typeof extractTokenUsage>[0])
  const stopReason = typeof parsed.stop_reason === 'string' ? parsed.stop_reason : undefined

  return {
    ...(toolBlock ? { toolUse: { name: toolBlock.name, input: toolBlock.input } } : {}),
    ...(text.length > 0 ? { text } : {}),
    usage,
    ...(stopReason ? { stopReason } : {})
  }
}

export function createProxyOAuthLlmTransport(config: ProxyOAuthLlmTransportConfig): LlmTransport {
  const fetchFn: LlmFetchLike = config.fetchFn ?? fetch
  const defaultTimeoutMs =
    typeof config.timeoutMs === 'number' && Number.isFinite(config.timeoutMs) && config.timeoutMs > 0
      ? Math.trunc(config.timeoutMs)
      : DEFAULT_LLM_TIMEOUT_MS
  const cacheTtlOverride =
    config.cacheTtlOverride === undefined
      ? DEFAULT_PROXY_CACHE_TTL_OVERRIDE
      : (config.cacheTtlOverride ?? undefined)

  return {
    async complete(request: LlmCompletionRequest): Promise<LlmCompletionResponse> {
      const internalUrl = config.internalUrl?.trim() ?? ''
      const proxyApiKey = config.proxyApiKey?.trim() ?? ''
      const internalSecret = config.internalSecret?.trim() || undefined
      const secrets = [proxyApiKey, internalSecret]

      if (!internalUrl) {
        throw new Error('AI_PROXY_INTERNAL_URL is not configured for internal LLM calls')
      }
      if (!proxyApiKey) {
        throw new Error('MEMORY_PROXY_API_KEY is not configured for internal LLM calls')
      }

      if (request.signal?.aborted) {
        throw new Error('Anthropic proxy request aborted')
      }

      const effectiveTimeoutMs =
        typeof request.timeoutMs === 'number'
        && Number.isFinite(request.timeoutMs)
        && request.timeoutMs > 0
          ? Math.trunc(request.timeoutMs)
          : defaultTimeoutMs

      const systemBlocks = normalizeSystemBlocks(request.system, cacheTtlOverride)
      const has1hCache = systemBlocks.some(block => block.cache_control?.ttl === '1h')
      const betaHeader = has1hCache
        ? `${BASE_OAUTH_BETAS},${EXTENDED_CACHE_TTL_BETA}`
        : BASE_OAUTH_BETAS

      const body: Record<string, unknown> = {
        model: request.model,
        max_tokens: request.maxTokens,
        system: systemBlocks,
        messages: request.messages
      }

      if (request.tools && request.tools.length > 0) {
        body.tools = request.tools.map(tool => ({
          name: tool.name,
          description: tool.description,
          input_schema: tool.input_schema
        }))
      }

      if (request.toolChoice) {
        body.tool_choice =
          request.toolChoice.type === 'tool'
            ? { type: 'tool', name: request.toolChoice.name }
            : { type: request.toolChoice.type }
      }

      const renamedTools = new Map<string, string>()
      const { trackedRequestTools } = transformOutboundOAuthToolsBody(body, renamedTools)
      const toolState: OAuthToolTransformState = { renamedTools, trackedRequestTools }

      if (request.stream) {
        body.stream = true
      }

      const endpoint = `${internalUrl.replace(/\/+$/, '')}/v1/messages?beta=true`
      const headers: Record<string, string> = {
        'content-type': 'application/json',
        'authorization': `Bearer ${proxyApiKey}`,
        'x-ai-proxy-internal-memory': '1',
        'anthropic-version': ANTHROPIC_VERSION,
        'user-agent': ANTHROPIC_USER_AGENT,
        'anthropic-beta': betaHeader
      }
      if (internalSecret) {
        headers['x-ai-proxy-internal-secret'] = internalSecret
      }

      const controller = new AbortController()
      let timedOut = false
      const onExternalAbort = (): void => {
        controller.abort(request.signal?.reason)
      }
      if (request.signal) {
        request.signal.addEventListener('abort', onExternalAbort, { once: true })
      }

      const timer = setTimeout(() => {
        timedOut = true
        controller.abort(new Error(`Anthropic proxy request timed out after ${effectiveTimeoutMs}ms`))
      }, effectiveTimeoutMs)

      const normalizeAbortOrFailure = (error: unknown, prefix?: string): Error => {
        if (timedOut) {
          return new Error(`Anthropic proxy request timed out after ${effectiveTimeoutMs}ms`)
        }
        if (request.signal?.aborted) {
          return new Error('Anthropic proxy request aborted')
        }
        if (error instanceof Error) {
          const sanitized = redactSecrets(error.message, secrets)
          if (prefix) {
            return new Error(`${prefix}: ${sanitized}`)
          }
          if (error.message !== sanitized) {
            error.message = sanitized
          }
          return error
        }
        const msg = redactSecrets(String(error), secrets)
        return new Error(prefix ? `${prefix}: ${msg}` : msg)
      }

      try {
        let res: Response
        try {
          res = await raceWithSignal(
            fetchFn(endpoint, {
              method: 'POST',
              headers,
              body: JSON.stringify(body),
              signal: controller.signal
            }),
            controller.signal
          )
        } catch (error) {
          throw normalizeAbortOrFailure(error, 'Anthropic proxy request failed')
        }

        const servingToken = readServingTokenHeader(res)
        if (servingToken) {
          try {
            request.onResponseMeta?.({ servingToken })
          } catch {
            // metadata hook must never break transport handling
          }
        }

        try {
          if (!res.ok) {
            let rawDetail = ''
            try {
              rawDetail = await raceWithSignal(res.text(), controller.signal, () => {
                void res.body?.cancel?.().catch(() => {})
              })
            } catch (error) {
              if (timedOut || request.signal?.aborted) {
                throw error
              }
              // ignore unreadable error body
            }
            const sanitizedDetail = redactSecrets(rawDetail, secrets).slice(0, MAX_ERROR_DETAIL_CHARS)
            const err: AnthropicHttpError = new Error(
              sanitizedDetail
                ? `Anthropic proxy HTTP ${res.status}: ${sanitizedDetail}`
                : `Anthropic proxy HTTP ${res.status}`
            )
            err.status = res.status
            if (servingToken) {
              err.servingToken = servingToken
            }
            if (rawDetail) {
              try {
                const parsedErr = JSON.parse(rawDetail) as unknown
                if (isPlainObject(parsedErr) && isPlainObject(parsedErr.error)) {
                  err.error = {
                    ...(typeof parsedErr.error.type === 'string' ? { type: parsedErr.error.type } : {}),
                    ...(typeof parsedErr.error.message === 'string'
                      ? { message: redactSecrets(parsedErr.error.message, secrets) }
                      : {})
                  }
                }
              } catch {
                // non-JSON error body; plain message still preserves parsePromptTooLong
              }
            }
            throw err
          }

          const contentType = res.headers.get('content-type')?.toLowerCase() ?? ''
          const parsed = contentType.includes('text/event-stream')
            ? await readSseResponse(res, secrets, controller.signal, toolState)
            : await readJsonResponse(res, secrets, controller.signal, toolState)
          return servingToken ? { ...parsed, servingToken } : parsed
        } catch (error) {
          const normalized = normalizeAbortOrFailure(error) as AnthropicHttpError
          if (servingToken && !normalized.servingToken) {
            normalized.servingToken = servingToken
          }
          throw normalized
        }
      } finally {
        clearTimeout(timer)
        if (request.signal) {
          request.signal.removeEventListener('abort', onExternalAbort)
        }
      }
    }
  }
}
