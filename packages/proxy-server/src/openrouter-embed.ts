import {
  DEFAULT_SERVER_EMBEDDING_DIM,
  truncateAndNormalizeMrl,
  withTimeout,
  type EmbeddingClient,
  type EmbeddingVector
} from '@claude-memory/core'

export const DEFAULT_OPENROUTER_BASE_URL = 'https://openrouter.ai/api/v1'
export const DEFAULT_OPENROUTER_EMBEDDING_MODEL = 'qwen/qwen3-embedding-8b'
export const DEFAULT_OPENROUTER_TIMEOUT_MS = 10_000
export const DEFAULT_EMBEDDING_HEDGE_DELAY_MS = 750
export const DEFAULT_WRITE_EMBED_RETRY_MIN_TIMEOUT_MS = 5_000
export const DEFAULT_WRITE_EMBED_MAX_RETRIES = 2
export const DEFAULT_WRITE_EMBED_RETRY_BASE_DELAY_MS = 400
const MIN_FALLBACK_REMAINING_MS = 300
export const DEFAULT_OPENROUTER_PROVIDER = {
  data_collection: 'deny',
  order: ['PrimeIntellect', 'SiliconFlow', 'DeepInfra'],
  ignore: ['Nebius'],
  allow_fallbacks: true
} as const

export type FetchLike = (input: string | URL | Request, init?: RequestInit) => Promise<Response>

export interface OpenRouterEmbedderOptions {
  baseUrl?: string
  model?: string
  dimensions?: number
  defaultApiKey?: string
  provider?: Record<string, unknown>
  /** When false, omit OpenRouter-only `provider` routing payload (for direct OpenAI-compatible endpoints like DeepInfra). Defaults to true. */
  includeProvider?: boolean
  /** When true, always use `defaultApiKey` and ignore caller-supplied `options.apiKey` (prevents cross-provider key leaks). */
  ignoreCallerApiKey?: boolean
  timeoutMs?: number
  referer?: string
  title?: string
  fetchFn?: FetchLike
}

export interface OpenRouterEmbedCallOptions {
  apiKey?: string
  signal?: AbortSignal
  timeoutMs?: number
}

interface OpenRouterEmbeddingItem {
  index?: unknown
  embedding?: unknown
}

interface OpenRouterEmbeddingResponse {
  data?: unknown
  error?: { message?: unknown; code?: unknown }
}

function sanitizeSecret(message: string, secret?: string): string {
  if (!secret || secret.length === 0) return message
  return message.split(secret).join('[REDACTED]')
}

function normalizeBaseUrl(baseUrl: string): string {
  return baseUrl.replace(/\/+$/, '')
}

function resolvePositiveTimeoutMs(value: number | undefined, fallback: number): number {
  if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
    return Math.trunc(value)
  }
  return fallback
}

function isArrayLikeNumbers(value: unknown): value is ArrayLike<number> {
  if (Array.isArray(value)) return true
  if (ArrayBuffer.isView(value) && !(value instanceof DataView)) {
    return typeof (value as unknown as ArrayLike<number>).length === 'number'
  }
  return false
}

/**
 * Reads a `Response` body as UTF-8 text while cancelling the active stream reader
 * immediately if `signal` aborts or times out after HTTP headers arrive.
 * (Calling `response.body.cancel()` after `response.json()` fails because the stream is locked.)
 */
async function readResponseTextWithAbort(response: Response, signal: AbortSignal): Promise<string> {
  if (signal.aborted) {
    void response.body?.cancel?.().catch(() => {})
    throw new Error('OpenRouter embedding request aborted')
  }

  if (response.body && typeof response.body.getReader === 'function') {
    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    let text = ''
    let completed = false

    const cancelReader = (): void => {
      void reader.cancel().catch(() => {})
    }
    signal.addEventListener('abort', cancelReader, { once: true })

    try {
      while (true) {
        if (signal.aborted) {
          cancelReader()
          throw new Error('OpenRouter embedding request aborted')
        }
        const { done, value } = await reader.read()
        if (done) break
        if (value) {
          text += decoder.decode(value, { stream: true })
        }
      }
      text += decoder.decode()
      completed = true
      return text
    } finally {
      signal.removeEventListener('abort', cancelReader)
      if (!completed) {
        cancelReader()
      }
      try {
        reader.releaseLock()
      } catch {
        // ignore release errors
      }
    }
  }

  return await response.text()
}

export function buildOpenRouterProviderConfig(
  configuredProvider?: Record<string, unknown>
): Record<string, unknown> {
  if (!configuredProvider) {
    return {
      order: [...DEFAULT_OPENROUTER_PROVIDER.order],
      ignore: [...DEFAULT_OPENROUTER_PROVIDER.ignore],
      allow_fallbacks: DEFAULT_OPENROUTER_PROVIDER.allow_fallbacks,
      data_collection: 'deny'
    }
  }
  const existingIgnore = Array.isArray(configuredProvider.ignore)
    ? configuredProvider.ignore.filter((v): v is string => typeof v === 'string' && v.trim().length > 0)
    : []
  const mergedIgnore = [...existingIgnore]
  for (const excluded of DEFAULT_OPENROUTER_PROVIDER.ignore) {
    if (!mergedIgnore.some(entry => entry.toLowerCase() === excluded.toLowerCase())) {
      mergedIgnore.push(excluded)
    }
  }
  return {
    ...configuredProvider,
    ignore: mergedIgnore,
    data_collection: 'deny'
  }
}

export function createOpenRouterEmbedder(
  config: OpenRouterEmbedderOptions = {}
): EmbeddingClient {
  const baseUrl = normalizeBaseUrl(config.baseUrl ?? DEFAULT_OPENROUTER_BASE_URL)
  const model = config.model ?? DEFAULT_OPENROUTER_EMBEDDING_MODEL
  const defaultDimensions = config.dimensions ?? DEFAULT_SERVER_EMBEDDING_DIM
  const defaultTimeoutMs = resolvePositiveTimeoutMs(config.timeoutMs, DEFAULT_OPENROUTER_TIMEOUT_MS)
  const fetchFn: FetchLike = config.fetchFn ?? fetch
  const includeProvider = config.includeProvider !== false
  const ignoreCallerApiKey = config.ignoreCallerApiKey === true
  const enforcedProvider = includeProvider ? buildOpenRouterProviderConfig(config.provider) : undefined

  if (!Number.isInteger(defaultDimensions) || defaultDimensions <= 0) {
    throw new Error(`Invalid OpenRouter embedding dimensions: ${defaultDimensions}`)
  }

  return {
    dimensions: defaultDimensions,

    async embed(texts: string[], options?: OpenRouterEmbedCallOptions): Promise<Float32Array[]> {
      if (texts.length === 0) return []

      if (options?.signal?.aborted) {
        throw new Error('OpenRouter embedding request aborted')
      }

      const apiKey = ignoreCallerApiKey
        ? config.defaultApiKey?.trim()
        : (options?.apiKey?.trim() || config.defaultApiKey?.trim())
      if (!apiKey) {
        throw new Error('OpenRouter API key is not configured for embeddings')
      }

      const targetDim = defaultDimensions

      const timeoutMs = resolvePositiveTimeoutMs(options?.timeoutMs, defaultTimeoutMs)
      const endpoint = `${baseUrl}/embeddings`
      const headers: Record<string, string> = {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${apiKey}`
      }
      if (config.referer) {
        headers['HTTP-Referer'] = config.referer
      }
      if (config.title) {
        headers['X-Title'] = config.title
      }

      const requestBody: Record<string, unknown> = {
        model,
        input: texts,
        dimensions: targetDim,
        ...(enforcedProvider ? { provider: enforcedProvider } : { encoding_format: 'float' })
      }

      const outcome = await withTimeout(
        async (signal) => {
          let response: Response
          try {
            response = await fetchFn(endpoint, {
              method: 'POST',
              headers,
              body: JSON.stringify(requestBody),
              signal
            })
          } catch (error) {
            const rawMsg = error instanceof Error ? error.message : String(error)
            throw new Error(`OpenRouter embedding request failed: ${sanitizeSecret(rawMsg, apiKey)}`)
          }

          if (signal.aborted) {
            void response.body?.cancel?.().catch(() => {})
            throw new Error('OpenRouter embedding request aborted')
          }

          if (!response.ok) {
            let detail = ''
            try {
              const rawErr = await readResponseTextWithAbort(response, signal)
              if (rawErr) {
                detail = `: ${sanitizeSecret(rawErr, apiKey).slice(0, 300)}`
              }
            } catch (error) {
              if (signal.aborted) {
                throw error
              }
              // ignore unreadable error body
            }
            throw new Error(`OpenRouter embedding API returned HTTP ${response.status}${detail}`)
          }

          let rawBody: string
          try {
            rawBody = await readResponseTextWithAbort(response, signal)
          } catch (error) {
            if (signal.aborted) {
              throw error
            }
            const rawMsg = error instanceof Error ? error.message : String(error)
            throw new Error(`OpenRouter embedding request failed: ${sanitizeSecret(rawMsg, apiKey)}`)
          }

          let payload: OpenRouterEmbeddingResponse
          try {
            payload = JSON.parse(rawBody) as OpenRouterEmbeddingResponse
          } catch (error) {
            const rawMsg = error instanceof Error ? error.message : String(error)
            throw new Error(`OpenRouter embedding response is not valid JSON: ${sanitizeSecret(rawMsg, apiKey)}`)
          }

          if (!Array.isArray(payload?.data)) {
            const apiErrMsg = typeof payload?.error?.message === 'string'
              ? sanitizeSecret(payload.error.message, apiKey)
              : 'missing data array'
            throw new Error(`Invalid OpenRouter embedding response: ${apiErrMsg}`)
          }

          if (payload.data.length !== texts.length) {
            throw new Error(
              `OpenRouter embedding count mismatch: expected ${texts.length}, got ${payload.data.length}`
            )
          }

          const items = payload.data as OpenRouterEmbeddingItem[]
          const hasAnyIndex = items.some((item) => item?.index !== undefined)
          const ordered = new Array<OpenRouterEmbeddingItem>(texts.length)

          if (hasAnyIndex) {
            const seenIndices = new Set<number>()
            for (const item of items) {
              const idx = item?.index
              if (typeof idx !== 'number' || !Number.isInteger(idx) || idx < 0 || idx >= texts.length) {
                throw new Error(
                  `Invalid OpenRouter embedding index: ${String(idx)} (expected integer in 0..${texts.length - 1})`
                )
              }
              if (seenIndices.has(idx)) {
                throw new Error(`Duplicate OpenRouter embedding index: ${idx}`)
              }
              seenIndices.add(idx)
              ordered[idx] = item
            }
          } else {
            for (let i = 0; i < texts.length; i += 1) {
              ordered[i] = items[i]
            }
          }

          return ordered.map((item, idx) => {
            if (!isArrayLikeNumbers(item?.embedding)) {
              throw new Error(`OpenRouter embedding missing vector at index ${idx}`)
            }
            return truncateAndNormalizeMrl(item.embedding, targetDim)
          })
        },
        {
          timeoutMs,
          signal: options?.signal
        }
      )

      if (!outcome.completed) {
        if (outcome.timedOut) {
          throw Object.assign(
            new Error(`OpenRouter embedding request timed out after ${timeoutMs}ms`),
            { code: 'EMBEDDING_TIMEOUT' }
          )
        }
        throw new Error('OpenRouter embedding request aborted')
      }

      return outcome.value
    }
  }
}

export interface ResilientEmbedderOptions {
  primary: EmbeddingClient
  fallback?: EmbeddingClient
  /** Delay before starting the hedged fallback when primary is still pending (default: 750ms). */
  hedgeDelayMs?: number
  /** Only retry failed calls when timeoutMs is unset or >= this threshold (default: 5000ms; keeps interactive calls fail-closed). */
  writeRetryMinTimeoutMs?: number
  /** Max additional attempts on transient write-path errors (default: 2 => up to 3 attempts total). */
  writeMaxRetries?: number
  /** Base exponential backoff delay between write-path retries (default: 400ms). */
  writeRetryBaseDelayMs?: number
  /** Optional diagnostic hook for tests/logging. */
  onEvent?: (event: {
    kind: 'hedge_started' | 'primary_failed_fallback_started' | 'fallback_won' | 'write_retry'
    attempt: number
    error?: string
  }) => void
}

const TRANSIENT_EMBED_ERROR_RE =
  /\bHTTP\s+(?:429|5\d\d)\b|timed out|timeout|engine_overloaded|rate[_\s-]?limit|fetch failed|ECONNRESET|ETIMEDOUT|EAI_AGAIN|ECONNREFUSED|socket|network/i
const NON_TRANSIENT_EMBED_ERROR_RE =
  /\bHTTP\s+(?:400|401|403|404|422)\b|aborted|not configured|count mismatch|Invalid OpenRouter embedding|missing vector/i

export function isTransientEmbeddingError(error: unknown): boolean {
  if (!error) return false
  const code = typeof error === 'object' && 'code' in error
    ? String((error as { code?: unknown }).code ?? '')
    : ''
  if (code === 'EMBEDDING_TIMEOUT') return true
  const msg = error instanceof Error ? error.message : String(error)
  if (NON_TRANSIENT_EMBED_ERROR_RE.test(msg)) return false
  return TRANSIENT_EMBED_ERROR_RE.test(msg)
}

function sleepAbortableMs(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0) return Promise.resolve()
  if (signal?.aborted) {
    return Promise.reject(new Error('OpenRouter embedding request aborted'))
  }
  return new Promise<void>((resolve, reject) => {
    const onAbort = (): void => {
      clearTimeout(timer)
      reject(new Error('OpenRouter embedding request aborted'))
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    timer.unref?.()
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

async function runHedgedAttempt(
  primary: EmbeddingClient,
  fallback: EmbeddingClient,
  texts: string[],
  options: OpenRouterEmbedCallOptions | undefined,
  hedgeDelayMs: number,
  attempt: number,
  onEvent?: ResilientEmbedderOptions['onEvent']
): Promise<EmbeddingVector[]> {
  const parentSignal = options?.signal
  if (parentSignal?.aborted) {
    throw new Error('OpenRouter embedding request aborted')
  }

  const startedAt = Date.now()
  const attemptTimeoutMs = options?.timeoutMs
  const primaryCtrl = new AbortController()
  const fallbackCtrl = new AbortController()

  return await new Promise<EmbeddingVector[]>((resolve, reject) => {
    let settled = false
    let primaryDone = false
    let fallbackStarted = false
    let fallbackDone = false
    let primaryErr: unknown
    let fallbackErr: unknown
    let hedgeTimer: ReturnType<typeof setTimeout> | null = null

    const cleanup = (): void => {
      if (hedgeTimer !== null) {
        clearTimeout(hedgeTimer)
        hedgeTimer = null
      }
      parentSignal?.removeEventListener('abort', onParentAbort)
    }

    const onParentAbort = (): void => {
      primaryCtrl.abort(parentSignal?.reason)
      fallbackCtrl.abort(parentSignal?.reason)
      if (!settled) {
        settled = true
        cleanup()
        reject(new Error('OpenRouter embedding request aborted'))
      }
    }
    parentSignal?.addEventListener('abort', onParentAbort, { once: true })

    const startFallback = (reason: 'hedge_started' | 'primary_failed_fallback_started', err?: unknown): void => {
      if (settled || fallbackStarted || parentSignal?.aborted) return
      const elapsedMs = Math.max(0, Date.now() - startedAt)
      const remainingTimeoutMs =
        attemptTimeoutMs !== undefined
          ? attemptTimeoutMs - elapsedMs
          : undefined
      if (remainingTimeoutMs !== undefined && remainingTimeoutMs < MIN_FALLBACK_REMAINING_MS) {
        if (primaryDone) {
          settled = true
          cleanup()
          reject(primaryErr)
        }
        return
      }
      fallbackStarted = true
      if (hedgeTimer !== null) {
        clearTimeout(hedgeTimer)
        hedgeTimer = null
      }
      onEvent?.({
        kind: reason,
        attempt,
        ...(err ? { error: err instanceof Error ? err.message : String(err) } : {})
      })

      const fbPromise = fallback.embed(texts, {
        ...(options ?? {}),
        signal: fallbackCtrl.signal,
        ...(remainingTimeoutMs !== undefined ? { timeoutMs: remainingTimeoutMs } : {})
      })
      void fbPromise.then(
        (vectors) => {
          if (settled) return
          settled = true
          cleanup()
          primaryCtrl.abort(new Error('Hedged fallback won'))
          onEvent?.({ kind: 'fallback_won', attempt })
          resolve(vectors)
        },
        (fbErr) => {
          fallbackDone = true
          fallbackErr = fbErr
          if (settled) return
          if (primaryDone) {
            settled = true
            cleanup()
            reject(primaryErr ?? fallbackErr)
          }
        }
      )
    }

    if (attemptTimeoutMs === undefined || attemptTimeoutMs >= hedgeDelayMs + MIN_FALLBACK_REMAINING_MS) {
      hedgeTimer = setTimeout(() => {
        hedgeTimer = null
        startFallback('hedge_started')
      }, hedgeDelayMs)
      hedgeTimer.unref?.()
    }

    const primaryPromise = primary.embed(texts, {
      ...(options ?? {}),
      signal: primaryCtrl.signal
    })
    void primaryPromise.then(
      (vectors) => {
        if (settled) return
        settled = true
        cleanup()
        fallbackCtrl.abort(new Error('Primary embed won'))
        resolve(vectors)
      },
      (pErr) => {
        primaryDone = true
        primaryErr = pErr
        if (settled) return
        if (parentSignal?.aborted) {
          settled = true
          cleanup()
          fallbackCtrl.abort(parentSignal.reason)
          reject(pErr)
          return
        }
        if (!fallbackStarted) {
          startFallback('primary_failed_fallback_started', pErr)
          return
        }
        if (fallbackDone) {
          settled = true
          cleanup()
          reject(primaryErr)
        }
      }
    )
  })
}

/**
 * Wraps a primary embedder with optional hedged failover to a compatible secondary embedder
 * and bounded retry/backoff on transient write-path errors (429/5xx/timeouts).
 * Interactive calls (short `timeoutMs < writeRetryMinTimeoutMs`) never retry so retrieval
 * stays within its strict latency budget and fails closed cleanly.
 */
export function createResilientEmbedder(options: ResilientEmbedderOptions): EmbeddingClient {
  const { primary, fallback, onEvent } = options
  if (fallback && fallback.dimensions !== primary.dimensions) {
    throw new Error(
      `Fallback embedder dimensions (${fallback.dimensions}) must match primary (${primary.dimensions})`
    )
  }

  const hedgeDelayMs = resolvePositiveTimeoutMs(options.hedgeDelayMs, DEFAULT_EMBEDDING_HEDGE_DELAY_MS)
  const writeRetryMinTimeoutMs = resolvePositiveTimeoutMs(
    options.writeRetryMinTimeoutMs,
    DEFAULT_WRITE_EMBED_RETRY_MIN_TIMEOUT_MS
  )
  const writeMaxRetries =
    typeof options.writeMaxRetries === 'number' && Number.isInteger(options.writeMaxRetries) && options.writeMaxRetries >= 0
      ? options.writeMaxRetries
      : DEFAULT_WRITE_EMBED_MAX_RETRIES
  const writeRetryBaseDelayMs = resolvePositiveTimeoutMs(
    options.writeRetryBaseDelayMs,
    DEFAULT_WRITE_EMBED_RETRY_BASE_DELAY_MS
  )

  return {
    dimensions: primary.dimensions,

    async embed(texts: string[], callOptions?: OpenRouterEmbedCallOptions): Promise<EmbeddingVector[]> {
      if (texts.length === 0) return []
      if (callOptions?.signal?.aborted) {
        throw new Error('OpenRouter embedding request aborted')
      }

      const callerTimeoutMs =
        typeof callOptions?.timeoutMs === 'number' && Number.isFinite(callOptions.timeoutMs) && callOptions.timeoutMs > 0
          ? Math.trunc(callOptions.timeoutMs)
          : undefined
      const allowWriteRetries =
        writeMaxRetries > 0
        && (callerTimeoutMs === undefined || callerTimeoutMs >= writeRetryMinTimeoutMs)
      const maxAttempts = allowWriteRetries ? 1 + writeMaxRetries : 1
      const overallDeadlineMs = callerTimeoutMs !== undefined ? Date.now() + callerTimeoutMs : undefined

      let lastError: unknown
      for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
        const remainingMs =
          overallDeadlineMs !== undefined ? overallDeadlineMs - Date.now() : undefined
        if (remainingMs !== undefined && remainingMs <= 0) {
          throw lastError ?? Object.assign(
            new Error(`OpenRouter embedding request timed out after ${callerTimeoutMs}ms`),
            { code: 'EMBEDDING_TIMEOUT' }
          )
        }
        const attemptOptions: OpenRouterEmbedCallOptions | undefined =
          remainingMs !== undefined
            ? { ...(callOptions ?? {}), timeoutMs: remainingMs }
            : callOptions

        try {
          if (fallback) {
            return await runHedgedAttempt(
              primary,
              fallback,
              texts,
              attemptOptions,
              hedgeDelayMs,
              attempt,
              onEvent
            )
          }
          return await primary.embed(texts, attemptOptions)
        } catch (error) {
          lastError = error
          const canRetry =
            attempt < maxAttempts
            && !callOptions?.signal?.aborted
            && isTransientEmbeddingError(error)
          if (!canRetry) {
            throw error
          }
          const delayMs = writeRetryBaseDelayMs * (2 ** (attempt - 1))
          if (overallDeadlineMs !== undefined && overallDeadlineMs - Date.now() - delayMs < 1_000) {
            throw error
          }
          onEvent?.({
            kind: 'write_retry',
            attempt,
            error: error instanceof Error ? error.message : String(error)
          })
          await sleepAbortableMs(delayMs, callOptions?.signal)
        }
      }

      throw lastError
    }
  }
}
