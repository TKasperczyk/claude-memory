import {
  DEFAULT_SERVER_EMBEDDING_DIM,
  truncateAndNormalizeMrl,
  withTimeout,
  type EmbeddingClient
} from '@claude-memory/core'

export const DEFAULT_OPENROUTER_BASE_URL = 'https://openrouter.ai/api/v1'
export const DEFAULT_OPENROUTER_EMBEDDING_MODEL = 'qwen/qwen3-embedding-8b'
export const DEFAULT_OPENROUTER_TIMEOUT_MS = 10_000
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

      const apiKey = options?.apiKey?.trim() || config.defaultApiKey?.trim()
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
