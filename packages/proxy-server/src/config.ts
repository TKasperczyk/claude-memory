import os from 'node:os'
import path from 'node:path'
import { isPlainObject } from '@claude-memory/core'
import { DEFAULT_DB_IDLE_TTL_MS, DEFAULT_MAX_OPEN_DBS } from './db.js'
import { DEFAULT_LLM_TIMEOUT_MS } from './llm-transport.js'
import {
  DEFAULT_MAINTENANCE_INITIAL_DELAY_MS,
  DEFAULT_MAINTENANCE_INTERVAL_MS
} from './maintenance-scheduler.js'
import {
  DEFAULT_EMBEDDING_HEDGE_DELAY_MS,
  DEFAULT_OPENROUTER_BASE_URL,
  DEFAULT_OPENROUTER_EMBEDDING_MODEL,
  DEFAULT_OPENROUTER_TIMEOUT_MS
} from './openrouter-embed.js'
import {
  DEFAULT_IDLE_SWEEP_INTERVAL_MS,
  DEFAULT_SESSION_IDLE_MS
} from './session-observer.js'
import {
  DEFAULT_VECTOR_IDLE_TTL_MS,
  DEFAULT_VECTOR_MAX_BYTES
} from './vector-index.js'

export const DEFAULT_MEMORY_HOST = '127.0.0.1'
export const DEFAULT_MEMORY_PORT = 8090
export const DEFAULT_MEMORY_SOCKET_MODE = 0o660

export class ProxyConfigError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ProxyConfigError'
  }
}

export interface ProxyServerConfig {
  dataDir: string
  teamEnabled: boolean
  socketPath?: string
  socketMode: number
  host: string
  port: number
  internalSecret?: string
  openRouterApiKey?: string
  openRouterBaseUrl: string
  openRouterProvider?: Record<string, unknown>
  embeddingApiKey?: string
  embeddingBaseUrl?: string
  embeddingModel?: string
  /** True when using a direct OpenAI-compatible embedding endpoint (e.g. DeepInfra) instead of OpenRouter routing/user keys. */
  directEmbedding?: boolean
  embeddingFallbackApiKey?: string
  embeddingFallbackBaseUrl?: string
  embeddingFallbackModel?: string
  embeddingFallbackProvider?: Record<string, unknown>
  /** True when fallback endpoint is direct OpenAI-compatible (omits OpenRouter `provider` payload). */
  embeddingFallbackDirect?: boolean
  /** Delay before firing hedged fallback while primary is still in flight (ms). */
  embeddingHedgeDelayMs?: number
  aiProxyInternalUrl: string
  memoryProxyApiKey: string
  sessionIdleMs: number
  idleSweepIntervalMs: number
  maintenanceInitialDelayMs: number
  maintenanceIntervalMs: number
  hasExplicitMaintenanceIntervalOverride: boolean
  vectorMaxBytes: number
  vectorIdleTtlMs: number
  maxOpenDbs: number
  dbIdleTtlMs: number
  openRouterTimeoutMs: number
  llmTimeoutMs: number
}

function parseStrictInt(
  name: string,
  raw: string | undefined,
  defaultValue: number,
  bounds: { min: number; max?: number }
): number {
  if (raw === undefined) return defaultValue
  const trimmed = raw.trim()
  if (trimmed.length === 0) return defaultValue
  if (!/^-?\d+$/.test(trimmed)) {
    throw new ProxyConfigError(`Invalid ${name}: "${raw}" must be an integer`)
  }
  const parsed = Number(trimmed)
  if (!Number.isSafeInteger(parsed)) {
    throw new ProxyConfigError(`Invalid ${name}: "${raw}" is out of safe integer range`)
  }
  if (parsed < bounds.min) {
    throw new ProxyConfigError(`Invalid ${name}: ${parsed} must be >= ${bounds.min}`)
  }
  if (bounds.max !== undefined && parsed > bounds.max) {
    throw new ProxyConfigError(`Invalid ${name}: ${parsed} must be <= ${bounds.max}`)
  }
  return parsed
}

function parseSocketMode(raw: string | undefined): number {
  if (raw === undefined) return DEFAULT_MEMORY_SOCKET_MODE
  const trimmed = raw.trim()
  if (trimmed.length === 0) return DEFAULT_MEMORY_SOCKET_MODE
  if (!/^(?:0o)?[0-7]{1,4}$/i.test(trimmed)) {
    throw new ProxyConfigError(
      `Invalid MEMORY_SOCKET_MODE: "${raw}" must be an octal permission mode (e.g. 0660 or 0o660)`
    )
  }
  const normalized = trimmed.replace(/^0o/i, '')
  const parsed = Number.parseInt(normalized, 8)
  if (!Number.isInteger(parsed) || parsed < 0 || parsed > 0o777) {
    throw new ProxyConfigError(`Invalid MEMORY_SOCKET_MODE: "${raw}" must be within 0000..0777`)
  }
  return parsed
}

function validateHttpUrl(name: string, raw: string): string {
  let parsed: URL
  try {
    parsed = new URL(raw)
  } catch {
    throw new ProxyConfigError(`Invalid ${name}: "${raw}" is not a valid URL`)
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new ProxyConfigError(`Invalid ${name}: "${raw}" must use http or https protocol`)
  }
  return raw.replace(/\/+$/, '')
}

function parseOptionalStrictBoolean(
  name: string,
  raw: string | undefined
): boolean | undefined {
  if (raw === undefined) return undefined
  const trimmed = raw.trim().toLowerCase()
  if (trimmed.length === 0) return undefined
  if (trimmed === '1' || trimmed === 'true') return true
  if (trimmed === '0' || trimmed === 'false') return false
  throw new ProxyConfigError(`Invalid ${name}: expected boolean (true/false/1/0), got "${raw}"`)
}

function parseOptionalJsonObject(
  name: string,
  raw: string | undefined
): Record<string, unknown> | undefined {
  if (raw === undefined) return undefined
  const trimmed = raw.trim()
  if (trimmed.length === 0) return undefined
  let parsed: unknown
  try {
    parsed = JSON.parse(trimmed)
  } catch {
    throw new ProxyConfigError(`Invalid ${name}: must be a valid JSON object`)
  }
  if (!isPlainObject(parsed)) {
    throw new ProxyConfigError(`Invalid ${name}: must be a JSON object`)
  }
  return parsed
}

function normalizeEmbeddingModelBasename(model: string): string {
  const trimmed = model.trim().toLowerCase()
  const slashIdx = trimmed.lastIndexOf('/')
  return slashIdx >= 0 ? trimmed.slice(slashIdx + 1) : trimmed
}

export function loadProxyServerConfig(
  env: Record<string, string | undefined> = process.env
): ProxyServerConfig {
  const rawDataDir = env.MEMORY_DATA_DIR
  if (rawDataDir !== undefined && rawDataDir.includes('\0')) {
    throw new ProxyConfigError('Invalid MEMORY_DATA_DIR: null byte is not allowed')
  }
  const trimmedDataDir = rawDataDir?.trim()
  const homeFallback = env.HOME?.trim() || os.homedir() || '.'
  const dataDir = trimmedDataDir && trimmedDataDir.length > 0
    ? trimmedDataDir
    : path.join(homeFallback, '.claude-memory', 'proxy-data')

  const rawSocketPath = env.MEMORY_SOCKET_PATH
  if (rawSocketPath !== undefined && rawSocketPath.includes('\0')) {
    throw new ProxyConfigError('Invalid MEMORY_SOCKET_PATH: null byte is not allowed')
  }
  const socketPath = rawSocketPath?.trim() || undefined
  const socketMode = parseSocketMode(env.MEMORY_SOCKET_MODE)

  const host = env.MEMORY_HOST?.trim() || DEFAULT_MEMORY_HOST
  const port = parseStrictInt('MEMORY_PORT', env.MEMORY_PORT, DEFAULT_MEMORY_PORT, {
    min: 1,
    max: 65535
  })

  const internalSecret = env.MEMORY_INTERNAL_SECRET?.trim() || undefined
  const openRouterApiKey = env.OPENROUTER_API_KEY?.trim() || undefined

  const rawOpenRouterBaseUrl = env.OPENROUTER_BASE_URL?.trim() || DEFAULT_OPENROUTER_BASE_URL
  const openRouterBaseUrl = validateHttpUrl('OPENROUTER_BASE_URL', rawOpenRouterBaseUrl)
  const openRouterProvider = parseOptionalJsonObject('OPENROUTER_PROVIDER', env.OPENROUTER_PROVIDER)

  const explicitEmbeddingBaseUrl = env.EMBEDDING_BASE_URL?.trim() || undefined
  const explicitEmbeddingApiKey = env.EMBEDDING_API_KEY?.trim() || undefined
  const parsedDirectEmbedding = parseOptionalStrictBoolean('EMBEDDING_DIRECT', env.EMBEDDING_DIRECT)
  const hasExplicitDirectVar = Boolean(explicitEmbeddingBaseUrl || explicitEmbeddingApiKey)
  if (parsedDirectEmbedding === false && hasExplicitDirectVar) {
    throw new ProxyConfigError(
      'Invalid embedding config: EMBEDDING_DIRECT=false cannot be combined with EMBEDDING_BASE_URL or EMBEDDING_API_KEY'
    )
  }
  const directEmbedding = parsedDirectEmbedding ?? hasExplicitDirectVar

  let embeddingBaseUrl: string
  let embeddingApiKey: string | undefined
  if (directEmbedding) {
    if (!explicitEmbeddingBaseUrl) {
      throw new ProxyConfigError('Invalid embedding config: direct embedding mode requires EMBEDDING_BASE_URL')
    }
    if (!explicitEmbeddingApiKey) {
      throw new ProxyConfigError('Invalid embedding config: direct embedding mode requires EMBEDDING_API_KEY')
    }
    embeddingBaseUrl = validateHttpUrl('EMBEDDING_BASE_URL', explicitEmbeddingBaseUrl)
    embeddingApiKey = explicitEmbeddingApiKey
  } else {
    embeddingBaseUrl = openRouterBaseUrl
    embeddingApiKey = openRouterApiKey
  }
  const embeddingModel =
    env.EMBEDDING_MODEL?.trim()
    || env.OPENROUTER_EMBEDDING_MODEL?.trim()
    || DEFAULT_OPENROUTER_EMBEDDING_MODEL

  const explicitFallbackBaseUrl = env.EMBEDDING_FALLBACK_BASE_URL?.trim() || undefined
  const explicitFallbackApiKey = env.EMBEDDING_FALLBACK_API_KEY?.trim() || undefined
  const explicitFallbackModel = env.EMBEDDING_FALLBACK_MODEL?.trim() || undefined
  const embeddingFallbackProvider = parseOptionalJsonObject(
    'EMBEDDING_FALLBACK_PROVIDER',
    env.EMBEDDING_FALLBACK_PROVIDER
  )
  const parsedFallbackDirect = parseOptionalStrictBoolean(
    'EMBEDDING_FALLBACK_DIRECT',
    env.EMBEDDING_FALLBACK_DIRECT
  )
  const hasAnyFallbackVar = Boolean(
    explicitFallbackBaseUrl
    || explicitFallbackApiKey
    || explicitFallbackModel
    || embeddingFallbackProvider
    || parsedFallbackDirect !== undefined
  )
  let embeddingFallbackBaseUrl: string | undefined
  let embeddingFallbackApiKey: string | undefined
  let embeddingFallbackModel: string | undefined
  let embeddingFallbackDirect: boolean | undefined
  if (hasAnyFallbackVar) {
    if (!explicitFallbackBaseUrl) {
      throw new ProxyConfigError(
        'Invalid embedding fallback config: requires EMBEDDING_FALLBACK_BASE_URL'
      )
    }
    if (!explicitFallbackApiKey) {
      throw new ProxyConfigError(
        'Invalid embedding fallback config: requires EMBEDDING_FALLBACK_API_KEY'
      )
    }
    if (!explicitFallbackModel) {
      throw new ProxyConfigError(
        'Invalid embedding fallback config: requires EMBEDDING_FALLBACK_MODEL (must match the primary embedding vector space)'
      )
    }
    if (
      normalizeEmbeddingModelBasename(explicitFallbackModel)
      !== normalizeEmbeddingModelBasename(embeddingModel)
    ) {
      throw new ProxyConfigError(
        `Invalid embedding fallback config: EMBEDDING_FALLBACK_MODEL (${explicitFallbackModel}) does not match primary EMBEDDING_MODEL (${embeddingModel})`
      )
    }
    embeddingFallbackBaseUrl = validateHttpUrl('EMBEDDING_FALLBACK_BASE_URL', explicitFallbackBaseUrl)
    embeddingFallbackApiKey = explicitFallbackApiKey
    embeddingFallbackModel = explicitFallbackModel
    const hostName = new URL(embeddingFallbackBaseUrl).hostname.toLowerCase()
    const isOpenRouterFallbackHost = hostName === 'openrouter.ai' || hostName.endsWith('.openrouter.ai')
    embeddingFallbackDirect = parsedFallbackDirect ?? (!embeddingFallbackProvider && !isOpenRouterFallbackHost)
    if (embeddingFallbackDirect && embeddingFallbackProvider) {
      throw new ProxyConfigError(
        'Invalid embedding fallback config: EMBEDDING_FALLBACK_DIRECT=true cannot be combined with EMBEDDING_FALLBACK_PROVIDER'
      )
    }
  }
  const embeddingHedgeDelayMs = parseStrictInt(
    'EMBEDDING_HEDGE_DELAY_MS',
    env.EMBEDDING_HEDGE_DELAY_MS,
    DEFAULT_EMBEDDING_HEDGE_DELAY_MS,
    { min: 50, max: 5_000 }
  )

  const rawAiProxyInternalUrl = env.AI_PROXY_INTERNAL_URL?.trim() || ''
  const aiProxyInternalUrl = rawAiProxyInternalUrl.length > 0
    ? validateHttpUrl('AI_PROXY_INTERNAL_URL', rawAiProxyInternalUrl)
    : ''

  const memoryProxyApiKey = env.MEMORY_PROXY_API_KEY?.trim() || ''

  const sessionIdleMs = parseStrictInt(
    'MEMORY_SESSION_IDLE_MS',
    env.MEMORY_SESSION_IDLE_MS,
    DEFAULT_SESSION_IDLE_MS,
    { min: 1 }
  )
  const idleSweepIntervalMs = parseStrictInt(
    'MEMORY_IDLE_SWEEP_INTERVAL_MS',
    env.MEMORY_IDLE_SWEEP_INTERVAL_MS,
    DEFAULT_IDLE_SWEEP_INTERVAL_MS,
    { min: 10 }
  )
  const maintenanceInitialDelayMs = parseStrictInt(
    'MEMORY_MAINTENANCE_INITIAL_DELAY_MS',
    env.MEMORY_MAINTENANCE_INITIAL_DELAY_MS,
    DEFAULT_MAINTENANCE_INITIAL_DELAY_MS,
    { min: 0 }
  )
  const hasExplicitMaintenanceIntervalOverride = Boolean(env.MEMORY_MAINTENANCE_INTERVAL_MS?.trim())
  const maintenanceIntervalMs = parseStrictInt(
    'MEMORY_MAINTENANCE_INTERVAL_MS',
    env.MEMORY_MAINTENANCE_INTERVAL_MS,
    DEFAULT_MAINTENANCE_INTERVAL_MS,
    { min: 10 }
  )

  const vectorMaxBytes = parseStrictInt(
    'MEMORY_VECTOR_CACHE_MAX_BYTES',
    env.MEMORY_VECTOR_CACHE_MAX_BYTES,
    DEFAULT_VECTOR_MAX_BYTES,
    { min: 0 }
  )
  const vectorIdleTtlMs = parseStrictInt(
    'MEMORY_VECTOR_CACHE_IDLE_TTL_MS',
    env.MEMORY_VECTOR_CACHE_IDLE_TTL_MS,
    DEFAULT_VECTOR_IDLE_TTL_MS,
    { min: 0 }
  )
  const maxOpenDbs = parseStrictInt(
    'MEMORY_DB_MAX_OPEN',
    env.MEMORY_DB_MAX_OPEN,
    DEFAULT_MAX_OPEN_DBS,
    { min: 1 }
  )
  const dbIdleTtlMs = parseStrictInt(
    'MEMORY_DB_IDLE_TTL_MS',
    env.MEMORY_DB_IDLE_TTL_MS,
    DEFAULT_DB_IDLE_TTL_MS,
    { min: 0 }
  )

  return {
    dataDir,
    teamEnabled: parseOptionalStrictBoolean('MEMORY_TEAM_ENABLED', env.MEMORY_TEAM_ENABLED) ?? false,
    ...(socketPath ? { socketPath } : {}),
    socketMode,
    host,
    port,
    ...(internalSecret ? { internalSecret } : {}),
    ...(openRouterApiKey ? { openRouterApiKey } : {}),
    openRouterBaseUrl,
    ...(openRouterProvider ? { openRouterProvider } : {}),
    ...(embeddingApiKey ? { embeddingApiKey } : {}),
    embeddingBaseUrl,
    embeddingModel,
    directEmbedding,
    ...(embeddingFallbackApiKey ? { embeddingFallbackApiKey } : {}),
    ...(embeddingFallbackBaseUrl ? { embeddingFallbackBaseUrl } : {}),
    ...(embeddingFallbackModel ? { embeddingFallbackModel } : {}),
    ...(embeddingFallbackProvider ? { embeddingFallbackProvider } : {}),
    ...(embeddingFallbackDirect !== undefined ? { embeddingFallbackDirect } : {}),
    embeddingHedgeDelayMs,
    aiProxyInternalUrl,
    memoryProxyApiKey,
    sessionIdleMs,
    idleSweepIntervalMs,
    maintenanceInitialDelayMs,
    maintenanceIntervalMs,
    hasExplicitMaintenanceIntervalOverride,
    vectorMaxBytes,
    vectorIdleTtlMs,
    maxOpenDbs,
    dbIdleTtlMs,
    openRouterTimeoutMs: DEFAULT_OPENROUTER_TIMEOUT_MS,
    llmTimeoutMs: DEFAULT_LLM_TIMEOUT_MS
  }
}

export function assertMandatoryInternalSecret(config: ProxyServerConfig): string {
  const secret = config.internalSecret?.trim()
  if (!secret) {
    throw new ProxyConfigError(
      'MEMORY_INTERNAL_SECRET is required and must be non-empty before starting proxy-server'
    )
  }
  return secret
}
