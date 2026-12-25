import type { TeamKnowledgeStore } from './team-store.js'
import {
  DAY_MS,
  HOUR_MS,
  formatTranscript,
  rateInjectedMemoriesCore,
  redactSecrets,
  systemClock,
  truncateTextWithMarker,
  withTimeout,
  type Clock,
  type CoreTranscriptEvent,
  type EmbeddingClient,
  type EmbeddingVector,
  type IdGenerator,
  type LlmCompletionRequest,
  type LlmCompletionResponse,
  type LlmTransport
} from '@claude-memory/core'
import { isAnthropicNonConversationObserveTurn } from './anthropic-parser.js'
import {
  DatabasePoolClosedError,
  validateNamespace,
  type NamespaceDbPool
} from './db.js'
import { NamespaceApiKeyRegistry } from './http-utils.js'
import { createScopedEmbedder } from './retrieval-service.js'
import {
  DEFAULT_EXTRACTION_MAX_TOKENS,
  extractSessionDelta,
  writeSessionUsefulness,
  type ExtractionDeltaOutcome,
  type FlushReason,
  type SessionExtractorLogger
} from './session-extractor.js'
import {
  buildCoreTranscript,
  extractEventsFromObservePayload,
  extractProjectMetaFromPayload,
  isCompactionPayload,
  measureEventsChars,
  safeParseRequestBody,
  type ObservePayload,
  type ObserveToolCallInput
} from './session-wire-mapper.js'
import {
  helpfulSummaryStyleForUser,
  normalizeNoticeUserId,
  peekPendingHelpfulNotice
} from './sqlite-helpful-notices.js'
import {
  SqliteSessionObserverStore,
  SqliteSettingsStore,
  createNamespaceAdapters
} from './store-adapter.js'
import { advanceCompactionEpochForSession } from './turn-injector.js'
import type { VectorIndexCache } from './vector-index.js'
import type { WireProvider } from './wire-types.js'
import {
  detectCompactionFromWire,
  detectPostCompactionFromWire,
  validSessionId,
  type CompactObserveSnapshot
} from './wire-utils.js'

export { DEFAULT_EXTRACTION_MAX_TOKENS }
export type { FlushReason, ObservePayload, ObserveToolCallInput }

export const DEFAULT_MAX_OBSERVE_QUEUE = 256
export const DEFAULT_OBSERVE_CONCURRENCY = 4
export const DEFAULT_SESSION_IDLE_MS = 15 * 60 * 1000
export const DEFAULT_IDLE_SWEEP_INTERVAL_MS = 60 * 1000
export const MARATHON_CHAR_THRESHOLD = 400_000
export const DEFAULT_MARATHON_COOLDOWN_MS = 30 * 60 * 1000
export const DEFAULT_EXTRACTION_FAILURE_BACKOFF_BASE_MS = 60 * 1000
export const DEFAULT_EXTRACTION_FAILURE_BACKOFF_MAX_MS = HOUR_MS
export const DEFAULT_MAX_FAILED_IDLE_RETENTION_MS = DAY_MS
export const DEFAULT_MAX_PREPARED_SNAPSHOTS = 512
export const DEFAULT_PREPARED_SNAPSHOT_TTL_MS = 5 * 60 * 1000
export const MAX_SNAPSHOT_CACHE_BYTES = 16 * 1024 * 1024
export const MAX_SNAPSHOT_NAMESPACE_BYTES = 4 * 1024 * 1024

const MAX_SESSION_API_KEYS = 4096
const MAX_CHUNKS_PER_FLUSH = 4
const MAX_HELPFUL_RATINGS_IN_FLIGHT = 2
const MAX_HELPFUL_RATING_CANDIDATES = 8
const HELPFUL_RATING_TIMEOUT_MS = 15_000
const HELPFUL_RATING_MAX_TOKENS = 800
const HELPFUL_RATING_TRANSCRIPT_CHARS = 48_000
const HELPFUL_RATING_TEXT_EVENT_CHARS = HELPFUL_RATING_TRANSCRIPT_CHARS / 4
const MID_SESSION_GUIDANCE = 'This session is ongoing. Credit a memory only for a specific beneficial outcome already demonstrated in the supplied evidence. Never credit plans, pending background work, or advice the user corrected or rejected in the follow-up prompt. Return [] if uncertain.'

export type SessionObserverLogger = SessionExtractorLogger

export interface SessionObserverOptions {
  teamStore?: TeamKnowledgeStore
  dbPool: NamespaceDbPool
  vectorCache: VectorIndexCache
  baseEmbedder: EmbeddingClient
  llm: LlmTransport
  defaultOpenRouterApiKey?: string
  apiKeyRegistry?: NamespaceApiKeyRegistry
  idleMs?: number
  sweepIntervalMs?: number
  maxQueueSize?: number
  concurrency?: number
  marathonCharThreshold?: number
  marathonCooldownMs?: number
  maxExtractionChunkChars?: number
  failureBackoffBaseMs?: number
  failureBackoffMaxMs?: number
  maxFailedIdleRetentionMs?: number
  maxPreparedSnapshots?: number
  preparedSnapshotTtlMs?: number
  maxSnapshotCacheBytes?: number
  maxSnapshotNamespaceBytes?: number
  clock?: Clock
  ids?: IdGenerator
  onNamespaceDirty?: (namespace: string) => void
  logger?: SessionObserverLogger
}

interface CachedPreparedSnapshot {
  namespace: string
  snapshot: CompactObserveSnapshot
  bytes: number
  createdAt: number
}

interface CachedSessionApiKey {
  userId: string
  apiKey: string
}

interface HelpfulRatingPrompt {
  namespace: string
  sessionId: string
  provider: WireProvider
  userId: string
  incomingPromptText: string
  promptArrivalMs: number
}

function clipHelpfulRatingEvent(event: CoreTranscriptEvent): CoreTranscriptEvent {
  if (!('text' in event)) return event
  const text = redactSecrets(event.text)
  if (text.length <= HELPFUL_RATING_TEXT_EVENT_CHARS) return { ...event, text }
  return {
    ...event,
    text: truncateTextWithMarker(text, HELPFUL_RATING_TEXT_EVENT_CHARS, {
      tailLength: HELPFUL_RATING_TEXT_EVENT_CHARS / 2
    })
  }
}

function normalizePromptForMatch(text: string): string {
  return redactSecrets(text).replace(/\s+/g, ' ').trim()
}

function selectHelpfulRatingCandidates<T extends { injectedAt: number }>(
  eligible: T[],
  limit: number
): T[] {
  const sorted = [...eligible].sort((a, b) => a.injectedAt - b.injectedAt)
  const selected: T[] = []
  let i = 0
  while (i < sorted.length) {
    const ts = sorted[i]!.injectedAt
    let end = i + 1
    while (end < sorted.length && sorted[end]!.injectedAt === ts) end += 1
    const groupSize = end - i
    if (selected.length > 0 && selected.length + groupSize > limit) break
    selected.push(...sorted.slice(i, Math.min(end, i + (limit - selected.length))))
    i = end
    if (selected.length >= limit) break
  }
  return selected
}

function buildHelpfulRatingTranscript(
  events: CoreTranscriptEvent[],
  candidates: readonly { injectedAt: number; prompt?: string }[],
  prompt: HelpfulRatingPrompt
) {
  const firstInjectedAt = candidates[0]?.injectedAt
  if (firstInjectedAt === undefined) return
  const boundary = events.findIndex(event => event.timestampMs !== undefined && event.timestampMs >= firstInjectedAt)
  if (boundary < 0) return
  const boundaryTs = events[boundary]!.timestampMs
  let groupEnd = boundary
  while (groupEnd + 1 < events.length && events[groupEnd + 1]!.timestampMs === boundaryTs) {
    groupEnd += 1
  }

  let start = boundary
  if (groupEnd > boundary) {
    // Imported history batches share one observation timestamp even when later
    // tool turns carry newer timestamps. Resolve the initiating prompt inside
    // that first qualifying timestamp group rather than defaulting to events[0].
    const storedPrompts = candidates
      .map(c => (typeof c.prompt === 'string' ? normalizePromptForMatch(c.prompt) : ''))
      .filter(p => p.length > 0)
    let matched = -1
    if (storedPrompts.length > 0) {
      for (let i = groupEnd; i >= boundary; i--) {
        const ev = events[i]!
        if (ev.type !== 'user' || !ev.text) continue
        const evText = normalizePromptForMatch(ev.text)
        if (storedPrompts.some(p => evText === p || evText.includes(p) || p.includes(evText))) {
          matched = i
          break
        }
      }
    }
    if (matched >= 0) {
      start = matched
    } else {
      let lastUserInGroup = -1
      for (let i = groupEnd; i >= boundary; i--) {
        if (events[i]!.type === 'user') {
          lastUserInGroup = i
          break
        }
      }
      if (lastUserInGroup >= 0) {
        start = lastUserInGroup
      } else {
        for (let i = boundary; i >= 0; i--) {
          if (events[i]!.type === 'user') {
            start = i
            break
          }
        }
      }
    }
  } else {
    for (let i = start; i >= 0; i--) {
      if (events[i]!.type === 'user') {
        start = i
        break
      }
    }
  }

  const initiating = events[start]?.type === 'user' ? clipHelpfulRatingEvent(events[start]!) : undefined
  const followUp = clipHelpfulRatingEvent({
    type: 'user', text: prompt.incomingPromptText, timestampMs: prompt.promptArrivalMs
  })
  const anchors = initiating ? [initiating, followUp] : [followUp]
  let remaining = HELPFUL_RATING_TRANSCRIPT_CHARS - formatTranscript(anchors, HELPFUL_RATING_TRANSCRIPT_CHARS).length
  const recent: CoreTranscriptEvent[] = []
  for (let i = events.length - 1; i >= start + (initiating ? 1 : 0); i--) {
    const event = clipHelpfulRatingEvent(events[i]!)
    const chars = formatTranscript([event], HELPFUL_RATING_TRANSCRIPT_CHARS).length
    if (chars === 0) continue
    if (chars + 2 > remaining) break
    recent.push(event)
    remaining -= chars + 2
  }
  if (!recent.some(event => event.type !== 'user')) return
  return buildCoreTranscript([...(initiating ? [initiating] : []), ...recent.reverse(), followUp])
}

function estimateSnapshotBytes(snapshot: CompactObserveSnapshot): number {
  const chars = Number.isFinite(snapshot.approxChars) && snapshot.approxChars > 0
    ? Math.trunc(snapshot.approxChars)
    : 32
  return Math.max(64, chars * 2)
}

const defaultIds: IdGenerator = {
  nextId: () => crypto.randomUUID()
}

const defaultLogger: SessionObserverLogger = {
  info: () => {},
  warn: (msg) => console.warn(`[proxy-server:observer] ${redactSecrets(msg)}`),
  error: (msg, meta) => console.error(`[proxy-server:observer] ${redactSecrets(msg)}`, meta ?? '')
}

function makeAbortError(signal: AbortSignal): Error {
  const reason = signal.reason
  if (reason instanceof Error) return reason
  if (typeof reason === 'string' && reason.length > 0) return new Error(reason)
  return new Error('SessionObserver aborted')
}

function combineAbortSignals(a?: AbortSignal, b?: AbortSignal): AbortSignal | undefined {
  if (!a) return b
  if (!b) return a
  if (typeof AbortSignal.any === 'function') {
    return AbortSignal.any([a, b])
  }
  const controller = new AbortController()
  const abortFrom = (source: AbortSignal): void => {
    if (!controller.signal.aborted) {
      controller.abort(source.reason)
    }
  }
  if (a.aborted) {
    abortFrom(a)
    return controller.signal
  }
  if (b.aborted) {
    abortFrom(b)
    return controller.signal
  }
  a.addEventListener('abort', () => abortFrom(a), { once: true })
  b.addEventListener('abort', () => abortFrom(b), { once: true })
  return controller.signal
}

async function raceWithAbortSignal<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) {
    void promise.catch(() => {})
    throw makeAbortError(signal)
  }
  return await new Promise<T>((resolve, reject) => {
    let settled = false
    const onAbort = (): void => {
      if (settled) return
      settled = true
      signal.removeEventListener('abort', onAbort)
      reject(makeAbortError(signal))
    }
    signal.addEventListener('abort', onAbort, { once: true })
    promise.then(
      value => {
        if (settled) return
        settled = true
        signal.removeEventListener('abort', onAbort)
        resolve(value)
      },
      err => {
        if (settled) return
        settled = true
        signal.removeEventListener('abort', onAbort)
        reject(err)
      }
    )
  })
}

export class SessionObserver {
  private readonly teamStore?: TeamKnowledgeStore
  private readonly dbPool: NamespaceDbPool
  private readonly vectorCache: VectorIndexCache
  private readonly baseEmbedder: EmbeddingClient
  private readonly llm: LlmTransport
  private readonly defaultOpenRouterApiKey?: string
  private readonly apiKeyRegistry: NamespaceApiKeyRegistry
  private readonly ownsApiKeyRegistry: boolean
  private readonly idleMs: number
  private readonly sweepIntervalMs: number
  private readonly maxQueueSize: number
  private readonly concurrency: number
  private readonly marathonCharThreshold: number
  private readonly marathonCooldownMs: number
  private readonly maxExtractionChunkChars?: number
  private readonly failureBackoffBaseMs: number
  private readonly failureBackoffMaxMs: number
  private readonly maxFailedIdleRetentionMs: number
  private readonly maxPreparedSnapshots: number
  private readonly preparedSnapshotTtlMs: number
  private readonly maxSnapshotCacheBytes: number
  private readonly maxSnapshotNamespaceBytes: number
  private readonly clock: Clock
  private readonly ids: IdGenerator
  private readonly onNamespaceDirty?: (namespace: string) => void
  private readonly logger: SessionObserverLogger

  private readonly queue: ObservePayload[] = []
  private readonly sessionLocks = new Map<string, Promise<void>>()
  private readonly activeExtractionsByNamespace = new Map<string, number>()
  private readonly pendingFlushCounts = new Map<string, number>()
  private readonly preFlushQueues = new Map<string, ObservePayload[]>()
  private readonly sessionApiKeys = new Map<string, CachedSessionApiKey>()
  private readonly lastMarathonRunAt = new Map<string, number>()
  private readonly trackedActiveNamespaces = new Set<string>()
  private readonly preparedSnapshots = new Map<string, CachedPreparedSnapshot>()
  private readonly preparedSnapshotNamespaceBytes = new Map<string, number>()
  private preparedSnapshotTotalBytes = 0
  private readonly activeWorkers = new Set<Promise<void>>()
  private readonly helpfulRatings = new Map<string, Promise<void>>()
  private shutdownController = new AbortController()
  private inFlightCount = 0
  private preDrainedCount = 0
  private pumpScheduled = false
  private isSweeping = false
  private sweepTimer: ReturnType<typeof setInterval> | null = null
  private stopped = false

  constructor(options: SessionObserverOptions) {
    this.teamStore = options.teamStore
    this.dbPool = options.dbPool
    this.vectorCache = options.vectorCache
    this.baseEmbedder = options.baseEmbedder
    this.llm = options.llm
    this.defaultOpenRouterApiKey = options.defaultOpenRouterApiKey?.trim() || undefined
    this.ownsApiKeyRegistry = !options.apiKeyRegistry
    this.apiKeyRegistry = options.apiKeyRegistry ?? new NamespaceApiKeyRegistry()
    this.idleMs = Math.max(1, Math.trunc(options.idleMs ?? DEFAULT_SESSION_IDLE_MS))
    this.sweepIntervalMs = Math.max(10, Math.trunc(options.sweepIntervalMs ?? DEFAULT_IDLE_SWEEP_INTERVAL_MS))
    this.maxQueueSize = Math.max(1, Math.trunc(options.maxQueueSize ?? DEFAULT_MAX_OBSERVE_QUEUE))
    this.concurrency = Math.max(1, Math.trunc(options.concurrency ?? DEFAULT_OBSERVE_CONCURRENCY))
    this.marathonCharThreshold = Math.max(1, Math.trunc(options.marathonCharThreshold ?? MARATHON_CHAR_THRESHOLD))
    this.marathonCooldownMs = Math.max(0, Math.trunc(options.marathonCooldownMs ?? DEFAULT_MARATHON_COOLDOWN_MS))
    this.maxExtractionChunkChars =
      options.maxExtractionChunkChars !== undefined
        ? Math.max(1, Math.trunc(options.maxExtractionChunkChars))
        : undefined
    this.failureBackoffBaseMs = Math.max(
      1,
      Math.trunc(options.failureBackoffBaseMs ?? DEFAULT_EXTRACTION_FAILURE_BACKOFF_BASE_MS)
    )
    this.failureBackoffMaxMs = Math.max(
      this.failureBackoffBaseMs,
      Math.trunc(options.failureBackoffMaxMs ?? DEFAULT_EXTRACTION_FAILURE_BACKOFF_MAX_MS)
    )
    this.maxFailedIdleRetentionMs = Math.max(
      1,
      Math.trunc(options.maxFailedIdleRetentionMs ?? DEFAULT_MAX_FAILED_IDLE_RETENTION_MS)
    )
    this.maxPreparedSnapshots = Math.max(
      1,
      Math.trunc(options.maxPreparedSnapshots ?? DEFAULT_MAX_PREPARED_SNAPSHOTS)
    )
    this.preparedSnapshotTtlMs = Math.max(
      1,
      Math.trunc(options.preparedSnapshotTtlMs ?? DEFAULT_PREPARED_SNAPSHOT_TTL_MS)
    )
    this.maxSnapshotCacheBytes = Math.max(
      64,
      Math.trunc(options.maxSnapshotCacheBytes ?? MAX_SNAPSHOT_CACHE_BYTES)
    )
    this.maxSnapshotNamespaceBytes = Math.max(
      64,
      Math.min(
        this.maxSnapshotCacheBytes,
        Math.trunc(options.maxSnapshotNamespaceBytes ?? MAX_SNAPSHOT_NAMESPACE_BYTES)
      )
    )
    this.clock = options.clock ?? systemClock
    this.ids = options.ids ?? defaultIds
    this.onNamespaceDirty = options.onNamespaceDirty
    this.logger = options.logger ?? defaultLogger
  }

  start(): void {
    if (this.stopped || this.sweepTimer) return
    this.sweepTimer = setInterval(() => {
      void this.sweepIdleSessions().catch(error => {
        this.logger.warn(`Idle sweep error: ${error instanceof Error ? error.message : String(error)}`)
      })
    }, this.sweepIntervalMs)
    this.sweepTimer.unref?.()
  }

  async stop(): Promise<void> {
    this.stopped = true
    if (!this.shutdownController.signal.aborted) {
      this.shutdownController.abort(new Error('SessionObserver stopped'))
    }
    if (this.sweepTimer) {
      clearInterval(this.sweepTimer)
      this.sweepTimer = null
    }

    while (this.activeWorkers.size > 0 || this.sessionLocks.size > 0 || this.queue.length > 0 || this.helpfulRatings.size > 0) {
      if (this.queue.length > 0 && this.activeWorkers.size < this.concurrency) {
        this.pumpQueue()
      }
      const workers = [...this.activeWorkers, ...this.helpfulRatings.values()]
      const locks = Array.from(this.sessionLocks.values())
      if (workers.length === 0 && locks.length === 0) break
      await Promise.allSettled([...workers, ...locks])
    }

    this.sessionApiKeys.clear()
    this.lastMarathonRunAt.clear()
    if (this.ownsApiKeyRegistry) {
      for (const ns of this.trackedActiveNamespaces) {
        this.apiKeyRegistry.clearNamespace(ns)
      }
    }
    this.trackedActiveNamespaces.clear()
    this.preparedSnapshots.clear()
    this.preparedSnapshotNamespaceBytes.clear()
    this.preparedSnapshotTotalBytes = 0
    this.activeExtractionsByNamespace.clear()
  }

  pendingCount(): number {
    return this.queue.length + this.inFlightCount + this.preDrainedCount
  }

  getInProgressExtractionCount(namespace: string): number {
    try {
      const validNs = validateNamespace(namespace)
      return this.activeExtractionsByNamespace.get(validNs) ?? 0
    } catch {
      return 0
    }
  }

  getPreparedSnapshotStats(): {
    count: number
    totalBytes: number
    namespaceBytes: Record<string, number>
  } {
    return {
      count: this.preparedSnapshots.size,
      totalBytes: this.preparedSnapshotTotalBytes,
      namespaceBytes: Object.fromEntries(this.preparedSnapshotNamespaceBytes.entries())
    }
  }

  private deletePreparedSnapshotEntry(id: string): void {
    const existing = this.preparedSnapshots.get(id)
    if (!existing) return
    this.preparedSnapshots.delete(id)
    this.preparedSnapshotTotalBytes = Math.max(0, this.preparedSnapshotTotalBytes - existing.bytes)
    const nextNsBytes = (this.preparedSnapshotNamespaceBytes.get(existing.namespace) ?? 0) - existing.bytes
    if (nextNsBytes <= 0) {
      this.preparedSnapshotNamespaceBytes.delete(existing.namespace)
    } else {
      this.preparedSnapshotNamespaceBytes.set(existing.namespace, nextNsBytes)
    }
  }

  /**
   * Cache a compact text-only prepared request snapshot behind an opaque ID so
   * `/v1/memory/observe` can omit multi-MB request bodies without losing the user
   * transcript or project attribution (Bug #7). Bounded by per-namespace and global
   * byte budgets with LRU eviction and TTL expiry.
   */
  putPreparedSnapshot(namespace: string, snapshot: CompactObserveSnapshot): string {
    const validNs = validateNamespace(namespace)
    const now = this.clock.now()
    this.pruneExpiredSnapshots(now)

    const bytes = estimateSnapshotBytes(snapshot)
    if (bytes > this.maxSnapshotNamespaceBytes || bytes > this.maxSnapshotCacheBytes) {
      return ''
    }

    // Evict this namespace's own oldest entries first so one noisy namespace cannot
    // exceed its per-namespace quota or push out another namespace's live snapshots.
    while (
      (this.preparedSnapshotNamespaceBytes.get(validNs) ?? 0) + bytes
      > this.maxSnapshotNamespaceBytes
    ) {
      let oldestForNs: string | undefined
      for (const [id, entry] of this.preparedSnapshots) {
        if (entry.namespace === validNs) {
          oldestForNs = id
          break
        }
      }
      if (oldestForNs === undefined) break
      this.deletePreparedSnapshotEntry(oldestForNs)
    }

    // Enforce global count and byte caps with LRU eviction.
    while (
      this.preparedSnapshots.size >= this.maxPreparedSnapshots
      || this.preparedSnapshotTotalBytes + bytes > this.maxSnapshotCacheBytes
    ) {
      const oldestKey = this.preparedSnapshots.keys().next().value
      if (oldestKey === undefined) break
      this.deletePreparedSnapshotEntry(oldestKey)
    }

    const snapshotId = this.ids.nextId()
    this.preparedSnapshots.set(snapshotId, {
      namespace: validNs,
      snapshot,
      bytes,
      createdAt: now
    })
    this.preparedSnapshotTotalBytes += bytes
    this.preparedSnapshotNamespaceBytes.set(
      validNs,
      (this.preparedSnapshotNamespaceBytes.get(validNs) ?? 0) + bytes
    )
    return snapshotId
  }

  /**
   * Consume (delete and return) a previously cached prepared snapshot if it exists,
   * is unexpired, and belongs strictly to `namespace`.
   */
  takePreparedSnapshot(namespace: string, snapshotId: string): CompactObserveSnapshot | null {
    if (!snapshotId || typeof snapshotId !== 'string') return null
    let validNs: string
    try {
      validNs = validateNamespace(namespace)
    } catch {
      return null
    }
    const entry = this.preparedSnapshots.get(snapshotId)
    if (!entry) return null
    const now = this.clock.now()
    if (now - entry.createdAt > this.preparedSnapshotTtlMs) {
      this.deletePreparedSnapshotEntry(snapshotId)
      return null
    }
    if (entry.namespace !== validNs) {
      return null
    }
    this.deletePreparedSnapshotEntry(snapshotId)
    return entry.snapshot
  }

  private peekPayloadSnapshot(namespace: string, payload: ObservePayload): CompactObserveSnapshot | null {
    if (!payload.snapshotId) return null
    let validNs: string
    try {
      validNs = validateNamespace(namespace)
    } catch {
      return null
    }
    const entry = this.preparedSnapshots.get(payload.snapshotId)
    if (!entry) return null
    if (this.clock.now() - entry.createdAt > this.preparedSnapshotTtlMs) {
      this.deletePreparedSnapshotEntry(payload.snapshotId)
      return null
    }
    if (entry.namespace !== validNs) return null
    return entry.snapshot.provider === payload.provider && entry.snapshot.sessionId === payload.sessionId
      ? entry.snapshot
      : null
  }

  private takePayloadSnapshot(namespace: string, payload: ObservePayload): CompactObserveSnapshot | null {
    if (!payload.snapshotId) return null
    const snapshot = this.takePreparedSnapshot(namespace, payload.snapshotId)
    return snapshot?.provider === payload.provider && snapshot.sessionId === payload.sessionId ? snapshot : null
  }

  private isCompactionPayloadWithSnapshot(
    payload: ObservePayload,
    snapshot: CompactObserveSnapshot | null
  ): boolean {
    return snapshot?.compactionEpoch !== undefined || isCompactionPayload(payload)
  }

  private pruneExpiredSnapshots(now: number): void {
    for (const [id, entry] of this.preparedSnapshots) {
      if (now - entry.createdAt > this.preparedSnapshotTtlMs) {
        this.deletePreparedSnapshotEntry(id)
      }
    }
  }

  getNamespaceApiKey(namespace: string): string | undefined {
    try {
      return this.apiKeyRegistry.resolveForNamespace(validateNamespace(namespace))
    } catch {
      return undefined
    }
  }

  setNamespaceApiKey(namespace: string, openRouterApiKey?: string, userId = 'anonymous'): void {
    const validNs = validateNamespace(namespace)
    const uid = userId.trim() || 'anonymous'
    const trimmed = openRouterApiKey?.trim()
    if (trimmed && trimmed !== this.defaultOpenRouterApiKey) {
      this.apiKeyRegistry.setUserKey(validNs, uid, trimmed)
    } else if (!trimmed) {
      this.clearNamespaceApiKey(validNs, uid)
    }
  }

  clearNamespaceApiKey(namespace: string, userId?: string): void {
    const validNs = validateNamespace(namespace)
    const prefix = `${validNs}\0`
    if (userId !== undefined) {
      const uid = userId.trim() || 'anonymous'
      this.apiKeyRegistry.clearUserKey(validNs, uid)
      for (const [key, entry] of this.sessionApiKeys.entries()) {
        if (key.startsWith(prefix) && entry.userId === uid) {
          this.sessionApiKeys.delete(key)
        }
      }
      return
    }
    this.apiKeyRegistry.clearNamespace(validNs)
    for (const key of this.sessionApiKeys.keys()) {
      if (key.startsWith(prefix)) {
        this.sessionApiKeys.delete(key)
      }
    }
  }

  private cacheSessionApiKey(
    namespace: string,
    sessionId: string,
    apiKey: string | undefined,
    provider?: WireProvider,
    userId = 'anonymous'
  ): void {
    const trimmed = apiKey?.trim()
    if (!trimmed || trimmed === this.defaultOpenRouterApiKey) return
    const uid = userId.trim() || 'anonymous'

    const sessionKey = provider
      ? `${namespace}\0${provider}\0${sessionId}`
      : `${namespace}\0${sessionId}`

    if (this.sessionApiKeys.has(sessionKey)) {
      this.sessionApiKeys.delete(sessionKey)
    } else if (this.sessionApiKeys.size >= MAX_SESSION_API_KEYS) {
      const oldestKey = this.sessionApiKeys.keys().next().value
      if (oldestKey !== undefined) {
        this.sessionApiKeys.delete(oldestKey)
      }
    }
    this.sessionApiKeys.set(sessionKey, { userId: uid, apiKey: trimmed })
    this.apiKeyRegistry.setUserKey(namespace, uid, trimmed)
  }

  enqueue(payload: ObservePayload): boolean {
    if (this.stopped) return false
    if (!payload || !validSessionId(payload.sessionId)) return false

    let namespace: string
    try {
      namespace = validateNamespace(payload.namespace)
    } catch {
      return false
    }

    if (this.queue.length >= this.maxQueueSize) {
      return false
    }

    this.trackedActiveNamespaces.add(namespace)
    const userId = payload.userId?.trim() || 'anonymous'

    let sanitizedKey: string | undefined
    if (payload.hasOpenRouterKey === false) {
      this.clearNamespaceApiKey(namespace, userId)
    } else {
      const trimmed = payload.openRouterApiKey?.trim()
      if (trimmed && trimmed !== this.defaultOpenRouterApiKey) {
        this.cacheSessionApiKey(namespace, payload.sessionId, trimmed, payload.provider, userId)
        sanitizedKey = trimmed
      }
    }

    const requestBody = payload.provider === 'google'
      ? safeParseRequestBody(payload.requestBody) ?? undefined
      : payload.requestBody
    const queuedPayload: ObservePayload = {
      provider: payload.provider,
      path: payload.path,
      sessionId: payload.sessionId,
      namespace,
      ...(payload.userId ? { userId } : {}),
      ...(payload.headers ? { headers: payload.headers } : {}),
      ...(sanitizedKey ? { openRouterApiKey: sanitizedKey } : {}),
      ...(payload.hasOpenRouterKey !== undefined ? { hasOpenRouterKey: payload.hasOpenRouterKey } : {}),
      ...(payload.isCompaction ? { isCompaction: true } : {}),
      ...(payload.snapshotId ? { snapshotId: payload.snapshotId } : {}),
      ...(requestBody !== undefined ? { requestBody } : {}),
      ...(payload.assistantText !== undefined ? { assistantText: payload.assistantText } : {}),
      ...(payload.toolCalls !== undefined ? { toolCalls: payload.toolCalls } : {})
    }

    this.queue.push(queuedPayload)
    this.schedulePump()
    return true
  }

  async flushSession(
    namespace: string,
    sessionId: string,
    reason: FlushReason,
    options: {
      openRouterApiKey?: string
      hasOpenRouterKey?: boolean
      userId?: string
      provider?: WireProvider
      sourceCompactionEpoch?: number
    } = {}
  ): Promise<void> {
    if (this.stopped || this.dbPool.isClosed()) return
    const validNs = validateNamespace(namespace)
    if (!validSessionId(sessionId)) return
    this.trackedActiveNamespaces.add(validNs)
    const userId = options.userId?.trim() || 'anonymous'

    let explicitUserKey: string | undefined
    if (options.hasOpenRouterKey === false) {
      this.clearNamespaceApiKey(validNs, userId)
    } else if (options.openRouterApiKey?.trim()) {
      const trimmed = options.openRouterApiKey.trim()
      if (trimmed !== this.defaultOpenRouterApiKey) {
        this.cacheSessionApiKey(validNs, sessionId, trimmed, options.provider, userId)
        explicitUserKey = trimmed
      }
    }

    await this.withPendingFlushLock(validNs, sessionId, async combined => {
      if (this.dbPool.isClosed()) return
      const observerStore = new SqliteSessionObserverStore({
        namespace: validNs,
        dbPool: this.dbPool,
        clock: this.clock
      })
      await this.drainPayloadsListUnlocked(validNs, sessionId, observerStore, combined)
      if (this.stopped || this.dbPool.isClosed()) return
      if (options.provider) {
        const targetProvider =
          reason === 'compaction'
            ? (this.resolveCompactionTargetProvider(observerStore, sessionId, options.provider, true) ?? options.provider)
            : options.provider
        await this.extractSessionChunksUnlocked(
          validNs,
          sessionId,
          reason,
          explicitUserKey,
          targetProvider,
          undefined,
          options.sourceCompactionEpoch
        )
      } else {
        const providers = observerStore.listSessionProviders(sessionId)
        for (const provider of providers) {
          if (this.stopped || this.dbPool.isClosed()) break
          await this.extractSessionChunksUnlocked(
            validNs,
            sessionId,
            reason,
            explicitUserKey,
            provider,
            undefined,
            options.sourceCompactionEpoch
          )
        }
      }
    })
  }

  async scheduleHelpfulRating(params: HelpfulRatingPrompt): Promise<void> {
    if (this.stopped || this.dbPool.isClosed() || !this.llm) return
    const { namespace, sessionId, provider } = params
    const key = `${namespace}\0${provider}\0${sessionId}`
    if (this.helpfulRatings.has(key) || this.helpfulRatings.size >= MAX_HELPFUL_RATINGS_IN_FLIGHT) return

    const rating = this.rateHelpfulMemories(params).catch(error => {
      if (!this.stopped && !this.dbPool.isClosed()) {
        this.logger.warn(`Mid-session usefulness rating error: ${error instanceof Error ? error.message : String(error)}`)
      }
    })
    this.helpfulRatings.set(key, rating)
    try {
      await rating
    } finally {
      this.helpfulRatings.delete(key)
    }
  }

  private async rateHelpfulMemories(params: HelpfulRatingPrompt): Promise<void> {
    const { namespace, sessionId, provider, userId, promptArrivalMs } = params
    const { dbPool, vectorCache, clock } = this
    const adapters = createNamespaceAdapters({ namespace, dbPool, vectorCache, provider, clock })
    const persisted = adapters.settingsStore.loadSettings()
    if (!persisted.autoExtract) return
    const observerStore = new SqliteSessionObserverStore({ namespace, dbPool, clock })

    const batch = await this.withPendingFlushLock(namespace, sessionId, async queued => {
      if (dbPool.isClosed()) return
      await this.drainPayloadsListUnlocked(namespace, sessionId, observerStore, queued, { triggerExtractions: true })
      if (this.stopped || dbPool.isClosed()) return

      const session = observerStore.loadSession(sessionId, provider)
      if (!session || normalizeNoticeUserId(session.userId) !== userId) return
      if (peekPendingHelpfulNotice(dbPool.getDb(namespace), params, clock.now())) return

      const rated = new Set(session.ratedMemoryIds)
      const eligible = session.injectedMemories.filter(mem =>
        !rated.has(mem.id)
        && !mem.refusalExcluded
        && mem.injectedAt > session.helpfulRatedThrough
        && mem.injectedAt < promptArrivalMs
      )
      const candidates = selectHelpfulRatingCandidates(eligible, MAX_HELPFUL_RATING_CANDIDATES)
      if (candidates.length === 0) return

      const nextCursor = candidates.at(-1)!.injectedAt
      const transcript = buildHelpfulRatingTranscript(session.events, candidates, params)
      if (!transcript) {
        observerStore.advanceHelpfulRatedThrough(sessionId, provider, nextCursor)
        return
      }
      return { candidates, nextCursor, transcript }
    })
    if (!batch || this.stopped || dbPool.isClosed()) return

    // Let observation and extraction proceed while the model evaluates the snapshot.
    const outcome = await withTimeout(
      signal => rateInjectedMemoriesCore(batch.transcript, batch.candidates, {
        // Sonnet's auto tool choice normally adds thinking headroom to maxTokens.
        llm: this.createAbortAwareLlm(signal, HELPFUL_RATING_MAX_TOKENS),
        model: persisted.settings.maintenanceModel,
        maxTokens: HELPFUL_RATING_MAX_TOKENS,
        maxTranscriptChars: HELPFUL_RATING_TRANSCRIPT_CHARS,
        maxPromptTooLongRetries: 0,
        extraSystemGuidance: MID_SESSION_GUIDANCE,
        helpfulSummaryStyle: helpfulSummaryStyleForUser(dbPool.getDb(namespace), userId),
        clock,
        tokenUsage: adapters.tokenUsage,
        sessionId,
        runId: this.ids.nextId()
      }),
      { timeoutMs: HELPFUL_RATING_TIMEOUT_MS, signal: this.shutdownController.signal }
    )
    if (!outcome.completed) return
    const rating = outcome.value

    await this.withSessionLock(namespace, sessionId, async () => {
      if (this.stopped || dbPool.isClosed()) return
      const latest = observerStore.loadSession(sessionId, provider)
      if (!latest || normalizeNoticeUserId(latest.userId) !== userId) return

      observerStore.advanceHelpfulRatedThrough(sessionId, provider, batch.nextCursor)
      if (!rating.rated || rating.hadUnknownIds || rating.truncated) return
      const excludedIds = new Set(latest.ratedMemoryIds)
      for (const memory of latest.injectedMemories) {
        if (memory.refusalExcluded) excludedIds.add(memory.id)
      }
      const rawHelpfulIds = new Set(rating.helpfulIds)
      const helpfulIds = new Set(rating.helpfulIds.filter(id => !excludedIds.has(id)))
      if (helpfulIds.size === 0) return
      // Suppress a model-generated summary when concurrent rating already claimed
      // part of the set it describes, avoiding duplicate credit in the notice.
      const summary = helpfulIds.size === rawHelpfulIds.size ? rating.helpfulSummary : undefined

      await writeSessionUsefulness({
        teamStore: this.teamStore,
        db: dbPool.getDb(namespace),
        store: adapters.store,
        observerStore,
        session: latest,
        candidates: batch.candidates,
        helpfulIds,
        ...(summary ? { helpfulSummary: summary } : {}),
        ratedAt: clock.now(),
        logger: this.logger
      })
    })
  }

  async sweepIdleSessions(nowMs?: number): Promise<number> {
    if (this.stopped || this.dbPool.isClosed() || this.isSweeping) return 0
    this.isSweeping = true
    try {
      const now = nowMs ?? this.clock.now()
      const cutoff = now - this.idleMs
      this.pruneExpiredSnapshots(now)

      // Bug #8: Only sweep already-open namespaces and namespaces that observed active
      // sessions — NEVER scan disk and open closed/idle namespace DBs every minute, and
      // NEVER refresh dbPool's lastUsedAt/LRU order on already-open DBs that have no idle work.
      const openNamespaces = new Set<string>(this.dbPool.listOpenNamespaces())
      const namespaces = Array.from(
        new Set<string>([...openNamespaces, ...this.trackedActiveNamespaces])
      )
      let prunedCount = 0

      for (const ns of namespaces) {
        if (this.stopped || this.dbPool.isClosed()) break
        const isOpen = openNamespaces.has(ns)
        let idleList: Array<{ sessionId: string; provider: WireProvider; lastSeenAt: number }> = []
        try {
          const observerStore = new SqliteSessionObserverStore({
            namespace: ns,
            dbPool: this.dbPool,
            clock: this.clock
          })
          idleList = observerStore.listIdleSessions(cutoff, {
            nowMs: now,
            maxFailedRetentionMs: this.maxFailedIdleRetentionMs,
            peekOnly: isOpen
          })
        } catch {
          continue
        }

        for (const item of idleList) {
          if (this.stopped || this.dbPool.isClosed()) break
          await this.withPendingFlushLock(ns, item.sessionId, async combined => {
            if (this.stopped || this.dbPool.isClosed()) return
            const observerStore = new SqliteSessionObserverStore({
              namespace: ns,
              dbPool: this.dbPool,
              clock: this.clock
            })
            await this.drainPayloadsListUnlocked(ns, item.sessionId, observerStore, combined)
            if (this.stopped || this.dbPool.isClosed()) return

            const session = observerStore.loadSession(item.sessionId, item.provider)
            if (!session || session.lastSeenAt > cutoff) {
              return
            }

            const outcome = await this.extractSessionChunksUnlocked(
              ns,
              item.sessionId,
              'idle',
              undefined,
              item.provider,
              now
            )

            if (this.stopped || this.dbPool.isClosed()) return

            const latest = observerStore.loadSession(item.sessionId, item.provider)
            if (!latest || latest.lastSeenAt > cutoff) {
              return
            }

            if (outcome.failed) {
              // Bug #3b: Persist exponential backoff (recorded once by extractSessionDelta);
              // only prune once 24h retention expires.
              const backoff =
                outcome.backoff !== undefined
                  ? outcome.backoff
                  : observerStore.recordExtractionFailureWithBackoff(
                      item.sessionId,
                      item.provider,
                      {
                        nowMs: now,
                        baseBackoffMs: this.failureBackoffBaseMs,
                        maxBackoffMs: this.failureBackoffMaxMs,
                        maxRetentionMs: this.maxFailedIdleRetentionMs
                      }
                    )
              if (!backoff || !backoff.retentionExpired) {
                return
              }
            } else if (outcome.hasMore || outcome.retrievalCountsPending) {
              // Keep unfinished extraction or retrieval accounting eligible for the next sweep.
              return
            } else {
              observerStore.clearExtractionFailure(item.sessionId, item.provider)
            }

            // Bug #3a & #8: Prune idle session events while retaining watermark & suppression state.
            if (observerStore.pruneIdleSessionRetainingWatermark(item.sessionId, latest.lastSeenAt, item.provider)) {
              prunedCount += 1
              const sessionKey = `${ns}\0${item.provider}\0${item.sessionId}`
              this.sessionApiKeys.delete(sessionKey)
              this.lastMarathonRunAt.delete(sessionKey)
              if (observerStore.listSessionProviders(item.sessionId).length === 0) {
                this.sessionApiKeys.delete(`${ns}\0${item.sessionId}`)
              }
            }
          })
        }

        // Drop tracked namespace once it has zero unpruned active sessions so future
        // sweeps never reopen it after DB pool idle eviction (and peek without touching LRU).
        if (this.trackedActiveNamespaces.has(ns) && !this.stopped && !this.dbPool.isClosed()) {
          try {
            const observerStore = new SqliteSessionObserverStore({
              namespace: ns,
              dbPool: this.dbPool,
              clock: this.clock
            })
            const stillOpen = this.dbPool.hasOpenDb(ns)
            if (
              observerStore.listIdleSessions(Number.MAX_SAFE_INTEGER, { peekOnly: stillOpen }).length === 0
            ) {
              this.trackedActiveNamespaces.delete(ns)
            }
          } catch {
            // ignore cleanup errors
          }
        }
      }

      return prunedCount
    } finally {
      this.isSweeping = false
    }
  }

  private resolveCompactionTargetProvider(
    observerStore: SqliteSessionObserverStore,
    sessionId: string,
    preferredProvider: WireProvider,
    fallbackToPreferred = false
  ): WireProvider | undefined {
    const direct = observerStore.loadSession(sessionId, preferredProvider)
    if (preferredProvider === 'google') return direct?.provider ?? (fallbackToPreferred ? preferredProvider : undefined)
    if (direct && (direct.events.length > 0 || direct.injectedMemories.length > 0)) {
      return preferredProvider
    }
    for (const candidateProvider of observerStore.listSessionProviders(sessionId)) {
      if (candidateProvider === preferredProvider || candidateProvider === 'google') continue
      const candidate = observerStore.loadSession(sessionId, candidateProvider)
      if (candidate && (candidate.events.length > 0 || candidate.injectedMemories.length > 0)) {
        return candidateProvider
      }
    }
    return direct?.provider ?? (fallbackToPreferred ? preferredProvider : undefined)
  }

  private createAbortAwareLlm(abortSignal = this.shutdownController.signal, maxTokens = Infinity): LlmTransport {
    const baseLlm = this.llm
    return {
      complete(req: LlmCompletionRequest): Promise<LlmCompletionResponse> {
        if (abortSignal.aborted) {
          return Promise.reject(makeAbortError(abortSignal))
        }
        const signal = combineAbortSignals(req.signal, abortSignal) ?? abortSignal
        const pending = baseLlm.complete({ ...req, signal, maxTokens: Math.min(req.maxTokens, maxTokens) })
        return raceWithAbortSignal(pending, signal)
      }
    }
  }

  private createAbortAwareEmbedder(apiKey?: string): EmbeddingClient {
    const shutdownSignal = this.shutdownController.signal
    const scoped = createScopedEmbedder(this.baseEmbedder, apiKey)
    return {
      dimensions: scoped.dimensions,
      embed(
        texts: string[],
        options?: { apiKey?: string; signal?: AbortSignal; timeoutMs?: number }
      ): Promise<EmbeddingVector[]> {
        if (shutdownSignal.aborted) {
          return Promise.reject(makeAbortError(shutdownSignal))
        }
        const signal = combineAbortSignals(options?.signal, shutdownSignal)
        const pending = scoped.embed(texts, {
          ...(options ?? {}),
          ...(signal ? { signal } : {})
        })
        return raceWithAbortSignal(pending, shutdownSignal)
      }
    }
  }

  private schedulePump(): void {
    if (this.pumpScheduled) return
    this.pumpScheduled = true
    setTimeout(() => {
      this.pumpScheduled = false
      this.pumpQueue()
    }, 0)
  }

  private pumpQueue(): void {
    while (this.queue.length > 0 && this.activeWorkers.size < this.concurrency) {
      const idx = this.queue.findIndex(candidate => {
        const lockKey = `${candidate.namespace}\0${candidate.sessionId}`
        return (
          (this.pendingFlushCounts.get(lockKey) ?? 0) === 0
          && !this.sessionLocks.has(lockKey)
        )
      })
      if (idx === -1) break
      const [item] = this.queue.splice(idx, 1)
      if (!item) break
      this.inFlightCount += 1
      const worker = this.processPayload(item)
        .catch(error => {
          if (error instanceof DatabasePoolClosedError) return
          this.logger.warn(`Observe worker error: ${error instanceof Error ? error.message : String(error)}`)
        })
        .finally(() => {
          this.inFlightCount = Math.max(0, this.inFlightCount - 1)
          this.activeWorkers.delete(worker)
          if (this.queue.length > 0) {
            this.pumpQueue()
          }
        })
      this.activeWorkers.add(worker)
    }
  }

  private incrementPendingFlush(lockKey: string): void {
    this.pendingFlushCounts.set(lockKey, (this.pendingFlushCounts.get(lockKey) ?? 0) + 1)
  }

  private decrementPendingFlush(lockKey: string): void {
    const count = this.pendingFlushCounts.get(lockKey) ?? 0
    if (count <= 1) {
      this.pendingFlushCounts.delete(lockKey)
    } else {
      this.pendingFlushCounts.set(lockKey, count - 1)
    }
  }

  private async withPendingFlushLock<T>(
    namespace: string,
    sessionId: string,
    fn: (queuedPayloads: ObservePayload[]) => Promise<T>
  ): Promise<T> {
    const lockKey = `${namespace}\0${sessionId}`
    this.incrementPendingFlush(lockKey)
    const preDrained = this.dequeueMatchingPayloads(namespace, sessionId)
    if (preDrained.length > 0) {
      const existing = this.preFlushQueues.get(lockKey)
      if (existing) {
        existing.push(...preDrained)
      } else {
        this.preFlushQueues.set(lockKey, preDrained)
      }
      this.preDrainedCount += preDrained.length
    }

    let releasedInLock = false
    try {
      return await this.withSessionLock(namespace, sessionId, async () => {
        const fromPreFlush = this.preFlushQueues.get(lockKey) ?? []
        if (fromPreFlush.length > 0) {
          this.preFlushQueues.delete(lockKey)
        }
        try {
          const moreQueued = this.dequeueMatchingPayloads(namespace, sessionId)
          const combined =
            fromPreFlush.length > 0 && moreQueued.length > 0
              ? [...fromPreFlush, ...moreQueued]
              : fromPreFlush.length > 0
                ? fromPreFlush
                : moreQueued
          return await fn(combined)
        } finally {
          if (fromPreFlush.length > 0) {
            this.preDrainedCount = Math.max(0, this.preDrainedCount - fromPreFlush.length)
          }
          this.decrementPendingFlush(lockKey)
          releasedInLock = true
        }
      })
    } finally {
      if (!releasedInLock) {
        if ((this.pendingFlushCounts.get(lockKey) ?? 0) <= 1) {
          const remaining = this.preFlushQueues.get(lockKey)
          if (remaining && remaining.length > 0) {
            this.preDrainedCount = Math.max(0, this.preDrainedCount - remaining.length)
          }
          this.preFlushQueues.delete(lockKey)
        }
        this.decrementPendingFlush(lockKey)
      }
      if (this.queue.length > 0 && !this.stopped) {
        this.schedulePump()
      }
    }
  }

  private async withSessionLock<T>(
    namespace: string,
    sessionId: string,
    fn: () => Promise<T>
  ): Promise<T> {
    const key = `${namespace}\0${sessionId}`
    const prev = this.sessionLocks.get(key) ?? Promise.resolve()
    let release!: () => void
    const next = new Promise<void>(resolve => {
      release = resolve
    })
    const tail = prev.then(() => next, () => next)
    this.sessionLocks.set(key, tail)

    await prev.catch(() => {})
    try {
      return await fn()
    } finally {
      release()
      if (this.sessionLocks.get(key) === tail) {
        this.sessionLocks.delete(key)
        if (this.queue.length > 0 && !this.stopped) {
          this.schedulePump()
        }
      }
    }
  }

  private dequeueMatchingPayloads(namespace: string, sessionId: string): ObservePayload[] {
    if (this.queue.length === 0) return []
    const matched: ObservePayload[] = []
    let writeIdx = 0
    for (let i = 0; i < this.queue.length; i += 1) {
      const item = this.queue[i]!
      if (item.namespace === namespace && item.sessionId === sessionId) {
        matched.push(item)
      } else {
        this.queue[writeIdx] = item
        writeIdx += 1
      }
    }
    this.queue.length = writeIdx
    return matched
  }

  private appendObservedPayloadToSession(
    observerStore: SqliteSessionObserverStore,
    payload: ObservePayload,
    now: number,
    snapshot: CompactObserveSnapshot | null
  ) {
    if (snapshot?.skipObserve) {
      return null
    }

    // Skip Claude Code internal helper turns (WebSearch, suggestion mode, away recap) so
    // they never append synthetic turns or disturb the parent session's ingest cursor.
    if (payload.provider === 'anthropic') {
      const body = snapshot ? snapshot.requestBody : safeParseRequestBody(payload.requestBody)
      if (body && Array.isArray(body.messages) && isAnthropicNonConversationObserveTurn(body.messages)) {
        return null
      }
    }

    // Bug #3c: Skip transcript persistence completely when autoExtract is disabled.
    const persisted = new SqliteSettingsStore({
      namespace: observerStore.namespace,
      dbPool: this.dbPool,
      clock: this.clock
    }).loadSettings()
    if (!persisted.autoExtract) {
      return null
    }

    const existing = observerStore.loadSession(payload.sessionId, payload.provider)
    const existingCount = existing?.events.length ?? 0
    const lastEventWasAssistantOrToolCall = existing?.lastEventWasResponse === true

    // Bug #3a: Check persisted watermark when events are empty (after idle prune)
    // so resuming after a 15-minute pause never re-ingests/re-extracts full history.
    let hasPriorWatermark = (existing?.extractedHighWater ?? 0) > 0
    if (existingCount === 0 && !hasPriorWatermark) {
      const watermark = observerStore.getSessionWatermark(payload.sessionId, payload.provider)
      hasPriorWatermark = (watermark?.extractedHighWater ?? 0) > 0
    }

    const delta = extractEventsFromObservePayload(payload, {
      existingEventCount: existingCount,
      hasPriorWatermark,
      lastIngestedMsgCount: existing?.lastIngestedMsgCount ?? 0,
      lastIngestedTailHash: existing?.lastIngestedTailHash ?? '',
      lastEventWasAssistantOrToolCall,
      nowMs: now,
      snapshot
    })

    return observerStore.appendEvents({
      sessionId: payload.sessionId,
      provider: payload.provider,
      userId: payload.userId,
      project: delta.project,
      cwd: delta.cwd,
      events: delta.events,
      ...(delta.ingestCursor ? { ingestCursor: delta.ingestCursor } : {}),
      ...(delta.lastEventWasResponse !== undefined
        ? { lastEventWasResponse: delta.lastEventWasResponse }
        : {}),
      nowMs: now
    })
  }

  private async handleCompactionPayloadUnlocked(
    namespace: string,
    sessionId: string,
    payload: ObservePayload,
    observerStore: SqliteSessionObserverStore,
    shouldExtract: boolean,
    snapshot: CompactObserveSnapshot | null
  ): Promise<void> {
    if (this.dbPool.isClosed()) return
    const targetProvider = this.resolveCompactionTargetProvider(
      observerStore,
      sessionId,
      payload.provider,
      true
    )!
    const meta = extractProjectMetaFromPayload(payload, snapshot)

    let compactionSourceEpoch: number | undefined
    // Prompt-detected compactions (Google and headerless inline Anthropic) require a correlated
    // prepared snapshot (for CAS expectedEpoch) and completed summary text so partial streams or
    // delayed raw fallbacks cannot prematurely break retry cache hits or double-bump the epoch.
    const isHeaderlessAnthropicCompaction =
      payload.provider === 'anthropic'
      && payload.isCompaction !== true
      && !detectCompactionFromWire(payload.path, payload.headers)
    const canAdvanceEpoch =
      payload.provider === 'google'
        ? Boolean(payload.assistantText?.trim() && snapshot?.compactionEpoch !== undefined)
        : isHeaderlessAnthropicCompaction
          ? Boolean(
              snapshot?.compactionEpoch !== undefined
              && /<\/summary>/i.test(payload.assistantText ?? '')
            )
          : true
    if (canAdvanceEpoch) {
      const advanced = advanceCompactionEpochForSession(this.dbPool.getDb(namespace), {
        sessionId,
        provider: targetProvider,
        now: this.clock.now(),
        ...(snapshot?.compactionEpoch !== undefined ? { expectedEpoch: snapshot.compactionEpoch } : {}),
        ...(meta.cwd ? { cwd: meta.cwd } : {}),
        ...(meta.project ? { project: meta.project } : {})
      })
      compactionSourceEpoch = advanced.previousEpoch
    }

    if (shouldExtract && !this.stopped && !this.shutdownController.signal.aborted) {
      await this.extractSessionDeltaUnlocked(
        namespace,
        sessionId,
        'compaction',
        payload.openRouterApiKey,
        targetProvider,
        undefined,
        compactionSourceEpoch
      )
    }
  }

  private async processSinglePayloadUnlocked(
    namespace: string,
    sessionId: string,
    payload: ObservePayload,
    observerStore: SqliteSessionObserverStore,
    options: { triggerCompaction: boolean; triggerMarathon: boolean }
  ): Promise<void> {
    if (this.dbPool.isClosed()) return
    const headers = payload.headers ?? {}
    const snapshot = this.takePayloadSnapshot(namespace, payload)
    if (snapshot?.skipObserve) {
      return
    }
    if (this.isCompactionPayloadWithSnapshot(payload, snapshot)) {
      await this.handleCompactionPayloadUnlocked(
        namespace,
        sessionId,
        payload,
        observerStore,
        options.triggerCompaction,
        snapshot
      )
      return
    }

    if (detectPostCompactionFromWire(headers) && !this.stopped) {
      await this.extractSessionDeltaUnlocked(
        namespace,
        sessionId,
        'compaction',
        payload.openRouterApiKey,
        payload.provider
      )
    }

    const now = this.clock.now()
    const updated = this.appendObservedPayloadToSession(observerStore, payload, now, snapshot)
    if (!options.triggerMarathon || !updated || this.stopped || this.shutdownController.signal.aborted) {
      return
    }

    // Respect persisted failure backoff cooldown before triggering marathon extraction.
    if (updated.nextRetryAt !== null && updated.nextRetryAt > now) {
      return
    }

    const unextractedSlice = updated.events.slice(updated.lastExtractedEventIdx)
    const unextractedChars = measureEventsChars(unextractedSlice)
    if (unextractedChars > this.marathonCharThreshold) {
      const marathonKey = `${namespace}\0${payload.provider}\0${payload.sessionId}`
      const lastMarathonAt = this.lastMarathonRunAt.get(marathonKey)
      const cooldownElapsed =
        this.marathonCooldownMs === 0
        || lastMarathonAt === undefined
        || now - lastMarathonAt >= this.marathonCooldownMs
      if (!cooldownElapsed) {
        return
      }
      const outcome = await this.extractSessionDeltaUnlocked(
        namespace,
        payload.sessionId,
        'marathon',
        payload.openRouterApiKey,
        payload.provider,
        now
      )
      if (outcome.ok && !outcome.skipped) {
        this.recordMarathonRunAt(marathonKey, this.clock.now())
      }
    }
  }

  private async drainPayloadsListUnlocked(
    namespace: string,
    sessionId: string,
    observerStore: SqliteSessionObserverStore,
    queued: ObservePayload[],
    options: { triggerExtractions?: boolean } = {}
  ): Promise<void> {
    if (queued.length === 0) return
    const triggerExtractions = options.triggerExtractions === true

    for (let i = 0; i < queued.length; i += 1) {
      if (this.dbPool.isClosed()) return
      const item = queued[i]!
      let triggerCompaction = !this.stopped
      if (!triggerExtractions) {
        const snapshot = this.peekPayloadSnapshot(namespace, item)
        if (!snapshot?.skipObserve && this.isCompactionPayloadWithSnapshot(item, snapshot)) {
          triggerCompaction = queued.slice(i + 1).some(later => {
            const laterSnapshot = this.peekPayloadSnapshot(namespace, later)
            if (laterSnapshot?.skipObserve) return false
            return !this.isCompactionPayloadWithSnapshot(later, laterSnapshot)
          })
        }
      }
      await this.processSinglePayloadUnlocked(namespace, sessionId, item, observerStore, {
        triggerCompaction,
        triggerMarathon: triggerExtractions
      })
    }
  }

  private async processPayload(payload: ObservePayload): Promise<void> {
    if (this.dbPool.isClosed()) return
    const namespace = validateNamespace(payload.namespace)
    await this.withSessionLock(namespace, payload.sessionId, async () => {
      if (this.dbPool.isClosed()) return
      const observerStore = new SqliteSessionObserverStore({
        namespace,
        dbPool: this.dbPool,
        clock: this.clock
      })
      await this.processSinglePayloadUnlocked(namespace, payload.sessionId, payload, observerStore, {
        triggerCompaction: !this.stopped,
        triggerMarathon: true
      })
    })
  }

  private recordMarathonRunAt(key: string, timestampMs: number): void {
    if (this.lastMarathonRunAt.has(key)) {
      this.lastMarathonRunAt.delete(key)
    } else if (this.lastMarathonRunAt.size >= MAX_SESSION_API_KEYS) {
      const oldestKey = this.lastMarathonRunAt.keys().next().value
      if (oldestKey !== undefined) {
        this.lastMarathonRunAt.delete(oldestKey)
      }
    }
    this.lastMarathonRunAt.set(key, timestampMs)
  }

  private async extractSessionChunksUnlocked(
    namespace: string,
    sessionId: string,
    reason: FlushReason,
    explicitApiKey?: string,
    provider?: WireProvider,
    nowMs?: number,
    sourceCompactionEpoch?: number
  ): Promise<ExtractionDeltaOutcome> {
    let lastOutcome: ExtractionDeltaOutcome = { ok: true, skipped: true }
    for (let chunk = 0; chunk < MAX_CHUNKS_PER_FLUSH; chunk += 1) {
      if (this.stopped || this.shutdownController.signal.aborted || this.dbPool.isClosed()) {
        return { ok: false, failed: true }
      }
      lastOutcome = await this.extractSessionDeltaUnlocked(
        namespace,
        sessionId,
        reason,
        explicitApiKey,
        provider,
        nowMs,
        sourceCompactionEpoch
      )
      if (!lastOutcome.ok || !lastOutcome.hasMore) {
        break
      }
    }
    return lastOutcome
  }

  private async extractSessionDeltaUnlocked(
    namespace: string,
    sessionId: string,
    reason: FlushReason,
    explicitApiKey?: string,
    provider?: WireProvider,
    nowMs?: number,
    sourceCompactionEpoch?: number
  ): Promise<ExtractionDeltaOutcome> {
    const apiKey =
      explicitApiKey?.trim()
      || (provider ? this.sessionApiKeys.get(`${namespace}\0${provider}\0${sessionId}`)?.apiKey : undefined)
      || this.sessionApiKeys.get(`${namespace}\0${sessionId}`)?.apiKey
      || this.apiKeyRegistry.resolveForNamespace(namespace, this.defaultOpenRouterApiKey)
      || undefined

    this.activeExtractionsByNamespace.set(
      namespace,
      (this.activeExtractionsByNamespace.get(namespace) ?? 0) + 1
    )
    try {
      return await extractSessionDelta({
        teamStore: this.teamStore,
        namespace,
        sessionId,
        reason,
        provider,
        apiKey,
        ...(nowMs !== undefined ? { nowMs } : {}),
        ...(sourceCompactionEpoch !== undefined ? { sourceCompactionEpoch } : {}),
        ...(this.maxExtractionChunkChars !== undefined
          ? { maxChunkChars: this.maxExtractionChunkChars }
          : {}),
        failureBackoff: {
          baseBackoffMs: this.failureBackoffBaseMs,
          maxBackoffMs: this.failureBackoffMaxMs,
          maxRetentionMs: this.maxFailedIdleRetentionMs
        },
        dbPool: this.dbPool,
        vectorCache: this.vectorCache,
        embedder: this.createAbortAwareEmbedder(apiKey),
        llm: this.createAbortAwareLlm(),
        clock: this.clock,
        ids: this.ids,
        isAborted: () => this.stopped || this.shutdownController.signal.aborted,
        onNamespaceDirty: this.onNamespaceDirty,
        logger: this.logger
      })
    } finally {
      const next = (this.activeExtractionsByNamespace.get(namespace) ?? 1) - 1
      if (next <= 0) {
        this.activeExtractionsByNamespace.delete(namespace)
      } else {
        this.activeExtractionsByNamespace.set(namespace, next)
      }
    }
  }
}
