import { JsonLinesStore } from './file-store.js'
import { listExtractionRuns } from './extraction-log.js'
import {
  asInteger,
  asTrimmedString,
  isPlainObject
} from '@claude-memory/core'
import {
  extractTokenUsage,
  hasTokenUsage
} from '@claude-memory/core'
import {
  buildTimeBuckets,
  parseDateKeyUtc,
  startOfWeekUtc,
  toDateKeyUtc,
  DAY_MS,
  type TimeBucketPeriod
} from '@claude-memory/core'
import type {
  TokenUsage,
  TokenUsageActivity,
  TokenUsageBucket,
  TokenUsageEvent,
  TokenUsageSource
} from '@claude-memory/core'

const EVENT_SUFFIX = '.jsonl'
const TOKEN_USAGE_RETENTION_DAYS = 90
const CLEANUP_THROTTLE_MS = 60 * 60 * 1000
const eventsStore = new JsonLinesStore('token-usage-events', { suffix: EVENT_SUFFIX })
const lastWriteCleanupByScope = new Map<string, number>()

type TokenUsageFilter = TokenUsageSource | 'all'
type TokenUsageTotals = TokenUsage & { totalTokens: number }
type TokenUsageStoreOptions = { collection?: string; baseDir?: string; now?: number }

function getEventsStore(baseDir?: string): JsonLinesStore {
  if (!baseDir) return eventsStore
  return new JsonLinesStore('token-usage-events', { suffix: EVENT_SUFFIX, baseDir })
}

function emptyTotals(): TokenUsageTotals {
  return {
    inputTokens: 0,
    outputTokens: 0,
    cacheCreationInputTokens: 0,
    cacheReadInputTokens: 0,
    totalTokens: 0
  }
}

function normalizeTokenCount(value: unknown): number {
  const parsed = asInteger(value)
  if (parsed === null) return 0
  return Math.max(0, parsed)
}

function normalizeModel(value: unknown): string {
  return asTrimmedString(value) ?? 'unknown'
}

function normalizeOptionalId(value: unknown): string | undefined {
  return asTrimmedString(value)
}

function asTokenUsageSource(value: unknown): TokenUsageSource | null {
  if (
    value === 'extraction'
    || value === 'haiku-query'
    || value === 'rerank'
    || value === 'reconcile'
    || value === 'usefulness-rating'
    || value === 'maintenance'
    || value === 'review'
    || value === 'chat'
  ) {
    return value
  }
  return null
}

function cleanupOldEvents(options: TokenUsageStoreOptions & { throttle?: boolean } = {}): void {
  const now = options.now ?? Date.now()
  if (options.throttle) {
    const scopeKey = `${options.baseDir ?? ''}::${options.collection ?? ''}`
    const lastRun = lastWriteCleanupByScope.get(scopeKey)
    if (lastRun !== undefined && now >= lastRun && now - lastRun < CLEANUP_THROTTLE_MS) {
      return
    }
    lastWriteCleanupByScope.set(scopeKey, now)
  }

  const cutoff = now - TOKEN_USAGE_RETENTION_DAYS * DAY_MS
  const store = getEventsStore(options.baseDir)

  try {
    store.cleanupByAge({
      collection: options.collection,
      cutoffMs: cutoff,
      keyToTimestamp: dateKey => parseDateKeyUtc(dateKey)
    })
  } catch (error) {
    console.error('[claude-memory] Failed to clean up token usage events:', error)
  }
}

function coerceTokenUsageEvent(value: unknown): TokenUsageEvent | null {
  if (!isPlainObject(value)) return null
  const timestamp = asInteger(value.timestamp)
  const source = asTokenUsageSource(value.source)
  if (timestamp === null || !source) return null
  const sessionId = normalizeOptionalId(value.sessionId)
  const runId = normalizeOptionalId(value.runId)

  return {
    timestamp,
    source,
    model: normalizeModel(value.model),
    ...(sessionId ? { sessionId } : {}),
    ...(runId ? { runId } : {}),
    inputTokens: normalizeTokenCount(value.inputTokens),
    outputTokens: normalizeTokenCount(value.outputTokens),
    cacheCreationInputTokens: normalizeTokenCount(value.cacheCreationInputTokens),
    cacheReadInputTokens: normalizeTokenCount(value.cacheReadInputTokens)
  }
}

function addUsage(target: TokenUsageTotals, value: TokenUsage): void {
  target.inputTokens += value.inputTokens
  target.outputTokens += value.outputTokens
  target.cacheCreationInputTokens += value.cacheCreationInputTokens
  target.cacheReadInputTokens += value.cacheReadInputTokens
  target.totalTokens += value.inputTokens + value.outputTokens
}

function readDailyTotals(source: TokenUsageFilter, options: TokenUsageStoreOptions = {}): Map<string, TokenUsageTotals> {
  const store = getEventsStore(options.baseDir)
  const totalsByDate = new Map<string, TokenUsageTotals>()
  const dateKeys = store.list({ collection: options.collection })

  for (const dateKey of dateKeys) {
    const entries = store.readLines<TokenUsageEvent>(dateKey, {
      collection: options.collection,
      coerce: coerceTokenUsageEvent,
      onError: error => {
        console.error(`[claude-memory] Failed to read token usage events for ${dateKey}:`, error)
      },
      onLineError: error => {
        console.error(`[claude-memory] Failed to parse token usage event line for ${dateKey}:`, error)
      }
    })

    const totals = emptyTotals()
    for (const entry of entries) {
      if (source !== 'all' && entry.source !== source) continue
      addUsage(totals, entry)
    }

    if (totals.totalTokens > 0 || totals.cacheCreationInputTokens > 0 || totals.cacheReadInputTokens > 0) {
      totalsByDate.set(dateKey, totals)
    }
  }

  return totalsByDate
}

function sumWeeklyTotals(dailyTotals: Map<string, TokenUsageTotals>): Map<string, TokenUsageTotals> {
  const weeklyTotals = new Map<string, TokenUsageTotals>()
  for (const [dateKey, totals] of dailyTotals) {
    const dayStart = parseDateKeyUtc(dateKey)
    if (dayStart === null) continue
    const weekKey = toDateKeyUtc(startOfWeekUtc(dayStart))
    const weekly = weeklyTotals.get(weekKey)
    if (weekly) {
      addUsage(weekly, totals)
    } else {
      weeklyTotals.set(weekKey, { ...totals })
    }
  }
  return weeklyTotals
}

function buildBucket(start: number, end: number, totals: TokenUsageTotals | undefined): TokenUsageBucket {
  const usage = totals ?? emptyTotals()
  return {
    start,
    end,
    totalTokens: usage.totalTokens,
    inputTokens: usage.inputTokens,
    outputTokens: usage.outputTokens,
    cacheCreationInputTokens: usage.cacheCreationInputTokens,
    cacheReadInputTokens: usage.cacheReadInputTokens
  }
}

export function recordTokenUsageEvents(
  events: TokenUsageEvent[],
  options: TokenUsageStoreOptions = {}
): void {
  if (!events || events.length === 0) return

  try {
    const store = getEventsStore(options.baseDir)
    cleanupOldEvents({ ...options, throttle: true })

    const byDate = new Map<string, TokenUsageEvent[]>()
    const now = Date.now()

    for (const event of events) {
      const source = asTokenUsageSource(event?.source)
      if (!source) continue

      const timestamp = Number.isFinite(event.timestamp)
        ? Math.trunc(event.timestamp)
        : now
      const dateKey = toDateKeyUtc(timestamp)
      const sessionId = normalizeOptionalId(event.sessionId)
      const runId = normalizeOptionalId(event.runId)
      const entry: TokenUsageEvent = {
        timestamp,
        source,
        model: normalizeModel(event.model),
        ...(sessionId ? { sessionId } : {}),
        ...(runId ? { runId } : {}),
        inputTokens: normalizeTokenCount(event.inputTokens),
        outputTokens: normalizeTokenCount(event.outputTokens),
        cacheCreationInputTokens: normalizeTokenCount(event.cacheCreationInputTokens),
        cacheReadInputTokens: normalizeTokenCount(event.cacheReadInputTokens)
      }

      const entries = byDate.get(dateKey)
      if (entries) {
        entries.push(entry)
      } else {
        byDate.set(dateKey, [entry])
      }
    }

    if (byDate.size === 0) return

    for (const [dateKey, entries] of byDate) {
      store.append(dateKey, entries, { collection: options.collection })
    }
  } catch (error) {
    console.error('[claude-memory] Failed to record token usage events:', error)
  }
}

export function recordTokenUsageEventsAsync(
  events: TokenUsageEvent[],
  options: TokenUsageStoreOptions = {}
): void {
  if (!events || events.length === 0) return
  setImmediate(() => {
    recordTokenUsageEvents(events, options)
  })
}

export function recordTokenUsageFromResponse(
  source: TokenUsageSource,
  model: string,
  response: Parameters<typeof extractTokenUsage>[0],
  options: TokenUsageStoreOptions = {}
): void {
  const usage = extractTokenUsage(response)
  if (!hasTokenUsage(usage)) return
  recordTokenUsageEventsAsync([{
    timestamp: options.now ?? Date.now(),
    source,
    model,
    inputTokens: usage.inputTokens,
    outputTokens: usage.outputTokens,
    cacheCreationInputTokens: usage.cacheCreationInputTokens,
    cacheReadInputTokens: usage.cacheReadInputTokens
  }], options)
}

export function getTokenUsageActivity(
  period: TimeBucketPeriod,
  options: { limit?: number; collection?: string; now?: number; source?: TokenUsageFilter; baseDir?: string } = {}
): TokenUsageActivity {
  const limit = options.limit ?? (period === 'week' ? 12 : 30)
  const safeLimit = Math.max(1, period === 'week' ? Math.min(limit, 104) : Math.min(limit, 365))
  const now = options.now ?? Date.now()
  const source = options.source ?? 'all'

  cleanupOldEvents({ collection: options.collection, baseDir: options.baseDir, now })

  const dailyTotals = readDailyTotals(source, { collection: options.collection, baseDir: options.baseDir })
  const buckets = buildTimeBuckets(period, safeLimit, now)
  const totalsByBucket = period === 'day' ? dailyTotals : sumWeeklyTotals(dailyTotals)

  return {
    period,
    source,
    buckets: buckets.map(bucket => buildBucket(
      bucket.start,
      bucket.end,
      totalsByBucket.get(bucket.key)
    ))
  }
}

export function backfillFromExtractionRuns(collection?: string, options: { baseDir?: string } = {}): number {
  const runs = listExtractionRuns(collection)
  const events: TokenUsageEvent[] = []

  for (const run of runs) {
    if (!run.tokenUsage) continue
    events.push({
      timestamp: run.timestamp,
      source: 'extraction',
      model: 'unknown',
      sessionId: run.sessionId,
      runId: run.runId,
      inputTokens: run.tokenUsage.inputTokens,
      outputTokens: run.tokenUsage.outputTokens,
      cacheCreationInputTokens: run.tokenUsage.cacheCreationInputTokens,
      cacheReadInputTokens: run.tokenUsage.cacheReadInputTokens
    })
  }

  if (events.length > 0) {
    recordTokenUsageEvents(events, { collection, baseDir: options.baseDir })
  }
  return events.length
}
