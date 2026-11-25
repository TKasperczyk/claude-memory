import fs from 'fs'
import {
  appendRecentlyInjectedIds,
  coerceSessionRecord,
  countPromptInjections,
  dedupeInjectedMemories,
  sanitizeSessionId
} from '@claude-memory/core'
import { JsonStore, isDefaultCollection } from './file-store.js'
import { acquireFileLock } from './lock.js'
import {
  EMBEDDING_DIM,
  type InjectedMemoryEntry,
  type InjectionPromptEntry,
  type InjectionSessionRecord,
  type InjectionStatus
} from './types.js'

export { appendRecentlyInjectedIds, dedupeInjectedMemories }

const sessionStore = new JsonStore('sessions', { sanitizeKey: sanitizeSessionId })
const LOCK_RETRY_DELAY_MS = 25
const LOCK_MAX_WAIT_MS = 1000
const LOCK_STALE_MS = 30_000

type SessionRetrievalStateUpdate = {
  recentlyInjectedIds?: string[]
  previousPromptEmbedding?: number[] | null
  lastPromptAt?: string
}

type SessionRetrievalStateAtomicUpdate = {
  sessionId: string
  newInjectedIds: string[]
  windowSize: number
  expectedRetrievalStateVersion?: number
}

function getLegacySessionTrackingPath(sessionId: string): string {
  return sessionStore.buildPath(sessionId, { legacy: true })
}

function getSessionTrackingPath(sessionId: string, collection?: string): string {
  return sessionStore.buildPath(sessionId, { collection })
}

function getSessionLockPath(sessionId: string, collection?: string): string {
  return `${getSessionTrackingPath(sessionId, collection)}.lock`
}

function withSessionLock<T>(sessionId: string, action: () => T, collection?: string): T | null {
  const lockPath = getSessionLockPath(sessionId, collection)
  const handle = acquireFileLock(lockPath, {
    staleAfterMs: LOCK_STALE_MS,
    staleStrategy: 'pid',
    ensureDir: true,
    wait: { maxWaitMs: LOCK_MAX_WAIT_MS, retryDelayMs: LOCK_RETRY_DELAY_MS },
    write: { data: () => `${process.pid}\n`, ignoreErrors: true },
    onTimeout: path => {
      console.warn('[claude-memory] Timed out waiting for session lock; skipping session tracking write:', path)
    },
    onStaleRemoved: path => {
      console.warn('[claude-memory] Removed stale session lock:', path)
    },
    onStaleRemoveError: error => {
      console.warn('[claude-memory] Failed to remove stale session lock:', error)
    }
  })

  if (!handle || !handle.locked) {
    console.warn('[claude-memory] Failed to acquire session lock for:', sessionId)
    return null
  }

  try {
    return action()
  } finally {
    handle.release()
  }
}

function readSessionTrackingFile(
  sessionId: string,
  collection?: string,
  embeddingDim: number = EMBEDDING_DIM
): InjectionSessionRecord | null {
  return sessionStore.read(sessionId, {
    collection,
    includeLegacyForDefault: isDefaultCollection(collection),
    errorMessage: '[claude-memory] Failed to read session tracking file:',
    coerce: data => coerceSessionRecord(data, sessionId, { embeddingDim }),
    fallback: null
  })
}

export function loadSessionTracking(
  sessionId: string,
  collection?: string,
  options: { embeddingDim?: number } = {}
): InjectionSessionRecord | null {
  return readSessionTrackingFile(sessionId, collection, options.embeddingDim ?? EMBEDDING_DIM)
}

export function saveSessionTracking(record: InjectionSessionRecord, collection?: string): void {
  try {
    sessionStore.write(record.sessionId, record, {
      collection,
      ensureDir: true,
      pretty: false
    })
  } catch (error) {
    console.error('[claude-memory] Failed to write session tracking file:', error)
  }
}

export function markSessionRetrievalCounted(
  sessionId: string,
  collection?: string,
  countedMemoryCount?: number,
  options: { embeddingDim?: number } = {}
): void {
  if (!sessionId) return
  withSessionLock(sessionId, () => {
    const existing = loadSessionTracking(sessionId, collection, options)
    if (!existing) return
    const nextCount = countedMemoryCount ?? existing.memories.length
    if (existing.retrievalCounted && (existing.countedMemoryCount ?? existing.memories.length) >= nextCount) return
    saveSessionTracking({
      ...existing,
      retrievalCounted: true,
      countedMemoryCount: nextCount
    }, collection)
  }, collection)
}

export function markSessionMemoriesRated(
  sessionId: string,
  ratedIds: string[],
  collection?: string,
  options: { countedMemoryCount?: number; ratedMemoryCount?: number; embeddingDim?: number } = {}
): InjectionSessionRecord | null {
  if (!sessionId) return null
  return withSessionLock(sessionId, () => {
    const existing = loadSessionTracking(sessionId, collection, options)
    if (!existing) return null
    const mergedRated = Array.from(new Set([
      ...(existing.ratedMemoryIds ?? []),
      ...ratedIds.map(id => id.trim()).filter(Boolean)
    ]))
    const next: InjectionSessionRecord = {
      ...existing,
      ratedMemoryIds: mergedRated,
      ...(options.countedMemoryCount !== undefined
        ? { countedMemoryCount: Math.max(existing.countedMemoryCount ?? 0, options.countedMemoryCount) }
        : {}),
      ...(options.ratedMemoryCount !== undefined
        ? { ratedMemoryCount: Math.max(existing.ratedMemoryCount ?? 0, options.ratedMemoryCount) }
        : {})
    }
    saveSessionTracking(next, collection)
    return next
  }, collection)
}

export function resetSessionInjectionLedger(
  sessionId: string,
  collection?: string,
  options: { expectedVersion?: number; embeddingDim?: number } = {}
): InjectionSessionRecord | null {
  if (!sessionId) return null
  return withSessionLock(sessionId, () => {
    const existing = loadSessionTracking(sessionId, collection, options)
    if (!existing) return null
    const currentVersion = existing.retrievalStateVersion ?? 0
    if (options.expectedVersion !== undefined && currentVersion !== options.expectedVersion) {
      return existing
    }
    if ((existing.recentlyInjectedIds?.length ?? 0) === 0 && existing.previousPromptEmbedding === null) {
      return existing
    }
    const next: InjectionSessionRecord = {
      ...existing,
      recentlyInjectedIds: [],
      previousPromptEmbedding: null,
      retrievalStateVersion: currentVersion + 1
    }
    saveSessionTracking(next, collection)
    return next
  }, collection)
}

export function cleanupStaleSessions(collection?: string, maxAgeDays: number = 30): number {
  const maxAgeMs = Math.max(1, maxAgeDays) * 24 * 60 * 60 * 1000
  const cutoff = Date.now() - maxAgeMs
  let removed = 0
  try {
    const ids = sessionStore.list({
      collection,
      includeLegacyForDefault: isDefaultCollection(collection)
    })
    for (const sessionId of ids) {
      const record = loadSessionTracking(sessionId, collection)
      if (!record) {
        removeSessionTracking(sessionId, collection)
        removed += 1
        continue
      }
      if (record.lastActivity < cutoff) {
        removeSessionTracking(sessionId, collection)
        removed += 1
      }
    }
  } catch (error) {
    console.error('[claude-memory] Failed to clean up stale sessions:', error)
  }
  return removed
}

export function updateSessionRetrievalState(
  sessionId: string,
  update: SessionRetrievalStateUpdate,
  collection?: string,
  options: { embeddingDim?: number } = {}
): InjectionSessionRecord | null {
  if (!sessionId) return null

  return withSessionLock(sessionId, () => {
    const existing = loadSessionTracking(sessionId, collection, options)
    const now = Date.now()
    const currentVersion = existing?.retrievalStateVersion ?? 0
    const record: InjectionSessionRecord = {
      sessionId,
      createdAt: existing?.createdAt ?? now,
      lastActivity: now,
      cwd: existing?.cwd,
      memories: existing?.memories ?? [],
      prompts: existing?.prompts,
      promptCount: existing?.promptCount,
      injectionCount: existing?.injectionCount,
      lastStatus: existing?.lastStatus,
      hasReview: existing?.hasReview,
      recentlyInjectedIds: update.recentlyInjectedIds ?? existing?.recentlyInjectedIds ?? [],
      previousPromptEmbedding: 'previousPromptEmbedding' in update
        ? update.previousPromptEmbedding ?? null
        : existing?.previousPromptEmbedding ?? null,
      lastPromptAt: update.lastPromptAt ?? existing?.lastPromptAt,
      retrievalStateVersion: currentVersion + 1,
      ...(existing?.retrievalCounted ? { retrievalCounted: true } : {}),
      ...(existing?.countedMemoryCount !== undefined ? { countedMemoryCount: existing.countedMemoryCount } : {}),
      ...(existing?.ratedMemoryCount !== undefined ? { ratedMemoryCount: existing.ratedMemoryCount } : {}),
      ...(existing?.ratedMemoryIds?.length ? { ratedMemoryIds: existing.ratedMemoryIds } : {})
    }
    saveSessionTracking(record, collection)
    return record
  }, collection)
}

export function updateSessionPromptStateIfVersion(
  sessionId: string,
  update: { previousPromptEmbedding: number[]; lastPromptAt: string; expectedRetrievalStateVersion: number },
  collection?: string,
  options: { embeddingDim?: number } = {}
): InjectionSessionRecord | null {
  if (!sessionId) return null

  return withSessionLock(sessionId, () => {
    const existing = loadSessionTracking(sessionId, collection, options)
    const currentVersion = existing?.retrievalStateVersion ?? 0
    if (currentVersion !== update.expectedRetrievalStateVersion) {
      console.warn(
        `[claude-memory] Skipping prompt embedding write for stale retrieval state: expected version ${update.expectedRetrievalStateVersion}, found ${currentVersion}`
      )
      return null
    }

    const now = Date.now()
    const record: InjectionSessionRecord = {
      sessionId,
      createdAt: existing?.createdAt ?? now,
      lastActivity: now,
      cwd: existing?.cwd,
      memories: existing?.memories ?? [],
      prompts: existing?.prompts,
      promptCount: existing?.promptCount,
      injectionCount: existing?.injectionCount,
      lastStatus: existing?.lastStatus,
      hasReview: existing?.hasReview,
      recentlyInjectedIds: existing?.recentlyInjectedIds ?? [],
      previousPromptEmbedding: update.previousPromptEmbedding,
      lastPromptAt: update.lastPromptAt,
      retrievalStateVersion: currentVersion + 1,
      ...(existing?.retrievalCounted ? { retrievalCounted: true } : {}),
      ...(existing?.countedMemoryCount !== undefined ? { countedMemoryCount: existing.countedMemoryCount } : {}),
      ...(existing?.ratedMemoryCount !== undefined ? { ratedMemoryCount: existing.ratedMemoryCount } : {}),
      ...(existing?.ratedMemoryIds?.length ? { ratedMemoryIds: existing.ratedMemoryIds } : {})
    }
    saveSessionTracking(record, collection)
    return record
  }, collection)
}

export function updateSessionRetrievalStateAtomic(
  update: SessionRetrievalStateAtomicUpdate,
  collection?: string,
  options: { embeddingDim?: number } = {}
): InjectionSessionRecord | null {
  if (!update.sessionId) return null

  return withSessionLock(update.sessionId, () => {
    const existing = loadSessionTracking(update.sessionId, collection, options)
    const currentVersion = existing?.retrievalStateVersion ?? 0
    if (
      update.expectedRetrievalStateVersion !== undefined &&
      currentVersion !== update.expectedRetrievalStateVersion
    ) {
      console.warn(
        `[claude-memory] Skipping recently injected write for stale retrieval state: expected version ${update.expectedRetrievalStateVersion}, found ${currentVersion}`
      )
      return null
    }
    const now = Date.now()
    const recentlyInjectedIds = appendRecentlyInjectedIds(
      existing?.recentlyInjectedIds ?? [],
      update.newInjectedIds,
      update.windowSize
    )
    const record: InjectionSessionRecord = {
      sessionId: update.sessionId,
      createdAt: existing?.createdAt ?? now,
      lastActivity: now,
      cwd: existing?.cwd,
      memories: existing?.memories ?? [],
      prompts: existing?.prompts,
      promptCount: existing?.promptCount,
      injectionCount: existing?.injectionCount,
      lastStatus: existing?.lastStatus,
      hasReview: existing?.hasReview,
      recentlyInjectedIds,
      previousPromptEmbedding: existing?.previousPromptEmbedding ?? null,
      lastPromptAt: existing?.lastPromptAt,
      retrievalStateVersion: currentVersion + 1,
      ...(existing?.retrievalCounted ? { retrievalCounted: true } : {}),
      ...(existing?.countedMemoryCount !== undefined ? { countedMemoryCount: existing.countedMemoryCount } : {}),
      ...(existing?.ratedMemoryCount !== undefined ? { ratedMemoryCount: existing.ratedMemoryCount } : {}),
      ...(existing?.ratedMemoryIds?.length ? { ratedMemoryIds: existing.ratedMemoryIds } : {})
    }
    saveSessionTracking(record, collection)
    return record
  }, collection)
}

export function markInjectedForSuppression(
  sessionId: string,
  injectedIds: string[],
  windowSize: number,
  collection?: string,
  options: { expectedRetrievalStateVersion?: number; embeddingDim?: number } = {}
): InjectionSessionRecord | null {
  return updateSessionRetrievalStateAtomic({
    sessionId,
    newInjectedIds: injectedIds,
    windowSize,
    expectedRetrievalStateVersion: options.expectedRetrievalStateVersion
  }, collection, { embeddingDim: options.embeddingDim })
}

export function appendSessionTracking(
  sessionId: string,
  entries: InjectedMemoryEntry[],
  cwd?: string,
  prompt?: string,
  status: InjectionStatus = 'injected',
  collection?: string,
  options: { embeddingDim?: number } = {}
): InjectionSessionRecord | null {
  if (typeof prompt === 'string') {
    entries = entries.map(e => ({ ...e, prompt }))
  }
  return withSessionLock(sessionId, () => {
    const existing = loadSessionTracking(sessionId, collection, options)
    const now = Date.now()

    const prevPromptCount = existing?.promptCount ?? existing?.prompts?.length ?? 0
    const prevInjectionCount = existing?.injectionCount ?? countPromptInjections(existing?.prompts)
    const didInject = status === 'injected' && entries.length > 0
    const promptEntry: InjectionPromptEntry = {
      text: typeof prompt === 'string' ? prompt : '',
      timestamp: now,
      status,
      memoryCount: entries.length
    }

    const record: InjectionSessionRecord = {
      sessionId,
      createdAt: existing?.createdAt ?? now,
      lastActivity: now,
      cwd: cwd ?? existing?.cwd,
      memories: [...(existing?.memories ?? []), ...entries],
      prompts: [...(existing?.prompts ?? []), promptEntry],
      promptCount: prevPromptCount + 1,
      injectionCount: prevInjectionCount + (didInject ? 1 : 0),
      lastStatus: status,
      hasReview: existing?.hasReview,
      recentlyInjectedIds: existing?.recentlyInjectedIds ?? [],
      previousPromptEmbedding: existing?.previousPromptEmbedding ?? null,
      lastPromptAt: existing?.lastPromptAt,
      retrievalStateVersion: existing?.retrievalStateVersion ?? 0,
      ...(existing?.retrievalCounted ? { retrievalCounted: true } : {}),
      ...(existing?.countedMemoryCount !== undefined ? { countedMemoryCount: existing.countedMemoryCount } : {}),
      ...(existing?.ratedMemoryCount !== undefined ? { ratedMemoryCount: existing.ratedMemoryCount } : {}),
      ...(existing?.ratedMemoryIds?.length ? { ratedMemoryIds: existing.ratedMemoryIds } : {})
    }
    saveSessionTracking(record, collection)
    return record
  }, collection)
}

export function listAllSessions(collection?: string): InjectionSessionRecord[] {
  try {
    const ids = sessionStore.list({
      collection,
      includeLegacyForDefault: isDefaultCollection(collection)
    })
    const sessions: InjectionSessionRecord[] = []
    for (const sessionId of ids) {
      const record = loadSessionTracking(sessionId, collection)
      if (record) sessions.push(record)
    }

    sessions.sort((a, b) => b.lastActivity - a.lastActivity)
    return sessions
  } catch (error) {
    console.error('[claude-memory] Failed to list sessions:', error)
    return []
  }
}

export function removeSessionTracking(sessionId: string, collection?: string): void {
  sessionStore.delete(sessionId, {
    collection,
    includeLegacyForDefault: isDefaultCollection(collection),
    continueOnError: true,
    onError: error => console.error('[claude-memory] Failed to remove session tracking file:', error)
  })

  const lockPaths = [getSessionLockPath(sessionId, collection)]

  if (isDefaultCollection(collection)) {
    const legacyPath = getLegacySessionTrackingPath(sessionId)
    lockPaths.push(`${legacyPath}.lock`)
  }

  for (const filePath of lockPaths) {
    if (!fs.existsSync(filePath)) continue

    try {
      fs.unlinkSync(filePath)
    } catch (error) {
      console.error('[claude-memory] Failed to remove session tracking file:', error)
    }
  }
}
