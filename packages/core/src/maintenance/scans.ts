import { DEFAULT_LOCAL_EMBEDDING_DIM } from '../embeddings.js'
import { systemClock, type Clock, type MemoryFilterOptions, type MemoryQueryStore } from '../ports.js'
import type { MaintenanceSettings, MemoryRecord } from '../types.js'

export const QUERY_PAGE_SIZE = 500
const DEFAULT_EPHEMERAL_TTL_DAYS = 14
const DAY_MS = 24 * 60 * 60 * 1000

export interface ValidityResult {
  valid: boolean
  reason?: string
}

export function resolveEffectiveTtlDays(record: MemoryRecord): number | null {
  if (typeof record.ttlDays === 'number' && Number.isFinite(record.ttlDays) && record.ttlDays > 0) {
    return record.ttlDays
  }
  if (record.volatility === 'ephemeral') {
    return DEFAULT_EPHEMERAL_TTL_DAYS
  }
  return null
}

export function isRecordTtlExpired(
  record: MemoryRecord,
  nowMs: number = Date.now()
): { expired: boolean; ttlDays?: number } {
  const ttlDays = resolveEffectiveTtlDays(record)
  if (ttlDays === null) return { expired: false }
  const anchor = record.lastUsed ?? record.timestamp ?? 0
  if (!anchor) return { expired: false }
  return {
    expired: nowMs - anchor > ttlDays * DAY_MS,
    ttlDays
  }
}

export function isValidEmbedding(
  embedding: number[] | undefined,
  expectedDim: number = DEFAULT_LOCAL_EMBEDDING_DIM
): embedding is number[] {
  return Array.isArray(embedding) && embedding.length === expectedDim
}

export function isGlobalCandidate(record: MemoryRecord, settings: MaintenanceSettings): boolean {
  if (record.type !== 'command' && record.type !== 'error' && record.type !== 'discovery') {
    return false
  }

  const successCount = record.successCount ?? 0
  const usageCount = record.usageCount ?? 0

  if (record.type === 'command') {
    if (successCount < settings.globalPromotionMinSuccessCount) return false
  } else if (usageCount < settings.globalPromotionMinSuccessCount) {
    return false
  }

  const retrievalCount = record.retrievalCount ?? 0
  if (retrievalCount >= settings.globalPromotionMinRetrievalsForUsageRatio) {
    const ratio = usageCount / retrievalCount
    if (ratio < settings.globalPromotionMinUsageRatio) return false
  }

  return true
}

export async function fetchRecordsFromStore(
  store: MemoryQueryStore,
  filter: MemoryFilterOptions | undefined,
  includeEmbeddings: boolean
): Promise<MemoryRecord[]> {
  const records: MemoryRecord[] = []
  let offset = 0

  while (true) {
    const batch = await store.query({
      filter,
      limit: QUERY_PAGE_SIZE,
      offset,
      includeEmbeddings
    })
    if (batch.length === 0) break
    records.push(...batch)
    if (batch.length < QUERY_PAGE_SIZE) break
    offset += batch.length
  }

  return records
}

export async function findStaleRecordsCore(
  store: MemoryQueryStore,
  settings: MaintenanceSettings,
  clock: Clock = systemClock
): Promise<MemoryRecord[]> {
  const now = clock.now()
  const cutoff = Math.trunc(now - settings.staleDays * DAY_MS)
  const allActive = await fetchRecordsFromStore(store, { excludeDeprecated: true }, false)

  const stale: MemoryRecord[] = []
  for (const record of allActive) {
    const isExecStale = (record.type === 'command' || record.type === 'procedure')
      && (record.lastUsed ?? 0) < cutoff
    if (isExecStale || isRecordTtlExpired(record, now).expired) {
      stale.push(record)
    }
  }
  return stale
}

export async function findGlobalCandidatesCore(
  store: MemoryQueryStore,
  settings: MaintenanceSettings
): Promise<MemoryRecord[]> {
  const records = await fetchRecordsFromStore(store, { excludeDeprecated: true }, false)
  const candidates: MemoryRecord[] = []
  for (const record of records) {
    if (record.scope === 'global' || record.scope === 'environment') continue
    if (record.deprecated) continue
    if (isGlobalCandidate(record, settings)) {
      candidates.push(record)
    }
  }
  return candidates
}

export async function findLowUsageRecordsCore(
  store: MemoryQueryStore,
  settings: MaintenanceSettings
): Promise<MemoryRecord[]> {
  const records = await fetchRecordsFromStore(store, {
    excludeDeprecated: true,
    minRetrievalCount: settings.lowUsageMinRetrievals
  }, false)

  return records.filter(record => {
    const retrievalCount = record.retrievalCount ?? 0
    const usageCount = record.usageCount ?? 0
    if (retrievalCount < settings.lowUsageMinRetrievals) return false
    const ratio = usageCount / retrievalCount
    return ratio < settings.lowUsageRatioThreshold
  })
}

export async function findLowUsageHighRetrievalCore(
  store: MemoryQueryStore,
  settings: MaintenanceSettings
): Promise<MemoryRecord[]> {
  const records = await fetchRecordsFromStore(store, {
    excludeDeprecated: true,
    minRetrievalCount: settings.lowUsageHighRetrievalMin
  }, false)
  return records.filter(record => (record.usageCount ?? 0) === 0)
}

export async function findStaleUnusedRecordsCore(
  store: MemoryQueryStore,
  settings: MaintenanceSettings,
  clock: Clock = systemClock
): Promise<MemoryRecord[]> {
  const cutoff = Math.trunc(clock.now() - settings.staleUnusedDays * DAY_MS)
  const records = await fetchRecordsFromStore(store, {
    excludeDeprecated: true,
    maxTimestamp: cutoff
  }, false)
  return records.filter(
    record => (record.usageCount ?? 0) === 0 && (record.retrievalCount ?? 0) === 0
  )
}
