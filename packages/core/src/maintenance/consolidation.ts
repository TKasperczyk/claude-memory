import type { EmbeddingClient } from '../embeddings.js'
import { completeWithTool } from '../llm-helpers.js'
import { isPlainObject } from '../parsing.js'
import {
  systemClock,
  type Clock,
  type LlmTransport,
  type MemoryDeprecationStore,
  type MemoryStore,
  type TokenUsageRecorder
} from '../ports.js'
import { buildRecordSnippet } from '../shared.js'
import type { MaintenanceSettings, MemoryRecord, RecordType } from '../types.js'
import { markDeprecatedCore } from './operations.js'
import {
  CONSOLIDATION_VERIFICATION_MAX_TOKENS,
  CONSOLIDATION_VERIFICATION_PROMPT,
  CONSOLIDATION_VERIFICATION_TOOL,
  buildGeneralizationInput
} from './prompts.js'
import { QUERY_PAGE_SIZE, isValidEmbedding } from './scans.js'

export interface ConsolidationResult {
  keptId: string
  deprecatedIds: string[]
  successCount: number
  failureCount: number
  retrievalCount: number
  usageCount: number
  lastUsed: number
}

export interface ConsolidationMergeGroup {
  keptId: string
  mergedIds: string[]
  reason: string
  synthesizedFields?: Record<string, string>
}

export interface ConsolidationVerificationResult {
  shouldMerge: boolean
  keptId?: string
  reason: string
  mergeGroups?: ConsolidationMergeGroup[]
}

export interface ConsolidationClusterMember {
  record: MemoryRecord
  similarity: number
}

export type ConsolidationCluster = MemoryRecord[] & {
  seedId: string
  members: ConsolidationClusterMember[]
}

export const CROSS_TYPE_PRIORITY: Record<RecordType, number> = {
  procedure: 4,
  warning: 3,
  error: 2,
  discovery: 1,
  command: 0
}

export class UnionFind {
  private parent = new Map<string, string>()
  private rank = new Map<string, number>()

  find(x: string): string {
    if (!this.parent.has(x)) {
      this.parent.set(x, x)
      this.rank.set(x, 0)
    }
    let root = x
    while (this.parent.get(root) !== root) root = this.parent.get(root)!
    let current = x
    while (current !== root) {
      const next = this.parent.get(current)!
      this.parent.set(current, root)
      current = next
    }
    return root
  }

  union(a: string, b: string): void {
    const rootA = this.find(a)
    const rootB = this.find(b)
    if (rootA === rootB) return
    const rankA = this.rank.get(rootA) ?? 0
    const rankB = this.rank.get(rootB) ?? 0
    if (rankA < rankB) {
      this.parent.set(rootA, rootB)
    } else if (rankA > rankB) {
      this.parent.set(rootB, rootA)
    } else {
      this.parent.set(rootB, rootA)
      this.rank.set(rootA, rankA + 1)
    }
  }

  components(): Map<string, string[]> {
    const result = new Map<string, string[]>()
    for (const id of this.parent.keys()) {
      const root = this.find(id)
      if (!result.has(root)) result.set(root, [])
      result.get(root)!.push(id)
    }
    return result
  }
}

export function buildClustersFromComponents(
  uf: UnionFind,
  recordById: Map<string, MemoryRecord>,
  bestSimilarity: Map<string, number>,
  maxClusterSize: number,
  requireMultipleTypes: boolean
): ConsolidationCluster[] {
  const clusters: ConsolidationCluster[] = []

  for (const memberIds of uf.components().values()) {
    if (memberIds.length < 2) continue

    const allMembers = memberIds
      .map(id => ({ record: recordById.get(id)!, similarity: bestSimilarity.get(id) ?? 0 }))
      .filter(m => m.record)

    if (allMembers.length < 2) continue

    if (requireMultipleTypes) {
      const types = new Set(allMembers.map(m => m.record.type))
      if (types.size < 2) continue
    }

    const sorted = allMembers.sort((a, b) => {
      const simDiff = b.similarity - a.similarity
      if (simDiff !== 0) return simDiff
      return a.record.id < b.record.id ? -1 : 1
    })

    let capped: typeof sorted
    if (requireMultipleTypes && sorted.length > maxClusterSize) {
      capped = sorted.slice(0, maxClusterSize)
      const initialTypes = new Set(capped.map(m => m.record.type))
      if (initialTypes.size < 2 && capped.length > 0) {
        const replacement = sorted
          .slice(maxClusterSize)
          .find(m => !initialTypes.has(m.record.type))
        if (replacement) capped[capped.length - 1] = replacement
      }
    } else {
      capped = sorted.slice(0, maxClusterSize)
    }
    if (capped.length < 2) continue

    if (requireMultipleTypes) {
      const typesIncluded = new Set(capped.map(m => m.record.type))
      if (typesIncluded.size < 2) continue
    }

    const members: ConsolidationClusterMember[] = capped.map(m => ({
      record: m.record,
      similarity: m.similarity
    }))

    const cluster = capped.map(m => m.record) as ConsolidationCluster
    cluster.seedId = capped[0].record.id
    cluster.members = members
    clusters.push(cluster)
  }

  return clusters
}

export async function findSimilarClustersCore(
  store: Pick<MemoryStore, 'query' | 'vectorSearchSimilar'>,
  maintenance: MaintenanceSettings,
  options: {
    embedder: Pick<EmbeddingClient, 'dimensions'>
    similarityThreshold?: number
    clock?: Clock
    onScannedSingletons?: (singletons: MemoryRecord[]) => void
  }
): Promise<ConsolidationCluster[]> {
  const clock = options.clock ?? systemClock
  const embeddingDim = options.embedder.dimensions
  const resolvedThreshold = typeof options.similarityThreshold === 'number'
    ? options.similarityThreshold
    : maintenance.consolidationThreshold
  const recheckCutoffValue = Math.trunc(
    clock.now() - maintenance.consolidationRecheckDays * 24 * 60 * 60 * 1000
  )

  const uf = new UnionFind()
  const recordById = new Map<string, MemoryRecord>()
  const bestSimilarity = new Map<string, number>()
  const scannedSeeds: MemoryRecord[] = []
  let offset = 0

  while (true) {
    const batch = await store.query({
      filter: {
        excludeDeprecated: true,
        uncheckedField: 'lastConsolidationCheck',
        uncheckedBefore: recheckCutoffValue
      },
      limit: QUERY_PAGE_SIZE,
      offset,
      includeEmbeddings: true
    })

    if (batch.length === 0) break

    for (const record of batch) {
      if (wasRecentlyConsolidationChecked(record, recheckCutoffValue)) continue
      if (!isValidEmbedding(record.embedding, embeddingDim)) continue

      scannedSeeds.push(record)
      recordById.set(record.id, record)
      bestSimilarity.set(record.id, Math.max(bestSimilarity.get(record.id) ?? 0, 1))

      const matches = await store.vectorSearchSimilar({
        embedding: record.embedding,
        type: record.type,
        excludeId: record.id,
        excludeDeprecated: true,
        limit: maintenance.consolidationSearchLimit,
        similarityThreshold: resolvedThreshold
      })

      for (const match of matches) {
        if (match.record.deprecated) continue
        recordById.set(match.record.id, match.record)
        bestSimilarity.set(match.record.id, Math.max(
          bestSimilarity.get(match.record.id) ?? 0,
          match.similarity
        ))
        uf.union(record.id, match.record.id)
      }
    }

    if (batch.length < QUERY_PAGE_SIZE) break
    offset += batch.length
  }

  const clusters = buildClustersFromComponents(
    uf, recordById, bestSimilarity,
    maintenance.consolidationMaxClusterSize, false
  )
  if (options.onScannedSingletons) {
    const clusteredIds = new Set(clusters.flatMap(cluster => cluster.members.map(member => member.record.id)))
    const singletons = scannedSeeds.filter(seed => !clusteredIds.has(seed.id))
    options.onScannedSingletons(singletons)
  }
  return clusters
}

export async function findCrossTypeClustersCore(
  store: Pick<MemoryStore, 'query' | 'vectorSearchSimilar'>,
  maintenance: MaintenanceSettings,
  options: {
    embedder: Pick<EmbeddingClient, 'dimensions'>
    similarityThreshold?: number
    clock?: Clock
    onScannedSingletons?: (singletons: MemoryRecord[]) => void
  }
): Promise<ConsolidationCluster[]> {
  const clock = options.clock ?? systemClock
  const embeddingDim = options.embedder.dimensions
  const resolvedThreshold = typeof options.similarityThreshold === 'number'
    ? options.similarityThreshold
    : maintenance.crossTypeConsolidationThreshold
  const recheckCutoffValue = Math.trunc(
    clock.now() - maintenance.consolidationRecheckDays * 24 * 60 * 60 * 1000
  )

  const uf = new UnionFind()
  const recordById = new Map<string, MemoryRecord>()
  const bestSimilarity = new Map<string, number>()
  const scannedSeeds: MemoryRecord[] = []
  let offset = 0

  while (true) {
    const batch = await store.query({
      filter: {
        excludeDeprecated: true,
        uncheckedField: 'lastCrossTypeConsolidationCheck',
        uncheckedBefore: recheckCutoffValue
      },
      limit: QUERY_PAGE_SIZE,
      offset,
      includeEmbeddings: true
    })

    if (batch.length === 0) break

    for (const record of batch) {
      if (wasRecentlyCrossTypeConsolidationChecked(record, recheckCutoffValue)) continue
      if (!isValidEmbedding(record.embedding, embeddingDim)) continue

      scannedSeeds.push(record)
      recordById.set(record.id, record)
      bestSimilarity.set(record.id, Math.max(bestSimilarity.get(record.id) ?? 0, 1))

      const matches = await store.vectorSearchSimilar({
        embedding: record.embedding,
        excludeId: record.id,
        excludeType: record.type,
        excludeDeprecated: true,
        crossType: true,
        limit: maintenance.consolidationSearchLimit,
        similarityThreshold: resolvedThreshold
      })

      for (const match of matches) {
        if (match.record.deprecated) continue
        if (match.record.type === record.type) continue
        recordById.set(match.record.id, match.record)
        bestSimilarity.set(match.record.id, Math.max(
          bestSimilarity.get(match.record.id) ?? 0,
          match.similarity
        ))
        uf.union(record.id, match.record.id)
      }
    }

    if (batch.length < QUERY_PAGE_SIZE) break
    offset += batch.length
  }

  const clusters = buildClustersFromComponents(
    uf, recordById, bestSimilarity,
    maintenance.consolidationMaxClusterSize, true
  )
  if (options.onScannedSingletons) {
    const clusteredIds = new Set(clusters.flatMap(cluster => cluster.members.map(member => member.record.id)))
    const singletons = scannedSeeds.filter(seed => !clusteredIds.has(seed.id))
    options.onScannedSingletons(singletons)
  }
  return clusters
}

export async function consolidateClusterCore(
  cluster: MemoryRecord[],
  store: MemoryDeprecationStore & Pick<MemoryStore, 'incrementCounters'>,
  options: {
    keeperId?: string
    deprecationReasonPrefix?: string
    clock?: Clock
  } = {}
): Promise<ConsolidationResult | null> {
  if (cluster.length < 2) return null

  const explicitKeeper = options.keeperId
    ? cluster.find(record => record.id === options.keeperId)
    : undefined

  const keeper = explicitKeeper ?? [...cluster].sort((a, b) => {
    const successDiff = (b.successCount ?? 0) - (a.successCount ?? 0)
    if (successDiff !== 0) return successDiff
    const lastUsedDiff = (b.lastUsed ?? 0) - (a.lastUsed ?? 0)
    if (lastUsedDiff !== 0) return lastUsedDiff
    return (b.timestamp ?? 0) - (a.timestamp ?? 0)
  })[0]
  const totals = cluster.reduce(
    (acc, record) => {
      acc.success += record.successCount ?? 0
      acc.failure += record.failureCount ?? 0
      acc.retrieval += record.retrievalCount ?? 0
      acc.usage += record.usageCount ?? 0
      acc.lastUsed = Math.max(acc.lastUsed, record.lastUsed ?? 0)
      return acc
    },
    { success: 0, failure: 0, retrieval: 0, usage: 0, lastUsed: 0 }
  )

  const others = cluster.filter(record => record.id !== keeper.id)
  const delta = others.reduce(
    (acc, record) => {
      acc.successDelta += record.successCount ?? 0
      acc.failureDelta += record.failureCount ?? 0
      acc.retrievalDelta += record.retrievalCount ?? 0
      acc.usageDelta += record.usageCount ?? 0
      acc.lastUsed = Math.max(acc.lastUsed, record.lastUsed ?? 0)
      return acc
    },
    { successDelta: 0, failureDelta: 0, retrievalDelta: 0, usageDelta: 0, lastUsed: keeper.lastUsed ?? 0 }
  )

  if (
    delta.successDelta > 0
    || delta.failureDelta > 0
    || delta.retrievalDelta > 0
    || delta.usageDelta > 0
    || delta.lastUsed > (keeper.lastUsed ?? 0)
  ) {
    await store.incrementCounters([{
      id: keeper.id,
      ...(delta.successDelta > 0 ? { successDelta: delta.successDelta } : {}),
      ...(delta.failureDelta > 0 ? { failureDelta: delta.failureDelta } : {}),
      ...(delta.retrievalDelta > 0 ? { retrievalDelta: delta.retrievalDelta } : {}),
      ...(delta.usageDelta > 0 ? { usageDelta: delta.usageDelta } : {}),
      ...(delta.lastUsed > 0 ? { lastUsed: delta.lastUsed } : {})
    }])
  }

  const deprecatedIds: string[] = []
  const reasonPrefix = options.deprecationReasonPrefix ?? 'consolidation'
  for (const record of others) {
    await markDeprecatedCore(record.id, store, {
      supersedingRecordId: keeper.id,
      reason: `${reasonPrefix}:merged-into:${keeper.id}`
    }, options.clock)
    deprecatedIds.push(record.id)
  }

  return {
    keptId: keeper.id,
    deprecatedIds,
    successCount: totals.success,
    failureCount: totals.failure,
    retrievalCount: totals.retrieval,
    usageCount: totals.usage,
    lastUsed: totals.lastUsed
  }
}

export function getUsageRatio(record: MemoryRecord): number {
  const retrievalCount = record.retrievalCount ?? 0
  const usageCount = record.usageCount ?? 0
  if (retrievalCount <= 0) return 0
  return usageCount / retrievalCount
}

export function pickConsolidationFallback(cluster: MemoryRecord[]): ConsolidationVerificationResult {
  const sorted = [...cluster].sort((a, b) => {
    const typeDiff = (CROSS_TYPE_PRIORITY[b.type] ?? 0) - (CROSS_TYPE_PRIORITY[a.type] ?? 0)
    if (typeDiff !== 0) return typeDiff
    const usageRatioDiff = getUsageRatio(b) - getUsageRatio(a)
    if (usageRatioDiff !== 0) return usageRatioDiff
    const usageDiff = (b.usageCount ?? 0) - (a.usageCount ?? 0)
    if (usageDiff !== 0) return usageDiff
    const successDiff = (b.successCount ?? 0) - (a.successCount ?? 0)
    if (successDiff !== 0) return successDiff
    const lastUsedDiff = (b.lastUsed ?? 0) - (a.lastUsed ?? 0)
    if (lastUsedDiff !== 0) return lastUsedDiff
    return (b.timestamp ?? 0) - (a.timestamp ?? 0)
  })

  const keeper = sorted[0]
  return { shouldMerge: true, keptId: keeper.id, reason: 'fallback: best by type, usage, and recency' }
}

export function buildConsolidationVerificationInput(
  cluster: MemoryRecord[],
  crossType: boolean
): Record<string, unknown> {
  const types = new Set(cluster.map(r => r.type))
  return {
    crossType,
    clusterTypes: Array.from(types),
    typePriority: crossType ? ['procedure', 'warning', 'error', 'discovery', 'command'] : undefined,
    records: cluster.map(record => ({
      id: record.id,
      type: record.type,
      snippet: buildRecordSnippet(record),
      usageCount: record.usageCount ?? 0,
      retrievalCount: record.retrievalCount ?? 0,
      usageRatio: getUsageRatio(record),
      successCount: record.successCount ?? 0,
      failureCount: record.failureCount ?? 0,
      lastUsed: record.lastUsed ?? 0,
      timestamp: record.timestamp ?? 0,
      record: buildGeneralizationInput(record)
    }))
  }
}

export function coerceConsolidationVerification(value: unknown): ConsolidationVerificationResult | null {
  if (!isPlainObject(value)) return null
  const reason = typeof value.reason === 'string' ? value.reason.trim() : ''
  if (!reason) return null

  if (Array.isArray(value.mergeGroups)) {
    const mergeGroups: ConsolidationMergeGroup[] = []
    for (const group of value.mergeGroups) {
      if (!isPlainObject(group)) continue
      const keptId = typeof group.keptId === 'string' ? group.keptId.trim() : ''
      const mergedIds = Array.isArray(group.mergedIds)
        ? (group.mergedIds as unknown[])
            .filter((id): id is string => typeof id === 'string' && id.trim().length > 0)
            .map(id => id.trim())
        : []
      const groupReason = typeof group.reason === 'string' ? group.reason.trim() : reason

      let synthesizedFields: Record<string, string> | undefined
      if (isPlainObject(group.synthesizedFields)) {
        const fields: Record<string, string> = {}
        for (const [key, val] of Object.entries(group.synthesizedFields as Record<string, unknown>)) {
          if (typeof val === 'string' && val.trim().length > 0) {
            fields[key] = val.trim()
          }
        }
        if (Object.keys(fields).length > 0) synthesizedFields = fields
      }

      const cleanMergedIds = [...new Set(mergedIds.filter(id => id !== keptId))]
      if (keptId && cleanMergedIds.length > 0) {
        mergeGroups.push({ keptId, mergedIds: cleanMergedIds, reason: groupReason, synthesizedFields })
      }
    }

    const claimed = new Set<string>()
    const validGroups = mergeGroups.filter(group => {
      const ids = [group.keptId, ...group.mergedIds]
      if (ids.some(id => claimed.has(id))) return false
      for (const id of ids) claimed.add(id)
      return true
    })

    const shouldMerge = validGroups.length > 0
    return {
      shouldMerge,
      keptId: validGroups[0]?.keptId,
      reason,
      mergeGroups: shouldMerge ? validGroups : undefined
    }
  }

  const shouldMerge = typeof value.shouldMerge === 'boolean' ? value.shouldMerge : null
  const keptId = typeof value.keptId === 'string' ? value.keptId.trim() : ''
  if (shouldMerge === null) return null
  if (shouldMerge && !keptId) return null
  return { shouldMerge, keptId: keptId || undefined, reason }
}

export function resolveMergeGroups(
  verification: ConsolidationVerificationResult,
  clusterRecords: MemoryRecord[]
): ConsolidationMergeGroup[] {
  if (verification.mergeGroups && verification.mergeGroups.length > 0) {
    return verification.mergeGroups
  }
  if (verification.keptId) {
    return [{
      keptId: verification.keptId,
      mergedIds: clusterRecords.filter(r => r.id !== verification.keptId).map(r => r.id),
      reason: verification.reason
    }]
  }
  return []
}

export async function llmVerifyConsolidationCore(
  cluster: MemoryRecord[],
  llm: LlmTransport,
  options: {
    model: string
    maxTokens: number
    crossType?: boolean
    clock?: Clock
    tokenUsage?: TokenUsageRecorder
  }
): Promise<ConsolidationVerificationResult> {
  const clock = options.clock ?? systemClock
  const crossType = options.crossType ?? false
  const payload = JSON.stringify(buildConsolidationVerificationInput(cluster, crossType), null, 2)
  const { toolInput } = await completeWithTool({
    llm,
    model: options.model,
    maxTokens: Math.min(CONSOLIDATION_VERIFICATION_MAX_TOKENS, options.maxTokens),
    systemPrompt: CONSOLIDATION_VERIFICATION_PROMPT,
    cacheTtl: '5m',
    userPrompt: `Records:\n${payload}`,
    tool: CONSOLIDATION_VERIFICATION_TOOL,
    tokenUsage: {
      recorder: options.tokenUsage,
      clock,
      source: 'maintenance'
    }
  })

  if (!toolInput) {
    throw new Error('Consolidation verification tool call missing in response.')
  }

  const parsed = coerceConsolidationVerification(toolInput)
  if (!parsed) {
    throw new Error('Consolidation verification response invalid or incomplete.')
  }

  if (parsed.shouldMerge) {
    const validIds = new Set(cluster.map(record => record.id))
    const allReferencedIds = parsed.mergeGroups
      ? parsed.mergeGroups.flatMap(g => [g.keptId, ...g.mergedIds])
      : parsed.keptId ? [parsed.keptId] : []
    for (const id of allReferencedIds) {
      if (!validIds.has(id)) {
        throw new Error(`Consolidation verification response referenced an unknown record: ${id}`)
      }
    }
  }

  return parsed
}

function wasRecentlyConsolidationChecked(record: MemoryRecord, cutoff: number): boolean {
  const lastCheck = record.lastConsolidationCheck ?? 0
  return lastCheck !== 0 && lastCheck >= cutoff
}

function wasRecentlyCrossTypeConsolidationChecked(record: MemoryRecord, cutoff: number): boolean {
  const lastCheck = record.lastCrossTypeConsolidationCheck ?? 0
  return lastCheck !== 0 && lastCheck >= cutoff
}
