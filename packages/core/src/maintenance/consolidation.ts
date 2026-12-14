import type { EmbeddingClient } from '../embeddings.js'
import { isSameScopeAndProject } from '../ingest.js'
import { completeWithTool } from '../llm-helpers.js'
import { asStringArray, isPlainObject, normalizeScope } from '../parsing.js'
import {
  systemClock,
  type Clock,
  type LlmTransport,
  type MemoryDeprecationStore,
  type MemoryStore,
  type TokenUsageRecorder,
  type VectorSimilarQuery
} from '../ports.js'
import { resolveProject } from '../records.js'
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

export type SynthesizedFieldValue = string | string[]

export interface ConsolidationMergeGroup {
  keptId: string
  mergedIds: string[]
  reason: string
  synthesizedFields?: Record<string, SynthesizedFieldValue>
  /** True when the LLM returned a non-empty synthesizedFields object (even if parsing dropped invalid entries). */
  synthesisRequested?: boolean
  /** Raw keys from synthesizedFields dropped during parsing (e.g. empty strings, empty arrays, or invalid types). */
  droppedSynthesisFields?: string[]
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
  private componentSize = new Map<string, number>()

  find(x: string): string {
    if (!this.parent.has(x)) {
      this.parent.set(x, x)
      this.componentSize.set(x, 1)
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

  size(x: string): number {
    return this.componentSize.get(this.find(x)) ?? 1
  }

  /**
   * Merges the components of `a` and `b` unless the merged component would exceed
   * `maxSize`. Returns true when both end up in the same component.
   */
  union(a: string, b: string, maxSize: number = Number.POSITIVE_INFINITY): boolean {
    const rootA = this.find(a)
    const rootB = this.find(b)
    if (rootA === rootB) return true
    const sizeA = this.componentSize.get(rootA) ?? 1
    const sizeB = this.componentSize.get(rootB) ?? 1
    if (sizeA + sizeB > maxSize) return false
    const [larger, smaller] = sizeA >= sizeB ? [rootA, rootB] : [rootB, rootA]
    this.parent.set(smaller, larger)
    this.componentSize.set(larger, sizeA + sizeB)
    this.componentSize.delete(smaller)
    return true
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

export interface ConsolidationEdge {
  /** Lexicographically smaller record ID. */
  a: string
  b: string
  similarity: number
}

/** Similarity descending, then IDs ascending, so cluster membership (and verdict cache keys) stay stable. */
export function compareConsolidationEdges(x: ConsolidationEdge, y: ConsolidationEdge): number {
  if (x.similarity !== y.similarity) return y.similarity - x.similarity
  if (x.a !== y.a) return x.a < y.a ? -1 : 1
  if (x.b !== y.b) return x.b < y.b ? -1 : 1
  return 0
}

/**
 * Greedy bounded partitioning: walks edges strongest-first and joins two components only
 * while the result stays within `maxClusterSize`. Members carry their strongest edge
 * similarity inside their final cluster.
 */
export function partitionConsolidationEdges(
  edges: ConsolidationEdge[],
  recordById: Map<string, MemoryRecord>,
  maxClusterSize: number
): ConsolidationCluster[] {
  const sorted = [...edges].sort(compareConsolidationEdges)
  const uf = new UnionFind()
  for (const edge of sorted) uf.union(edge.a, edge.b, maxClusterSize)

  const bestSimilarity = new Map<string, number>()
  for (const edge of sorted) {
    if (uf.find(edge.a) !== uf.find(edge.b)) continue
    for (const id of [edge.a, edge.b]) {
      bestSimilarity.set(id, Math.max(bestSimilarity.get(id) ?? 0, edge.similarity))
    }
  }

  const clusters: ConsolidationCluster[] = []
  for (const memberIds of uf.components().values()) {
    if (memberIds.length < 2) continue
    const members: ConsolidationClusterMember[] = memberIds
      .map(id => ({ record: recordById.get(id)!, similarity: bestSimilarity.get(id) ?? 0 }))
      .filter(member => member.record)
      .sort((x, y) => {
        if (x.similarity !== y.similarity) return y.similarity - x.similarity
        return x.record.id < y.record.id ? -1 : 1
      })
    if (members.length < 2) continue

    const cluster = members.map(member => member.record) as ConsolidationCluster
    cluster.seedId = members[0].record.id
    cluster.members = members
    clusters.push(cluster)
  }

  return clusters.sort((x, y) => {
    const simDiff = y.members[0].similarity - x.members[0].similarity
    if (simDiff !== 0) return simDiff
    return x.seedId < y.seedId ? -1 : 1
  })
}

type ConsolidationCheckField = 'lastConsolidationCheck' | 'lastCrossTypeConsolidationCheck'

interface ConsolidationClusterSearchOptions {
  embedder: Pick<EmbeddingClient, 'dimensions'>
  similarityThreshold?: number
  clock?: Clock
  /**
   * Receives scanned seeds that are not an endpoint of any qualifying edge (found from
   * either side). Seeds with neighbors that were left out of every capped cluster are NOT
   * reported, so they stay unchecked and get another chance on the next run.
   */
  onScannedSingletons?: (singletons: MemoryRecord[]) => void
}

async function findConsolidationClusters(
  store: Pick<MemoryStore, 'query' | 'vectorSearchSimilar'>,
  maintenance: MaintenanceSettings,
  options: ConsolidationClusterSearchOptions,
  mode: {
    checkField: ConsolidationCheckField
    defaultThreshold: number
    buildQuery: (seed: MemoryRecord, threshold: number) => VectorSimilarQuery
    acceptMatch: (seed: MemoryRecord, match: MemoryRecord) => boolean
  }
): Promise<ConsolidationCluster[]> {
  const clock = options.clock ?? systemClock
  const embeddingDim = options.embedder.dimensions
  const resolvedThreshold = typeof options.similarityThreshold === 'number'
    ? options.similarityThreshold
    : mode.defaultThreshold
  const recheckCutoffValue = Math.trunc(
    clock.now() - maintenance.consolidationRecheckDays * 24 * 60 * 60 * 1000
  )

  const recordById = new Map<string, MemoryRecord>()
  const edgeByKey = new Map<string, ConsolidationEdge>()
  const scannedSeeds: MemoryRecord[] = []
  // Both endpoints count: top-k neighbor lists are not symmetric, so a seed can be another
  // seed's qualifying neighbor even when its own search came back empty.
  const idsWithQualifyingEdge = new Set<string>()
  let offset = 0

  while (true) {
    const batch = await store.query({
      filter: {
        excludeDeprecated: true,
        uncheckedField: mode.checkField,
        uncheckedBefore: recheckCutoffValue
      },
      limit: QUERY_PAGE_SIZE,
      offset,
      includeEmbeddings: true
    })

    if (batch.length === 0) break

    for (const record of batch) {
      const lastCheck = record[mode.checkField] ?? 0
      if (lastCheck !== 0 && lastCheck >= recheckCutoffValue) continue
      if (!isValidEmbedding(record.embedding, embeddingDim)) continue

      scannedSeeds.push(record)
      recordById.set(record.id, record)

      const matches = await store.vectorSearchSimilar(mode.buildQuery(record, resolvedThreshold))
      for (const match of matches) {
        if (match.record.deprecated || match.record.id === record.id) continue
        if (match.similarity < resolvedThreshold) continue
        if (!mode.acceptMatch(record, match.record)) continue

        idsWithQualifyingEdge.add(record.id)
        idsWithQualifyingEdge.add(match.record.id)
        recordById.set(match.record.id, match.record)
        const [a, b] = record.id < match.record.id ? [record.id, match.record.id] : [match.record.id, record.id]
        const key = `${a}\u0000${b}`
        const existing = edgeByKey.get(key)
        if (!existing || match.similarity > existing.similarity) {
          edgeByKey.set(key, { a, b, similarity: match.similarity })
        }
      }
    }

    if (batch.length < QUERY_PAGE_SIZE) break
    offset += batch.length
  }

  const clusters = partitionConsolidationEdges(
    [...edgeByKey.values()],
    recordById,
    maintenance.consolidationMaxClusterSize
  )
  options.onScannedSingletons?.(scannedSeeds.filter(seed => !idsWithQualifyingEdge.has(seed.id)))
  return clusters
}

function buildConsolidationScopeQuery(
  seed: MemoryRecord
): Pick<VectorSimilarQuery, 'scope' | 'project' | 'includeGlobal' | 'includeSharedScopes'> {
  const scope = normalizeScope(seed.scope)
  if (scope === 'global' || scope === 'environment') {
    return { scope, includeSharedScopes: true }
  }
  const project = resolveProject(seed)
  if (project) {
    return { scope: 'project', project, includeGlobal: false, includeSharedScopes: false }
  }
  return { scope: 'project' }
}

export async function findSimilarClustersCore(
  store: Pick<MemoryStore, 'query' | 'vectorSearchSimilar'>,
  maintenance: MaintenanceSettings,
  options: ConsolidationClusterSearchOptions
): Promise<ConsolidationCluster[]> {
  return findConsolidationClusters(store, maintenance, options, {
    checkField: 'lastConsolidationCheck',
    defaultThreshold: maintenance.consolidationThreshold,
    buildQuery: (seed, threshold) => ({
      embedding: seed.embedding!,
      type: seed.type,
      excludeId: seed.id,
      excludeDeprecated: true,
      limit: maintenance.consolidationSearchLimit,
      similarityThreshold: threshold,
      ...buildConsolidationScopeQuery(seed)
    }),
    acceptMatch: (seed, match) => isSameScopeAndProject(seed, match)
  })
}

export async function findCrossTypeClustersCore(
  store: Pick<MemoryStore, 'query' | 'vectorSearchSimilar'>,
  maintenance: MaintenanceSettings,
  options: ConsolidationClusterSearchOptions
): Promise<ConsolidationCluster[]> {
  return findConsolidationClusters(store, maintenance, options, {
    checkField: 'lastCrossTypeConsolidationCheck',
    defaultThreshold: maintenance.crossTypeConsolidationThreshold,
    buildQuery: (seed, threshold) => ({
      embedding: seed.embedding!,
      excludeId: seed.id,
      excludeType: seed.type,
      excludeDeprecated: true,
      crossType: true,
      limit: maintenance.consolidationSearchLimit,
      similarityThreshold: threshold,
      ...buildConsolidationScopeQuery(seed)
    }),
    // Every accepted edge spans two types within the exact same scope and project,
    // so consolidation never narrows an environment/global record or crosses repos.
    acceptMatch: (seed, match) => match.type !== seed.type && isSameScopeAndProject(seed, match)
  })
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

      let synthesizedFields: Record<string, SynthesizedFieldValue> | undefined
      let synthesisRequested = false
      const droppedSynthesisFields: string[] = []
      if (isPlainObject(group.synthesizedFields)) {
        const rawEntries = Object.entries(group.synthesizedFields as Record<string, unknown>)
        if (rawEntries.length > 0) synthesisRequested = true
        const fields: Record<string, SynthesizedFieldValue> = {}
        for (const [key, val] of rawEntries) {
          if (typeof val === 'string' && val.trim().length > 0) {
            fields[key] = val.trim()
          } else if (Array.isArray(val)) {
            const cleaned = asStringArray(val, { trim: true, filterEmpty: true })
            if (cleaned.length > 0 && cleaned.length === val.length) {
              fields[key] = cleaned
            } else {
              droppedSynthesisFields.push(key)
            }
          } else {
            droppedSynthesisFields.push(key)
          }
        }
        if (Object.keys(fields).length > 0) synthesizedFields = fields
      }

      const cleanMergedIds = [...new Set(mergedIds.filter(id => id !== keptId))]
      if (keptId && cleanMergedIds.length > 0) {
        mergeGroups.push({
          keptId,
          mergedIds: cleanMergedIds,
          reason: groupReason,
          synthesizedFields,
          ...(synthesisRequested ? { synthesisRequested: true } : {}),
          ...(droppedSynthesisFields.length > 0 ? { droppedSynthesisFields } : {})
        })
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
