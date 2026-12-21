import type { Database } from 'bun:sqlite'
import {
  DEFAULT_SERVER_EMBEDDING_DIM,
  computeSmoothedUtility,
  normalizeMemoryFilter,
  systemClock,
  truncateAndNormalizeMrl,
  type Clock,
  type EmbeddingVector,
  type MemoryRecord,
  type RecordScope,
  type RecordType
} from '@claude-memory/core'
import { validateNamespace } from './db.js'

export const DEFAULT_VECTOR_IDLE_TTL_MS = 15 * 60 * 1000
export const DEFAULT_VECTOR_MAX_BYTES = 256 * 1024 * 1024
export const DEFAULT_INITIAL_VECTOR_CAPACITY = 16
const DEFAULT_SMOOTHED_UTILITY = computeSmoothedUtility({ retrievalCount: 0, usageCount: 0 } as MemoryRecord)

export interface VectorRecordMetadata {
  id: string
  project: string
  scope: RecordScope
  type: RecordType
  timestamp: number
  utility?: number
}

export interface VectorSearchOptions {
  queryVector: EmbeddingVector
  limit: number
  similarityThreshold?: number
  tieEpsilon?: number
  scoreMargin?: number
  maxResults?: number
  vectorWeight?: number
  usageRatioWeight?: number
  project?: string
  exactProject?: string
  ancestorProjects?: string[]
  linkedWorkspaces?: string[]
  includeGlobal?: boolean
  includeEnvironment?: boolean
  onlySharedScopes?: boolean
  /** Restricts hits to these scopes on top of the project/shared-scope filter. */
  scopes?: RecordScope[]
  type?: RecordType
  types?: RecordType[]
  excludeType?: RecordType
  excludeId?: string
  excludeIds?: string[]
  maxTimestamp?: number
}

export interface VectorSearchHit {
  id: string
  similarity: number
}

export interface ScoredVectorCandidate {
  id: string
  similarity: number
  utility: number
}

export interface VectorSearchDiagnosticResult {
  hits: VectorSearchHit[]
  belowThreshold: VectorSearchHit[]
}

export interface VectorIndexCacheOptions {
  dim?: number
  maxBytes?: number
  idleTtlMs?: number
  initialCapacity?: number
  clock?: Clock
}

interface VectorLoadRow {
  id: string
  project: string
  scope: string
  type: string
  timestamp: number
  retrieval_count: number
  usage_count: number
  embedding: Uint8Array | null
  embedding_dim: number
}

export function encodeFloat32Blob(vector: EmbeddingVector, dim: number): Uint8Array {
  const normalized = truncateAndNormalizeMrl(vector, dim)
  return new Uint8Array(normalized.buffer, normalized.byteOffset, normalized.byteLength)
}

export function decodeFloat32Blob(blob: unknown, expectedDim?: number): Float32Array | null {
  if (!(blob instanceof Uint8Array)) return null
  if (blob.byteLength === 0 || blob.byteLength % 4 !== 0) return null
  const floatLen = blob.byteLength / 4
  if (expectedDim !== undefined && floatLen < expectedDim) return null

  let view: Float32Array
  if (blob.byteOffset % 4 === 0) {
    view = new Float32Array(blob.buffer, blob.byteOffset, floatLen)
  } else {
    const alignedCopy = blob.slice()
    view = new Float32Array(alignedCopy.buffer, 0, floatLen)
  }

  return expectedDim !== undefined && floatLen > expectedDim
    ? view.slice(0, expectedDim)
    : view.slice()
}

function normalizeScopeValue(value: string): RecordScope {
  if (value === 'global' || value === 'environment' || value === 'project') {
    return value
  }
  return 'project'
}

function readSqliteDataVersion(db: Database): number | null {
  try {
    const row = db.query<{ data_version: number }, []>('PRAGMA data_version').get()
    return typeof row?.data_version === 'number' && Number.isFinite(row.data_version)
      ? row.data_version
      : null
  } catch {
    return null
  }
}

class NamespaceVectorBuffer {
  readonly namespace: string
  readonly dim: number
  capacity: number
  count: number
  vectors: Float32Array
  slotToId: string[]
  idToSlot: Map<string, number>
  projects: string[]
  scopes: RecordScope[]
  types: RecordType[]
  timestamps: Float64Array
  utilities: Float32Array
  lastAccessedAt: number
  dataVersion: number | null

  constructor(
    namespace: string,
    dim: number,
    initialCapacity: number,
    now: number,
    dataVersion: number | null = null
  ) {
    this.namespace = namespace
    this.dim = dim
    this.capacity = Math.max(1, initialCapacity)
    this.count = 0
    this.vectors = new Float32Array(this.capacity * dim)
    this.slotToId = new Array<string>(this.capacity)
    this.idToSlot = new Map<string, number>()
    this.projects = new Array<string>(this.capacity)
    this.scopes = new Array<RecordScope>(this.capacity)
    this.types = new Array<RecordType>(this.capacity)
    this.timestamps = new Float64Array(this.capacity)
    this.utilities = new Float32Array(this.capacity)
    this.lastAccessedAt = now
    this.dataVersion = dataVersion
  }

  get byteLength(): number {
    return this.vectors.byteLength
  }

  ensureCapacity(minCapacity: number): void {
    if (minCapacity <= this.capacity) return
    let nextCapacity = this.capacity
    while (nextCapacity < minCapacity) {
      nextCapacity *= 2
    }

    const nextVectors = new Float32Array(nextCapacity * this.dim)
    nextVectors.set(this.vectors.subarray(0, this.count * this.dim))
    this.vectors = nextVectors

    const nextTimestamps = new Float64Array(nextCapacity)
    nextTimestamps.set(this.timestamps.subarray(0, this.count))
    this.timestamps = nextTimestamps

    const nextUtilities = new Float32Array(nextCapacity)
    nextUtilities.set(this.utilities.subarray(0, this.count))
    this.utilities = nextUtilities

    this.slotToId.length = nextCapacity
    this.projects.length = nextCapacity
    this.scopes.length = nextCapacity
    this.types.length = nextCapacity
    this.capacity = nextCapacity
  }

  upsert(meta: VectorRecordMetadata, normalizedVec: Float32Array): void {
    const existingSlot = this.idToSlot.get(meta.id)
    if (existingSlot !== undefined) {
      this.vectors.set(normalizedVec, existingSlot * this.dim)
      this.projects[existingSlot] = meta.project
      this.scopes[existingSlot] = meta.scope
      this.types[existingSlot] = meta.type
      this.timestamps[existingSlot] = meta.timestamp
      if (meta.utility !== undefined && Number.isFinite(meta.utility)) {
        this.utilities[existingSlot] = meta.utility
      }
      return
    }

    this.ensureCapacity(this.count + 1)
    const slot = this.count
    this.vectors.set(normalizedVec, slot * this.dim)
    this.slotToId[slot] = meta.id
    this.idToSlot.set(meta.id, slot)
    this.projects[slot] = meta.project
    this.scopes[slot] = meta.scope
    this.types[slot] = meta.type
    this.timestamps[slot] = meta.timestamp
    this.utilities[slot] = meta.utility !== undefined && Number.isFinite(meta.utility)
      ? meta.utility
      : DEFAULT_SMOOTHED_UTILITY
    this.count += 1
  }

  updateMetadata(meta: VectorRecordMetadata): boolean {
    const slot = this.idToSlot.get(meta.id)
    if (slot === undefined) return false
    this.projects[slot] = meta.project
    this.scopes[slot] = meta.scope
    this.types[slot] = meta.type
    this.timestamps[slot] = meta.timestamp
    if (meta.utility !== undefined && Number.isFinite(meta.utility)) {
      this.utilities[slot] = meta.utility
    }
    return true
  }

  remove(id: string): boolean {
    const slot = this.idToSlot.get(id)
    if (slot === undefined) return false

    const lastSlot = this.count - 1
    if (slot !== lastSlot) {
      const movedId = this.slotToId[lastSlot]
      const srcOffset = lastSlot * this.dim
      const dstOffset = slot * this.dim
      this.vectors.copyWithin(dstOffset, srcOffset, srcOffset + this.dim)
      this.slotToId[slot] = movedId
      this.idToSlot.set(movedId, slot)
      this.projects[slot] = this.projects[lastSlot]
      this.scopes[slot] = this.scopes[lastSlot]
      this.types[slot] = this.types[lastSlot]
      this.timestamps[slot] = this.timestamps[lastSlot]
      this.utilities[slot] = this.utilities[lastSlot]
    }

    this.idToSlot.delete(id)
    this.count = lastSlot
    return true
  }
}

export function selectBoundedVectorCandidates(
  qualified: ScoredVectorCandidate[],
  options: {
    limit: number
    tieEpsilon?: number
    scoreMargin?: number
    maxResults?: number
    vectorWeight?: number
    usageRatioWeight?: number
  }
): VectorSearchHit[] {
  const limit = Number.isFinite(options.limit) ? Math.max(0, Math.trunc(options.limit)) : 0
  if (limit === 0 || qualified.length === 0) return []

  const comparePrimary = (a: ScoredVectorCandidate, b: ScoredVectorCandidate): number =>
    b.similarity !== a.similarity
      ? b.similarity - a.similarity
      : b.utility - a.utility

  qualified.sort(comparePrimary)

  const tieEpsilon = typeof options.tieEpsilon === 'number' && Number.isFinite(options.tieEpsilon)
    ? Math.max(0, options.tieEpsilon)
    : 0
  const scoreMargin = typeof options.scoreMargin === 'number' && Number.isFinite(options.scoreMargin)
    ? Math.max(0, options.scoreMargin)
    : 0
  const expansionMargin = Math.max(tieEpsilon, scoreMargin)

  let selected: ScoredVectorCandidate[]
  if (qualified.length <= limit) {
    selected = qualified
  } else if (expansionMargin <= 0) {
    selected = qualified.slice(0, limit)
  } else {
    const minKeepSim = qualified[limit - 1]!.similarity - expansionMargin
    let endIdx = limit
    while (endIdx < qualified.length && qualified[endIdx]!.similarity >= minKeepSim) {
      endIdx += 1
    }
    const hardCap = options.maxResults !== undefined && Number.isFinite(options.maxResults)
      ? Math.max(limit, Math.trunc(options.maxResults))
      : endIdx
    if (endIdx <= hardCap) {
      selected = qualified.slice(0, endIdx)
    } else {
      const vecWeight = typeof options.vectorWeight === 'number' && Number.isFinite(options.vectorWeight)
        ? Math.max(0, options.vectorWeight)
        : 1
      const utilWeight = typeof options.usageRatioWeight === 'number' && Number.isFinite(options.usageRatioWeight)
        ? Math.max(0, options.usageRatioWeight)
        : 0
      const overflow = qualified.slice(limit, endIdx)
      overflow.sort((a, b) => {
        if (utilWeight === 0) {
          const utilDiff = b.utility - a.utility
          if (utilDiff !== 0) return utilDiff
          return b.similarity - a.similarity
        }
        const estDiff = (b.similarity * vecWeight + b.utility * utilWeight)
          - (a.similarity * vecWeight + a.utility * utilWeight)
        if (estDiff !== 0) return estDiff
        return comparePrimary(a, b)
      })
      selected = [...qualified.slice(0, limit), ...overflow.slice(0, hardCap - limit)]
      selected.sort(comparePrimary)
    }
  }

  return selected.map(({ id, similarity }) => ({ id, similarity }))
}

export class VectorIndexCache {
  readonly dim: number
  readonly maxBytes: number
  readonly idleTtlMs: number
  readonly initialCapacity: number
  private readonly clock: Clock
  private readonly caches = new Map<string, NamespaceVectorBuffer>()
  private cachedTotalBytes = 0

  constructor(options: VectorIndexCacheOptions = {}) {
    this.dim = options.dim ?? DEFAULT_SERVER_EMBEDDING_DIM
    this.maxBytes = Math.max(0, Math.trunc(options.maxBytes ?? DEFAULT_VECTOR_MAX_BYTES))
    this.idleTtlMs = Math.max(0, Math.trunc(options.idleTtlMs ?? DEFAULT_VECTOR_IDLE_TTL_MS))
    this.initialCapacity = Math.max(1, Math.trunc(options.initialCapacity ?? DEFAULT_INITIAL_VECTOR_CAPACITY))
    this.clock = options.clock ?? systemClock
  }

  totalBytes(): number {
    return this.cachedTotalBytes
  }

  isLoaded(namespace: string): boolean {
    const validNs = validateNamespace(namespace)
    return this.caches.has(validNs)
  }

  listLoadedNamespaces(): string[] {
    return Array.from(this.caches.keys())
  }

  invalidate(namespace: string): boolean {
    const validNs = validateNamespace(namespace)
    return this.evictNamespace(validNs)
  }

  clear(): void {
    this.caches.clear()
    this.cachedTotalBytes = 0
  }

  evictIdle(excludeNamespace?: string, nowMs?: number): number {
    if (this.idleTtlMs <= 0) return 0
    const now = nowMs ?? this.clock.now()
    let evicted = 0
    for (const [ns, buf] of Array.from(this.caches.entries())) {
      if (ns === excludeNamespace) continue
      if (now - buf.lastAccessedAt >= this.idleTtlMs) {
        if (this.evictNamespace(ns)) evicted += 1
      }
    }
    return evicted
  }

  ensureLoaded(namespace: string, db: Database): NamespaceVectorBuffer {
    const validNs = validateNamespace(namespace)
    const now = this.clock.now()
    this.evictIdle(validNs, now)

    const currentDataVersion = readSqliteDataVersion(db)
    const existing = this.caches.get(validNs)
    if (existing) {
      if (currentDataVersion === null || existing.dataVersion === currentDataVersion) {
        this.touchBuffer(existing, now)
        return existing
      }
      // External SQLite writes (e.g. live import CLI) bump PRAGMA data_version; reload transparently.
      this.evictNamespace(validNs)
    }

    const rows = db
      .query<VectorLoadRow, [number]>(
        `SELECT id, project, scope, type, timestamp, retrieval_count, usage_count, embedding, embedding_dim
         FROM memories
         WHERE deprecated = 0 AND embedding IS NOT NULL AND embedding_dim >= ?`
      )
      .all(this.dim)

    const buf = new NamespaceVectorBuffer(
      validNs,
      this.dim,
      rows.length > 0 ? rows.length : this.initialCapacity,
      now,
      currentDataVersion
    )

    for (const row of rows) {
      const decoded = decodeFloat32Blob(row.embedding, this.dim)
      if (!decoded) continue
      let normalized: Float32Array
      try {
        normalized = truncateAndNormalizeMrl(decoded, this.dim)
      } catch {
        continue
      }
      buf.upsert(
        {
          id: row.id,
          project: row.project ?? '',
          scope: normalizeScopeValue(row.scope),
          type: row.type as RecordType,
          timestamp: Number.isFinite(row.timestamp) ? row.timestamp : 0,
          utility: computeSmoothedUtility({
            retrievalCount: row.retrieval_count,
            usageCount: row.usage_count
          } as MemoryRecord)
        },
        normalized
      )
    }

    this.evictToBudget(validNs, buf.byteLength)
    this.caches.set(validNs, buf)
    this.cachedTotalBytes += buf.byteLength
    this.evictOverCap(validNs)
    return buf
  }

  upsert(namespace: string, meta: VectorRecordMetadata, embedding: EmbeddingVector): boolean {
    const validNs = validateNamespace(namespace)
    const buf = this.caches.get(validNs)
    if (!buf) return false

    const normalized = truncateAndNormalizeMrl(embedding, this.dim)
    const now = this.clock.now()
    const prevBytes = buf.byteLength
    buf.upsert(meta, normalized)
    const delta = buf.byteLength - prevBytes
    if (delta !== 0) {
      this.cachedTotalBytes += delta
    }
    this.touchBuffer(buf, now)
    if (delta > 0) {
      this.evictOverCap(validNs)
    }
    return true
  }

  batchUpsert(
    namespace: string,
    items: Array<{ meta: VectorRecordMetadata; embedding: EmbeddingVector }>
  ): number {
    const validNs = validateNamespace(namespace)
    const buf = this.caches.get(validNs)
    if (!buf || items.length === 0) return 0

    const now = this.clock.now()
    const prevBytes = buf.byteLength
    let applied = 0
    for (const item of items) {
      let normalized: Float32Array
      try {
        normalized = truncateAndNormalizeMrl(item.embedding, this.dim)
      } catch {
        continue
      }
      buf.upsert(item.meta, normalized)
      applied += 1
    }
    const delta = buf.byteLength - prevBytes
    if (delta !== 0) {
      this.cachedTotalBytes += delta
    }
    this.touchBuffer(buf, now)
    if (delta > 0) {
      this.evictOverCap(validNs)
    }
    return applied
  }

  remove(namespace: string, id: string): boolean {
    const validNs = validateNamespace(namespace)
    const buf = this.caches.get(validNs)
    if (!buf) return false
    const removed = buf.remove(id)
    this.touchBuffer(buf, this.clock.now())
    return removed
  }

  updateMetadata(namespace: string, meta: VectorRecordMetadata): boolean {
    const validNs = validateNamespace(namespace)
    const buf = this.caches.get(validNs)
    if (!buf) return false
    const updated = buf.updateMetadata(meta)
    if (updated) {
      this.touchBuffer(buf, this.clock.now())
    }
    return updated
  }

  searchDiagnostic(
    namespace: string,
    db: Database,
    options: VectorSearchOptions
  ): VectorSearchDiagnosticResult {
    return this.searchInternal(namespace, db, options, true)
  }

  private searchInternal(
    namespace: string,
    db: Database,
    options: VectorSearchOptions,
    collectBelowThreshold: boolean
  ): VectorSearchDiagnosticResult {
    const buf = this.ensureLoaded(namespace, db)
    const limit = Number.isFinite(options.limit) ? Math.max(0, Math.trunc(options.limit)) : 0
    if (limit === 0 || buf.count === 0) {
      return { hits: [], belowThreshold: [] }
    }

    let q: Float32Array
    try {
      q = truncateAndNormalizeMrl(options.queryVector, this.dim)
    } catch {
      return { hits: [], belowThreshold: [] }
    }

    const threshold = options.similarityThreshold ?? 0
    const normalizedFilter = normalizeMemoryFilter({
      project: options.project,
      ancestorProjects: options.ancestorProjects,
      linkedWorkspaces: options.linkedWorkspaces,
      includeGlobal: options.includeGlobal,
      includeEnvironment: options.includeEnvironment,
      onlySharedScopes: options.onlySharedScopes,
      type: options.type,
      types: options.types,
      excludeType: options.excludeType,
      excludeId: options.excludeId,
      excludeIds: options.excludeIds,
      maxTimestamp: options.maxTimestamp
    })
    const projectSet = normalizedFilter.allowedProjects.length > 0
      ? new Set(normalizedFilter.allowedProjects)
      : null
    const includeGlobal = normalizedFilter.includeGlobal
    const includeEnv = normalizedFilter.includeEnvironment
    const onlySharedScopes = normalizedFilter.onlySharedScopes
    const typesSet = normalizedFilter.allowedTypes && normalizedFilter.allowedTypes.length > 0
      ? new Set<RecordType>(normalizedFilter.allowedTypes)
      : null
    const excludeType = normalizedFilter.excludeType
    const excludeIdSet = normalizedFilter.excludedIds.length > 0
      ? new Set(normalizedFilter.excludedIds)
      : null
    const hasMaxTimestamp = normalizedFilter.maxTimestamp !== undefined
    const maxTimestamp = normalizedFilter.maxTimestamp ?? 0
    const scopeSet = options.scopes && options.scopes.length > 0 ? new Set(options.scopes) : null

    const qualified: ScoredVectorCandidate[] = []
    const belowThreshold: VectorSearchHit[] = []

    const dim = this.dim
    const count = buf.count
    const vectors = buf.vectors

    for (let slot = 0; slot < count; slot += 1) {
      const id = buf.slotToId[slot]
      if (excludeIdSet && excludeIdSet.has(id)) continue

      const recType = buf.types[slot]
      if (typesSet && !typesSet.has(recType)) continue
      if (excludeType && recType === excludeType) continue

      if (hasMaxTimestamp && buf.timestamps[slot] >= maxTimestamp) continue

      const scope = buf.scopes[slot]
      if (scopeSet && !scopeSet.has(scope)) continue
      if (options.exactProject !== undefined && buf.projects[slot] !== options.exactProject) continue
      if (projectSet) {
        const matchesProject = projectSet.has(buf.projects[slot])
        const matchesShared = (includeGlobal && scope === 'global') || (includeEnv && scope === 'environment')
        if (!matchesProject && !matchesShared) continue
      } else if (onlySharedScopes) {
        const matchesShared = scope === 'global' || (includeEnv && scope === 'environment')
        if (!matchesShared) continue
      }

      const base = slot * dim
      let dot = 0
      for (let d = 0; d < dim; d += 1) {
        dot += vectors[base + d] * q[d]
      }

      if (dot < threshold) {
        if (collectBelowThreshold) {
          belowThreshold.push({ id, similarity: dot })
        }
        continue
      }

      qualified.push({ id, similarity: dot, utility: buf.utilities[slot] ?? DEFAULT_SMOOTHED_UTILITY })
    }

    const selectedHits = selectBoundedVectorCandidates(qualified, {
      limit,
      tieEpsilon: options.tieEpsilon,
      scoreMargin: options.scoreMargin,
      maxResults: options.maxResults,
      vectorWeight: options.vectorWeight,
      usageRatioWeight: options.usageRatioWeight
    })

    if (collectBelowThreshold && belowThreshold.length > 0) {
      belowThreshold.sort((a, b) => b.similarity - a.similarity)
      if (belowThreshold.length > limit) {
        belowThreshold.length = limit
      }
    }

    return { hits: selectedHits, belowThreshold }
  }

  private touchBuffer(buf: NamespaceVectorBuffer, now: number): void {
    this.caches.delete(buf.namespace)
    buf.lastAccessedAt = now
    this.caches.set(buf.namespace, buf)
  }

  private evictNamespace(namespace: string): boolean {
    const existing = this.caches.get(namespace)
    if (!existing) return false
    this.caches.delete(namespace)
    this.cachedTotalBytes = Math.max(0, this.cachedTotalBytes - existing.byteLength)
    return true
  }

  private evictToBudget(incomingNamespace: string, incomingBytes: number): void {
    if (this.maxBytes <= 0) return
    while (this.cachedTotalBytes + incomingBytes > this.maxBytes && this.caches.size > 0) {
      const oldestKey = this.findOldestNamespaceExcept(incomingNamespace)
      if (!oldestKey) break
      this.evictNamespace(oldestKey)
    }
  }

  private evictOverCap(protectedNamespace: string): void {
    if (this.maxBytes <= 0) return
    while (this.cachedTotalBytes > this.maxBytes && this.caches.size > 1) {
      const oldestKey = this.findOldestNamespaceExcept(protectedNamespace)
      if (!oldestKey) break
      this.evictNamespace(oldestKey)
    }
  }

  private findOldestNamespaceExcept(excluded: string): string | undefined {
    for (const key of this.caches.keys()) {
      if (key !== excluded) return key
    }
    return undefined
  }
}
