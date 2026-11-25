import { computeEntityIdf } from '../../entities.js'
import { systemClock, type Clock, type MemoryStore } from '../../ports.js'
import { serializeRecord } from '../../records.js'
import { normalizeRelations, relationsSignature, upsertRelation } from '../../relations.js'
import { buildRecordSnippet, truncateSnippet } from '../../shared.js'
import type { MemoryRecord, RetrievalSettings } from '../../types.js'
import { buildAction, buildErrorResult, buildResult, toErrorMessage } from './shared.js'
import type { MaintenanceRunResult } from './types.js'

const ENTITY_MIN_DF = 2
const ENTITY_MAX_DF_RATIO = 0.1
const ENTITY_BUCKET_CAP = 40
const ENTITY_WEIGHT_MULTIPLIER = 0.4
const ENTITY_MIN_EDGE_WEIGHT = 0.1
const DEFAULT_CONTENT_SIZE_MARGIN = 16_000

export type EntityPairCandidate = {
  a: string
  b: string
  sharedEntities: string[]
  weight: number
}

export interface RunEntityOverlapDeps {
  store: Pick<MemoryStore, 'iterate' | 'getByIds' | 'batchUpdate'>
  clock?: Clock
  maxSerializedBytes?: number
  logger?: {
    info(msg: string): void
    warn(msg: string): void
    error(msg: string): void
  }
}

export async function runEntityOverlapDiscoveryCore(
  dryRun: boolean,
  settings: Pick<RetrievalSettings, 'maxRelationsPerRecord'>,
  deps: RunEntityOverlapDeps
): Promise<MaintenanceRunResult> {
  const clock = deps.clock ?? systemClock
  const sizeMargin = deps.maxSerializedBytes ?? DEFAULT_CONTENT_SIZE_MARGIN
  const log = deps.logger ?? {
    info: (msg: string) => console.error(msg),
    warn: (msg: string) => console.warn(msg),
    error: (msg: string) => console.error(msg)
  }

  const actions: MaintenanceRunResult['actions'] = []
  const candidates: MaintenanceRunResult['candidates'] = []
  let scanned = 0
  let withEntities = 0
  let eligibleEntities = 0
  let pairs = 0
  let updated = 0
  let skipped = 0
  let errors = 0

  try {
    const recordsById = new Map<string, MemoryRecord>()
    const initialRelationsById = new Map<string, string>()
    for await (const record of deps.store.iterate({ filter: { excludeDeprecated: true }, includeEmbeddings: false })) {
      scanned += 1
      recordsById.set(record.id, record)
      initialRelationsById.set(record.id, relationsSignature(record.relations))
      if (record.entities && record.entities.length > 0) withEntities += 1
    }

    const buckets = buildEntityBuckets(recordsById)
    const corpusSize = recordsById.size
    const maxDf = Math.max(ENTITY_MIN_DF, Math.floor(corpusSize * ENTITY_MAX_DF_RATIO))

    const idfByEntity = new Map<string, number>()
    for (const [entity, ids] of buckets) {
      if (ids.length < ENTITY_MIN_DF || ids.length > maxDf || ids.length > ENTITY_BUCKET_CAP) continue
      idfByEntity.set(entity, computeEntityIdf(ids.length, corpusSize))
    }
    eligibleEntities = idfByEntity.size

    const pairCandidates = buildPairCandidates(buckets, idfByEntity)
    pairs = pairCandidates.length

    const changedRecordIds = new Set<string>()
    const maxRelationsPerRecord = Math.max(0, Math.trunc(settings.maxRelationsPerRecord))
    const now = new Date(clock.now()).toISOString()

    const pendingWrites = new Map<string, MemoryRecord>()
    const addedPairs: EntityPairCandidate[] = []
    for (const pair of pairCandidates) {
      const a = recordsById.get(pair.a)
      const b = recordsById.get(pair.b)
      if (!a || !b) {
        skipped += 1
        continue
      }
      if (hasAnyRelation(a, b.id) || hasAnyRelation(b, a.id)) {
        skipped += 1
        continue
      }

      const changedA = upsertRelation(a, { targetId: b.id, kind: 'shares_entity', weight: pair.weight, now })
      const changedB = upsertRelation(b, { targetId: a.id, kind: 'shares_entity', weight: pair.weight, now })
      if (changedA) {
        pendingWrites.set(a.id, a)
        changedRecordIds.add(a.id)
      }
      if (changedB) {
        pendingWrites.set(b.id, b)
        changedRecordIds.add(b.id)
      }
      if (changedA || changedB) {
        addedPairs.push(pair)
      }
    }

    for (const [id, record] of Array.from(pendingWrites.entries())) {
      capSharesEntityRelations(record, maxRelationsPerRecord)
      if (Number.isFinite(sizeMargin) && serializeRecord(record).length > sizeMargin) {
        trimSharesEntityRelations(record, sizeMargin)
      }
      if (relationsSignature(record.relations) === initialRelationsById.get(id)) {
        pendingWrites.delete(id)
        changedRecordIds.delete(id)
      } else {
        changedRecordIds.add(id)
      }
    }

    let effectiveRecordIds: Set<string>
    if (!dryRun && pendingWrites.size > 0) {
      const hydrated = await deps.store.getByIds(Array.from(pendingWrites.keys()), { includeEmbeddings: true })
      const hydratedById = new Map(hydrated.map(record => [record.id, record]))
      const toPersist: MemoryRecord[] = []
      for (const [id, pending] of pendingWrites) {
        const fresh = hydratedById.get(id)
        if (!fresh) {
          errors += 1
          log.warn(`Entity overlap discovery could not hydrate record ${id} for update`)
          continue
        }
        fresh.relations = pending.relations
        toPersist.push(fresh)
      }

      effectiveRecordIds = new Set<string>()
      if (toPersist.length > 0) {
        const result = await deps.store.batchUpdate(toPersist, {})
        if (result.failed > 0) {
          errors += result.failed
          log.warn(`Failed to persist ${result.failed} entity-edge records`)
        }
        updated = result.updated
        if (result.updated > 0) {
          for (const persisted of toPersist) {
            effectiveRecordIds.add(persisted.id)
          }
        }
      }
    } else {
      updated = changedRecordIds.size
      effectiveRecordIds = changedRecordIds
    }

    for (const pair of addedPairs) {
      const a = recordsById.get(pair.a)
      const b = recordsById.get(pair.b)
      if (!a || !b) continue
      const keptOnA = hasSharesEntity(a, b.id) && effectiveRecordIds.has(a.id)
      const keptOnB = hasSharesEntity(b, a.id) && effectiveRecordIds.has(b.id)
      if (!keptOnA && !keptOnB) continue

      const primary = keptOnA ? a : b
      const target = keptOnA ? b : a
      actions.push(buildAction({
        type: 'update',
        recordId: primary.id,
        snippet: truncateSnippet(buildRecordSnippet(primary)),
        reason: `shares_entity ${target.id} via ${pair.sharedEntities.join(', ')}`,
        details: {
          targetId: target.id,
          kind: 'shares_entity',
          sharedEntities: pair.sharedEntities.join(', '),
          weight: pair.weight
        }
      }))
    }
  } catch (error) {
    errors += 1
    log.error(`Entity overlap discovery failed: ${toErrorMessage(error)}`)
    return buildErrorResult(
      actions,
      { scanned, withEntities, eligibleEntities, pairs, updated, skipped, errors },
      candidates,
      error
    )
  }

  log.info(`Entity overlap discovery complete: ${pairs} pairs, ${updated} records updated, ${skipped} skipped`)
  return buildResult(actions, { scanned, withEntities, eligibleEntities, pairs, updated, skipped, errors }, candidates)
}

export function buildEntityBuckets(recordsById: Map<string, MemoryRecord>): Map<string, string[]> {
  const buckets = new Map<string, string[]>()
  for (const record of recordsById.values()) {
    for (const entity of new Set(record.entities ?? [])) {
      const bucket = buckets.get(entity)
      if (bucket) bucket.push(record.id)
      else buckets.set(entity, [record.id])
    }
  }
  return buckets
}

export function buildPairCandidates(
  buckets: Map<string, string[]>,
  idfByEntity: Map<string, number>
): EntityPairCandidate[] {
  const sharedByPair = new Map<string, string[]>()
  for (const [entity, ids] of buckets) {
    if (!idfByEntity.has(entity)) continue
    const sorted = [...ids].sort()
    for (let i = 0; i < sorted.length; i += 1) {
      for (let j = i + 1; j < sorted.length; j += 1) {
        const key = `${sorted[i]}\0${sorted[j]}`
        const shared = sharedByPair.get(key)
        if (shared) shared.push(entity)
        else sharedByPair.set(key, [entity])
      }
    }
  }

  const pairs: EntityPairCandidate[] = []
  for (const [key, sharedEntities] of sharedByPair) {
    const idfSum = sharedEntities.reduce((sum, entity) => sum + (idfByEntity.get(entity) ?? 0), 0)
    const weight = Math.min(1, ENTITY_WEIGHT_MULTIPLIER * idfSum)
    if (weight < ENTITY_MIN_EDGE_WEIGHT) continue
    const [a, b] = key.split('\0')
    pairs.push({ a, b, sharedEntities: [...sharedEntities].sort(), weight })
  }

  return pairs.sort((a, b) => {
    if (b.weight !== a.weight) return b.weight - a.weight
    return `${a.a}:${a.b}`.localeCompare(`${b.a}:${b.b}`)
  })
}

function hasAnyRelation(record: MemoryRecord, targetId: string): boolean {
  return Boolean(record.relations?.some(relation => relation.targetId === targetId))
}

function hasSharesEntity(record: MemoryRecord, targetId: string): boolean {
  return Boolean(record.relations?.some(relation => relation.kind === 'shares_entity' && relation.targetId === targetId))
}

export function capSharesEntityRelations(record: MemoryRecord, maxRelationsPerRecord: number): boolean {
  const relations = normalizeRelations(record.relations)
  const others = relations.filter(relation => relation.kind !== 'shares_entity')
  const sharesEntity = relations
    .filter(relation => relation.kind === 'shares_entity')
    .sort((a, b) => {
      if (b.weight !== a.weight) return b.weight - a.weight
      return a.targetId.localeCompare(b.targetId)
    })
  const capped = maxRelationsPerRecord <= 0 ? [] : sharesEntity.slice(0, maxRelationsPerRecord)
  if (capped.length === sharesEntity.length) return false
  record.relations = [...others, ...capped]
  return true
}

export function trimSharesEntityRelations(record: MemoryRecord, sizeMargin: number): void {
  while (serializeRecord(record).length > sizeMargin) {
    const relations = normalizeRelations(record.relations)
    const sharesEntity = relations.filter(relation => relation.kind === 'shares_entity')
    if (sharesEntity.length === 0) return
    const weakest = sharesEntity.reduce((min, relation) => (relation.weight < min.weight ? relation : min))
    record.relations = relations.filter(relation => relation !== weakest)
  }
}
