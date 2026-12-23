import type { EmbeddingClient } from '../../embeddings.js'
import { completeWithTool } from '../../llm-helpers.js'
import { isPlainObject } from '../../parsing.js'
import {
  systemClock,
  type Clock,
  type CurrentnessVerdictCache,
  type LlmTransport,
  type MemoryDeprecationStore,
  type MemoryStore,
  type TokenUsageRecorder
} from '../../ports.js'
import { getRecordEvidenceTimestamp } from '../../records.js'
import { offsetSimilarityThreshold } from '../../settings-schema.js'
import { buildCandidateRecord, buildRecordSnippet } from '../../shared.js'
import type { DiscoveryRecord, MaintenanceCandidateGroup, MaintenanceSettings, MemoryRecord } from '../../types.js'
import { MaintenanceRefusal, validateMaintenanceCompletion } from '../completion.js'
import { markDeprecatedCore } from '../operations.js'
import {
  CURRENTNESS_MAX_TOKENS,
  CURRENTNESS_PROMPT,
  CURRENTNESS_TOOL,
  buildGeneralizationInput
} from '../prompts.js'
import { fetchRecordsFromStore, isValidEmbedding } from '../scans.js'
import { applyActionWithDryRun, buildActionFromRecord, buildErrorResult, buildResult, toErrorMessage } from './shared.js'
import type { MaintenanceRunResult, ProgressCallback } from './types.js'

const CURRENTNESS_SIMILARITY_THRESHOLD = 0.7
const CURRENTNESS_CONSOLIDATION_OFFSET = 0.05
const CURRENTNESS_SEARCH_LIMIT = 12
const CURRENTNESS_MAX_CLUSTER_SIZE = 8

function resolveCurrentnessSimilarityThreshold(maintenance: MaintenanceSettings): number {
  const consolidation = maintenance.consolidationThreshold
  if (typeof consolidation === 'number' && Number.isFinite(consolidation)) {
    return offsetSimilarityThreshold(consolidation, -CURRENTNESS_CONSOLIDATION_OFFSET, { min: 0.4 })
  }
  return CURRENTNESS_SIMILARITY_THRESHOLD
}

export type CurrentnessVerdictKind = 'current' | 'historical_useful' | 'superseded'

export type CurrentnessVerdict = {
  id: string
  verdict: CurrentnessVerdictKind
  reason: string
  supersedingRecordId?: string
}

export type CurrentnessCandidate = DiscoveryRecord & { embedding: number[] }

export type CurrentnessClusterMember = {
  record: CurrentnessCandidate
  similarity: number
}

export type CurrentnessCluster = {
  id: string
  records: CurrentnessCandidate[]
  members: CurrentnessClusterMember[]
}

export interface RunCurrentnessCheckDeps {
  store: MemoryDeprecationStore & Pick<MemoryStore, 'query' | 'vectorSearchSimilar'>
  embedder: Pick<EmbeddingClient, 'dimensions'>
  llm: LlmTransport
  model: string
  maxTokens: number
  clock?: Clock
  tokenUsage?: TokenUsageRecorder
  verdictCache?: CurrentnessVerdictCache
  logger?: {
    info(msg: string): void
    warn(msg: string): void
  }
}

export async function runCurrentnessCheckCore(
  dryRun: boolean,
  maintenance: MaintenanceSettings,
  deps: RunCurrentnessCheckDeps,
  onProgress?: ProgressCallback
): Promise<MaintenanceRunResult> {
  const clock = deps.clock ?? systemClock
  const log = deps.logger ?? {
    info: (msg: string) => console.error(msg),
    warn: (msg: string) => console.warn(msg)
  }

  const actions: MaintenanceRunResult['actions'] = []
  const candidateGroups: MaintenanceCandidateGroup[] = []
  let candidates = 0
  let clusters = 0
  let checked = 0
  let cachedHits = 0
  let current = 0
  let historical = 0
  let deprecated = 0
  let singletons = 0
  let refused = 0
  let errors = 0

  const markCurrentnessChecked = async (records: DiscoveryRecord[], checkedAt: number): Promise<number> => {
    if (records.length === 0) return 0
    try {
      const ids = records.map(record => record.id)
      const updated = await deps.store.patchMany(ids, { lastCurrentnessCheck: checkedAt })
      return Math.max(0, ids.length - updated)
    } catch (error) {
      log.warn(`Currentness checked marker failed: ${toErrorMessage(error)}`)
      return records.length
    }
  }

  try {
    log.info('Starting currentness check')
    if (!dryRun && deps.verdictCache) {
      await deps.verdictCache.cleanupCurrentnessNoChange(maintenance.currentnessNoChangeBackoffDays)
    }
    const currentnessResult = await findCurrentnessClustersCore(
      deps.store,
      maintenance,
      {
        embedder: deps.embedder,
        clock
      }
    )
    candidates = currentnessResult.candidates
    const currentnessClusters = currentnessResult.clusters
    singletons = currentnessResult.singletons.length
    clusters = currentnessClusters.length

    const currentnessThreshold = resolveCurrentnessSimilarityThreshold(maintenance)
    if (currentnessClusters.length > 0) {
      candidateGroups.push(...currentnessClusters.map(cluster => ({
        id: cluster.id,
        label: `Currentness cluster ${cluster.id.split('-').at(-1) ?? ''}`.trim(),
        reason: `embedding similarity >= ${Math.round(currentnessThreshold * 100)}%`,
        records: cluster.members.map(member =>
          buildCandidateRecord(member.record, member.similarity === 1 ? 'embedding seed' : 'embedding neighbor', {
            similarity: member.similarity,
            timestamp: member.record.timestamp ?? 0
          })
        )
      })))
    }

    for (let i = 0; i < currentnessClusters.length; i += 1) {
      const cluster = currentnessClusters[i]
      if (onProgress) {
        onProgress({
          current: i + 1,
          total: currentnessClusters.length,
          message: `Checking currentness cluster ${i + 1}/${currentnessClusters.length}`
        })
      }

      let checkedAt: number | undefined
      try {
        const cachedHit = deps.verdictCache
          ? await deps.verdictCache.loadCurrentnessNoChange(cluster.records, {
              backoffDays: maintenance.currentnessNoChangeBackoffDays,
              dryRun
            })
          : false
        if (cachedHit) {
          cachedHits += 1
          checkedAt = clock.now()
          continue
        }

        const verdicts = await checkCurrentnessClusterCore(cluster.records, deps.llm, {
          model: deps.model,
          maxTokens: deps.maxTokens,
          clock,
          tokenUsage: deps.tokenUsage
        })
        checked += cluster.records.length
        const evaluatedAt = clock.now()
        let clusterDeprecated = 0

        for (const verdict of verdicts) {
          if (verdict.verdict === 'current') {
            current += 1
            continue
          }
          if (verdict.verdict === 'historical_useful') {
            historical += 1
            continue
          }

          const record = cluster.records.find(candidate => candidate.id === verdict.id)
          if (!record) continue
          const supersedingRecordId = verdict.supersedingRecordId
          if (!supersedingRecordId) throw new Error(`Missing superseding record for ${verdict.id}`)

          const action = buildActionFromRecord({
            type: 'deprecate',
            record,
            reason: verdict.reason,
            details: {
              currentnessVerdict: verdict.verdict,
              supersedingRecordId
            }
          })

          const applied = await applyActionWithDryRun(
            dryRun,
            actions,
            action,
            () => markDeprecatedCore(record.id, deps.store, {
              reason: `currentness:superseded-by:${supersedingRecordId}`,
              supersedingRecordId
            }, clock)
          )
          if (!applied) throw new Error(`Currentness record no longer exists: ${record.id}`)
          deprecated += 1
          clusterDeprecated += 1
        }

        if (!dryRun && clusterDeprecated === 0 && deps.verdictCache) {
          const saved = await deps.verdictCache.saveCurrentnessNoChange(cluster.records, deps.model, evaluatedAt)
          if (!saved) throw new Error('Failed to persist currentness no-change verdict')
        }
        checkedAt = evaluatedAt
      } catch (error) {
        if (error instanceof MaintenanceRefusal) {
          refused += 1
          log.warn(error.message)
          checkedAt = clock.now()
        } else {
          errors += 1
          log.warn(`Currentness cluster ${cluster.id} failed: ${toErrorMessage(error)}`)
        }
      } finally {
        if (!dryRun && checkedAt !== undefined) {
          const failed = await markCurrentnessChecked(cluster.records, checkedAt)
          if (failed > 0) {
            errors += failed
            log.warn(`Currentness cluster ${cluster.id}: failed to mark ${failed}/${cluster.records.length} records as checked`)
          }
        }
      }
    }

    if (!dryRun && currentnessResult.singletons.length > 0) {
      const failed = await markCurrentnessChecked(currentnessResult.singletons, clock.now())
      if (failed > 0) {
        errors += failed
        log.warn(`Currentness check: failed to mark ${failed}/${currentnessResult.singletons.length} singleton records as checked`)
      }
    }
  } catch (error) {
    return buildErrorResult(
      actions,
      { candidates, clusters, singletons, checked, cachedHits, current, historical, deprecated, refused, errors },
      candidateGroups,
      error
    )
  }

  log.info(`Currentness check complete: ${deprecated} deprecated, ${historical} historical, ${current} current, ${cachedHits} cached, ${errors} errors`)
  return buildResult(
    actions,
    { candidates, clusters, singletons, checked, cachedHits, current, historical, deprecated, refused, errors },
    candidateGroups
  )
}

export async function findCurrentnessClustersCore(
  store: Pick<MemoryStore, 'query' | 'vectorSearchSimilar'>,
  maintenance: MaintenanceSettings,
  options: {
    embedder: Pick<EmbeddingClient, 'dimensions'>
    clock?: Clock
  }
): Promise<{ candidates: number; clusters: CurrentnessCluster[]; singletons: CurrentnessCandidate[] }> {
  const clock = options.clock ?? systemClock
  const embeddingDim = options.embedder.dimensions
  const records = await fetchRecordsFromStore(store, { excludeDeprecated: true, type: 'discovery' }, true)

  const candidates = records.filter((record): record is CurrentnessCandidate =>
    record.type === 'discovery'
    && !record.deprecated
    && isValidEmbedding(record.embedding, embeddingDim)
  )
  const recheckCutoffValue = Math.trunc(clock.now() - maintenance.currentnessRecheckDays * 24 * 60 * 60 * 1000)
  const dueCandidates = candidates.filter(record => !wasRecentlyCurrentnessChecked(record, recheckCutoffValue))
  const candidatesByProject = new Map<string, CurrentnessCandidate[]>()
  for (const record of candidates) {
    const project = record.project ?? ''
    if (!candidatesByProject.has(project)) candidatesByProject.set(project, [])
    candidatesByProject.get(project)!.push(record)
  }

  const clusters: CurrentnessCluster[] = []
  const singletonById = new Map<string, CurrentnessCandidate>()
  const currentnessThreshold = resolveCurrentnessSimilarityThreshold(maintenance)
  let clusterIndex = 0

  for (const projectCandidates of candidatesByProject.values()) {
    const candidateById = new Map(projectCandidates.map(record => [record.id, record]))
    const dueIds = new Set(
      projectCandidates
        .filter(record => !wasRecentlyCurrentnessChecked(record, recheckCutoffValue))
        .map(record => record.id)
    )
    const seen = new Set<string>()

    for (const record of projectCandidates) {
      if (!dueIds.has(record.id)) continue
      if (seen.has(record.id)) continue

      const matches = await store.vectorSearchSimilar({
        embedding: record.embedding,
        project: record.project,
        type: 'discovery',
        excludeId: record.id,
        excludeDeprecated: true,
        limit: CURRENTNESS_SEARCH_LIMIT,
        similarityThreshold: currentnessThreshold
      })

      const members: CurrentnessClusterMember[] = [{ record, similarity: 1 }]
      const memberIds = new Set<string>([record.id])
      for (const match of matches) {
        const candidate = candidateById.get(match.record.id)
        if (!candidate || seen.has(candidate.id) || memberIds.has(candidate.id)) continue
        members.push({ record: candidate, similarity: match.similarity })
        memberIds.add(candidate.id)
        if (members.length >= CURRENTNESS_MAX_CLUSTER_SIZE) break
      }

      if (members.length < 2) {
        singletonById.set(record.id, record)
        continue
      }

      for (const member of members) {
        seen.add(member.record.id)
        singletonById.delete(member.record.id)
      }
      members.sort((a, b) => {
        const timestampDiff = (a.record.timestamp ?? 0) - (b.record.timestamp ?? 0)
        if (timestampDiff !== 0) return timestampDiff
        return a.record.id < b.record.id ? -1 : 1
      })
      clusterIndex += 1
      clusters.push({
        id: `currentness-cluster-${clusterIndex}`,
        records: members.map(member => member.record),
        members
      })
    }
  }

  return { candidates: dueCandidates.length, clusters, singletons: Array.from(singletonById.values()) }
}

function wasRecentlyCurrentnessChecked(record: MemoryRecord, cutoff: number): boolean {
  const lastCheck = record.lastCurrentnessCheck ?? 0
  return lastCheck !== 0 && lastCheck >= cutoff
}

async function checkCurrentnessClusterCore(
  records: DiscoveryRecord[],
  llm: LlmTransport,
  options: {
    model: string
    maxTokens: number
    clock?: Clock
    tokenUsage?: TokenUsageRecorder
  }
): Promise<CurrentnessVerdict[]> {
  const clock = options.clock ?? systemClock
  const payload = JSON.stringify(buildCurrentnessInput(records), null, 2)
  const { response, toolInput } = await completeWithTool({
    llm,
    model: options.model,
    maxTokens: Math.min(CURRENTNESS_MAX_TOKENS, options.maxTokens),
    systemPrompt: CURRENTNESS_PROMPT,
    cacheTtl: '5m',
    userPrompt: `Records:\n${payload}`,
    tool: CURRENTNESS_TOOL,
    tokenUsage: {
      recorder: options.tokenUsage,
      clock,
      source: 'maintenance'
    }
  })

  return validateMaintenanceCompletion(response, {
    operation: 'currentness-check',
    model: options.model,
    records
  }, toolInput, input => coerceCurrentnessVerdicts(input, records))
}

export function buildCurrentnessInput(records: DiscoveryRecord[]): Record<string, unknown> {
  return {
    records: records.map(record => ({
      id: record.id,
      timestamp: getRecordEvidenceTimestamp(record) ?? record.timestamp ?? 0,
      updatedAt: record.timestamp ?? 0,
      snippet: buildRecordSnippet(record),
      record: buildGeneralizationInput(record)
    }))
  }
}

export function coerceCurrentnessVerdicts(value: unknown, records: DiscoveryRecord[]): CurrentnessVerdict[] | null {
  if (!isPlainObject(value) || !Array.isArray(value.records) || value.records.length !== records.length) return null
  if (typeof value.reason !== 'string' || !value.reason.trim()) return null

  const recordIds = new Set(records.map(record => record.id))
  const byId = new Map<string, CurrentnessVerdict>()
  for (const entry of value.records) {
    if (!isPlainObject(entry)) return null
    const id = typeof entry.id === 'string' ? entry.id.trim() : ''
    const verdict = entry.verdict
    const reason = typeof entry.reason === 'string' ? entry.reason.trim() : ''
    if (!recordIds.has(id) || byId.has(id) || !reason) return null
    if (verdict !== 'current' && verdict !== 'historical_useful' && verdict !== 'superseded') return null
    const supersedingRecordId = typeof entry.supersedingRecordId === 'string'
      ? entry.supersedingRecordId.trim()
      : ''

    if (verdict === 'superseded') {
      byId.set(id, { id, verdict, reason, supersedingRecordId })
      continue
    }

    byId.set(id, { id, verdict, reason })
  }

  return sanitizeCurrentnessVerdicts(
    records.map(record => byId.get(record.id)!),
    records
  )
}

export function sanitizeCurrentnessVerdicts(
  verdicts: CurrentnessVerdict[],
  records: DiscoveryRecord[]
): CurrentnessVerdict[] | null {
  const recordIds = new Set(records.map(record => record.id))
  const byId = new Map(verdicts.map(verdict => [verdict.id, verdict]))
  const flattened: CurrentnessVerdict[] = []

  for (const verdict of verdicts) {
    const visited = new Set<string>()
    let target = verdict
    while (target.verdict === 'superseded') {
      const nextId = target.supersedingRecordId
      if (visited.has(target.id) || !nextId || !recordIds.has(nextId)) return null
      const next = byId.get(nextId)
      if (!next) return null
      visited.add(target.id)
      target = next
    }

    flattened.push(target === verdict ? verdict : { ...verdict, supersedingRecordId: target.id })
  }
  return flattened
}
