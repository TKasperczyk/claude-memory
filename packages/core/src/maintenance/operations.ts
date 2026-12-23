import type { EmbeddingClient } from '../embeddings.js'
import { completeWithTool, recordLlmUsage } from '../llm-helpers.js'
import { computeMaxTokensWithThinkingHeadroom } from '../model-capabilities.js'
import { isPlainObject } from '../parsing.js'
import {
  systemClock,
  type Clock,
  type IdGenerator,
  type LlmTransport,
  type MemoryDeprecationStore,
  type MemoryStore,
  type TokenUsageRecorder
} from '../ports.js'
import { buildCacheControl } from '../prompt-cache.js'
import { buildEmbeddingInput, getRecordEvidenceTimestamp } from '../records.js'
import { upsertRelation } from '../relations.js'
import { offsetSimilarityThreshold } from '../settings-schema.js'
import { buildCandidateRecord, buildRecordSnippet, truncateSnippet } from '../shared.js'
import type {
  CommandRecord,
  ErrorRecord,
  MaintenanceCandidateGroup,
  MaintenanceSettings,
  MemoryRecord,
  WarningRecord,
  WarningSeverity
} from '../types.js'
import {
  GLOBAL_PROMOTION_MAX_TOKENS,
  GLOBAL_PROMOTION_PROMPT,
  WARNING_SYNTHESIS_MAX_TOKENS,
  WARNING_SYNTHESIS_PROMPT,
  WARNING_SYNTHESIS_TOOL,
  buildGeneralizationInput
} from './prompts.js'
import { MaintenanceRefusal, validateMaintenanceCompletion } from './completion.js'
import { toErrorMessage } from './runners/shared.js'
import { fetchRecordsFromStore } from './scans.js'

export const GLOBAL_PROMOTION_MIN_CONFIDENCE = 'medium'
export const WARNING_SYNTHESIS_DEDUP_THRESHOLD = 0.9

export interface GlobalPromotionResult {
  shouldPromote: boolean
  confidence: 'high' | 'medium' | 'low'
  reason?: string
}

export interface WarningCandidate {
  records: MemoryRecord[]
  totalFailures: number
}

export interface WarningSynthesisResult {
  warning: WarningRecord | null
  sourceRecordIds: string[]
  reason?: string
}

export type WarningSynthesisAction = {
  type: 'update'
  recordId?: string
  snippet: string
  reason: string
  details?: {
    sourceRecordIds: string[]
  }
}

export async function markDeprecatedCore(
  id: string,
  store: MemoryDeprecationStore,
  options: {
    supersedingRecordId?: string
    reason?: string
    shouldDeprecate?: (record: MemoryRecord, survivor: MemoryRecord | null) => boolean
  } = {},
  clock: Clock = systemClock
): Promise<boolean> {
  const deprecatedRecord = await store.getById(id, { includeEmbedding: false })
  if (!deprecatedRecord) return false

  let supersedingRecord: MemoryRecord | null = null
  if (options.supersedingRecordId) {
    supersedingRecord = await store.getById(options.supersedingRecordId, { includeEmbedding: false })
    if (!supersedingRecord) {
      throw new Error(`Superseding record not found: ${options.supersedingRecordId}`)
    }
  }
  if (options.shouldDeprecate && !options.shouldDeprecate(deprecatedRecord, supersedingRecord)) return false

  const now = clock.now()
  const wasDeprecated = Boolean(deprecatedRecord.deprecated)
  if (!wasDeprecated || !deprecatedRecord.deprecatedAt) {
    const updated = await store.patchMany([id], {
      deprecated: true,
      deprecatedAt: now,
      deprecatedReason: options.reason ?? null,
      supersedingRecordId: options.supersedingRecordId ?? null
    })
    if (updated !== 1) {
      throw new Error(`Failed to persist deprecation update for ${id}: updated ${updated}/1`)
    }
  }

  if (supersedingRecord && options.supersedingRecordId) {
    const nextRelations = supersedingRecord.relations ? [...supersedingRecord.relations] : []
    const relationHolder: MemoryRecord = { ...supersedingRecord, relations: nextRelations }
    upsertRelation(relationHolder, {
      targetId: id,
      kind: 'supersedes',
      weight: 1,
      now: new Date(now).toISOString()
    })
    const updatedSuperseding = await store.update(options.supersedingRecordId, {
      supersedes: id,
      relations: relationHolder.relations
    })
    if (!updatedSuperseding) {
      throw new Error(`Failed to persist superseding relation update for ${options.supersedingRecordId}`)
    }
  }

  return true
}

export async function promoteToGlobalCore(
  id: string,
  store: Pick<MemoryStore, 'patchMany'>
): Promise<boolean> {
  return (await store.patchMany([id], { scope: 'global' })) > 0
}

export async function checkGlobalPromotionCore(
  record: MemoryRecord,
  llm: LlmTransport,
  options: {
    model: string
    maxTokens: number
    clock?: Clock
    tokenUsage?: TokenUsageRecorder
  }
): Promise<GlobalPromotionResult> {
  const clock = options.clock ?? systemClock
  const payload = JSON.stringify(buildGeneralizationInput(record), null, 2)
  const response = await llm.complete({
    model: options.model,
    maxTokens: computeMaxTokensWithThinkingHeadroom(
      options.model,
      Math.min(GLOBAL_PROMOTION_MAX_TOKENS, options.maxTokens)
    ),
    system: [
      { text: GLOBAL_PROMOTION_PROMPT, cacheControl: buildCacheControl('5m') }
    ],
    messages: [{ role: 'user', content: `Record:\n${payload}` }]
  })

  recordLlmUsage({
    recorder: options.tokenUsage,
    clock,
    source: 'maintenance',
    model: options.model,
    usage: response.usage
  })

  return validateMaintenanceCompletion(response, {
    operation: 'global-promotion',
    model: options.model,
    records: [record]
  }, response.text, parseGlobalPromotionResponse, 'promotion response text')
}

export function parseGlobalPromotionResponse(rawText: string): GlobalPromotionResult | null {
  const text = rawText.trim()
  const fenced = /^```(?:json)?\s*([\s\S]*?)\s*```$/.exec(text)
  let parsed: unknown
  try {
    parsed = JSON.parse(fenced?.[1] ?? text)
  } catch {
    return null
  }
  if (!isPlainObject(parsed) || typeof parsed.shouldPromote !== 'boolean') return null
  const confidence = parseConfidence(parsed.confidence)
  const reason = typeof parsed.reason === 'string' ? parsed.reason.trim() : ''
  if (!confidence || !reason) return null

  return {
    shouldPromote: parsed.shouldPromote,
    confidence,
    reason
  }
}

function parseConfidence(value: unknown): GlobalPromotionResult['confidence'] | null {
  if (typeof value === 'string') {
    const normalized = value.trim().toLowerCase()
    if (normalized === 'high' || normalized === 'medium' || normalized === 'low') {
      return normalized
    }
  }
  return null
}

export function isConfidenceSufficient(actual: string, minimum: string): boolean {
  const ranks = { low: 0, medium: 1, high: 2 }
  const actualRank = ranks[parseConfidence(actual) ?? 'low']
  const minimumRank = ranks[parseConfidence(minimum) ?? 'low']
  return actualRank >= minimumRank
}

export function coerceSeverityValue(value: unknown): WarningSeverity | null {
  if (value === 'caution' || value === 'warning' || value === 'critical') return value
  return null
}

export async function findWarningCandidatesCore(
  store: Pick<MemoryStore, 'query' | 'vectorSearchSimilar'>,
  maintenance: MaintenanceSettings,
  options: {
    embedder: Pick<EmbeddingClient, 'dimensions'>
    minFailures?: number
    clock?: Clock
  }
): Promise<WarningCandidate[]> {
  const clock = options.clock ?? systemClock
  const embeddingDim = options.embedder.dimensions
  const resolvedMinFailures = typeof options.minFailures === 'number'
    ? options.minFailures
    : maintenance.warningSynthesisMinFailures

  const recheckCutoffValue = Math.trunc(
    clock.now() - maintenance.warningSynthesisRecheckDays * 24 * 60 * 60 * 1000
  )

  const records = await fetchRecordsFromStore(store, {
    excludeDeprecated: true,
    minFailureCount: resolvedMinFailures
  }, true)
  const eligible = records.filter(record => {
    if (record.type !== 'command' && record.type !== 'error') return false
    const lastCheck = record.lastWarningSynthesisCheck ?? 0
    return lastCheck === 0 || lastCheck < recheckCutoffValue
  })

  if (eligible.length === 0) return []

  const candidates: WarningCandidate[] = []
  const processed = new Set<string>()

  for (const record of eligible) {
    if (processed.has(record.id)) continue
    if (!record.embedding || record.embedding.length !== embeddingDim) continue

    const matches = await store.vectorSearchSimilar({
      embedding: record.embedding,
      type: record.type,
      project: record.project,
      excludeId: record.id,
      excludeDeprecated: true,
      limit: maintenance.warningClusterLimit,
      similarityThreshold: maintenance.warningClusterSimilarityThreshold
    })

    const cluster = [
      record,
      ...matches.map(m => m.record).filter(r =>
        (r.failureCount ?? 0) >= resolvedMinFailures && !processed.has(r.id)
      )
    ]

    // Skip single-record clusters that already carry an active resolution (synthesizing a
    // warning from one resolved error just duplicates the same advice in active recall).
    // Do not mark processed so another seed can still form a multi-record cluster with it.
    if (cluster.length === 1) {
      const resolution = (record as CommandRecord | ErrorRecord).resolution
      if (typeof resolution === 'string' && resolution.trim().length > 0) {
        continue
      }
    }

    const totalFailures = cluster.reduce((sum, r) => sum + (r.failureCount ?? 0), 0)
    candidates.push({ records: cluster, totalFailures })
    cluster.forEach(r => processed.add(r.id))
  }

  candidates.sort((a, b) => b.totalFailures - a.totalFailures)
  return candidates
}

export async function synthesizeWarningCore(
  candidate: WarningCandidate,
  llm: LlmTransport,
  ids: IdGenerator,
  options: {
    model: string
    maxTokens: number
    clock?: Clock
    tokenUsage?: TokenUsageRecorder
  }
): Promise<WarningSynthesisResult> {
  const clock = options.clock ?? systemClock
  const sourceRecordIds = candidate.records.map(r => r.id)
  const payload = JSON.stringify({
    totalFailures: candidate.totalFailures,
    records: candidate.records.map(r => ({
      type: r.type,
      snippet: buildRecordSnippet(r),
      failureCount: r.failureCount ?? 0,
      resolution: (r as CommandRecord | ErrorRecord).resolution,
      project: r.project
    }))
  }, null, 2)

  const { response, toolInput } = await completeWithTool({
    llm,
    model: options.model,
    maxTokens: Math.min(WARNING_SYNTHESIS_MAX_TOKENS, options.maxTokens),
    systemPrompt: WARNING_SYNTHESIS_PROMPT,
    cacheTtl: '5m',
    userPrompt: `Failure records:\n${payload}`,
    tool: WARNING_SYNTHESIS_TOOL,
    tokenUsage: {
      recorder: options.tokenUsage,
      clock,
      source: 'maintenance'
    }
  })

  const { warning: fields } = validateMaintenanceCompletion(response, {
    operation: 'warning-synthesis',
    model: options.model,
    records: candidate.records
  }, toolInput, input => {
    if (!isPlainObject(input)) return null
    const warning = input.warning
    if (warning === null) return { warning: null }
    if (!isPlainObject(warning)) return null
    const avoid = typeof warning.avoid === 'string' ? warning.avoid.trim() : ''
    const useInstead = typeof warning.useInstead === 'string' ? warning.useInstead.trim() : ''
    const reason = typeof warning.reason === 'string' ? warning.reason.trim() : ''
    const severity = coerceSeverityValue(warning.severity)
    if (!avoid || !useInstead || !reason || !severity) return null
    return { warning: { avoid, useInstead, reason, severity } }
  })
  if (!fields) {
    return { warning: null, sourceRecordIds, reason: 'no-pattern-found' }
  }

  const firstRecord = candidate.records[0]
  const nowMs = clock.now()
  const clusterObservedTimes = candidate.records
    .map(r => getRecordEvidenceTimestamp(r))
    .filter((t): t is number => typeof t === 'number' && Number.isFinite(t) && t > 0)
  const observedAt = clusterObservedTimes.length > 0 ? Math.max(...clusterObservedTimes) : nowMs
  const warning: WarningRecord = {
    id: ids.nextId(),
    type: 'warning',
    ...fields,
    sourceRecordIds,
    synthesizedAt: nowMs,
    createdAt: nowMs,
    observedAt,
    project: firstRecord.project,
    scope: firstRecord.scope
  }

  return { warning, sourceRecordIds }
}

export async function findSimilarWarningCore(
  warning: WarningRecord,
  store: Pick<MemoryStore, 'vectorSearchSimilar'>,
  embedder: EmbeddingClient,
  threshold: number = WARNING_SYNTHESIS_DEDUP_THRESHOLD
): Promise<{ record: WarningRecord; similarity: number } | null> {
  let embedding: number[]
  if (warning.embedding) {
    embedding = warning.embedding
  } else {
    const vectors = await embedder.embed([buildEmbeddingInput(warning)])
    embedding = Array.from(vectors[0] ?? [])
    warning.embedding = embedding
  }

  const matches = await store.vectorSearchSimilar({
    embedding,
    project: warning.project,
    type: 'warning',
    includeGlobal: true,
    excludeDeprecated: true,
    limit: 1,
    similarityThreshold: threshold
  })

  const match = matches[0]
  if (!match || match.record.type !== 'warning') return null
  return { record: match.record as WarningRecord, similarity: match.similarity }
}

export interface RunWarningSynthesisDeps {
  store: Pick<MemoryStore, 'query' | 'vectorSearchSimilar' | 'insert' | 'patchMany'>
  embedder: EmbeddingClient
  llm: LlmTransport
  ids: IdGenerator
  model: string
  maxTokens: number
  clock?: Clock
  tokenUsage?: TokenUsageRecorder
}

export async function runWarningSynthesisCore(
  dryRun: boolean,
  maintenance: MaintenanceSettings,
  deps: RunWarningSynthesisDeps
): Promise<{
  actions: WarningSynthesisAction[]
  summary: Record<string, number>
  candidates: MaintenanceCandidateGroup[]
}> {
  const clock = deps.clock ?? systemClock
  const actions: WarningSynthesisAction[] = []
  const candidateGroups: MaintenanceCandidateGroup[] = []
  let candidates = 0
  let created = 0
  let skipped = 0
  let refused = 0
  let errors = 0

  const candidateList = await findWarningCandidatesCore(deps.store, maintenance, {
    embedder: deps.embedder,
    clock
  })
  candidates = candidateList.length
  if (candidateList.length > 0) {
    candidateGroups.push(...candidateList.map((candidate, index) => ({
      id: `warning-group-${index + 1}`,
      label: `Failure group ${index + 1}`,
      reason: `total failures: ${candidate.totalFailures}`,
      records: candidate.records.map(record => {
        const failureCount = record.failureCount ?? 0
        return buildCandidateRecord(record, `failures: ${failureCount}`, { failureCount })
      })
    })))
  }

  for (let i = 0; i < candidateList.length; i += maintenance.warningSynthesisBatchSize) {
    const batch = candidateList.slice(i, i + maintenance.warningSynthesisBatchSize)

    for (const candidate of batch) {
      const sourceRecordIds = candidate.records.map(record => record.id)
      try {
        const result = await synthesizeWarningCore(candidate, deps.llm, deps.ids, {
          model: deps.model,
          maxTokens: deps.maxTokens,
          clock,
          tokenUsage: deps.tokenUsage
        })

        if (!result.warning) {
          skipped += 1
          actions.push({
            type: 'update',
            snippet: truncateSnippet(sourceRecordIds.join(', ')),
            reason: `skipped: ${result.reason ?? 'no warning generated'}`,
            details: { sourceRecordIds }
          })
        } else {
          const warningDedupThreshold = offsetSimilarityThreshold(maintenance.warningClusterSimilarityThreshold, 0.10)
          const duplicate = await findSimilarWarningCore(result.warning, deps.store, deps.embedder, warningDedupThreshold)
          if (duplicate) {
            const percent = Math.round(duplicate.similarity * 100)
            skipped += 1
            actions.push({
              type: 'update',
              snippet: truncateSnippet(result.warning.avoid),
              reason: `skipped: similar warning exists (${percent}%)`,
              details: { sourceRecordIds }
            })
          } else {
            if (!dryRun) await deps.store.insert(result.warning)
            created += 1
            actions.push({
              type: 'update',
              ...(!dryRun ? { recordId: result.warning.id } : {}),
              snippet: truncateSnippet(result.warning.avoid),
              reason: `warning: ${result.warning.avoid}`,
              details: { sourceRecordIds }
            })
          }
        }
      } catch (error) {
        if (error instanceof MaintenanceRefusal) {
          refused += 1
          console.warn(error.message)
        } else {
          errors += 1
          console.warn(`Warning synthesis failed for ${sourceRecordIds.join(', ')}: ${toErrorMessage(error)}`)
          continue
        }
      }

      if (!dryRun) {
        try {
          const patchedCount = await deps.store.patchMany(sourceRecordIds, {
            lastWarningSynthesisCheck: clock.now()
          })
          if (patchedCount !== sourceRecordIds.length) {
            throw new Error(`updated ${patchedCount}/${sourceRecordIds.length} source records`)
          }
        } catch (error) {
          errors += 1
          console.warn(`Warning synthesis check marker failed for ${sourceRecordIds.join(', ')}: ${toErrorMessage(error)}`)
        }
      }
    }
  }

  return { actions, summary: { candidates, created, skipped, refused, errors }, candidates: candidateGroups }
}
