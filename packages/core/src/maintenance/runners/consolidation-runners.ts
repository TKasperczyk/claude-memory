import type { EmbeddingClient } from '../../embeddings.js'
import {
  systemClock,
  type Clock,
  type ConsolidationVerdictCache,
  type LlmTransport,
  type MemoryDeprecationStore,
  type MemoryStore,
  type TokenUsageRecorder
} from '../../ports.js'
import { isAbsolutePath } from '../../record-updates.js'
import { buildCandidateRecord, buildRecordSnippet, truncateSnippet } from '../../shared.js'
import type { MaintenanceAction, MaintenanceCandidateGroup, MaintenanceSettings, MemoryRecord } from '../../types.js'
import {
  consolidateClusterCore,
  findCrossTypeClustersCore,
  findSimilarClustersCore,
  llmVerifyConsolidationCore,
  pickConsolidationFallback,
  resolveMergeGroups,
  type ConsolidationVerificationResult
} from '../consolidation.js'
import type { ConsolidationVerdictMode } from '../verdicts.js'
import { buildAction, buildDeprecatedRecordsById, buildErrorResult, buildResult, toErrorMessage } from './shared.js'
import type { MaintenanceRunResult, ProgressCallback } from './types.js'

const PROTECTED_SYNTHESIS_FIELDS = new Set([
  'id',
  'type',
  'scope',
  'deprecated',
  'deprecatedAt',
  'deprecatedReason',
  'supersedingRecordId',
  'extractionRunId',
  'insertedAt',
  'lastRetrievedAt',
  'retrievalCount',
  'usefulCount',
  'successCount',
  'failureCount',
  'usageCount',
  'lastUsed',
  'timestamp',
  'sourceSessionId',
  'sourceExcerpt',
  'project',
  'subdomain',
  'embedding',
  'generalized',
  'lastGeneralizationCheck',
  'lastGlobalCheck',
  'lastConsolidationCheck',
  'lastCrossTypeConsolidationCheck',
  'lastConflictCheck',
  'lastCurrentnessCheck',
  'lastWarningSynthesisCheck',
  'supersedes'
])

function parseIntField(value: string): number | undefined {
  const parsed = Number(value.trim())
  if (!Number.isFinite(parsed)) return undefined
  return Math.trunc(parsed)
}

function parseStringList(value: string): string[] {
  const trimmed = value.trim()
  if (!trimmed) return []
  if (trimmed.startsWith('[')) {
    try {
      const parsed = JSON.parse(trimmed)
      if (Array.isArray(parsed)) {
        return parsed
          .filter((entry): entry is string => typeof entry === 'string')
          .map(entry => entry.trim())
          .filter(Boolean)
      }
    } catch {
      // Fall through to line-based parsing.
    }
  }

  return trimmed
    .split('\n')
    .map(entry => entry.trim())
    .filter(Boolean)
}

function parseObjectField(value: string): Record<string, unknown> | undefined {
  const trimmed = value.trim()
  if (!trimmed.startsWith('{')) return undefined

  try {
    const parsed = JSON.parse(trimmed)
    if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>
    }
  } catch {
    // Caller handles undefined as invalid.
  }

  return undefined
}

function asNonEmptyString(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

function buildContextUpdate(
  existing: Record<string, unknown>,
  candidate: Record<string, unknown>,
  allowedKeys: readonly string[],
  canonicalizePath?: (targetPath: string) => string
): Record<string, unknown> | undefined {
  const next: Record<string, unknown> = { ...existing }
  let changed = false

  for (const key of allowedKeys) {
    const rawParsed = asNonEmptyString(candidate[key])
    if (rawParsed === undefined) continue
    const parsed = (key === 'project' || key === 'cwd') && isAbsolutePath(rawParsed) && canonicalizePath
      ? canonicalizePath(rawParsed)
      : rawParsed
    if (next[key] !== parsed) changed = true
    next[key] = parsed
  }

  return changed ? next : undefined
}

export function normalizeSynthesizedFields(
  keeperRecord: MemoryRecord,
  synthesizedFields: Record<string, string>,
  options: { canonicalizePath?: (targetPath: string) => string } = {}
): Partial<MemoryRecord> {
  const updates: Record<string, unknown> = {}

  for (const [rawKey, rawValue] of Object.entries(synthesizedFields)) {
    const key = rawKey.trim()
    const value = rawValue.trim()
    if (!key || !value) continue
    if (PROTECTED_SYNTHESIS_FIELDS.has(key)) continue

    switch (keeperRecord.type) {
      case 'command': {
        if (key === 'command' || key === 'truncatedOutput' || key === 'resolution') {
          updates[key] = value
          continue
        }
        if (key === 'exitCode') {
          const parsed = parseIntField(value)
          if (parsed !== undefined) updates.exitCode = parsed
          continue
        }
        if (key === 'outcome' && (value === 'success' || value === 'failure' || value === 'partial')) {
          updates.outcome = value
          continue
        }
        if (key === 'context') {
          const parsed = parseObjectField(value)
          if (!parsed) continue
          const context = buildContextUpdate(
            keeperRecord.context as unknown as Record<string, unknown>,
            parsed,
            ['project', 'cwd', 'intent'],
            options.canonicalizePath
          )
          if (context) updates.context = context
        }
        continue
      }
      case 'error': {
        if (key === 'errorText' || key === 'errorType' || key === 'cause' || key === 'resolution') {
          updates[key] = value
          continue
        }
        if (key === 'context') {
          const parsed = parseObjectField(value)
          if (!parsed) continue
          const context = buildContextUpdate(
            keeperRecord.context as unknown as Record<string, unknown>,
            parsed,
            ['project', 'file', 'tool'],
            options.canonicalizePath
          )
          if (context) updates.context = context
        }
        continue
      }
      case 'discovery': {
        if (key === 'what' || key === 'where' || key === 'evidence') {
          updates[key] = value
          continue
        }
        if (key === 'confidence' && (value === 'verified' || value === 'inferred' || value === 'tentative')) {
          updates.confidence = value
        }
        continue
      }
      case 'procedure': {
        if (key === 'name' || key === 'verification') {
          updates[key] = value
          continue
        }
        if (key === 'steps') {
          const steps = parseStringList(value)
          if (steps.length > 0) updates.steps = steps
          continue
        }
        if (key === 'prerequisites') {
          updates.prerequisites = parseStringList(value)
          continue
        }
        if (key === 'context') {
          const parsed = parseObjectField(value)
          if (!parsed) continue
          const context = buildContextUpdate(
            keeperRecord.context as unknown as Record<string, unknown>,
            parsed,
            ['project'],
            options.canonicalizePath
          )
          if (context) updates.context = context
        }
        continue
      }
      case 'warning': {
        if (key === 'avoid' || key === 'useInstead' || key === 'reason') {
          updates[key] = value
          continue
        }
        if (key === 'severity' && (value === 'caution' || value === 'warning' || value === 'critical')) {
          updates.severity = value
          continue
        }
        if (key === 'sourceRecordIds') {
          updates.sourceRecordIds = parseStringList(value)
        }
        continue
      }
    }
  }

  return updates as Partial<MemoryRecord>
}

export function summarizeCluster(cluster: { id: string; successCount?: number; lastUsed?: number; timestamp?: number }[]): {
  keptId: string
  deprecatedIds: string[]
} | null {
  if (cluster.length < 2) return null

  const sorted = [...cluster].sort((a, b) => {
    const successDiff = (b.successCount ?? 0) - (a.successCount ?? 0)
    if (successDiff !== 0) return successDiff
    const lastUsedDiff = (b.lastUsed ?? 0) - (a.lastUsed ?? 0)
    if (lastUsedDiff !== 0) return lastUsedDiff
    return (b.timestamp ?? 0) - (a.timestamp ?? 0)
  })

  const keeper = sorted[0]
  const deprecatedIds = sorted.slice(1).map(record => record.id)

  return { keptId: keeper.id, deprecatedIds }
}

function buildKeeperSnippet(clusterRecords: MemoryRecord[], keptId: string): string {
  const keeperRecord = clusterRecords.find(record => record.id === keptId)
  return keeperRecord ? truncateSnippet(buildRecordSnippet(keeperRecord)) : 'cluster'
}

type ConsolidationVerificationOutcome = {
  verification: ConsolidationVerificationResult | null
  verificationError?: string
  rejected: boolean
  skippedOnError?: boolean
  checkedAt: number | null
}

type ConsolidationRunCounters = {
  rejected: number
  rejectedFromCache: number
  errors: number
}

export interface RunConsolidationDeps {
  store: MemoryDeprecationStore & Pick<MemoryStore, 'query' | 'vectorSearchSimilar' | 'incrementCounters'>
  embedder: Pick<EmbeddingClient, 'dimensions'>
  llm: LlmTransport
  model: string
  maxTokens: number
  clock?: Clock
  tokenUsage?: TokenUsageRecorder
  verdictCache?: ConsolidationVerdictCache
  canonicalizePath?: (targetPath: string) => string
  logger?: {
    info(msg: string): void
    warn(msg: string): void
    error(msg: string, meta?: unknown): void
  }
}

export async function runConsolidationCore(
  dryRun: boolean,
  maintenance: MaintenanceSettings,
  deps: RunConsolidationDeps,
  onProgress?: ProgressCallback
): Promise<MaintenanceRunResult> {
  return runConsolidationInternal('same-type', dryRun, maintenance, deps, onProgress)
}

export async function runCrossTypeConsolidationCore(
  dryRun: boolean,
  maintenance: MaintenanceSettings,
  deps: RunConsolidationDeps,
  onProgress?: ProgressCallback
): Promise<MaintenanceRunResult> {
  return runConsolidationInternal('cross-type', dryRun, maintenance, deps, onProgress)
}

async function runConsolidationInternal(
  mode: ConsolidationVerdictMode,
  dryRun: boolean,
  maintenance: MaintenanceSettings,
  deps: RunConsolidationDeps,
  onProgress?: ProgressCallback
): Promise<MaintenanceRunResult> {
  const clock = deps.clock ?? systemClock
  const log = deps.logger ?? {
    info: (msg: string) => console.error(msg),
    warn: (msg: string) => console.warn(msg),
    error: (msg: string, meta?: unknown) => console.error(msg, meta)
  }

  const actions: MaintenanceAction[] = []
  const candidateGroups: MaintenanceCandidateGroup[] = []
  let clustersFound = 0
  let clustersMerged = 0
  const counters: ConsolidationRunCounters = { rejected: 0, rejectedFromCache: 0, errors: 0 }
  let deprecated = 0

  const isCrossType = mode === 'cross-type'
  const threshold = isCrossType ? maintenance.crossTypeConsolidationThreshold : maintenance.consolidationThreshold
  const checkField = isCrossType ? 'lastCrossTypeConsolidationCheck' : 'lastConsolidationCheck'
  const reasonPrefix = isCrossType ? 'cross-type-consolidation' : 'consolidation'
  const clusterIdPrefix = isCrossType ? 'cross-type-cluster' : 'consolidation-cluster'
  const clusterLabelPrefix = isCrossType ? 'Cross-type cluster' : 'Cluster'

  const markChecked = async (
    records: MemoryRecord[],
    checkedAt: number
  ): Promise<number> => {
    if (records.length === 0) return 0
    try {
      const ids = records.map(r => r.id)
      const updated = await deps.store.patchMany(ids, { [checkField]: checkedAt })
      return Math.max(0, ids.length - updated)
    } catch (error) {
      log.warn(`Patch update failed: ${toErrorMessage(error)}`)
      return records.length
    }
  }

  const applySynthesized = async (
    keeperId: string,
    synthesizedFields: Record<string, string>,
    clusterRecords: MemoryRecord[]
  ): Promise<boolean> => {
    try {
      const keeperRecord = clusterRecords.find(r => r.id === keeperId)
      if (!keeperRecord) return false
      const typedFields = normalizeSynthesizedFields(keeperRecord, synthesizedFields, {
        canonicalizePath: deps.canonicalizePath
      })
      if (Object.keys(typedFields).length === 0) {
        log.warn('  -> Synthesis skipped: no valid content fields to apply')
        return false
      }
      return await deps.store.update(keeperId, typedFields)
    } catch (error) {
      log.warn(`  -> Synthesis failed, keeping original content: ${toErrorMessage(error)}`)
      return false
    }
  }

  const verifyWithCache = async (records: MemoryRecord[]): Promise<ConsolidationVerificationOutcome> => {
    if (deps.verdictCache) {
      const cached = await deps.verdictCache.loadConsolidationNoMerge(mode, records, {
        backoffDays: maintenance.consolidationNoMergeBackoffDays,
        dryRun
      })
      if (cached) {
        counters.rejected += 1
        counters.rejectedFromCache += 1
        log.info(`  -> Rejected from cache: ${cached.reason}`)
        return { verification: null, rejected: true, checkedAt: clock.now() }
      }
    }

    let verification: ConsolidationVerificationResult
    let verificationError: string | undefined
    let explicitLlmVerdict = false
    try {
      verification = await llmVerifyConsolidationCore(records, deps.llm, {
        model: deps.model,
        maxTokens: deps.maxTokens,
        crossType: isCrossType,
        clock,
        tokenUsage: deps.tokenUsage
      })
      explicitLlmVerdict = true
    } catch (error) {
      const message = toErrorMessage(error)
      if (message.includes('No authentication available')) throw error
      verificationError = message
      log.warn(`LLM verification failed; skipping unverified cluster for retry on next run: ${message}`)
      counters.errors += 1
      return {
        verification: null,
        verificationError,
        rejected: false,
        skippedOnError: true,
        checkedAt: null
      }
    }

    if (verification.shouldMerge) {
      return {
        verification,
        verificationError,
        rejected: false,
        checkedAt: null
      }
    }

    const checkedAt = clock.now()
    counters.rejected += 1
    if (!dryRun && explicitLlmVerdict && deps.verdictCache) {
      const saved = await deps.verdictCache.saveConsolidationNoMerge(
        mode,
        records,
        verification.reason,
        deps.model,
        checkedAt
      )
      if (!saved) {
        counters.errors += 1
        log.warn(`  -> Failed to persist ${isCrossType ? 'cross-type ' : ''}consolidation no-merge verdict`)
      }
    }
    log.info(`  -> Rejected: ${verification.reason}`)
    return {
      verification: null,
      verificationError,
      rejected: true,
      checkedAt
    }
  }

  try {
    if (!dryRun && maintenance.enableConsolidationLlmVerification && deps.verdictCache) {
      try {
        await deps.verdictCache.cleanupConsolidationNoMerge(maintenance.consolidationNoMergeBackoffDays)
      } catch (error) {
        counters.errors += 1
        log.warn(`Failed to clean up consolidation verdicts: ${toErrorMessage(error)}`)
      }
    }

    let scannedSingletons: MemoryRecord[] = []
    const clusters = isCrossType
      ? await findCrossTypeClustersCore(deps.store, maintenance, {
          embedder: deps.embedder,
          similarityThreshold: threshold,
          clock,
          onScannedSingletons: singletons => { scannedSingletons = singletons }
        })
      : await findSimilarClustersCore(deps.store, maintenance, {
          embedder: deps.embedder,
          similarityThreshold: threshold,
          clock,
          onScannedSingletons: singletons => { scannedSingletons = singletons }
        })
    clustersFound = clusters.length
    const thresholdPercent = Math.round(threshold * 100)
    log.info(`Found ${clusters.length} ${isCrossType ? 'cross-type' : 'consolidation'} clusters (threshold: ${thresholdPercent}%)`)

    if (clusters.length > 0) {
      candidateGroups.push(...clusters.map((cluster, index) => ({
        id: `${clusterIdPrefix}-${index + 1}`,
        label: `${clusterLabelPrefix} ${index + 1}`,
        reason: `similarity >= ${thresholdPercent}%`,
        records: cluster.members.map(member =>
          buildCandidateRecord(member.record, 'similar record', { similarity: member.similarity })
        )
      })))
    }

    for (let i = 0; i < clusters.length; i += 1) {
      const cluster = clusters[i]
      const clusterRecords = cluster.members.map(member => member.record)
      const buildDeprecatedRecords = buildDeprecatedRecordsById(clusterRecords)
      // Keepers with freshly synthesized text stay unchecked so the next run re-scans them.
      const synthesizedKeeperIds = new Set<string>()
      let checkedAt: number | null = null
      const types = [...new Set(clusterRecords.map(r => r.type))].join(', ')
      log.info(`Processing ${isCrossType ? 'cross-type ' : ''}cluster ${i + 1}/${clusters.length} (${clusterRecords.length} records, types: ${types})`)

      if (onProgress) {
        onProgress({
          current: i + 1,
          total: clusters.length,
          message: `Processing cluster ${i + 1}/${clusters.length} (${types})`
        })
      }

      try {
        let verification: ConsolidationVerificationResult | null = null
        let verificationError: string | undefined

        if (maintenance.enableConsolidationLlmVerification) {
          const outcome = await verifyWithCache(clusterRecords)
          verification = outcome.verification
          verificationError = outcome.verificationError
          if (outcome.skippedOnError || outcome.rejected) {
            checkedAt = outcome.checkedAt
            continue
          }
        } else if (isCrossType) {
          verification = pickConsolidationFallback(clusterRecords)
        }

        if (isCrossType && !verification) {
          checkedAt = clock.now()
          continue
        }

        const groups = verification
          ? resolveMergeGroups(verification, clusterRecords)
          : [summarizeCluster(clusterRecords)].filter(Boolean) as { keptId: string; deprecatedIds: string[]; reason?: string }[]

        if (groups.length === 0) {
          if (isCrossType) checkedAt = clock.now()
          continue
        }

        const mergedIds = new Set<string>()
        for (const group of groups) {
          const groupDeprecatedIds = 'mergedIds' in group ? group.mergedIds : (group as { deprecatedIds: string[] }).deprecatedIds
          if (!groupDeprecatedIds || groupDeprecatedIds.length === 0) continue

          if (dryRun) {
            checkedAt = clock.now()
            actions.push(buildAction({
              type: 'merge',
              recordId: group.keptId,
              snippet: buildKeeperSnippet(clusterRecords, group.keptId),
              reason: `merge ${groupDeprecatedIds.length} ${isCrossType ? 'cross-type ' : ''}duplicates`,
              details: {
                keptId: group.keptId,
                deprecatedIds: groupDeprecatedIds,
                deprecatedRecords: buildDeprecatedRecords(groupDeprecatedIds),
                ...(group.reason ? { decisionReason: group.reason } : {}),
                ...(verificationError ? { verificationError } : {})
              }
            }))
            deprecated += groupDeprecatedIds.length
            log.info(`  -> Would merge: keep ${group.keptId.slice(0, 8)}..., deprecate ${groupDeprecatedIds.length}`)
          } else {
            const mergeRecords = [group.keptId, ...groupDeprecatedIds]
              .map(id => clusterRecords.find(r => r.id === id))
              .filter(Boolean) as MemoryRecord[]
            const result = await consolidateClusterCore(mergeRecords, deps.store, {
              keeperId: group.keptId,
              deprecationReasonPrefix: reasonPrefix,
              clock
            })
            checkedAt = clock.now()
            if (!result || result.deprecatedIds.length === 0) continue

            const synth = 'synthesizedFields' in group
              ? (group as { synthesizedFields?: Record<string, string> }).synthesizedFields
              : undefined
            let synthesized = false
            if (synth && Object.keys(synth).length > 0) {
              synthesized = await applySynthesized(result.keptId, synth, clusterRecords)
              if (synthesized) {
                synthesizedKeeperIds.add(result.keptId)
                log.info(`  -> Synthesized ${Object.keys(synth).length} fields into keeper`)
              }
            }

            actions.push(buildAction({
              type: 'merge',
              recordId: result.keptId,
              snippet: buildKeeperSnippet(clusterRecords, result.keptId),
              reason: `merge ${result.deprecatedIds.length} ${isCrossType ? 'cross-type ' : ''}duplicates`,
              details: {
                keptId: result.keptId,
                deprecatedIds: result.deprecatedIds,
                deprecatedRecords: buildDeprecatedRecords(result.deprecatedIds),
                ...(group.reason ? { decisionReason: group.reason } : {}),
                ...(verificationError ? { verificationError } : {}),
                ...(synthesized ? { synthesized: true } : {})
              }
            }))
            deprecated += result.deprecatedIds.length
            log.info(`  -> Merged: keep ${result.keptId.slice(0, 8)}..., deprecated ${result.deprecatedIds.length}`)
          }
          mergedIds.add(group.keptId)
          for (const id of groupDeprecatedIds) mergedIds.add(id)
        }

        if (mergedIds.size > 0) clustersMerged += 1
      } catch (error) {
        counters.errors += 1
        log.warn(`  -> Error processing cluster: ${toErrorMessage(error)}`)
      } finally {
        if (!dryRun && checkedAt) {
          const toMark = clusterRecords.filter(r => !synthesizedKeeperIds.has(r.id))
          const failed = await markChecked(toMark, checkedAt)
          if (failed > 0) {
            counters.errors += failed
            log.warn(`  -> Failed to mark ${failed}/${toMark.length} records as ${reasonPrefix}-checked`)
          }
        }
      }
    }

    if (!dryRun && scannedSingletons.length > 0) {
      const failed = await markChecked(scannedSingletons, clock.now())
      if (failed > 0) {
        counters.errors += failed
        log.warn(`Failed to mark ${failed}/${scannedSingletons.length} singleton records as ${reasonPrefix}-checked`)
      }
    }
  } catch (error) {
    log.error(`${isCrossType ? 'Cross-type c' : 'C'}onsolidation failed: ${toErrorMessage(error)}`)
    return buildErrorResult(
      actions,
      {
        clusters: clustersFound,
        merged: clustersMerged,
        rejected: counters.rejected,
        clustersRejectedFromCache: counters.rejectedFromCache,
        deprecated,
        errors: counters.errors
      },
      candidateGroups,
      error
    )
  }

  log.info(`${isCrossType ? 'Cross-type c' : 'C'}onsolidation complete: ${clustersMerged} merged, ${counters.rejected} rejected, ${deprecated} deprecated, ${counters.errors} errors`)
  return buildResult(
    actions,
    {
      clusters: clustersFound,
      merged: clustersMerged,
      rejected: counters.rejected,
      clustersRejectedFromCache: counters.rejectedFromCache,
      deprecated,
      errors: counters.errors
    },
    candidateGroups
  )
}
