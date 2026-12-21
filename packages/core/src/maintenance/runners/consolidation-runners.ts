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
import { isSameScopeAndProject } from '../../ingest.js'
import { asStringArray } from '../../parsing.js'
import { getRecordCreatedTimestamp, getRecordEvidenceTimestamp } from '../../records.js'
import { isAbsolutePath, validateDiscoveryContentUpdate } from '../../record-updates.js'
import { buildCandidateRecord, buildRecordSnippet, truncateSnippet } from '../../shared.js'
import type { MaintenanceAction, MaintenanceCandidateGroup, MaintenanceSettings, MemoryRecord } from '../../types.js'
import {
  consolidateClusterCore,
  findCrossTypeClustersCore,
  findSimilarClustersCore,
  llmVerifyConsolidationCore,
  pickConsolidationFallback,
  resolveMergeGroups,
  type ConsolidationVerificationResult,
  type SynthesizedFieldValue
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
  'createdAt',
  'observedAt',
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
        const cleaned = asStringArray(parsed, { trim: true, filterEmpty: true })
        return cleaned.length > 0 && cleaned.length === parsed.length ? cleaned : []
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

function normalizeListField(rawValue: SynthesizedFieldValue): string[] {
  if (Array.isArray(rawValue)) {
    return asStringArray(rawValue, { trim: true, filterEmpty: true })
  }
  return parseStringList(rawValue)
}

function normalizeSynthesizedFieldsDetailed(
  keeperRecord: MemoryRecord,
  synthesizedFields: Record<string, SynthesizedFieldValue>,
  options: { canonicalizePath?: (targetPath: string) => string } = {}
): { updates: Partial<MemoryRecord>; droppedKeys: string[] } {
  const updates: Record<string, unknown> = {}
  const droppedKeys: string[] = []

  for (const [rawKey, rawValue] of Object.entries(synthesizedFields)) {
    const key = rawKey.trim()
    if (!key) continue
    if (PROTECTED_SYNTHESIS_FIELDS.has(key)) {
      droppedKeys.push(key)
      continue
    }

    const stringValue = typeof rawValue === 'string' ? rawValue.trim() : ''
    const isList = Array.isArray(rawValue)
    if ((!isList && !stringValue) || (isList && rawValue.length === 0)) {
      droppedKeys.push(key)
      continue
    }

    let applied = false
    switch (keeperRecord.type) {
      case 'command': {
        if (isList) break
        if (key === 'command' || key === 'truncatedOutput' || key === 'resolution') {
          updates[key] = stringValue
          applied = true
        } else if (key === 'exitCode') {
          const parsed = parseIntField(stringValue)
          if (parsed !== undefined) {
            updates.exitCode = parsed
            applied = true
          }
        } else if (key === 'outcome' && (stringValue === 'success' || stringValue === 'failure' || stringValue === 'partial')) {
          updates.outcome = stringValue
          applied = true
        } else if (key === 'context') {
          const parsed = parseObjectField(stringValue)
          if (parsed) {
            const context = buildContextUpdate(
              keeperRecord.context as unknown as Record<string, unknown>,
              parsed,
              ['cwd', 'intent'],
              options.canonicalizePath
            )
            if (context) {
              updates.context = context
              applied = true
            }
          }
        }
        break
      }
      case 'error': {
        if (isList) break
        if (key === 'errorText' || key === 'errorType' || key === 'cause' || key === 'resolution') {
          updates[key] = stringValue
          applied = true
        } else if (key === 'context') {
          const parsed = parseObjectField(stringValue)
          if (parsed) {
            const context = buildContextUpdate(
              keeperRecord.context as unknown as Record<string, unknown>,
              parsed,
              ['file', 'tool'],
              options.canonicalizePath
            )
            if (context) {
              updates.context = context
              applied = true
            }
          }
        }
        break
      }
      case 'discovery': {
        if (isList) break
        if (key === 'what' || key === 'where' || key === 'evidence') {
          updates[key] = stringValue
          applied = true
        } else if (key === 'confidence' && (stringValue === 'verified' || stringValue === 'inferred' || stringValue === 'tentative')) {
          updates.confidence = stringValue
          applied = true
        }
        break
      }
      case 'procedure': {
        if (key === 'steps') {
          const steps = normalizeListField(rawValue)
          if (steps.length > 0) {
            updates.steps = steps
            applied = true
          }
        } else if (key === 'prerequisites') {
          const prereqs = normalizeListField(rawValue)
          if (prereqs.length > 0) {
            updates.prerequisites = prereqs
            applied = true
          }
        } else if (!isList && (key === 'name' || key === 'verification')) {
          updates[key] = stringValue
          applied = true
        }
        break
      }
      case 'warning': {
        if (key === 'sourceRecordIds') {
          const ids = normalizeListField(rawValue)
          if (ids.length > 0) {
            updates.sourceRecordIds = ids
            applied = true
          }
        } else if (!isList && (key === 'avoid' || key === 'useInstead' || key === 'reason')) {
          updates[key] = stringValue
          applied = true
        } else if (!isList && key === 'severity' && (stringValue === 'caution' || stringValue === 'warning' || stringValue === 'critical')) {
          updates.severity = stringValue
          applied = true
        }
        break
      }
    }

    if (!applied) {
      droppedKeys.push(key)
    }
  }

  return { updates: updates as Partial<MemoryRecord>, droppedKeys }
}

export function normalizeSynthesizedFields(
  keeperRecord: MemoryRecord,
  synthesizedFields: Record<string, SynthesizedFieldValue>,
  options: { canonicalizePath?: (targetPath: string) => string } = {}
): Partial<MemoryRecord> {
  return normalizeSynthesizedFieldsDetailed(keeperRecord, synthesizedFields, options).updates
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

  const prepareSynthesizedUpdate = (
    keeperId: string,
    synthesizedFields: Record<string, SynthesizedFieldValue>,
    clusterRecords: MemoryRecord[],
    preDroppedKeys: readonly string[] = []
  ): { ok: true; typedFields: Partial<MemoryRecord> } | { ok: false; reason: string } => {
    const keeperRecord = clusterRecords.find(r => r.id === keeperId)
    if (!keeperRecord) {
      return { ok: false, reason: 'keeper record missing from cluster' }
    }
    const { updates: typedFields, droppedKeys } = normalizeSynthesizedFieldsDetailed(
      keeperRecord,
      synthesizedFields,
      { canonicalizePath: deps.canonicalizePath }
    )
    const allDropped = [...preDroppedKeys, ...droppedKeys]
    if (allDropped.length > 0) {
      return {
        ok: false,
        reason: `invalid or dropped synthesis field(s): ${[...new Set(allDropped)].join(', ')}`
      }
    }
    if (Object.keys(typedFields).length === 0) {
      return { ok: false, reason: 'no valid content fields to apply' }
    }
    const discoveryError = validateDiscoveryContentUpdate(keeperRecord, typedFields)
    if (discoveryError) return { ok: false, reason: discoveryError }
    return { ok: true, typedFields }
  }

  const applySynthesized = async (
    keeperId: string,
    typedFields: Partial<MemoryRecord>
  ): Promise<boolean> => {
    try {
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
      // Keepers with freshly synthesized text (and groups skipped due to failed synthesis) stay unchecked so the next run re-scans them.
      const keepUncheckedIds = new Set<string>()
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

          const keeperRecord = clusterRecords.find(r => r.id === group.keptId)
          const deprecatedRecordList = groupDeprecatedIds
            .map(id => clusterRecords.find(r => r.id === id))
            .filter((r): r is MemoryRecord => Boolean(r))
          if (
            !keeperRecord
            || deprecatedRecordList.length !== groupDeprecatedIds.length
            || deprecatedRecordList.some(dep => !isSameScopeAndProject(keeperRecord, dep))
          ) {
            counters.errors += 1
            keepUncheckedIds.add(group.keptId)
            for (const id of groupDeprecatedIds) keepUncheckedIds.add(id)
            log.warn(
              `  -> Skipping merge for keeper ${group.keptId.slice(0, 8)}...: scope/project mismatch between keeper and merged records`
            )
            continue
          }

          const synth = 'synthesizedFields' in group
            ? (group as { synthesizedFields?: Record<string, SynthesizedFieldValue> }).synthesizedFields
            : undefined
          const preDropped = 'droppedSynthesisFields' in group
            ? ((group as { droppedSynthesisFields?: string[] }).droppedSynthesisFields ?? [])
            : []
          const synthesisRequested =
            Boolean('synthesisRequested' in group && (group as { synthesisRequested?: boolean }).synthesisRequested)
            || Boolean(synth && Object.keys(synth).length > 0)
            || preDropped.length > 0

          let preparedSynth: Partial<MemoryRecord> | null = null
          if (synthesisRequested) {
            const validated = prepareSynthesizedUpdate(group.keptId, synth ?? {}, clusterRecords, preDropped)
            if (!validated.ok) {
              counters.errors += 1
              keepUncheckedIds.add(group.keptId)
              for (const id of groupDeprecatedIds) keepUncheckedIds.add(id)
              log.warn(`  -> Skipping merge for keeper ${group.keptId.slice(0, 8)}...: ${validated.reason}`)
              continue
            }
            preparedSynth = validated.typedFields
          }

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
                ...(verificationError ? { verificationError } : {}),
                ...(preparedSynth ? { synthesized: true } : {})
              }
            }))
            deprecated += groupDeprecatedIds.length
            log.info(`  -> Would merge: keep ${group.keptId.slice(0, 8)}..., deprecate ${groupDeprecatedIds.length}`)
          } else {
            const mergeRecords = [group.keptId, ...groupDeprecatedIds]
              .map(id => clusterRecords.find(r => r.id === id))
              .filter(Boolean) as MemoryRecord[]
            if (mergeRecords.length < 2) continue

            // Apply requested keeper synthesis BEFORE deprecating merged sources so unique
            // details are never lost if synthesis fails. Preserve provenance timestamps so
            // rephrasing/combining existing records never rejuvenates their observation age.
            let synthesized = false
            if (preparedSynth) {
              const preservedCreatedAt = getRecordCreatedTimestamp(keeperRecord)
              const preservedObservedAt = getRecordEvidenceTimestamp(keeperRecord)
              const synthUpdate: Partial<MemoryRecord> = {
                ...preparedSynth,
                ...(preservedCreatedAt !== undefined ? { createdAt: preservedCreatedAt } : {}),
                ...(preservedObservedAt !== undefined ? { observedAt: preservedObservedAt } : {})
              }
              synthesized = await applySynthesized(group.keptId, synthUpdate)
              if (!synthesized) {
                counters.errors += 1
                keepUncheckedIds.add(group.keptId)
                for (const id of groupDeprecatedIds) keepUncheckedIds.add(id)
                log.warn(
                  `  -> Skipping merge for keeper ${group.keptId.slice(0, 8)}...: keeper synthesis update returned false`
                )
                continue
              }
              keepUncheckedIds.add(group.keptId)
              log.info(`  -> Synthesized ${Object.keys(preparedSynth).length} fields into keeper`)
            }

            const result = await consolidateClusterCore(mergeRecords, deps.store, {
              keeperId: group.keptId,
              deprecationReasonPrefix: reasonPrefix,
              clock
            })
            checkedAt = clock.now()
            if (!result || result.deprecatedIds.length === 0) continue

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
          const toMark = clusterRecords.filter(r => !keepUncheckedIds.has(r.id))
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
