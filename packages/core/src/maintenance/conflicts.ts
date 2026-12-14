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
import { getRecordEvidenceTimestamp } from '../records.js'
import { buildCandidateRecord, buildRecordSnippet, truncateSnippet } from '../shared.js'
import type { MaintenanceCandidateGroup, MaintenanceSettings, MemoryRecord } from '../types.js'
import { markDeprecatedCore } from './operations.js'
import {
  CONFLICT_ADJUDICATION_MAX_TOKENS,
  CONFLICT_ADJUDICATION_PROMPT,
  CONFLICT_ADJUDICATION_TOOL,
  buildGeneralizationInput
} from './prompts.js'
import { fetchRecordsFromStore } from './scans.js'

export interface ConflictPair {
  newRecord: MemoryRecord
  existingRecord: MemoryRecord
}

export type ConflictAdjudicationVerdict = {
  verdict: 'deprecate_existing' | 'deprecate_candidate' | 'keep_both'
  reason: string
  supersedingRecordId?: string
}

export type ConflictMaintenanceAction = {
  type: 'deprecate'
  recordId?: string
  snippet: string
  reason: string
  details?: Record<string, unknown>
}

export function resolveConflictSupersedingRecordId(
  verdict: ConflictAdjudicationVerdict,
  deprecatedId: string,
  defaultSupersedingId: string
): string | undefined {
  const candidate = verdict.supersedingRecordId?.trim()
  if (candidate && candidate !== deprecatedId) return candidate
  return defaultSupersedingId
}

export function normalizeConflictVerdictForPair(
  verdict: ConflictAdjudicationVerdict,
  pair: ConflictPair
): ConflictAdjudicationVerdict {
  const candidateTime = pair.newRecord.timestamp ?? 0
  const existingTime = pair.existingRecord.timestamp ?? 0
  if (
    verdict.verdict === 'deprecate_existing'
    && candidateTime > 0
    && existingTime > 0
    && candidateTime < existingTime
  ) {
    return {
      verdict: 'keep_both',
      reason: `${verdict.reason} Kept both because the candidate is older than the existing record, so deprecating the existing record would require stronger evidence.`
    }
  }
  return verdict
}

export function buildConflictAdjudicationInput(pair: ConflictPair): Record<string, unknown> {
  return {
    existing: {
      id: pair.existingRecord.id,
      timestamp: getRecordEvidenceTimestamp(pair.existingRecord) ?? pair.existingRecord.timestamp,
      updatedAt: pair.existingRecord.timestamp,
      record: buildGeneralizationInput(pair.existingRecord)
    },
    candidate: {
      id: pair.newRecord.id,
      timestamp: getRecordEvidenceTimestamp(pair.newRecord) ?? pair.newRecord.timestamp,
      updatedAt: pair.newRecord.timestamp,
      record: buildGeneralizationInput(pair.newRecord)
    }
  }
}

export function coerceConflictVerdict(value: unknown): ConflictAdjudicationVerdict | null {
  if (!isPlainObject(value)) return null
  const verdict = value.verdict
  const reason = typeof value.reason === 'string' ? value.reason.trim() : ''
  const supersedingRecordId = typeof value.supersedingRecordId === 'string'
    ? value.supersedingRecordId.trim()
    : ''

  if (verdict !== 'deprecate_existing' && verdict !== 'deprecate_candidate' && verdict !== 'keep_both') {
    return null
  }
  if (!reason) return null

  return {
    verdict,
    reason,
    ...(supersedingRecordId ? { supersedingRecordId } : {})
  }
}

export async function findNewConflictsCore(
  unchecked: MemoryRecord[],
  store: Pick<MemoryStore, 'findSimilarToRecord'>,
  maintenance: MaintenanceSettings
): Promise<ConflictPair[]> {
  const pairs: ConflictPair[] = []
  const seenPairs = new Set<string>()

  for (const record of unchecked) {
    const matches = await store.findSimilarToRecord(record, maintenance.conflictSimilarityThreshold, 5)
    for (const match of matches) {
      const pairKey = [record.id, match.record.id].sort().join(':')
      if (seenPairs.has(pairKey)) continue
      seenPairs.add(pairKey)
      pairs.push({ newRecord: record, existingRecord: match.record })
    }
  }

  return pairs
}

export async function resolveConflictWithLLMCore(
  pair: ConflictPair,
  llm: LlmTransport,
  options: {
    model: string
    maxTokens: number
    clock?: Clock
    tokenUsage?: TokenUsageRecorder
  }
): Promise<ConflictAdjudicationVerdict> {
  const clock = options.clock ?? systemClock
  const payload = JSON.stringify(buildConflictAdjudicationInput(pair), null, 2)
  const { toolInput } = await completeWithTool({
    llm,
    model: options.model,
    maxTokens: Math.min(CONFLICT_ADJUDICATION_MAX_TOKENS, options.maxTokens),
    systemPrompt: CONFLICT_ADJUDICATION_PROMPT,
    cacheTtl: '5m',
    userPrompt: `Records:\n${payload}`,
    tool: CONFLICT_ADJUDICATION_TOOL,
    tokenUsage: {
      recorder: options.tokenUsage,
      clock,
      source: 'maintenance'
    }
  })

  if (!toolInput) {
    throw new Error('Conflict adjudication tool call missing in response.')
  }

  const verdict = coerceConflictVerdict(toolInput)
  if (!verdict) {
    throw new Error('Conflict adjudication response invalid or incomplete.')
  }

  return verdict
}

export interface RunConflictResolutionDeps {
  store: MemoryDeprecationStore & Pick<MemoryStore, 'query' | 'findSimilarToRecord'>
  llm: LlmTransport
  model: string
  maxTokens: number
  clock?: Clock
  tokenUsage?: TokenUsageRecorder
  logger?: {
    info(msg: string): void
    warn(msg: string): void
    error(msg: string, meta?: unknown): void
  }
}

export async function runConflictResolutionCore(
  dryRun: boolean,
  maintenance: MaintenanceSettings,
  deps: RunConflictResolutionDeps
): Promise<{
  actions: ConflictMaintenanceAction[]
  summary: Record<string, number>
  candidates: MaintenanceCandidateGroup[]
  error?: string
}> {
  const clock = deps.clock ?? systemClock
  const log = deps.logger ?? {
    info: (msg: string) => console.error(msg),
    warn: (msg: string) => console.warn(msg),
    error: (msg: string, meta?: unknown) => console.error(msg, meta)
  }
  const actions: ConflictMaintenanceAction[] = []
  const candidateGroups: MaintenanceCandidateGroup[] = []
  let candidates = 0
  let pairs = 0
  let checked = 0
  let deprecatedExisting = 0
  let deprecatedNew = 0
  let keptBoth = 0
  let processed = 0
  let errors = 0

  try {
    const mode = dryRun ? 'preview' : 'execute'
    log.info(`Starting conflict resolution (${mode})`)
    log.info('Fetching unchecked records...')

    const unchecked = await fetchRecordsFromStore(
      deps.store,
      { excludeDeprecated: true, uncheckedField: 'lastConflictCheck' },
      true
    )
    candidates = unchecked.length
    log.info(`Found ${candidates} unchecked records`)

    if (unchecked.length > 0) {
      const records = unchecked.map(record => buildCandidateRecord(record, 'new, never conflict-checked'))
      candidateGroups.push({
        id: 'conflict-candidates',
        label: 'New records',
        records
      })
    }

    log.info('Finding conflict pairs (similarity search)...')
    const searchStart = clock.now()
    const conflictPairs = await findNewConflictsCore(unchecked, deps.store, maintenance)
    pairs = conflictPairs.length
    const searchDuration = clock.now() - searchStart
    log.info(`Found ${pairs} conflict pairs in ${searchDuration}ms (threshold: ${maintenance.conflictSimilarityThreshold})`)

    const deprecatedIds = new Set<string>()
    const failedNewIds = new Set<string>()
    let currentNewId: string | null = null
    let pendingActions: ConflictMaintenanceAction[] = []
    let pendingKeptBoth = 0
    let pendingFailed = false

    const resetPending = (newId: string) => {
      currentNewId = newId
      pendingActions = []
      pendingKeptBoth = 0
      pendingFailed = false
    }

    const flushPending = async () => {
      if (!currentNewId) return
      if (pendingFailed) {
        pendingActions = []
        pendingKeptBoth = 0
        return
      }

      if (dryRun) {
        actions.push(...pendingActions)
        for (const action of pendingActions) {
          if (!action.recordId) continue
          deprecatedIds.add(action.recordId)
          if (action.recordId === currentNewId) {
            deprecatedNew += 1
          } else {
            deprecatedExisting += 1
          }
        }
        keptBoth += pendingKeptBoth
        return
      }

      let writeFailed = false
      for (const action of pendingActions) {
        if (!action.recordId) continue
        const supersedingRecordId = typeof action.details?.supersedingRecordId === 'string'
          ? action.details.supersedingRecordId
          : undefined
        const reason = supersedingRecordId
          ? `conflict-resolution:superseded-by:${supersedingRecordId}`
          : `conflict-resolution:${String(action.details?.verdict ?? 'deprecate')}`
        let updatedRecord = false
        try {
          updatedRecord = await markDeprecatedCore(
            action.recordId,
            deps.store,
            supersedingRecordId ? { supersedingRecordId, reason } : { reason },
            clock
          )
        } catch (error) {
          errors += 1
          failedNewIds.add(currentNewId)
          const message = error instanceof Error ? error.message : String(error)
          log.warn(`Skipping conflict action for ${action.recordId}: ${message}`)
          writeFailed = true
          break
        }
        if (updatedRecord) {
          actions.push(action)
          deprecatedIds.add(action.recordId)
          if (action.recordId === currentNewId) {
            deprecatedNew += 1
          } else {
            deprecatedExisting += 1
          }
        }
      }
      if (!writeFailed) {
        keptBoth += pendingKeptBoth
      }
    }

    if (pairs > 0) {
      log.info(`Adjudicating ${pairs} pairs via LLM (batch size: ${maintenance.conflictCheckBatchSize})...`)
    }
    const adjudicationStart = clock.now()

    for (let i = 0; i < conflictPairs.length; i += maintenance.conflictCheckBatchSize) {
      const batch = conflictPairs.slice(i, i + maintenance.conflictCheckBatchSize)

      for (const pair of batch) {
        const newId = pair.newRecord.id
        if (currentNewId && newId !== currentNewId) {
          await flushPending()
          resetPending(newId)
        } else if (!currentNewId) {
          resetPending(newId)
        }

        if (
          deprecatedIds.has(newId)
          || deprecatedIds.has(pair.existingRecord.id)
          || failedNewIds.has(newId)
        ) {
          continue
        }

        try {
          const verdict = normalizeConflictVerdictForPair(
            await resolveConflictWithLLMCore(pair, deps.llm, {
              model: deps.model,
              maxTokens: deps.maxTokens,
              clock,
              tokenUsage: deps.tokenUsage
            }),
            pair
          )
          checked += 1

          if (checked % 5 === 0 || checked === pairs) {
            const elapsed = clock.now() - adjudicationStart
            const avgMs = Math.round(elapsed / checked)
            const remaining = pairs - checked
            const etaMs = remaining * avgMs
            const etaSec = Math.round(etaMs / 1000)
            log.info(`Adjudicated ${checked}/${pairs} pairs (${avgMs}ms/pair, ~${etaSec}s remaining)`)
          }

          if (verdict.verdict === 'deprecate_existing') {
            const supersedingRecordId = resolveConflictSupersedingRecordId(
              verdict,
              pair.existingRecord.id,
              pair.newRecord.id
            )
            const action: ConflictMaintenanceAction = {
              type: 'deprecate',
              recordId: pair.existingRecord.id,
              snippet: truncateSnippet(buildRecordSnippet(pair.existingRecord)),
              reason: verdict.reason,
              details: {
                verdict: verdict.verdict,
                candidateId: newId,
                existingId: pair.existingRecord.id,
                supersedingRecordId
              }
            }
            pendingActions.push(action)
          } else if (verdict.verdict === 'deprecate_candidate') {
            const supersedingRecordId = resolveConflictSupersedingRecordId(
              verdict,
              pair.newRecord.id,
              pair.existingRecord.id
            )
            const action: ConflictMaintenanceAction = {
              type: 'deprecate',
              recordId: newId,
              snippet: truncateSnippet(buildRecordSnippet(pair.newRecord)),
              reason: verdict.reason,
              details: {
                verdict: verdict.verdict,
                candidateId: newId,
                existingId: pair.existingRecord.id,
                supersedingRecordId
              }
            }
            pendingActions = [action]
            pendingKeptBoth = 0
            deprecatedIds.add(newId)
          } else {
            pendingKeptBoth += 1
          }
        } catch {
          errors += 1
          failedNewIds.add(newId)
          pendingActions = []
          pendingKeptBoth = 0
          pendingFailed = true
        }
      }
    }

    await flushPending()

    if (checked > 0) {
      const adjudicationDuration = clock.now() - adjudicationStart
      log.info(`Adjudication complete in ${Math.round(adjudicationDuration / 1000)}s`)
      log.info(`Verdicts: ${deprecatedExisting} deprecate_existing, ${deprecatedNew} deprecate_candidate, ${keptBoth} keep_both`)
    }

    const candidatesToMark = unchecked.filter(r => !deprecatedIds.has(r.id) && !failedNewIds.has(r.id))
    if (candidatesToMark.length > 0) {
      if (dryRun) {
        processed = candidatesToMark.length
      } else {
        const idsToMark = candidatesToMark.map(r => r.id)
        log.info(`Marking ${idsToMark.length} records as conflict-checked (patchMany)...`)
        const checkedAt = clock.now()
        processed = await deps.store.patchMany(idsToMark, { lastConflictCheck: checkedAt })
        const failed = Math.max(0, idsToMark.length - processed)
        if (failed > 0) {
          log.warn(`Failed to mark ${failed} records`)
        }
      }
    }

    log.info(`Conflict resolution complete: ${processed} records processed, ${errors} errors`)
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    log.error('Conflict resolution failed', error)
    return {
      actions,
      summary: { candidates, pairs, checked, deprecatedExisting, deprecatedNew, keptBoth, processed, errors },
      candidates: candidateGroups,
      error: message
    }
  }

  return {
    actions,
    summary: { candidates, pairs, checked, deprecatedExisting, deprecatedNew, keptBoth, processed, errors },
    candidates: candidateGroups
  }
}
