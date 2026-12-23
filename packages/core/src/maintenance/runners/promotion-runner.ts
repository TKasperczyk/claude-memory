import { systemClock, type Clock, type LlmTransport, type MemoryStore, type TokenUsageRecorder } from '../../ports.js'
import { buildCandidateRecord } from '../../shared.js'
import type { MaintenanceAction, MaintenanceCandidateGroup, MaintenanceSettings } from '../../types.js'
import { MaintenanceRefusal } from '../completion.js'
import {
  GLOBAL_PROMOTION_MIN_CONFIDENCE,
  checkGlobalPromotionCore,
  isConfidenceSufficient,
  promoteToGlobalCore
} from '../operations.js'
import { findGlobalCandidatesCore } from '../scans.js'
import { applyActionWithDryRun, buildActionFromRecord, buildErrorResult, buildResult, toErrorMessage } from './shared.js'
import type { MaintenanceRunResult } from './types.js'

export interface RunGlobalPromotionDeps {
  store: Pick<MemoryStore, 'query' | 'patchMany'>
  llm: LlmTransport
  model: string
  maxTokens: number
  clock?: Clock
  tokenUsage?: TokenUsageRecorder
}

export async function runGlobalPromotionCore(
  dryRun: boolean,
  maintenance: MaintenanceSettings,
  deps: RunGlobalPromotionDeps
): Promise<MaintenanceRunResult> {
  const clock = deps.clock ?? systemClock
  const actions: MaintenanceAction[] = []
  const candidateGroups: MaintenanceCandidateGroup[] = []
  let candidates = 0
  let checked = 0
  let promoted = 0
  let skippedRecent = 0
  let refused = 0
  let errors = 0

  try {
    const records = await findGlobalCandidatesCore(deps.store, maintenance)
    candidates = records.length

    if (records.length > 0) {
      const candidateRecords = records.map(record =>
        buildCandidateRecord(record, 'eligible for global promotion', { scope: record.scope ?? 'project' })
      )

      candidateGroups.push({
        id: 'global-promotion',
        label: 'Promotion candidates',
        records: candidateRecords
      })
    }

    const cutoff = clock.now() - maintenance.globalPromotionRecheckDays * 24 * 60 * 60 * 1000
    const eligible = records.filter(record => (record.lastGlobalCheck ?? 0) < cutoff)
    skippedRecent = candidates - eligible.length

    const batch = selectPromotionBatch(eligible, maintenance.globalPromotionBatchSize)

    for (const record of batch) {
      const checkedAt = clock.now()

      try {
        const result = await checkGlobalPromotionCore(record, deps.llm, {
          model: deps.model,
          maxTokens: deps.maxTokens,
          clock,
          tokenUsage: deps.tokenUsage
        })
        checked += 1
        const confidenceOk = isConfidenceSufficient(result.confidence, GLOBAL_PROMOTION_MIN_CONFIDENCE)
        const detail = result.reason
          ? `confidence=${result.confidence} reason=${result.reason}`
          : `confidence=${result.confidence}`

        if (result.shouldPromote && confidenceOk) {
          const action = buildActionFromRecord({
            type: 'promote',
            record,
            reason: detail,
            details: { scope: record.scope ?? 'project' }
          })

          const applied = await applyActionWithDryRun(
            dryRun,
            actions,
            action,
            () => promoteToGlobalCore(record.id, deps.store)
          )
          if (!applied) throw new Error('Failed to persist promotion')
          promoted += 1
        }
      } catch (error) {
        if (error instanceof MaintenanceRefusal) {
          refused += 1
          console.warn(error.message)
        } else {
          errors += 1
          console.warn(`Global promotion failed for ${record.id}: ${toErrorMessage(error)}`)
          continue
        }
      }

      if (!dryRun) {
        try {
          const updated = await deps.store.patchMany([record.id], { lastGlobalCheck: checkedAt })
          if (updated !== 1) throw new Error(`updated ${updated}/1 records`)
        } catch (error) {
          errors += 1
          console.warn(`Global promotion check marker failed for ${record.id}: ${toErrorMessage(error)}`)
        }
      }
    }
  } catch (error) {
    return buildErrorResult(actions, { candidates, checked, promoted, skippedRecent, refused, errors: errors + 1 }, candidateGroups, error)
  }

  return buildResult(actions, { candidates, checked, promoted, skippedRecent, refused, errors }, candidateGroups)
}

export function selectPromotionBatch<T>(records: T[], batchSize: number): T[] {
  if (records.length <= batchSize) return records
  const shuffled = [...records]
  for (let i = shuffled.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]]
  }
  return shuffled.slice(0, batchSize)
}
