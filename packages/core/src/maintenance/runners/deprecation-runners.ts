import {
  systemClock,
  type Clock,
  type CommandValidityChecker,
  type MemoryDeprecationStore,
  type MemoryStore
} from '../../ports.js'
import { buildCandidateRecord } from '../../shared.js'
import type { MaintenanceAction, MaintenanceCandidateGroup, MaintenanceSettings, MemoryRecord } from '../../types.js'
import { markDeprecatedCore } from '../operations.js'
import {
  findLowUsageHighRetrievalCore,
  findLowUsageRecordsCore,
  findStaleRecordsCore,
  findStaleUnusedRecordsCore,
  isRecordTtlExpired
} from '../scans.js'
import { applyActionWithDryRun, buildActionFromRecord, buildErrorResult, buildResult } from './shared.js'
import type { MaintenanceRunResult } from './types.js'

const DAY_MS = 24 * 60 * 60 * 1000

export interface DeprecationRunnerDeps {
  store: MemoryDeprecationStore & Pick<MemoryStore, 'query'>
  clock?: Clock
  validityChecker?: CommandValidityChecker
}

export async function runStaleCheckCore(
  dryRun: boolean,
  maintenance: MaintenanceSettings,
  deps: DeprecationRunnerDeps
): Promise<MaintenanceRunResult> {
  const clock = deps.clock ?? systemClock
  const actions: MaintenanceAction[] = []
  const candidateGroups: MaintenanceCandidateGroup[] = []
  let checked = 0
  let deprecated = 0
  let errors = 0

  const checkValidityFn = deps.validityChecker
    ? (record: MemoryRecord) => deps.validityChecker!.checkCommandValidity(record)
    : (record: MemoryRecord) => {
        const ttlCheck = isRecordTtlExpired(record, clock.now())
        return ttlCheck.expired
          ? { valid: false, reason: `ttl-expired:${ttlCheck.ttlDays}d` }
          : { valid: true }
      }

  try {
    const records = await findStaleRecordsCore(deps.store, maintenance, clock)
    checked = records.length

    if (records.length > 0) {
      const candidateRecords = records.map(record => {
        const lastUsed = record.lastUsed ?? record.timestamp ?? 0
        const ageDays = lastUsed ? Math.floor((clock.now() - lastUsed) / DAY_MS) : 0
        const reason = ageDays > 0 ? `last used ${ageDays}d ago` : 'stale record'
        return buildCandidateRecord(record, reason, { ageDays })
      })

      candidateGroups.push({
        id: 'stale-candidates',
        label: 'Stale records',
        records: candidateRecords
      })
    }

    for (const record of records) {
      try {
        const validity = await checkValidityFn(record)
        if (validity.valid) continue

        const reason = validity.reason ?? 'invalid'
        const action = buildActionFromRecord({
          type: 'deprecate',
          record,
          reason,
          details: { validityReason: reason }
        })

        const applied = await applyActionWithDryRun(
          dryRun,
          actions,
          action,
          () => markDeprecatedCore(record.id, deps.store, { reason: `stale-check:${reason}` }, clock)
        )
        if (applied) {
          deprecated += 1
        }
      } catch {
        errors += 1
      }
    }
  } catch (error) {
    return buildErrorResult(actions, { checked, deprecated, errors }, candidateGroups, error)
  }

  return buildResult(actions, { checked, deprecated, errors }, candidateGroups)
}

export async function runLowUsageDeprecationCore(
  dryRun: boolean,
  maintenance: MaintenanceSettings,
  deps: DeprecationRunnerDeps
): Promise<MaintenanceRunResult> {
  const clock = deps.clock ?? systemClock
  const actions: MaintenanceAction[] = []
  const candidateGroups: MaintenanceCandidateGroup[] = []
  let candidates = 0
  let deprecated = 0
  let errors = 0

  try {
    const records = await findLowUsageHighRetrievalCore(deps.store, maintenance)
    candidates = records.length

    if (records.length > 0) {
      const candidateRecords = records.map(record => {
        const retrievalCount = record.retrievalCount ?? 0
        const usageCount = record.usageCount ?? 0
        const reason = `zero-usage:${retrievalCount} retrievals`
        return buildCandidateRecord(record, reason, { retrievalCount, usageCount })
      })

      candidateGroups.push({
        id: 'low-usage-zero',
        label: 'Zero usage candidates',
        records: candidateRecords
      })
    }

    for (const record of records) {
      const retrievalCount = record.retrievalCount ?? 0
      const usageCount = record.usageCount ?? 0
      const reason = `zero-usage:${retrievalCount} retrievals`
      const action = buildActionFromRecord({
        type: 'deprecate',
        record,
        reason,
        details: { retrievalCount, usageCount }
      })

      try {
        const applied = await applyActionWithDryRun(
          dryRun,
          actions,
          action,
          () => markDeprecatedCore(record.id, deps.store, { reason: 'low-usage-zero' }, clock)
        )
        if (applied) {
          deprecated += 1
        }
      } catch {
        errors += 1
      }
    }
  } catch (error) {
    return buildErrorResult(actions, { candidates, deprecated, errors }, candidateGroups, error)
  }

  return buildResult(actions, { candidates, deprecated, errors }, candidateGroups)
}

export async function runStaleUnusedDeprecationCore(
  dryRun: boolean,
  maintenance: MaintenanceSettings,
  deps: DeprecationRunnerDeps
): Promise<MaintenanceRunResult> {
  const clock = deps.clock ?? systemClock
  const actions: MaintenanceAction[] = []
  const candidateGroups: MaintenanceCandidateGroup[] = []
  let candidates = 0
  let deprecated = 0
  let errors = 0

  try {
    const records = await findStaleUnusedRecordsCore(deps.store, maintenance, clock)
    candidates = records.length

    if (records.length > 0) {
      const candidateRecords = records.map(record => {
        const ageInDays = Math.floor((clock.now() - (record.timestamp ?? 0)) / DAY_MS)
        const reason = `stale-unused:${ageInDays} days old, never used`
        return buildCandidateRecord(record, reason, { ageInDays, usageCount: 0 })
      })

      candidateGroups.push({
        id: 'stale-unused',
        label: 'Stale unused candidates',
        records: candidateRecords
      })
    }

    for (const record of records) {
      const ageInDays = Math.floor((clock.now() - (record.timestamp ?? 0)) / DAY_MS)
      const reason = `stale-unused:${ageInDays} days old, never used`
      const action = buildActionFromRecord({
        type: 'deprecate',
        record,
        reason,
        details: { ageInDays, usageCount: 0 }
      })

      try {
        const applied = await applyActionWithDryRun(
          dryRun,
          actions,
          action,
          () => markDeprecatedCore(record.id, deps.store, { reason: 'stale-unused' }, clock)
        )
        if (applied) {
          deprecated += 1
        }
      } catch {
        errors += 1
      }
    }
  } catch (error) {
    return buildErrorResult(actions, { candidates, deprecated, errors }, candidateGroups, error)
  }

  return buildResult(actions, { candidates, deprecated, errors }, candidateGroups)
}

export async function runLowUsageCheckCore(
  dryRun: boolean,
  maintenance: MaintenanceSettings,
  deps: DeprecationRunnerDeps
): Promise<MaintenanceRunResult> {
  const clock = deps.clock ?? systemClock
  const actions: MaintenanceAction[] = []
  const candidateGroups: MaintenanceCandidateGroup[] = []
  let candidates = 0
  let deprecated = 0
  let errors = 0

  try {
    const records = await findLowUsageRecordsCore(deps.store, maintenance)
    candidates = records.length

    if (records.length > 0) {
      const candidateRecords = records.map(record => {
        const retrievalCount = record.retrievalCount ?? 1
        const usageCount = record.usageCount ?? 0
        const ratio = usageCount / Math.max(retrievalCount, 1)
        const reason = `low-usage:${Math.round(ratio * 100)}% over ${retrievalCount} retrievals`
        return buildCandidateRecord(record, reason, { retrievalCount, usageCount, ratio })
      })

      candidateGroups.push({
        id: 'low-usage-ratio',
        label: 'Low usage candidates',
        records: candidateRecords
      })
    }

    for (const record of records) {
      const retrievalCount = record.retrievalCount ?? 1
      const usageCount = record.usageCount ?? 0
      const ratio = usageCount / Math.max(retrievalCount, 1)
      const reason = `low-usage:${Math.round(ratio * 100)}% over ${retrievalCount} retrievals`
      const action = buildActionFromRecord({
        type: 'deprecate',
        record,
        reason,
        details: { retrievalCount, usageCount, ratio }
      })

      try {
        const applied = await applyActionWithDryRun(
          dryRun,
          actions,
          action,
          () => markDeprecatedCore(record.id, deps.store, { reason: 'low-usage-ratio' }, clock)
        )
        if (applied) {
          deprecated += 1
        }
      } catch {
        errors += 1
      }
    }
  } catch (error) {
    return buildErrorResult(actions, { candidates, deprecated, errors }, candidateGroups, error)
  }

  return buildResult(actions, { candidates, deprecated, errors }, candidateGroups)
}
