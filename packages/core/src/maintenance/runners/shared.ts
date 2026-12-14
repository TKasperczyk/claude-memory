import { asStringArray, asTrimmedString } from '../../parsing.js'
import { buildRecordSnippet, truncateSnippet } from '../../shared.js'
import type {
  MaintenanceAction,
  MaintenanceActionDetails,
  MaintenanceActionType,
  MaintenanceCandidateGroup,
  MaintenanceRunSummary,
  MemoryRecord,
  OperationResult
} from '../../types.js'
import type { MaintenanceRunResult } from './types.js'

export function emptyMaintenanceRunSummary(): MaintenanceRunSummary {
  return {
    totalActions: 0,
    totalDeprecated: 0,
    totalUpdated: 0,
    totalMerged: 0,
    totalPromoted: 0,
    totalSuggestions: 0,
    operationsRun: 0,
    operationsFailed: 0
  }
}

export function sumOperationDurations(results: OperationResult[]): number {
  return results.reduce((total, result) => {
    const duration = Number.isFinite(result.duration) ? Math.max(0, Math.trunc(result.duration)) : 0
    return total + duration
  }, 0)
}

export function normalizeOperations(operations: string[], results: OperationResult[]): string[] {
  const normalized = asStringArray(operations, { trim: true, filterEmpty: true, unique: true })
  if (normalized.length > 0) return normalized
  return asStringArray(results.map(result => result.operation), { trim: true, filterEmpty: true, unique: true })
}

export function hasOperationErrors(result: OperationResult): boolean {
  if (Boolean(asTrimmedString(result.error))) return true
  const errCount = result.summary?.errors
  return typeof errCount === 'number' && Number.isFinite(errCount) && errCount > 0
}

export function hasMaintenanceRunErrors(
  results: OperationResult[],
  summary: MaintenanceRunSummary
): boolean {
  return summary.operationsFailed > 0 || results.some(hasOperationErrors)
}

export function aggregateResults(results: OperationResult[]): MaintenanceRunSummary {
  const summary = emptyMaintenanceRunSummary()

  for (const result of results) {
    summary.operationsRun += 1
    if (Boolean(asTrimmedString(result.error))) summary.operationsFailed += 1

    const actions = Array.isArray(result.actions) ? result.actions : []
    summary.totalActions += actions.length

    for (const action of actions) {
      switch (action.type) {
        case 'deprecate':
          summary.totalDeprecated += 1
          break
        case 'update':
          summary.totalUpdated += 1
          break
        case 'merge': {
          summary.totalMerged += 1
          const deprecatedIds = action.details?.deprecatedIds
          if (Array.isArray(deprecatedIds)) {
            summary.totalDeprecated += deprecatedIds.length
          }
          break
        }
        case 'promote':
          summary.totalPromoted += 1
          break
        case 'suggestion':
          summary.totalSuggestions += 1
          break
      }
    }
  }

  return summary
}

export function toErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function buildActionFromRecord(input: {
  type: MaintenanceActionType
  record: MemoryRecord
  reason: string
  details?: MaintenanceActionDetails
}): MaintenanceAction {
  return buildAction({
    type: input.type,
    recordId: input.record.id,
    snippet: truncateSnippet(buildRecordSnippet(input.record)),
    reason: input.reason,
    details: input.details
  })
}

export function buildAction(input: {
  type: MaintenanceActionType
  recordId?: string
  snippet: string
  reason: string
  details?: MaintenanceActionDetails
}): MaintenanceAction {
  return {
    type: input.type,
    ...(input.recordId ? { recordId: input.recordId } : {}),
    snippet: input.snippet,
    reason: input.reason,
    ...(input.details ? { details: input.details } : {})
  }
}

export function buildResult(
  actions: MaintenanceAction[],
  summary: Record<string, number>,
  candidates: MaintenanceCandidateGroup[]
): MaintenanceRunResult {
  return { actions, summary, candidates }
}

export function buildErrorResult(
  actions: MaintenanceAction[],
  summary: Record<string, number>,
  candidates: MaintenanceCandidateGroup[],
  error: unknown
): MaintenanceRunResult {
  return {
    actions,
    summary,
    candidates,
    error: toErrorMessage(error)
  }
}

export async function applyActionWithDryRun(
  dryRun: boolean,
  actions: MaintenanceAction[],
  action: MaintenanceAction,
  apply: () => Promise<boolean>
): Promise<boolean> {
  if (dryRun) {
    actions.push(action)
    return true
  }

  const updated = await apply()
  if (updated) {
    actions.push(action)
    return true
  }

  return false
}

export function buildDeprecatedRecordsById(
  records: MemoryRecord[]
): (deprecatedIds: string[]) => { id: string; snippet: string | null }[] {
  const recordById = new Map(records.map(record => [record.id, record]))

  return (deprecatedIds: string[]) =>
    deprecatedIds.map(id => {
      const record = recordById.get(id)
      return {
        id,
        snippet: record ? truncateSnippet(buildRecordSnippet(record)) : null
      }
    })
}
