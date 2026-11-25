import type { MemoryRecord, MemoryStatsSummary } from './types.js'

export const GLOBAL_STATS_PROJECT_LABEL = '(global)'

export interface MemoryStatsFinalizeInput {
  active: number
  deprecated: number
  totalAll?: number
  byType: Record<string, number>
  byProject: Record<string, number>
  byScope: Record<string, number>
  totalRetrieval: number
  totalUsage: number
  recordsWithRetrieval: number
}

export interface MemoryStatsAccumulator {
  add(record: MemoryRecord): void
  finish(): MemoryStatsSummary
}

export function emptyMemoryStatsSummary(): MemoryStatsSummary {
  return {
    total: 0,
    active: 0,
    totalAll: 0,
    byType: {},
    byProject: {},
    byScope: {},
    avgRetrievalCount: 0,
    avgUsageCount: 0,
    avgUsageRatio: 0,
    deprecated: 0
  }
}

/**
 * Shared finalization for memory pool stats across local LanceDB and server SQLite.
 *
 * Averages are computed strictly over active records with `retrievalCount > 0`
 * so unretrieved memories do not dilute usefulness metrics.
 */
export function finalizeMemoryStats(input: MemoryStatsFinalizeInput): MemoryStatsSummary {
  const active = Math.max(0, input.active)
  const deprecated = Math.max(0, input.deprecated)
  const totalAll = input.totalAll !== undefined ? Math.max(0, input.totalAll) : active + deprecated
  const recordsWithRetrieval = Math.max(0, input.recordsWithRetrieval)
  const totalRetrieval = Math.max(0, input.totalRetrieval)
  const totalUsage = Math.max(0, input.totalUsage)

  return {
    total: active,
    active,
    totalAll,
    byType: { ...input.byType },
    byProject: { ...input.byProject },
    byScope: { ...input.byScope },
    avgRetrievalCount: recordsWithRetrieval > 0 ? totalRetrieval / recordsWithRetrieval : 0,
    avgUsageCount: recordsWithRetrieval > 0 ? totalUsage / recordsWithRetrieval : 0,
    avgUsageRatio: totalRetrieval > 0 ? totalUsage / totalRetrieval : 0,
    deprecated
  }
}

export function resolveStatsProjectKey(
  record: Pick<MemoryRecord, 'project'>,
  emptyProjectLabel: string = GLOBAL_STATS_PROJECT_LABEL
): string {
  const project = typeof record.project === 'string' ? record.project.trim() : ''
  return project || emptyProjectLabel
}

export function createMemoryStatsAccumulator(
  options: { emptyProjectLabel?: string } = {}
): MemoryStatsAccumulator {
  const emptyProjectLabel = options.emptyProjectLabel ?? GLOBAL_STATS_PROJECT_LABEL
  const byType: Record<string, number> = {}
  const byProject: Record<string, number> = {}
  const byScope: Record<string, number> = {}
  let active = 0
  let deprecated = 0
  let totalAll = 0
  let totalRetrieval = 0
  let totalUsage = 0
  let recordsWithRetrieval = 0

  return {
    add(record: MemoryRecord): void {
      totalAll += 1
      if (record.deprecated) {
        deprecated += 1
        return
      }

      active += 1
      byType[record.type] = (byType[record.type] ?? 0) + 1

      const projectKey = resolveStatsProjectKey(record, emptyProjectLabel)
      byProject[projectKey] = (byProject[projectKey] ?? 0) + 1

      const scope = record.scope ?? 'project'
      byScope[scope] = (byScope[scope] ?? 0) + 1

      const retrieval = record.retrievalCount ?? 0
      const usage = record.usageCount ?? 0
      if (retrieval > 0) {
        recordsWithRetrieval += 1
        totalRetrieval += retrieval
        totalUsage += usage
      }
    },
    finish(): MemoryStatsSummary {
      return finalizeMemoryStats({
        active,
        deprecated,
        totalAll,
        byType,
        byProject,
        byScope,
        totalRetrieval,
        totalUsage,
        recordsWithRetrieval
      })
    }
  }
}

export function summarizeMemoryStats(
  records: Iterable<MemoryRecord>,
  options: { emptyProjectLabel?: string } = {}
): MemoryStatsSummary {
  const acc = createMemoryStatsAccumulator(options)
  for (const record of records) {
    acc.add(record)
  }
  return acc.finish()
}
