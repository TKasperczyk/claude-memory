import type { ExtractionRecordSummary, MemoryRecord, RecordType } from './types.js'
import { getRecordSummaryText, type RecordSummaryOptions } from './record-fields.js'

export type RecordSummarySource = {
  type: RecordType
  command?: string
  errorText?: string
  what?: string
  name?: string
  avoid?: string
  useInstead?: string
}

export type { RecordSummaryOptions }

export type ExtractionRecordOutcomeMetadata = Pick<
  ExtractionRecordSummary,
  'id' | 'outcome' | 'storedRecordId' | 'dedupSimilarity' | 'storeError'
>

export function getRecordSummary(record: MemoryRecord): string
export function getRecordSummary(
  record: RecordSummarySource,
  options?: RecordSummaryOptions
): string | undefined
export function getRecordSummary(
  record: RecordSummarySource,
  options: RecordSummaryOptions = {}
): string | undefined {
  return getRecordSummaryText(record, options)
}

export function buildExtractionRecordSummaries(
  records: MemoryRecord[],
  outcomes: ExtractionRecordOutcomeMetadata[] = []
): ExtractionRecordSummary[] {
  const outcomesById = new Map(outcomes.map(outcome => [outcome.id, outcome]))
  const summaries: ExtractionRecordSummary[] = []
  for (const record of records) {
    const summary = getRecordSummary(record)
    if (!record.id || !summary) continue
    const outcome = outcomesById.get(record.id)
    summaries.push({
      id: record.id,
      type: record.type,
      summary,
      timestamp: record.timestamp,
      ...(outcome?.outcome ? { outcome: outcome.outcome } : {}),
      ...(outcome?.storedRecordId ? { storedRecordId: outcome.storedRecordId } : {}),
      ...(typeof outcome?.dedupSimilarity === 'number' ? { dedupSimilarity: outcome.dedupSimilarity } : {}),
      ...(outcome?.storeError ? { storeError: outcome.storeError } : {})
    })
  }
  return summaries
}
