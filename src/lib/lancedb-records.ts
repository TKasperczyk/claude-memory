import {
  buildEmbeddingInput,
  buildExactText,
  buildSearchText,
  normalizeRecord,
  serializeRecord
} from '@claude-memory/core'
import { embed, ensureEmbeddingDim } from './embed.js'
import {
  CONTENT_MAX_LENGTH,
  EXACT_TEXT_MAX_LENGTH,
  SEARCH_TEXT_MAX_LENGTH,
  SOURCE_EXCERPT_MAX_LENGTH,
  SOURCE_SESSION_ID_MAX_LENGTH
} from './lancedb-schema.js'
import { EMBEDDING_DIM, type Config, type MemoryRecord } from './types.js'

export type LanceRow = Record<string, unknown>

export async function buildLanceRow(record: MemoryRecord, config: Config): Promise<LanceRow> {
  const normalized = normalizeRecord(record)
  const content = serializeRecord(normalized)
  if (content.length > CONTENT_MAX_LENGTH) {
    throw new Error(`Record content exceeds ${CONTENT_MAX_LENGTH} chars (id: ${normalized.id})`)
  }

  const exactTextRaw = buildExactText(normalized)
  const exactText = truncateString(exactTextRaw, EXACT_TEXT_MAX_LENGTH)
  const searchTextRaw = buildSearchText(normalized) || exactTextRaw
  const searchText = truncateString(searchTextRaw, SEARCH_TEXT_MAX_LENGTH)
  const sourceSessionId = normalizeOptionalString(normalized.sourceSessionId)
  const sourceExcerpt = normalizeOptionalString(normalized.sourceExcerpt)

  const embedding = normalized.embedding
    ?? await embed(buildEmbeddingInput(normalized, exactTextRaw, content), config)
  ensureEmbeddingDim(embedding, config.embeddings.dimensions ?? EMBEDDING_DIM)

  // LanceDB's JS SDK needs plain number[] for FixedSizeList columns — Float32Array breaks inferSchema
  const embeddingArray = Array.isArray(embedding) ? embedding : Array.from(embedding as unknown as ArrayLike<number>)

  return {
    id: normalized.id,
    type: normalized.type,
    content,
    exact_text: exactText,
    search_text: searchText,
    project: normalized.project ?? '',
    scope: normalized.scope,
    timestamp: toInt64(normalized.timestamp, Date.now()),
    success_count: toInt64(normalized.successCount, 0),
    failure_count: toInt64(normalized.failureCount, 0),
    retrieval_count: toInt64(normalized.retrievalCount, 0),
    usage_count: toInt64(normalized.usageCount, 0),
    last_retrieved_at: toInt64(normalized.lastRetrievedAt, 0),
    last_used: toInt64(normalized.lastUsed, normalized.timestamp ?? Date.now()),
    deprecated: Boolean(normalized.deprecated),
    deprecated_at: normalized.deprecatedAt ?? null,
    deprecated_reason: normalizeOptionalString(normalized.deprecatedReason) ?? null,
    superseding_record_id: normalizeOptionalString(normalized.supersedingRecordId) ?? null,
    generalized: Boolean(normalized.generalized),
    last_generalization_check: toInt64(normalized.lastGeneralizationCheck, 0),
    last_global_check: toInt64(normalized.lastGlobalCheck, 0),
    last_consolidation_check: toInt64(normalized.lastConsolidationCheck, 0),
    last_cross_type_consolidation_check: toInt64(normalized.lastCrossTypeConsolidationCheck, 0),
    last_conflict_check: toInt64(normalized.lastConflictCheck, 0),
    last_currentness_check: toInt64(normalized.lastCurrentnessCheck, 0),
    last_warning_synthesis_check: toInt64(normalized.lastWarningSynthesisCheck, 0),
    source_session_id: sourceSessionId ? truncateString(sourceSessionId, SOURCE_SESSION_ID_MAX_LENGTH) : null,
    source_excerpt: sourceExcerpt ? truncateString(sourceExcerpt, SOURCE_EXCERPT_MAX_LENGTH) : null,
    embedding: embeddingArray
  }
}

function truncateString(value: string, maxLength: number): string {
  if (value.length <= maxLength) return value
  return value.slice(0, maxLength)
}

function toInt64(value: number | string | bigint | undefined, fallback: number): number {
  if (typeof value === 'bigint') return Number(value)
  if (typeof value === 'number' && !Number.isNaN(value)) return Math.trunc(value)
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value)
    if (!Number.isNaN(parsed)) return Math.trunc(parsed)
  }
  return Math.trunc(fallback)
}

function normalizeOptionalString(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim()
  return trimmed ? trimmed : undefined
}
