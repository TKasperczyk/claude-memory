import { getRecordReviewFields, getRecordSupplementalEmbeddingParts } from './record-fields.js'
import { buildExactText, stripRecordEmbedding } from './shared.js'
import { isValidConfidence, isValidOutcome, isValidSeverity, isValidVolatility, normalizeScope } from './parsing.js'
import { normalizeRelations, upsertRelation } from './relations.js'
import type { MemoryRecord, RecordType, RecordVolatility } from './types.js'

export function buildEmbeddingInput(
  record: MemoryRecord,
  exactTextRaw?: string,
  content?: string
): string {
  const exactText = (exactTextRaw ?? buildExactText(record)).trim()
  const supplemental = buildSupplementalEmbeddingText(record)
  const combined = [exactText, supplemental].filter(part => part && part.length > 0).join('\n').trim()
  if (combined.length > 0) return combined
  return content ?? serializeRecord(record)
}

export function coerceCompactionEpoch(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0
    ? value
    : undefined
}

export function parseRecordFromRow(row: Record<string, unknown>, nowMs: number = Date.now()): MemoryRecord | null {
  let parsed: Partial<MemoryRecord> = {}

  if (typeof row.content === 'string') {
    try {
      parsed = JSON.parse(row.content) as Partial<MemoryRecord>
    } catch (error) {
      console.error('[claude-memory] Failed to parse record content:', error)
    }
  }

  const rawType = row.type ?? parsed.type
  if (!isRecordType(rawType)) {
    console.error('[claude-memory] Record type missing or invalid in stored row.')
    return null
  }

  const idValue = row.id ?? parsed.id
  if (!isNonEmptyString(idValue)) {
    console.error('[claude-memory] Record id missing in stored row.')
    return null
  }

  const topLevelVolatility = coerceOptionalVolatility(row.volatility)
  const topLevelTtlDays = toOptionalPositiveInt64(row.ttl_days as number | string | bigint | null | undefined)
  const volatility = topLevelVolatility ?? coerceOptionalVolatility(parsed.volatility)
  const ttlDays = topLevelTtlDays ?? toOptionalPositiveInt64(parsed.ttlDays)
  const createdAt = toOptionalInt64(parsed.createdAt)
  const observedAt = toOptionalInt64(parsed.observedAt)

  const record = {
    ...parsed,
    id: idValue,
    type: rawType,
    project: (row.project as string | undefined) ?? parsed.project,
    scope: normalizeScope(row.scope ?? parsed.scope),
    ...(volatility ? { volatility } : {}),
    ...(ttlDays !== undefined ? { ttlDays } : {}),
    timestamp: toInt64((row.timestamp as number | string | undefined) ?? parsed.timestamp, 0),
    ...(createdAt !== undefined ? { createdAt } : {}),
    ...(observedAt !== undefined ? { observedAt } : {}),
    successCount: toInt64((row.success_count as number | string | undefined) ?? parsed.successCount, 0),
    failureCount: toInt64((row.failure_count as number | string | undefined) ?? parsed.failureCount, 0),
    retrievalCount: toInt64((row.retrieval_count as number | string | undefined) ?? parsed.retrievalCount, 0),
    usageCount: toInt64((row.usage_count as number | string | undefined) ?? parsed.usageCount, 0),
    lastRetrievedAt: toInt64((row.last_retrieved_at as number | string | undefined) ?? parsed.lastRetrievedAt, 0),
    lastUsed: toInt64((row.last_used as number | string | undefined) ?? parsed.lastUsed, 0),
    deprecated: toBoolean(row.deprecated ?? parsed.deprecated, false),
    deprecatedAt: toOptionalInt64((row.deprecated_at as number | string | bigint | null | undefined) ?? parsed.deprecatedAt),
    deprecatedReason: coerceOptionalString(row.deprecated_reason) ?? parsed.deprecatedReason,
    supersedingRecordId: coerceOptionalString(row.superseding_record_id) ?? parsed.supersedingRecordId,
    generalized: toBoolean(row.generalized ?? parsed.generalized, false),
    lastGeneralizationCheck: toInt64(
      (row.last_generalization_check as number | string | undefined) ?? parsed.lastGeneralizationCheck,
      0
    ),
    lastGlobalCheck: toInt64(
      (row.last_global_check as number | string | undefined) ?? parsed.lastGlobalCheck,
      0
    ),
    lastConsolidationCheck: toInt64(
      (row.last_consolidation_check as number | string | undefined) ?? parsed.lastConsolidationCheck,
      0
    ),
    lastCrossTypeConsolidationCheck: toInt64(
      (row.last_cross_type_consolidation_check as number | string | undefined) ?? parsed.lastCrossTypeConsolidationCheck,
      0
    ),
    lastConflictCheck: toInt64(
      (row.last_conflict_check as number | string | undefined) ?? parsed.lastConflictCheck,
      0
    ),
    lastCurrentnessCheck: toInt64(
      (row.last_currentness_check as number | string | undefined) ?? parsed.lastCurrentnessCheck,
      0
    ),
    lastWarningSynthesisCheck: toInt64(
      (row.last_warning_synthesis_check as number | string | undefined) ?? parsed.lastWarningSynthesisCheck,
      0
    ),
    sourceSessionId: coerceOptionalString(row.source_session_id) ?? parsed.sourceSessionId,
    ...(coerceCompactionEpoch(parsed.sourceCompactionEpoch) !== undefined
      ? { sourceCompactionEpoch: coerceCompactionEpoch(parsed.sourceCompactionEpoch) }
      : {}),
    sourceExcerpt: coerceOptionalString(row.source_excerpt) ?? parsed.sourceExcerpt,
    relations: normalizeRelations(parsed.relations)
  } as MemoryRecord

  const supersedes = coerceOptionalString(record.supersedes)
  if (supersedes) {
    record.supersedes = supersedes
    if (!hasRelation(record, supersedes, 'supersedes')) {
      upsertRelation(record, {
        targetId: supersedes,
        kind: 'supersedes',
        weight: 1,
        now: new Date(record.timestamp || nowMs).toISOString()
      })
    }
  }

  if (!isValidRecord(record)) {
    console.error(`[claude-memory] Invalid record; skipping id=${record.id} type=${record.type}`)
    return null
  }

  const embeddingValue = row.embedding
  if (Array.isArray(embeddingValue)) {
    record.embedding = embeddingValue as number[]
  } else if (embeddingValue && typeof embeddingValue === 'object') {
    if (ArrayBuffer.isView(embeddingValue)) {
      record.embedding = Array.from(embeddingValue as unknown as ArrayLike<number>)
    } else if (typeof (embeddingValue as { toArray?: unknown }).toArray === 'function') {
      try {
        const arr = (embeddingValue as { toArray: () => unknown }).toArray()
        if (Array.isArray(arr)) {
          record.embedding = arr as number[]
        } else if (arr && typeof arr === 'object' && ArrayBuffer.isView(arr)) {
          record.embedding = Array.from(arr as unknown as ArrayLike<number>)
        }
      } catch {
        // ignore
      }
    }
  }

  return record
}

function serializePreviewContent(record: MemoryRecord): string {
  const fields = getRecordReviewFields(record)
  if (isPlainObject(fields.context)) {
    const { project: _project, ...context } = fields.context
    fields.context = Object.keys(context).length ? context : undefined
  }
  return JSON.stringify(fields)
}

export function mergeRecords(existing: MemoryRecord, updates: Partial<MemoryRecord>): MemoryRecord {
  const safeUpdates = { ...updates } as Record<string, unknown>
  if ('context' in safeUpdates && !isPlainObject(safeUpdates.context)) {
    delete safeUpdates.context
  }

  const effectiveScope = (safeUpdates.scope === 'global' || safeUpdates.scope === 'environment' || safeUpdates.scope === 'project')
    ? safeUpdates.scope
    : (existing.scope ?? 'project')
  const allowProjectClear = effectiveScope === 'global' || effectiveScope === 'environment'

  const merged = { ...existing, ...safeUpdates } as MemoryRecord
  const hasExplicitProjectUpdate = 'project' in safeUpdates && safeUpdates.project !== undefined

  if (hasExplicitProjectUpdate) {
    const nextProject = typeof safeUpdates.project === 'string' ? safeUpdates.project.trim() : ''
    if (!nextProject && !allowProjectClear && existing.project) {
      // Never orphan a project-scoped record by clearing its project.
      merged.project = existing.project
    } else {
      merged.project = nextProject
    }
  }

  if (
    existing.type !== 'discovery'
    && existing.type !== 'warning'
    && 'context' in safeUpdates
    && isPlainObject(safeUpdates.context)
  ) {
    const mergedWithContext = merged as Exclude<MemoryRecord, { type: 'discovery' } | { type: 'warning' }>
    const incomingCtx = safeUpdates.context as Record<string, unknown>
    const existingCtx = isPlainObject(existing.context) ? existing.context : {}
    if (Object.keys(incomingCtx).length === 0) {
      // Empty `context: {}` must never wipe existing context or project.
      mergedWithContext.context = { ...existingCtx } as typeof existing.context
    } else {
      const nextContext: Record<string, unknown> = { ...existingCtx }
      for (const [k, v] of Object.entries(incomingCtx)) {
        if (v === undefined || v === null || (typeof v === 'string' && v.trim() === '')) {
          if (k === 'project') {
            if (!allowProjectClear && existing.project) {
              continue
            }
            if (existing.type !== 'procedure') {
              nextContext[k] = ''
            } else {
              delete nextContext[k]
            }
          } else {
            delete nextContext[k]
          }
        } else {
          nextContext[k] = typeof v === 'string' ? v.trim() : v
        }
      }
      mergedWithContext.context = nextContext as typeof existing.context
      if (!hasExplicitProjectUpdate && 'project' in incomingCtx) {
        const nextCtxProject = typeof nextContext.project === 'string' ? nextContext.project.trim() : ''
        if (nextCtxProject || allowProjectClear) {
          merged.project = nextCtxProject
        }
      }
    }
  }

  if (
    hasExplicitProjectUpdate
    && merged.type !== 'discovery'
    && merged.type !== 'warning'
    && isPlainObject(merged.context)
  ) {
    const nextProject = typeof merged.project === 'string' ? merged.project.trim() : ''
    const nextContext = { ...(merged.context as Record<string, unknown>) }
    if (nextProject) {
      nextContext.project = nextProject
    } else if (allowProjectClear) {
      if (merged.type === 'procedure') {
        delete nextContext.project
      } else {
        nextContext.project = ''
      }
    }
    ;(merged as Exclude<MemoryRecord, { type: 'discovery' } | { type: 'warning' }>).context =
      nextContext as typeof merged.context
  }

  if (safeUpdates.scope === 'environment' && !hasExplicitProjectUpdate) {
    const incomingCtxProject =
      isPlainObject(safeUpdates.context) && typeof safeUpdates.context.project === 'string'
        ? safeUpdates.context.project.trim()
        : ''
    if (!incomingCtxProject) {
      merged.project = ''
      if (
        merged.type !== 'discovery'
        && merged.type !== 'warning'
        && isPlainObject(merged.context)
        && 'project' in merged.context
      ) {
        const nextContext = { ...(merged.context as Record<string, unknown>) }
        if (merged.type === 'procedure') {
          delete nextContext.project
        } else {
          nextContext.project = ''
        }
        ;(merged as Exclude<MemoryRecord, { type: 'discovery' } | { type: 'warning' }>).context =
          nextContext as typeof merged.context
      }
    }
  }

  if (updates.deprecated === false) {
    delete merged.deprecatedAt
    delete merged.deprecatedReason
    delete merged.supersedingRecordId
  }

  // Edits can change the takeaway even when the primary text is unchanged.
  if (existing.historyPreview && !updates.historyPreview
    && serializePreviewContent(existing) !== serializePreviewContent(merged)) {
    delete merged.historyPreview
  }

  return merged
}

export function needsEmbeddingRefresh(existing: MemoryRecord, updated: MemoryRecord): boolean {
  return buildEmbeddingInput(existing) !== buildEmbeddingInput(updated)
}

/** Requires matching normalized scopes and resolved projects. */
export function isSameScopeAndProject(a: MemoryRecord, b: MemoryRecord): boolean {
  return normalizeScope(a.scope) === normalizeScope(b.scope)
    && (resolveProject(a) ?? '') === (resolveProject(b) ?? '')
}

export function resolveProject(record: MemoryRecord): string | undefined {
  if (record.project) return record.project
  if ('context' in record && record.context && 'project' in record.context) {
    return record.context.project
  }
  return undefined
}

export function getRecordCreatedTimestamp(record: MemoryRecord): number | undefined {
  if (typeof record.createdAt === 'number' && Number.isFinite(record.createdAt) && record.createdAt > 0) {
    return record.createdAt
  }
  if (record.type === 'warning' && typeof record.synthesizedAt === 'number' && Number.isFinite(record.synthesizedAt) && record.synthesizedAt > 0) {
    return record.synthesizedAt
  }
  if (typeof record.timestamp === 'number' && Number.isFinite(record.timestamp) && record.timestamp > 0) {
    return record.timestamp
  }
  return undefined
}

export function getRecordEvidenceTimestamp(record: MemoryRecord): number | undefined {
  if (typeof record.observedAt === 'number' && Number.isFinite(record.observedAt) && record.observedAt > 0) {
    return record.observedAt
  }
  if (record.type === 'warning' && typeof record.synthesizedAt === 'number' && Number.isFinite(record.synthesizedAt) && record.synthesizedAt > 0) {
    return record.synthesizedAt
  }
  if (typeof record.timestamp === 'number' && Number.isFinite(record.timestamp) && record.timestamp > 0) {
    return record.timestamp
  }
  if (typeof record.lastUsed === 'number' && Number.isFinite(record.lastUsed) && record.lastUsed > 0) {
    return record.lastUsed
  }
  return undefined
}

export function normalizeRecord(record: MemoryRecord, nowMs: number = Date.now()): MemoryRecord {
  const project = record.project ?? resolveProject(record)
  const scope = normalizeScope(record.scope)
  const timestamp = toInt64(record.timestamp, nowMs)
  const createdAt = toOptionalInt64(record.createdAt)
  const observedAt = toOptionalInt64(record.observedAt)
  const successCount = toInt64(record.successCount, 0)
  const failureCount = toInt64(record.failureCount, 0)
  const retrievalCount = toInt64(record.retrievalCount, 0)
  const usageCount = toInt64(record.usageCount, 0)
  const lastRetrievedAt = toInt64(record.lastRetrievedAt, 0)
  const lastUsed = toInt64(record.lastUsed, timestamp)
  const deprecated = Boolean(record.deprecated ?? false)
  const deprecatedAt = toOptionalInt64(record.deprecatedAt)
  const deprecatedReason = normalizeOptionalString(record.deprecatedReason)
  const supersedingRecordId = normalizeOptionalString(record.supersedingRecordId)
  const generalized = toBoolean(record.generalized, false)
  const lastGeneralizationCheck = toInt64(record.lastGeneralizationCheck, 0)
  const lastGlobalCheck = toInt64(record.lastGlobalCheck, 0)
  const lastConsolidationCheck = toInt64(record.lastConsolidationCheck, 0)
  const lastCrossTypeConsolidationCheck = toInt64(record.lastCrossTypeConsolidationCheck, 0)
  const lastConflictCheck = toInt64(record.lastConflictCheck, 0)
  const lastCurrentnessCheck = toInt64(record.lastCurrentnessCheck, 0)
  const lastWarningSynthesisCheck = toInt64(record.lastWarningSynthesisCheck, 0)
  const supersedes = normalizeOptionalString(record.supersedes)
  const relations = normalizeRelations(record.relations)

  const normalized = {
    ...record,
    project,
    scope,
    timestamp,
    ...(createdAt !== undefined ? { createdAt } : {}),
    ...(observedAt !== undefined ? { observedAt } : {}),
    successCount,
    failureCount,
    retrievalCount,
    usageCount,
    lastRetrievedAt,
    lastUsed,
    deprecated,
    deprecatedAt,
    deprecatedReason,
    supersedingRecordId,
    generalized,
    lastGeneralizationCheck,
    lastGlobalCheck,
    lastConsolidationCheck,
    lastCrossTypeConsolidationCheck,
    lastConflictCheck,
    lastCurrentnessCheck,
    lastWarningSynthesisCheck,
    relations
  } as MemoryRecord

  if (supersedes) {
    normalized.supersedes = supersedes
    if (!hasRelation(normalized, supersedes, 'supersedes')) {
      upsertRelation(normalized, {
        targetId: supersedes,
        kind: 'supersedes',
        weight: 1,
        now: new Date(timestamp).toISOString()
      })
    }
  }

  return normalized
}

export function serializeRecord(record: MemoryRecord): string {
  return JSON.stringify(stripRecordEmbedding(record))
}

export function isValidRecord(record: MemoryRecord): boolean {
  if (!isNonEmptyString(record.id)) return false

  switch (record.type) {
    case 'command':
      return isNonEmptyString(record.command)
        && typeof record.exitCode === 'number'
        && !Number.isNaN(record.exitCode)
        && isValidOutcome(record.outcome)
        && isPlainObject(record.context)
    case 'error':
      return isNonEmptyString(record.errorText)
        && isNonEmptyString(record.errorType)
        && isNonEmptyString(record.resolution)
        && isPlainObject(record.context)
    case 'discovery':
      return isNonEmptyString(record.what)
        && isNonEmptyString(record.where)
        && isNonEmptyString(record.evidence)
        && isValidConfidence(record.confidence)
    case 'procedure':
      return isNonEmptyString(record.name)
        && isStringArray(record.steps)
        && record.steps.some(step => step.trim().length > 0)
        && isPlainObject(record.context)
    case 'warning':
      return isNonEmptyString(record.avoid)
        && isNonEmptyString(record.useInstead)
        && isNonEmptyString(record.reason)
        && isValidSeverity(record.severity)
  }

  return false
}

function hasRelation(record: MemoryRecord, targetId: string, kind: 'relates_to' | 'supersedes'): boolean {
  return Boolean(record.relations?.some(relation =>
    relation.targetId === targetId && relation.kind === kind
  ))
}

function buildSupplementalEmbeddingText(record: MemoryRecord): string | undefined {
  return joinEmbeddingParts(getRecordSupplementalEmbeddingParts(record))
}

function joinEmbeddingParts(parts: Array<string | undefined>): string | undefined {
  const filtered = parts
    .map(part => (typeof part === 'string' ? part.trim() : ''))
    .filter(part => part.length > 0)
  return filtered.length > 0 ? filtered.join('\n') : undefined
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

function toOptionalInt64(value: number | string | bigint | null | undefined): number | undefined {
  if (value === null || value === undefined) return undefined
  if (typeof value === 'bigint') return Number(value)
  if (typeof value === 'number' && !Number.isNaN(value)) return Math.trunc(value)
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value)
    if (!Number.isNaN(parsed)) return Math.trunc(parsed)
  }
  return undefined
}

function toOptionalPositiveInt64(value: number | string | bigint | null | undefined): number | undefined {
  const parsed = toOptionalInt64(value)
  return parsed !== undefined && Number.isFinite(parsed) && parsed > 0 ? parsed : undefined
}

function coerceOptionalVolatility(value: unknown): RecordVolatility | undefined {
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim()
  return isValidVolatility(trimmed) ? trimmed : undefined
}

function toBoolean(value: unknown, fallback: boolean): boolean {
  if (typeof value === 'boolean') return value
  if (typeof value === 'number') return value !== 0
  if (typeof value === 'string') {
    const normalized = value.trim().toLowerCase()
    if (normalized === 'true') return true
    if (normalized === 'false') return false
  }
  return fallback
}

function normalizeOptionalString(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim()
  return trimmed ? trimmed : undefined
}

function isRecordType(value: unknown): value is RecordType {
  return value === 'command'
    || value === 'error'
    || value === 'discovery'
    || value === 'procedure'
    || value === 'warning'
}

function coerceOptionalString(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every(entry => typeof entry === 'string')
}
