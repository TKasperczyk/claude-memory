import { markDeprecatedCore } from './maintenance/operations.js'
import { asBoolean, isPlainObject } from './parsing.js'
import {
  systemClock,
  type Clock,
  type MemoryDeprecationStore,
  type MemoryStore
} from './ports.js'
import { sanitizeRecordUpdates, type SanitizeRecordUpdatesOptions } from './record-updates.js'
import {
  getRecordCreatedTimestamp,
  getRecordEvidenceTimestamp,
  isValidRecord,
  mergeRecords,
  normalizeRecord,
  resolveProject
} from './records.js'
import type { MemoryRecord, RecordType } from './types.js'

export type MemoryRecordResolution =
  | { status: 'resolved'; record: MemoryRecord; matchedBy: 'exact' | 'prefix' }
  | { status: 'not_found'; identifier: string }
  | { status: 'prefix_too_short'; identifier: string; minimumLength: number }
  | { status: 'ambiguous'; identifier: string; matchingIds: string[] }

export type MemoryRecordResolver = (identifier: string) => Promise<MemoryRecordResolution>

export type MemoryMutationErrorCode =
  | 'invalid_id'
  | 'not_found'
  | 'prefix_too_short'
  | 'ambiguous_prefix'
  | 'already_deprecated'
  | 'record_deprecated'
  | 'type_immutable'
  | 'invalid_fields'
  | 'no_updates'
  | 'validation_failed'
  | 'invalid_reason'
  | 'store_error'

export interface MemoryMutationFailure {
  ok: false
  code: MemoryMutationErrorCode
  message: string
  recordId?: string
  recordType?: RecordType
  rejectedFields?: string[]
  resolution?: Exclude<MemoryRecordResolution, { status: 'resolved' }>
  cause?: unknown
}

export interface ApplyMemoryUpdateInput {
  id: string
  fields: Record<string, unknown>
}

export interface ApplyMemoryUpdateDeps {
  store: Pick<MemoryStore, 'getById' | 'update' | 'patchMany'>
  resolveRecord?: MemoryRecordResolver
  clock?: Clock
  allowDeprecatedRecords?: boolean
  allowDeprecatedField?: boolean
  rejectTypeChange?: boolean
  rejectInvalidFields?: boolean
  deprecateReason?: string
  /** Optional project normalizer applied to every non-empty `project` and `context.project` value. */
  normalizeProject?: (raw: string) => string
  sanitizeOptions?: SanitizeRecordUpdatesOptions
  validateMergedRecord?: boolean
}

export type ApplyMemoryUpdateResult =
  | {
      ok: true
      id: string
      existing: MemoryRecord
      record: MemoryRecord | null
      updates: Partial<MemoryRecord>
      updatedFields: string[]
      deprecatedApplied: boolean
    }
  | MemoryMutationFailure

export interface DeprecateMemoryInput {
  id: string
  reason: string
}

export interface DeprecateMemoryDeps {
  store: MemoryDeprecationStore
  resolveRecord?: MemoryRecordResolver
  clock?: Clock
  minReasonLength?: number
  reasonPrefix?: string
  supersedingRecordId?: string
  allowAlreadyDeprecated?: boolean
  refetchRecord?: boolean
}

export type DeprecateMemoryResult =
  | {
      ok: true
      id: string
      reason: string
      existing: MemoryRecord
      record: MemoryRecord | null
    }
  | MemoryMutationFailure

export interface RestoreMemoryInput {
  id: string
}

export interface RestoreMemoryDeps {
  store: Pick<MemoryStore, 'getById' | 'patchMany'>
  resolveRecord?: MemoryRecordResolver
  restoreRecord?: (id: string) => Promise<boolean>
  refetchRecord?: boolean
}

export type RestoreMemoryResult =
  | {
      ok: true
      id: string
      existing: MemoryRecord
      record: MemoryRecord | null
    }
  | MemoryMutationFailure

async function resolveTargetRecord(
  rawId: string,
  store: Pick<MemoryStore, 'getById'>,
  resolveRecord?: MemoryRecordResolver
): Promise<{ ok: true; record: MemoryRecord } | MemoryMutationFailure> {
  const id = typeof rawId === 'string' ? rawId.trim() : ''
  if (!id) {
    return {
      ok: false,
      code: 'invalid_id',
      message: 'Record id must be a non-empty string.'
    }
  }

  if (resolveRecord) {
    const resolution = await resolveRecord(id)
    if (resolution.status === 'resolved') {
      return { ok: true, record: resolution.record }
    }
    if (resolution.status === 'prefix_too_short') {
      return {
        ok: false,
        code: 'prefix_too_short',
        message: `Memory ID prefix "${resolution.identifier}" is too short. Use at least ${resolution.minimumLength} characters from the injected id field, or use the full ID.`,
        resolution
      }
    }
    if (resolution.status === 'ambiguous') {
      return {
        ok: false,
        code: 'ambiguous_prefix',
        message: `Memory ID prefix "${resolution.identifier}" matches multiple records (${resolution.matchingIds.join(', ')}). Use a longer prefix or the full ID.`,
        resolution
      }
    }
    return {
      ok: false,
      code: 'not_found',
      message: `No memory matches ID or prefix "${resolution.identifier}". Check the injected id field or use search_memories to obtain the full ID.`,
      resolution
    }
  }

  const existing = await store.getById(id, { includeEmbedding: false })
  if (!existing) {
    return {
      ok: false,
      code: 'not_found',
      recordId: id,
      message: `Record not found: ${id}`
    }
  }
  return { ok: true, record: existing }
}

export async function applyMemoryUpdateCore(
  input: ApplyMemoryUpdateInput,
  deps: ApplyMemoryUpdateDeps
): Promise<ApplyMemoryUpdateResult> {
  const resolved = await resolveTargetRecord(input.id, deps.store, deps.resolveRecord)
  if (!resolved.ok) return resolved

  const existing = resolved.record
  const canonicalId = existing.id
  const clock = deps.clock ?? systemClock

  if (existing.deprecated && !deps.allowDeprecatedRecords) {
    return {
      ok: false,
      code: 'record_deprecated',
      recordId: canonicalId,
      recordType: existing.type,
      message: `Memory ${canonicalId} is deprecated; restore it or update an active record instead.`
    }
  }

  const rawFields: Record<string, unknown> = { ...input.fields }
  delete rawFields.id

  if (deps.rejectTypeChange && 'type' in rawFields) {
    if (rawFields.type !== existing.type) {
      return {
        ok: false,
        code: 'type_immutable',
        recordId: canonicalId,
        recordType: existing.type,
        message: 'Record type cannot be changed.'
      }
    }
    delete rawFields.type
  }

  let shouldDeprecate = false
  let shouldRestore = false
  if (deps.allowDeprecatedField && 'deprecated' in rawFields) {
    const parsedDeprecated = asBoolean(rawFields.deprecated)
    if (parsedDeprecated === true) {
      shouldDeprecate = true
      delete rawFields.deprecated
    } else if (parsedDeprecated === false) {
      shouldRestore = true
      delete rawFields.deprecated
    }
  }

  const effectiveNormalizeProject = deps.normalizeProject ?? deps.sanitizeOptions?.normalizeProject
  const { updates, rejectedFields } = sanitizeRecordUpdates(existing, rawFields, {
    ...deps.sanitizeOptions,
    ...(effectiveNormalizeProject ? { normalizeProject: effectiveNormalizeProject } : {}),
    allowDeprecated: false
  })
  if (shouldRestore) {
    updates.deprecated = false
  }

  const rejectInvalidFields = deps.rejectInvalidFields !== false
  if (rejectInvalidFields && rejectedFields.length > 0) {
    return {
      ok: false,
      code: 'invalid_fields',
      recordId: canonicalId,
      recordType: existing.type,
      rejectedFields,
      message: `Invalid field(s) for ${existing.type} record ${canonicalId}: ${rejectedFields.join(', ')}.`
    }
  }

  if (Object.keys(updates).length === 0 && !shouldDeprecate) {
    return {
      ok: false,
      code: 'no_updates',
      recordId: canonicalId,
      recordType: existing.type,
      ...(rejectedFields.length > 0 ? { rejectedFields } : {}),
      message: rejectedFields.length > 0
        ? `No valid updates parsed for ${existing.type} record from provided fields: ${rejectedFields.join(', ')}.`
        : 'No updates provided.'
    }
  }

  const touchesScopeOrProject =
    updates.scope === 'project'
    || 'project' in updates
    || ('context' in updates && isPlainObject(updates.context) && 'project' in updates.context)

  if (Object.keys(updates).length > 0 && (deps.validateMergedRecord !== false || touchesScopeOrProject)) {
    const candidate = normalizeRecord(mergeRecords(existing, updates), clock.now())
    const missingProjectForProjectScope =
      touchesScopeOrProject
      && candidate.scope === 'project'
      && !(resolveProject(candidate)?.trim())
    if (missingProjectForProjectScope || (deps.validateMergedRecord !== false && !isValidRecord(candidate))) {
      return {
        ok: false,
        code: 'validation_failed',
        recordId: canonicalId,
        recordType: existing.type,
        message: missingProjectForProjectScope
          ? `Project-scoped memory ${canonicalId} requires a non-empty project.`
          : `Updated fields fail record validation for ${canonicalId}.`
      }
    }
  }

  try {
    if (Object.keys(updates).length > 0) {
      // Manual edits advance revision time (`timestamp`) even on metadata-only changes
      // (such as severity or confidence) while preserving original creation and observation age
      // via the shared provenance helpers so curating an old memory never shifts its displayed age.
      const preservedCreatedAt = getRecordCreatedTimestamp(existing)
      const preservedObservedAt = getRecordEvidenceTimestamp(existing)
      const storeUpdates: Partial<MemoryRecord> = {
        ...updates,
        timestamp: clock.now(),
        ...(preservedCreatedAt !== undefined ? { createdAt: preservedCreatedAt } : {}),
        ...(preservedObservedAt !== undefined ? { observedAt: preservedObservedAt } : {})
      }
      const ok = await deps.store.update(canonicalId, storeUpdates)
      if (!ok) {
        return {
          ok: false,
          code: 'not_found',
          recordId: canonicalId,
          recordType: existing.type,
          message: `Record not found: ${canonicalId}`
        }
      }
    }

    if (shouldDeprecate) {
      const deprecated = await markDeprecatedCore(
        canonicalId,
        deps.store,
        { reason: deps.deprecateReason ?? 'manual:update' },
        clock
      )
      if (!deprecated) {
        return {
          ok: false,
          code: 'not_found',
          recordId: canonicalId,
          recordType: existing.type,
          message: `Record not found: ${canonicalId}`
        }
      }
    }
  } catch (error) {
    return {
      ok: false,
      code: 'store_error',
      recordId: canonicalId,
      recordType: existing.type,
      cause: error,
      message: error instanceof Error ? error.message : String(error)
    }
  }

  const updated = await deps.store.getById(canonicalId, { includeEmbedding: false })
  const updatedFields = [
    ...Object.keys(updates),
    ...(shouldDeprecate ? ['deprecated'] : [])
  ]

  return {
    ok: true,
    id: canonicalId,
    existing,
    record: updated,
    updates,
    updatedFields,
    deprecatedApplied: shouldDeprecate
  }
}

export async function deprecateMemoryCore(
  input: DeprecateMemoryInput,
  deps: DeprecateMemoryDeps
): Promise<DeprecateMemoryResult> {
  const reason = typeof input.reason === 'string' ? input.reason.trim() : ''
  const minReasonLength = deps.minReasonLength ?? 0
  if (minReasonLength > 0 && reason.length < minReasonLength) {
    return {
      ok: false,
      code: 'invalid_reason',
      message: `Deprecation reason must be at least ${minReasonLength} characters.`
    }
  }

  const resolved = await resolveTargetRecord(input.id, deps.store, deps.resolveRecord)
  if (!resolved.ok) return resolved

  const existing = resolved.record
  const canonicalId = existing.id
  const clock = deps.clock ?? systemClock

  if (existing.deprecated && !deps.allowAlreadyDeprecated) {
    return {
      ok: false,
      code: 'already_deprecated',
      recordId: canonicalId,
      recordType: existing.type,
      message: `Memory ${canonicalId} is already deprecated.`
    }
  }

  const storedReason = deps.reasonPrefix ? `${deps.reasonPrefix}${reason}` : reason
  try {
    const ok = await markDeprecatedCore(
      canonicalId,
      deps.store,
      {
        ...(storedReason ? { reason: storedReason } : {}),
        ...(deps.supersedingRecordId ? { supersedingRecordId: deps.supersedingRecordId } : {})
      },
      clock
    )
    if (!ok) {
      return {
        ok: false,
        code: 'not_found',
        recordId: canonicalId,
        recordType: existing.type,
        message: `Record not found: ${canonicalId}`
      }
    }
  } catch (error) {
    return {
      ok: false,
      code: 'store_error',
      recordId: canonicalId,
      recordType: existing.type,
      cause: error,
      message: error instanceof Error ? error.message : String(error)
    }
  }

  const updated = deps.refetchRecord === false
    ? null
    : await deps.store.getById(canonicalId, { includeEmbedding: false })

  return {
    ok: true,
    id: canonicalId,
    reason,
    existing,
    record: updated
  }
}

export async function restoreMemoryCore(
  input: RestoreMemoryInput,
  deps: RestoreMemoryDeps
): Promise<RestoreMemoryResult> {
  const resolved = await resolveTargetRecord(input.id, deps.store, deps.resolveRecord)
  if (!resolved.ok) return resolved

  const existing = resolved.record
  const canonicalId = existing.id

  try {
    const ok = deps.restoreRecord
      ? await deps.restoreRecord(canonicalId)
      : (await deps.store.patchMany([canonicalId], {
          deprecated: false,
          deprecatedAt: null,
          deprecatedReason: null,
          supersedingRecordId: null
        })) > 0
    if (!ok) {
      return {
        ok: false,
        code: 'not_found',
        recordId: canonicalId,
        recordType: existing.type,
        message: `Record not found: ${canonicalId}`
      }
    }
  } catch (error) {
    return {
      ok: false,
      code: 'store_error',
      recordId: canonicalId,
      recordType: existing.type,
      cause: error,
      message: error instanceof Error ? error.message : String(error)
    }
  }

  const updated = deps.refetchRecord === false
    ? null
    : await deps.store.getById(canonicalId, { includeEmbedding: false })

  return {
    ok: true,
    id: canonicalId,
    existing,
    record: updated
  }
}
