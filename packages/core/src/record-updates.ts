import { MAX_PROCEDURE_STEPS } from './context.js'
import {
  asBoolean,
  asConfidence,
  asNumber,
  asOutcome,
  asScope,
  asSeverity,
  asStringArray,
  asTrimmedString,
  asVolatility,
  isPlainObject
} from './parsing.js'
import { asHistoryPreview } from './record-schema.js'
import { resolveProject } from './records.js'
import type { DiscoveryRecord, MemoryRecord, RecordScope } from './types.js'

/** Checks a discovery replacement after its content fields have been sanitized. */
export function validateDiscoveryContentUpdate(target: MemoryRecord, updates: Partial<MemoryRecord>): string | undefined {
  if (target.type !== 'discovery') return
  const { what, evidence, confidence } = updates as Partial<DiscoveryRecord>
  const hasUpdatedEvidence = Boolean(evidence?.trim() && evidence.trim() !== target.evidence?.trim())
  if (what !== undefined && what.trim() !== target.what.trim() && (!hasUpdatedEvidence || confidence === undefined)) {
    return 'what:missing_updated_evidence_or_confidence'
  }
  if (confidence === 'verified' && target.confidence !== confidence && !hasUpdatedEvidence) {
    return 'confidence:missing_updated_evidence'
  }
}

export interface SanitizeRecordUpdatesOptions {
  allowDeprecated?: boolean
  teamRecord?: boolean
  allowContextStringForCommandIntent?: boolean
  /**
   * Optional project identifier normalizer applied to every non-empty `project`
   * and `context.project` value (including both filesystem paths and bare names).
   */
  normalizeProject?: (raw: string) => string
  /**
   * Optional filesystem path canonicalizer for absolute `context.cwd` paths, and
   * absolute `project` / `context.project` values when `normalizeProject` is not provided.
   */
  canonicalizePath?: (targetPath: string) => string
}

export interface SanitizeRecordUpdatesResult {
  updates: Partial<MemoryRecord>
  rejectedFields: string[]
}

const CONTEXT_ALLOWED_KEYS = {
  command: ['project', 'cwd', 'intent'],
  error: ['project', 'file', 'tool'],
  procedure: ['project']
} as const

export function isAbsolutePath(targetPath: string): boolean {
  return targetPath.startsWith('/') || /^[A-Za-z]:[\\/]/.test(targetPath)
}

function isSharedScope(scope: RecordScope): boolean {
  return scope === 'global' || scope === 'environment'
}

type ProjectNormalizerOptions = Pick<SanitizeRecordUpdatesOptions, 'normalizeProject' | 'canonicalizePath'>

function normalizeProjectValue(raw: string, options: ProjectNormalizerOptions): string {
  const trimmed = raw.trim()
  if (!trimmed) return ''
  if (options.normalizeProject) {
    return options.normalizeProject(trimmed).trim()
  }
  if (options.canonicalizePath && isAbsolutePath(trimmed)) {
    return options.canonicalizePath(trimmed).trim()
  }
  return trimmed
}

function sanitizeContextObject(
  candidate: unknown,
  allowedKeys: readonly string[],
  effectiveScope: RecordScope,
  options: ProjectNormalizerOptions
): Record<string, string> | null {
  if (!isPlainObject(candidate)) return null
  // Empty `{}` must never wipe an existing context or orphan a project record.
  if (Object.keys(candidate).length === 0) return null

  const result: Record<string, string> = {}
  let hasExplicitClearedKey = false
  for (const key of allowedKeys) {
    if (!(key in candidate)) continue
    const rawVal = candidate[key]
    if (rawVal === undefined) continue
    if (rawVal === null || (typeof rawVal === 'string' && rawVal.trim() === '')) {
      // Only global/environment records may explicitly clear context.project.
      if (key === 'project' && !isSharedScope(effectiveScope)) {
        return null
      }
      result[key] = ''
      hasExplicitClearedKey = true
      continue
    }
    const parsed = asTrimmedString(rawVal)
    if (parsed !== undefined) {
      if (key === 'project') {
        const normalized = normalizeProjectValue(parsed, options)
        if (!normalized) {
          if (!isSharedScope(effectiveScope)) {
            return null
          }
          result[key] = ''
          hasExplicitClearedKey = true
        } else {
          result[key] = normalized
        }
      } else if (key === 'cwd' && isAbsolutePath(parsed) && options.canonicalizePath) {
        result[key] = options.canonicalizePath(parsed)
      } else {
        result[key] = parsed
      }
    }
  }
  return Object.keys(result).length > 0 || hasExplicitClearedKey ? result : null
}

export function sanitizeRecordUpdates(
  existing: MemoryRecord,
  rawFields: Record<string, unknown>,
  options: SanitizeRecordUpdatesOptions = {}
): SanitizeRecordUpdatesResult {
  const updates: Record<string, unknown> = {}
  const rejectedFields: string[] = []
  const effectiveScope: RecordScope = asScope(rawFields.scope) ?? existing.scope ?? 'project'

  for (const [key, rawValue] of Object.entries(rawFields)) {
    if (rawValue === undefined) continue

    if (key === 'clearProject') {
      const clearProject = asBoolean(rawValue)
      if (clearProject === true) {
        if (isSharedScope(effectiveScope)) {
          updates.project = ''
        } else {
          rejectedFields.push(key)
        }
      } else if (clearProject === null) {
        rejectedFields.push(key)
      }
      continue
    }

    if (key === 'project') {
      if (rawValue === null || (typeof rawValue === 'string' && rawValue.trim() === '')) {
        if (isSharedScope(effectiveScope)) {
          updates.project = ''
        } else {
          rejectedFields.push(key)
        }
        continue
      }
      const parsed = asTrimmedString(rawValue)
      if (parsed) {
        const normalized = normalizeProjectValue(parsed, options)
        if (!normalized) {
          if (isSharedScope(effectiveScope)) {
            updates.project = ''
          } else {
            rejectedFields.push(key)
          }
        } else {
          updates.project = normalized
        }
      } else {
        rejectedFields.push(key)
      }
      continue
    }

    if (options.teamRecord) {
      if (key === 'historyPreview') {
        const preview = asHistoryPreview(rawValue)
        if (preview) updates.historyPreview = preview
        else rejectedFields.push(key)
        continue
      }
      const blank = rawValue === null || (typeof rawValue === 'string' && !rawValue.trim())
      if (blank && existing.type === 'error' && key === 'resolution') {
        rejectedFields.push(key)
        continue
      }
      if (key === 'sourceExcerpt'
        || (blank && ((existing.type === 'command' && key === 'resolution')
          || (existing.type === 'error' && key === 'cause')
          || (existing.type === 'procedure' && ['verification', 'prerequisites'].includes(key))))) {
        if (blank) updates[key] = undefined
        else if (typeof rawValue === 'string') updates[key] = rawValue
        else rejectedFields.push(key)
        continue
      }
    }

    if (typeof rawValue === 'string' && rawValue.trim() === '') continue

    if (key === 'scope') {
      const scope = asScope(rawValue)
      if (scope) {
        updates.scope = scope
      } else {
        rejectedFields.push(key)
      }
      continue
    }

    if (key === 'volatility') {
      const volatility = asVolatility(rawValue)
      if (volatility) {
        updates.volatility = volatility
      } else {
        rejectedFields.push(key)
      }
      continue
    }

    if (key === 'ttlDays') {
      const parsed = asNumber(rawValue)
      if (parsed !== null && parsed >= 1 && parsed <= 3650) {
        updates.ttlDays = Math.trunc(parsed)
      } else {
        rejectedFields.push(key)
      }
      continue
    }

    if (key === 'deprecated') {
      if (options.allowDeprecated) {
        const deprecated = asBoolean(rawValue)
        if (deprecated !== null) {
          updates.deprecated = deprecated
          continue
        }
      }
      rejectedFields.push(key)
      continue
    }

    switch (existing.type) {
      case 'command': {
        if (key === 'command' || key === 'resolution' || key === 'truncatedOutput') {
          const parsed = asTrimmedString(rawValue)
          if (parsed) updates[key] = parsed
          else rejectedFields.push(key)
          continue
        }
        if (key === 'exitCode') {
          const parsed = asNumber(rawValue)
          if (parsed !== null) updates.exitCode = Math.trunc(parsed)
          else rejectedFields.push(key)
          continue
        }
        if (key === 'outcome') {
          const parsed = asOutcome(rawValue)
          if (parsed) updates.outcome = parsed
          else rejectedFields.push(key)
          continue
        }
        if (key === 'context') {
          if (options.allowContextStringForCommandIntent && typeof rawValue === 'string') {
            const intent = asTrimmedString(rawValue)
            if (intent) {
              updates.context = { intent }
              continue
            }
          }
          const parsed = sanitizeContextObject(
            rawValue,
            CONTEXT_ALLOWED_KEYS.command,
            effectiveScope,
            options
          )
          if (parsed) updates.context = parsed
          else rejectedFields.push(key)
          continue
        }
        rejectedFields.push(key)
        continue
      }

      case 'error': {
        if (key === 'errorText' || key === 'errorType' || key === 'cause' || key === 'resolution') {
          const parsed = asTrimmedString(rawValue)
          if (parsed) updates[key] = parsed
          else rejectedFields.push(key)
          continue
        }
        if (key === 'context') {
          const parsed = sanitizeContextObject(
            rawValue,
            CONTEXT_ALLOWED_KEYS.error,
            effectiveScope,
            options
          )
          if (parsed) updates.context = parsed
          else rejectedFields.push(key)
          continue
        }
        rejectedFields.push(key)
        continue
      }

      case 'discovery': {
        if (key === 'what' || key === 'where' || key === 'evidence') {
          const parsed = asTrimmedString(rawValue)
          if (parsed) updates[key] = parsed
          else rejectedFields.push(key)
          continue
        }
        if (key === 'confidence') {
          const parsed = asConfidence(rawValue)
          if (parsed) updates.confidence = parsed
          else rejectedFields.push(key)
          continue
        }
        rejectedFields.push(key)
        continue
      }

      case 'procedure': {
        if (key === 'name' || key === 'verification') {
          const parsed = asTrimmedString(rawValue)
          if (parsed) updates[key] = parsed
          else rejectedFields.push(key)
          continue
        }
        if (key === 'steps') {
          const steps = asStringArray(rawValue, { trim: true, filterEmpty: true })
          if (options.teamRecord && steps.length > MAX_PROCEDURE_STEPS) {
            rejectedFields.push(`steps (maximum ${MAX_PROCEDURE_STEPS})`)
          } else if (steps.length > 0) updates.steps = steps
          else rejectedFields.push(key)
          continue
        }
        if (key === 'prerequisites') {
          if (Array.isArray(rawValue)) {
            const prerequisites = asStringArray(rawValue, { trim: true, filterEmpty: true })
            updates.prerequisites = options.teamRecord && prerequisites.length === 0 ? undefined : prerequisites
          } else {
            rejectedFields.push(key)
          }
          continue
        }
        if (key === 'context') {
          const parsed = sanitizeContextObject(
            rawValue,
            CONTEXT_ALLOWED_KEYS.procedure,
            effectiveScope,
            options
          )
          if (parsed) updates.context = parsed
          else rejectedFields.push(key)
          continue
        }
        rejectedFields.push(key)
        continue
      }

      case 'warning': {
        if (key === 'avoid' || key === 'useInstead' || key === 'reason') {
          const parsed = asTrimmedString(rawValue)
          if (parsed) updates[key] = parsed
          else rejectedFields.push(key)
          continue
        }
        if (key === 'severity') {
          const parsed = asSeverity(rawValue)
          if (parsed) updates.severity = parsed
          else rejectedFields.push(key)
          continue
        }
        rejectedFields.push(key)
        continue
      }
    }
  }

  if (options.teamRecord && isSharedScope(effectiveScope)) {
    const changedScopeWithoutProject = updates.scope !== undefined && updates.project === undefined
      && !(isPlainObject(updates.context) && 'project' in updates.context)
    if (asBoolean(rawFields.clearProject) === true || changedScopeWithoutProject) updates.project = ''
  }

  // Reject switching/setting scope:'project' when the resulting normalized project is empty,
  // preventing orphaned project-scoped records that can never match project retrieval.
  if (updates.scope === 'project') {
    const updatedTopProject = typeof updates.project === 'string' ? updates.project.trim() : undefined
    const updatedCtxProject =
      isPlainObject(updates.context) && typeof updates.context.project === 'string'
        ? updates.context.project.trim()
        : undefined
    const existingProjectRaw = resolveProject(existing)?.trim() ?? ''
    const existingProject = existingProjectRaw
      ? normalizeProjectValue(existingProjectRaw, options)
      : ''

    const resultingProject =
      updatedTopProject !== undefined
        ? updatedTopProject
        : updatedCtxProject !== undefined
          ? updatedCtxProject
          : existingProject

    if (!resultingProject) {
      delete updates.scope
      if (!rejectedFields.includes('scope')) {
        rejectedFields.push('scope')
      }
    } else if (
      updatedTopProject === undefined
      && updatedCtxProject === undefined
      && existingProject !== existingProjectRaw
    ) {
      updates.project = existingProject
    }
  }

  return {
    updates: updates as Partial<MemoryRecord>,
    rejectedFields
  }
}
