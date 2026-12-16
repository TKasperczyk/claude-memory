import { formatRecordSnippet } from './context.js'
import { completeWithTool } from './llm-helpers.js'
import { asConfidence, asOutcome, asSeverity, asTrimmedString, isPlainObject } from './parsing.js'
import {
  systemClock,
  type Clock,
  type CoreToolDefinition,
  type LlmTransport,
  type TokenUsageRecorder
} from './ports.js'
import { getRecordSearchableTextParts } from './record-fields.js'
import { asHistoryPreview, HISTORY_PREVIEW_SCHEMA } from './record-schema.js'
import { truncateText, withTimeout } from './shared.js'
import type { MemoryRecord, TokenUsage } from './types.js'

const TOOL_NAME = 'emit_reconciliation_decision'
const RECONCILE_MAX_TOKENS = 2500
const DEFAULT_TIMEOUT_MS = 15_000
const MAX_RECONCILE_FIELD_CHARS = 4000
const MAX_RECONCILE_SOURCE_EXCERPT_CHARS = 240
const MAX_RECONCILE_RECORD_CHARS = 12_000
/** Stricter similarity floor for project-scoped neighbors of an incoming record without a project. */
export const CROSS_SCOPE_RECONCILE_THRESHOLD = 0.80
const CATCH_ALL_OBSERVATION_SITE = 'catch-all'
const TRUNCATED_ALL_FIELDS = '*'

const EDIT_INSTRUCTION_PATTERNS: readonly RegExp[] = [
  /^(?:append|prepend|add|insert)\s+(?:to|onto|into)\s+(?:the\s+)?(?:existing|current|previous|original)\b/i,
  /^(?:keep|retain|preserve)\s+(?:the\s+)?(?:existing|current|previous|original|other|remaining)\s+(?:steps?|text|content|record|entries?|prerequisites?|details?|description|body|memory|what|resolution|advice)\b/i,
  /^(?:keep|retain|preserve)\s+steps?\s+\d/i,
  /^(?:update|replace|modify|edit)\s+(?:the\s+)?(?:existing|current|previous|original)\s+(?:text|content|record|steps?|entry|description|body|memory|what|resolution)\b/i,
  /^(?:same as (?:the\s+)?(?:existing|above|before|original)|unchanged)(?:\s*[:.,;-]|$)/i
]

const STANDALONE_ELLIPSIS_RE = /^[\s`"'(]*(\.\.\.|…)+[\s`"').\]]*$/
const TRAILING_ELLIPSIS_RE = /(?:\.\.\.|…)[`"')\].\s]*$/
const CLIPPED_TOKEN_ELLIPSIS_RE = /[A-Za-z0-9_/-]+(?:\.\.\.|…)(?=$|[\s`"',;)\]])/g
const MIN_TRAILING_ELLIPSIS_STEM_CHARS = 4
const MIN_STEPS_FOR_SHRINKAGE_GUARD = 4

export const RECONCILE_SYSTEM_PROMPT = `You reconcile a newly extracted memory record against existing similar memories in a technical knowledge base.

You will receive:
- INCOMING: a newly extracted memory candidate. Its observedIn field lists the projects the session worked in ("${CATCH_ALL_OBSERVATION_SITE}" when none).
- NEIGHBORS: existing active records that are semantically similar, numbered [0]..[N-1] with their IDs. Neighbors may come from project, environment, or global scope: same-scope semantic neighbors, and, for an INCOMING without a project, high-similarity project-scoped neighbors from any project.

Judge sameness and contradiction only. Scope changes (e.g. widening a repo-specific record that turns out to hold across projects) are handled by the system after your decision, so never choose an action just to change a record's scope.

Choose EXACTLY ONE action:
1. NOOP: An existing neighbor ALREADY captures the same technical fact/command/fix/warning accurately and completely. Do not insert a duplicate. Set targetIndex to that neighbor.
2. UPDATE: An existing neighbor covers the SAME topic/fact/command/error, and INCOMING adds useful refinements, concrete details, or clearer resolution without contradicting it. Set targetIndex to that neighbor and provide mergedUpdates (only fields valid for the neighbor's type) if needed. Every field you include in mergedUpdates REPLACES the entire stored field verbatim: output complete, self-contained values preserving every existing step, command, CLI flag, env var, and path (never emit edit instructions like "Append to the existing text: ..." and never abbreviate or clip text/steps with "..."). Omit any field you do not need to change.
3. SUPERSEDE: INCOMING contradicts a neighbor or makes it obsolete (e.g. architecture changed, setting default changed, new command replaced old one). Set targetIndex to the obsolete neighbor so it will be deprecated and replaced by INCOMING. Never use SUPERSEDE merely because INCOMING has a different scope or project than the neighbor.
4. ADD: INCOMING is genuinely distinct knowledge (different root cause, different subsystem, different command/constraint) that should coexist alongside all neighbors.

Rules:
- Prefer NOOP when INCOMING is just a paraphrase of an existing neighbor with no durable new information.
- Neighbors may have a different record type (e.g. discovery vs warning, error, or procedure). If INCOMING restates the same root cause, constraint, or fix already covered by a neighbor of ANY type with no durable new evidence, prefer NOOP (or UPDATE the existing neighbor with any missing concrete detail) rather than ADD.
- Prefer SUPERSEDE over ADD whenever keeping both records would confuse future sessions with conflicting facts - especially when INCOMING brings stronger verified evidence (or a later finding from the same session, marked sameSession: true) that refutes or corrects an earlier inferred hypothesis neighbor.
- Respect scope boundaries: a repo-specific exception should not supersede a cross-project environment or global fact that remains valid elsewhere.
- When INCOMING states the same fact as a neighbor from a different scope, choose NOOP (or UPDATE for genuinely new detail); the system decides whether the neighbor's scope should widen.
- Prefer UPDATE when enriching an existing record (keep neighbor's identity and usage history).
- Do NOT use UPDATE to broaden a conditional/task-specific rule into an unconditional standing override, or to bake an incidental parameter (model, speed/service tier, effort) from one invocation into an existing workflow as a permanent default.
- Output ONLY via the tool "${TOOL_NAME}" exactly once.`

export type WriteReconciliationAction = 'ADD' | 'NOOP' | 'UPDATE' | 'SUPERSEDE'

export interface NeighborCandidate {
  record: MemoryRecord
  similarity: number
}

export interface WriteReconciliationResult {
  action: WriteReconciliationAction
  targetRecord?: MemoryRecord
  targetSimilarity?: number
  mergedUpdates?: Partial<MemoryRecord>
  reason: string
  tokenUsage?: TokenUsage
  model: string
}

export function buildReconcileTool(maxNeighborIndex: number, includeHistoryPreview = false): CoreToolDefinition {
  return {
    name: TOOL_NAME,
    description: 'Decide whether to ADD, NOOP, UPDATE, or SUPERSEDE an incoming memory record against existing neighbors.',
    input_schema: {
      type: 'object',
      additionalProperties: false,
      required: ['action', 'reason'],
      properties: {
        action: {
          type: 'string',
          enum: ['ADD', 'NOOP', 'UPDATE', 'SUPERSEDE']
        },
        targetIndex: {
          type: 'integer',
          minimum: 0,
          maximum: Math.max(0, maxNeighborIndex),
          description: 'Required for NOOP, UPDATE, and SUPERSEDE: 0-based index of the matching neighbor.'
        },
        reason: {
          type: 'string',
          description: 'Short rationale for the reconciliation choice.'
        },
        ...(includeHistoryPreview ? {
          historyPreview: {
            ...HISTORY_PREVIEW_SCHEMA,
            description: `For UPDATE with mergedUpdates, provide a new preview of the complete merged record. Otherwise omit. ${HISTORY_PREVIEW_SCHEMA.description}`
          }
        } : {}),
        mergedUpdates: {
          type: 'object',
          description: 'Optional full-field replacements for UPDATE (only fields belonging to the target neighbor record type, e.g. what/evidence, resolution/cause, steps, prerequisites, avoid/useInstead/reason). Each provided field replaces the stored field verbatim - output complete values without edit instructions or "..." clipping, and omit unchanged fields.'
        }
      }
    }
  }
}

function recordFieldText(
  fields: Record<string, unknown>,
  truncatedFields: Set<string>,
  key: string,
  value: string | undefined,
  maxChars: number = MAX_RECONCILE_FIELD_CHARS
): void {
  if (!value) return
  if (value.length > maxChars) {
    fields[key] = truncateText(value, maxChars)
    truncatedFields.add(key)
  } else {
    fields[key] = value
  }
}

function recordListField(
  fields: Record<string, unknown>,
  truncatedFields: Set<string>,
  key: string,
  items: readonly string[] | undefined
): void {
  if (!Array.isArray(items) || items.length === 0) return
  let anyTruncated = false
  fields[key] = items.map(item => {
    if (item.length > MAX_RECONCILE_FIELD_CHARS) {
      anyTruncated = true
      return truncateText(item, MAX_RECONCILE_FIELD_CHARS)
    }
    return item
  })
  if (anyTruncated) truncatedFields.add(key)
}

function describeRecordForReconcileWithMeta(
  record: MemoryRecord,
  options?: { incomingSessionId?: string; observedIn?: string }
): { text: string; truncatedFields: Set<string> } {
  const snippet = formatRecordSnippet(record) ?? ''
  const truncatedFields = new Set<string>()
  const fields: Record<string, unknown> = {
    type: record.type,
    scope: record.scope ?? 'project',
    ...(record.project ? { project: record.project } : {}),
    ...(options?.observedIn ? { observedIn: options.observedIn } : {}),
    ...(record.volatility ? { volatility: record.volatility } : {}),
    ...(record.ttlDays ? { ttlDays: record.ttlDays } : {}),
    ...(options?.incomingSessionId && record.sourceSessionId === options.incomingSessionId
      ? { sameSession: true }
      : {}),
    ...(record.type === 'discovery' ? { confidence: record.confidence } : {}),
    ...(record.type === 'warning' ? { severity: record.severity } : {}),
    ...(record.type === 'command' ? { outcome: record.outcome } : {}),
    ...(record.type === 'error' ? { errorType: record.errorType } : {}),
    ...(record.sourceExcerpt ? { sourceExcerpt: truncateText(record.sourceExcerpt, MAX_RECONCILE_SOURCE_EXCERPT_CHARS) } : {})
  }
  switch (record.type) {
    case 'command':
      recordFieldText(fields, truncatedFields, 'command', record.command)
      if (record.context?.intent) fields.intent = truncateText(record.context.intent, 500)
      recordFieldText(fields, truncatedFields, 'resolution', record.resolution)
      break
    case 'error':
      recordFieldText(fields, truncatedFields, 'errorText', record.errorText)
      recordFieldText(fields, truncatedFields, 'cause', record.cause)
      recordFieldText(fields, truncatedFields, 'resolution', record.resolution)
      break
    case 'discovery':
      recordFieldText(fields, truncatedFields, 'what', record.what)
      recordFieldText(fields, truncatedFields, 'where', record.where)
      recordFieldText(fields, truncatedFields, 'evidence', record.evidence)
      break
    case 'procedure':
      recordFieldText(fields, truncatedFields, 'name', record.name)
      recordListField(fields, truncatedFields, 'steps', record.steps)
      recordListField(fields, truncatedFields, 'prerequisites', record.prerequisites)
      recordFieldText(fields, truncatedFields, 'verification', record.verification)
      break
    case 'warning':
      recordFieldText(fields, truncatedFields, 'avoid', record.avoid)
      recordFieldText(fields, truncatedFields, 'useInstead', record.useInstead)
      recordFieldText(fields, truncatedFields, 'reason', record.reason)
      break
  }
  const serialized = JSON.stringify(fields) || snippet
  if (serialized.length > MAX_RECONCILE_RECORD_CHARS) {
    truncatedFields.add(TRUNCATED_ALL_FIELDS)
    return { text: truncateText(serialized, MAX_RECONCILE_RECORD_CHARS), truncatedFields }
  }
  return { text: serialized, truncatedFields }
}

export function describeRecordForReconcile(
  record: MemoryRecord,
  options?: { incomingSessionId?: string; observedIn?: string }
): string {
  return describeRecordForReconcileWithMeta(record, options).text
}

function collectRecordTextValues(record: MemoryRecord | undefined): string[] {
  if (!record) return []
  return getRecordSearchableTextParts(record).filter((v): v is string => typeof v === 'string' && v.length > 0)
}

function isEditInstructionText(value: string): boolean {
  const trimmed = value.trim()
  return EDIT_INSTRUCTION_PATTERNS.some(pattern => pattern.test(trimmed))
}

function hasNewlyIntroducedEllipsisClipping(
  candidate: string,
  referenceTexts: readonly string[]
): boolean {
  const trimmed = candidate.trim()
  if (!trimmed.includes('...') && !trimmed.includes('…')) return false

  // A standalone ellipsis placeholder ("...", "[...]", "…") is never valid replacement content,
  // even when another field of the target/incoming record legitimately contains "...".
  if (STANDALONE_ELLIPSIS_RE.test(trimmed)) return true

  if (TRAILING_ELLIPSIS_RE.test(trimmed)) {
    const stemWithoutEllipsis = trimmed.replace(TRAILING_ELLIPSIS_RE, '').trim()
    const tail = trimmed.slice(Math.max(0, trimmed.length - 20))
    const hasMeaningfulStem = stemWithoutEllipsis.replace(/[^A-Za-z0-9_/-]/g, '').length >= MIN_TRAILING_ELLIPSIS_STEM_CHARS
    const tailAlreadyPresent = hasMeaningfulStem && referenceTexts.some(ref => ref.includes(tail))
    if (!tailAlreadyPresent) return true
  }

  for (const match of trimmed.matchAll(CLIPPED_TOKEN_ELLIPSIS_RE)) {
    const token = match[0]
    if (!referenceTexts.some(ref => ref.includes(token))) {
      return true
    }
  }
  return false
}

export interface SanitizeMergedUpdatesOptions {
  incoming?: MemoryRecord
  truncatedFields?: ReadonlySet<string>
}

interface SanitizeMergedUpdatesResult {
  updates?: Partial<MemoryRecord>
  corruptionReasons: string[]
}

function sanitizeMergedUpdatesDetailed(
  target: MemoryRecord,
  raw: unknown,
  options: SanitizeMergedUpdatesOptions = {}
): SanitizeMergedUpdatesResult {
  if (!isPlainObject(raw)) return { corruptionReasons: [] }
  const allowedByType: Record<MemoryRecord['type'], readonly string[]> = {
    command: ['command', 'outcome', 'resolution', 'truncatedOutput'],
    error: ['errorText', 'errorType', 'cause', 'resolution'],
    discovery: ['what', 'where', 'evidence', 'confidence'],
    procedure: ['name', 'steps', 'prerequisites', 'verification'],
    warning: ['avoid', 'useInstead', 'reason', 'severity']
  }
  const allowed = new Set(allowedByType[target.type])
  const referenceTexts = [
    ...collectRecordTextValues(target),
    ...collectRecordTextValues(options.incoming)
  ]
  const cleaned: Record<string, unknown> = {}
  const corruptionReasons: string[] = []
  const allFieldsTruncated = Boolean(options.truncatedFields?.has(TRUNCATED_ALL_FIELDS))

  for (const [key, val] of Object.entries(raw)) {
    if (!allowed.has(key)) continue
    if (key === 'outcome') {
      const parsed = asOutcome(val)
      if (parsed) cleaned.outcome = parsed
      continue
    }
    if (key === 'confidence') {
      const parsed = asConfidence(val)
      if (parsed) cleaned.confidence = parsed
      continue
    }
    if (key === 'severity') {
      const parsed = asSeverity(val)
      if (parsed) cleaned.severity = parsed
      continue
    }

    if (allFieldsTruncated || options.truncatedFields?.has(key)) {
      corruptionReasons.push(`${key}:target_truncated_in_prompt`)
      continue
    }

    if (key === 'steps' || key === 'prerequisites') {
      if (!Array.isArray(val)) continue
      const items: string[] = []
      let listCorrupted = false
      for (const item of val) {
        if (typeof item !== 'string' || item.trim().length === 0) {
          corruptionReasons.push(`${key}:invalid_list_element`)
          listCorrupted = true
          break
        }
        const trimmed = item.trim()
        if (isEditInstructionText(trimmed)) {
          corruptionReasons.push(`${key}:edit_instruction`)
          listCorrupted = true
          break
        }
        if (hasNewlyIntroducedEllipsisClipping(trimmed, referenceTexts)) {
          corruptionReasons.push(`${key}:clipped_ellipsis`)
          listCorrupted = true
          break
        }
        items.push(trimmed)
      }
      if (!listCorrupted && items.length > 0) {
        if (
          key === 'steps'
          && target.type === 'procedure'
          && Array.isArray(target.steps)
          && target.steps.length >= MIN_STEPS_FOR_SHRINKAGE_GUARD
          && items.length <= Math.floor(target.steps.length / 2)
        ) {
          corruptionReasons.push('steps:destructive_shrinkage')
          continue
        }
        cleaned[key] = items
      }
      continue
    }

    if (typeof val === 'string' && val.trim()) {
      const trimmed = val.trim()
      if (isEditInstructionText(trimmed)) {
        corruptionReasons.push(`${key}:edit_instruction`)
        continue
      }
      if (hasNewlyIntroducedEllipsisClipping(trimmed, referenceTexts)) {
        corruptionReasons.push(`${key}:clipped_ellipsis`)
        continue
      }
      cleaned[key] = trimmed
    }
  }

  // If any field triggered a content-preservation guard, reject the entire replacement payload
  // rather than applying a partial rewrite from a clipped or instruction-style LLM response.
  if (corruptionReasons.length > 0) {
    return { updates: undefined, corruptionReasons }
  }
  return {
    updates: Object.keys(cleaned).length > 0 ? (cleaned as Partial<MemoryRecord>) : undefined,
    corruptionReasons
  }
}

export function sanitizeMergedUpdates(
  target: MemoryRecord,
  raw: unknown,
  options?: SanitizeMergedUpdatesOptions
): Partial<MemoryRecord> | undefined {
  return sanitizeMergedUpdatesDetailed(target, raw, options).updates
}

export function selectReconcileTarget(
  neighbors: NeighborCandidate[],
  rawIndex: unknown
): NeighborCandidate | null {
  const hasValidIndex = typeof rawIndex === 'number'
    && Number.isInteger(rawIndex)
    && rawIndex >= 0
    && rawIndex < neighbors.length
  if (!hasValidIndex && (rawIndex !== undefined || neighbors.length > 1)) {
    return null
  }
  return neighbors[hasValidIndex ? rawIndex : 0] ?? null
}

export interface ReconcileIncomingRecordDeps {
  llm: LlmTransport
  model: string
  clock?: Clock
  tokenUsage?: TokenUsageRecorder
  sessionId?: string
  runId?: string
  timeoutMs?: number
  /** Projects the session INCOMING came from worked in; empty for a catch-all session. */
  observedProjects?: string[]
}

export async function reconcileIncomingRecordCore(
  incoming: MemoryRecord,
  neighbors: NeighborCandidate[],
  deps: ReconcileIncomingRecordDeps
): Promise<WriteReconciliationResult | null> {
  const model = deps.model
  if (neighbors.length === 0) {
    return {
      action: 'ADD',
      reason: 'no_similar_neighbors',
      model
    }
  }

  const clock = deps.clock ?? systemClock
  const timeoutMs = deps.timeoutMs ?? DEFAULT_TIMEOUT_MS

  try {
    const wrapped = await withTimeout(async (signal) => {
      const incomingSessionId = incoming.sourceSessionId ?? deps.sessionId
      const neighborDescriptions = neighbors.map((n, idx) => {
        const meta = describeRecordForReconcileWithMeta(n.record, { incomingSessionId })
        return {
          recordId: n.record.id,
          truncatedFields: meta.truncatedFields,
          line: `[${idx}] (sim=${n.similarity.toFixed(3)}, id=${n.record.id.slice(0, 8)}, used=${n.record.usageCount ?? 0}) ${meta.text}`
        }
      })
      const neighborBlock = neighborDescriptions.map(d => d.line).join('\n')

      const incomingBlock = describeRecordForReconcile(incoming, {
        observedIn: deps.observedProjects?.join(', ') || CATCH_ALL_OBSERVATION_SITE
      })
      const userPrompt = `INCOMING:\n${incomingBlock}\n\nNEIGHBORS:\n${neighborBlock}`
      const includeHistoryPreview = Boolean(incoming.historyPreview || neighbors.some(n => n.record.historyPreview))
      const { toolInput, usage: tokenUsage } = await completeWithTool({
        llm: deps.llm,
        model,
        maxTokens: RECONCILE_MAX_TOKENS,
        systemPrompt: RECONCILE_SYSTEM_PROMPT,
        cacheTtl: '1h',
        userPrompt,
        tool: buildReconcileTool(neighbors.length - 1, includeHistoryPreview),
        signal,
        tokenUsage: {
          recorder: deps.tokenUsage,
          clock,
          source: 'reconcile',
          sessionId: deps.sessionId,
          runId: deps.runId
        }
      })

      if (!isPlainObject(toolInput)) return null
      const rawAction = toolInput.action
      if (rawAction !== 'ADD' && rawAction !== 'NOOP' && rawAction !== 'UPDATE' && rawAction !== 'SUPERSEDE') {
        return null
      }
      const action: WriteReconciliationAction = rawAction
      const reason = asTrimmedString(toolInput.reason) ?? action

      if (action === 'ADD') {
        return { action, reason, tokenUsage, model }
      }

      const target = selectReconcileTarget(neighbors, toolInput.targetIndex)
      if (!target) {
        return null
      }

      const targetMeta = neighborDescriptions.find(d => d.recordId === target.record.id)
      let mergedUpdates: Partial<MemoryRecord> | undefined
      if (action === 'UPDATE') {
        const sanitized = sanitizeMergedUpdatesDetailed(target.record, toolInput.mergedUpdates, {
          incoming,
          truncatedFields: targetMeta?.truncatedFields
        })
        if (sanitized.corruptionReasons.length > 0) {
          console.warn(
            `[claude-memory] Rejected write-reconcile UPDATE mergedUpdates for ${target.record.id.slice(0, 8)} (${sanitized.corruptionReasons.join(', ')}); falling back to ADD to preserve existing and incoming content`
          )
          return {
            action: 'ADD' as const,
            reason: `${reason} (fallback to ADD after rejected UPDATE: ${sanitized.corruptionReasons.join(', ')})`,
            tokenUsage,
            model
          }
        }
        mergedUpdates = sanitized.updates
        // Display copy alone must never turn a skipped write into a content update.
        const preview = includeHistoryPreview && asHistoryPreview(toolInput.historyPreview)
        if (mergedUpdates && preview) mergedUpdates.historyPreview = preview
      }

      return {
        action,
        targetRecord: target.record,
        targetSimilarity: target.similarity,
        ...(mergedUpdates ? { mergedUpdates } : {}),
        reason,
        tokenUsage,
        model
      }
    }, { timeoutMs })

    if (!wrapped.completed) return null
    return wrapped.value ?? null
  } catch (error) {
    console.error('[claude-memory] Write-time reconciliation failed; falling back to threshold dedup:', error)
    return null
  }
}
