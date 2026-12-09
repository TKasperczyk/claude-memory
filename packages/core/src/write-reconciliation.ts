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
import { truncateText, withTimeout } from './shared.js'
import type { MemoryRecord, TokenUsage } from './types.js'

const TOOL_NAME = 'emit_reconciliation_decision'
const RECONCILE_MAX_TOKENS = 600
const DEFAULT_TIMEOUT_MS = 15_000
/** Stricter similarity floor for project-scoped neighbors of an incoming record without a project. */
export const CROSS_SCOPE_RECONCILE_THRESHOLD = 0.80
const CATCH_ALL_OBSERVATION_SITE = 'catch-all'

export const RECONCILE_SYSTEM_PROMPT = `You reconcile a newly extracted memory record against existing similar memories in a technical knowledge base.

You will receive:
- INCOMING: a newly extracted memory candidate. Its observedIn field lists the projects the session worked in ("${CATCH_ALL_OBSERVATION_SITE}" when none).
- NEIGHBORS: existing active records that are semantically similar, numbered [0]..[N-1] with their IDs. Neighbors may come from project, environment, or global scope: same-scope neighbors at cosine >= 0.70, and, for an INCOMING without a project, project-scoped neighbors from any project at cosine >= ${CROSS_SCOPE_RECONCILE_THRESHOLD.toFixed(2)}.

Judge sameness and contradiction only. Scope changes (e.g. widening a repo-specific record that turns out to hold across projects) are handled by the system after your decision, so never choose an action just to change a record's scope.

Choose EXACTLY ONE action:
1. NOOP: An existing neighbor ALREADY captures the same technical fact/command/fix/warning accurately and completely. Do not insert a duplicate. Set targetIndex to that neighbor.
2. UPDATE: An existing neighbor covers the SAME topic/fact/command/error, and INCOMING adds useful refinements, concrete details, or clearer resolution without contradicting it. Set targetIndex to that neighbor and provide concise merged text fields (only fields valid for the neighbor's type) if needed.
3. SUPERSEDE: INCOMING contradicts a neighbor or makes it obsolete (e.g. architecture changed, setting default changed, new command replaced old one). Set targetIndex to the obsolete neighbor so it will be deprecated and replaced by INCOMING. Never use SUPERSEDE merely because INCOMING has a different scope or project than the neighbor.
4. ADD: INCOMING is genuinely distinct knowledge (different root cause, different subsystem, different command/constraint) that should coexist alongside all neighbors.

Rules:
- Prefer NOOP when INCOMING is just a paraphrase of an existing neighbor with no durable new information.
- Neighbors may have a different record type (e.g. discovery vs warning, error, or procedure). If INCOMING restates the same root cause, constraint, or fix already covered by a neighbor of ANY type with no durable new evidence, prefer NOOP (or UPDATE the existing neighbor with any missing concrete detail) rather than ADD.
- Prefer SUPERSEDE over ADD whenever keeping both records would confuse future sessions with conflicting facts - especially when INCOMING brings stronger verified evidence (or a later finding from the same session, marked sameSession: true) that refutes or corrects an earlier inferred hypothesis neighbor.
- Respect scope boundaries: a repo-specific exception should not supersede a cross-project environment or global fact that remains valid elsewhere.
- When INCOMING states the same fact as a neighbor from a different scope, choose NOOP (or UPDATE for genuinely new detail); the system decides whether the neighbor's scope should widen.
- Prefer UPDATE when enriching an existing record (keep neighbor's identity and usage history).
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

export function buildReconcileTool(maxNeighborIndex: number): CoreToolDefinition {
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
        mergedUpdates: {
          type: 'object',
          description: 'Optional field updates for UPDATE (only fields belonging to the target neighbor record type, e.g. what/evidence, resolution/cause, steps, avoid/useInstead/reason).'
        }
      }
    }
  }
}

export function describeRecordForReconcile(
  record: MemoryRecord,
  options?: { incomingSessionId?: string; observedIn?: string }
): string {
  const snippet = formatRecordSnippet(record) ?? ''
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
    ...(record.sourceExcerpt ? { sourceExcerpt: truncateText(record.sourceExcerpt, 240) } : {})
  }
  switch (record.type) {
    case 'command':
      if (record.command) fields.command = truncateText(record.command, 800)
      if (record.context?.intent) fields.intent = truncateText(record.context.intent, 300)
      if (record.resolution) fields.resolution = truncateText(record.resolution, 800)
      break
    case 'error':
      if (record.errorText) fields.errorText = truncateText(record.errorText, 800)
      if (record.cause) fields.cause = truncateText(record.cause, 600)
      if (record.resolution) fields.resolution = truncateText(record.resolution, 800)
      break
    case 'discovery':
      if (record.what) fields.what = truncateText(record.what, 1600)
      if (record.where) fields.where = truncateText(record.where, 300)
      if (record.evidence) fields.evidence = truncateText(record.evidence, 600)
      break
    case 'procedure':
      if (record.name) fields.name = truncateText(record.name, 240)
      if (Array.isArray(record.steps)) fields.steps = record.steps.slice(0, 8).map(step => truncateText(step, 160))
      if (record.verification) fields.verification = truncateText(record.verification, 300)
      break
    case 'warning':
      if (record.avoid) fields.avoid = truncateText(record.avoid, 800)
      if (record.useInstead) fields.useInstead = truncateText(record.useInstead, 800)
      if (record.reason) fields.reason = truncateText(record.reason, 800)
      break
  }
  return truncateText(JSON.stringify(fields) || snippet, 3000)
}

export function sanitizeMergedUpdates(target: MemoryRecord, raw: unknown): Partial<MemoryRecord> | undefined {
  if (!isPlainObject(raw)) return undefined
  const allowedByType: Record<MemoryRecord['type'], readonly string[]> = {
    command: ['command', 'outcome', 'resolution', 'truncatedOutput'],
    error: ['errorText', 'errorType', 'cause', 'resolution'],
    discovery: ['what', 'where', 'evidence', 'confidence'],
    procedure: ['name', 'steps', 'prerequisites', 'verification'],
    warning: ['avoid', 'useInstead', 'reason', 'severity']
  }
  const allowed = new Set(allowedByType[target.type])
  const cleaned: Record<string, unknown> = {}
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
    if (key === 'steps' || key === 'prerequisites') {
      if (Array.isArray(val)) {
        const items = val
          .filter((item): item is string => typeof item === 'string' && item.trim().length > 0)
          .map(item => item.trim())
        if (items.length > 0) cleaned[key] = items
      }
      continue
    }
    if (typeof val === 'string' && val.trim()) {
      cleaned[key] = val.trim()
    }
  }
  return Object.keys(cleaned).length > 0 ? (cleaned as Partial<MemoryRecord>) : undefined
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
      const neighborBlock = neighbors.map((n, idx) =>
        `[${idx}] (sim=${n.similarity.toFixed(3)}, id=${n.record.id.slice(0, 8)}, used=${n.record.usageCount ?? 0}) ${describeRecordForReconcile(n.record, { incomingSessionId })}`
      ).join('\n')

      const incomingBlock = describeRecordForReconcile(incoming, {
        observedIn: deps.observedProjects?.join(', ') || CATCH_ALL_OBSERVATION_SITE
      })
      const userPrompt = `INCOMING:\n${incomingBlock}\n\nNEIGHBORS:\n${neighborBlock}`
      const { toolInput, usage: tokenUsage } = await completeWithTool({
        llm: deps.llm,
        model,
        maxTokens: RECONCILE_MAX_TOKENS,
        systemPrompt: RECONCILE_SYSTEM_PROMPT,
        cacheTtl: '1h',
        userPrompt,
        tool: buildReconcileTool(neighbors.length - 1),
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

      const mergedUpdates = action === 'UPDATE'
        ? sanitizeMergedUpdates(target.record, toolInput.mergedUpdates)
        : undefined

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
