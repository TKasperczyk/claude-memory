import type { CoreToolDefinition } from '../ports.js'
import type { MemoryRecord } from '../types.js'

export const CONFLICT_ADJUDICATION_MAX_TOKENS = 1200
export const CONFLICT_ADJUDICATION_TOOL_NAME = 'emit_conflict_verdict'
export const CURRENTNESS_MAX_TOKENS = 2500
export const CURRENTNESS_TOOL_NAME = 'emit_currentness_verdicts'
export const GLOBAL_PROMOTION_MAX_TOKENS = 800
export const WARNING_SYNTHESIS_MAX_TOKENS = 1500
export const WARNING_SYNTHESIS_TOOL_NAME = 'emit_warning'
export const CONSOLIDATION_VERIFICATION_MAX_TOKENS = 2500
export const CONSOLIDATION_VERIFICATION_TOOL_NAME = 'emit_consolidation_verification'

export const CONFLICT_ADJUDICATION_PROMPT = `You adjudicate conflicts between a newly extracted memory and an existing memory.

Compare the Existing Memory and the New Candidate. Decide what should happen:
- "deprecate_existing": the candidate should stay and the existing record should be deprecated.
- "deprecate_candidate": the existing record should stay and the candidate should be deprecated.
- "keep_both": both records should remain active.

Rules:
- Use only the provided records; do not invent context.
- Be conservative: choose "keep_both" when both could still be useful or current.
- Treat timestamps as a recency signal, not the only source of truth.
- If one record describes an older state and the other describes a later resolved/current state for the same topic, deprecate the older state.
- If the candidate timestamp is older than the existing timestamp, do not choose "deprecate_existing" unless the candidate clearly contains a more current correction despite its older timestamp.
- If the older record still contains useful details not covered by the newer record, choose "keep_both".
- When deprecating a record because the other record supersedes it, set supersedingRecordId to the record that should remain active.
- Provide a concise final reason that matches the verdict. Do not include deliberation or self-correction.
- Output ONLY via the tool call "${CONFLICT_ADJUDICATION_TOOL_NAME}" exactly once.`

export const CURRENTNESS_PROMPT = `Review a cluster of project discovery memories that may describe evolving current state, sprint queues, deferred work, test-count snapshots, or version progressions.

For each record, emit exactly one verdict:
- "current": this is the best/current record for the topic.
- "historical_useful": this is older or contextual, but still useful enough to keep active.
- "superseded": this no longer reflects the current state for this topic and should be deprecated.

Rules:
- Use only the provided records; do not invent project history.
- Be conservative: choose "historical_useful" when unsure.
- Timestamps are a recency signal, not the only source of truth.
- If one record describes an older state and another record in the cluster describes the later resolved/current state, mark the older state "superseded" and set supersedingRecordId to the current record.
- Do not mark records superseded merely because they are old; there must be a clear replacement/current-state record in the cluster.
- Output ONLY via the tool call "${CURRENTNESS_TOOL_NAME}" exactly once.`

export const GLOBAL_PROMOTION_PROMPT = `Evaluate if this memory record should be promoted to global scope.

Global scope means the knowledge is universally applicable across different projects.
Project scope means the knowledge is specific to a particular codebase or environment.

Criteria for GLOBAL:
- Uses standard tools/languages without project-specific configuration
- Error patterns or solutions that apply to any project using that tool
- Generic commands that work the same everywhere
- Universal best practices or conventions

Criteria for PROJECT (keep local):
- References project-specific paths, files, or configurations
- Depends on project-specific setup or environment
- Uses custom scripts or aliases unique to a project
- Contains project-specific domain knowledge

Return JSON:
{
  "shouldPromote": boolean,
  "confidence": "high" | "medium" | "low",
  "reason": "brief explanation"
}`

export const CONSOLIDATION_VERIFICATION_PROMPT = `Verify if a cluster of similar memory records should be consolidated, and if so, select the best representative.

First, determine if these records are TRUE DUPLICATES vs RELATED BUT DISTINCT.

MERGE if:
- Records describe the same fact, error, or procedure with minor wording differences
- Records are redundant — one subsumes the other completely
- Records describe the same system/API/environment with different levels of detail
- Multiple records store the same credential, token, URL, or identifier — even if each adds minor surrounding context (e.g., one has curl examples, another has a file path). Keep the most comprehensive record.
- Multiple records describe the same procedure or workflow with different levels of completeness

DO NOT MERGE if:
- Records describe DIFFERENT systems (e.g., Anthropic API vs Gemini API)
- Records describe DIFFERENT environments (e.g., local vs remote, dev vs prod)
- Records belong to DIFFERENT scopes or projects (never merge an environment/global record into a project record, or across different projects)
- Records cover genuinely different topics that happen to mention the same system
- Records describe different procedures that use the same tool (e.g., "how to query X" vs "how to configure X")

NOTE: "Complementary details" (e.g., one record has a token + curl example, another has the same token + project IDs) is NOT a reason to keep both. That is redundancy with minor variation. Merge and keep the most complete record.

You can merge a SUBSET of the cluster — you don't have to merge all or nothing.
Return one or more merge groups, where each group has a keptId (best representative) and mergedIds (redundant records to deprecate into it). Records not in any group are left as-is.

Examples:
- Cluster has 5 tokens + 1 procedure → merge the 5 tokens, leave the procedure alone
- Cluster has 2 duplicate pairs {A,B} and {C,D} + unique E → two merge groups
- All records are distinct → empty mergeGroups array

When selecting the best representative for each group:
- For cross-type clusters: procedure > warning > error > discovery > command
- Usage stats (usageCount, retrievalCount, successCount), and recency
- Prefer records that provide concrete steps or actionable fixes

CONTENT SYNTHESIS: When merged records contain unique details not in the keeper, provide synthesizedFields to combine them into the keeper. This preserves all useful information in one record.
- Only include content fields valid for the keeper's type (discoveries: what, where, evidence; procedures: name, steps [array of strings], prerequisites [array of strings], verification; warnings: avoid, useInstead, reason; errors: errorText, cause, resolution; commands: command, resolution). Never put rationale or notes into procedure context (context only holds project metadata); fold rationale and caveats into steps or verification.
- Preserve every concrete command, CLI flag, env var (e.g. FOO=1), file path, and non-obvious rationale from merged records — do not drop or paraphrase them away.
- Only use information explicitly present in the cluster records — do not invent details
- Keep the keeper's tone and structure, just incorporate missing details from the merged records
- Omit synthesizedFields entirely when the keeper already contains everything (true duplicates)

Return ONLY via the tool call "${CONSOLIDATION_VERIFICATION_TOOL_NAME}" exactly once.`

export const WARNING_SYNTHESIS_PROMPT = `Analyze these failure records and synthesize a warning if there's a clear anti-pattern.

You're looking at records that have failed multiple times. Determine if they represent:
1. A consistent anti-pattern that should be avoided
2. Random failures with no clear pattern
3. Context-dependent issues that aren't generalizable

If there IS a clear anti-pattern, provide:
- avoid: what specifically to avoid (be concrete, e.g., "npm run build" not "building")
- useInstead: the better alternative (if known from the records, or describe the fix)
- reason: why it fails (error message, behavior issue)
- severity: "caution" (minor inconvenience), "warning" (will fail), "critical" (data loss/security)

If there's no clear pattern (random failures, context-dependent), or if the input is just a single active error whose existing resolution already states the fix without a broader pattern, return null for the warning.

Output ONLY via the tool call "${WARNING_SYNTHESIS_TOOL_NAME}" exactly once.`

export const WARNING_SYNTHESIS_TOOL: CoreToolDefinition = {
  name: WARNING_SYNTHESIS_TOOL_NAME,
  description: 'Emit a synthesized warning from failure patterns, or null if no clear pattern.',
  input_schema: {
    type: 'object',
    additionalProperties: false,
    required: ['warning'],
    properties: {
      warning: {
        oneOf: [
          { type: 'null' },
          {
            type: 'object',
            additionalProperties: false,
            required: ['avoid', 'useInstead', 'reason', 'severity'],
            properties: {
              avoid: { type: 'string' },
              useInstead: { type: 'string' },
              reason: { type: 'string' },
              severity: { type: 'string', enum: ['caution', 'warning', 'critical'] }
            }
          }
        ]
      }
    }
  }
}

export const CONSOLIDATION_VERIFICATION_TOOL: CoreToolDefinition = {
  name: CONSOLIDATION_VERIFICATION_TOOL_NAME,
  description: 'Verify consolidation and select representative records. Supports partial merges within a cluster.',
  input_schema: {
    type: 'object',
    additionalProperties: false,
    required: ['mergeGroups', 'reason'],
    properties: {
      mergeGroups: {
        type: 'array',
        description: 'Groups of records to merge. Each group merges redundant records into a keeper. Empty array = no merges.',
        items: {
          type: 'object',
          additionalProperties: false,
          required: ['keptId', 'mergedIds', 'reason'],
          properties: {
            keptId: {
              type: 'string',
              description: 'ID of the best representative record to keep.'
            },
            mergedIds: {
              type: 'array',
              items: { type: 'string' },
              description: 'IDs of redundant records to deprecate into the keeper.'
            },
            reason: {
              type: 'string',
              description: 'Why these specific records should be merged.'
            },
            synthesizedFields: {
              type: 'object',
              description: 'Optional: updated content fields for the keeper, combining unique details from merged records. Only include valid content fields for the keeper type (use string[] for steps/prerequisites). Omit if keeper already has everything.',
              additionalProperties: {
                oneOf: [
                  { type: 'string' },
                  { type: 'array', items: { type: 'string' } }
                ]
              }
            }
          }
        }
      },
      reason: {
        type: 'string',
        description: 'Overall explanation of the merge decision for the cluster.'
      }
    }
  }
}

export const CONFLICT_ADJUDICATION_TOOL: CoreToolDefinition = {
  name: CONFLICT_ADJUDICATION_TOOL_NAME,
  description: 'Emit verdict for memory conflict resolution',
  input_schema: {
    type: 'object',
    additionalProperties: false,
    required: ['verdict', 'reason'],
    properties: {
      verdict: { type: 'string', enum: ['deprecate_existing', 'deprecate_candidate', 'keep_both'] },
      reason: { type: 'string' },
      supersedingRecordId: {
        type: 'string',
        description: 'Optional ID of the record that should remain active and supersede the deprecated record.'
      }
    }
  }
}

export const CURRENTNESS_TOOL: CoreToolDefinition = {
  name: CURRENTNESS_TOOL_NAME,
  description: 'Emit currentness verdicts for a cluster of evolving discovery records.',
  input_schema: {
    type: 'object',
    additionalProperties: false,
    required: ['records', 'reason'],
    properties: {
      records: {
        type: 'array',
        items: {
          type: 'object',
          additionalProperties: false,
          required: ['id', 'verdict', 'reason'],
          properties: {
            id: { type: 'string' },
            verdict: { type: 'string', enum: ['current', 'historical_useful', 'superseded'] },
            reason: { type: 'string' },
            supersedingRecordId: {
              type: 'string',
              description: 'Required when verdict is superseded: ID of the current/replacement record in this cluster.'
            }
          }
        }
      },
      reason: {
        type: 'string',
        description: 'Overall explanation of the cluster currentness decision.'
      }
    }
  }
}

export function buildGeneralizationInput(record: MemoryRecord): Record<string, unknown> {
  const base = {
    type: record.type,
    scope: record.scope,
    project: record.project
  }

  switch (record.type) {
    case 'command':
      return {
        ...base,
        command: record.command,
        exitCode: record.exitCode,
        outcome: record.outcome,
        resolution: record.resolution,
        truncatedOutput: record.truncatedOutput,
        context: record.context
      }
    case 'error':
      return {
        ...base,
        errorText: record.errorText,
        errorType: record.errorType,
        cause: record.cause,
        resolution: record.resolution,
        context: record.context
      }
    case 'discovery':
      return {
        ...base,
        what: record.what,
        where: record.where,
        evidence: record.evidence,
        confidence: record.confidence
      }
    case 'procedure':
      return {
        ...base,
        name: record.name,
        steps: record.steps,
        prerequisites: record.prerequisites,
        verification: record.verification,
        context: record.context
      }
    case 'warning':
      return {
        ...base,
        avoid: record.avoid,
        useInstead: record.useInstead,
        reason: record.reason,
        severity: record.severity,
        sourceRecordIds: record.sourceRecordIds
      }
  }
}

export function extractResponseText(
  content: Array<{ type: string; text?: string }>
): string {
  return content
    .filter(block => block.type === 'text')
    .map(block => block.text ?? '')
    .join('\n')
    .trim()
}

export function coerceBoolean(value: unknown): boolean {
  if (typeof value === 'boolean') return value
  if (typeof value === 'number') return value !== 0
  if (typeof value === 'string') {
    const normalized = value.trim().toLowerCase()
    if (normalized === 'true') return true
    if (normalized === 'false') return false
  }
  return false
}

export function extractJsonObject(rawText: string): unknown {
  let searchFrom = 0
  while (searchFrom < rawText.length) {
    const start = rawText.indexOf('{', searchFrom)
    if (start === -1) return null

    let depth = 0
    let inString = false
    let escaped = false
    for (let i = start; i < rawText.length; i += 1) {
      const char = rawText[i]
      if (inString) {
        if (escaped) {
          escaped = false
        } else if (char === '\\') {
          escaped = true
        } else if (char === '"') {
          inString = false
        }
        continue
      }

      if (char === '"') {
        inString = true
        continue
      }
      if (char === '{') depth += 1
      if (char === '}') depth -= 1
      if (depth === 0) {
        const candidate = rawText.slice(start, i + 1)
        try {
          return JSON.parse(candidate) as unknown
        } catch {
          break
        }
      }
    }

    searchFrom = start + 1
  }

  return null
}
