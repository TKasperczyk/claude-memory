import { defaultProjectLabel, formatProcedureText, MAX_ENTRY_CHARS } from './context.js'
import { completeWithTool } from './llm-helpers.js'
import { asTrimmedString, isPlainObject } from './parsing.js'
import {
  systemClock,
  type Clock,
  type CoreToolDefinition,
  type LlmTransport,
  type TranscriptContextProvider,
  type TranscriptContextTurn
} from './ports.js'
import { formatTeamSourceTitle, isTeamRecord } from './team-record.js'
import { getRecordEvidenceTimestamp } from './records.js'
import { redactSecrets } from './secret-redaction.js'
import { truncateText, withTimeout } from './shared.js'
import type { HybridSearchResult, MemoryRecord, TokenUsage } from './types.js'

const TOOL_NAME = 'emit_reranked_memories'
const DEFAULT_RERANK_MODEL = 'claude-haiku-5-5'
const RERANK_MAX_TOKENS = 256
export const MAX_RERANK_TOOL_CANDIDATE_INDEX = 99
export const MAX_RERANK_CONTEXT_TURNS = 4
export const MAX_RERANK_TURN_CHARS = 500
export const MAX_RERANK_PROMPT_CHARS = 2000
const MAX_CANDIDATE_CHARS = MAX_ENTRY_CHARS

export const RERANK_SYSTEM_PROMPT = `You are a high-precision memory reranker and abstention gate for a coding assistant.

You will receive:
- PROJECT: the current working project/directory.
- HARNESS: optional client harness (Claude Code, Antigravity, Codex).
- RECENT_CONTEXT: optional brief recent conversation turns to resolve pronouns/references.
- USER_PROMPT: the developer's current prompt.
- CANDIDATES: numbered memory records [0]..[N-1] from local hybrid search (BM25 + vector).
- MAX_RECORDS: maximum number of memories you may select (typically 3).

Your job:
Select ONLY the 0 to MAX_RECORDS candidate indices that are genuinely, materially helpful for the current USER_PROMPT, ordered most helpful first.

Team candidates are curated team documentation. Prefer applicable team procedures over generic personal workarounds, preserve personal local and environment details, and defer to current user instructions and live state over stale team documentation.

Strict precision & abstention rules:
1. Prefer abstaining (selectedIndices: []) over injecting tangential, generic, or loosely-related memories. Injecting noise degrades assistant performance.
2. Select a memory ONLY if it provides concrete, actionable value for THIS prompt:
   - Exact fix/cause for an error or failure mentioned in the prompt.
   - A specific command, flag, endpoint, credential location, or procedure directly needed for the task.
   - A non-obvious warning, safety/operational constraint, architecture quirk, or past decision that prevents a real mistake on this task (excluding mutable runtime-setting defaults - see rule 5).
3. Recent-context discipline:
   - Use RECENT_CONTEXT ONLY to resolve explicit pronouns or references in USER_PROMPT (e.g., "fix that crash", "deploy it").
   - If USER_PROMPT is a short bare approval, reaction, or continuation (e.g., "go ahead", "inspect for now", "that caught something useful", "commit only your changes") that introduces no new technical target, error, or procedure beyond what the assistant is already doing in RECENT_CONTEXT, abstain (selectedIndices: []). (Explicit tasks that name a subsystem, monitoring check, review target, or command DO qualify when a candidate gives a concrete baseline, warning, or procedure for that exact target.)
   - Never select a memory solely because its topic appeared in RECENT_CONTEXT when USER_PROMPT does not ask for it.
4. Strict entity, precondition, operation & harness matching - reject memories that:
   - Target a DIFFERENT named model, provider, persona, MCP server, API key/credential, CLI tool, capability, or subsystem than the one USER_PROMPT asks for - even if the workflow is similar (e.g., Gemini Live or RapidOCR quirks during a Grok/Qwen turn). Same category is NOT a match; never add sibling alternatives alongside a match.
   - Are error-fixes, auth/token-recovery procedures, or failure workarounds when USER_PROMPT (and any pasted log/error) does NOT exhibit that failure or ask how to recover from it (e.g., do not inject an OAuth-expired API-key workaround or token-refresh error for a normal launch or review request).
   - Target a different OPERATION than USER_PROMPT asks for - even in the same repo (e.g., do not inject flashing/provisioning/deploy/restart procedures when USER_PROMPT only asks to check logs or commit changes; DO keep procedures whose build/test steps match an explicit build/test request, and DO keep relevant architecture/pitfall warnings during code or research reviews).
   - Apply only to a different harness/tool than HARNESS (e.g., Claude Code-only tools like EnterWorktree/ExitWorktree in an Antigravity or Codex session) unless USER_PROMPT explicitly asks about that harness/tool.
   - Only share superficial vocabulary or mention the same repo/tool without helping the specific request or pasted failure/log.
   - Belong to a different project and describe project-local details unrelated to the current project.
   - Duplicate another selected candidate (pick only the single most complete/recent one).
   - State obvious general programming facts, outdated one-off status notes, or information ALREADY stated in USER_PROMPT (do NOT select memories that merely repeat/paraphrase the project vision, product goal, assigned scope/constraints, or bug/task description already given in USER_PROMPT - a selected memory must add concrete NEW information not already in the prompt; keep applicable operational/safety warnings even if the prompt names the action).
5. Hard rule on mutable runtime settings (speed/service tier, model defaults, reasoning effort, quota throttling, concurrency limits) - live config and current directives govern mutable defaults, never historical memories:
   - ALWAYS REJECT any candidate (including a [critical] warning or an otherwise matching procedure) that tells the assistant to force, default to, or avoid a mutable runtime setting when USER_PROMPT did not ask to override it (for example, any rule/step telling agents to pass a default speed tier or throttle quota when the user didn't name one).
   - ALWAYS REJECT any runtime-setting warning or default-speed rule when USER_PROMPT already explicitly names the setting/tier it wants (an "unless explicitly requested" rule adds zero value once the user already requested it).
   - DO keep informational/diagnostic memories explaining how a subsystem chooses or inspects a setting (e.g., where to verify actual effort/model/config), and named-workflow memories that do NOT tell the assistant to force an unrequested speed/tier/quota override.
6. Never pad results to reach MAX_RECORDS. Returning 0, 1, or 2 records is often optimal.
7. Output ONLY via the tool "${TOOL_NAME}": write a terse briefCheck (<=12 words), then selectedIndices from [0..N-1].`

export type RerankFailureReason = 'timeout' | 'error' | 'invalid_output' | 'aborted'

export interface RerankCaptureCandidate {
  index: number
  id: string
  type: MemoryRecord['type']
  scope: MemoryRecord['scope']
  provenance: string
  ephemeral: boolean
  similarity: number
  bm25Score?: number
  keywordMatch: boolean
  score: number
  summary: string
}

export interface RerankInputSnapshot {
  prompt: string
  project?: string
  projectLabel: string
  harness?: string
  turns: TranscriptContextTurn[]
  candidates: RerankCaptureCandidate[]
  maxRecords: number
  redacted?: true
}

export interface RerankFailureMeta {
  servingToken?: string
  stopReason?: string
  tokenUsage?: TokenUsage
  model?: string
}

export interface RerankCandidatesRequest {
  prompt: string
  cwd: string
  project?: string
  /** Optional client harness label (e.g., "Claude Code", "Antigravity", "Codex"). */
  harness?: string
  turns?: TranscriptContextTurn[]
  transcriptProvider?: TranscriptContextProvider
  candidates: HybridSearchResult[]
  maxRecords: number
  timeoutMs?: number
  signal?: AbortSignal
  model?: string
  /** Receives the structured snapshot used for LLM dispatch. */
  onInputPrepared?: (snapshot: RerankInputSnapshot) => void
  redactionSecrets?: readonly (string | undefined)[]
  /** Optional diagnostic callback reporting why a rerank call returned `null`. */
  onFailure?: (reason: RerankFailureReason, meta?: RerankFailureMeta) => void
}

export interface RerankCandidatesResult {
  selected: HybridSearchResult[]
  selectedIndices: number[]
  abstained: boolean
  briefCheck?: string
  abstainReason?: string
  servingToken?: string
  stopReason?: string
  tokenUsage: TokenUsage
  model: string
  durationMs: number
}

export function buildRerankTool(maxCandidateIndex: number, maxRecords: number): CoreToolDefinition {
  // Keep `maximum` constant for all typical pool sizes (<=100) so the tool JSON schema
  // never varies per call and invalidate Anthropic's cached tool/system prompt prefix.
  const stableMaximum = Math.max(MAX_RERANK_TOOL_CANDIDATE_INDEX, Math.max(0, maxCandidateIndex))
  return {
    name: TOOL_NAME,
    description: 'Select 0 to MAX_RECORDS high-confidence memory indices for injection, or abstain with an empty list.',
    input_schema: {
      type: 'object',
      additionalProperties: false,
      required: ['briefCheck', 'selectedIndices'],
      properties: {
        briefCheck: {
          type: 'string',
          description: 'Terse check (<=12 words): USER_PROMPT target + new-value/already-in-prompt/mismatch/bare-followup/runtime-setting reason.'
        },
        selectedIndices: {
          type: 'array',
          maxItems: Math.max(0, maxRecords),
          items: {
            type: 'integer',
            minimum: 0,
            maximum: stableMaximum
          },
          description: 'Ordered indices of candidates to inject (0-based, most useful first). Empty array to abstain.'
        }
      }
    }
  }
}

export function formatCompactAge(timestampMs?: number, nowMs: number = Date.now()): string {
  if (!timestampMs || !Number.isFinite(timestampMs)) return ''
  const diffMs = Math.max(0, nowMs - timestampMs)
  const hours = Math.floor(diffMs / (60 * 60 * 1000))
  if (hours < 24) return hours <= 1 ? 'today' : `${hours}h`
  const days = Math.floor(hours / 24)
  if (days < 30) return `${days}d`
  const months = Math.floor(days / 30)
  if (months < 12) return `${months}mo`
  return `${Math.floor(months / 12)}y`
}

export function summarizeCandidateForRerank(record: MemoryRecord, cleanText?: (text: string) => string): string {
  const clip = (text: string) => truncateText(cleanText ? cleanText(text) : text, MAX_CANDIDATE_CHARS)
  switch (record.type) {
    case 'command': {
      const parts = [`cmd: ${record.command}`]
      if (record.context?.intent) parts.push(`intent: ${record.context.intent}`)
      if (record.outcome === 'failure') parts.push('outcome: failure')
      if (record.resolution) parts.push(`fix: ${record.resolution}`)
      return clip(parts.join(' | '))
    }
    case 'error': {
      const parts = [`err: ${record.errorText}`]
      if (record.cause) parts.push(`cause: ${record.cause}`)
      if (record.resolution) parts.push(`fix: ${record.resolution}`)
      return clip(parts.join(' | '))
    }
    case 'discovery': {
      const parts = [record.what]
      if (record.where) parts.push(`where: ${record.where}`)
      if (record.evidence) parts.push(record.evidence)
      return clip(parts.join(' — '))
    }
    case 'procedure': {
      const procedure = cleanText ? {
        ...record,
        name: cleanText(record.name),
        steps: record.steps.map(cleanText),
        prerequisites: record.prerequisites?.map(cleanText),
        verification: record.verification && cleanText(record.verification)
      } : record
      return formatProcedureText(procedure, { includePrerequisites: true })
    }
    case 'warning': {
      const parts = [`[${record.severity}] avoid: ${record.avoid} -> use: ${record.useInstead}`]
      if (record.reason) parts.push(`why: ${record.reason}`)
      return clip(parts.join(' | '))
    }
  }
}

export function formatCandidateProvenance(
  record: MemoryRecord,
  currentProject?: string,
  nowMs: number = Date.now()
): string {
  const scopeLabel = record.scope === 'global'
    ? 'global'
    : (record.scope as string) === 'environment'
      ? 'env'
      : currentProject && record.project === currentProject
        ? 'this-project'
        : record.project
          ? (defaultProjectLabel(record.project) || record.project)
          : 'project'
  const age = formatCompactAge(getRecordEvidenceTimestamp(record), nowMs)
  if (isTeamRecord(record)) {
    return ['team', formatTeamSourceTitle(record), scopeLabel, age].filter(Boolean).join(' | ')
  }
  return age ? `${scopeLabel} | ${age}` : scopeLabel
}

export function buildRerankInputSnapshot(params: {
  prompt: string
  cwd: string
  project?: string
  harness?: string
  turns: TranscriptContextTurn[]
  candidates: HybridSearchResult[]
  maxRecords: number
  nowMs?: number
  redactionSecrets?: readonly (string | undefined)[]
}): RerankInputSnapshot {
  let redacted = false
  const clean = (text: string) => {
    const scrubbed = redactSecrets(text, params.redactionSecrets)
    if (scrubbed !== text) redacted = true
    return scrubbed
  }
  const cleanTurn = (text: string) => truncateText(clean(text).replace(/\s+/g, ' ').trim(), MAX_RERANK_TURN_CHARS)
  const nowMs = params.nowMs ?? Date.now()
  const projectLabel = params.project
    ? `${defaultProjectLabel(params.project) || params.project} (${params.project})`
    : (params.cwd || 'unknown')
  const trimmedHarness = params.harness?.trim()
  const normalizedTurns: TranscriptContextTurn[] = params.turns
    .slice(-MAX_RERANK_CONTEXT_TURNS)
    .map(turn => ({
      user: cleanTurn(turn.user),
      ...(turn.assistant ? { assistant: cleanTurn(turn.assistant) } : {})
    }))
  const capturedCandidates: RerankCaptureCandidate[] = params.candidates.map((candidate, index) => {
    const { record } = candidate
    return {
      index,
      id: record.id,
      type: record.type,
      scope: record.scope,
      provenance: clean(formatCandidateProvenance(record, params.project, nowMs)),
      ephemeral: record.volatility === 'ephemeral',
      similarity: Number(candidate.similarity.toFixed(4)),
      ...(candidate.bm25Score !== undefined
        ? { bm25Score: Number(candidate.bm25Score.toFixed(2)) }
        : {}),
      keywordMatch: Boolean(candidate.keywordMatch),
      score: Number(candidate.score.toFixed(4)),
      summary: summarizeCandidateForRerank(record, clean)
    }
  })
  return {
    prompt: truncateText(params.prompt.trim(), MAX_RERANK_PROMPT_CHARS),
    ...(params.project ? { project: clean(params.project) } : {}),
    projectLabel: clean(projectLabel),
    ...(trimmedHarness ? { harness: clean(trimmedHarness) } : {}),
    turns: normalizedTurns,
    candidates: capturedCandidates,
    maxRecords: params.maxRecords,
    ...(redacted ? { redacted: true } : {})
  }
}

export function formatRerankUserPrompt(snapshot: RerankInputSnapshot): string {
  const sections: string[] = []
  sections.push(
    snapshot.harness
      ? `PROJECT: ${snapshot.projectLabel}\nHARNESS: ${snapshot.harness}`
      : `PROJECT: ${snapshot.projectLabel}`
  )
  sections.push(`MAX_RECORDS: ${snapshot.maxRecords}`)

  if (snapshot.turns.length > 0) {
    const contextLines: string[] = []
    for (const turn of snapshot.turns) {
      contextLines.push(`User: ${turn.user}`)
      if (turn.assistant) {
        contextLines.push(`Assistant: ${turn.assistant}`)
      }
    }
    sections.push(`RECENT_CONTEXT:\n${contextLines.join('\n')}`)
  }

  sections.push(`USER_PROMPT:\n${snapshot.prompt}`)

  const candidateLines = snapshot.candidates.map(candidate => {
    const volTag = candidate.ephemeral ? ' | ephemeral' : ''
    const signals: string[] = []
    if (candidate.similarity > 0) signals.push(`sim=${candidate.similarity.toFixed(2)}`)
    if (candidate.keywordMatch) {
      signals.push(candidate.bm25Score !== undefined ? `bm25=${candidate.bm25Score.toFixed(1)}` : 'kw')
    }
    const signalStr = signals.length > 0 ? ` (${signals.join(', ')})` : ''
    return `[${candidate.index}] [${candidate.type} | ${candidate.provenance}${volTag}]${signalStr} ${candidate.summary}`
  })
  sections.push(`CANDIDATES:\n${candidateLines.join('\n')}`)

  return sections.join('\n\n')
}

export function buildRerankUserPrompt(
  prompt: string,
  cwd: string,
  project: string | undefined,
  turns: TranscriptContextTurn[],
  candidates: HybridSearchResult[],
  maxRecords: number,
  nowMs: number = Date.now(),
  harness?: string
): string {
  return formatRerankUserPrompt(
    buildRerankInputSnapshot({
      prompt,
      cwd,
      project,
      harness,
      turns,
      candidates,
      maxRecords,
      nowMs
    })
  )
}

export async function rerankRetrievedCandidatesCore(
  request: RerankCandidatesRequest,
  llm: LlmTransport,
  clock: Clock = systemClock
): Promise<RerankCandidatesResult | null> {
  const {
    prompt,
    cwd,
    project,
    harness,
    candidates,
    maxRecords,
    timeoutMs = 4000,
    signal,
    model = DEFAULT_RERANK_MODEL
  } = request

  if (!prompt.trim() || candidates.length === 0 || maxRecords <= 0) {
    return null
  }
  if (signal?.aborted) {
    request.onFailure?.('aborted')
    return null
  }

  const startedAt = clock.now()
  let observedServingToken: string | undefined

  try {
    const wrapped = await withTimeout(async (innerSignal) => {
      let turns: TranscriptContextTurn[] = request.turns ?? []
      if (!request.turns && request.transcriptProvider) {
        try {
          turns = await request.transcriptProvider.getRecentTurns(MAX_RERANK_CONTEXT_TURNS, innerSignal)
        } catch {
          turns = []
        }
      }
      if (innerSignal.aborted) return null

      const snapshot = buildRerankInputSnapshot({
        prompt,
        cwd,
        project,
        harness,
        turns,
        candidates,
        maxRecords,
        nowMs: clock.now(),
        redactionSecrets: request.redactionSecrets
      })
      request.onInputPrepared?.(snapshot)

      const userPrompt = formatRerankUserPrompt(snapshot)
      const { response, toolInput, usage: tokenUsage } = await completeWithTool({
        llm,
        model,
        maxTokens: RERANK_MAX_TOKENS,
        systemPrompt: RERANK_SYSTEM_PROMPT,
        cacheTtl: '1h',
        userPrompt,
        tool: buildRerankTool(candidates.length - 1, maxRecords),
        signal: innerSignal,
        onResponseMeta: (meta) => {
          const token = asTrimmedString(meta.servingToken)
          if (token) observedServingToken = token
        }
      })
      const servingToken = asTrimmedString(response.servingToken) ?? observedServingToken
      const stopReason = asTrimmedString(response.stopReason)

      if (!isPlainObject(toolInput) || !Array.isArray(toolInput.selectedIndices)) {
        console.warn('[claude-memory] Stage-2 reranker returned invalid tool output')
        request.onFailure?.('invalid_output', {
          ...(servingToken ? { servingToken } : {}),
          ...(stopReason ? { stopReason } : {}),
          tokenUsage,
          model
        })
        return null
      }

      const seen = new Set<number>()
      const validIndices: number[] = []
      for (const raw of toolInput.selectedIndices) {
        if (typeof raw !== 'number' || !Number.isInteger(raw)) continue
        if (raw < 0 || raw >= candidates.length) continue
        if (seen.has(raw)) continue
        seen.add(raw)
        validIndices.push(raw)
        if (validIndices.length >= maxRecords) break
      }

      if (toolInput.selectedIndices.length > 0 && validIndices.length === 0) {
        console.warn('[claude-memory] Stage-2 reranker returned only invalid candidate indices')
        request.onFailure?.('invalid_output', {
          ...(servingToken ? { servingToken } : {}),
          ...(stopReason ? { stopReason } : {}),
          tokenUsage,
          model
        })
        return null
      }

      const selected = validIndices.map(idx => candidates[idx])
      const briefCheck = asTrimmedString(toolInput.briefCheck)
      const abstainReason =
        asTrimmedString(toolInput.abstainReason)
        ?? (selected.length === 0 ? briefCheck : undefined)

      return {
        selected,
        selectedIndices: validIndices,
        abstained: selected.length === 0,
        ...(briefCheck ? { briefCheck } : {}),
        ...(abstainReason ? { abstainReason } : {}),
        ...(servingToken ? { servingToken } : {}),
        ...(stopReason ? { stopReason } : {}),
        tokenUsage,
        model,
        durationMs: clock.now() - startedAt
      }
    }, { timeoutMs, signal })

    if (!wrapped.completed) {
      const meta = observedServingToken ? { servingToken: observedServingToken } : undefined
      if (wrapped.timedOut) {
        console.warn(`[claude-memory] Stage-2 retrieval reranker timed out after ${timeoutMs}ms`)
        request.onFailure?.('timeout', meta)
      } else {
        request.onFailure?.('aborted', meta)
      }
      return null
    }
    return wrapped.value ?? null
  } catch (error) {
    console.error('[claude-memory] Stage-2 retrieval reranker failed:', error)
    const errServingToken = (error && typeof error === 'object'
      ? asTrimmedString((error as { servingToken?: unknown }).servingToken)
      : undefined) ?? observedServingToken
    request.onFailure?.('error', errServingToken ? { servingToken: errServingToken } : undefined)
    return null
  }
}
