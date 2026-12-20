import {
  MAX_ERROR_TOOL_RESULT_CHARS,
  MAX_TOOL_RESULT_CHARS,
  compactToolResultForExtraction,
  deriveUserPartsView,
  isPlainObject,
  normalizePortableProject,
  sha256Hex,
  stripStandaloneWrappersForView,
  type PortableProject,
  type TranscriptContextTurn
} from '@claude-memory/core'
import {
  extractGeminiHumanText,
  isInjectedMemoryBlock,
  stripInjectedAndMachineText,
  stripTrailingInjectedSuffix
} from './text-sanitize.js'
import { DEFAULT_WIRE_PATHS, type ParsedAnchor, type ParsedWireRequest, type WireProvider } from './wire-types.js'

export const COMPACTION_HEADER_NAMES = [
  'x-cc-compaction-request',
  'x-claude-code-compaction'
] as const

export const POST_COMPACTION_HEADER_NAMES = [
  'x-claude-code-context-compacted'
] as const

export const ALL_COMPACTION_HEADER_NAMES = [
  ...COMPACTION_HEADER_NAMES,
  ...POST_COMPACTION_HEADER_NAMES
] as const

export const SUBAGENT_HEADER_NAMES = [
  'x-claude-code-agent-id',
  'x-claude-code-parent-agent-id',
  'x-claude-code-agent-type'
] as const

export const SHELL_TOOL_NAME_RE =
  /^(?:bash|shell|shell_command|run_command|exec(?:ute)?(?:_command)?|terminal)$/i

export const COMPACT_MAX_TEXT_CHARS = 32 * 1024
const COMPACT_MAX_TOOL_INPUT_CHARS = 16 * 1024
const COMPACT_MAX_SNAPSHOT_CHARS = 512 * 1024
const BASE64_DATA_URI_RE = /data:[^;\s,"']+;base64,[A-Za-z0-9+/=]{64,}/g
const GEMINI_NONZERO_EXIT_RE = /(?:^|\n)[ \t]*Command exited with code -?0*[1-9]\d*\./i
const GEMINI_ZERO_EXIT_HEADER_RE = /^\s*(?:Command exited with code 0\.|Tool is running as a background task\b)/i
const GEMINI_OUTPUT_BODY_MARKER_RE = /(?:^|\n)[ \t]*(?:Command output|Log output|Output):[ \t]*(?:\n|$)/i
const BINARY_FIELD_NAMES = new Set(['data', 'file_data', 'base64', 'image_url'])

export interface AnchorTarget {
  kind: 'prompt' | 'tool'
  target: Record<string, unknown>
}

export type AnchorTargetIndex = Map<string, AnchorTarget>

export interface AnalyzedWireRequest extends ParsedWireRequest {
  anchorTargets?: AnchorTargetIndex
}

export interface WireAnalyzeParams {
  path: string
  headers: Record<string, string>
  body: Record<string, unknown>
  sessionId?: string | null
}

export interface WireProviderAdapter {
  readonly provider: WireProvider
  analyze(params: WireAnalyzeParams): AnalyzedWireRequest
  stageAnchor(
    parsedBody: Record<string, unknown>,
    anchor: ParsedAnchor,
    injectedText: string,
    anchorTargets?: AnchorTargetIndex
  ): (() => void) | undefined
}

export interface AnchorCollector {
  readonly anchorsInRequest: ParsedAnchor[]
  readonly anchorTargets: AnchorTargetIndex
  addPromptAnchor(cleanText: string, target: Record<string, unknown>): ParsedAnchor
  addToolAnchor(toolId: string, target: Record<string, unknown>): ParsedAnchor
}

export interface ResolveSessionIdOptions {
  /** Primary wire header candidate that, if defined, must be valid and match `secondaryCandidate`. */
  strictHeaderCandidate?: string
  /** Secondary wire candidate that must not contradict `strictHeaderCandidate` when both exist. */
  secondaryCandidate?: string | null
  /** Priority-ordered fallback wire candidates where the first valid ID wins. */
  fallbackCandidates?: unknown[]
  /** Explicit caller-provided sessionId parameter (`params.sessionId`). */
  paramSessionId?: string | null
}

export interface CompactObserveSnapshot {
  provider: WireProvider
  path: string
  sessionId: string
  cwd?: string
  portableProject: PortableProject
  isDeltaMode: boolean
  /** Epoch of a prepared compaction, used to correlate its acknowledgement. */
  compactionEpoch?: number
  /** When true, `/observe` drops this turn without appending events or updating the cursor. */
  skipObserve?: boolean
  /** Compact, sanitized provider payload with text and tool events. */
  requestBody: Record<string, unknown>
  approxChars: number
}

export interface ArrivalDeadlineResolution {
  deadlineMs: number | undefined
  remainingMs: number | undefined
  exhausted: boolean
}

export function makeAnchorLookupKey(anchorKey: string, occurrenceIdx: number): string {
  return `${anchorKey}#${occurrenceIdx}`
}

export function validSessionId(id: unknown): id is string {
  return (
    typeof id === 'string'
    && id.length > 0
    && id.length <= 200
    && !/[\s\u0000-\u001f\u007f]/u.test(id)
  )
}

export function resolveWireSessionId(options: ResolveSessionIdOptions): string | null {
  let wireSession: string | null = null

  if (options.strictHeaderCandidate !== undefined) {
    if (!validSessionId(options.strictHeaderCandidate)) {
      return null
    }
    if (
      options.secondaryCandidate !== undefined
      && options.secondaryCandidate !== null
      && options.strictHeaderCandidate !== options.secondaryCandidate
    ) {
      return null
    }
    wireSession = options.strictHeaderCandidate
  } else if (validSessionId(options.secondaryCandidate)) {
    wireSession = options.secondaryCandidate
  } else if (options.fallbackCandidates) {
    for (const candidate of options.fallbackCandidates) {
      if (validSessionId(candidate)) {
        wireSession = candidate
        break
      }
    }
  }

  let paramSession: string | null = null
  const rawParam = options.paramSessionId
  if (rawParam !== undefined && rawParam !== null && rawParam !== '') {
    if (!validSessionId(rawParam)) {
      return null
    }
    if (wireSession !== null && wireSession !== rawParam) {
      return null
    }
    paramSession = rawParam
  }

  return wireSession ?? paramSession
}

export function createAnchorCollector(scope = ''): AnchorCollector {
  const promptOccurrenceCounts = new Map<string, number>()
  const toolOccurrenceCounts = new Map<string, number>()
  const anchorsInRequest: ParsedAnchor[] = []
  const anchorTargets: AnchorTargetIndex = new Map()

  return {
    anchorsInRequest,
    anchorTargets,
    addPromptAnchor(cleanText: string, target: Record<string, unknown>): ParsedAnchor {
      const anchorKey = `prompt:${sha256Hex(scope ? `${scope}\0${cleanText}` : cleanText)}`
      const occurrenceIdx = promptOccurrenceCounts.get(anchorKey) ?? 0
      promptOccurrenceCounts.set(anchorKey, occurrenceIdx + 1)
      const anchor: ParsedAnchor = { anchorKey, occurrenceIdx }
      anchorsInRequest.push(anchor)
      anchorTargets.set(makeAnchorLookupKey(anchorKey, occurrenceIdx), {
        kind: 'prompt',
        target
      })
      return anchor
    },
    addToolAnchor(toolId: string, target: Record<string, unknown>): ParsedAnchor {
      const anchorKey = scope ? `tool:${scope}:${toolId}` : `tool:${toolId}`
      const occurrenceIdx = toolOccurrenceCounts.get(anchorKey) ?? 0
      toolOccurrenceCounts.set(anchorKey, occurrenceIdx + 1)
      const anchor: ParsedAnchor = { anchorKey, occurrenceIdx }
      anchorsInRequest.push(anchor)
      anchorTargets.set(makeAnchorLookupKey(anchorKey, occurrenceIdx), {
        kind: 'tool',
        target
      })
      return anchor
    }
  }
}

export function extractTextContent(
  content: unknown,
  allowedBlockTypes: ReadonlySet<string>
): { rawText: string; cleanText: string; cleanParts: string[] } {
  if (typeof content === 'string') {
    const cleanText = stripInjectedAndMachineText(content)
    return {
      rawText: content,
      cleanText,
      cleanParts: cleanText.length > 0 ? [cleanText] : []
    }
  }
  if (!Array.isArray(content)) {
    return { rawText: '', cleanText: '', cleanParts: [] }
  }
  const rawParts: string[] = []
  const cleanParts: string[] = []
  for (const block of content) {
    if (
      isPlainObject(block)
      && typeof block.type === 'string'
      && allowedBlockTypes.has(block.type)
      && typeof block.text === 'string'
    ) {
      rawParts.push(block.text)
      const cleaned = stripInjectedAndMachineText(block.text)
      if (cleaned.length > 0) {
        cleanParts.push(cleaned)
      }
    }
  }
  return {
    rawText: rawParts.join('\n'),
    cleanText: cleanParts.join('\n').trim(),
    cleanParts
  }
}

export function stageAppendTextToField(
  container: Record<string, unknown>,
  field: 'content' | 'output',
  injectedText: string,
  allowedBlockTypes: ReadonlySet<string>
): (() => void) | undefined {
  const value = container[field]
  if (typeof value === 'string') {
    if (value.includes(injectedText)) return
    return () => { container[field] = `${value}\n\n${injectedText}` }
  }

  if (Array.isArray(value)) {
    for (let i = value.length - 1; i >= 0; i -= 1) {
      const block = value[i]
      if (
        isPlainObject(block)
        && typeof block.type === 'string'
        && allowedBlockTypes.has(block.type)
        && typeof block.text === 'string'
      ) {
        const text = block.text
        if (text.includes(injectedText)) return
        return () => { block.text = `${text}\n\n${injectedText}` }
      }
    }
  }
}

export function stageAnchorFromTargetIndex(
  anchorTargets: AnchorTargetIndex,
  anchor: ParsedAnchor,
  injectedText: string,
  stagePrompt: (target: Record<string, unknown>, text: string) => (() => void) | undefined,
  stageTool: (target: Record<string, unknown>, text: string) => (() => void) | undefined
): (() => void) | undefined {
  const entry = anchorTargets.get(makeAnchorLookupKey(anchor.anchorKey, anchor.occurrenceIdx))
  if (!entry) return
  return entry.kind === 'prompt'
    ? stagePrompt(entry.target, injectedText)
    : stageTool(entry.target, injectedText)
}

export function makeNoopWireResult(
  provider: WireProvider,
  options: {
    sessionId?: string | null
    isCompactionRequest?: boolean
    skipObserve?: boolean
    isDeltaMode?: boolean
    previousResponseId?: string
    cwd?: string
    portableProject?: PortableProject
    anchorsInRequest?: ParsedAnchor[]
    anchorTargets?: AnchorTargetIndex
    itemCount?: number
    progressBytes?: number
  } = {}
): AnalyzedWireRequest {
  const cwd = options.cwd
  const portableProject = options.portableProject ?? normalizePortableProject(cwd)
  return {
    eligible: false,
    provider,
    kind: 'noop',
    isCompactionRequest: options.isCompactionRequest ?? false,
    ...(options.skipObserve ? { skipObserve: true } : {}),
    isDeltaMode: options.isDeltaMode ?? false,
    ...(options.previousResponseId ? { previousResponseId: options.previousResponseId } : {}),
    sessionId: options.sessionId ?? null,
    ...(cwd ? { cwd } : {}),
    portableProject,
    anchorsInRequest: options.anchorsInRequest ?? [],
    ...(options.anchorTargets ? { anchorTargets: options.anchorTargets } : {}),
    itemCount: options.itemCount ?? 0,
    progressBytes: options.progressBytes ?? 0
  }
}

export function normalizeHeaders(headers: Record<string, string> | undefined): Record<string, string> {
  const out: Record<string, string> = {}
  if (!headers) return out
  for (const [k, v] of Object.entries(headers)) {
    if (typeof v === 'string') {
      out[k.toLowerCase()] = v
    }
  }
  return out
}

export function isTruthyHeader(value: string | undefined): boolean {
  if (value === undefined) return false
  const normalized = value.trim().toLowerCase()
  return normalized.length > 0 && normalized !== '0' && normalized !== 'false'
}

export function normalizeWirePath(pathStr: string | undefined): string {
  return (pathStr ?? '').split('?')[0]!.replace(/\/+$/, '') || '/'
}

export function isShellToolName(name: unknown): boolean {
  return typeof name === 'string' && SHELL_TOOL_NAME_RE.test(name.trim())
}

export function isAnthropicCompactionHeaders(normalizedHeaders: Record<string, string>): boolean {
  if (COMPACTION_HEADER_NAMES.some(name => isTruthyHeader(normalizedHeaders[name]))) {
    return true
  }
  return normalizedHeaders['x-claude-code-request-class']?.trim().toLowerCase() === 'compaction'
}

export function isAnthropicPostCompactionHeaders(normalizedHeaders: Record<string, string>): boolean {
  return POST_COMPACTION_HEADER_NAMES.some(name => isTruthyHeader(normalizedHeaders[name]))
}

export function parseCodexTurnMetadataHeader(rawMeta: string | undefined): {
  present: boolean
  valid: boolean
  meta: Record<string, unknown> | null
} {
  if (rawMeta === undefined) {
    return { present: false, valid: true, meta: null }
  }
  try {
    const parsed = JSON.parse(rawMeta) as unknown
    if (!isPlainObject(parsed)) {
      return { present: true, valid: false, meta: null }
    }
    return { present: true, valid: true, meta: parsed }
  } catch {
    return { present: true, valid: false, meta: null }
  }
}

export function detectCompactionFromWire(
  pathStr: string,
  headers: Record<string, string> | undefined
): boolean {
  if (normalizeWirePath(pathStr) === '/codex/responses/compact') return true

  const h = normalizeHeaders(headers)
  if (isAnthropicCompactionHeaders(h)) return true

  const codexMeta = parseCodexTurnMetadataHeader(h['x-codex-turn-metadata'])
  return codexMeta.valid && codexMeta.meta?.request_kind === 'compact'
}

export function detectPostCompactionFromWire(
  headers: Record<string, string> | undefined
): boolean {
  return isAnthropicPostCompactionHeaders(normalizeHeaders(headers))
}

const CODEX_JS_EXEC_COMPLETED_RE = /^\s*Script completed\b/i
const CODEX_JS_EXEC_FAILED_RE = /^\s*Script failed\b/i
const CODEX_OUTPUT_MARKER_RE = /(?:^|\n)Output:\s*(?:\n|$)/i
const CODEX_HEADER_ZERO_EXIT_RE =
  /(?:^|\n)\s*(?:Exit code:|Process exited with code|Command exited with code)\s*0(?:\s|$)/i
const CODEX_HEADER_NONZERO_EXIT_RE =
  /(?:^|\n)\s*(?:Exit code:|Process exited with code|Command exited with code)\s*-?[1-9]\d*(?:\s|$)/i
const MAX_CODEX_JSON_ENVELOPE_CHARS = 262_144
const MAX_CODEX_CONCAT_JSON_VALUES = 32
const MAX_CODEX_INNER_FAILURES = 4

function extractCodexRunnerOutputBody(text: string): string | null {
  const match = CODEX_OUTPUT_MARKER_RE.exec(text)
  if (!match) return null
  return text.slice(match.index + match[0].length)
}

function parseConcatenatedJsonValues(text: string): unknown[] | null {
  const values: unknown[] = []
  let pos = 0
  const len = text.length

  while (pos < len) {
    while (pos < len && /\s/.test(text[pos]!)) pos += 1
    if (pos >= len) break
    if (values.length >= MAX_CODEX_CONCAT_JSON_VALUES) return null

    const opener = text[pos]
    if (opener !== '{' && opener !== '[') return null

    let depth = 0
    let inString = false
    let escaped = false
    let end = -1
    for (let i = pos; i < len; i += 1) {
      const ch = text[i]!
      if (inString) {
        if (escaped) {
          escaped = false
        } else if (ch === '\\') {
          escaped = true
        } else if (ch === '"') {
          inString = false
        }
        continue
      }
      if (ch === '"') {
        inString = true
      } else if (ch === '{' || ch === '[') {
        depth += 1
      } else if (ch === '}' || ch === ']') {
        depth -= 1
        if (depth === 0) {
          end = i + 1
          break
        }
      }
    }
    if (end === -1) return null

    try {
      values.push(JSON.parse(text.slice(pos, end)) as unknown)
    } catch {
      return null
    }
    pos = end
  }

  return values.length > 0 ? values : null
}

function collectCodexFailedExecOutputs(value: unknown, out: string[], depth = 0): void {
  if (depth > 4) return
  if (Array.isArray(value)) {
    for (const item of value) collectCodexFailedExecOutputs(item, out, depth + 1)
    return
  }
  if (!isPlainObject(value)) return
  if (value.status === 'fulfilled' && value.value !== undefined) {
    collectCodexFailedExecOutputs(value.value, out, depth + 1)
    return
  }
  if (
    typeof value.chunk_id === 'string'
    && value.chunk_id.length > 0
    && typeof value.wall_time_seconds === 'number'
    && Number.isFinite(value.wall_time_seconds)
    && typeof value.exit_code === 'number'
    && Number.isFinite(value.exit_code)
    && value.exit_code !== 0
    && typeof value.output === 'string'
    && value.output.trim().length > 0
  ) {
    out.push(value.output)
  }
}

export function isCodexJsExecOutputText(outText: string): boolean {
  const trimmed = outText.trim()
  return CODEX_JS_EXEC_COMPLETED_RE.test(trimmed) || CODEX_JS_EXEC_FAILED_RE.test(trimmed)
}

export function isCodexErrorOutputText(outText: string): boolean {
  if (!outText) return false
  const trimmed = outText.trim()
  if (!trimmed) return false

  // Codex's JS `exec` wrapper reports `Script failed ...` when the script itself errored,
  // and `Script completed ...` when the outer invocation succeeded (nested stdout/logs must
  // not mark the entire tool invocation as an error for observation/extraction).
  if (CODEX_JS_EXEC_FAILED_RE.test(trimmed)) {
    return true
  }
  if (CODEX_JS_EXEC_COMPLETED_RE.test(trimmed)) {
    return false
  }

  // Whole-output JSON envelopes (e.g. exec_command returning `{"exit_code":127,...}`).
  if (
    trimmed.length <= MAX_CODEX_JSON_ENVELOPE_CHARS
    && trimmed.startsWith('{')
    && trimmed.endsWith('}')
  ) {
    try {
      const parsed = JSON.parse(trimmed) as unknown
      if (isPlainObject(parsed) && typeof parsed.exit_code === 'number' && Number.isFinite(parsed.exit_code)) {
        return parsed.exit_code !== 0
      }
    } catch {
      // Not a valid single JSON object; fall through to runner header inspection.
    }
  }

  // Inspect only the runner metadata header before `Output:` (capped to first 6 lines)
  // so arbitrary stdout lines mentioning "Exit code: 1" cannot cause false positives.
  const outputMarkerIdx = trimmed.search(CODEX_OUTPUT_MARKER_RE)
  const headerSlice = outputMarkerIdx >= 0
    ? trimmed.slice(0, outputMarkerIdx)
    : trimmed.split(/\r?\n/, 6).join('\n')

  if (CODEX_HEADER_ZERO_EXIT_RE.test(headerSlice)) {
    return false
  }
  return CODEX_HEADER_NONZERO_EXIT_RE.test(headerSlice)
}

export function codexOutputFailed(item: Record<string, unknown>, outText: string): boolean {
  if (item.is_error === true) return true
  return isCodexErrorOutputText(outText)
}

function collectCodexJsonBlockFailures(rawBlock: string, out: string[]): void {
  const block = stripTrailingInjectedSuffix(rawBlock).trim()
  if (!block || block.length > MAX_CODEX_JSON_ENVELOPE_CHARS) return
  if (block[0] !== '{' && block[0] !== '[') return
  const values = parseConcatenatedJsonValues(block)
  if (values) collectCodexFailedExecOutputs(values, out)
}

/**
 * Extract failure diagnostic text for Codex `ch=failure` lookup.
 * Covers direct shell failures, `Script failed` JS exec runs (stripping the runner header),
 * and trustworthy structured `exec_command` nonzero-exit envelopes inside `Script completed`
 * (per output block when array-formatted) without altering `codexOutputFailed` for observation.
 */
export function extractCodexShellFailureText(
  item: Record<string, unknown>,
  outText: string
): string | null {
  const cleaned = stripTrailingInjectedSuffix(outText)
  const trimmed = cleaned.trim()

  if (codexOutputFailed(item, cleaned)) {
    if (CODEX_JS_EXEC_FAILED_RE.test(trimmed)) {
      const body = extractCodexRunnerOutputBody(trimmed)?.trim()
      return body || cleaned
    }
    return cleaned
  }

  if (!CODEX_JS_EXEC_COMPLETED_RE.test(trimmed)) return null

  const failedOutputs: string[] = []
  if (Array.isArray(item.output)) {
    let seenOutputMarker = false
    for (const part of item.output) {
      if (
        !isPlainObject(part)
        || (part.type !== 'input_text' && part.type !== 'output_text' && part.type !== 'text')
        || typeof part.text !== 'string'
      ) {
        continue
      }
      if (!seenOutputMarker) {
        const tail = extractCodexRunnerOutputBody(part.text)
        if (tail === null) continue
        seenOutputMarker = true
        collectCodexJsonBlockFailures(tail, failedOutputs)
      } else {
        collectCodexJsonBlockFailures(part.text, failedOutputs)
      }
    }
  } else {
    const body = extractCodexRunnerOutputBody(trimmed)
    if (body !== null) collectCodexJsonBlockFailures(body, failedOutputs)
  }

  if (failedOutputs.length === 0) return null
  return failedOutputs.slice(-MAX_CODEX_INNER_FAILURES).join('\n')
}

/**
 * Compute an arrival-anchored retrieval deadline from `requestStartMs` and `retrievalBudgetMs`,
 * clamped safely against future clock skew (`Math.min(now + budget, requestStart + budget)`).
 * When remaining budget is `<= 0`, `exhausted` is `true` so callers skip fresh retrieval cleanly.
 */
export function resolveArrivalDeadlineMs(
  nowMs: number,
  requestStartMs?: number,
  retrievalBudgetMs?: number
): ArrivalDeadlineResolution {
  if (retrievalBudgetMs === undefined || !Number.isFinite(retrievalBudgetMs)) {
    return { deadlineMs: undefined, remainingMs: undefined, exhausted: false }
  }
  if (retrievalBudgetMs <= 0) {
    return { deadlineMs: nowMs, remainingMs: 0, exhausted: true }
  }

  const budget = Math.floor(retrievalBudgetMs)
  const localDeadline = nowMs + budget
  const deadlineMs =
    requestStartMs !== undefined && Number.isFinite(requestStartMs)
      ? Math.min(localDeadline, Math.floor(requestStartMs) + budget)
      : localDeadline
  const remainingMs = deadlineMs - nowMs

  return {
    deadlineMs,
    remainingMs,
    exhausted: remainingMs <= 0
  }
}

function estimateJsonValueBytes(value: unknown, depth: number): number {
  if (value === null || value === undefined) return 4
  const kind = typeof value
  if (kind === 'string') return (value as string).length + 2
  if (kind === 'number') return 8
  if (kind === 'boolean') return (value as boolean) ? 4 : 5
  if (depth <= 0) return 16

  if (Array.isArray(value)) {
    let total = 2
    for (let i = 0; i < value.length; i += 1) {
      if (i > 0) total += 1
      total += estimateJsonValueBytes(value[i], depth - 1)
    }
    return total
  }

  if (kind === 'object') {
    let total = 2
    let first = true
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (v === undefined) continue
      if (!first) total += 1
      first = false
      total += k.length + 3 + estimateJsonValueBytes(v, depth - 1)
    }
    return total
  }

  return 0
}

/**
 * Lightweight zero-allocation estimate of JSON serialized byte length for
 * conversation arrays (`messages` / `input`), avoiding `JSON.stringify` on hot paths.
 */
export function estimateProgressBytes(items: unknown[]): number {
  return estimateJsonValueBytes(items, 12)
}

export function extractLastTurns(
  items: unknown[],
  count: number,
  hooks: {
    isUser: (item: Record<string, unknown>) => boolean
    isAssistant: (item: Record<string, unknown>) => boolean
    extractCleanText: (item: Record<string, unknown>) => string
    extractUserParts?: (item: Record<string, unknown>) => string[]
  }
): TranscriptContextTurn[] {
  if (count <= 0 || items.length === 0) return []
  const turns: TranscriptContextTurn[] = []
  let current: TranscriptContextTurn | null = null

  for (const item of items) {
    if (!isPlainObject(item)) continue
    if (hooks.isUser(item)) {
      const cleanText = hooks.extractCleanText(item)
      if (cleanText.length > 0) {
        if (current) {
          turns.push(current)
          current = null
        }
        const parts = hooks.extractUserParts ? hooks.extractUserParts(item) : [cleanText]
        const { viewText, isPeerMessage } = deriveUserPartsView(parts)
        // Drop standalone peer-message turns and pure-wrapper turns (with their
        // following assistant replies) BEFORE applying the last-N slice so bursts
        // of peer traffic cannot evict the owner's recent context.
        if (!isPeerMessage && viewText.length > 0) {
          current = { user: viewText }
        }
      }
    } else if (hooks.isAssistant(item)) {
      const cleanText = hooks.extractCleanText(item)
      if (cleanText.length > 0 && current) {
        current.assistant = current.assistant ? `${current.assistant}\n${cleanText}` : cleanText
      }
    }
  }

  if (current) {
    turns.push(current)
  }

  return turns.slice(-count)
}

const ANTHROPIC_AGENT_MESSAGE_INTRO_RE =
  /^(?:Another Claude session sent a message(?: while you were working)?|A peer session sent a message while you were working):\s*/i
const ANTHROPIC_AGENT_MESSAGE_OPEN_RE = /^<agent-message\b[^>]*>\s*/i
const ANTHROPIC_AGENT_MESSAGE_CLOSE = '</agent-message>'
const ANTHROPIC_SUBAGENT_HANDBACK_MARKER = '[Subagent hand-back]'
const ANTHROPIC_AGENT_MESSAGE_TRAILER_RE =
  /^(?:That "other Claude session" is an agent working inside this same session\b[^\r\n]*(?:permission laundering\.|permission settings\.|user\.)|This is from another Claude session, not your user\. After completing your current task, decide whether\/how to respond(?:\s*\([^)\r\n]*\))?\.)$/i
const MAX_AGENT_MESSAGE_TRAILER_CHARS = 1000

/**
 * True iff a complete native Anthropic user text part is a Claude Code `[Subagent hand-back]`
 * envelope (with optional single-line stock trailer after `</agent-message>`).
 * Must be evaluated before snapshot clipping so truncated frames fail closed.
 */
export function isAnthropicSubagentHandbackPart(rawPart: string): boolean {
  const trimmed = rawPart.trim()
  const introMatch = ANTHROPIC_AGENT_MESSAGE_INTRO_RE.exec(trimmed)
  if (!introMatch) return false
  const afterIntro = trimmed.slice(introMatch[0].length)
  const openMatch = ANTHROPIC_AGENT_MESSAGE_OPEN_RE.exec(afterIntro)
  if (!openMatch) return false
  const bodyAndRest = afterIntro.slice(openMatch[0].length)
  if (!bodyAndRest.startsWith(ANTHROPIC_SUBAGENT_HANDBACK_MARKER)) return false
  const closeIdx = bodyAndRest.toLowerCase().lastIndexOf(ANTHROPIC_AGENT_MESSAGE_CLOSE)
  if (closeIdx === -1) return false
  const afterClose = bodyAndRest.slice(closeIdx + ANTHROPIC_AGENT_MESSAGE_CLOSE.length).trim()
  if (afterClose.length === 0) return true
  return (
    afterClose.length <= MAX_AGENT_MESSAGE_TRAILER_CHARS
    && !/[\r\n]/.test(afterClose)
    && ANTHROPIC_AGENT_MESSAGE_TRAILER_RE.test(afterClose)
  )
}

export function partitionAnthropicUserParts(parts: readonly string[]): {
  humanParts: string[]
  handbackParts: string[]
} {
  const humanParts: string[] = []
  const handbackParts: string[] = []
  for (const part of parts) {
    if (isAnthropicSubagentHandbackPart(part)) {
      handbackParts.push(part)
    } else {
      humanParts.push(part)
    }
  }
  return { humanParts, handbackParts }
}

function buildSnapshotUserViewFields(
  rawParts: readonly string[],
  clippedParts: readonly string[]
): Record<string, unknown> {
  if (rawParts.length === 0) return {}
  const derived = deriveUserPartsView(rawParts)
  if (derived.isPeerMessage) {
    return { snapshot_is_peer_message: true }
  }
  const postClipView = stripStandaloneWrappersForView(clippedParts.join('\n'))
  const expectedView = derived.viewText.length > COMPACT_MAX_TEXT_CHARS
    ? derived.viewText.slice(0, COMPACT_MAX_TEXT_CHARS)
    : derived.viewText
  if (expectedView !== postClipView) {
    return { snapshot_view_text: expectedView }
  }
  return {}
}

function buildAnthropicSnapshotUserViewFields(
  rawParts: readonly string[],
  clippedParts: readonly string[]
): Record<string, unknown> {
  if (rawParts.length === 0) return {}
  const humanRaw: string[] = []
  const handbackClipped: string[] = []
  for (let i = 0; i < rawParts.length; i += 1) {
    const raw = rawParts[i]!
    const clipped = clippedParts[i] ?? raw
    if (isAnthropicSubagentHandbackPart(raw)) {
      if (clipped) handbackClipped.push(clipped)
    } else {
      humanRaw.push(raw)
    }
  }
  if (handbackClipped.length === 0) {
    return buildSnapshotUserViewFields(rawParts, clippedParts)
  }
  const joinedHandback = handbackClipped.join('\n')
  const handbackText = joinedHandback.length > COMPACT_MAX_TEXT_CHARS
    ? joinedHandback.slice(0, COMPACT_MAX_TEXT_CHARS)
    : joinedHandback
  if (humanRaw.length === 0) {
    return {
      snapshot_view_text: '',
      snapshot_handback_text: handbackText
    }
  }
  const derived = deriveUserPartsView(humanRaw)
  if (derived.isPeerMessage) {
    return {
      snapshot_is_peer_message: true,
      snapshot_handback_text: handbackText
    }
  }
  const expectedView = derived.viewText.length > COMPACT_MAX_TEXT_CHARS
    ? derived.viewText.slice(0, COMPACT_MAX_TEXT_CHARS)
    : derived.viewText
  return {
    snapshot_view_text: expectedView,
    snapshot_handback_text: handbackText
  }
}

export function sanitizeCompactText(raw: string, maxChars: number): string {
  if (!raw) return ''
  const cleaned = stripInjectedAndMachineText(raw).replace(BASE64_DATA_URI_RE, '[base64-omitted]')
  return cleaned.length > maxChars ? cleaned.slice(0, maxChars).trim() : cleaned
}

function sanitizeCompactToolResultText(raw: string, isError: boolean): string {
  if (!raw) return ''
  const cleaned = stripInjectedAndMachineText(raw).replace(BASE64_DATA_URI_RE, '[base64-omitted]')
  return compactToolResultForExtraction(cleaned, { isError })
}

function sanitizeCompactValue(value: unknown, depth = 0): unknown {
  if (typeof value === 'string') {
    const stripped = value.replace(BASE64_DATA_URI_RE, '[base64-omitted]')
    return stripped.length > COMPACT_MAX_TOOL_INPUT_CHARS
      ? stripped.slice(0, COMPACT_MAX_TOOL_INPUT_CHARS)
      : stripped
  }
  if (value === null || typeof value !== 'object') return value
  if (depth >= 4) return '[truncated]'
  if (Array.isArray(value)) {
    return value.slice(0, 32).map(v => sanitizeCompactValue(v, depth + 1))
  }
  const out: Record<string, unknown> = {}
  let count = 0
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    count += 1
    if (count > 32) break
    if (BINARY_FIELD_NAMES.has(k) && typeof v === 'string' && v.length > 512) {
      out[k] = '[binary-omitted]'
      continue
    }
    out[k] = sanitizeCompactValue(v, depth + 1)
  }
  return out
}

function sanitizeCompactToolInput(input: unknown): unknown {
  const sanitized = sanitizeCompactValue(input)
  try {
    const serialized = JSON.stringify(sanitized)
    if (serialized && serialized.length > COMPACT_MAX_TOOL_INPUT_CHARS) {
      return serialized.slice(0, COMPACT_MAX_TOOL_INPUT_CHARS)
    }
  } catch {
    return {}
  }
  return sanitized
}

function compactAnthropicMessages(messages: unknown): Array<Record<string, unknown>> {
  if (!Array.isArray(messages)) return []
  const out: Array<Record<string, unknown>> = []
  for (const msg of messages) {
    if (!isPlainObject(msg) || (msg.role !== 'user' && msg.role !== 'assistant')) continue
    if (typeof msg.content === 'string') {
      const unclipped = stripInjectedAndMachineText(msg.content).replace(BASE64_DATA_URI_RE, '[base64-omitted]')
      const text = unclipped.length > COMPACT_MAX_TEXT_CHARS
        ? unclipped.slice(0, COMPACT_MAX_TEXT_CHARS).trim()
        : unclipped
      if (text) {
        const viewFields = msg.role === 'user' ? buildAnthropicSnapshotUserViewFields([unclipped], [text]) : {}
        out.push({ role: msg.role, content: text, ...viewFields })
      }
      continue
    }
    if (!Array.isArray(msg.content)) continue
    const blocks: Array<Record<string, unknown>> = []
    const rawUserParts: string[] = []
    const clippedUserParts: string[] = []
    for (const block of msg.content) {
      if (!isPlainObject(block) || typeof block.type !== 'string') continue
      if (block.type === 'text' && typeof block.text === 'string') {
        const unclipped = stripInjectedAndMachineText(block.text).replace(BASE64_DATA_URI_RE, '[base64-omitted]')
        const text = unclipped.length > COMPACT_MAX_TEXT_CHARS
          ? unclipped.slice(0, COMPACT_MAX_TEXT_CHARS).trim()
          : unclipped
        if (text) {
          blocks.push({ type: 'text', text })
          if (msg.role === 'user') {
            rawUserParts.push(unclipped)
            clippedUserParts.push(text)
          }
        }
      } else if (
        (block.type === 'tool_use' || block.type === 'server_tool_use')
        && typeof block.name === 'string'
      ) {
        blocks.push({
          type: block.type,
          ...(typeof block.id === 'string' ? { id: block.id } : {}),
          name: block.name,
          input: sanitizeCompactToolInput(block.input ?? {})
        })
      } else if (block.type === 'tool_result') {
        const isError = block.is_error === true
        const maxToolChars = isError ? MAX_ERROR_TOOL_RESULT_CHARS : MAX_TOOL_RESULT_CHARS
        let content: unknown = ''
        if (typeof block.content === 'string') {
          content = sanitizeCompactToolResultText(block.content, isError)
        } else if (Array.isArray(block.content)) {
          const cleanedParts: Array<{ type: 'text'; text: string }> = []
          let totalLen = 0
          for (const part of block.content) {
            if (isPlainObject(part) && part.type === 'text' && typeof part.text === 'string') {
              const cleaned = stripInjectedAndMachineText(part.text).replace(BASE64_DATA_URI_RE, '[base64-omitted]')
              if (cleaned) {
                cleanedParts.push({ type: 'text', text: cleaned })
                totalLen += cleaned.length
              }
            }
          }
          if (totalLen > maxToolChars && cleanedParts.length > 0) {
            const joined = cleanedParts.map(p => p.text).join('\n')
            content = [{ type: 'text', text: compactToolResultForExtraction(joined, { isError, maxChars: maxToolChars }) }]
          } else {
            content = cleanedParts
          }
        }
        blocks.push({
          type: 'tool_result',
          ...(typeof block.tool_use_id === 'string' ? { tool_use_id: block.tool_use_id } : {}),
          ...(isError ? { is_error: true } : {}),
          content
        })
      }
    }
    if (blocks.length > 0) {
      const viewFields = msg.role === 'user' ? buildAnthropicSnapshotUserViewFields(rawUserParts, clippedUserParts) : {}
      out.push({ role: msg.role, content: blocks, ...viewFields })
    }
  }
  return out
}

function compactCodexInput(input: unknown): Array<Record<string, unknown>> {
  if (!Array.isArray(input)) return []
  const out: Array<Record<string, unknown>> = []
  for (const item of input) {
    if (!isPlainObject(item)) continue
    const type = typeof item.type === 'string' ? item.type : undefined
    if (type === 'function_call' || type === 'custom_tool_call') {
      if (typeof item.name !== 'string') continue
      const entry: Record<string, unknown> = {
        type,
        ...(typeof item.call_id === 'string' ? { call_id: item.call_id } : {}),
        ...(typeof item.id === 'string' ? { id: item.id } : {}),
        name: item.name
      }
      if (item.arguments !== undefined) entry.arguments = sanitizeCompactToolInput(item.arguments)
      if (item.input !== undefined) entry.input = sanitizeCompactToolInput(item.input)
      out.push(entry)
      continue
    }
    if (type === 'function_call_output' || type === 'custom_tool_call_output') {
      // Derive error status and error-aware compaction from the COMPLETE raw output
      // BEFORE clipping so oversized JSON envelopes (with trailing exit_code) and
      // diagnostic tails are preserved intact while keeping the 256-char cursor prefix unchanged.
      let rawCleanParts: Array<{ type: string; text: string }> | null = null
      let fullCleanText = ''
      if (typeof item.output === 'string') {
        fullCleanText = stripInjectedAndMachineText(item.output).replace(BASE64_DATA_URI_RE, '[base64-omitted]')
      } else if (Array.isArray(item.output)) {
        rawCleanParts = []
        for (const p of item.output) {
          if (
            isPlainObject(p)
            && (p.type === 'input_text' || p.type === 'output_text' || p.type === 'text')
            && typeof p.text === 'string'
          ) {
            const cleaned = stripInjectedAndMachineText(p.text).replace(BASE64_DATA_URI_RE, '[base64-omitted]')
            if (cleaned) rawCleanParts.push({ type: p.type, text: cleaned })
          }
        }
        fullCleanText = rawCleanParts.map(p => p.text).join('\n')
      }

      const isError = codexOutputFailed(item, fullCleanText)
      const maxToolChars = isError ? MAX_ERROR_TOOL_RESULT_CHARS : MAX_TOOL_RESULT_CHARS
      let output: unknown = ''
      if (typeof item.output === 'string') {
        output = compactToolResultForExtraction(fullCleanText, { isError, maxChars: maxToolChars })
      } else if (rawCleanParts !== null) {
        if (fullCleanText.length > maxToolChars && rawCleanParts.length > 0) {
          output = [{
            type: rawCleanParts[0]!.type,
            text: compactToolResultForExtraction(fullCleanText, { isError, maxChars: maxToolChars })
          }]
        } else {
          output = rawCleanParts
        }
      }

      out.push({
        type,
        ...(typeof item.call_id === 'string' ? { call_id: item.call_id } : {}),
        ...(isError ? { is_error: true } : {}),
        snapshot_is_error: isError,
        output
      })
      continue
    }
    if (
      item.role === 'user'
      || item.role === 'assistant'
      || type === 'message'
      || type === 'agent_message'
    ) {
      if (typeof item.content === 'string') {
        const unclipped = stripInjectedAndMachineText(item.content).replace(BASE64_DATA_URI_RE, '[base64-omitted]')
        const text = unclipped.length > COMPACT_MAX_TEXT_CHARS
          ? unclipped.slice(0, COMPACT_MAX_TEXT_CHARS)
          : unclipped
        if (text) {
          const viewFields = item.role === 'user' ? buildSnapshotUserViewFields([unclipped], [text]) : {}
          out.push({
            ...(type ? { type } : {}),
            ...(typeof item.role === 'string' ? { role: item.role } : {}),
            content: text,
            ...viewFields
          })
        }
      } else if (Array.isArray(item.content)) {
        const parts: Array<{ type: string; text: string }> = []
        const rawUserParts: string[] = []
        const clippedUserParts: string[] = []
        for (const p of item.content) {
          if (
            isPlainObject(p)
            && (p.type === 'input_text' || p.type === 'output_text' || p.type === 'text')
            && typeof p.text === 'string'
          ) {
            const unclipped = stripInjectedAndMachineText(p.text).replace(BASE64_DATA_URI_RE, '[base64-omitted]')
            const text = unclipped.length > COMPACT_MAX_TEXT_CHARS
              ? unclipped.slice(0, COMPACT_MAX_TEXT_CHARS)
              : unclipped
            if (text) {
              parts.push({ type: p.type, text })
              if (item.role === 'user') {
                rawUserParts.push(unclipped)
                clippedUserParts.push(text)
              }
            }
          }
        }
        if (parts.length > 0) {
          const viewFields = item.role === 'user' ? buildSnapshotUserViewFields(rawUserParts, clippedUserParts) : {}
          out.push({
            ...(type ? { type } : {}),
            ...(typeof item.role === 'string' ? { role: item.role } : {}),
            content: parts,
            ...viewFields
          })
        }
      }
    }
  }
  return out
}

export function geminiParts(content: unknown): Record<string, unknown>[] {
  return isPlainObject(content) && Array.isArray(content.parts)
    ? content.parts.filter(isPlainObject)
    : []
}

export function isGeminiTextPart(part: Record<string, unknown>): part is Record<string, unknown> & { text: string } {
  return typeof part.text === 'string' && part.thought !== true
}

export interface GeminiFunction extends Record<string, unknown> {
  name: string
}

export function isGeminiFunction(value: unknown): value is GeminiFunction {
  return isPlainObject(value) && typeof value.name === 'string' && value.name.length > 0
}

export function geminiFunctionId(fn: GeminiFunction): string | undefined {
  return typeof fn.id === 'string' && fn.id.length > 0 ? fn.id : undefined
}

function geminiResponseFieldText(value: unknown): string {
  if (typeof value === 'string') return value
  if (Array.isArray(value) || isPlainObject(value)) {
    return JSON.stringify(sanitizeCompactToolInput(value))
  }
  return ''
}

export const GEMINI_MEMORY_CONTEXT_FIELD = '_claudeMemoryContext'

function omitGeminiMemoryContext(obj: Record<string, unknown>): Record<string, unknown> {
  const val = obj[GEMINI_MEMORY_CONTEXT_FIELD]
  if (typeof val !== 'string' || !isInjectedMemoryBlock(val)) return obj
  const { [GEMINI_MEMORY_CONTEXT_FIELD]: _omitted, ...rest } = obj
  return rest
}

function cleanGeminiResponse(rawResponse: Record<string, unknown>): Record<string, unknown> {
  const cleaned = omitGeminiMemoryContext(rawResponse)
  const next: Record<string, unknown> = cleaned === rawResponse ? { ...rawResponse } : cleaned
  if (typeof next.output === 'string') {
    next.output = stripTrailingInjectedSuffix(next.output)
  } else if (isPlainObject(next.output)) {
    next.output = omitGeminiMemoryContext(next.output)
  }
  if (typeof next.error === 'string') {
    next.error = stripTrailingInjectedSuffix(next.error)
  } else if (isPlainObject(next.error)) {
    next.error = omitGeminiMemoryContext(next.error)
  }
  return next
}

export function extractGeminiResponse(result: GeminiFunction): { outputText: string; isError: boolean } {
  const rawResponse = isPlainObject(result.response) ? result.response : null
  const response = rawResponse ? cleanGeminiResponse(rawResponse) : {}
  const output = geminiResponseFieldText(response.output)
  const error = response.error ?? result.error
  const errorText = geminiResponseFieldText(error)
  const exitCode = response.exitCode ?? response.exit_code
  const nonzeroExitCode = (code: unknown): boolean =>
    (typeof code === 'number' || (typeof code === 'string' && /^-?\d+$/.test(code))) && Number(code) !== 0
  const hasGeminiNonzeroExit = (text: string): boolean => {
    const trimmed = text.trim()
    if (!trimmed) return false
    // Antigravity runner headers (`Command exited with code 0.` or background-task notices)
    // mean the shell invocation itself did not fail, even if captured stdout/logs quote
    // an inner `Command exited with code 1.` line.
    if (GEMINI_ZERO_EXIT_HEADER_RE.test(trimmed)) return false
    const bodyIdx = trimmed.search(GEMINI_OUTPUT_BODY_MARKER_RE)
    if (bodyIdx > 0) {
      const headerSlice = trimmed.slice(0, bodyIdx)
      if (GEMINI_NONZERO_EXIT_RE.test(headerSlice)) return true
    } else if (bodyIdx === -1) {
      const headerSlice = trimmed.split(/\r?\n/, 4).join('\n')
      if (GEMINI_NONZERO_EXIT_RE.test(headerSlice)) return true
    }
    // Support trailing runner footer (`Output:\n...\nCommand exited with code 1.`)
    // without misclassifying `Output:\nCommand exited with code 1.\nCommand exited with code 0.`.
    const lastLine = trimmed.split(/\r?\n/).reverse().find(line => line.trim().length > 0) ?? ''
    if (GEMINI_ZERO_EXIT_HEADER_RE.test(lastLine)) return false
    return GEMINI_NONZERO_EXIT_RE.test(lastLine)
  }

  const isError = result.isError === true || result.is_error === true
    || response.isError === true || response.is_error === true
    || (error !== undefined && error !== null && error !== false && error !== '' && error !== 0)
    || nonzeroExitCode(exitCode)
    || hasGeminiNonzeroExit(output)
  const outputText = [output, errorText].filter(Boolean).join('\n')
    || (nonzeroExitCode(exitCode) ? `Command exited with code ${exitCode}.` : '')
    || (response.output === undefined ? geminiResponseFieldText(rawResponse ? response : result.response) : '')
  return { outputText, isError }
}

function compactGeminiContents(contents: unknown): Array<Record<string, unknown>> {
  if (!Array.isArray(contents)) return []
  return contents.map(content => {
    if (!isPlainObject(content) || (content.role !== 'user' && content.role !== 'model')) {
      return {}
    }
    const parts: Array<Record<string, unknown>> = []
    const rawUserParts: string[] = []
    const clippedUserParts: string[] = []
    for (const part of geminiParts(content)) {
      if (isGeminiFunction(part.functionCall)) {
        const { name, args } = part.functionCall
        const id = geminiFunctionId(part.functionCall)
        parts.push({ functionCall: { name, ...(id ? { id } : {}), args: sanitizeCompactToolInput(args) } })
      } else if (isGeminiFunction(part.functionResponse)) {
        const { name } = part.functionResponse
        const id = geminiFunctionId(part.functionResponse)
        const { outputText, isError } = extractGeminiResponse(part.functionResponse)
        parts.push({
          functionResponse: {
            name,
            ...(id ? { id } : {}),
            response: {
              output: sanitizeCompactToolResultText(outputText, isError),
              ...(isError ? { isError } : {})
            }
          }
        })
      } else if (isGeminiTextPart(part)) {
        const rawText = content.role === 'user' ? extractGeminiHumanText(part.text) : part.text
        const unclipped = rawText
          ? stripInjectedAndMachineText(rawText).replace(BASE64_DATA_URI_RE, '[base64-omitted]')
          : ''
        const text = unclipped.length > COMPACT_MAX_TEXT_CHARS
          ? unclipped.slice(0, COMPACT_MAX_TEXT_CHARS)
          : unclipped
        if (text) {
          parts.push({ text })
          if (content.role === 'user') {
            rawUserParts.push(unclipped)
            clippedUserParts.push(text)
          }
        }
      }
    }
    const viewFields = content.role === 'user' ? buildSnapshotUserViewFields(rawUserParts, clippedUserParts) : {}
    // Keep empty placeholders so the ingest cursor stays aligned with raw wire bodies.
    return { role: content.role, parts, ...viewFields }
  })
}

function retainNewestWithinBudget(
  items: Array<Record<string, unknown>>,
  maxChars: number
): { items: Array<Record<string, unknown>>; chars: number } {
  const retained: Array<Record<string, unknown>> = []
  let used = 2
  for (let i = items.length - 1; i >= 0; i -= 1) {
    const item = items[i]!
    const cost = estimateJsonValueBytes(item, 8) + (retained.length > 0 ? 1 : 0)
    if (used + cost <= maxChars) {
      retained.unshift(item)
      used += cost
    } else {
      break
    }
  }
  return { items: retained, chars: used }
}

/**
 * Extract a compact text-only snapshot from an analyzed wire request (stripping
 * base64, images, documents, thinking blocks, system prompts, and tool schemas)
 * so `server.ts` can cache it behind `X-Memory-Snapshot-Id` for `/v1/memory/observe`.
 */
export function extractCompactObserveSnapshot(
  wire: AnalyzedWireRequest,
  parsedBody?: Record<string, unknown> | null,
  pathOverride?: string
): CompactObserveSnapshot | null {
  if (!wire.sessionId) return null
  const body = parsedBody ?? null
  const resolvedPath = pathOverride ?? DEFAULT_WIRE_PATHS[wire.provider]

  let requestBody: Record<string, unknown>
  let approxChars = 0

  if (wire.provider === 'anthropic') {
    const compacted = compactAnthropicMessages(body?.messages)
    const bounded = retainNewestWithinBudget(compacted, COMPACT_MAX_SNAPSHOT_CHARS)
    requestBody = { messages: bounded.items }
    approxChars = bounded.chars
  } else if (wire.provider === 'google') {
    const compacted = compactGeminiContents(body?.contents)
    const bounded = retainNewestWithinBudget(compacted, COMPACT_MAX_SNAPSHOT_CHARS)
    requestBody = { contents: bounded.items }
    approxChars = bounded.chars
  } else {
    const compacted = compactCodexInput(body?.input)
    const bounded = retainNewestWithinBudget(compacted, COMPACT_MAX_SNAPSHOT_CHARS)
    requestBody = {
      ...(wire.previousResponseId ? { previous_response_id: wire.previousResponseId } : {}),
      input: bounded.items
    }
    approxChars = bounded.chars + (wire.previousResponseId?.length ?? 0)
  }

  approxChars +=
    wire.sessionId.length
    + resolvedPath.length
    + (wire.cwd?.length ?? 0)
    + wire.portableProject.project.length

  return {
    provider: wire.provider,
    path: resolvedPath,
    sessionId: wire.sessionId,
    ...(wire.cwd ? { cwd: wire.cwd } : {}),
    portableProject: wire.portableProject,
    isDeltaMode: wire.isDeltaMode,
    requestBody,
    approxChars
  }
}
